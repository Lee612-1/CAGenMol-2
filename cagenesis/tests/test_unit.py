"""Unit tests for chemistry standardization, SAFE core alignment, contracts, and SCT archive diagnostics."""
from __future__ import annotations

import numpy as np

from cagenesis.archive import EpisodeArchive
from cagenesis.chemistry import (
    canonicalize,
    compute_rdkit_profile,
    murcko_scaffold,
    parse_safe_atom_symbols,
    safe_core_token_flags,
    select_diverse_portfolio,
    tanimoto,
)
from cagenesis.config import ALLOWED_ELEMENTS, SUITE_BUDGETS
from cagenesis.contracts import evaluate_candidate, score_nominated_portfolio


def test_chemistry_and_scaffolds():
    lidocaine = "CCN(CC)CC(=O)Nc1c(C)cccc1C"
    prof = compute_rdkit_profile(lidocaine, ALLOWED_ELEMENTS)
    assert prof is not None
    assert prof["medchem_clean"] is True
    assert prof["murcko_scaffold"] == "c1ccccc1"
    assert prof["pains"] == 0

    # Reactive blacklist must flag hydrazide
    hydrazide = "CC(=O)NNc1ccccc1"
    prof_bad = compute_rdkit_profile(hydrazide, ALLOWED_ELEMENTS)
    assert prof_bad is not None
    assert prof_bad["medchem_clean"] is False
    assert "hydrazide" in prof_bad["reactive_hits"]

    # Disconnected SMILES rejected by default
    assert canonicalize("CCO.c1ccccc1", largest_frag=False) is None
    assert canonicalize("CCO.c1ccccc1", largest_frag=True) == "c1ccccc1"

    # Atom-map spoofing must normalize identically (Codex Finding #9)
    assert canonicalize("[CH3:1]c1ccccc1") == canonicalize("Cc1ccccc1")
    from cagenesis.chemistry import heavy_atom_graph_signature
    assert heavy_atom_graph_signature("[CH3:1]c1ccccc1") == heavy_atom_graph_signature("Cc1ccccc1")


def test_acyclic_and_exact_portfolio():
    # Two acyclic molecules must share one scaffold key (Codex Finding #8)
    acyc = [("CCCCO", 9.0, ""), ("CCCCN", 8.8, "")]
    sel = select_diverse_portfolio(acyc, k=2, max_tanimoto=0.99, require_distinct_scaffold=True)
    assert len(sel) == 1


def test_safe_core_alignment():
    # Simple SAFE string: phenyl ring (core) + ethyl sidechain (non-core)
    safe_str = "c12ccccc1.CC2"
    tok_strs = ["c12", "ccc", "cc1", ".", "CC2"]
    syms, idxs = parse_safe_atom_symbols(tok_strs)
    assert syms == ["C", "C", "C", "C", "C", "C", "C", "C"]
    flags, ok = safe_core_token_flags(safe_str, tok_strs, core_mode="murcko")
    assert ok is True
    assert list(flags) == [True, True, True, False, False]


def test_diverse_portfolio_selection():
    cands = [
        ("Cc1ccc(C(=O)Nc2ccccc2)cc1", 9.5, murcko_scaffold("Cc1ccc(C(=O)Nc2ccccc2)cc1")),
        ("CCc1ccc(C(=O)Nc2ccccc2)cc1", 9.4, murcko_scaffold("CCc1ccc(C(=O)Nc2ccccc2)cc1")),  # same scaffold!
        ("Cc1ccc(C(=O)N2CCOCC2)cc1", 8.8, murcko_scaffold("Cc1ccc(C(=O)N2CCOCC2)cc1")),
        ("O=C(Nc1ccncc1)c1ccc2ccccc2c1", 8.6, murcko_scaffold("O=C(Nc1ccncc1)c1ccc2ccccc2c1")),
    ]
    sel = select_diverse_portfolio(cands, k=3, max_tanimoto=0.55, require_distinct_scaffold=True)
    assert len(sel) == 3
    assert len({x[2] for x in sel}) == 3


def test_contracts_and_sct_diagnostics():
    task = {
        "task_id": "T_UNIT",
        "suite": "S1",
        "subtype": "Oral_Soluble",
        "cluster_id": "P0",
        "portfolio_k": 3,
        "series_success_k": 2,
        "diversity_max_tanimoto": 0.55,
        "predicates": [
            {"id": "Vina", "type": "vina", "name": "vina", "max": -8.0, "scale": 1.0},
            {"id": "hERG", "type": "admet", "name": "hERG", "max": 0.40, "scale": 0.25},
            {"id": "QED", "type": "rdkit", "name": "qed", "min": 0.50, "scale": 0.2},
            {"id": "MedChem", "type": "medchem", "name": "medchem_clean"},
        ],
    }
    arch = EpisodeArchive(task, SUITE_BUDGETS["S1"])
    # Register lipophilic hERG-failing molecules vs polar hERG-passing molecules
    bad_smis = [
        "CCCCCCc1ccc(-c2ccc(CCCCCC)cc2)cc1",
        "CCCCCc1ccc(Cc2ccc(CCCCC)cc2)cc1",
    ]
    good_smis = [
        "O=C(Nc1ccncc1)C1CCOCC1",
        "Cc1cc(C(=O)NC2CCOCC2)n[nH]1",
    ]
    for s in bad_smis:
        r = arch.register_candidate(s, "gen", None, 1)
        assert r is not None
        arch.update_admet(r.cid, {"hERG": 0.80})
        arch.update_vina(r.cid, -8.5)
    for s in good_smis:
        r = arch.register_candidate(s, "gen", None, 1)
        assert r is not None
        arch.update_admet(r.cid, {"hERG": 0.15})
        arch.update_vina(r.cid, -8.3)

    diags = arch.compute_sct_diagnostics()
    herg_diag = next(d for d in diags if d["predicate"] == "hERG")
    assert herg_diag["n_pass"] == 2 and herg_diag["n_eval"] == 4
    # Good group must have much lower logP than bad group (negative shift_to_good)
    assert herg_diag["descriptor_contrasts"]["logp"]["shift_to_good"] < -2.0
    assert any("logp->" in h for h in herg_diag["native_steering_hints"])

    # Terminal portfolio scoring
    admet_m = {r.smiles: r.admet for r in arch.eligible_candidates() if r.admet}
    vina_m = {r.smiles: r.vina_search for r in arch.eligible_candidates()}
    sc = score_nominated_portfolio(task, good_smis + bad_smis[:1], admet_m, vina_m, {})
    assert sc["diverse_yield"] == 2
    assert sc["series_success"] == 1
    assert sc["hit1_success"] == 1


def test_v21_surrogate_triage_and_safe_attachment():
    from rdkit import Chem
    from cagenesis.cagenmol_engine import CAGenMolEngine

    # 1. SAFE dot-attachment core decoration on sparse/charged/real leads (including S2_10 & S4_04!)
    test_leads = [
        "COc1ccc(-c2n(C)c3ccccc3[n+]2CC(=O)OC2CC(C)CCC2C(C)C)cc1",  # S2_10
        "CC(=O)c1ccc(-c2c(-c3cccc(OC(F)(F)F)c3)cc3n2[C@@H](CCN)CNC3=O)cc1",  # S4_04
        "c1ccc2ncccc2c1",  # naked quinoline core
    ]
    for smi in test_leads:
        pfxs = CAGenMolEngine._build_safe_attachment_strings(smi, max_sites=3)
        assert len(pfxs) >= 1, f"Expected SAFE attachment specs for {smi}"
        base_core = murcko_scaffold(smi)
        for base_dot, rlbl in pfxs:
            # Simulating CAGenMol-2 infilling a polar amide substituent around the attachment digit
            mol_filled = Chem.MolFromSmiles(f"{base_dot}C{rlbl}(=O)N")
            assert mol_filled is not None, f"Invalid SAFE attachment completion: {base_dot}C{rlbl}(=O)N"
            assert murcko_scaffold(Chem.MolToSmiles(mol_filled)) == base_core, "Attachment broke Murcko core!"

    # 2. Online archive surrogate + portfolio-exclusion diversity gate
    task = {
        "task_id": "T_V21",
        "suite": "S1",
        "subtype": "Oral_Soluble",
        "cluster_id": "P0",
        "portfolio_k": 3,
        "series_success_k": 2,
        "diversity_max_tanimoto": 0.55,
        "brief": "unit",
        "predicates": [
            {"id": "Vina", "type": "vina", "name": "vina", "max": -8.0, "scale": 1.0},
            {"id": "hERG", "type": "admet", "name": "hERG", "max": 0.40, "scale": 0.25},
            {"id": "QED", "type": "rdkit", "name": "qed", "min": 0.40, "scale": 0.2},
            {"id": "MedChem", "type": "medchem", "name": "medchem_clean"},
        ],
    }
    arch = EpisodeArchive(task, SUITE_BUDGETS["S1"])
    eval_smis = [
        ("CCCCCCc1ccc(-c2ccc(CCCCCC)cc2)cc1", 0.85, -8.2),
        ("CCCCCc1ccc(Cc2ccc(CCCCC)cc2)cc1", 0.80, -8.1),
        ("CCCCc1ccc(OCc2ccccc2)cc1", 0.72, -7.8),
        ("O=C(Nc1ccncc1)C1CCOCC1", 0.12, -8.6),       # locked verified hit (margin +0.6)
        ("Cc1cc(C(=O)NC2CCOCC2)n[nH]1", 0.18, -8.4),  # locked verified hit (margin +0.4)
        ("O=C(Nc1cncnc1)C1CCN(C)CC1", 0.22, -7.5),
    ]
    for smi, herg, vina in eval_smis:
        r = arch.register_candidate(smi, "gen", None, 1, native_pred={"mean_conf": 0.90})
        assert r is not None
        arch.update_admet(r.cid, {"hERG": herg})
        arch.update_vina(r.cid, vina)

    # Register unmeasured candidates:
    # (a) duplicate scaffold of locked hit #1 (methyl-substituted 4-pyridyl amide, exact same Murcko scaffold!)
    dup = arch.register_candidate("Cc1cncc(NC(=O)C2CCOCC2)c1", "gen", None, 2, native_pred={"mean_conf": 0.95})
    # (b) novel polar scaffold (should rank #1!)
    nov_good = arch.register_candidate("O=C(Nc1cn[nH]c1)c1ccc2OCCOc2c1", "gen", None, 2, native_pred={"mean_conf": 0.92})
    # (c) novel very lipophilic scaffold (surrogate should rank below nov_good!)
    nov_bad = arch.register_candidate("CCCCCCc1ccc(OCc2ccccc2)cc1", "gen", None, 2, native_pred={"mean_conf": 0.92})
    assert dup and nov_good and nov_bad

    q = arch.triage_unmeasured_candidates("admet", top_n=10, use_confidence=True)
    q_cids = [r.cid for r in q]
    assert dup.cid not in q_cids, f"Duplicate-scaffold candidate {dup.cid} should be excluded!"
    assert q_cids[0] == nov_good.cid, f"Expected polar novel candidate {nov_good.cid} ranked #1, got {q_cids}"
    sv = arch.format_state_view(enable_sct=True, enable_triage=True)
    assert "VERIFIED-HIT 5D SWEET SPOT" in sv
    assert "p_ok=" in sv


if __name__ == "__main__":
    test_chemistry_and_scaffolds()
    test_acyclic_and_exact_portfolio()
    test_safe_core_alignment()
    test_diverse_portfolio_selection()
    test_contracts_and_sct_diagnostics()
    test_v21_surrogate_triage_and_safe_attachment()
    print("ALL UNIT TESTS PASSED!")

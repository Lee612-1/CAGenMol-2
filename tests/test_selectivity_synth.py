"""Unit tests for Milestone 4: Dual-Pocket Selectivity & BRICS Synthesizability Assessment."""
import inspect
import unittest
from unittest.mock import patch

from cagenesis.runtime.core import agent_chem_tools, agent_tools, capacity


class SelectivityAndSynthTests(unittest.TestCase):
    def test_synthesizability_distinguishes_simple_drug_vs_bridged_chiral_cage(self):
        aspirin = "CC(=O)Oc1ccccc1C(=O)O"
        mrtx1133 = "C#Cc1c(F)ccc2cc(O)cc(-c3ncc4c(N5C[C@H]6CC[C@@H](C5)N6)nc(OC[C@@]56CCCN5C[C@H](F)C6)nc4c3F)c12"
        rows = agent_chem_tools.assess_synthesizability_local([aspirin, mrtx1133])
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["complexity_tier"], "easy")
        self.assertEqual(rows[0]["bridgehead_atoms"], 0)

        # MRTX1133 has bridged diazabicyclooctane + chiral pyrrolizidine -> challenging with bridgehead & stereocenter flags!
        self.assertEqual(rows[1]["complexity_tier"], "challenging")
        self.assertGreaterEqual(rows[1]["bridgehead_atoms"], 2)
        self.assertGreaterEqual(rows[1]["chiral_centers"], 3)
        self.assertGreater(rows[1]["n_brics_disconnections"], 0)
        self.assertGreater(len(rows[1]["building_blocks"]), 0)
        self.assertTrue(any("bridgehead" in f for f in rows[1]["difficulty_flags"]))

    def test_compare_selectivity_validation_and_cancellable_contract(self):
        self.assertIn("cancel", inspect.signature(agent_chem_tools.compare_selectivity).parameters)
        with self.assertRaises(ValueError):
            agent_tools.CompareSelectivity(
                primary_pocket_id="a" * 12,
                offtarget_pocket_id="a" * 12,
                smiles=["CCO"],
            )
        req = agent_tools.CompareSelectivity(
            primary_pocket_id="a" * 12,
            offtarget_pocket_id="b" * 12,
            smiles=["CCO"],
        )
        self.assertEqual(req.primary_pocket_id, "a" * 12)
        self.assertIn("assess_synthesizability", agent_tools.READ_ONLY_TOOLS)

    def test_prepare_pocket_reuse_requires_strict_parameter_match(self):
        existing_pocket = {
            "pocket_id": "111111111111",
            "key": "7RPZ",
            "ligand_resname": "6IC",
            "ligand_chain": "A",
            "ligand_resseq": "202",
            "site_residues": None,
            "box_size": [20.0, 20.0, 20.0],
            "cutoff": 10.0,
            "n_pocket_atoms": 220,
            "receptor_pdb_url": "/api/pocket/111111111111/receptor",
        }
        with patch.object(capacity, "snapshot", return_value={"ready": True}), \
             patch.object(agent_chem_tools.auth, "ENABLED", False), \
             patch.object(agent_chem_tools, "list_owned_pockets", return_value={"count": 1, "pockets": [existing_pocket]}), \
             patch.object(agent_chem_tools, "PocketPreparer") as mock_prep:
            # 1. Exact parameter match reuses existing pocket without invoking PocketPreparer
            res = agent_chem_tools.prepare_pocket(
                pdb_id="7RPZ", lig_resname="6IC", lig_chain="A", lig_resseq="202", box_size=20.0, cutoff=10.0
            )
            self.assertTrue(res.get("reused"))
            self.assertEqual(res["pocket_id"], "111111111111")
            mock_prep.assert_not_called()

            # 2. Requesting chain B MUST NOT reuse chain A's pocket!
            mock_prep.side_effect = RuntimeError("fresh_prepare_triggered")
            for kwargs in (
                {"pdb_id": "7RPZ", "lig_resname": "6IC", "lig_chain": "B"},
                {"pdb_id": "7RPZ", "lig_resname": "6IC", "lig_resseq": "203"},
                {"pdb_id": "7RPZ", "lig_resname": "6IC", "box_size": 24.0},
                {"pdb_id": "7RPZ", "lig_resname": "6IC", "cutoff": 12.0},
            ):
                with self.assertRaisesRegex(RuntimeError, "fresh_prepare_triggered"):
                    agent_chem_tools.prepare_pocket(**kwargs)

            # 3. Legacy pocket missing cutoff metadata MUST NOT be reused
            legacy = dict(existing_pocket, cutoff=None)
            with patch.object(agent_chem_tools, "list_owned_pockets", return_value={"count": 1, "pockets": [legacy]}):
                with self.assertRaisesRegex(RuntimeError, "fresh_prepare_triggered"):
                    agent_chem_tools.prepare_pocket(pdb_id="7RPZ", lig_resname="6IC")


if __name__ == "__main__":
    unittest.main()

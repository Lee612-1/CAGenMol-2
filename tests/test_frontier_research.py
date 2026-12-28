"""Unit tests for Milestone 2: Frontier Literature, Open Targets, ClinicalTrials & Patent Prior-Art."""
import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from cagenesis.runtime.core import agent_frontier_research, agent_tools


SAMPLE_JATS = b"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE article PUBLIC "-//NLM//DTD JATS (Z39.96) Journal Publishing DTD v1.2//EN" "JATS-journalpublishing1.dtd">
<article>
  <front>
    <article-meta>
      <title-group><article-title>Discovery of Novel KRAS G12D Inhibitors</article-title></title-group>
      <abstract><p>We report a potent KRAS G12D inhibitor co-crystallized as PDB 7RPZ and evaluated in NCT05737706.</p></abstract>
    </article-meta>
  </front>
  <body>
    <sec>
      <title>Structure-Activity Relationship (SAR)</title>
      <p>Compound 1 (CHEMBL5078089) forms a salt bridge with Asp12 and inhibits KRAS G12D with IC50 = 1.2 nM.</p>
    </sec>
    <table-wrap id="T1">
      <label>Table 1</label>
      <caption><p>KRAS G12D biochemical potency</p></caption>
      <table>
        <thead><tr><th>Compound</th><th>IC50 (nM)</th><th>Selectivity</th></tr></thead>
        <tbody><tr><td>MRTX1133</td><td>1.2</td><td>700x</td></tr></tbody>
      </table>
    </table-wrap>
  </body>
</article>
"""


class FrontierResearchTests(unittest.TestCase):
    def test_xxe_entity_bomb_rejected_and_jats_table_parsed(self):
        evil_xml = b'<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]><article>&lol;</article>'
        with self.assertRaises(ValueError):
            agent_frontier_research._safe_parse_xml(evil_xml)

        with patch.object(agent_frontier_research, "fetch_raw", new=AsyncMock(return_value=SAMPLE_JATS)):
            res = asyncio.run(agent_frontier_research.read_paper_fulltext("PMC1234567", section_query="SAR Asp12"))
        self.assertEqual(res["pmcid"], "PMC1234567")
        self.assertEqual(res["mentioned_pdb_ids"], ["7RPZ"])
        self.assertEqual(res["mentioned_nct_ids"], ["NCT05737706"])
        self.assertEqual(res["mentioned_chembl_ids"], ["CHEMBL5078089"])
        self.assertEqual(len(res["tables"]), 1)
        self.assertIn("| MRTX1133 | 1.2 | 700x |", res["tables"][0])

    def test_offline_policy_blocks_all_new_frontier_tools(self):
        offline = {s["function"]["name"] for s in agent_tools.schemas(allow_web=False)}
        for name in (
            "search_literature",
            "read_paper_fulltext",
            "search_disease_targets",
            "search_clinical_trials",
            "check_prior_art",
        ):
            self.assertIn(name, agent_tools.WEB_TOOLS)
            self.assertIn(name, agent_tools.READ_ONLY_TOOLS)
            self.assertNotIn(name, offline)

    def test_invalid_pmcid_rejected(self):
        with self.assertRaises(ValueError):
            asyncio.run(agent_frontier_research.read_paper_fulltext("../../etc/passwd"))

    def test_prior_art_reports_novel_when_pubchem_404(self):
        with patch.object(agent_frontier_research, "fetch", new=AsyncMock(side_effect=RuntimeError("404 NotFound"))):
            res = asyncio.run(agent_frontier_research.check_prior_art("CCO", threshold=90))
        self.assertEqual(res["novelty_status"], "structurally_novel_at_threshold")
        self.assertEqual(res["hit_count"], 0)
        self.assertIn("Markush", res["caveat"])

    def test_prior_art_exact_inchikey_and_honest_patent_failure(self):
        # Stereoisomers: (S)-ibuprofen vs (R)-ibuprofen have Tanimoto=1.0 on non-chiral Morgan FP,
        # yet MUST NOT be declared an exact stereochemical match; and failed PatentID lookup MUST
        # return patent_count=None and *_patent_check_unavailable (never "no_patent_listed").
        s_ibu = "CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1"
        r_ibu = "CC(C)Cc1ccc([C@H](C)C(=O)O)cc1"

        async def fake_fetch(url, *args, **kwargs):
            if "fastsimilarity_2d" in url:
                return {"IdentifierList": {"CID": [1001, 1002]}}
            if "/property/" in url:
                return {
                    "PropertyTable": {
                        "Properties": [
                            {"CID": 1001, "IsomericSMILES": r_ibu, "Title": "R-Ibuprofen"},
                            {"CID": 1002, "IsomericSMILES": s_ibu, "Title": "S-Ibuprofen"},
                        ]
                    }
                }
            if "/xrefs/PatentID/" in url:
                raise RuntimeError("PubChem 503 Service Unavailable")
            raise AssertionError(f"Unexpected URL: {url}")

        with patch.object(agent_frontier_research, "fetch", new=AsyncMock(side_effect=fake_fetch)):
            res = asyncio.run(agent_frontier_research.check_prior_art(s_ibu, threshold=90))

        self.assertEqual(res["novelty_status"], "exact_known_compound_patent_check_unavailable")
        self.assertEqual(res["patent_lookup_status"], "unavailable")
        by_cid = {h["cid"]: h for h in res["hits"]}
        self.assertFalse(by_cid[1001]["exact_inchikey_match"])
        self.assertTrue(by_cid[1002]["exact_inchikey_match"])
        self.assertIsNone(by_cid[1001]["patent_count"])
        self.assertIsNone(by_cid[1002]["patent_count"])

    def test_empty_jats_body_fails_instead_of_returning_empty_success(self):
        empty_jats = b"<?xml version='1.0'?><article><front><article-meta><title-group><article-title>Stub</article-title></title-group></article-meta></front></article>"
        with patch.object(agent_frontier_research, "fetch_raw", new=AsyncMock(return_value=empty_jats)):
            with self.assertRaises(ValueError):
                asyncio.run(agent_frontier_research.read_paper_fulltext("PMC9999999"))

    def test_recruiting_only_uses_strict_recruiting_filter(self):
        captured = {}
        async def fake_fetch(url, *args, **kwargs):
            captured["url"] = url
            captured["params"] = kwargs.get("params") or {}
            return {"studies": []}

        with patch.object(agent_frontier_research, "fetch", new=AsyncMock(side_effect=fake_fetch)):
            asyncio.run(agent_frontier_research.search_clinical_trials(query="KRAS G12D", recruiting_only=True))
        self.assertEqual(captured["params"].get("filter.overallStatus"), "RECRUITING")


if __name__ == "__main__":
    unittest.main()

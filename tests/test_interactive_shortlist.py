"""Unit tests for Milestone 3: Interactive 2D Atom/SMARTS Picker & Persistent SAR Shortlist."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cagenesis.runtime.core import studio_interactive, studio_shortlist


class InteractiveAndShortlistTests(unittest.TestCase):
    def test_interactive_2d_map_and_selection_to_smarts(self):
        # Indomethacin
        smi = "COc1ccc2c(c1)c(CC(=O)O)c(C)n2C(=O)c1ccc(Cl)cc1"
        m = studio_interactive.interactive_molecule_map(smi, width=440, height=250)
        self.assertEqual(m["width"], 440)
        self.assertIn("<svg", m["svg"])
        self.assertGreater(len(m["atoms"]), 20)
        self.assertGreater(len(m["core_atoms"]), 10)
        self.assertGreater(len(m["rings"]), 2)

        # Convert first ring atoms to exact core SMARTS
        ring0 = m["rings"][0]["atoms"]
        res = studio_interactive.atoms_to_smarts(smi, ring0)
        self.assertEqual(res["atom_count"], len(ring0))
        self.assertIsNone(res["warning"])
        self.assertTrue(len(res["core_smarts"]) > 3)

        # Selecting ALL atoms must fail closed
        with self.assertRaises(ValueError):
            studio_interactive.atoms_to_smarts(smi, [a["idx"] for a in m["atoms"]])

    def test_atoms_to_smarts_preserves_fragment_stereochemistry(self):
        from rdkit import Chem
        # (S)-Ibuprofen vs (R)-Ibuprofen: select the chiral center + distinct substituents (methyl + carboxyl + aryl ipso)
        s_ibu = "CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1"
        r_ibu = "CC(C)Cc1ccc([C@H](C)C(=O)O)cc1"
        mol_s = Chem.MolFromSmiles(s_ibu)
        chiral_idx = next(a.GetIdx() for a in mol_s.GetAtoms() if a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED)
        # Include chiral center + 2-hop neighborhood on carboxyl/aryl side so all 4 substituents are chemically distinct
        keep_set = {chiral_idx}
        for nb in mol_s.GetAtomWithIdx(chiral_idx).GetNeighbors():
            keep_set.add(nb.GetIdx())
            for nb2 in nb.GetNeighbors():
                if nb2.GetSymbol() == "O":
                    keep_set.add(nb2.GetIdx())
        res = studio_interactive.atoms_to_smarts(s_ibu, sorted(keep_set))
        self.assertTrue(res["stereo_preserved"])
        self.assertIn("@", res["core_smarts"])
        patt = Chem.MolFromSmarts(res["core_smarts"])
        self.assertTrue(mol_s.HasSubstructMatch(patt, useChirality=True))
        self.assertFalse(Chem.MolFromSmiles(r_ibu).HasSubstructMatch(patt, useChirality=True))

    def test_shortlist_persistence_isolation_security_and_exports(self):
        with tempfile.TemporaryDirectory() as td:
            with patch.object(studio_shortlist.settings.paths, "work_root", Path(td)):
                # Owner A pins reference + lead (including malicious external URL which MUST be stripped!)
                ref = studio_shortlist.upsert_item("ownerA", {
                    "smiles": "CC(=O)Oc1ccccc1C(=O)O",
                    "label": "=CMD_INJECT_Aspirin",
                    "tag": "reference",
                    "pose_url": "https://evil.test/steal.sdf",
                })
                self.assertIsNone(ref["pose_url"])  # external URL strictly rejected!
                self.assertIn(ref["computed"]["alert_screen_status"], ("passed", "flagged"))

                lead = studio_shortlist.upsert_item("ownerA", {
                    "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
                    "label": "Ibuprofen-Lead",
                    "tag": "lead",
                    "pocket_id": "aaaaaaaaaaaa",
                    "pocket_key": "7RPZ",
                    "pose_url": "/api/studio/jobs/aaaaaaaaaaaa/pose/1",
                    "interactions_url": "/api/studio/jobs/aaaaaaaaaaaa/interactions/1",
                    "docking": {"qvina": -8.4},
                })
                self.assertEqual(lead["pose_url"], "/api/studio/jobs/aaaaaaaaaaaa/pose/1")

                # Re-upserting same compound from a DIFFERENT pocket without pose_url MUST atomically clear old pose URLs!
                lead_b = studio_shortlist.upsert_item("ownerA", {
                    "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
                    "pocket_id": "bbbbbbbbbbbb",
                    "pocket_key": "7RT1",
                    "docking": {"qvina": -6.1},
                })
                self.assertEqual(lead_b["pocket_id"], "bbbbbbbbbbbb")
                self.assertIsNone(lead_b["pose_url"])
                self.assertIsNone(lead_b["interactions_url"])
                self.assertEqual(lead_b["docking"]["qvina"], -6.1)

                # Owner B sees empty shortlist (strict workspace isolation)
                self.assertEqual(studio_shortlist.list_items("ownerB"), [])
                self.assertEqual(len(studio_shortlist.list_items("ownerA")), 2)

                # Adding a 2nd reference & editing its note must NOT flip baseline order (oldest reference stays first)
                ref2 = studio_shortlist.upsert_item("ownerA", {
                    "smiles": "CC(=O)Nc1ccc(O)cc1",
                    "label": "Acetaminophen-Ref2",
                    "tag": "reference",
                })
                # Ensure ref1 has earlier created_at even if fast test finishes in same 0.1s
                raw = studio_shortlist._load_raw("ownerA")
                for row in raw:
                    if row["id"] == ref["id"]:
                        row["created_at"] = 100.0
                    elif row["id"] == ref2["id"]:
                        row["created_at"] = 200.0
                studio_shortlist._save_raw("ownerA", raw)
                studio_shortlist.update_item("ownerA", ref2["id"], note="Edited note on second ref")
                ordered_refs = [x["id"] for x in studio_shortlist.list_items("ownerA") if x["tag"] == "reference"]
                self.assertEqual(ordered_refs[0], ref["id"])

                # Update note & tag
                upd = studio_shortlist.update_item("ownerA", lead["id"], note="Strong Asp12 anchor")
                self.assertEqual(upd["note"], "Strong Asp12 anchor")

                # Exports: CSV formula-safe, 3D SDF multi-mol, Markdown report
                csv_txt = studio_shortlist.export_csv("ownerA")
                self.assertIn("'=CMD_INJECT_Aspirin", csv_txt)
                self.assertIn("Ibuprofen-Lead", csv_txt)
                self.assertIn("alert_screen_status", csv_txt)
                sdf_txt, omitted = studio_shortlist.export_sdf_with_report("ownerA")
                self.assertEqual(omitted, [])
                self.assertEqual(sdf_txt.count("$$$$"), 3)
                md_txt = studio_shortlist.export_markdown("ownerA")
                self.assertIn("Ibuprofen-Lead", md_txt)
                self.assertIn("Strong Asp12 anchor", md_txt)

                # Delete
                studio_shortlist.delete_item("ownerA", lead["id"])
                self.assertEqual(len(studio_shortlist.list_items("ownerA")), 2)

                # Corrupted storage file MUST raise RuntimeError instead of silently wiping user data!
                store_file = studio_shortlist._store_path("ownerA")
                store_file.write_text("{broken json", encoding="utf-8")
                with self.assertRaises(RuntimeError):
                    studio_shortlist.list_items("ownerA")
                with self.assertRaises(RuntimeError):
                    studio_shortlist.upsert_item("ownerA", {"smiles": "CCO"})


if __name__ == "__main__":
    unittest.main()

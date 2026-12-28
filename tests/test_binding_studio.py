"""Unit tests for Milestone 1: Researcher-Grade 3D Binding Studio & Interaction Analyzer."""
import tempfile
import unittest
from pathlib import Path

from cagenesis.runtime.core import binding_interactions, pocket_prep


def _write_synthetic_receptor(path: Path):
    # Chain A: ASP 12 (anionic OD1 at 10,0,0), LYS 24 (cationic NZ at 0,3.2,0),
    # PHE 36 (aromatic ring centered around (0,0,4.2)), LEU 48 (hydrophobic CD1 at 5,5,0)
    lines = [
        "ATOM      1  CA  ASP A  12       8.000   0.000   0.000  1.00 20.00           C\n",
        "ATOM      2  OD1 ASP A  12      10.000   0.000   0.000  1.00 20.00           O\n",
        "ATOM      3  CA  LYS A  24       0.000   5.500   0.000  1.00 20.00           C\n",
        "ATOM      4  NZ  LYS A  24       0.000   3.100   0.000  1.00 20.00           N\n",
        "ATOM      5  CG  PHE A  36       1.400   0.000   4.100  1.00 20.00           C\n",
        "ATOM      6  CD1 PHE A  36       0.700   1.212   4.100  1.00 20.00           C\n",
        "ATOM      7  CD2 PHE A  36       0.700  -1.212   4.100  1.00 20.00           C\n",
        "ATOM      8  CE1 PHE A  36      -0.700   1.212   4.100  1.00 20.00           C\n",
        "ATOM      9  CE2 PHE A  36      -0.700  -1.212   4.100  1.00 20.00           C\n",
        "ATOM     10  CZ  PHE A  36      -1.400   0.000   4.100  1.00 20.00           C\n",
        "ATOM     11  CA  LEU A  48       5.000   6.500   0.000  1.00 20.00           C\n",
        "ATOM     12  CD1 LEU A  48       5.000   5.000   0.000  1.00 20.00           C\n",
        "END\n",
    ]
    path.write_text("".join(lines), encoding="utf-8")


def _write_synthetic_ligand_pdb(path: Path):
    # Ligand with aliphatic C-N amine near ASP12 OD1 (2.8 Å -> H-bond + salt bridge),
    # O near LYS24 NZ (2.9 Å -> H-bond), and hydrophobic C near LEU48 CD1 (3.6 Å -> hydrophobic)
    lines = [
        "HETATM  101  N1  6IC A 202      12.800   0.000   0.000  1.00 20.00           N\n",
        "HETATM  102  C2  6IC A 202      14.250   0.000   0.000  1.00 20.00           C\n",
        "HETATM  103  O1  6IC A 202       0.000   0.200   0.000  1.00 20.00           O\n",
        "HETATM  104  C1  6IC A 202       5.000   1.400   0.000  1.00 20.00           C\n",
        "CONECT  101  102\n",
        "END\n",
    ]
    path.write_text("".join(lines), encoding="utf-8")


class BindingStudioTests(unittest.TestCase):
    def test_geometric_interactions_and_pymol_export(self):
        with tempfile.TemporaryDirectory() as td:
            rec_pdb = Path(td) / "receptor.pdb"
            lig_pdb = Path(td) / "ligand.pdb"
            _write_synthetic_receptor(rec_pdb)
            _write_synthetic_ligand_pdb(lig_pdb)

            res = binding_interactions.analyze_cocrystal(str(rec_pdb), str(lig_pdb))
            self.assertEqual(res["source_kind"], "cocrystal")
            self.assertGreaterEqual(res["summary"]["hbond"], 1)
            self.assertGreaterEqual(res["summary"]["salt_bridge"], 1)
            self.assertGreaterEqual(res["summary"]["hydrophobic"], 1)
            self.assertEqual(res["summary"]["clash"], 0)
            labels = {r["label"] for r in res["pocket_residues"]}
            self.assertIn("A:ASP12", labels)
            self.assertIn("A:LYS24", labels)
            self.assertIn("A:LEU48", labels)

            pml = binding_interactions.build_pymol_script(
                title="Test 7RPZ",
                complex_filename="7RPZ_receptor.pdb",
                ligand_filename="7RPZ_6IC.pdb",
                analysis=res,
            )
            self.assertIn("load 7RPZ_receptor.pdb, complex", pml)
            self.assertIn("load 7RPZ_6IC.pdb, ref_ligand", pml)
            self.assertIn("pseudoatom p_pt_1", pml)
            self.assertIn("distance contact_1, p_pt_1, l_pt_1", pml)

    def test_chemically_valid_acceptors_insertion_codes_and_cys_proximity(self):
        from rdkit import Chem
        from rdkit.Chem import AllChem
        from rdkit.Geometry import Point3D

        with tempfile.TemporaryDirectory() as td:
            # Receptor with LYS24 NZ at (0,3.0,0), two distinct insertion-code ASPs (100 and 100A),
            # and CYS12 SG at (10.0, 0.0, 0.0)
            rec = Path(td) / "rec.pdb"
            rec.write_text(
                "ATOM      1  NZ  LYS A  24       0.000   3.000   0.000  1.00 20.00           N\n"
                "ATOM      2  OD1 ASP A 100       4.000   0.000   0.000  1.00 20.00           O\n"
                "ATOM      3  OD1 ASP A 100A      4.000   0.000   4.000  1.00 20.00           O\n"
                "ATOM      4  SG  CYS A  12      10.000   0.000   0.000  1.00 20.00           S\n"
                "END\n",
                encoding="utf-8",
            )
            # Ligand 1: Fluorobenzene (organic C-F) placed 2.9 Å from LYS24 NZ -> MUST NOT form H-bond!
            fb = Chem.MolFromSmiles("Fc1ccccc1")
            AllChem.EmbedMolecule(fb, randomSeed=7)
            conf = fb.GetConformer()
            f_idx = next(a.GetIdx() for a in fb.GetAtoms() if a.GetSymbol() == "F")
            # Shift molecule so F sits at (0, 0.1, 0) — 2.9 Å from LYS24 NZ
            cur = conf.GetAtomPosition(f_idx)
            dx, dy, dz = 0.0 - cur.x, 0.1 - cur.y, 0.0 - cur.z
            for i in range(fb.GetNumAtoms()):
                p = conf.GetAtomPosition(i)
                conf.SetAtomPosition(i, Point3D(p.x + dx, p.y + dy, p.z + dz))
            fb_sdf = Path(td) / "fb.sdf"
            w = Chem.SDWriter(str(fb_sdf)); w.write(fb); w.close()
            res_fb = binding_interactions.analyze_docked_pose(str(rec), str(fb_sdf))
            self.assertEqual(res_fb["summary"]["hbond"], 0)

            # Ligand 2: N,N-dimethylformamide? Even simpler: acetamide CC(=O)N placed with N at (0,0.1,0)
            # (2.9 Å from LYS24 NZ) and O far away -> neutral amide N MUST NOT be an H-bond acceptor!
            am = Chem.MolFromSmiles("CC(=O)N")
            AllChem.EmbedMolecule(am, randomSeed=7)
            aconf = am.GetConformer()
            n_idx = next(a.GetIdx() for a in am.GetAtoms() if a.GetSymbol() == "N")
            o_idx = next(a.GetIdx() for a in am.GetAtoms() if a.GetSymbol() == "O")
            c_idx = next(a.GetIdx() for a in am.GetAtoms() if a.GetIdx() not in (n_idx, o_idx) and any(nb.GetIdx() == o_idx for nb in a.GetNeighbors()))
            m_idx = next(a.GetIdx() for a in am.GetAtoms() if a.GetIdx() not in (n_idx, o_idx, c_idx))
            aconf.SetAtomPosition(n_idx, Point3D(0.0, 0.1, 0.0))   # 2.9 Å to LYS24 NZ
            aconf.SetAtomPosition(c_idx, Point3D(0.0, -1.2, 0.0))
            aconf.SetAtomPosition(o_idx, Point3D(0.0, -2.4, 0.0))  # 5.4 Å from LYS24 NZ
            aconf.SetAtomPosition(m_idx, Point3D(1.3, -1.2, 0.0))
            am_sdf = Path(td) / "am.sdf"
            w2 = Chem.SDWriter(str(am_sdf)); w2.write(am); w2.close()
            res_am = binding_interactions.analyze_docked_pose(str(rec), str(am_sdf))
            self.assertEqual(res_am["summary"]["hbond"], 0)

            # Ligand 3: Alcohol near ASP100 (at 4,0,0), ASP100A (at 4,0,4), and CYS12 SG (at 10,0,0)
            lig3 = Path(td) / "lig3.pdb"
            lig3.write_text(
                "HETATM  101  O1  LIG A 300       4.000   0.000   2.000  1.00 20.00           O\n"
                "HETATM  102  C1  LIG A 300       7.200   0.000   0.000  1.00 20.00           C\n"
                "END\n",
                encoding="utf-8",
            )
            res_ic = binding_interactions.analyze_cocrystal(str(rec), str(lig3))
            labels = {r["label"] for r in res_ic["pocket_residues"]}
            self.assertIn("A:ASP100", labels)
            self.assertIn("A:ASP100A", labels)
            self.assertGreaterEqual(res_ic["summary"].get("covalent_proximity", 0), 1)
            self.assertTrue(any(x["type"] == "covalent_proximity" for x in res_ic["interactions"]))

    def test_sdf_pi_stack_and_steric_clash_detection(self):
        from rdkit import Chem
        from rdkit.Chem import AllChem
        from rdkit.Geometry import Point3D

        with tempfile.TemporaryDirectory() as td:
            rec_pdb = Path(td) / "receptor.pdb"
            _write_synthetic_receptor(rec_pdb)

            # Build benzene SDF positioned parallel to PHE36 ring at z=0.3 (distance ~3.8 Å -> parallel pi-stack!)
            mol = Chem.MolFromSmiles("c1ccccc1")
            AllChem.EmbedMolecule(mol, randomSeed=42)
            conf = mol.GetConformer()
            ring_pts = [
                (1.4, 0.0, 0.3),
                (0.7, 1.212, 0.3),
                (-0.7, 1.212, 0.3),
                (-1.4, 0.0, 0.3),
                (-0.7, -1.212, 0.3),
                (0.7, -1.212, 0.3),
            ]
            for i, (x, y, z) in enumerate(ring_pts):
                conf.SetAtomPosition(i, Point3D(x, y, z))
            sdf_path = Path(td) / "pose.sdf"
            w = Chem.SDWriter(str(sdf_path))
            w.write(mol)
            w.close()

            res = binding_interactions.analyze_docked_pose(str(rec_pdb), str(sdf_path))
            self.assertEqual(res["summary"]["pi_stack"], 1)
            pi = next(x for x in res["interactions"] if x["type"] == "pi_stack")
            self.assertEqual(pi["geometry"], "parallel")
            self.assertAlmostEqual(pi["distance"], 3.8, delta=0.1)

            # Now move atom 0 right on top of LYS24 NZ (0, 3.1, 0) -> distance 1.1 Å => clash!
            conf.SetAtomPosition(0, Point3D(0.0, 2.0, 0.0))
            w2 = Chem.SDWriter(str(sdf_path))
            w2.write(mol)
            w2.close()
            res2 = binding_interactions.analyze_docked_pose(str(rec_pdb), str(sdf_path))
            self.assertGreaterEqual(res2["summary"]["clash"], 1)

    def test_ensure_reference_ligand_pdb_reconstructs_legacy_pockets(self):
        with tempfile.TemporaryDirectory() as td:
            full_pdb = Path(td) / "7RPZ.pdb"
            rec_pdb = Path(td) / "receptor.pdb"
            _write_synthetic_receptor(rec_pdb)
            full_pdb.write_text(
                rec_pdb.read_text()[:-4]
                + "HETATM  101  N1  6IC A 202      12.800   0.000   0.000  1.00 20.00           N\n"
                + "HETATM  102  O1  6IC A 202       0.000   0.200   0.000  1.00 20.00           O\n"
                + "END\n",
                encoding="utf-8",
            )
            legacy_record = {
                "key": "7RPZ",
                "receptor_pdb": str(rec_pdb),
                "ligand_resname": "6IC",
                "ligand_center": [6.0, 0.1, 0.0],
            }
            lig_path = pocket_prep.ensure_reference_ligand_pdb(legacy_record)
            self.assertIsNotNone(lig_path)
            self.assertTrue(Path(lig_path).is_file())
            self.assertIn("6IC", Path(lig_path).read_text())


if __name__ == "__main__":
    unittest.main()

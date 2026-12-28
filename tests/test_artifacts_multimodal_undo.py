"""Unit & integration tests for CAGenesis v2.1: local RDKit/Matplotlib/PDF artifacts,
multimodal image & chemical file ingestion, reversible turn checkpoints (undo/redo/rewind),
epoch fencing, shortlist preservation, and CLI /attach + /save helpers."""
from __future__ import annotations

import asyncio
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


def _make_png_bytes(width: int = 96, height: int = 64, color=(20, 120, 140)) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    img = Image.new("RGB", (width, height), color)
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestV21ArtifactsMultimodalUndoCLI(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        from cagenesis.runtime.core import agent_documents, auth, studio_agent, visitors
        from cagenesis.runtime.core.config import settings

        self._orig_work_root = settings.paths.work_root
        self._orig_doc_root = agent_documents.ROOT
        self._orig_chat_store = studio_agent.STORE
        self._orig_auth_db = auth.DB
        self._orig_vis_root = visitors.ROOT
        self._orig_vis_shared = visitors.SHARED

        settings.paths.work_root = self.tmp_dir
        agent_documents.ROOT = self.tmp_dir / "documents"
        studio_agent.STORE = self.tmp_dir / "chats"
        studio_agent.STORE.mkdir(parents=True, exist_ok=True)
        auth.DB = self.tmp_dir / "auth.db"
        visitors.ROOT = self.tmp_dir / "owners"
        visitors.ROOT.mkdir(parents=True, exist_ok=True)
        visitors.SHARED = False
        agent_documents.initialize()

        studio_agent.SESSIONS.clear()
        studio_agent.ACTIVE.clear()
        self._env_patch = patch.dict("os.environ", {"CAGEN_DISK_MIN_FREE_GIB": "1"})
        self._env_patch.start()
        self._tok = visitors.CURRENT.set("local-v21-a")

    def tearDown(self) -> None:
        from cagenesis.runtime.core import agent_documents, auth, studio_agent, visitors
        from cagenesis.runtime.core.config import settings

        self._env_patch.stop()
        visitors.CURRENT.reset(self._tok)
        visitors.ROOT = self._orig_vis_root
        visitors.SHARED = self._orig_vis_shared
        settings.paths.work_root = self._orig_work_root
        agent_documents.ROOT = self._orig_doc_root
        studio_agent.STORE = self._orig_chat_store
        auth.DB = self._orig_auth_db
        studio_agent.SESSIONS.clear()
        studio_agent.ACTIVE.clear()
        self._tmp.cleanup()

    def test_render_plot_and_export_deliverables(self) -> None:
        from cagenesis.runtime.core import agent_artifacts

        res_png = agent_artifacts.render_molecules(
            smiles=["CC(=O)Oc1ccccc1C(=O)O", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"],
            labels=["Aspirin", "Ibuprofen"],
            highlight_smarts="c1ccccc1",
            title="Test 2D Grid",
            fmt="png",
        )
        self.assertEqual(res_png["rendered_count"], 2)
        fpath, _ = agent_artifacts.get_artifact_file(res_png["artifact"]["id"])
        self.assertTrue(fpath.read_bytes().startswith(b"\x89PNG"))

        plot_out = agent_artifacts.plot_properties(
            kind="pareto",
            title="Pareto Front",
            points=[
                {"label": "A", "SA": 2.1, "QED": 0.85},
                {"label": "B", "SA": 3.4, "QED": 0.65},
                {"label": "C", "SA": 1.8, "QED": 0.78},
            ],
            x_field="SA",
            y_field="QED",
            higher_x_better=False,
            higher_y_better=True,
        )
        self.assertTrue(agent_artifacts.get_artifact_file(plot_out["artifact"]["id"])[0].read_bytes().startswith(b"\x89PNG"))

        pdf_out = agent_artifacts.export_deliverable(
            kind="pdf",
            filename="report.pdf",
            title="Report",
            content="# Findings\n\n- Improved QED and SA.",
            embed_artifact_ids=[res_png["artifact"]["id"]],
        )
        self.assertTrue(agent_artifacts.get_artifact_file(pdf_out["artifact"]["id"])[0].read_bytes().startswith(b"%PDF"))

        sdf_out = agent_artifacts.export_deliverable(
            kind="sdf",
            filename="leads_3d.sdf",
            title="3D Set",
            smiles=["CC(=O)Oc1ccccc1C(=O)O"],
            labels=["Aspirin"],
        )
        self.assertIn("$$$$", agent_artifacts.get_artifact_file(sdf_out["artifact"]["id"])[0].read_text(encoding="utf-8"))

    def test_cli_attach_save_and_summaries(self) -> None:
        from cagenesis import cli
        from cagenesis.runtime.core import agent_artifacts

        png_path = self.tmp_dir / "screen.png"
        png_path.write_bytes(_make_png_bytes(80, 60))
        kind_i, rec_i = cli._attach_local_file(str(png_path))
        self.assertEqual(kind_i, "image")
        self.assertEqual(rec_i["width"], 80)

        smi_path = self.tmp_dir / "set.smi"
        smi_path.write_text("CCO Ethanol\nCC(=O)O Acetic\n", encoding="utf-8")
        kind_d, rec_d = cli._attach_local_file(str(smi_path))
        self.assertEqual(kind_d, "document")
        self.assertEqual(rec_d["format"], "smi")

        # /save refuses overwrite unless --force
        art = agent_artifacts.export_deliverable(
            kind="md",
            filename="memo.md",
            title="Memo",
            content="Hello",
        )["artifact"]
        dest = self.tmp_dir / "memo.md"
        dest.write_text("existing-precious-data", encoding="utf-8")
        cli._save_artifact(None, f"{art['id']} {dest}")
        self.assertEqual(dest.read_text(encoding="utf-8"), "existing-precious-data")
        cli._save_artifact(None, f"{art['id']} {dest} --force")
        self.assertIn("Hello", dest.read_text(encoding="utf-8"))

        # Tool summary formatting
        summary = cli._summarize_tool_result("render_molecules", {"status": "done", "result": {"artifact": art}})
        self.assertIn("/save", summary)

    def test_undo_redo_rewind_and_shortlist_preservation(self) -> None:
        from cagenesis.runtime.core import studio_agent, studio_shortlist, visitors
        from cagenesis.runtime.core.studio_schema import ChatRequest, ChatRewind

        replies = iter([
            {"role": "assistant", "content": "Turn 1 reply."},
            {"role": "assistant", "content": "Turn 2 reply."},
            {"role": "assistant", "content": "Edited turn 1 reply."},
        ])

        async def fake_completion(messages, enabled_tools=None, on_text=None):
            return next(replies)

        async def scenario():
            with patch.object(studio_agent, "configured", return_value=True), patch.object(studio_agent, "completion", side_effect=fake_completion):
                pub1 = studio_agent.start(ChatRequest(message="Prompt 1", language="en"))
                sid = pub1["id"]
                await studio_agent.ACTIVE[sid]
                s = studio_agent.SESSIONS[sid]
                studio_shortlist.upsert_item(visitors.owner(), {"smiles": "CCO", "label": "KeepMe", "tag": "lead"})
                msg1_id = studio_agent.public(s)["messages"][0]["id"]

                studio_agent.start(ChatRequest(session_id=sid, message="Prompt 2", language="en"))
                await studio_agent.ACTIVE[sid]
                self.assertEqual(len(studio_agent.public(s)["messages"]), 4)

                undone = studio_agent.undo(s, steps=1)
                self.assertEqual(len(undone["messages"]), 2)
                self.assertEqual(len(studio_shortlist.list_items(visitors.owner())), 1)

                redone = studio_agent.redo(s)
                self.assertEqual(len(redone["messages"]), 4)

                studio_agent.rewind(s, ChatRewind(message_id=msg1_id, new_message="Prompt 1 edited"))
                await studio_agent.ACTIVE[sid]
                ed = studio_agent.public(s)
                self.assertEqual(len(ed["messages"]), 2)
                self.assertIn("Edited turn 1", ed["messages"][1]["content"])
                self.assertEqual(len(studio_shortlist.list_items(visitors.owner())), 1)

        asyncio.run(scenario())


if __name__ == "__main__":
    unittest.main()

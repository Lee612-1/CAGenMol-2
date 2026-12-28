"""Adversarial regression tests for CAGenesis Agent Harness v3."""
import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from cagenesis.runtime.core import agent_admet, agent_decisions, agent_tools, agent_workflow, pocket_prep, studio_agent
from cagenesis.runtime.core.studio_schema import MolecularConstraints, TaskRequest


def _make_fake_pdb(path: Path):
    lines = [
        "ATOM      1  CA  GLY A  12      10.000  20.000  30.000  1.00 20.00           C\n",
        "ATOM      2  CA  GLN A  61      12.000  22.000  32.000  1.00 20.00           C\n",
        "ATOM      3  CA  GLY B  12      40.000  50.000  60.000  1.00 20.00           C\n",
        "HETATM  101  C1  GDP A 201       1.000   1.000   1.000  1.00 20.00           C\n",
        "HETATM  102  C2  GDP A 201       2.000   1.000   1.000  1.00 20.00           C\n",
        "HETATM  103  C3  GDP A 201       3.000   1.000   1.000  1.00 20.00           C\n",
        "HETATM  104  C4  GDP A 201       4.000   1.000   1.000  1.00 20.00           C\n",
        "HETATM  105  C5  GDP A 201       5.000   1.000   1.000  1.00 20.00           C\n",
        "HETATM  106  C6  GDP A 201       6.000   1.000   1.000  1.00 20.00           C\n",
        "HETATM  107  C7  GDP A 201       7.000   1.000   1.000  1.00 20.00           C\n",
        "HETATM  201  C1  6IC A 202      11.000  21.000  31.000  1.00 20.00           C\n",
        "HETATM  202  C2  6IC A 202      12.000  21.000  31.000  1.00 20.00           C\n",
        "HETATM  203  C3  6IC A 202      13.000  21.000  31.000  1.00 20.00           C\n",
        "HETATM  204  C4  6IC A 202      14.000  21.000  31.000  1.00 20.00           C\n",
        "HETATM  205  C5  6IC A 202      15.000  21.000  31.000  1.00 20.00           C\n",
        "HETATM  206  C6  6IC A 202      16.000  21.000  31.00 20.00           C\n",
        "ENDMDL\n",
        # Model 2 should be completely ignored by enumerate_ligands and _center_from_residues
        "ATOM      4  CA  GLY A  12      99.000  99.000  99.000  1.00 20.00           C\n",
        "HETATM  301  C1  6IC A 202      99.000  99.000  99.000  1.00 20.00           C\n",
        "END\n",
    ]
    path.write_text("".join(lines), encoding="utf-8")


class AgentHarnessV3Tests(unittest.TestCase):
    def test_repair_history_enforces_contiguous_tool_pairs(self):
        s = {
            "history": [
                {"role": "user", "content": "start"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "a", "arguments": "{}"}},
                        {"id": "c2", "type": "function", "function": {"name": "b", "arguments": "{}"}},
                    ],
                },
                {"role": "assistant", "content": "interleaved"},
                {"role": "tool", "tool_call_id": "c1", "content": '{"ok": true}'},
            ]
        }
        studio_agent.repair_history(s)
        roles = [(m["role"], m.get("tool_call_id")) for m in s["history"]]
        self.assertEqual(
            roles,
            [
                ("user", None),
                ("assistant", None),
                ("tool", "c1"),
                ("tool", "c2"),
                ("assistant", None),
            ],
        )
        self.assertIn("interrupted", s["history"][3]["content"])

    def test_multi_tool_ask_clarification_batch_safety(self):
        with tempfile.TemporaryDirectory() as td:
            old_store = studio_agent.STORE
            studio_agent.STORE = Path(td)
            try:
                # Case A: ask_clarification succeeds alongside sibling tool -> sibling skipped contiguously
                s = {
                    "id": "a" * 12,
                    "owner_id": "u1",
                    "status": "running",
                    "messages": [{"role": "user", "content": "design drug"}],
                    "history": [{"role": "user", "content": "design drug"}],
                    "events": [],
                    "input_revision": 1,
                    "allow_web": True,
                }
                replies_a = iter([
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "ask1",
                                "type": "function",
                                "function": {
                                    "name": "ask_clarification",
                                    "arguments": json.dumps({
                                        "question": "Which target?",
                                        "missing": ["target_name"],
                                    }),
                                },
                            },
                            {
                                "id": "sib1",
                                "type": "function",
                                "function": {"name": "get_capabilities", "arguments": "{}"},
                            },
                        ],
                    },
                    {"role": "assistant", "content": "Please specify the target."},
                ])
                with patch("cagenesis.runtime.core.studio_agent.completion", side_effect=lambda *a, **k: next(replies_a)), \
                     patch("cagenesis.runtime.core.studio_agent.auth.consume"):
                    asyncio.run(studio_agent.run(s))

                self.assertEqual(s["status"], "needs_input")
                self.assertTrue(agent_decisions.pending_question(s))
                tool_msgs = [m for m in s["history"] if m["role"] == "tool"]
                self.assertEqual([m["tool_call_id"] for m in tool_msgs], ["ask1", "sib1"])
                self.assertTrue(json.loads(tool_msgs[1]["content"]).get("skipped"))

                # Case B: ask_clarification fails validation -> does NOT stop, sibling tool executes
                s2 = {
                    "id": "b" * 12,
                    "owner_id": "u1",
                    "status": "running",
                    "messages": [{"role": "user", "content": "check capabilities"}],
                    "history": [{"role": "user", "content": "check capabilities"}],
                    "events": [],
                    "input_revision": 1,
                    "allow_web": True,
                }
                replies = iter([
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "badask",
                                "type": "function",
                                "function": {
                                    "name": "ask_clarification",
                                    "arguments": json.dumps({"question": "x", "missing": []}),
                                },
                            },
                            {
                                "id": "sib2",
                                "type": "function",
                                "function": {"name": "get_capabilities", "arguments": "{}"},
                            },
                        ],
                    },
                    {"role": "assistant", "content": "Capabilities checked."},
                ])
                with patch("cagenesis.runtime.core.studio_agent.completion", side_effect=lambda *a, **k: next(replies)), \
                     patch("cagenesis.runtime.core.studio_agent.auth.consume"):
                    asyncio.run(studio_agent.run(s2))

                self.assertEqual(s2["status"], "done")
                self.assertFalse(agent_decisions.pending_question(s2))
                t2 = {m["tool_call_id"]: json.loads(m["content"]) for m in s2["history"] if m["role"] == "tool"}
                self.assertIn("error", t2["badask"])
                self.assertIn("drugclip_ready", t2["sib2"])
            finally:
                studio_agent.STORE = old_store

    def test_selection_pruning_state_sig_and_continue_clears_stagnation(self):
        s = {"id": "c" * 12, "input_revision": 1}
        plan_args = agent_workflow.UpdatePlan(
            goal="Generate 2 drug-like molecules",
            steps=[agent_workflow.PlanStep(label="Generate", status="active")],
            constraints=MolecularConstraints(property_ranges={"mw": {"lo": 100, "hi": 500}}),
            target_count=2,
        )
        agent_workflow.update_plan(s, plan_args)
        s["workflow"]["source_jobs"] = ["1" * 12]

        fake_result = {
            "task": "de_novo",
            "request": {"task": "de_novo", "n": 2},
            "candidates": [
                {"rank": 1, "smiles": "CC(=O)Oc1ccccc1C(=O)O"},
                {"rank": 2, "smiles": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"},
            ],
        }
        with patch("cagenesis.runtime.core.studio_api.get_job", return_value={"id": "1" * 12}), \
             patch("cagenesis.runtime.core.studio_api.result_public", return_value=fake_result):
            last_sel = None
            for _ in range(70):
                out = agent_workflow.verify_candidates(s, agent_workflow.InspectCandidates(job_ids=["1" * 12]))
                last_sel = out["selection_id"]

        self.assertLessEqual(len(s["selections"]), 64)
        self.assertIn(last_sel, s["selections"])

        # state_sig remains stable across reinspection -> guard_recovery accepts matching state_sig
        s["workflow"]["assessment"]["satisfied"] = False
        sig1 = agent_workflow.assessment_signature(s["workflow"])
        s["workflow"]["review"] = {
            "selection_id": "stale_but_same_sig",
            "state_sig": sig1,
            "action": "continue_generation",
        }
        agent_decisions.guard_recovery(s["workflow"], TaskRequest(task="de_novo", n=4, pool_size=4))

        # New user turn ("继续") clears absorbing stagnation stop_reason
        s["workflow"]["recovery"] = {
            "attempts": [{"task": "de_novo", "family": "generate", "delivered": 0, "accepted": 0, "fitness": 0.0}],
            "consecutive_no_progress": 3,
            "stop_reason": "stagnation",
            "exhausted_budget": True,
        }
        s["input_revision"] = 2
        agent_workflow.update_plan(s, plan_args)
        rec = s["workflow"].get("recovery") or {}
        self.assertIsNone(rec.get("stop_reason"))
        self.assertEqual(rec.get("consecutive_no_progress"), 0)

    def test_prediction_origin_cannot_smuggle_into_verification(self):
        s = {"input_revision": 1}
        agent_workflow.update_plan(
            s,
            agent_workflow.UpdatePlan(
                goal="Find 1 molecule",
                steps=[agent_workflow.PlanStep(label="Gen", status="active")],
                constraints=MolecularConstraints(),
                target_count=1,
            ),
        )
        predict_job = {
            "task": "predict",
            "candidates": [{"rank": 1, "smiles": "CCO"}],
        }
        with patch("cagenesis.runtime.core.studio_api.get_job", return_value={"id": "2" * 12}), \
             patch("cagenesis.runtime.core.studio_api.result_public", return_value=predict_job):
            with self.assertRaises(ValueError):
                agent_workflow.verify_candidates(s, agent_workflow.InspectCandidates(job_ids=["2" * 12]))

    def test_pocket_prep_fail_closed_identity_and_residues(self):
        with tempfile.TemporaryDirectory() as td:
            pdb = Path(td) / "test.pdb"
            _make_fake_pdb(pdb)
            ligs = pocket_prep.enumerate_ligands(str(pdb))
            # Model 2 must be ignored, non-cofactor 6IC ranked ahead of cofactor GDP
            self.assertEqual(len(ligs), 2)
            self.assertEqual(ligs[0]["resname"], "6IC")
            self.assertEqual(ligs[0]["n_heavy"], 6)
            self.assertEqual(ligs[1]["resname"], "GDP")
            self.assertTrue(ligs[1]["is_cofactor"])

            # Explicit wrong chain must fail closed (location_mismatch)
            chosen, basis = pocket_prep._resolve_ligand_choice(
                ligs, pdb_id="7RPZ", lig_resname="6IC", lig_chain="B", lig_resseq=None
            )
            self.assertIsNone(chosen)
            self.assertEqual(basis, "location_mismatch")

            # Unqualified residue present on both A and B must fail closed
            with self.assertRaises(ValueError):
                pocket_prep._center_from_residues(str(pdb), ["12"])

            # Malformed syntax fails closed
            with self.assertRaises(ValueError):
                pocket_prep._center_from_residues(str(pdb), ["A:12;DROP"])

            # Missing residue fails closed
            with self.assertRaises(ValueError):
                pocket_prep._center_from_residues(str(pdb), ["A:999"])

            # Explicit chain residues succeed accurately using model 0 only
            center, matched = pocket_prep._center_from_residues(str(pdb), ["A:12", "A:61"])
            self.assertEqual(matched, ["A:12", "A:61"])
            self.assertAlmostEqual(center[0], 11.0, places=3)
            self.assertAlmostEqual(center[1], 21.0, places=3)
            self.assertAlmostEqual(center[2], 31.0, places=3)

    def test_offline_policy_stage1_compaction_and_admet_batching(self):
        # 1. Offline mode hides EVERY web tool
        offline_names = {s["function"]["name"] for s in agent_tools.schemas(allow_web=False)}
        for name in agent_tools.WEB_TOOLS:
            self.assertNotIn(name, offline_names, f"Web tool {name} leaked into offline schemas")

        # 2. Stage-1 compaction compacts bulky older tool outputs while preserving latest 4 verbatim
        history = [{"role": "user", "content": "long multi-step run"}]
        for i in range(6):
            cid = f"call_{i}"
            history.append({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": cid, "type": "function", "function": {"name": "search_pdb", "arguments": "{}"}}],
            })
            payload = {"status": "ok", "entries": [{"pdb_id": f"1AB{j}", "title": "X" * 200} for j in range(12)]}
            history.append({"role": "tool", "tool_call_id": cid, "content": json.dumps(payload)})
        windowed = studio_agent.context_window(history, max_chars=24000)
        tool_msgs = [m for m in windowed if m["role"] == "tool"]
        self.assertEqual(len(tool_msgs), 6)
        # First 2 older tool responses compacted to digest; last 4 kept rich
        self.assertTrue(json.loads(tool_msgs[0]["content"]).get("compacted"))
        self.assertTrue(json.loads(tool_msgs[1]["content"]).get("compacted"))
        self.assertNotIn("compacted", json.loads(tool_msgs[5]["content"]))

        # 3. 64-candidate job batches cleanly into two 32-molecule ADMET pages
        rows64 = [{"rank": i + 1, "smiles": "C" * (i + 1) + "O"} for i in range(64)]
        with patch("cagenesis.runtime.core.studio_api.get_job", return_value={"id": "3" * 12}), \
             patch("cagenesis.runtime.core.studio_api.result_public", return_value={"candidates": rows64}):
            b1 = agent_admet.collect_inputs(["3" * 12], [], offset=0, limit=32)
            b2 = agent_admet.collect_inputs(["3" * 12], [], offset=32, limit=32)
            b3 = agent_admet.collect_inputs(["3" * 12], [], skip_smiles=set(b1.keys()), offset=0, limit=32)
        self.assertEqual(len(b1), 32)
        self.assertEqual(len(b2), 32)
        self.assertTrue(set(b1.keys()).isdisjoint(set(b2.keys())))
        self.assertEqual(set(b3.keys()), set(b2.keys()))

        # 4. Cancellable chem tool signature contract
        import inspect
        from cagenesis.runtime.core import agent_chem_tools
        self.assertIn("cancel", inspect.signature(agent_chem_tools.dock_candidates).parameters)

    def test_sse_stream_allows_long_tokenized_reports_under_wire_budget(self):
        import httpx
        # Simulate 1400 OpenAI SSE events (~350 KB wire framing, ~2800 chars content)
        chunk_tpl = 'data: {"id":"chatcmpl-1234567890abcdef","object":"chat.completion.chunk","created":1798463894,"model":"gpt-6.2-sol","choices":[{"index":0,"delta":{"content":"药物"},"finish_reason":null}]}\n\n'
        done_ev = 'data: {"id":"chatcmpl-1234567890abcdef","object":"chat.completion.chunk","created":1798463894,"model":"gpt-6.2-sol","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
        body = (chunk_tpl * 1400 + done_ev).encode("utf-8")
        self.assertGreater(len(body), 262144)

        async def _run():
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(lambda req: httpx.Response(200, content=body, headers={"content-type": "text/event-stream"}))
            ) as client:
                resp = await studio_agent.stream_completion(client, "https://example.test/v1/chat/completions", {}, "k")
                return resp.json()["choices"][0]["message"]["content"]

        text = asyncio.run(_run())
        self.assertEqual(len(text), 2800)

    def test_followup_qa_after_completed_workflow_is_never_hijacked(self):
        s = {
            "id": "d" * 12,
            "owner_id": "alice",
            "status": "running",
            "input_revision": 3,
            "language": "zh",
            "history": [
                {"role": "user", "content": "设计 4 个 KRAS G12D 分子"},
                {"role": "user", "content": "mrtx1133是药物吗"},
            ],
            "messages": [{"role": "user", "content": "mrtx1133是药物吗"}],
            "events": [],
            "workflow": {
                "goal": "KRAS G12D 设计",
                "status": "verified",
                "target_count": 4,
                "input_revision": 2,
                "steps": [{"label": "生成并筛选", "status": "done"}],
                "assessment": {"delivered": 4, "target": 4, "missing": 0, "satisfied": True},
                "constraints": {},
                "source_jobs": ["1" * 12],
            },
        }
        self.assertFalse(agent_workflow.needs_more(s))
        real_answer = "MRTX1133 是临床研究阶段的 KRAS G12D 选择性非共价抑制剂，目前尚未获批上市。"
        with patch.object(studio_agent, "completion", new=AsyncMock(return_value={"role": "assistant", "content": real_answer})), \
             patch.object(studio_agent, "save"):
            asyncio.run(studio_agent.run(s))
        self.assertEqual(s["status"], "done")
        self.assertEqual(s["messages"][-1]["content"], real_answer)
        self.assertEqual(s["workflow"]["status"], "verified")


if __name__ == "__main__":
    unittest.main()

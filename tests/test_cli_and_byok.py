"""Unit tests for CAGenesis BYOK settings, CLI commands, and local Studio config security."""
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from cagenesis import cli, settings as cg_settings


class ByokSettingsAndCliTests(unittest.TestCase):
    def test_byok_has_zero_builtin_key_or_url_defaults(self):
        with tempfile.TemporaryDirectory() as td:
            clean_env = {
                k: v for k, v in os.environ.items()
                if not k.startswith(("CAGENESIS_", "CAGEN_LLM_", "OPENAI_"))
            }
            clean_env["CAGENESIS_HOME"] = td
            with patch.dict(os.environ, clean_env, clear=True):
                cfg = cg_settings.resolve_llm_config()
                self.assertFalse(cfg.configured)
                self.assertEqual(cfg.api_key, "")
                self.assertEqual(cfg.base_url, "")
                self.assertEqual(cfg.model, "")

                # Running single-shot CLI without BYOK config fails cleanly with exit code 2
                rc = cli.main(["run", "Design a KRAS G12D inhibitor"])
                self.assertEqual(rc, 2)

    def test_save_and_reload_toml_with_0600_permissions_and_masking(self):
        with tempfile.TemporaryDirectory() as td:
            clean_env = {
                k: v for k, v in os.environ.items()
                if not k.startswith(("CAGENESIS_", "CAGEN_LLM_", "OPENAI_"))
            }
            clean_env["CAGENESIS_HOME"] = td
            with patch.dict(os.environ, clean_env, clear=True):
                saved = cg_settings.save_user_config(
                    base_url="https://api.example.org/v1/",
                    api_key="sk-test-1234567890abcdef",
                    model="gpt-4o",
                    reasoning_effort="low",
                )
                self.assertTrue(saved.configured)
                self.assertEqual(saved.base_url, "https://api.example.org/v1")
                self.assertEqual(saved.base_host, "api.example.org")
                self.assertEqual(saved.model, "gpt-4o")
                self.assertEqual(saved.reasoning_effort, "low")

                pub = saved.public_dict()
                self.assertTrue(pub["has_api_key"])
                self.assertNotIn("1234567890", pub["api_key_hint"])
                self.assertTrue(pub["api_key_hint"].startswith("sk-t"))
                self.assertTrue(pub["api_key_hint"].endswith("cdef"))

                cfg_path = Path(td) / "config.toml"
                self.assertTrue(cfg_path.is_file())
                mode = stat.S_IMODE(cfg_path.stat().st_mode)
                self.assertEqual(mode, 0o600)

                # Invalid URL scheme must fail closed
                with self.assertRaises(ValueError):
                    cg_settings.save_user_config(base_url="ftp://bad.example")

    def test_local_studio_config_api_masks_key_and_blocks_cross_origin_writes(self):
        with tempfile.TemporaryDirectory() as td:
            clean_env = {
                k: v for k, v in os.environ.items()
                if not k.startswith(("CAGENESIS_", "CAGEN_LLM_", "OPENAI_"))
            }
            clean_env["CAGENESIS_HOME"] = td
            clean_env["CAGEN_AUTH_ENABLED"] = "0"
            clean_env["CAGEN_SHARED"] = "0"
            with patch.dict(os.environ, clean_env, clear=True):
                from cagenesis.runtime.app import app
                client = TestClient(app)

                # Cross-origin write must be rejected (403)
                r_bad = client.post(
                    "/api/studio/config",
                    json={"base_url": "https://evil.example/v1", "api_key": "sk-evil", "model": "x"},
                    headers={"Origin": "https://evil.example"},
                )
                self.assertEqual(r_bad.status_code, 403)

                # Local origin write succeeds and never returns raw key
                r_ok = client.post(
                    "/api/studio/config",
                    json={"base_url": "https://api.example.org/v1", "api_key": "sk-local-secret-9999", "model": "deepseek-chat"},
                    headers={"Origin": "http://127.0.0.1:8000"},
                )
                self.assertEqual(r_ok.status_code, 200)
                body = r_ok.json()
                self.assertTrue(body["configured"])
                self.assertNotIn("sk-local-secret-9999", str(body))
                self.assertEqual(body["model"], "deepseek-chat")

                # GET /api/studio/config also masks key
                r_get = client.get("/api/studio/config")
                self.assertEqual(r_get.status_code, 200)
                self.assertNotIn("sk-local-secret-9999", r_get.text)

                # Meta reflects standalone mode & active BYOK config
                r_meta = client.get("/api/studio/meta")
                self.assertEqual(r_meta.status_code, 200)
                meta = r_meta.json()
                self.assertTrue(meta["standalone"])
                self.assertTrue(meta["agent_ready"])
                self.assertEqual(meta["llm_model"], "deepseek-chat")


if __name__ == "__main__":
    unittest.main()

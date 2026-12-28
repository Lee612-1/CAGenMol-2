"""User-owned BYOK configuration and local paths for CAGenesis.

Configuration resolution priority (highest first):
  1. Explicit environment variables (`CAGENESIS_*`, legacy `CAGEN_LLM_*`, or `OPENAI_*`)
  2. User config file (`~/.cagenesis/config.toml`, mode 0600)

CAGenesis never ships, bundles, or defaults to any API key or private relay URL.
Users supply their own OpenAI-compatible API key, base URL, and model name.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
from typing import Any, Dict, Optional
import urllib.parse
import uuid


def config_dir() -> Path:
    override = os.environ.get("CAGENESIS_HOME", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cagenesis"


def config_file() -> Path:
    return config_dir() / "config.toml"


def default_workspace() -> Path:
    override = (
        os.environ.get("CAGENESIS_WORKSPACE")
        or os.environ.get("CAGEN_WORK_ROOT")
        or ""
    ).strip()
    if override:
        return Path(override).expanduser()
    return config_dir() / "workspace"


def default_models_dir() -> Path:
    return config_dir() / "models"


def _parse_simple_toml(text: str) -> Dict[str, Dict[str, str]]:
    """Minimal zero-dependency TOML reader for flat [section] key = 'value' files."""
    try:
        import tomllib  # Python 3.11+
        raw = tomllib.loads(text)
        out: Dict[str, Dict[str, str]] = {}
        for sec, val in raw.items():
            if isinstance(val, dict):
                out[sec] = {str(k): str(v) for k, v in val.items() if v is not None}
        return out
    except ImportError:
        pass

    sections: Dict[str, Dict[str, str]] = {}
    current = ""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1].strip()
            sections.setdefault(current, {})
            continue
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            val = val[1:-1].replace('\\"', '"').replace("\\\\", "\\")
        sections.setdefault(current, {})[key] = val
    return sections


def _toml_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ").replace("\r", "")


def load_file_config() -> Dict[str, Dict[str, str]]:
    path = config_file()
    if not path.is_file():
        return {}
    try:
        return _parse_simple_toml(path.read_text(encoding="utf-8"))
    except OSError:
        return {}


def _validate_base_url(url: str) -> str:
    cleaned = (url or "").strip().rstrip("/")
    if not cleaned:
        return ""
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Base URL must start with http:// or https:// and include a host (e.g. https://api.openai.com/v1)")
    return cleaned


def mask_api_key(key: str) -> str:
    s = (key or "").strip()
    if not s:
        return ""
    if len(s) <= 8:
        return "*" * len(s)
    return f"{s[:4]}...{s[-4:]}"


@dataclass(frozen=True)
class LLMConfig:
    api_key: str
    base_url: str
    model: str
    reasoning_effort: str = ""
    fallback_url: str = ""

    @property
    def configured(self) -> bool:
        return bool(self.api_key and self.base_url and self.model)

    @property
    def base_host(self) -> str:
        if not self.base_url:
            return ""
        return urllib.parse.urlparse(self.base_url).netloc

    def public_dict(self) -> Dict[str, Any]:
        return {
            "configured": self.configured,
            "has_api_key": bool(self.api_key),
            "api_key_hint": mask_api_key(self.api_key),
            "base_url": self.base_url,
            "base_host": self.base_host,
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "config_path": str(config_file()),
            "workspace": str(default_workspace()),
        }


def resolve_llm_config() -> LLMConfig:
    file_cfg = load_file_config()
    llm_sec = file_cfg.get("llm") or {}

    api_key = (
        os.environ.get("CAGENESIS_API_KEY")
        or os.environ.get("CAGEN_LLM_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or llm_sec.get("api_key")
        or ""
    ).strip()

    base_url = (
        os.environ.get("CAGENESIS_BASE_URL")
        or os.environ.get("CAGEN_LLM_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or llm_sec.get("base_url")
        or ""
    ).strip().rstrip("/")

    model = (
        os.environ.get("CAGENESIS_MODEL")
        or os.environ.get("CAGEN_LLM_MODEL")
        or llm_sec.get("model")
        or ""
    ).strip()

    reasoning = (
        os.environ.get("CAGENESIS_REASONING_EFFORT")
        or os.environ.get("CAGEN_LLM_REASONING_EFFORT")
        or llm_sec.get("reasoning_effort")
        or ""
    ).strip()

    fallback = (
        os.environ.get("CAGENESIS_FALLBACK_URL")
        or os.environ.get("CAGEN_LLM_FALLBACK_URL")
        or llm_sec.get("fallback_url")
        or ""
    ).strip().rstrip("/")

    return LLMConfig(
        api_key=api_key,
        base_url=base_url,
        model=model,
        reasoning_effort=reasoning,
        fallback_url=fallback,
    )


def save_user_config(
    *,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
    generator_ckpt: Optional[str] = None,
    qvina: Optional[str] = None,
    drugclip_ckpt: Optional[str] = None,
    drugclip_dict_dir: Optional[str] = None,
    drugclip_repo: Optional[str] = None,
    clear_api_key: bool = False,
) -> LLMConfig:
    """Persist user BYOK configuration to ~/.cagenesis/config.toml (mode 0600) and refresh env."""
    existing = load_file_config()
    llm_sec = dict(existing.get("llm") or {})
    paths_sec = dict(existing.get("paths") or {})

    if clear_api_key:
        llm_sec.pop("api_key", None)
    elif api_key is not None and api_key.strip():
        llm_sec["api_key"] = api_key.strip()

    if base_url is not None:
        validated = _validate_base_url(base_url)
        if validated:
            llm_sec["base_url"] = validated
        else:
            llm_sec.pop("base_url", None)

    if model is not None:
        m = model.strip()
        if m:
            if len(m) > 120 or not re.fullmatch(r"[A-Za-z0-9._:/-]+", m):
                raise ValueError("Invalid model name")
            llm_sec["model"] = m
        else:
            llm_sec.pop("model", None)

    if reasoning_effort is not None:
        re_val = reasoning_effort.strip().lower()
        if re_val in ("", "none"):
            llm_sec.pop("reasoning_effort", None)
        elif re_val in ("low", "medium", "high"):
            llm_sec["reasoning_effort"] = re_val
        else:
            raise ValueError("reasoning_effort must be one of: low, medium, high, or empty")

    for k, v in (
        ("generator_ckpt", generator_ckpt),
        ("qvina", qvina),
        ("drugclip_ckpt", drugclip_ckpt),
        ("drugclip_dict_dir", drugclip_dict_dir),
        ("drugclip_repo", drugclip_repo),
    ):
        if v is not None:
            cleaned = v.strip()
            if cleaned:
                paths_sec[k] = cleaned
            else:
                paths_sec.pop(k, None)

    lines = [
        "# CAGenesis local configuration (BYOK — never commit this file)",
        "",
        "[llm]",
    ]
    for k in ("base_url", "api_key", "model", "reasoning_effort", "fallback_url"):
        if llm_sec.get(k):
            lines.append(f'{k} = "{_toml_escape(llm_sec[k])}"')
    if paths_sec:
        lines += ["", "[paths]"]
        for k, v in sorted(paths_sec.items()):
            lines.append(f'{k} = "{_toml_escape(v)}"')
    lines.append("")

    dest = config_file()
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        dest.parent.chmod(0o700)
    except OSError:
        pass
    tmp = dest.with_suffix(f".{uuid.uuid4().hex[:6]}.tmp")
    try:
        tmp.write_text("\n".join(lines), encoding="utf-8")
        tmp.chmod(0o600)
        os.replace(tmp, dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise

    # Mirror immediately into current process env so CLI & Studio take effect without restart
    env_updates = {
        "CAGENESIS_API_KEY": llm_sec.get("api_key", ""),
        "CAGEN_LLM_API_KEY": llm_sec.get("api_key", ""),
        "CAGENESIS_BASE_URL": llm_sec.get("base_url", ""),
        "CAGEN_LLM_BASE_URL": llm_sec.get("base_url", ""),
        "CAGENESIS_MODEL": llm_sec.get("model", ""),
        "CAGEN_LLM_MODEL": llm_sec.get("model", ""),
        "CAGENESIS_REASONING_EFFORT": llm_sec.get("reasoning_effort", ""),
        "CAGEN_LLM_REASONING_EFFORT": llm_sec.get("reasoning_effort", ""),
    }
    for ek, ev in env_updates.items():
        if ev:
            os.environ[ek] = ev
        else:
            os.environ.pop(ek, None)

    path_env_map = {
        "generator_ckpt": ("CAGENESIS_CKPT", "CAGEN_GENERATOR_CKPT"),
        "qvina": ("CAGENESIS_QVINA", "CAGEN_QVINA"),
        "drugclip_ckpt": ("CAGEN_DRUGCLIP_CKPT",),
        "drugclip_dict_dir": ("CAGEN_DRUGCLIP_DICT_DIR",),
        "drugclip_repo": ("DRUGCLIP_REPO",),
    }
    for pk, ekeys in path_env_map.items():
        if paths_sec.get(pk):
            for ek in ekeys:
                os.environ[ek] = paths_sec[pk]

    return resolve_llm_config()


def apply_config_to_env() -> None:
    """Populate default env vars from ~/.cagenesis/config.toml without overriding explicit env vars."""
    cfg = load_file_config()
    llm_sec = cfg.get("llm") or {}
    paths_sec = cfg.get("paths") or {}

    if llm_sec.get("api_key") and not (
        os.environ.get("CAGENESIS_API_KEY") or os.environ.get("CAGEN_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
    ):
        os.environ["CAGEN_LLM_API_KEY"] = llm_sec["api_key"]
    if llm_sec.get("base_url") and not (
        os.environ.get("CAGENESIS_BASE_URL") or os.environ.get("CAGEN_LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
    ):
        os.environ["CAGEN_LLM_BASE_URL"] = llm_sec["base_url"]
    if llm_sec.get("model") and not (
        os.environ.get("CAGENESIS_MODEL") or os.environ.get("CAGEN_LLM_MODEL")
    ):
        os.environ["CAGEN_LLM_MODEL"] = llm_sec["model"]
    if llm_sec.get("reasoning_effort") and not (
        os.environ.get("CAGENESIS_REASONING_EFFORT") or os.environ.get("CAGEN_LLM_REASONING_EFFORT")
    ):
        os.environ["CAGEN_LLM_REASONING_EFFORT"] = llm_sec["reasoning_effort"]

    for pk, ek in (
        ("generator_ckpt", "CAGEN_GENERATOR_CKPT"),
        ("qvina", "CAGEN_QVINA"),
        ("drugclip_ckpt", "CAGEN_DRUGCLIP_CKPT"),
        ("drugclip_dict_dir", "CAGEN_DRUGCLIP_DICT_DIR"),
        ("drugclip_repo", "DRUGCLIP_REPO"),
    ):
        if paths_sec.get(pk) and not os.environ.get(ek):
            os.environ[ek] = paths_sec[pk]

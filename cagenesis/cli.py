"""Codex-style CLI for CAGenesis — Autonomous Molecular Design Agent.

Usage:
  cagenesis                         Start an interactive terminal session (REPL)
  cagenesis run "<goal>"            Run a single autonomous design turn
  cagenesis studio                  Launch the local visual Studio UI (no login)
  cagenesis init                    Configure your OpenAI-compatible API key & Base URL (BYOK)
  cagenesis download-weights        Download the frozen CAGenMol-2 80M checkpoint from Hugging Face
  cagenesis doctor                  Inspect GPU, weights, RDKit, docking, ADMET, Boltz-2, and API config
"""
from __future__ import annotations

import argparse
import asyncio
import atexit
import getpass
import json
import os
from pathlib import Path
import shlex
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from . import __version__
from .settings import (
    apply_config_to_env,
    config_file,
    default_models_dir,
    default_workspace,
    resolve_llm_config,
    save_user_config,
)

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
_DOC_EXTS = {".pdf", ".doc", ".docx", ".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".sdf", ".mol", ".smi"}

# Optional Rich TUI support (graceful ANSI fallback if Rich is not installed)
try:
    from rich.console import Console
    from rich.markdown import Markdown
    from rich.panel import Panel
    from rich.table import Table
    _HAS_RICH = True
    _CONSOLE = Console()
except ImportError:
    _HAS_RICH = False
    _CONSOLE = None  # type: ignore[assignment]


def _print(text: str = "", style: str = "") -> None:
    if _HAS_RICH and _CONSOLE is not None:
        _CONSOLE.print(text, style=style or None)
    else:
        print(text, flush=True)


def _detect_gpu_label() -> str:
    try:
        import subprocess
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            timeout=2,
            text=True,
        ).strip()
        if out:
            first = out.splitlines()[0].strip()
            return first
    except Exception:
        pass
    return "CPU only (no NVIDIA GPU detected)"


def _summarize_tool_result(name: str, ev: Dict[str, Any]) -> str:
    if ev.get("status") == "error":
        return f"error: {str(ev.get('error') or 'failed')[:110]}"
    res = ev.get("result") or {}
    if name == "search_literature":
        return f"{res.get('count', 0)} papers (total hits {res.get('total_hits', '?')})"
    if name == "read_paper_fulltext":
        return f"{res.get('pmcid', '')} · {len(res.get('sections') or [])} sections, {len(res.get('tables') or [])} tables"
    if name == "search_disease_targets":
        return f"{len(res.get('targets') or res.get('clinical_drugs') or [])} records"
    if name == "search_clinical_trials":
        return f"{res.get('count', 0)} trials"
    if name == "check_prior_art":
        return f"{res.get('novelty_status', 'checked')} · {res.get('hit_count', 0)} PubChem hits"
    if name == "search_pdb":
        return f"{len(res.get('results') or [])} structures"
    if name == "inspect_pdb":
        lig = (res.get("recommended_ligand") or {}).get("resname") or "none"
        return f"{res.get('pdb_id', '')} · ligand {lig}"
    if name == "prepare_pocket":
        tag = "reused" if res.get("reused") else "encoded"
        return f"{res.get('key', '')} ({res.get('pocket_id', '')}, {tag})"
    if name == "lookup_compound":
        return f"{str(res.get('smiles') or '')[:38]}"
    if name == "run_cagenmol":
        jid = ev.get("job_id") or res.get("job_id") or ""
        return f"job {jid}"
    if name == "dock_candidates":
        rows = res.get("results") or []
        best = min((r["qvina"] for r in rows if r.get("qvina") is not None), default=None)
        return f"{len(rows)} poses" + (f" · best QVina {best:.2f} kcal/mol" if best is not None else "")
    if name == "compare_selectivity":
        rows = res.get("results") or []
        best = min((r["delta_ddg"] for r in rows if r.get("delta_ddg") is not None), default=None)
        return f"{len(rows)} ligands" + (f" · best ΔΔG {best:+.2f} kcal/mol" if best is not None else "")
    if name == "assess_synthesizability":
        return f"{len(res.get('results') or [])} molecules assessed"
    if name == "predict_admet":
        return f"{len(res.get('results') or [])} molecules profiled"
    if name == "run_boltz2_validation":
        return f"{len(res.get('results') or [])} co-foldings"
    if name == "update_plan":
        return f"plan updated ({len((res.get('steps') or []))} steps)"
    if name == "inspect_candidates":
        return f"verified {res.get('delivered', 0)}/{res.get('target', '?')} passing"
    if name in ("render_molecules", "plot_properties", "export_deliverable"):
        art = res.get("artifact") or {}
        if art.get("filename"):
            return f"{art['filename']} (id={art.get('id', '?')}; use /save {art.get('id', 'latest')})"
        return "artifact ready"
    if name == "import_molecules":
        return f"{res.get('valid_count', 0)}/{res.get('total_parsed', 0)} valid molecules imported"
    return "ok"


def cmd_init(_args: argparse.Namespace) -> int:
    """Interactive BYOK setup wizard writing ~/.cagenesis/config.toml (mode 0600)."""
    apply_config_to_env()
    cur = resolve_llm_config()
    _print("\nCAGenesis Setup (BYOK — Bring Your Own API Key)", style="bold cyan")
    _print(f"Config file: {config_file()} (stored locally with 0600 permissions)\n", style="dim")
    _print("Provide any OpenAI-compatible chat completions endpoint (e.g. OpenAI, DeepSeek, OpenRouter, vLLM, Ollama).")

    def ask(prompt: str, default: str = "", secret: bool = False) -> str:
        suffix = f" [{default}]" if default and not secret else (" [configured — Enter to keep]" if default and secret else "")
        raw = getpass.getpass(f"  {prompt}{suffix}: ") if secret else input(f"  {prompt}{suffix}: ")
        val = raw.strip()
        return val if val else default

    try:
        base_url = ask("API Base URL (e.g. https://api.openai.com/v1)", cur.base_url)
        api_key_in = ask("API Key", cur.api_key, secret=True)
        model = ask("Model Name (e.g. gpt-4o, deepseek-chat)", cur.model)
        reasoning = ask("Reasoning Effort (optional: low / medium / high / leave blank)", cur.reasoning_effort)
        ckpt_default = os.environ.get("CAGENESIS_CKPT") or os.environ.get("CAGEN_GENERATOR_CKPT") or ""
        ckpt = ask("CAGenMol-2 Checkpoint Path (optional; run `cagenesis download-weights` later)", ckpt_default)
    except (KeyboardInterrupt, EOFError):
        _print("\nSetup cancelled.", style="yellow")
        return 1

    try:
        saved = save_user_config(
            api_key=api_key_in if api_key_in != cur.api_key else None,
            base_url=base_url,
            model=model,
            reasoning_effort=reasoning,
            generator_ckpt=ckpt or None,
        )
    except ValueError as exc:
        _print(f"\nConfiguration error: {exc}", style="bold red")
        return 1

    if saved.configured:
        _print(f"\nSaved to {config_file()}", style="bold green")
        _print(f"  Endpoint : {saved.base_url}")
        _print(f"  Model    : {saved.model}")
        _print(f"  API Key  : {saved.public_dict()['api_key_hint']}")
        _print("\nNext steps:")
        _print("  cagenesis              # start interactive terminal agent")
        _print("  cagenesis studio       # launch local Studio visual interface")
        return 0
    _print("\nSaved partial configuration, but API key, Base URL, and Model are all required for the agent.", style="yellow")
    return 1


def cmd_download_weights(args: argparse.Namespace) -> int:
    """Download the frozen 80M CAGenMol-2 checkpoint from Hugging Face."""
    dest = Path(args.dir).expanduser() if args.dir else default_models_dir()
    dest.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        _print("huggingface_hub is required: pip install huggingface_hub", style="bold red")
        return 1
    _print(f"Downloading lyt12/CAGenMol-2 weights into {dest} ...", style="cyan")
    snapshot_download("lyt12/CAGenMol-2", local_dir=str(dest))
    ckpts = sorted(dest.rglob("*.ckpt"))
    if ckpts:
        save_user_config(generator_ckpt=str(ckpts[0]))
        _print(f"Checkpoint ready and linked in {config_file()}: {ckpts[0]}", style="bold green")
    else:
        _print(f"Download complete in {dest}.", style="green")
    return 0


def cmd_doctor(_args: argparse.Namespace) -> int:
    """Diagnose local scientific dependencies, weights, GPU, and BYOK API config."""
    apply_config_to_env()
    from .runtime.core.config import settings
    from .runtime.core.pocket_client import PocketClient

    llm = resolve_llm_config()
    rows: List[tuple[str, str, str]] = []

    def check_import(pkg: str, label: str) -> None:
        try:
            mod = __import__(pkg)
            ver = getattr(mod, "__version__", "installed")
            rows.append((label, "OK", str(ver)))
        except Exception:
            rows.append((label, "MISSING", f"not installed ({pkg})"))

    rows.append(("Python", "OK", f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"))
    rows.append(("GPU", "OK" if "NVIDIA" in _detect_gpu_label() else "INFO", _detect_gpu_label()))
    check_import("rdkit", "RDKit")
    check_import("torch", "PyTorch")
    check_import("safe", "SAFE-mol")
    check_import("fastapi", "FastAPI")

    ckpt = settings.paths.generator_ckpt
    rows.append((
        "CAGenMol-2 Checkpoint",
        "OK" if ckpt.is_file() else "MISSING",
        str(ckpt) if ckpt.is_file() else "Run `cagenesis download-weights` or set CAGENESIS_CKPT",
    ))

    dc_up = PocketClient().ping()
    dc_ready = settings.paths.drugclip_ckpt.is_file() and settings.paths.drugclip_repo.is_dir()
    rows.append((
        "DrugCLIP Pocket Encoder",
        "OK" if (dc_up or dc_ready) else "OPTIONAL",
        "service online" if dc_up else (str(settings.paths.drugclip_ckpt) if dc_ready else "optional (for 3D pocket encoding)"),
    ))

    qv = settings.paths.qvina
    ob = shutil.which("obabel")
    rows.append((
        "QuickVina 2 + Open Babel",
        "OK" if (qv.is_file() and ob) else "OPTIONAL",
        f"{qv} + {ob}" if (qv.is_file() and ob) else "optional (for 3D docking & ΔΔG selectivity)",
    ))

    admet_py = os.environ.get("CAGEN_ADMET_PYTHON", "")
    rows.append((
        "ADMET-AI Worker",
        "OK" if (admet_py and Path(admet_py).is_file()) else "OPTIONAL",
        admet_py if admet_py else "optional (set CAGEN_ADMET_ENABLED=1 & CAGEN_ADMET_PYTHON)",
    ))

    boltz_bin = os.environ.get("CAGEN_BOLTZ2_BIN") or shutil.which("boltz") or ""
    rows.append((
        "Boltz-2 Co-Folding",
        "OK" if (boltz_bin and Path(boltz_bin).is_file()) else "OPTIONAL",
        boltz_bin if boltz_bin else "optional (set CAGEN_BOLTZ2_ENABLED=1 & CAGEN_BOLTZ2_BIN)",
    ))

    rows.append((
        "BYOK Coordinator API",
        "OK" if llm.configured else "NOT SET",
        f"{llm.model} @ {llm.base_host} ({llm.public_dict()['api_key_hint']})"
        if llm.configured
        else "Run `cagenesis init` or set CAGENESIS_API_KEY + CAGENESIS_BASE_URL + CAGENESIS_MODEL",
    ))
    rows.append(("Workspace", "OK", str(default_workspace())))

    if _HAS_RICH and _CONSOLE is not None:
        tbl = Table(title=f"CAGenesis Doctor (v{__version__})", show_lines=False)
        tbl.add_column("Component", style="bold")
        tbl.add_column("Status", width=10)
        tbl.add_column("Detail")
        color_map = {"OK": "green", "INFO": "cyan", "OPTIONAL": "yellow", "MISSING": "red", "NOT SET": "red"}
        for name, st, detail in rows:
            tbl.add_row(name, f"[{color_map.get(st, 'white')}]{st}[/]", detail)
        _CONSOLE.print(tbl)
    else:
        print(f"CAGenesis Doctor (v{__version__})")
        for name, st, detail in rows:
            print(f"  [{st:8s}] {name:26s} {detail}")
    return 0


def _setup_readline_history() -> None:
    try:
        import readline
    except Exception:
        return
    hist_path = config_file().parent / "history"
    try:
        hist_path.parent.mkdir(parents=True, exist_ok=True)
        if hist_path.exists():
            readline.read_history_file(str(hist_path))
        readline.set_history_length(500)
    except Exception:
        pass

    def _persist() -> None:
        try:
            hist_path.parent.mkdir(parents=True, exist_ok=True)
            readline.write_history_file(str(hist_path))
            os.chmod(hist_path, 0o600)
        except Exception:
            pass

    atexit.register(_persist)


def _attach_local_file(path_str: str) -> Tuple[str, Dict[str, Any]]:
    """Attach a local image or document/chemical file to the current owner store."""
    os.environ["CAGEN_AUTH_ENABLED"] = "0"
    os.environ["CAGEN_SHARED"] = "0"
    path = Path(path_str).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"File not found: {path}")
    ext = path.suffix.lower()
    if ext in _IMAGE_EXTS:
        from .runtime.core import agent_images
        rec = agent_images.store_local_image(path)
        return "image", rec
    if ext in _DOC_EXTS:
        from .runtime.core import agent_documents
        agent_documents.initialize()
        rec = agent_documents.store_local_document(path)
        return "document", rec
    raise ValueError(
        f"Unsupported file type '{ext}'. Supported: images ({', '.join(sorted(_IMAGE_EXTS))}) "
        f"or documents/molecules ({', '.join(sorted(_DOC_EXTS))})."
    )


def _ensure_session_loaded(session_id: Optional[str]) -> Dict[str, Any]:
    os.environ["CAGEN_AUTH_ENABLED"] = "0"
    os.environ["CAGEN_SHARED"] = "0"
    from .runtime.core import studio_agent
    if not session_id:
        raise ValueError("No active session yet.")
    return studio_agent.get_session(session_id)


def _show_artifacts(session_id: Optional[str]) -> None:
    try:
        s = _ensure_session_loaded(session_id)
    except Exception as exc:
        _print(str(exc), style="yellow")
        return
    arts = s.get("artifacts") or []
    if not arts:
        _print("No generated figures or deliverables in this session yet.", style="dim")
        return
    if _HAS_RICH and _CONSOLE is not None:
        tbl = Table(title=f"Session Artifacts ({len(arts)})")
        tbl.add_column("ID", style="cyan")
        tbl.add_column("Kind")
        tbl.add_column("Filename", style="bold")
        tbl.add_column("Size", justify="right")
        tbl.add_column("Title")
        for a in arts:
            sz = f"{(a.get('size_bytes') or 0) / 1024:.1f} KB"
            tbl.add_row(str(a.get("id") or ""), str(a.get("kind") or ""), str(a.get("filename") or ""), sz, str(a.get("title") or ""))
        _CONSOLE.print(tbl)
    else:
        for a in arts:
            print(f"  {a.get('id')}  [{a.get('kind')}]  {a.get('filename')}  ({a.get('size_bytes', 0)} B)")


def _save_artifact(session_id: Optional[str], arg_line: str) -> None:
    os.environ["CAGEN_AUTH_ENABLED"] = "0"
    os.environ["CAGEN_SHARED"] = "0"
    from .runtime.core import agent_artifacts
    try:
        tokens = shlex.split(arg_line)
    except ValueError as exc:
        _print(f"Invalid arguments: {exc}", style="red")
        return
    force = "--force" in tokens or "-f" in tokens
    pos = [tok for tok in tokens if tok not in ("--force", "-f")]
    if not pos:
        _print("Usage: /save <artifact_id|latest> [dest_path] [--force]", style="yellow")
        return
    ident = pos[0]
    if ident == "latest":
        try:
            s = _ensure_session_loaded(session_id)
            arts = s.get("artifacts") or []
            if not arts:
                _print("No artifacts available to save in this session.", style="yellow")
                return
            ident = arts[-1]["id"]
        except Exception as exc:
            _print(str(exc), style="red")
            return
    try:
        src_path, meta = agent_artifacts.get_artifact_file(ident)
    except Exception as exc:
        _print(f"Artifact lookup failed: {exc}", style="red")
        return
    dest = Path(pos[1]).expanduser() if len(pos) > 1 else Path.cwd() / meta["filename"]
    if dest.is_dir():
        dest = dest / meta["filename"]
    if dest.exists() and not force:
        _print(f"Refusing to overwrite existing file {dest}. Pass --force or specify a different path.", style="yellow")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_path, dest)
    _print(f"Saved {meta['filename']} -> {dest.resolve()}", style="green")


async def _await_agent_turn(sid: str, prev_msg_count: int, *, as_json: bool = False) -> Dict[str, Any]:
    from .runtime.core import studio_agent
    task = studio_agent.ACTIVE.get(sid)

    seen_events: Dict[str, str] = {}
    event_start: Dict[str, float] = {}
    streamed_buf = ""
    started_reply = False

    try:
        while task is not None and not task.done():
            s = studio_agent.SESSIONS[sid]
            for ev in s.get("events") or []:
                eid = ev["id"]
                st = ev.get("status", "")
                name = ev.get("name") or "tool"
                prev_st = seen_events.get(eid)
                if prev_st != st:
                    seen_events[eid] = st
                    if not as_json:
                        if st == "running":
                            event_start[eid] = time.monotonic()
                            if started_reply:
                                print("", flush=True)
                                started_reply = False
                            arg_preview = _brief_args(ev.get("arguments"))
                            _print(f"  ▸ {name}{arg_preview} ...", style="dim cyan")
                        elif st in ("done", "error", "cancelled"):
                            dt = time.monotonic() - event_start.get(eid, time.monotonic())
                            icon = "✓" if st == "done" else "✗"
                            style = "green" if st == "done" else "red"
                            summary = _summarize_tool_result(name, ev)
                            _print(f"  {icon} {name} · {summary} ({dt:.1f}s)", style=style)

            stext = s.get("streaming_text") or ""
            if not as_json and len(stext) > len(streamed_buf) and stext.startswith(streamed_buf):
                if not started_reply:
                    print("", flush=True)
                    started_reply = True
                chunk = stext[len(streamed_buf):]
                sys.stdout.write(chunk)
                sys.stdout.flush()
                streamed_buf = stext
            await asyncio.sleep(0.08)

        if task is not None:
            await task
    except KeyboardInterrupt:
        studio_agent.cancel(sid)
        if not as_json:
            _print("\n[Interrupted — session state preserved]", style="yellow")
        return studio_agent.public(studio_agent.SESSIONS[sid])

    s = studio_agent.SESSIONS[sid]
    for ev in s.get("events") or []:
        eid = ev["id"]
        st = ev.get("status", "")
        if seen_events.get(eid) != st and not as_json:
            seen_events[eid] = st
            name = ev.get("name") or "tool"
            icon = "✓" if st == "done" else "✗"
            style = "green" if st == "done" else "red"
            _print(f"  {icon} {name} · {_summarize_tool_result(name, ev)}", style=style)

    final_msgs = s.get("messages") or []
    new_reply = ""
    if len(final_msgs) > prev_msg_count:
        last = final_msgs[-1]
        if last.get("role") == "assistant":
            new_reply = last.get("content") or ""

    if not as_json:
        if started_reply:
            if new_reply and new_reply.startswith(streamed_buf):
                tail = new_reply[len(streamed_buf):]
                if tail:
                    sys.stdout.write(tail)
                print("\n", flush=True)
            elif new_reply and new_reply.strip() != streamed_buf.strip():
                print("\n", flush=True)
                _print("── Verified Final Answer ──", style="dim cyan")
                if _HAS_RICH and _CONSOLE is not None:
                    _CONSOLE.print(Markdown(new_reply))
                else:
                    print(new_reply)
                print("")
            else:
                print("\n", flush=True)
        elif new_reply:
            print("")
            if _HAS_RICH and _CONSOLE is not None:
                _CONSOLE.print(Markdown(new_reply))
            else:
                print(new_reply)
            print("")
        if s.get("error"):
            _print(f"Error: {s['error']}", style="bold red")
    return studio_agent.public(s)


async def _execute_turn(
    message: str,
    *,
    session_id: Optional[str] = None,
    pocket_id: Optional[str] = None,
    document_ids: Optional[List[str]] = None,
    image_ids: Optional[List[str]] = None,
    language: str = "en",
    allow_web: bool = True,
    as_json: bool = False,
) -> Dict[str, Any]:
    """Run one autonomous CAGenesis turn with live terminal streaming & tool progress."""
    os.environ["CAGEN_AUTH_ENABLED"] = "0"
    os.environ["CAGEN_SHARED"] = "0"

    from .runtime.core import agent_documents, studio_agent
    from .runtime.core.jobs import job_manager
    from .runtime.core.studio_schema import ChatRequest

    agent_documents.initialize()
    job_manager.bind_loop(asyncio.get_running_loop())

    req = ChatRequest(
        session_id=session_id,
        message=message,
        pocket_id=pocket_id,
        document_ids=list(document_ids or []),
        image_ids=list(image_ids or []),
        language=language,
        allow_web=allow_web,
        allow_code=True,
    )
    pub = studio_agent.start(req)
    sid = pub["id"]
    prev_msg_count = len(studio_agent.SESSIONS[sid]["messages"])
    return await _await_agent_turn(sid, prev_msg_count, as_json=as_json)


async def _execute_rewind(
    session_id: str,
    message_id: str,
    *,
    new_message: Optional[str] = None,
    regenerate: bool = False,
    language: Optional[str] = None,
) -> Dict[str, Any]:
    os.environ["CAGEN_AUTH_ENABLED"] = "0"
    os.environ["CAGEN_SHARED"] = "0"
    from .runtime.core import agent_documents, studio_agent
    from .runtime.core.jobs import job_manager
    from .runtime.core.studio_schema import ChatRewind

    agent_documents.initialize()
    job_manager.bind_loop(asyncio.get_running_loop())
    s = studio_agent.get_session(session_id)
    req = ChatRewind(
        message_id=message_id,
        new_message=new_message,
        regenerate=regenerate,
        language=language,
    )
    studio_agent.rewind(s, req)
    prev_msg_count = len(studio_agent.SESSIONS[session_id]["messages"])
    return await _await_agent_turn(session_id, prev_msg_count, as_json=False)


def _brief_args(args: Any) -> str:
    if not isinstance(args, dict) or not args:
        return ""
    parts = []
    for k in ("query", "pdb_id", "lig_resname", "task", "pmcid", "disease_or_target", "smiles", "pocket_id"):
        v = args.get(k)
        if v:
            s = str(v)
            if len(s) > 36:
                s = s[:33] + "..."
            parts.append(f"{k}={s}")
            if len(parts) >= 2:
                break
    return f"({', '.join(parts)})" if parts else ""


def _guess_language(text: str) -> str:
    for ch in text:
        if "\u4e00" <= ch <= "\u9fff":
            return "zh"
        if "\u3040" <= ch <= "\u30ff":
            return "ja"
    return "en"


def _show_pockets() -> None:
    from .runtime.core.agent_chem_tools import list_owned_pockets
    data = list_owned_pockets()
    pockets = data.get("pockets") or []
    if not pockets:
        _print("No prepared 3D pockets yet. Ask the agent to prepare one (e.g. 'Prepare KRAS G12D 7RPZ pocket').", style="dim")
        return
    if _HAS_RICH and _CONSOLE is not None:
        tbl = Table(title="Prepared 3D Pockets")
        tbl.add_column("Pocket ID", style="cyan")
        tbl.add_column("Key")
        tbl.add_column("Ligand")
        tbl.add_column("Atoms", justify="right")
        for p in pockets:
            tbl.add_row(p["pocket_id"], str(p.get("key") or ""), str(p.get("ligand_resname") or "—"), str(p.get("n_pocket_atoms") or 0))
        _CONSOLE.print(tbl)
    else:
        for p in pockets:
            print(f"  {p['pocket_id']}  {p.get('key')}  lig={p.get('ligand_resname')}  atoms={p.get('n_pocket_atoms')}")


def _show_shortlist() -> None:
    from .runtime.core.studio_shortlist import list_items
    from .runtime.core import visitors
    items = list_items(visitors.owner())
    if not items:
        _print("Shortlist is empty.", style="dim")
        return
    if _HAS_RICH and _CONSOLE is not None:
        tbl = Table(title=f"SAR Shortlist ({len(items)})")
        tbl.add_column("Label", style="bold")
        tbl.add_column("Tag")
        tbl.add_column("MW", justify="right")
        tbl.add_column("logP", justify="right")
        tbl.add_column("QED", justify="right")
        tbl.add_column("SA", justify="right")
        tbl.add_column("QVina", justify="right")
        tbl.add_column("Alerts")
        for it in items:
            c = it.get("computed") or {}
            dk = it.get("docking") or {}
            qv = f"{dk['qvina']:.2f}" if isinstance(dk.get("qvina"), (int, float)) else "—"
            st = c.get("alert_screen_status")
            al = ", ".join(c.get("structural_alerts") or []) or ("Clean" if st == "passed" else "Unscreened")
            tbl.add_row(
                str(it.get("label") or ""),
                str(it.get("tag") or ""),
                f"{c.get('mw', 0):.1f}",
                f"{c.get('logp', 0):.2f}",
                f"{c.get('qed', 0):.2f}",
                f"{c.get('sa', 0):.2f}",
                qv,
                al,
            )
        _CONSOLE.print(tbl)
    else:
        for it in items:
            c = it.get("computed") or {}
            print(f"  [{it.get('tag')}] {it.get('label')}  MW={c.get('mw', 0):.1f}  QED={c.get('qed', 0):.2f}  SA={c.get('sa', 0):.2f}")


def _export_shortlist(fmt: str, dest: Optional[str]) -> None:
    from .runtime.core import studio_shortlist, visitors
    owner = visitors.owner()
    fmt = fmt.lower().strip()
    if fmt == "csv":
        content = studio_shortlist.export_csv(owner)
        out = Path(dest or "cagenesis-shortlist.csv")
    elif fmt == "sdf":
        content = studio_shortlist.export_sdf(owner)
        out = Path(dest or "cagenesis-shortlist-3d.sdf")
    elif fmt in ("md", "markdown"):
        content = studio_shortlist.export_markdown(owner)
        out = Path(dest or "cagenesis-shortlist.md")
    else:
        _print("Supported formats: csv, sdf, md", style="yellow")
        return
    out.write_text(content, encoding="utf-8")
    _print(f"Exported shortlist to {out.resolve()}", style="green")


def _print_banner() -> None:
    llm = resolve_llm_config()
    api_line = f"{llm.model} @ {llm.base_host}" if llm.configured else "not configured (run /init)"
    body = (
        f"[bold]CAGenesis[/bold] v{__version__} · Autonomous Molecular Design Agent (CAGenMol-2 80M core)\n"
        f"[dim]model:[/dim] {api_line}   [dim]workspace:[/dim] {default_workspace()}\n"
        f"[dim]Type a drug-design goal, or [bold]/help[/bold] for commands. Launch visual UI with [bold]/studio[/bold].[/dim]"
    )
    if _HAS_RICH and _CONSOLE is not None:
        _CONSOLE.print(Panel(body, border_style="cyan", expand=False))
    else:
        print(f"=== CAGenesis v{__version__} (CAGenMol-2 80M core) ===")
        print(f"  API: {api_line} | Workspace: {default_workspace()}")
        print("  Type a drug-design goal, or /help for commands.\n")


def _print_help() -> None:
    _print(
        "\nCommands:\n"
        "  /help                        Show this help\n"
        "  /undo [n]                    Revert the last n turns cleanly (preserves shortlist & uploads)\n"
        "  /redo                        Restore the most recently undone turn\n"
        "  /retry                       Regenerate the last assistant response from its checkpoint\n"
        "  /edit <new prompt>           Edit the last user prompt and continue from its checkpoint\n"
        "  /attach <path>               Attach an image (PNG/JPG/WebP) or file (SDF/MOL/SMI/CSV/PDF/TXT)\n"
        "  /attachments                 List pending attachments for the next turn\n"
        "  /clear-attachments           Clear pending attachments\n"
        "  /artifacts                   List generated figures, plots, and downloadable reports\n"
        "  /save <id|latest> [dest]     Save a generated artifact locally (use --force to overwrite)\n"
        "  /init                        Configure BYOK API key, Base URL, and model\n"
        "  /config                      Show current configuration (key masked)\n"
        "  /model <name>                Switch LLM model name\n"
        "  /pockets                     List prepared 3D pockets in workspace\n"
        "  /shortlist                   Show SAR shortlist comparison table\n"
        "  /export [csv|sdf|md]         Export shortlist to current directory\n"
        "  /studio                      Launch local Studio visual interface\n"
        "  /doctor                      Check local GPU, weights, RDKit, docking, and API\n"
        "  /new                         Start a fresh session\n"
        "  /exit                        Quit\n"
    )


def cmd_repl(args: argparse.Namespace) -> int:
    """Interactive Codex-style terminal REPL with persistent history, /undo, and /attach."""
    apply_config_to_env()
    _setup_readline_history()

    _print_banner()
    session_id: Optional[str] = args.session
    pocket_id: Optional[str] = args.pocket
    pending_docs: List[Dict[str, Any]] = []
    pending_images: List[Dict[str, Any]] = []

    while True:
        try:
            att_tag = ""
            if pending_images or pending_docs:
                att_tag = f" +{len(pending_images)}img/{len(pending_docs)}doc"
            prompt_prefix = f"cagenesis[{session_id[:6]}{att_tag}]> " if session_id else f"cagenesis{att_tag}> "
            line = input(prompt_prefix).strip()
        except EOFError:
            print("")
            return 0
        except KeyboardInterrupt:
            print("")
            continue

        if not line:
            continue
        if line in ("/exit", "/quit", "exit", "quit"):
            return 0
        if line == "/help":
            _print_help()
            continue
        if line == "/init":
            cmd_init(args)
            continue
        if line == "/config":
            _print(json.dumps(resolve_llm_config().public_dict(), indent=2, ensure_ascii=False))
            continue
        if line.startswith("/model "):
            new_model = line.split(None, 1)[1].strip()
            try:
                cfg = save_user_config(model=new_model)
                _print(f"Active model set to: {cfg.model}", style="green")
            except ValueError as exc:
                _print(f"Error: {exc}", style="red")
            continue
        if line == "/undo" or line.startswith("/undo "):
            steps_raw = line.split(None, 1)[1].strip() if " " in line else "1"
            try:
                steps = max(1, int(steps_raw))
                s = _ensure_session_loaded(session_id)
                from .runtime.core import studio_agent
                pub = studio_agent.undo(s, steps=steps)
                _print(
                    f"Reverted {steps} turn(s). Remaining messages: {len(pub.get('messages') or [])}. "
                    f"(Owner shortlist & uploaded files preserved; use /redo to restore.)",
                    style="green",
                )
            except Exception as exc:
                _print(f"Undo failed: {exc}", style="red")
            continue
        if line == "/redo":
            try:
                s = _ensure_session_loaded(session_id)
                from .runtime.core import studio_agent
                pub = studio_agent.redo(s)
                _print(f"Restored undone branch ({len(pub.get('messages') or [])} messages).", style="green")
            except Exception as exc:
                _print(f"Redo failed: {exc}", style="red")
            continue
        if line == "/retry":
            if not resolve_llm_config().configured:
                _print("LLM API is not configured yet. Run `/init` first.", style="yellow")
                continue
            try:
                s = _ensure_session_loaded(session_id)
                msgs = s.get("messages") or []
                target = next((m for m in reversed(msgs) if m.get("id")), None)
                if not target:
                    raise ValueError("No previous turn to regenerate.")
                asyncio.run(_execute_rewind(s["id"], target["id"], regenerate=True, language=args.lang))
            except Exception as exc:
                _print(f"Retry failed: {exc}", style="red")
            continue
        if line.startswith("/edit "):
            new_prompt = line.split(None, 1)[1].strip()
            if not new_prompt:
                _print("Usage: /edit <new prompt>", style="yellow")
                continue
            if not resolve_llm_config().configured:
                _print("LLM API is not configured yet. Run `/init` first.", style="yellow")
                continue
            try:
                s = _ensure_session_loaded(session_id)
                msgs = s.get("messages") or []
                target = next((m for m in reversed(msgs) if m.get("role") == "user" and m.get("id") and not m.get("steering")), None)
                if not target:
                    raise ValueError("No previous user prompt to edit.")
                asyncio.run(_execute_rewind(s["id"], target["id"], new_message=new_prompt, language=args.lang or _guess_language(new_prompt)))
            except Exception as exc:
                _print(f"Edit failed: {exc}", style="red")
            continue
        if line.startswith("/attach "):
            raw_path = line.split(None, 1)[1].strip()
            try:
                toks = shlex.split(raw_path)
                for p in toks:
                    kind, rec = _attach_local_file(p)
                    if kind == "image":
                        if len(pending_images) >= 4:
                            raise ValueError("At most 4 images per turn.")
                        pending_images.append(rec)
                        _print(f"Attached image: {rec['name']} ({rec['width']}x{rec['height']}, id={rec['id']})", style="green")
                    else:
                        if len(pending_docs) >= 8:
                            raise ValueError("At most 8 documents per turn.")
                        pending_docs.append(rec)
                        _print(f"Attached file: {rec['name']} ({rec.get('format', 'doc')}, id={rec['id']})", style="green")
            except Exception as exc:
                _print(f"Attach failed: {exc}", style="red")
            continue
        if line == "/attachments":
            if not pending_images and not pending_docs:
                _print("No pending attachments.", style="dim")
            else:
                for im in pending_images:
                    _print(f"  [image] {im['name']} ({im['width']}x{im['height']}, id={im['id']})")
                for dc in pending_docs:
                    _print(f"  [file]  {dc['name']} ({dc.get('format', 'doc')}, id={dc['id']})")
            continue
        if line == "/clear-attachments":
            pending_images.clear()
            pending_docs.clear()
            _print("Cleared pending attachments.", style="cyan")
            continue
        if line == "/artifacts":
            _show_artifacts(session_id)
            continue
        if line.startswith("/save"):
            arg_part = line.split(None, 1)[1] if " " in line else ""
            _save_artifact(session_id, arg_part)
            continue
        if line == "/pockets":
            _show_pockets()
            continue
        if line == "/shortlist":
            _show_shortlist()
            continue
        if line.startswith("/export"):
            parts = line.split()
            fmt = parts[1] if len(parts) > 1 else "csv"
            dest = parts[2] if len(parts) > 2 else None
            _export_shortlist(fmt, dest)
            continue
        if line == "/doctor":
            cmd_doctor(args)
            continue
        if line == "/studio":
            from .server import run_studio
            run_studio(host="127.0.0.1", port=8000, open_browser=True)
            continue
        if line in ("/new", "/clear"):
            session_id = None
            pending_images.clear()
            pending_docs.clear()
            _print("Started a fresh design session.", style="cyan")
            continue

        if not resolve_llm_config().configured:
            _print(
                "LLM API is not configured yet. Run `/init` or export CAGENESIS_API_KEY, CAGENESIS_BASE_URL, and CAGENESIS_MODEL.",
                style="yellow",
            )
            continue

        lang = args.lang or _guess_language(line)
        state = asyncio.run(
            _execute_turn(
                line,
                session_id=session_id,
                pocket_id=pocket_id,
                document_ids=[d["id"] for d in pending_docs],
                image_ids=[im["id"] for im in pending_images],
                language=lang,
                allow_web=not args.no_web,
                as_json=False,
            )
        )
        pending_docs.clear()
        pending_images.clear()
        session_id = state.get("id") or session_id


def cmd_run(args: argparse.Namespace) -> int:
    """Single-shot scriptable CLI run (supports --attach for images/SDF/PDF)."""
    apply_config_to_env()
    if not resolve_llm_config().configured:
        _print(
            "Error: LLM API not configured. Run `cagenesis init` or set CAGENESIS_API_KEY, CAGENESIS_BASE_URL, and CAGENESIS_MODEL.",
            style="bold red",
        )
        return 2
    prompt = " ".join(args.prompt).strip()
    if not prompt:
        _print("Error: provide a prompt, e.g. `cagenesis run \"Find recent KRAS G12D inhibitors and prepare 7RPZ\"`", style="red")
        return 2
    doc_ids: List[str] = []
    img_ids: List[str] = []
    for path_str in (getattr(args, "attach", None) or []):
        try:
            kind, rec = _attach_local_file(path_str)
            if kind == "image":
                img_ids.append(rec["id"])
            else:
                doc_ids.append(rec["id"])
        except Exception as exc:
            _print(f"Attachment error ({path_str}): {exc}", style="bold red")
            return 2
    lang = args.lang or _guess_language(prompt)
    state = asyncio.run(
        _execute_turn(
            prompt,
            session_id=args.session,
            pocket_id=args.pocket,
            document_ids=doc_ids,
            image_ids=img_ids,
            language=lang,
            allow_web=not args.no_web,
            as_json=args.json,
        )
    )
    if args.json:
        print(json.dumps(state, ensure_ascii=False, indent=2))
    return 0 if state.get("status") != "error" else 1


def cmd_studio(args: argparse.Namespace) -> int:
    from .server import run_studio
    return run_studio(
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
        skip_drugclip=args.skip_drugclip,
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="cagenesis",
        description="CAGenesis — Autonomous Molecular Design Agent powered by CAGenMol-2",
    )
    ap.add_argument("--version", action="version", version=f"cagenesis {__version__}")
    ap.add_argument("--session", default=None, help="Resume an existing session ID")
    ap.add_argument("--pocket", default=None, help="Attach a prepared pocket ID")
    ap.add_argument("--lang", choices=("en", "zh", "ja"), default=None, help="Response language")
    ap.add_argument("--no-web", action="store_true", help="Disable web/database search tools (offline mode)")

    sub = ap.add_subparsers(dest="command")

    p_run = sub.add_parser("run", help="Execute a single autonomous design turn")
    p_run.add_argument("prompt", nargs="+", help="Drug-design prompt")
    p_run.add_argument("--session", default=None, help="Resume an existing session ID")
    p_run.add_argument("--pocket", default=None, help="Attach a prepared pocket ID")
    p_run.add_argument("--attach", action="append", default=[], help="Attach an image (PNG/JPG/WebP) or file (SDF/MOL/SMI/CSV/PDF/TXT)")
    p_run.add_argument("--lang", choices=("en", "zh", "ja"), default=None)
    p_run.add_argument("--no-web", action="store_true", help="Disable web/database search tools")
    p_run.add_argument("--json", action="store_true", help="Print full session JSON output")
    p_run.set_defaults(func=cmd_run)

    p_studio = sub.add_parser("studio", help="Launch the local visual Studio UI (no login required)")
    p_studio.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    p_studio.add_argument("--port", type=int, default=8000, help="Port (default: 8000)")
    p_studio.add_argument("--no-browser", action="store_true", help="Do not open a browser tab automatically")
    p_studio.add_argument("--skip-drugclip", action="store_true", help="Do not auto-start local DrugCLIP encoder")
    p_studio.set_defaults(func=cmd_studio)

    p_init = sub.add_parser("init", help="Configure your OpenAI-compatible API key, Base URL, and model (BYOK)")
    p_init.set_defaults(func=cmd_init)

    p_dl = sub.add_parser("download-weights", help="Download the frozen CAGenMol-2 80M checkpoint from Hugging Face")
    p_dl.add_argument("--dir", default=None, help="Target directory (default: ~/.cagenesis/models)")
    p_dl.set_defaults(func=cmd_download_weights)

    p_doc = sub.add_parser("doctor", help="Check local GPU, weights, RDKit, docking, ADMET, Boltz-2, and API config")
    p_doc.set_defaults(func=cmd_doctor)

    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if getattr(args, "func", None) is not None:
        return int(args.func(args))
    return cmd_repl(args)

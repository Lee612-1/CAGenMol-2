"""Local Studio Web UI launcher for `cagenesis studio`."""
from __future__ import annotations

import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser

from .settings import apply_config_to_env, default_workspace, resolve_llm_config


def _port_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.6):
            return True
    except OSError:
        return False


def _healthy(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=1.5) as resp:
            return resp.status == 200
    except Exception:
        return False


def _maybe_start_drugclip(log_dir: Path) -> subprocess.Popen | None:
    """Start local DrugCLIP encoder only when explicitly installed and not already running."""
    if os.environ.get("CAGEN_SKIP_DRUGCLIP") == "1":
        return None
    from .runtime.core.config import settings

    port = settings.drugclip.port
    if _port_open("127.0.0.1", port):
        return None
    ckpt = settings.paths.drugclip_ckpt
    dict_dir = settings.paths.drugclip_dict_dir
    repo = settings.paths.drugclip_repo
    if not (ckpt.is_file() and dict_dir.is_dir() and repo.is_dir()):
        return None

    py = os.environ.get("CAGEN_DRUGCLIP_PYTHON") or sys.executable
    service = Path(__file__).resolve().parent / "runtime" / "services" / "drugclip_service.py"
    if not service.is_file():
        return None
    log_dir.mkdir(parents=True, exist_ok=True)
    log_f = open(log_dir / "drugclip.log", "a", encoding="utf-8")
    proc = subprocess.Popen(
        [
            str(py),
            str(service),
            "--checkpoint", str(ckpt),
            "--dict_dir", str(dict_dir),
            "--repo", str(repo),
            "--host", "127.0.0.1",
            "--port", str(port),
        ],
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    proc._log_handle = log_f  # type: ignore[attr-defined]
    return proc


def run_studio(
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    open_browser: bool = True,
    skip_drugclip: bool = False,
) -> int:
    """Run the standalone local CAGenesis Studio web application."""
    apply_config_to_env()

    # Standalone local product mode: no login wall, no multi-tenant isolation overhead
    os.environ["CAGEN_AUTH_ENABLED"] = "0"
    os.environ["CAGEN_SHARED"] = "0"
    if skip_drugclip:
        os.environ["CAGEN_SKIP_DRUGCLIP"] = "1"

    dist = Path(__file__).resolve().parent / "studio_ui" / "dist"
    if not (dist / "index.html").is_file():
        print(
            "Warning: studio_ui/dist not found. Build the UI with:\n"
            "  cd cagenesis/studio_ui && npm ci && npm run build",
            file=sys.stderr,
        )

    display_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    url = f"http://{display_host}:{port}"
    if _port_open(display_host, port):
        print(f"Port {port} is already in use. Choose another port with: cagenesis studio --port {port + 1}", file=sys.stderr)
        return 1

    work_root = default_workspace()
    work_root.mkdir(parents=True, exist_ok=True)
    dc_proc = _maybe_start_drugclip(work_root / "logs")

    llm = resolve_llm_config()
    print("")
    print(f"  CAGenesis Studio  ->  {url}")
    print(f"  Workspace         ->  {work_root}")
    if llm.configured:
        print(f"  Coordinator API   ->  {llm.model} ({llm.base_host})")
    else:
        print("  Coordinator API   ->  Not configured yet (click 'API Settings' in Studio or run `cagenesis init`)")
    if dc_proc is not None:
        print("  Pocket Encoder    ->  DrugCLIP starting in background")
    print("  Press Ctrl+C to stop.\n", flush=True)

    if open_browser and not os.environ.get("SSH_CONNECTION"):
        def _open_when_ready():
            deadline = time.monotonic() + 20.0
            while time.monotonic() < deadline:
                if _healthy(f"{url}/healthz"):
                    try:
                        webbrowser.open(url)
                    except Exception:
                        pass
                    return
                time.sleep(0.3)
        threading.Thread(target=_open_when_ready, daemon=True).start()

    try:
        import uvicorn
        uvicorn.run(
            "cagenesis.runtime.app:app",
            host=host,
            port=port,
            log_level="warning",
            limit_concurrency=128,
            timeout_keep_alive=5,
        )
        return 0
    except KeyboardInterrupt:
        print("\nStopped CAGenesis Studio.")
        return 0
    finally:
        if dc_proc is not None:
            try:
                if dc_proc.poll() is None:
                    os.killpg(dc_proc.pid, signal.SIGTERM)
                    dc_proc.wait(timeout=8)
            except Exception:
                try:
                    os.killpg(dc_proc.pid, signal.SIGKILL)
                except Exception:
                    pass
            fh = getattr(dc_proc, "_log_handle", None)
            if fh is not None:
                try:
                    fh.close()
                except Exception:
                    pass

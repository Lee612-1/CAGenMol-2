"""Owner-scoped multimodal image storage & OpenAI Vision payload helper.

Supports pasted/uploaded screenshots (2D chemical structures, literature figures/tables,
protein target cartoons/annotations) with strict magic-byte validation, decompression-bomb
pixel caps, downscaling for crisp LLM vision tokens, and owner-scoped serving.
"""
from __future__ import annotations

import base64
import io
import json
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Sequence

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from . import auth, visitors
from .config import settings

router = APIRouter(prefix="/api/studio/images")

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 25_000_000
MAX_VISION_DIM = 1536
ALLOWED_FORMATS = {"PNG": ("png", "image/png"), "JPEG": ("jpg", "image/jpeg"), "WEBP": ("webp", "image/webp")}


def _images_root() -> Path:
    root = settings.paths.work_root / "images"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _save_image_bytes(raw: bytes, filename: str) -> Dict[str, Any]:
    from PIL import Image

    if not raw:
        raise ValueError("图片内容为空")
    if len(raw) > MAX_BYTES:
        raise ValueError("图片最大支持 10 MB")

    # Decompression-bomb guard
    prev_max = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    try:
        with Image.open(io.BytesIO(raw)) as probe:
            fmt = (probe.format or "").upper()
            if fmt not in ALLOWED_FORMATS:
                raise ValueError("仅支持 PNG、JPEG 或 WebP 图片")
            probe.verify()
        with Image.open(io.BytesIO(raw)) as im:
            orig_w, orig_h = im.size
            if orig_w * orig_h > MAX_PIXELS:
                raise ValueError("图片分辨率过高")
            # Normalize to clean RGB PNG for reliable cross-provider vision input
            rgb = im.convert("RGB")
            if max(rgb.size) > MAX_VISION_DIM:
                rgb.thumbnail((MAX_VISION_DIM, MAX_VISION_DIM), Image.Resampling.LANCZOS)
            norm_w, norm_h = rgb.size
            out = io.BytesIO()
            rgb.save(out, format="PNG", optimize=True)
            norm_bytes = out.getvalue()
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"无法解码图片文件: {exc}") from None
    finally:
        Image.MAX_IMAGE_PIXELS = prev_max

    ident = uuid.uuid4().hex[:12]
    safe_name = re.sub(r"[\x00-\x1f\x7f/\\]+", "_", (filename or "image.png"))[:120]
    folder = _images_root() / ident
    folder.mkdir(parents=True, exist_ok=True)
    img_path = folder / "image.png"
    img_path.write_bytes(norm_bytes)
    try:
        img_path.chmod(0o600)
    except OSError:
        pass
    meta = {
        "id": ident,
        "owner_id": visitors.owner(),
        "name": safe_name,
        "mime": "image/png",
        "bytes": len(norm_bytes),
        "width": norm_w,
        "height": norm_h,
        "orig_width": orig_w,
        "orig_height": orig_h,
        "created": round(time.time(), 1),
        "url": f"/api/studio/images/{ident}",
    }
    meta_path = folder / "meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        meta_path.chmod(0o600)
    except OSError:
        pass
    visitors.claim("images", ident)
    return {k: v for k, v in meta.items() if k != "owner_id"}


def store_local_image(path: Path) -> Dict[str, Any]:
    """Ingest a local image path cleanly (used by CLI `/attach`)."""
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"图片文件不存在: {p}")
    return _save_image_bytes(p.read_bytes(), p.name)


def get_image(ident: str) -> tuple[Dict[str, Any], Path]:
    if not re.fullmatch(r"[a-f0-9]{12}", ident):
        raise HTTPException(404, "图片不存在")
    visitors.require("images", ident)
    folder = (_images_root() / ident).resolve()
    meta_path = folder / "meta.json"
    img_path = folder / "image.png"
    if not meta_path.is_file() or not img_path.is_file():
        raise HTTPException(404, "图片不存在")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not visitors.owns(meta.get("owner_id")):
        raise HTTPException(404, "图片不存在")
    return meta, img_path


def summary(ident: str) -> Dict[str, Any]:
    meta, _ = get_image(ident)
    return {k: v for k, v in meta.items() if k != "owner_id"}


def to_openai_vision_parts(image_ids: Sequence[str]) -> List[Dict[str, Any]]:
    """Build standard OpenAI-compatible multimodal image_url blocks for the LLM request."""
    parts: List[Dict[str, Any]] = []
    for ident in list(dict.fromkeys(image_ids))[:4]:
        try:
            _, img_path = get_image(ident)
            b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
            parts.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "high"},
            })
        except Exception:
            continue
    return parts


@router.post("")
async def upload_image(file: UploadFile = File(...)):
    try:
        raw = await file.read(MAX_BYTES + 1)
    finally:
        await file.close()
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "图片最大支持 10 MB")
    if auth.ENABLED:
        try:
            auth.consume(visitors.owner(), "upload")
        except ValueError as exc:
            raise HTTPException(429, str(exc)) from None
    try:
        return _save_image_bytes(raw, file.filename or "paste.png")
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None


@router.get("/{ident}")
def serve_image(ident: str):
    meta, img_path = get_image(ident)
    return FileResponse(
        img_path,
        media_type=meta.get("mime", "image/png"),
        headers={
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "private, max-age=3600",
        },
    )


@router.delete("/{ident}")
def delete_image(ident: str):
    _, img_path = get_image(ident)
    folder = img_path.parent
    for child in folder.iterdir():
        child.unlink(missing_ok=True)
    folder.rmdir()
    return {"ok": True}

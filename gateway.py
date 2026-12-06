"""Local testing API gateway reusing shared validation, schema, and mesh utilities."""

from __future__ import annotations

import base64
import hmac
import os
from pathlib import Path
from typing import Optional
from uuid import UUID, uuid4

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response

import httpx

from core.config import (
    DEFAULT_BAKE_EXP,
    DEFAULT_TEXTURE_RESOLUTION,
    MAX_IMAGE_PIXELS,
    MAX_IMAGE_SIZE_BYTES,
    MAX_MESH_BASE64_BYTES,
    SUPPORTED_OUTPUT_FORMATS,
    load_settings,
)
from core.mesh_utils import validate_glb_bytes
from core.validation import get_capabilities, validate_image_bytes

NSFW_URL = "http://127.0.0.1:5001/analyze"
THREED_URL = "http://127.0.0.1:5003/generate"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
MAX_IMAGE_BYTES = MAX_IMAGE_SIZE_BYTES
MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

_SETTINGS = load_settings()

_OUTPUT_MEDIA_TYPES = {
    "glb": "model/gltf-binary",
    "obj": "text/plain; charset=utf-8",
    "ply": "application/octet-stream",
}


async def require_api_key(request: Request):
    if request.url.path == "/health":
        return
    key = os.getenv("GATEWAY_API_KEY")
    if not key:
        raise HTTPException(503, "Set GATEWAY_API_KEY before using the gateway")
    authorization = request.headers.get("authorization", "")
    if not hmac.compare_digest(authorization.encode(), f"Bearer {key}".encode()):
        raise HTTPException(401, "Invalid gateway credentials")


app = FastAPI(title="Gateway", version="1.5", dependencies=[Depends(require_api_key)])


@app.get("/health")
async def health():
    return {"ok": True}


@app.get("/capabilities")
async def capabilities():
    """Return unified worker capabilities, limits, supported formats, and parameter schema."""
    return JSONResponse(get_capabilities(_SETTINGS))


async def read_image(image: UploadFile) -> bytes:
    if image.content_type not in {"image/jpeg", "image/png"}:
        raise HTTPException(415, "Image must be JPEG or PNG")
    data = await image.read(MAX_IMAGE_BYTES + 1)
    if not data:
        raise HTTPException(400, "Image is empty")
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Image exceeds the 6 MiB limit")
    try:
        validate_image_bytes(
            data,
            allowed_formats={"JPEG", "PNG"},
            max_bytes=MAX_IMAGE_BYTES,
            max_pixels=MAX_IMAGE_PIXELS,
        )
    except ValueError as exc:
        raise HTTPException(400, "Invalid image or image exceeds 16 megapixels") from exc
    return data


async def read_mesh(mesh: UploadFile) -> bytes:
    data = await mesh.read(MAX_MESH_BASE64_BYTES + 1)
    if not data:
        raise HTTPException(400, "Mesh file is empty")
    if len(data) > MAX_MESH_BASE64_BYTES:
        raise HTTPException(413, "Mesh exceeds the 8 MiB limit")
    return data


async def _post_json(client: httpx.AsyncClient, url: str, service: str, **kwargs):
    try:
        response = await client.post(url, **kwargs)
        response.raise_for_status()
        result = response.json()
        if (
            not isinstance(result, dict)
            or result.get("ok") is not True
            or type(result.get("is_nsfw")) is not bool
        ):
            raise ValueError("Invalid moderation response")
        return result
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(502, f"{service} service returned an invalid response") from exc


async def _analyze_image(client: httpx.AsyncClient, image: UploadFile, data: bytes):
    return await _post_json(
        client,
        NSFW_URL,
        "NSFW",
        headers={"Authorization": f"Bearer {os.getenv('GATEWAY_API_KEY', '')}"},
        files={"image": (image.filename or "image.png", data, image.content_type)},
    )


@app.post("/analyze")
async def analyze(image: UploadFile = File(...)):
    data = await read_image(image)
    async with httpx.AsyncClient(timeout=60.0) as client:
        result = await _analyze_image(client, image, data)
    return JSONResponse(result)


def _validate_output_format(output_format: str) -> str:
    if hasattr(output_format, "default"):
        output_format = output_format.default
    fmt = str(output_format).lower()
    if fmt not in SUPPORTED_OUTPUT_FORMATS:
        raise HTTPException(
            400,
            f"Unsupported output_format '{output_format}'. Expected: {', '.join(SUPPORTED_OUTPUT_FORMATS)}",
        )
    return fmt


def _validate_mesh_response(content: bytes, output_format: str) -> bytes:
    if output_format == "glb":
        try:
            validate_glb_bytes(content)
        except ValueError as exc:
            raise HTTPException(502, "3D service returned an invalid GLB") from exc
    elif not content:
        raise HTTPException(502, f"3D service returned an empty {output_format.upper()} file")
    return content


async def generate_checked(
    image: UploadFile,
    texture_image: Optional[UploadFile],
    *,
    texture: bool = True,
    output_format: str = "glb",
    mesh_bytes: Optional[bytes] = None,
):
    """Shared validation, NSFW moderation, and 3D generation forwarding."""
    fmt = _validate_output_format(output_format)
    image_bytes = await read_image(image)
    has_texture = texture and texture_image is not None
    texture_bytes = await read_image(texture_image) if has_texture else image_bytes

    async with httpx.AsyncClient(timeout=1200.0) as client:
        results = []
        sources = [(image, image_bytes, "moderation")]
        if has_texture:
            sources.append((texture_image, texture_bytes, "texture_moderation"))
        for upload, data, stage in sources:
            result = await _analyze_image(client, upload, data)
            if result["is_nsfw"]:
                raise HTTPException(
                    400,
                    {"stage": stage, "error": "Image violates NSFW policy", "details": result},
                )
            results.append(result)

        payload = {
            "image": base64.b64encode(image_bytes).decode(),
            "texture": texture,
            "type": fmt,
        }
        if texture:
            payload["texture_image"] = base64.b64encode(texture_bytes).decode()
            payload["texture_resolution"] = DEFAULT_TEXTURE_RESOLUTION
            payload["bake_exp"] = DEFAULT_BAKE_EXP
        if mesh_bytes is not None:
            payload["mesh"] = base64.b64encode(mesh_bytes).decode()

        try:
            response = await client.post(
                THREED_URL,
                json=payload,
                headers={"Authorization": f"Bearer {os.getenv('GATEWAY_API_KEY', '')}"},
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise HTTPException(502, "3D service failed") from exc

    model_bytes = _validate_mesh_response(response.content, fmt)
    return model_bytes, results[0], results[-1]


@app.post("/generate3d")
async def generate3d(
    image: UploadFile = File(...),
    texture_image: Optional[UploadFile] = None,
    output_format: str = Form("glb"),
):
    fmt = _validate_output_format(output_format)
    model_bytes, _, _ = await generate_checked(
        image, texture_image, texture=True, output_format=fmt
    )
    return Response(
        content=model_bytes,
        media_type=_OUTPUT_MEDIA_TYPES[fmt],
        headers={"Content-Disposition": f'inline; filename="model.{fmt}"'},
    )


@app.post("/raw-mesh")
async def generate_raw_mesh(
    image: UploadFile = File(...),
    output_format: str = Form("glb"),
):
    """Generate a shape-only 3D mesh without texture after NSFW moderation."""
    fmt = _validate_output_format(output_format)
    model_bytes, _, _ = await generate_checked(
        image, None, texture=False, output_format=fmt
    )
    return Response(
        content=model_bytes,
        media_type=_OUTPUT_MEDIA_TYPES[fmt],
        headers={"Content-Disposition": f'inline; filename="raw_model.{fmt}"'},
    )


@app.post("/paint")
async def paint_existing_mesh(
    mesh: UploadFile = File(...),
    image: UploadFile = File(...),
    output_format: str = Form("glb"),
):
    """Paint texture onto an uploaded mesh guided by a moderated reference image."""
    fmt = _validate_output_format(output_format)
    mesh_bytes = await read_mesh(mesh)
    model_bytes, _, _ = await generate_checked(
        image,
        None,
        texture=True,
        output_format=fmt,
        mesh_bytes=mesh_bytes,
    )
    return Response(
        content=model_bytes,
        media_type=_OUTPUT_MEDIA_TYPES[fmt],
        headers={"Content-Disposition": f'inline; filename="painted_model.{fmt}"'},
    )


@app.post("/pipeline/process-all")
async def process_all_pipeline(
    image: UploadFile = File(...),
    texture_image: Optional[UploadFile] = None,
    output_format: str = Form("glb"),
):
    fmt = _validate_output_format(output_format)
    model_bytes, moderation, texture_moderation = await generate_checked(
        image, texture_image, texture=True, output_format=fmt
    )
    task_id = uuid4()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / f"{task_id}.{fmt}").write_bytes(model_bytes)
    return {
        "ok": True,
        "task_id": str(task_id),
        "results": {
            "moderation": moderation,
            "texture_moderation": texture_moderation,
            "model_3d": {
                "status": "success",
                "format": fmt,
                "glb_url": f"/pipeline/result/{task_id}.{fmt}",
            },
        },
    }


@app.get("/pipeline/result/{task_id}.{ext}")
async def download_pipeline_result(task_id: UUID, ext: str = "glb"):
    fmt = _validate_output_format(ext)
    model_path = OUTPUT_DIR / f"{task_id}.{fmt}"
    if not model_path.is_file():
        raise HTTPException(404, "3D model not found")
    return FileResponse(
        model_path,
        media_type=_OUTPUT_MEDIA_TYPES[fmt],
        filename=f"{task_id}.{fmt}",
    )

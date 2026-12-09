"""Shared input validation, image/mesh decoding, and self-describing parameter schemas."""

from __future__ import annotations

import base64
import io
import json
import math
from typing import Any, Dict, Iterable, List, Optional, Tuple

from PIL import Image

from .config import (
    MAX_IMAGE_PIXELS,
    MAX_IMAGE_SIZE_BYTES,
    MAX_INPUT_BYTES,
    MAX_MESH_BASE64_BYTES,
    MAX_TEXTURE_IMAGES,
    SUPPORTED_MESH_INPUT_FORMATS,
    SUPPORTED_OUTPUT_FORMATS,
    SUPPORTED_PAINT_MODES,
    SUPPORTED_TEXTURE_SUBFOLDERS,
    WorkerSettings,
)

VALID_ACTIONS = (
    "analyze",
    "generate3d",
    "pipeline",
    "raw_mesh",
    "paint",
    "capabilities",
)


def validate_image_bytes(
    data: bytes,
    allowed_formats: Optional[Iterable[str]] = None,
    max_bytes: int = MAX_IMAGE_SIZE_BYTES,
    max_pixels: int = MAX_IMAGE_PIXELS,
) -> Image.Image:
    """Validate encoded image bytes and return a normalized RGB/RGBA PIL Image."""
    if not data:
        raise ValueError("Decoded image data is empty.")
    if len(data) > max_bytes:
        raise ValueError(
            f"Image size exceeds maximum allowed limit ({len(data)} > {max_bytes} bytes)."
        )

    allowed = set(allowed_formats) if allowed_formats is not None else None
    try:
        pil_img = Image.open(io.BytesIO(data))
        if allowed is not None and pil_img.format not in allowed:
            raise ValueError(f"Unsupported image format: {pil_img.format}")
        if pil_img.width * pil_img.height > max_pixels:
            raise ValueError("Image exceeds the 16 megapixel limit.")
        pil_img.verify()
        pil_img = Image.open(io.BytesIO(data))
        has_alpha = "A" in pil_img.getbands() or "transparency" in pil_img.info
        return pil_img.convert("RGBA" if has_alpha else "RGB")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Invalid image format or corrupted image: {exc}") from exc


def decode_base64_image(
    raw_str: str,
    max_bytes: int = MAX_IMAGE_SIZE_BYTES,
    max_pixels: int = MAX_IMAGE_PIXELS,
) -> Tuple[Image.Image, bytes]:
    """Decode base64 string (with or without data URI header) to PIL Image and raw bytes."""
    if not raw_str or not isinstance(raw_str, str):
        raise ValueError("Image data is missing or not a valid string.")

    if "," in raw_str and ";base64" in raw_str:
        raw_str = raw_str.split(",", 1)[1]

    raw_str = raw_str.strip()
    if len(raw_str) > 4 * ((max_bytes + 2) // 3):
        raise ValueError("Encoded image exceeds the 6 MiB limit.")
    try:
        image_bytes = base64.b64decode(raw_str, validate=True)
    except Exception as exc:
        raise ValueError(f"Failed to decode base64 image data: {exc}") from exc

    pil_img = validate_image_bytes(
        image_bytes,
        max_bytes=max_bytes,
        max_pixels=max_pixels,
    )
    return pil_img, image_bytes


def decode_base64_mesh_bytes(
    raw_str: str,
    max_bytes: int = MAX_MESH_BASE64_BYTES,
) -> bytes:
    """Decode base64 mesh string (with optional data URI header) to raw bytes."""
    if not raw_str or not isinstance(raw_str, str):
        raise ValueError("Mesh data is missing or not a valid string.")
    if "," in raw_str and ";base64" in raw_str:
        raw_str = raw_str.split(",", 1)[1]
    raw_str = raw_str.strip()
    if len(raw_str) > 4 * ((max_bytes + 2) // 3):
        raise ValueError("Encoded mesh exceeds size limit.")
    try:
        mesh_bytes = base64.b64decode(raw_str, validate=True)
    except Exception as exc:
        raise ValueError(f"Failed to decode base64 mesh data: {exc}") from exc
    if not mesh_bytes:
        raise ValueError("Decoded mesh data is empty.")
    if len(mesh_bytes) > max_bytes:
        raise ValueError("Decoded mesh exceeds size limit.")
    return mesh_bytes


def texture_sources(job_input: Dict[str, Any]) -> List[str]:
    """Return canonical list of texture reference images from job input."""
    multiple = job_input.get("texture_images_base64") or job_input.get("texture_images")
    if multiple:
        return list(multiple)
    single = job_input.get("texture_image_base64") or job_input.get("texture_image")
    return [single] if single else []


def validate_job_input(
    job_input: Any,
    max_input_bytes: int = MAX_INPUT_BYTES,
) -> Dict[str, Any]:
    """Normalize aliases, enforce type/range/size constraints, and validate action requirements."""
    if not isinstance(job_input, dict):
        raise ValueError("Request 'input' must be a JSON object.")

    data = dict(job_input)
    action = data.get("action")
    if action not in VALID_ACTIONS:
        raise ValueError(
            f"Invalid action. Expected: {', '.join(VALID_ACTIONS)}."
        )

    aliases = {
        "image": "image_base64",
        "mesh": "mesh_base64",
        "texture_image": "texture_image_base64",
        "texture_images": "texture_images_base64",
        "texture_size": "texture_resolution",
        "subfolder": "texture_subfolder",
        "rembg": "force_rembg",
    }
    for alias, canonical in aliases.items():
        if alias in data:
            value = data.pop(alias)
            if canonical in data and data[canonical] != value:
                raise ValueError(f"Conflicting fields: {alias} and {canonical}.")
            data[canonical] = value

    ranges = {
        "seed": (0, 2**32 - 1),
        "octree_resolution": (128, 512),
        "num_inference_steps": (1, 100),
        "num_chunks": (1000, 500000),
        "face_count": (1000, 200000),
        "texture_resolution": (256, 2048),
        "bake_exp": (1, 16),
    }
    allowed = set(ranges) | {
        "action",
        "image_base64",
        "mesh_base64",
        "mesh_format",
        "texture_image_base64",
        "texture_images_base64",
        "texture",
        "guidance_scale",
        "texture_subfolder",
        "paint_mode",
        "enable_delight",
        "force_rembg",
        "output_format",
        "normalise",
        "include_thumbnail",
    }
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"Unknown input fields: {', '.join(sorted(unknown))}.")

    for key, (low, high) in ranges.items():
        if key in data and (type(data[key]) is not int or not low <= data[key] <= high):
            raise ValueError(f"{key} must be an integer between {low} and {high}.")

    if "texture_resolution" in data and data["texture_resolution"] not in (256, 512, 1024, 2048):
        raise ValueError("texture_resolution must be 256, 512, 1024 or 2048.")

    for key in ("texture", "enable_delight", "force_rembg", "normalise", "include_thumbnail"):
        if key in data and type(data[key]) is not bool:
            raise ValueError(f"{key} must be a JSON boolean.")

    if "guidance_scale" in data:
        value = data["guidance_scale"]
        if type(value) not in (int, float) or not 0 <= value <= 20 or not math.isfinite(value):
            raise ValueError("guidance_scale must be a finite number between 0 and 20.")

    if "texture_subfolder" in data and data["texture_subfolder"] not in SUPPORTED_TEXTURE_SUBFOLDERS:
        raise ValueError("Unsupported texture_subfolder.")

    if "paint_mode" in data and data["paint_mode"] not in SUPPORTED_PAINT_MODES:
        raise ValueError(f"Unsupported paint_mode. Expected: {', '.join(SUPPORTED_PAINT_MODES)}.")

    if "output_format" in data:
        fmt = data["output_format"]
        if not isinstance(fmt, str) or fmt not in SUPPORTED_OUTPUT_FORMATS:
            raise ValueError(
                f"Unsupported output_format. Expected: {', '.join(SUPPORTED_OUTPUT_FORMATS)}."
            )

    if "mesh_format" in data:
        mfmt = data["mesh_format"]
        if not isinstance(mfmt, str) or mfmt not in SUPPORTED_MESH_INPUT_FORMATS:
            raise ValueError(
                f"Unsupported mesh_format. Expected: {', '.join(SUPPORTED_MESH_INPUT_FORMATS)}."
            )

    if "texture_images_base64" in data:
        images = data["texture_images_base64"]
        if not isinstance(images, list) or not 1 <= len(images) <= MAX_TEXTURE_IMAGES:
            raise ValueError("texture_images must contain 1 to 6 images.")
        if "texture_image_base64" in data:
            raise ValueError("Use either a texture image or a texture image list, not both.")

    if action == "capabilities":
        if "mesh_base64" in data or "image_base64" in data:
            raise ValueError("capabilities action does not accept image or mesh payloads.")
        return data

    if action == "paint":
        mesh_val = data.get("mesh_base64")
        if not isinstance(mesh_val, str) or not mesh_val.strip():
            raise ValueError("paint action requires a non-empty mesh_base64 string.")
        if data.get("texture") is False:
            raise ValueError("paint action requires texture=True.")
        paint_imgs = texture_sources(data)
        if not paint_imgs and isinstance(data.get("image_base64"), str) and data["image_base64"].strip():
            paint_imgs = [data["image_base64"]]
        if not paint_imgs:
            raise ValueError("paint action requires image_base64 or texture_image(s)_base64.")
        if any(not isinstance(item, str) or not item.strip() for item in paint_imgs):
            raise ValueError("Every image must be a non-empty Base64 string.")
        if any(len(item) > max_input_bytes for item in [mesh_val, *paint_imgs]):
            raise ValueError("Encoded payload exceeds the request limit.")
    else:
        if "mesh_base64" in data or "mesh_format" in data:
            raise ValueError("mesh_base64/mesh_format are only supported for the paint action.")
        if action == "raw_mesh" and data.get("texture") is True:
            raise ValueError("raw_mesh action cannot set texture=True.")

        images = [data.get("image_base64"), *texture_sources(data)]
        if "texture_image_base64" in data:
            images.append(data["texture_image_base64"])
        if any(not isinstance(item, str) or not item.strip() for item in images):
            raise ValueError("Every image must be a non-empty Base64 string.")
        if any(len(item) > max_input_bytes for item in images):
            raise ValueError("Encoded image exceeds the request limit.")

    if len(json.dumps(data, ensure_ascii=True, allow_nan=False).encode("utf-8")) > max_input_bytes:
        raise ValueError("Input exceeds 9.5 MB; resize images before sending to Runpod.")
    return data


def get_parameter_schema(settings: Optional[WorkerSettings] = None) -> Dict[str, Any]:
    """Return JSON Schema describing supported generation and painting parameters."""
    default_steps = settings.default_inference_steps if settings else 30
    default_octree = settings.default_octree_resolution if settings else 256
    default_chunks = settings.default_shape_num_chunks if settings else 65536
    default_guidance = settings.default_guidance_scale if settings else 5.0
    default_faces = settings.default_face_count if settings else 40000
    default_tex_res = settings.default_texture_resolution if settings else 2048
    default_bake = settings.default_bake_exp if settings else 4
    default_delight = settings.enable_delight if settings else False
    default_paint_mode = settings.paint_mode if settings else "v2_0"
    default_tex_subfolder = settings.tex_subfolder if settings else "hunyuan3d-paint-v2-0"

    return {
        "parameters": {
            "seed": {
                "type": "integer",
                "description": "Random seed for deterministic shape generation",
                "default": 1234,
                "minimum": 0,
                "maximum": 2**32 - 1,
                "required": False,
            },
            "octree_resolution": {
                "type": "integer",
                "description": "Marching cubes octree grid resolution",
                "default": default_octree,
                "minimum": 128,
                "maximum": 512,
                "required": False,
            },
            "num_inference_steps": {
                "type": "integer",
                "description": "Diffusion denoising steps for shape generation",
                "default": default_steps,
                "minimum": 1,
                "maximum": 100,
                "required": False,
            },
            "num_chunks": {
                "type": "integer",
                "description": "Query points per batch during shape volume decoding",
                "default": default_chunks,
                "minimum": 1000,
                "maximum": 500000,
                "required": False,
            },
            "guidance_scale": {
                "type": "number",
                "description": "Classifier-free guidance scale",
                "default": default_guidance,
                "minimum": 0.0,
                "maximum": 20.0,
                "required": False,
            },
            "face_count": {
                "type": "integer",
                "description": "Target maximum triangle face count after cleanup/decimation",
                "default": default_faces,
                "minimum": 1000,
                "maximum": 200000,
                "required": False,
            },
            "texture": {
                "type": "boolean",
                "description": "Whether to generate texture (always true for pipeline/paint, false for raw_mesh)",
                "default": True,
                "required": False,
            },
            "texture_resolution": {
                "type": "integer",
                "description": "Baked texture resolution in pixels",
                "default": default_tex_res,
                "enum": [256, 512, 1024, 2048],
                "required": False,
            },
            "bake_exp": {
                "type": "integer",
                "description": "Texture baking exponent",
                "default": default_bake,
                "minimum": 1,
                "maximum": 16,
                "required": False,
            },
            "enable_delight": {
                "type": "boolean",
                "description": "Apply lighting removal preprocessing before texture synthesis",
                "default": default_delight,
                "required": False,
            },
            "force_rembg": {
                "type": "boolean",
                "description": "Force background removal even on RGBA images with alpha channel",
                "default": False,
                "required": False,
            },
            "texture_subfolder": {
                "type": "string",
                "description": "Hunyuan Paint checkpoint variant",
                "default": default_tex_subfolder,
                "enum": list(SUPPORTED_TEXTURE_SUBFOLDERS),
                "required": False,
            },
            "paint_mode": {
                "type": "string",
                "description": "Texture pipeline mode: color-only v2_0 (low VRAM) or full PBR v2_1_pbr",
                "default": default_paint_mode,
                "enum": list(SUPPORTED_PAINT_MODES),
                "required": False,
            },
            "output_format": {
                "type": "string",
                "description": "Export 3D file format",
                "default": "glb",
                "enum": list(SUPPORTED_OUTPUT_FORMATS),
                "required": False,
            },
            "normalise": {
                "type": "boolean",
                "description": "Normalize exported mesh scale so max bounding extent equals 1.0",
                "default": False,
                "required": False,
            },
            "include_thumbnail": {
                "type": "boolean",
                "description": "Render and return a base64 PNG preview thumbnail in the done event",
                "default": False,
                "required": False,
            },
        }
    }


def get_capabilities(settings: Optional[WorkerSettings] = None) -> Dict[str, Any]:
    """Return structured worker capabilities, limits, supported formats, and parameter schema."""
    return {
        "actions": {
            "analyze": {
                "description": "NSFW image moderation on CPU",
                "inputs": ["image_base64"],
            },
            "pipeline": {
                "description": "NSFW moderation followed by textured 3D mesh generation",
                "inputs": ["image_base64", "texture_image_base64 | texture_images_base64"],
                "outputs": list(SUPPORTED_OUTPUT_FORMATS),
            },
            "generate3d": {
                "description": "Internal pre-moderated shape + optional texture generation",
                "inputs": ["image_base64", "texture_image_base64 | texture_images_base64"],
                "outputs": list(SUPPORTED_OUTPUT_FORMATS),
            },
            "raw_mesh": {
                "description": "Fast shape-only 3D mesh generation without texture",
                "inputs": ["image_base64"],
                "outputs": list(SUPPORTED_OUTPUT_FORMATS),
            },
            "paint": {
                "description": "Texture painting on an existing 3D mesh guided by 1-6 reference images",
                "inputs": ["mesh_base64", "image_base64 | texture_image_base64 | texture_images_base64"],
                "outputs": list(SUPPORTED_OUTPUT_FORMATS),
            },
            "capabilities": {
                "description": "Inspect supported actions, formats, limits, and parameter schemas",
                "inputs": [],
            },
        },
        "models": {
            "nsfw": settings.nsfw_model_name if settings else "strangerguardhf/nsfw_image_detection",
            "shape": {
                "repo": settings.shape_model if settings else "tencent/Hunyuan3D-2.1",
                "subfolder": settings.shape_subfolder if settings else "hunyuan3d-dit-v2-1",
                "flashvdm": settings.use_flashvdm if settings else False,
                "hierarchical_decode": settings.use_hierarchical_decode if settings else True,
            },
            "texture": {
                "repo": settings.tex_model if settings else "tencent/Hunyuan3D-2",
                "subfolder": settings.tex_subfolder if settings else "hunyuan3d-paint-v2-0",
                "paint_mode": settings.paint_mode if settings else "v2_0",
                "supported_paint_modes": list(SUPPORTED_PAINT_MODES),
            },
        },
        "limits": {
            "max_image_bytes": MAX_IMAGE_SIZE_BYTES,
            "max_image_pixels": MAX_IMAGE_PIXELS,
            "max_input_bytes": MAX_INPUT_BYTES,
            "max_mesh_base64_bytes": MAX_MESH_BASE64_BYTES,
            "max_texture_images": MAX_TEXTURE_IMAGES,
        },
        "supported_output_formats": list(SUPPORTED_OUTPUT_FORMATS),
        **get_parameter_schema(settings),
    }

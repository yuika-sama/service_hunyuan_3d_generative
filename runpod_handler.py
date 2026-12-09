"""
Runpod Serverless Unified Worker Handler
Supports 6 actions:
1. analyze: NSFW detection (CPU)
2. generate3d: Hunyuan3D geometry + optional texture generation (GPU with low-VRAM offloading)
3. raw_mesh: Shape-only 3D mesh generation without texture
4. paint: Texture painting on an existing 3D mesh guided by 1-6 reference images
5. pipeline: NSFW -> textured Hunyuan3D in one queued job
6. capabilities: Self-describing worker capabilities, limits, and parameter schema
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
import traceback
from typing import Any, Dict, Generator, Optional

from core.config import (
    CHUNK_SIZE_BYTES,
    DEFAULT_BAKE_EXP,
    DEFAULT_FACE_COUNT,
    DEFAULT_INFERENCE_STEPS,
    DEFAULT_OCTREE_RESOLUTION,
    DEFAULT_SHAPE_NUM_CHUNKS,
    DEFAULT_TEXTURE_RESOLUTION,
    MAX_IMAGE_PIXELS,
    MAX_IMAGE_SIZE_BYTES,
    MAX_INPUT_BYTES,
    MAX_MESH_BASE64_BYTES,
    MAX_TEXTURE_IMAGES,
    NSFW_BAD_LABELS,
    NSFW_LABELS,
    apply_torch_transformers_shims,
    clean_vram,
    configure_runtime_env,
    get_vram_info,
    load_settings,
    resolve_volume_path,
)

# Configure environment & volume paths before any HF/torch/diffusers imports
RUNPOD_VOLUME_PATH = configure_runtime_env()

import runpod
import torch

from core.mesh_utils import MeshProcessor, is_mesh_valid
from core.streaming import chunk_bytes, stream_file_events
from core.validation import (
    decode_base64_image as _core_decode_base64_image,
    decode_base64_mesh_bytes as _core_decode_base64_mesh_bytes,
    get_capabilities,
    texture_sources,
    validate_job_input,
)

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
HUNYUAN_DIR = os.path.join(CURRENT_DIR, "3d_generative", "Hunyuan3D-2-main")
apply_torch_transformers_shims(HUNYUAN_DIR)

from adapters.hunyuan_adapter import Hunyuan3DAdapter, prepare_shape_image
from adapters.nsfw_adapter import NSFWModerationAdapter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("runpod_handler")

if RUNPOD_VOLUME_PATH and os.path.isdir(RUNPOD_VOLUME_PATH):
    logger.info("Persistent RunPod Volume detected at: %s", RUNPOD_VOLUME_PATH)
    logger.info("Model cache path (HF_HOME): %s", os.environ.get("HF_HOME"))
    logger.info("U2Net cache path (U2NET_HOME): %s", os.environ.get("U2NET_HOME"))
else:
    logger.info("No RunPod Volume mounted; models will be read/cached from local container disk.")

settings = load_settings()

NSFW_MODEL_NAME = settings.nsfw_model_name
HUNYUAN_SHAPE_MODEL = settings.shape_model
HUNYUAN_SHAPE_SUBFOLDER = settings.shape_subfolder
HUNYUAN_TEX_MODEL = settings.tex_model
HUNYUAN_TEX_SUBFOLDER = settings.tex_subfolder
HUNYUAN_SHAPE_USE_SAFETENSORS = settings.shape_use_safetensors
HUNYUAN_USE_FLASHVDM = settings.use_flashvdm
HUNYUAN_PAINT_MODE = settings.paint_mode
HUNYUAN_ENABLE_DELIGHT = settings.enable_delight


def decode_base64_image(raw_str: str):
    """Decode base64 image respecting module-level limits (supports test patching)."""
    return _core_decode_base64_image(
        raw_str,
        max_bytes=MAX_IMAGE_SIZE_BYTES,
        max_pixels=MAX_IMAGE_PIXELS,
    )


def decode_base64_mesh(raw_str: str, file_format: str = "glb"):
    """Decode base64 mesh bytes and load via MeshProcessor."""
    mesh_bytes = _core_decode_base64_mesh_bytes(raw_str, max_bytes=MAX_MESH_BASE64_BYTES)
    return MeshProcessor.load_mesh_bytes(mesh_bytes, file_format=file_format)


def validate_input(job_input: Any) -> Dict[str, Any]:
    """Validate incoming Runpod job input respecting module-level limits."""
    return validate_job_input(job_input, max_input_bytes=MAX_INPUT_BYTES)


class ModelManager:
    """Singleton-style manager delegating lifecycle and offloading to model adapters."""

    _instance = None

    def __init__(self):
        self._lock = threading.RLock()
        self._nsfw_lock = threading.RLock()
        self._shape_lock = threading.RLock()
        self._tex_lock = threading.RLock()
        self.nsfw_adapter = NSFWModerationAdapter(model_name=NSFW_MODEL_NAME)
        self.hunyuan_adapter = Hunyuan3DAdapter(settings=settings)
        self.nsfw_processor = None
        self.nsfw_model = None
        self.hunyuan_worker = None

    @classmethod
    def get_instance(cls) -> "ModelManager":
        if cls._instance is None:
            cls._instance = ModelManager()
        return cls._instance

    def load_nsfw(self):
        """Lazy load NSFW classification model on CPU."""
        with self._nsfw_lock:
            if self.nsfw_model is None:
                self.nsfw_adapter.model_name = NSFW_MODEL_NAME
                self.nsfw_processor, self.nsfw_model = self.nsfw_adapter.load()
            return self.nsfw_processor, self.nsfw_model

    def load_shape_pipeline(self):
        """Lazy load rembg and shape pipeline with CPU offloading."""
        with self._shape_lock:
            if self.hunyuan_worker is None:
                self.hunyuan_worker = {}
            self.hunyuan_adapter.rembg = self.hunyuan_worker.get("rembg")
            self.hunyuan_adapter.shape_pipeline = self.hunyuan_worker.get("shape_pipeline")
            rembg, shape_pipeline = self.hunyuan_adapter.load_shape_pipeline()
            self.hunyuan_worker["rembg"] = rembg
            self.hunyuan_worker["shape_pipeline"] = shape_pipeline
            return rembg, shape_pipeline

    @staticmethod
    def offload_tex_pipeline(tex_pipeline):
        """Offload Hunyuan3DPaintPipeline sub-models to CPU and clean VRAM."""
        Hunyuan3DAdapter.offload_tex_pipeline(tex_pipeline)

    @staticmethod
    def move_tex_pipeline(tex_pipeline, device: str):
        """Move Hunyuan3DPaintPipeline to target device."""
        Hunyuan3DAdapter.move_tex_pipeline(tex_pipeline, device)

    def load_tex_pipeline(
        self,
        subfolder: Optional[str] = None,
        paint_mode: Optional[str] = None,
    ):
        """Lazy load texture pipeline with CPU offloading."""
        with self._tex_lock:
            if self.hunyuan_worker is None:
                self.hunyuan_worker = {}
            self.hunyuan_adapter.tex_pipeline = self.hunyuan_worker.get("tex_pipeline")
            tex_pipe = self.hunyuan_adapter.load_tex_pipeline(
                subfolder=subfolder,
                paint_mode=paint_mode,
            )
            if paint_mode != "v2_1_pbr":
                self.hunyuan_worker["tex_pipeline"] = tex_pipe
            return tex_pipe

    def start_background_prewarm(self) -> Optional[threading.Thread]:
        """Pre-warm NSFW, Shape, and optionally Texture pipelines into CPU RAM concurrently."""
        from concurrent.futures import ThreadPoolExecutor

        def _prewarm():
            try:
                if self.hunyuan_worker is None:
                    self.hunyuan_worker = {}
                logger.info(
                    "[PREWARM] Loading NSFW, Shape%s pipelines into CPU RAM in parallel...",
                    " and Texture" if settings.prewarm_texture else "",
                )
                tasks = [
                    ("NSFW", self.load_nsfw),
                    ("Shape", self.load_shape_pipeline),
                ]
                if settings.prewarm_texture:
                    tasks.append(("Texture", self.load_tex_pipeline))

                with ThreadPoolExecutor(max_workers=len(tasks), thread_name_prefix="prewarm") as pool:
                    futures = [(name, pool.submit(fn)) for name, fn in tasks]
                    for name, fut in futures:
                        try:
                            fut.result()
                        except Exception as task_exc:
                            logger.warning("[PREWARM] %s prewarm failed: %s", name, task_exc)
                logger.info("[PREWARM] Parallel CPU prewarm completed.")
            except Exception as exc:
                logger.warning("[PREWARM] Background prewarm skipped/failed: %s", exc)

        thread = threading.Thread(target=_prewarm, name="model-prewarm", daemon=True)
        thread.start()
        return thread

    def load_hunyuan(self, load_texture: bool = True, texture_subfolder: Optional[str] = None):
        """Load Hunyuan3D pipelines with CPU offloading."""
        rembg, shape_pipeline = self.load_shape_pipeline()
        tex_pipeline = self.load_tex_pipeline(subfolder=texture_subfolder) if load_texture else None
        return {
            "rembg": rembg,
            "shape_pipeline": shape_pipeline,
            "tex_pipeline": tex_pipeline,
        }


model_manager = ModelManager.get_instance()


def handle_capabilities(
    job_input: Dict[str, Any], start_time: float
) -> Generator[Dict[str, Any], None, None]:
    """Return supported actions, parameter schemas, limits, and model metadata."""
    yield {
        "type": "result",
        "action": "capabilities",
        "data": get_capabilities(settings),
        "timings": {"total_ms": int((time.time() - start_time) * 1000)},
    }


def handle_analyze(
    job_input: Dict[str, Any], start_time: float
) -> Generator[Dict[str, Any], None, None]:
    """Execute NSFW classification on CPU."""
    yield {
        "type": "progress",
        "stage": "decode_input",
        "elapsed_ms": int((time.time() - start_time) * 1000),
    }

    img_str = job_input.get("image_base64") or job_input.get("image")
    pil_img, _ = decode_base64_image(img_str)
    pil_img = pil_img.convert("RGB")

    yield {
        "type": "progress",
        "stage": "worker_init",
        "elapsed_ms": int((time.time() - start_time) * 1000),
    }

    processor, model = model_manager.load_nsfw()

    yield {
        "type": "progress",
        "stage": "nsfw_inference",
        "elapsed_ms": int((time.time() - start_time) * 1000),
    }

    result = model_manager.nsfw_adapter.classify(
        pil_img, processor=processor, model=model
    )
    inference_ms = result.pop("inference_ms", 0)
    total_ms = int((time.time() - start_time) * 1000)

    yield {
        "type": "result",
        "action": "analyze",
        "data": result,
        "timings": {
            "inference_ms": inference_ms,
            "total_ms": total_ms,
        },
    }


def _run_shape_generation(
    shape_pipeline: Any,
    image_no_bg: Any,
    device: str,
    seed: int,
    octree_res: int,
    steps: int,
    guidance: float,
    start_time: float,
    num_chunks: int = DEFAULT_SHAPE_NUM_CHUNKS,
) -> Generator[Dict[str, Any], None, Any]:
    """Run shape generation inside try/finally so generator.close() always offloads to CPU."""
    logger.info("Moving shape pipeline to %s...", device)
    mesh = None
    try:
        shape_pipeline.to(device)
        yield {
            "type": "progress",
            "stage": "shape_generation",
            "elapsed_ms": int((time.time() - start_time) * 1000),
            "vram": get_vram_info(),
        }

        use_hierarchical = getattr(shape_pipeline, "_hierarchical_decode_enabled", False) is True
        can_fallback = HUNYUAN_USE_FLASHVDM or use_hierarchical

        gen_dev = device if (torch.cuda.is_available() and str(device).startswith("cuda")) else "cpu"
        try:
            generator = torch.Generator(device=gen_dev).manual_seed(seed)
            outputs = shape_pipeline(
                image=image_no_bg,
                generator=generator,
                octree_resolution=octree_res,
                num_inference_steps=steps,
                guidance_scale=guidance,
                num_chunks=num_chunks,
                enable_pbar=False,
            )
            if outputs and len(outputs) > 0:
                mesh = outputs[0]
        except Exception as exc:
            if not can_fallback:
                raise
            logger.warning("Shape generation with accelerated decoding encountered an error: %s", exc)

        if can_fallback and not is_mesh_valid(mesh):
            logger.warning(
                "Shape generation returned an empty mesh; retrying once with the standard decoder..."
            )
            try:
                shape_pipeline.enable_flashvdm(enabled=False)
                generator = torch.Generator(device=gen_dev).manual_seed(seed)
                fallback_octree = min(octree_res, 256)
                outputs = shape_pipeline(
                    image=image_no_bg,
                    generator=generator,
                    octree_resolution=fallback_octree,
                    num_inference_steps=steps,
                    guidance_scale=guidance,
                    num_chunks=num_chunks,
                    enable_pbar=False,
                )
                if outputs and len(outputs) > 0:
                    mesh = outputs[0]
            finally:
                try:
                    if HUNYUAN_USE_FLASHVDM:
                        topk = "merge" if "mini" in HUNYUAN_SHAPE_MODEL.lower() else "mean"
                        shape_pipeline.enable_flashvdm(topk_mode=topk, mc_algo="mc")
                    elif use_hierarchical:
                        shape_pipeline.enable_flashvdm(
                            enabled=True,
                            adaptive_kv_selection=False,
                            mc_algo="mc",
                            replace_vae=False,
                        )
                except Exception:
                    pass
    finally:
        shape_pipeline.to("cpu")
        clean_vram()

    if not is_mesh_valid(mesh):
        raise RuntimeError("Hunyuan3D shape generation returned empty mesh.")
    return mesh


def _run_cleanup_and_export(
    mesh: Any,
    face_count: int,
    output_format: str,
    normalise: bool,
    include_thumbnail: bool,
    start_time: float,
    timings: Dict[str, int],
    skip_cleanup: bool = False,
) -> Generator[Dict[str, Any], None, None]:
    """Optional mesh cleanup, normalization, export, streaming chunks, and metadata summary."""
    clean_ms = 0
    if not skip_cleanup:
        from hy3dgen.shapegen import DegenerateFaceRemover, FaceReducer, FloaterRemover

        yield {
            "type": "progress",
            "stage": "mesh_cleanup",
            "elapsed_ms": int((time.time() - start_time) * 1000),
        }
        t_clean_start = time.time()
        try:
            mesh = MeshProcessor.cleanup_mesh(
                mesh,
                face_count=face_count,
                floater_remover_cls=FloaterRemover,
                degenerate_remover_cls=DegenerateFaceRemover,
                face_reducer_cls=FaceReducer,
            )
        except Exception as exc:
            logger.warning("Mesh post-processing encountered an error: %s. Keeping existing mesh.", exc)
        clean_ms = int((time.time() - t_clean_start) * 1000)
        clean_vram()

    if normalise:
        mesh = MeshProcessor.normalise_mesh(mesh)

    export_stage = "glb_export" if output_format == "glb" else f"{output_format}_export"
    yield {
        "type": "progress",
        "stage": export_stage,
        "elapsed_ms": int((time.time() - start_time) * 1000),
    }
    t_exp_start = time.time()
    exported_bytes = MeshProcessor.export_mesh_bytes(mesh, file_format=output_format)
    export_ms = int((time.time() - t_exp_start) * 1000)

    yield from stream_file_events(
        exported_bytes,
        file_format=output_format,
        chunk_size=CHUNK_SIZE_BYTES,
    )

    mesh_stats = MeshProcessor.get_mesh_stats(mesh)
    thumbnail_b64 = MeshProcessor.encode_thumbnail_b64(mesh) if include_thumbnail else None

    total_ms = int((time.time() - start_time) * 1000)
    done_event: Dict[str, Any] = {
        "type": "done",
        "timings": {
            **timings,
            "cleanup_ms": clean_ms,
            "export_ms": export_ms,
            "total_ms": total_ms,
        },
        "vram": get_vram_info(),
    }
    if mesh_stats:
        done_event["mesh_stats"] = mesh_stats
    if thumbnail_b64:
        done_event["thumbnail_base64"] = thumbnail_b64
    yield done_event


def handle_generate3d(
    job_input: Dict[str, Any], start_time: float
) -> Generator[Dict[str, Any], None, None]:
    """Execute Hunyuan3D shape + optional texture generation with stream chunking."""
    from hy3dgen.shapegen import DegenerateFaceRemover, FaceReducer, FloaterRemover

    yield {
        "type": "progress",
        "stage": "decode_input",
        "elapsed_ms": int((time.time() - start_time) * 1000),
    }

    img_str = job_input.get("image_base64") or job_input.get("image")
    pil_img, _ = decode_base64_image(img_str)

    seed = int(job_input.get("seed", 1234))
    octree_res = int(job_input.get("octree_resolution", DEFAULT_OCTREE_RESOLUTION))
    steps = int(job_input.get("num_inference_steps", DEFAULT_INFERENCE_STEPS))
    num_chunks = int(job_input.get("num_chunks", settings.default_shape_num_chunks))
    guidance = float(job_input.get("guidance_scale", settings.default_guidance_scale))
    face_count = int(job_input.get("face_count", DEFAULT_FACE_COUNT))
    enable_texture = bool(job_input.get("texture", True))
    force_rembg = bool(job_input.get("force_rembg", False))
    output_format = str(job_input.get("output_format", "glb"))
    normalise = bool(job_input.get("normalise", False))
    include_thumbnail = bool(job_input.get("include_thumbnail", False))

    tex_res = int(
        job_input.get("texture_resolution")
        or job_input.get("texture_size")
        or DEFAULT_TEXTURE_RESOLUTION
    )
    tex_subfolder = (
        job_input.get("texture_subfolder")
        or job_input.get("subfolder")
        or HUNYUAN_TEX_SUBFOLDER
    )
    paint_mode = job_input.get("paint_mode")
    bake_exp = int(job_input.get("bake_exp", DEFAULT_BAKE_EXP))
    enable_delight = bool(job_input.get("enable_delight", HUNYUAN_ENABLE_DELIGHT))

    texture_imgs = []
    if enable_texture:
        sources = texture_sources(job_input)
        texture_imgs = [decode_base64_image(item)[0] for item in sources] if sources else [pil_img]

    logger.info(
        "Shape config: model=%s subfolder=%s decoder=%s seed=%d octree=%d steps=%d guidance=%s faces=%d tex_res=%d bake_exp=%d delight=%s paint_mode=%s fmt=%s",
        HUNYUAN_SHAPE_MODEL,
        HUNYUAN_SHAPE_SUBFOLDER,
        "flashvdm" if HUNYUAN_USE_FLASHVDM else "standard",
        seed,
        octree_res,
        steps,
        guidance,
        face_count,
        tex_res,
        bake_exp,
        enable_delight,
        paint_mode or HUNYUAN_PAINT_MODE,
        output_format,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    yield {
        "type": "progress",
        "stage": "worker_init",
        "elapsed_ms": int((time.time() - start_time) * 1000),
        "vram": get_vram_info(),
    }

    hunyuan = model_manager.load_hunyuan(load_texture=False)
    rembg = hunyuan["rembg"]
    shape_pipeline = hunyuan["shape_pipeline"]
    tex_pipeline = hunyuan.get("tex_pipeline")

    # 1. Preprocess & background removal
    yield {
        "type": "progress",
        "stage": "preprocess",
        "elapsed_ms": int((time.time() - start_time) * 1000),
    }
    t_prep_start = time.time()
    image_no_bg = prepare_shape_image(pil_img, rembg, force_rembg=force_rembg)
    texture_images_no_bg = [
        image_no_bg if t_img is pil_img else prepare_shape_image(t_img, rembg, force_rembg=force_rembg)
        for t_img in texture_imgs
    ]
    prep_ms = int((time.time() - t_prep_start) * 1000)

    # 2. Shape generation (generator yields stage and returns mesh)
    t_shape_start = time.time()
    mesh = yield from _run_shape_generation(
        shape_pipeline=shape_pipeline,
        image_no_bg=image_no_bg,
        device=device,
        seed=seed,
        octree_res=octree_res,
        steps=steps,
        guidance=guidance,
        start_time=start_time,
        num_chunks=num_chunks,
    )
    shape_ms = int((time.time() - t_shape_start) * 1000)

    # 3. Mesh cleanup & reduction before texture synthesis
    yield {
        "type": "progress",
        "stage": "mesh_cleanup",
        "elapsed_ms": int((time.time() - start_time) * 1000),
    }
    t_clean_start = time.time()
    try:
        mesh = MeshProcessor.cleanup_mesh(
            mesh,
            face_count=face_count,
            floater_remover_cls=FloaterRemover,
            degenerate_remover_cls=DegenerateFaceRemover,
            face_reducer_cls=FaceReducer,
        )
    except Exception as exc:
        logger.warning("Mesh post-processing encountered an error: %s. Keeping existing mesh.", exc)
    clean_ms = int((time.time() - t_clean_start) * 1000)
    clean_vram()

    # 4. Texture generation
    tex_ms = 0
    if enable_texture:
        if tex_pipeline is None:
            yield {
                "type": "progress",
                "stage": "loading_texture_pipeline",
                "elapsed_ms": int((time.time() - start_time) * 1000),
                "vram": get_vram_info(),
            }
            if paint_mode and paint_mode != HUNYUAN_PAINT_MODE:
                tex_pipeline = model_manager.load_tex_pipeline(
                    subfolder=tex_subfolder, paint_mode=paint_mode
                )
            else:
                tex_pipeline = model_manager.load_tex_pipeline(subfolder=tex_subfolder)

        t_tex_start = time.time()
        yield {
            "type": "progress",
            "stage": "texture_generation",
            "elapsed_ms": int((time.time() - start_time) * 1000),
            "vram": get_vram_info(),
        }
        mesh = model_manager.hunyuan_adapter.paint_mesh(
            tex_pipeline=tex_pipeline,
            mesh=mesh,
            texture_images_no_bg=texture_images_no_bg,
            device=device,
            tex_res=tex_res,
            bake_exp=bake_exp,
            enable_delight=enable_delight,
            move_fn=model_manager.move_tex_pipeline,
            offload_fn=model_manager.offload_tex_pipeline,
        )
        visual = getattr(mesh, "visual", None)
        material = getattr(visual, "material", None)
        tex_img = getattr(material, "image", None) or getattr(material, "baseColorTexture", None)
        tex_dims = tex_img.size if tex_img is not None else (tex_res, tex_res)
        yield {
            "type": "progress",
            "stage": "texture_completed",
            "texture_resolution": list(tex_dims),
            "elapsed_ms": int((time.time() - start_time) * 1000),
            "vram": get_vram_info(),
        }
        tex_ms = int((time.time() - t_tex_start) * 1000)

    if normalise:
        mesh = MeshProcessor.normalise_mesh(mesh)

    # 5. Export & chunk streaming
    export_stage = "glb_export" if output_format == "glb" else f"{output_format}_export"
    yield {
        "type": "progress",
        "stage": export_stage,
        "elapsed_ms": int((time.time() - start_time) * 1000),
    }
    t_exp_start = time.time()
    exported_bytes = MeshProcessor.export_mesh_bytes(mesh, file_format=output_format)
    export_ms = int((time.time() - t_exp_start) * 1000)

    yield from stream_file_events(
        exported_bytes,
        file_format=output_format,
        chunk_size=CHUNK_SIZE_BYTES,
    )

    mesh_stats = MeshProcessor.get_mesh_stats(mesh)
    thumbnail_b64 = MeshProcessor.encode_thumbnail_b64(mesh) if include_thumbnail else None

    total_ms = int((time.time() - start_time) * 1000)
    done_event: Dict[str, Any] = {
        "type": "done",
        "timings": {
            "preprocess_ms": prep_ms,
            "shape_ms": shape_ms,
            "cleanup_ms": clean_ms,
            "texture_ms": tex_ms,
            "export_ms": export_ms,
            "total_ms": total_ms,
        },
        "vram": get_vram_info(),
    }
    if mesh_stats:
        done_event["mesh_stats"] = mesh_stats
    if thumbnail_b64:
        done_event["thumbnail_base64"] = thumbnail_b64
    yield done_event


def handle_raw_mesh(
    job_input: Dict[str, Any], start_time: float
) -> Generator[Dict[str, Any], None, None]:
    """Generate a shape-only 3D mesh without texture synthesis."""
    raw_input = {**job_input, "texture": False}
    yield from handle_generate3d(raw_input, start_time)


def handle_paint(
    job_input: Dict[str, Any], start_time: float
) -> Generator[Dict[str, Any], None, None]:
    """Paint texture onto an existing 3D mesh guided by 1-6 reference images."""
    yield {
        "type": "progress",
        "stage": "decode_input",
        "elapsed_ms": int((time.time() - start_time) * 1000),
    }

    mesh_format = str(job_input.get("mesh_format", "glb"))
    mesh = decode_base64_mesh(job_input["mesh_base64"], file_format=mesh_format)

    sources = texture_sources(job_input)
    if not sources:
        sources = [job_input["image_base64"]]
    texture_imgs = [decode_base64_image(src)[0] for src in sources]

    force_rembg = bool(job_input.get("force_rembg", False))
    face_count = job_input.get("face_count")
    output_format = str(job_input.get("output_format", "glb"))
    normalise = bool(job_input.get("normalise", False))
    include_thumbnail = bool(job_input.get("include_thumbnail", False))
    tex_res = int(
        job_input.get("texture_resolution")
        or job_input.get("texture_size")
        or DEFAULT_TEXTURE_RESOLUTION
    )
    tex_subfolder = (
        job_input.get("texture_subfolder")
        or job_input.get("subfolder")
        or HUNYUAN_TEX_SUBFOLDER
    )
    paint_mode = job_input.get("paint_mode")
    bake_exp = int(job_input.get("bake_exp", DEFAULT_BAKE_EXP))
    enable_delight = bool(job_input.get("enable_delight", HUNYUAN_ENABLE_DELIGHT))

    device = "cuda" if torch.cuda.is_available() else "cpu"

    yield {
        "type": "progress",
        "stage": "worker_init",
        "elapsed_ms": int((time.time() - start_time) * 1000),
        "vram": get_vram_info(),
    }

    hunyuan = model_manager.load_hunyuan(load_texture=False)
    rembg = hunyuan["rembg"]
    tex_pipeline = hunyuan.get("tex_pipeline")

    yield {
        "type": "progress",
        "stage": "preprocess",
        "elapsed_ms": int((time.time() - start_time) * 1000),
    }
    t_prep_start = time.time()
    texture_images_no_bg = [
        prepare_shape_image(t_img, rembg, force_rembg=force_rembg) for t_img in texture_imgs
    ]
    prep_ms = int((time.time() - t_prep_start) * 1000)

    if face_count is not None:
        from hy3dgen.shapegen import DegenerateFaceRemover, FaceReducer, FloaterRemover

        mesh = MeshProcessor.cleanup_mesh(
            mesh,
            face_count=int(face_count),
            floater_remover_cls=FloaterRemover,
            degenerate_remover_cls=DegenerateFaceRemover,
            face_reducer_cls=FaceReducer,
        )

    if tex_pipeline is None:
        yield {
            "type": "progress",
            "stage": "loading_texture_pipeline",
            "elapsed_ms": int((time.time() - start_time) * 1000),
            "vram": get_vram_info(),
        }
        if paint_mode and paint_mode != HUNYUAN_PAINT_MODE:
            tex_pipeline = model_manager.load_tex_pipeline(
                subfolder=tex_subfolder, paint_mode=paint_mode
            )
        else:
            tex_pipeline = model_manager.load_tex_pipeline(subfolder=tex_subfolder)

    t_tex_start = time.time()
    yield {
        "type": "progress",
        "stage": "texture_generation",
        "elapsed_ms": int((time.time() - start_time) * 1000),
        "vram": get_vram_info(),
    }
    mesh = model_manager.hunyuan_adapter.paint_mesh(
        tex_pipeline=tex_pipeline,
        mesh=mesh,
        texture_images_no_bg=texture_images_no_bg,
        device=device,
        tex_res=tex_res,
        bake_exp=bake_exp,
        enable_delight=enable_delight,
        move_fn=model_manager.move_tex_pipeline,
        offload_fn=model_manager.offload_tex_pipeline,
    )
    tex_ms = int((time.time() - t_tex_start) * 1000)

    yield {
        "type": "progress",
        "stage": "texture_completed",
        "texture_resolution": [tex_res, tex_res],
        "elapsed_ms": int((time.time() - start_time) * 1000),
        "vram": get_vram_info(),
    }

    yield from _run_cleanup_and_export(
        mesh=mesh,
        face_count=int(face_count or DEFAULT_FACE_COUNT),
        output_format=output_format,
        normalise=normalise,
        include_thumbnail=include_thumbnail,
        start_time=start_time,
        timings={"preprocess_ms": prep_ms, "texture_ms": tex_ms},
        skip_cleanup=True,
    )


def handle_pipeline(
    job_input: Dict[str, Any], start_time: float
) -> Generator[Dict[str, Any], None, None]:
    """Run moderation and textured 3D generation in one queued job."""
    moderation = None
    for event in handle_analyze(job_input, start_time):
        if event.get("type") == "result":
            moderation = event["data"]
        else:
            if event.get("type") == "progress":
                event = {**event, "stage": f"moderation.{event['stage']}"}
            yield event

    if not isinstance(moderation, dict) or type(moderation.get("is_nsfw")) is not bool:
        raise RuntimeError("NSFW stage returned no result.")
    if moderation.get("is_nsfw"):
        yield {
            "type": "error",
            "stage": "moderation",
            "error": "Image violates NSFW policy.",
            "data": moderation,
        }
        return

    texture_results = []
    for index, source in enumerate(texture_sources(job_input)):
        texture_moderation = None
        texture_input = {"image_base64": source}
        for event in handle_analyze(texture_input, start_time):
            if event.get("type") == "result":
                texture_moderation = event["data"]
            elif event.get("type") == "progress":
                yield {**event, "stage": f"texture_moderation.{event['stage']}"}

        if not isinstance(texture_moderation, dict) or type(texture_moderation.get("is_nsfw")) is not bool:
            raise RuntimeError("Texture NSFW stage returned no result.")
        if texture_moderation.get("is_nsfw"):
            yield {
                "type": "error",
                "stage": "texture_moderation",
                "error": "Texture image violates NSFW policy.",
                "data": texture_moderation,
                "image_index": index,
            }
            return
        texture_results.append(texture_moderation)
    if not texture_results:
        texture_results = [moderation]
    texture_moderation = texture_results[0] if len(texture_results) == 1 else texture_results

    yield {
        "type": "result",
        "action": "pipeline",
        "data": {"moderation": moderation, "texture_moderation": texture_moderation},
    }

    tex_res_req = (
        job_input.get("texture_resolution")
        or job_input.get("texture_size")
        or DEFAULT_TEXTURE_RESOLUTION
    )
    generate_input = {
        **job_input,
        "texture": True,
        "texture_resolution": int(tex_res_req),
    }
    for event in handle_generate3d(generate_input, start_time):
        if event.get("type") == "progress":
            event = {**event, "stage": f"generate3d.{event['stage']}"}
        yield event


def handler(job: Dict[str, Any]) -> Generator[Dict[str, Any], None, None]:
    """Main entrypoint generator for Runpod Serverless."""
    start_time = time.time()
    try:
        job_input = validate_input(job.get("input") if isinstance(job, dict) else None)
    except (ValueError, TypeError) as exc:
        yield {
            "type": "error",
            "stage": "validate_input",
            "error": str(exc),
            "timings": {"total_ms": 0},
        }
        return

    action = job_input.get("action")
    logger.info("Starting job with action='%s'", action)

    try:
        if action == "analyze":
            yield from handle_analyze(job_input, start_time)
        elif action == "generate3d":
            yield from handle_generate3d(job_input, start_time)
        elif action == "raw_mesh":
            yield from handle_raw_mesh(job_input, start_time)
        elif action == "paint":
            yield from handle_paint(job_input, start_time)
        elif action == "pipeline":
            yield from handle_pipeline(job_input, start_time)
        elif action == "capabilities":
            yield from handle_capabilities(job_input, start_time)
    except Exception as exc:
        logger.error("Error processing action '%s': %s", action, traceback.format_exc())
        yield {
            "type": "error",
            "stage": "execution",
            "error": str(exc),
            "timings": {"total_ms": int((time.time() - start_time) * 1000)},
        }
    finally:
        clean_vram()


if __name__ == "__main__":
    logger.info("Starting Runpod Serverless Worker...")
    if settings.prewarm_models:
        model_manager.start_background_prewarm()
    runpod.serverless.start({"handler": handler})

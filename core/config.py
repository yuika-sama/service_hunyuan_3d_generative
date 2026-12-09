"""Centralized configuration and runtime setup shared across Runpod worker and local gateway."""

from __future__ import annotations

from dataclasses import dataclass
import gc
import os
from pathlib import Path
import shutil
import sys
import types
from typing import Dict, Optional

# Resource & transport limits
CHUNK_SIZE_BYTES = 512 * 1024
MAX_IMAGE_SIZE_BYTES = 6 * 1024 * 1024
MAX_INPUT_BYTES = 9_500_000  # Leave room for the Runpod /run envelope (10 MB).
MAX_MESH_BASE64_BYTES = 8 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_777_216
MAX_TEXTURE_IMAGES = 6

# Default generation parameters
DEFAULT_OCTREE_RESOLUTION = 256
DEFAULT_FACE_COUNT = 40000
DEFAULT_TEXTURE_RESOLUTION = 2048
DEFAULT_BAKE_EXP = 4
DEFAULT_INFERENCE_STEPS = 30
DEFAULT_SHAPE_NUM_CHUNKS = 65536
DEFAULT_GUIDANCE_SCALE = 5.0

SUPPORTED_OUTPUT_FORMATS = ("glb", "obj", "ply")
SUPPORTED_MESH_INPUT_FORMATS = ("glb", "obj", "ply")
SUPPORTED_PAINT_MODES = ("v2_0", "v2_1_pbr")
SUPPORTED_TEXTURE_SUBFOLDERS = (
    "hunyuan3d-paint-v2-0",
    "hunyuan3d-paint-v2-0-turbo",
)

NSFW_LABELS = [
    "Anime Picture",
    "Hentai",
    "Normal",
    "Pornography",
    "Enticing or Sensual",
]
NSFW_BAD_LABELS = {"Pornography", "Hentai", "Enticing or Sensual"}


def install_safe_copymode() -> None:
    """Monkeypatch shutil.copymode to prevent PermissionError on RunPod Network Volumes."""
    if getattr(shutil.copymode, "_bookaria_safe", False):
        return
    orig_copymode = shutil.copymode

    def _safe_copymode(src, dst, *args, **kwargs):
        try:
            orig_copymode(src, dst, *args, **kwargs)
        except PermissionError:
            pass
        except OSError as exc:
            if exc.errno == 1:
                pass
            else:
                raise

    _safe_copymode._bookaria_safe = True
    shutil.copymode = _safe_copymode


def resolve_volume_path() -> str:
    """Resolve persistent Runpod volume mount path if available."""
    custom = os.getenv("RUNPOD_VOLUME_PATH")
    if custom and os.path.isdir(custom):
        return custom
    if os.path.isdir("/runpod-volume"):
        return "/runpod-volume"
    if os.path.isdir("/workspace") and os.access("/workspace", os.W_OK):
        return "/workspace"
    return ""


def configure_runtime_env() -> str:
    """Configure HuggingFace, Torch, U2Net, and Triton caches and return detected volume path."""
    install_safe_copymode()
    os.environ.setdefault("HF_MODULES_CACHE", "/tmp/bookaria-hf-modules")

    volume_path = resolve_volume_path()
    if volume_path:
        os.environ.setdefault("HF_HOME", os.path.join(volume_path, "huggingface"))
        os.environ.setdefault("TORCH_HOME", os.path.join(volume_path, "cache", "torch"))
        os.environ.setdefault("U2NET_HOME", os.path.join(volume_path, "cache", "u2net"))
        os.environ.setdefault("HY3DGEN_MODELS", os.path.join(volume_path, "models"))
        os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(volume_path, "cache", "triton"))
        for cache_dir in (
            os.environ["HF_HOME"],
            os.environ["TORCH_HOME"],
            os.environ["U2NET_HOME"],
            os.environ["HY3DGEN_MODELS"],
            os.environ["TRITON_CACHE_DIR"],
        ):
            try:
                os.makedirs(cache_dir, exist_ok=True)
            except OSError:
                pass

    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
    os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "600"
    os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if volume_path:
        os.environ.setdefault("HY3DGEN_FAST_CACHE", "1")
    if os.getenv("HUNYUAN_ENABLE_DELIGHT", "0").lower() not in ("1", "true"):
        os.environ.setdefault("HY3DGEN_SKIP_UNUSED_DELIGHT", "1")
    if os.getenv("HF_TOKEN") and "HUGGING_FACE_HUB_TOKEN" not in os.environ:
        os.environ["HUGGING_FACE_HUB_TOKEN"] = os.getenv("HF_TOKEN")

    return volume_path


def apply_torch_transformers_shims(hunyuan_dir: Optional[str] = None) -> None:
    """Apply PyTorch / Transformers / Hunyuan compatibility shims for CUDA/runtime imports."""
    import torch

    if not hasattr(torch, "accelerator"):
        acc_mod = types.ModuleType("accelerator")
        acc_mod.current_accelerator = (
            lambda: torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )
        acc_mod.is_available = lambda: torch.cuda.is_available()
        acc_mod.device_count = (
            lambda: torch.cuda.device_count() if torch.cuda.is_available() else 0
        )
        torch.accelerator = acc_mod

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
            torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = True

    try:
        import transformers

        for cls_name in (
            "Dinov2WithRegistersConfig",
            "Dinov2WithRegistersModel",
            "Dinov2WithRegistersPreTrainedModel",
        ):
            if not hasattr(transformers, cls_name):
                class _DummyTransformerClass:
                    pass

                setattr(transformers, cls_name, _DummyTransformerClass)
    except Exception:
        pass

    if hunyuan_dir and hunyuan_dir not in sys.path:
        sys.path.insert(0, hunyuan_dir)

    try:
        from hy3dgen.texgen.hunyuanpaint.unet import modules as unet_modules

        sys.modules.setdefault("modules", unet_modules)
    except Exception:
        pass


def get_vram_info() -> Optional[Dict[str, float]]:
    """Return current VRAM usage in MB if CUDA is available."""
    import torch

    if torch.cuda.is_available():
        return {
            "allocated_mb": round(torch.cuda.memory_allocated() / (1024 * 1024), 2),
            "reserved_mb": round(torch.cuda.memory_reserved() / (1024 * 1024), 2),
            "max_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2),
        }
    return None


def clean_vram() -> None:
    """Trigger Python GC and empty PyTorch CUDA cache."""
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@dataclass(frozen=True)
class WorkerSettings:
    """Unified settings loaded from environment variables."""

    nsfw_model_name: str
    shape_model: str
    shape_subfolder: str
    shape_use_safetensors: bool
    use_flashvdm: bool
    use_hierarchical_decode: bool
    prewarm_models: bool
    tex_model: str
    tex_subfolder: str
    paint_mode: str
    hunyuan_21_root: str
    default_octree_resolution: int
    default_inference_steps: int
    default_shape_num_chunks: int
    default_face_count: int
    default_texture_resolution: int
    default_bake_exp: int
    enable_delight: bool
    hunyuan_dir: str
    prewarm_texture: bool = False
    default_guidance_scale: float = DEFAULT_GUIDANCE_SCALE

    @property
    def default_output_format(self) -> str:
        return "glb"


def load_settings(base_dir: Optional[Path] = None) -> WorkerSettings:
    """Load WorkerSettings from the current environment."""
    root = base_dir or Path(__file__).resolve().parent.parent
    hunyuan_dir = str(root / "3d_generative" / "Hunyuan3D-2-main")
    shape_model = os.getenv("HUNYUAN_SHAPE_MODEL", "tencent/Hunyuan3D-2.1")
    shape_subfolder = os.getenv("HUNYUAN_SHAPE_SUBFOLDER", "hunyuan3d-dit-v2-1")
    use_flashvdm = "turbo" in shape_subfolder.lower()

    paint_mode = os.getenv("HUNYUAN_PAINT_MODE", "v2_0")
    if paint_mode not in SUPPORTED_PAINT_MODES:
        paint_mode = "v2_0"

    return WorkerSettings(
        nsfw_model_name=os.getenv("NSFW_MODEL_NAME", "strangerguardhf/nsfw_image_detection"),
        shape_model=shape_model,
        shape_subfolder=shape_subfolder,
        shape_use_safetensors=not shape_model.endswith("Hunyuan3D-2.1"),
        use_flashvdm=use_flashvdm,
        use_hierarchical_decode=os.getenv("HUNYUAN_HIERARCHICAL_DECODE", "1").lower()
        in ("1", "true"),
        prewarm_models=os.getenv("PREWARM_MODELS", "1").lower() in ("1", "true"),
        tex_model=os.getenv("HUNYUAN_TEX_MODEL", "tencent/Hunyuan3D-2"),
        tex_subfolder=os.getenv("HUNYUAN_TEX_SUBFOLDER", "hunyuan3d-paint-v2-0"),
        paint_mode=paint_mode,
        hunyuan_21_root=os.getenv(
            "HUNYUAN_21_ROOT",
            str(root / "3d_generative" / "Hunyuan3D-2.1"),
        ),
        default_octree_resolution=int(
            os.getenv("DEFAULT_OCTREE_RESOLUTION", str(DEFAULT_OCTREE_RESOLUTION))
        ),
        default_inference_steps=5
        if use_flashvdm
        else int(os.getenv("DEFAULT_INFERENCE_STEPS", str(DEFAULT_INFERENCE_STEPS))),
        default_shape_num_chunks=int(
            os.getenv("DEFAULT_SHAPE_NUM_CHUNKS", str(DEFAULT_SHAPE_NUM_CHUNKS))
        ),
        default_face_count=int(os.getenv("DEFAULT_FACE_COUNT", str(DEFAULT_FACE_COUNT))),
        default_texture_resolution=int(
            os.getenv("DEFAULT_TEXTURE_RESOLUTION", str(DEFAULT_TEXTURE_RESOLUTION))
        ),
        default_bake_exp=int(os.getenv("DEFAULT_BAKE_EXP", str(DEFAULT_BAKE_EXP))),
        enable_delight=os.getenv("HUNYUAN_ENABLE_DELIGHT", "0").lower() in ("1", "true"),
        hunyuan_dir=hunyuan_dir,
        prewarm_texture=os.getenv("PREWARM_TEXTURE", "0").lower() in ("1", "true"),
        default_guidance_scale=float(
            os.getenv("DEFAULT_GUIDANCE_SCALE", str(DEFAULT_GUIDANCE_SCALE))
        ),
    )

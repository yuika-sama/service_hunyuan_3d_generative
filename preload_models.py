"""
Preload helper for Runpod Serverless Worker.
Pre-downloads rembg, Hunyuan3D model weights, and NSFW models to local cache or Network Volume.
Ensures only the selected shape checkpoint is fetched.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from core.config import (
    apply_torch_transformers_shims,
    configure_runtime_env,
    load_settings,
    resolve_volume_path,
)

VOLUME_PATH = configure_runtime_env()

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
HUNYUAN_DIR = os.path.join(CURRENT_DIR, "3d_generative", "Hunyuan3D-2-main")
_SETTINGS = load_settings(Path(CURRENT_DIR))

HUNYUAN_SHAPE_MODEL = _SETTINGS.shape_model
HUNYUAN_SHAPE_SUBFOLDER = _SETTINGS.shape_subfolder
HUNYUAN_SHAPE_USE_SAFETENSORS = _SETTINGS.shape_use_safetensors

apply_torch_transformers_shims(HUNYUAN_DIR)


def _nsfw_snapshot_cached(model_name: str) -> bool:
    """Return True if a complete, valid HuggingFace snapshot for the NSFW classifier exists locally."""
    import json

    hf_home = Path(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")))
    for candidate in (model_name, model_name.replace("_", "-")):
        snaps = hf_home / "hub" / f"models--{candidate.replace('/', '--')}" / "snapshots"
        if not snaps.is_dir():
            continue
        for snap in snaps.iterdir():
            cfg = snap / "config.json"
            prep = snap / "preprocessor_config.json"
            has_weights = (snap / "model.safetensors").is_file() or (
                snap / "pytorch_model.bin"
            ).is_file()
            if not (cfg.is_file() and prep.is_file() and has_weights):
                continue
            try:
                json.loads(cfg.read_text(encoding="utf-8"))
                json.loads(prep.read_text(encoding="utf-8"))
                return True
            except (OSError, UnicodeError, ValueError):
                continue
    return False


def preload_shape_checkpoint():
    """Download shape weights without instantiating the multi-GB model."""
    from hy3dgen.shape_checkpoint import smart_load_model

    return smart_load_model(
        HUNYUAN_SHAPE_MODEL,
        HUNYUAN_SHAPE_SUBFOLDER,
        HUNYUAN_SHAPE_USE_SAFETENSORS,
        "fp16",
    )


def preload(full_texture: bool = False, include_nsfw: bool = False):
    failures = []
    active_cache = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    print("=" * 60)
    print(f" [PRELOAD] Starting model preload (full_texture={full_texture}, include_nsfw={include_nsfw})...")
    print(f" [PRELOAD] Active HF Cache directory: {active_cache}")
    if VOLUME_PATH and os.path.isdir(VOLUME_PATH):
        print(f" [PRELOAD] Persistent RunPod Volume: {VOLUME_PATH}")
    else:
        print(" [PRELOAD] Running on container disk (RunPod Volume not detected).")
    print("=" * 60)

    print("[PRELOAD] 1/4 Checking / downloading BackgroundRemover model (u2net.onnx)...")
    try:
        u2net_home = os.environ.get("U2NET_HOME", os.path.expanduser("~/.u2net"))
        u2net_path = os.path.join(u2net_home, "u2net.onnx")
        if os.path.isfile(u2net_path) and os.path.getsize(u2net_path) < 10000:
            print(f"[PRELOAD REPAIR] Removing truncated/corrupt u2net model at {u2net_path}")
            try:
                os.remove(u2net_path)
            except OSError:
                pass
        if os.path.isfile(u2net_path) and os.path.getsize(u2net_path) >= 100 * 1024 * 1024:
            print("[PRELOAD] BackgroundRemover (u2net.onnx) already cached; skipping RAM load.")
        else:
            from hy3dgen.rembg import BackgroundRemover

            BackgroundRemover()
            print("[PRELOAD] BackgroundRemover ready.")
    except Exception as e:
        print(f"[PRELOAD WARNING] BackgroundRemover failed: {e}")
        failures.append("BackgroundRemover")

    print("[PRELOAD] 2/4 Checking / downloading Hunyuan3D shape model...")
    try:
        preload_shape_checkpoint()
        print("[PRELOAD] Hunyuan3D shape model ready.")
    except Exception as e:
        print(f"[PRELOAD WARNING] Hunyuan3D shape model failed: {e}")
        failures.append("shape")

    if full_texture:
        print("[PRELOAD] 3/4 Checking / downloading Hunyuan3D texture model...")
        try:
            from hy3dgen.texgen import Hunyuan3DPaintPipeline

            Hunyuan3DPaintPipeline.resolve_config(
                os.getenv("HUNYUAN_TEX_MODEL", "tencent/Hunyuan3D-2"),
                subfolder=os.getenv("HUNYUAN_TEX_SUBFOLDER", "hunyuan3d-paint-v2-0"),
            )
            print("[PRELOAD] Hunyuan3D texture model ready.")
        except Exception as e:
            print(f"[PRELOAD WARNING] Hunyuan3D texture model failed during preload: {e}")
            import traceback

            traceback.print_exc()
            failures.append("texture")

    if include_nsfw:
        print("[PRELOAD] 4/4 Checking / downloading NSFW classification model...")
        nsfw_name = os.getenv("NSFW_MODEL_NAME", "strangerguardhf/nsfw_image_detection")
        try:
            if _nsfw_snapshot_cached(nsfw_name):
                print("[PRELOAD] NSFW classification snapshot already cached; skipping RAM load.")
            else:
                from transformers import AutoImageProcessor, SiglipForImageClassification

                try:
                    AutoImageProcessor.from_pretrained(nsfw_name)
                    SiglipForImageClassification.from_pretrained(nsfw_name)
                except Exception as load_err:
                    print(
                        f"[PRELOAD WARNING] Initial NSFW load failed ({load_err}). Cleaning corrupt cache and retrying..."
                    )
                    hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
                    for repo_name in [
                        "models--strangerguardhf--nsfw_image_detection",
                        "models--strangerguardhf--nsfw-image-detection",
                    ]:
                        repo_dir = Path(hf_home) / "hub" / repo_name
                        if repo_dir.exists():
                            print(f"[PRELOAD REPAIR] Removing corrupt cache at {repo_dir}")
                            shutil.rmtree(repo_dir, ignore_errors=True)
                    fallback_name = (
                        "strangerguardhf/nsfw-image-detection"
                        if nsfw_name == "strangerguardhf/nsfw_image_detection"
                        else nsfw_name
                    )
                    try:
                        AutoImageProcessor.from_pretrained(nsfw_name, force_download=True)
                        SiglipForImageClassification.from_pretrained(nsfw_name, force_download=True)
                    except Exception:
                        AutoImageProcessor.from_pretrained(fallback_name, force_download=True)
                        SiglipForImageClassification.from_pretrained(fallback_name, force_download=True)
                print("[PRELOAD] NSFW classification model ready.")
        except Exception as e:
            print(f"[PRELOAD WARNING] NSFW model preload failed: {e}")

    if failures:
        raise RuntimeError(f"Model preload failed: {', '.join(failures)}")

    print("=" * 60)
    print(" [PRELOAD] Preload process completed successfully.")
    print("=" * 60)


if __name__ == "__main__":
    is_full = "--full" in sys.argv
    is_nsfw = "--nsfw" in sys.argv
    preload(full_texture=is_full, include_nsfw=is_nsfw)

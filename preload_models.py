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

    baked_hf = Path(os.getenv("BAKED_MODELS_DIR", "/app/baked_models")) / "huggingface"
    hf_home = Path(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")))
    for base in (baked_hf, hf_home):
        for candidate in (model_name, model_name.replace("_", "-")):
            snaps = base / "hub" / f"models--{candidate.replace('/', '--')}" / "snapshots"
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


def _preload_marker_path() -> Path | None:
    """Return the persistent preload marker path on the mounted RunPod volume, if any."""
    vol = resolve_volume_path()
    if vol and os.path.isdir(vol):
        return Path(vol) / ".preload_done.json"
    return None


def _expected_marker_payload(full_texture: bool, include_nsfw: bool) -> dict:
    return {
        "shape_model": os.getenv("HUNYUAN_SHAPE_MODEL", HUNYUAN_SHAPE_MODEL),
        "shape_subfolder": os.getenv("HUNYUAN_SHAPE_SUBFOLDER", HUNYUAN_SHAPE_SUBFOLDER),
        "tex_model": os.getenv("HUNYUAN_TEX_MODEL", "tencent/Hunyuan3D-2"),
        "tex_subfolder": os.getenv("HUNYUAN_TEX_SUBFOLDER", "hunyuan3d-paint-v2-0"),
        "nsfw_model": os.getenv("NSFW_MODEL_NAME", "strangerguardhf/nsfw_image_detection"),
        "full_texture": bool(full_texture),
        "include_nsfw": bool(include_nsfw),
    }


def _is_preload_marker_valid(full_texture: bool, include_nsfw: bool) -> bool:
    """Return True if the persistent volume already completed preload for the current config."""
    import json

    if os.getenv("PRELOAD_FORCE", "0").lower() in ("1", "true"):
        return False
    marker = _preload_marker_path()
    if marker is None or not marker.is_file():
        return False
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return False
    expected = _expected_marker_payload(full_texture, include_nsfw)
    if not isinstance(data, dict):
        return False
    for k, v in expected.items():
        if k in ("full_texture", "include_nsfw"):
            # A previous --full/--nsfw run also satisfies non-full/non-nsfw runs.
            if v and not data.get(k):
                return False
        elif data.get(k) != v:
            return False

    hf_home = Path(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")))
    u2net_home = Path(os.environ.get("U2NET_HOME", os.path.expanduser("~/.u2net")))
    u2net_file = u2net_home / "u2net.onnx"
    baked_u2net = Path(os.getenv("BAKED_MODELS_DIR", "/app/baked_models")) / "u2net" / "u2net.onnx"
    if not hf_home.is_dir():
        return False
    has_u2net = (u2net_file.is_file() and u2net_file.stat().st_size >= 100 * 1024 * 1024) or (
        baked_u2net.is_file() and baked_u2net.stat().st_size >= 100 * 1024 * 1024
    )
    if not has_u2net:
        return False
    if include_nsfw and not _nsfw_snapshot_cached(expected["nsfw_model"]):
        return False
    return True


def _write_preload_marker(full_texture: bool, include_nsfw: bool) -> None:
    import json

    marker = _preload_marker_path()
    if marker is None:
        return
    try:
        payload = _expected_marker_payload(full_texture, include_nsfw)
        tmp = marker.with_name(f".{marker.name}.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, marker)
    except OSError as exc:
        print(f"[PRELOAD WARNING] Could not write preload marker: {exc}")


def preload(full_texture: bool = False, include_nsfw: bool = False):
    if _is_preload_marker_valid(full_texture, include_nsfw):
        print("[PRELOAD] Valid preload marker found on volume; skipping redundant checks.")
        return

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
        baked_u2net = Path(os.getenv("BAKED_MODELS_DIR", "/app/baked_models")) / "u2net" / "u2net.onnx"
        u2net_home = os.environ.get("U2NET_HOME", os.path.expanduser("~/.u2net"))
        u2net_path = os.path.join(u2net_home, "u2net.onnx")
        if os.path.isfile(u2net_path) and os.path.getsize(u2net_path) < 10000:
            print(f"[PRELOAD REPAIR] Removing truncated/corrupt u2net model at {u2net_path}")
            try:
                os.remove(u2net_path)
            except OSError:
                pass
        if (baked_u2net.is_file() and baked_u2net.stat().st_size >= 100 * 1024 * 1024) or (
            os.path.isfile(u2net_path) and os.path.getsize(u2net_path) >= 100 * 1024 * 1024
        ):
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

    _write_preload_marker(full_texture, include_nsfw)
    print("=" * 60)
    print(" [PRELOAD] Preload process completed successfully.")
    print("=" * 60)


if __name__ == "__main__":
    is_full = "--full" in sys.argv
    is_nsfw = "--nsfw" in sys.argv
    preload(full_texture=is_full, include_nsfw=is_nsfw)

"""Hunyuan3D adapter supporting shape generation, texture painting, and CPU/GPU offloading."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import sys
import tempfile
import traceback
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image
import torch

from core.config import WorkerSettings, clean_vram
from core.fast_cache import stage_directory_to_local, stage_file_to_local
from core.mesh_utils import is_mesh_valid
from core.validation import get_parameter_schema

from .base import AdapterStatus, BaseAdapter

try:
    import numpy as np
except ImportError:
    np = None

logger = logging.getLogger(__name__)


def prepare_shape_image(
    image: Image.Image,
    rembg: Any,
    force_rembg: bool = False,
) -> Image.Image:
    """Keep a supplied cutout intact; infer alpha only for opaque inputs; ensure RGBA."""
    if not force_rembg and image.mode == "RGBA":
        alpha = image.getchannel("A")
        alpha_min, alpha_max = alpha.getextrema()
        if alpha_max == 0:
            raise ValueError("Image alpha channel is fully transparent.")
        if np is not None:
            alpha_arr = np.array(alpha)
            transparent_ratio = float(np.mean(alpha_arr < 128))
            if transparent_ratio > 0.03:
                return image
        elif alpha_min < 255:
            return image
    res = rembg(image)
    if res.mode != "RGBA":
        res = res.convert("RGBA")
    return res


class Hunyuan3DAdapter(BaseAdapter):
    """
    Adapter for Hunyuan3D shape generation and texture painting.

    Supports:
    - Low-VRAM CPU/GPU offloading between shape and texture phases
    - Default hybrid pipeline (Hunyuan3D-2.1 shape + Hunyuan3D-2.0 paint)
    - Optional full PBR paint pipeline (Hunyuan3D-2.1 hy3dpaint) via paint_mode='v2_1_pbr'
    - Both end-to-end image-to-3D and standalone mesh painting
    """

    def __init__(self, settings: WorkerSettings):
        super().__init__(model_id=settings.shape_model, feature_type="image_to_3d")
        self.settings = settings
        self.rembg = None
        self.shape_pipeline = None
        self.tex_pipeline = None
        self.tex_pbr_pipeline = None

    def load_shape_pipeline(self) -> Tuple[Any, Any]:
        """Lazy load rembg and shape pipeline with CPU offloading."""
        if self.rembg is None:
            logger.info("Loading BackgroundRemover (rembg)...")
            u2net_home = os.environ.get("U2NET_HOME", os.path.expanduser("~/.u2net"))
            u2net_path = os.path.join(u2net_home, "u2net.onnx")
            baked_u2net = Path(os.getenv("BAKED_MODELS_DIR", "/app/baked_models")) / "u2net" / "u2net.onnx"
            if baked_u2net.is_file() and baked_u2net.stat().st_size >= 100 * 1024 * 1024:
                os.environ["U2NET_HOME"] = str(baked_u2net.parent)
            else:
                if os.path.isfile(u2net_path) and os.path.getsize(u2net_path) < 10000:
                    logger.warning("Removing truncated/corrupt u2net model at %s", u2net_path)
                    try:
                        os.remove(u2net_path)
                    except OSError:
                        pass
                elif os.path.isfile(u2net_path):
                    staged_u2net = stage_file_to_local(Path(u2net_path), "u2net/u2net.onnx")
                    if staged_unet := (staged_u2net if staged_u2net != Path(u2net_path) else None):
                        os.environ["U2NET_HOME"] = str(staged_unet.parent)
            from hy3dgen.rembg import BackgroundRemover

            self.rembg = BackgroundRemover()

        if self.shape_pipeline is None:
            logger.info(
                "Loading shape model %s (subfolder: %s)...",
                self.settings.shape_model,
                self.settings.shape_subfolder,
            )
            from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

            shape_pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
                self.settings.shape_model,
                subfolder=self.settings.shape_subfolder,
                use_safetensors=self.settings.shape_use_safetensors,
                device="cpu",
            )
            if self.settings.use_flashvdm:
                try:
                    topk = "merge" if "mini" in self.settings.shape_model.lower() else "mean"
                    shape_pipeline.enable_flashvdm(topk_mode=topk, mc_algo="mc")
                except Exception as exc:
                    logger.warning("Could not enable flashvdm: %s", exc)
            elif self.settings.use_hierarchical_decode:
                try:
                    shape_pipeline.enable_flashvdm(
                        enabled=True,
                        adaptive_kv_selection=False,
                        mc_algo="mc",
                        replace_vae=False,
                    )
                    shape_pipeline._hierarchical_decode_enabled = True
                    logger.info("Enabled HierarchicalVolumeDecoding for faster shape surface extraction.")
                except Exception as exc:
                    logger.warning("Could not enable hierarchical volume decoding: %s", exc)
            self.shape_pipeline = shape_pipeline

        clean_vram()
        self.status = AdapterStatus.LOADED
        return self.rembg, self.shape_pipeline

    @staticmethod
    def move_tex_pipeline(tex_pipeline: Any, device: str) -> None:
        """Move Hunyuan3DPaintPipeline to target device."""
        if tex_pipeline is None:
            return
        if hasattr(tex_pipeline, "to"):
            try:
                tex_pipeline.to(device)
                return
            except Exception as exc:
                logger.warning("Failed to move tex_pipeline to %s: %s", device, exc)
        if hasattr(tex_pipeline, "models"):
            for model_name, model_obj in tex_pipeline.models.items():
                if hasattr(model_obj, "to"):
                    try:
                        model_obj.to(device)
                    except Exception as exc:
                        logger.warning("Failed to move %s to %s: %s", model_name, device, exc)
                elif hasattr(model_obj, "pipeline") and model_obj.pipeline is not None:
                    try:
                        model_obj.pipeline.to(device)
                    except Exception as exc:
                        logger.warning("Failed to move %s to %s: %s", model_name, device, exc)

    @staticmethod
    def offload_tex_pipeline(tex_pipeline: Any) -> None:
        """Offload Hunyuan3DPaintPipeline sub-models to CPU and clean VRAM."""
        Hunyuan3DAdapter.move_tex_pipeline(tex_pipeline, "cpu")
        clean_vram()

    def load_tex_pipeline(
        self,
        subfolder: Optional[str] = None,
        paint_mode: Optional[str] = None,
    ) -> Any:
        """Lazy load texture pipeline (v2_0 color-only or optional v2_1_pbr)."""
        mode = paint_mode or self.settings.paint_mode
        if mode == "v2_1_pbr":
            return self._load_pbr_21_pipeline()

        target_subfolder = subfolder or self.settings.tex_subfolder
        current_tex_pipe = self.tex_pipeline
        current_subfolder = getattr(current_tex_pipe, "_loaded_subfolder", None)
        if current_tex_pipe is not None and current_subfolder == target_subfolder:
            return current_tex_pipe

        self.tex_pipeline = None
        del current_tex_pipe
        clean_vram()

        logger.info(
            "Loading texture model %s (subfolder: %s)...",
            self.settings.tex_model,
            target_subfolder,
        )
        from hy3dgen.texgen import Hunyuan3DPaintPipeline

        tex_source = self.settings.tex_model
        if not os.path.isdir(tex_source):
            hy3d_base = os.path.expanduser(os.environ.get("HY3DGEN_MODELS", "~/.cache/hy3dgen"))
            cached_model_root = Path(hy3d_base) / tex_source
            cached_subfolder = cached_model_root / target_subfolder
            if cached_subfolder.is_dir() and (cached_subfolder / "model_index.json").is_file():
                staged_sub = stage_directory_to_local(
                    cached_subfolder,
                    f"texture/{tex_source}/{target_subfolder}",
                    skip_exts=(".ckpt", ".pt", ".onnx"),
                    skip_rel_paths=("unet/diffusion_pytorch_model.safetensors",),
                )
                if staged_sub != cached_subfolder:
                    tex_source = str(staged_sub.parent)

        try:
            tex_pipeline = Hunyuan3DPaintPipeline.from_pretrained(
                tex_source, subfolder=target_subfolder
            )
            tex_pipeline._loaded_subfolder = target_subfolder
            tex_pipeline._paint_mode = "v2_0"
            self.tex_pipeline = tex_pipeline
            logger.info("Texture pipeline loaded.")
        except Exception as exc:
            logger.error("Failed to load texture model: %s\n%s", exc, traceback.format_exc())
            if target_subfolder != "hunyuan3d-paint-v2-0-turbo":
                logger.warning("Attempting fallback to 'hunyuan3d-paint-v2-0-turbo'...")
                try:
                    tex_pipeline = Hunyuan3DPaintPipeline.from_pretrained(
                        self.settings.tex_model, subfolder="hunyuan3d-paint-v2-0-turbo"
                    )
                    tex_pipeline._loaded_subfolder = "hunyuan3d-paint-v2-0-turbo"
                    tex_pipeline._paint_mode = "v2_0"
                    self.tex_pipeline = tex_pipeline
                    logger.info("Fallback turbo texture pipeline loaded.")
                except Exception as exc2:
                    logger.error("Fallback turbo texture model also failed: %s", exc2)
                    self.tex_pipeline = None
            else:
                self.tex_pipeline = None

        return self.tex_pipeline

    def _load_pbr_21_pipeline(self) -> Any:
        """Optional loader for Hunyuan3D-2.1 full PBR paint pipeline (requires extra weights & VRAM)."""
        if self.tex_pbr_pipeline is not None:
            return self.tex_pbr_pipeline

        root = Path(self.settings.hunyuan_21_root)
        if not root.exists():
            raise RuntimeError(
                f"paint_mode='v2_1_pbr' requested, but HUNYUAN_21_ROOT does not exist: {root}"
            )
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))

        from hy3dpaint.textureGenPipeline import (
            Hunyuan3DPaintConfig,
            Hunyuan3DPaintPipeline as PBR21PaintPipeline,
        )

        conf = Hunyuan3DPaintConfig(6, 512)
        conf.multiview_cfg_path = str(root / "hy3dpaint/cfgs/hunyuan-paint-pbr.yaml")
        conf.custom_pipeline = str(root / "hy3dpaint/hunyuanpaintpbr")
        conf.multiview_pretrained_path = os.getenv(
            "HUNYUAN_21_MODEL_PATH", self.settings.shape_model
        )
        pipeline = PBR21PaintPipeline(conf)
        pipeline._paint_mode = "v2_1_pbr"
        self.tex_pbr_pipeline = pipeline
        return self.tex_pbr_pipeline

    def load(self, load_texture: bool = True, texture_subfolder: Optional[str] = None) -> Dict[str, Any]:
        rembg, shape_pipeline = self.load_shape_pipeline()
        tex_pipeline = self.load_tex_pipeline(subfolder=texture_subfolder) if load_texture else None
        return {
            "rembg": rembg,
            "shape_pipeline": shape_pipeline,
            "tex_pipeline": tex_pipeline,
        }

    def unload(self) -> None:
        self.rembg = None
        self.shape_pipeline = None
        self.tex_pipeline = None
        self.tex_pbr_pipeline = None
        clean_vram()
        self.status = AdapterStatus.UNLOADED

    def generate_shape(
        self,
        shape_pipeline: Any,
        image_no_bg: Image.Image,
        device: str,
        seed: int,
        octree_res: int,
        steps: int,
        guidance: float,
        use_flashvdm: bool,
    ) -> Any:
        """Run shape diffusion with FlashVDM fallback and guaranteed CPU offload."""
        logger.info("Moving shape pipeline to %s...", device)
        mesh = None
        try:
            shape_pipeline.to(device)
            gen_dev = device if (torch.cuda.is_available() and str(device).startswith("cuda")) else "cpu"
            try:
                generator = torch.Generator(device=gen_dev).manual_seed(seed)
                outputs = shape_pipeline(
                    image=image_no_bg,
                    generator=generator,
                    octree_resolution=octree_res,
                    num_inference_steps=steps,
                    guidance_scale=guidance,
                )
                if outputs and len(outputs) > 0:
                    mesh = outputs[0]
            except Exception as exc:
                if not use_flashvdm:
                    raise
                logger.warning("Shape generation with FlashVDM encountered an error: %s", exc)

            if use_flashvdm and not is_mesh_valid(mesh):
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
                    )
                    if outputs and len(outputs) > 0:
                        mesh = outputs[0]
                finally:
                    try:
                        topk = "merge" if "mini" in self.settings.shape_model.lower() else "mean"
                        shape_pipeline.enable_flashvdm(topk_mode=topk, mc_algo="mc")
                    except Exception:
                        pass
        finally:
            shape_pipeline.to("cpu")
            clean_vram()

        if not is_mesh_valid(mesh):
            raise RuntimeError("Hunyuan3D shape generation returned empty mesh.")
        return mesh

    def paint_mesh(
        self,
        tex_pipeline: Any,
        mesh: Any,
        texture_images_no_bg: List[Image.Image],
        device: str,
        tex_res: int,
        bake_exp: int,
        enable_delight: bool,
        move_fn: Any = None,
        offload_fn: Any = None,
    ) -> Any:
        """Apply texture synthesis onto an existing mesh with strict validation and CPU offload."""
        if tex_pipeline is None:
            raise RuntimeError("Texture pipeline is unavailable; refusing to return an untextured model.")

        mover = move_fn or self.move_tex_pipeline
        offloader = offload_fn or self.offload_tex_pipeline
        paint_mode = getattr(tex_pipeline, "_paint_mode", "v2_0")

        try:
            if paint_mode == "v2_1_pbr":
                return self._run_pbr_21_paint(tex_pipeline, mesh, texture_images_no_bg[0])

            mover(tex_pipeline, device)
            tex_input = (
                texture_images_no_bg[0] if len(texture_images_no_bg) == 1 else texture_images_no_bg
            )
            textured_mesh = tex_pipeline(
                mesh,
                tex_input,
                render_size=tex_res,
                texture_size=tex_res,
                bake_exp=bake_exp,
                enable_delight=enable_delight,
            )
            if (
                textured_mesh is not None
                and getattr(getattr(textured_mesh, "visual", None), "kind", None) == "texture"
            ):
                return textured_mesh
            raise RuntimeError("Texture pipeline returned a mesh without texture data.")
        except Exception as exc:
            logger.error("Texture generation encountered an error: %s\n%s", exc, traceback.format_exc())
            raise RuntimeError(
                "Texture generation failed; refusing to return an untextured model."
            ) from exc
        finally:
            if paint_mode != "v2_1_pbr":
                offloader(tex_pipeline)
            clean_vram()

    @staticmethod
    def _run_pbr_21_paint(tex_pipeline: Any, mesh: Any, ref_image: Image.Image) -> Any:
        import trimesh

        with tempfile.TemporaryDirectory() as tmpdir:
            in_mesh = os.path.join(tmpdir, "input.glb")
            in_img = os.path.join(tmpdir, "ref.png")
            out_mesh = os.path.join(tmpdir, "output.glb")
            mesh.export(in_mesh, file_type="glb")
            ref_image.save(in_img, format="PNG")
            final_path = tex_pipeline(in_mesh, in_img, out_mesh)
            return trimesh.load(final_path, force="mesh", process=False)

    def process(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError(
            "Use runpod_handler streaming generators or generate_shape/paint_mesh directly."
        )

    def get_supported_formats(self) -> Dict[str, List[str]]:
        return {
            "input": ["png", "jpg", "jpeg", "glb", "obj", "ply"],
            "output": ["glb", "obj", "ply"],
        }

    def get_parameter_schema(self) -> Dict[str, Any]:
        return get_parameter_schema(self.settings)

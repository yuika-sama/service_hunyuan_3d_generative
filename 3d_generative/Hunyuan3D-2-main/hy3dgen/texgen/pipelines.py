# Hunyuan 3D is licensed under the TENCENT HUNYUAN NON-COMMERCIAL LICENSE AGREEMENT
# except for the third-party components listed below.
# Hunyuan 3D does not impose any additional limitations beyond what is outlined
# in the repsective licenses of these third-party components.
# Users must comply with all terms and conditions of original licenses of these third-party
# components and must ensure that the usage of the third party components adheres to
# all relevant laws and regulations.

# For avoidance of doubts, Hunyuan 3D means the large language models and
# their software and algorithms, including trained model weights, parameters (including
# optimizer states), machine-learning model code, inference-enabling code, training-enabling code,
# fine-tuning enabling code and other elements of the foregoing made publicly available
# by Tencent in accordance with TENCENT HUNYUAN COMMUNITY LICENSE AGREEMENT.


import logging
import json
from pathlib import Path
import numpy as np
import os
import torch
from PIL import Image
from typing import List, Union, Optional


from .differentiable_renderer.mesh_render import MeshRender
from .utils.dehighlight_utils import Light_Shadow_Remover
from .utils.multiview_utils import Multiview_Diffusion_Net
from .utils.imagesuper_utils import Image_Super_Net
from .utils.uv_warp_utils import mesh_uv_wrap

logger = logging.getLogger(__name__)


class Hunyuan3DTexGenConfig:

    def __init__(self, light_remover_ckpt_path, multiview_ckpt_path, subfolder_name,
                 render_size=2048, texture_size=2048, bake_exp=4, merge_method='fast',
                 enable_delight=None, **kwargs):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.light_remover_ckpt_path = light_remover_ckpt_path
        self.multiview_ckpt_path = multiview_ckpt_path

        self.candidate_camera_azims = [0, 90, 180, 270, 0, 180]
        self.candidate_camera_elevs = [0, 0, 0, 0, 90, -90]
        self.candidate_view_weights = [1.0, 0.5, 0.8, 0.5, 0.2, 0.2]

        self.render_size = render_size
        self.texture_size = texture_size
        self.bake_exp = bake_exp
        self.merge_method = merge_method

        if enable_delight is None:
            enable_delight = os.environ.get("HUNYUAN_ENABLE_DELIGHT", "0").lower() in ("1", "true")
        self.enable_delight = enable_delight

        self.pipe_dict = {'hunyuan3d-paint-v2-0': 'hunyuanpaint', 'hunyuan3d-paint-v2-0-turbo': 'hunyuanpaint-turbo'}
        self.pipe_name = self.pipe_dict[subfolder_name]


class Hunyuan3DPaintPipeline:
    @classmethod
    def from_pretrained(cls, model_path, subfolder=None, **config_kwargs):
        return cls(cls.resolve_config(model_path, subfolder, **config_kwargs))

    @staticmethod
    def resolve_config(model_path, subfolder=None, **config_kwargs):
        """Resolve the cached weights without allocating a GPU pipeline."""
        if subfolder is None:
            subfolder = os.environ.get('HUNYUAN_TEX_SUBFOLDER', 'hunyuan3d-paint-v2-0')
        required_weights = [
            os.path.join(subfolder, 'unet', 'diffusion_pytorch_model.bin'),
            os.path.join(subfolder, 'vae', 'diffusion_pytorch_model.bin'),
            os.path.join(subfolder, 'text_encoder', 'pytorch_model.bin'),
        ]
        skip_delight = (
            config_kwargs.get('enable_delight') is False
            or os.getenv('HY3DGEN_SKIP_UNUSED_DELIGHT', '0') == '1'
        )
        if not skip_delight:
            required_weights.extend([
                os.path.join('hunyuan3d-delight-v2-0', 'unet', 'diffusion_pytorch_model.safetensors'),
                os.path.join('hunyuan3d-delight-v2-0', 'vae', 'diffusion_pytorch_model.safetensors'),
                os.path.join('hunyuan3d-delight-v2-0', 'text_encoder', 'model.safetensors'),
            ])
        if 'turbo' in subfolder.lower():
            required_weights.append(os.path.join(subfolder, 'image_encoder', 'model.safetensors'))

        def missing_files(root):
            return [name for name in required_weights
                    if not os.path.isfile(os.path.join(root, name))
                    or os.path.getsize(os.path.join(root, name)) <= 1000]

        def valid(dest, expected_size):
            if not dest.is_file() or dest.stat().st_size != expected_size:
                return False
            if dest.suffix == ".json":
                try:
                    json.loads(dest.read_text(encoding="utf8"))
                except (UnicodeError, ValueError):
                    return False
            return True

        def index_valid(root):
            index_path = Path(root) / subfolder / 'model_index.json'
            if not index_path.is_file():
                return False
            try:
                json.loads(index_path.read_text(encoding="utf8"))
                return True
            except (UnicodeError, ValueError):
                return False

        root = model_path
        if not os.path.isdir(model_path):
            from huggingface_hub import hf_hub_download, model_info
            base_dir = os.environ.get("HY3DGEN_MODELS", "~/.cache/hy3dgen")
            root = os.path.expanduser(os.path.join(base_dir, model_path))
            fast_cache = os.getenv("HY3DGEN_FAST_CACHE", "0") == "1"
            if fast_cache and not missing_files(root) and index_valid(root):
                return Hunyuan3DTexGenConfig(os.path.join(root, "hunyuan3d-delight-v2-0"),
                                             os.path.join(root, subfolder), subfolder, **config_kwargs)
            prefixes = (subfolder + "/",) if skip_delight else (subfolder + "/", "hunyuan3d-delight-v2-0/")
            try:
                info = model_info(model_path, files_metadata=True)
                for entry in info.siblings:
                    name = entry.rfilename
                    if not name.startswith(prefixes):
                        continue
                    if name.endswith((".ckpt", ".pt", ".onnx")) or name == f"{subfolder}/unet/diffusion_pytorch_model.safetensors":
                        continue
                    dest = Path(root) / name
                    if not valid(dest, entry.size):
                        hf_hub_download(repo_id=model_path, filename=name, local_dir=root,
                                        revision=info.sha, force_download=True)
                        if not valid(dest, entry.size):
                            raise IOError(f"Invalid paint asset {dest} after download (expected {entry.size} bytes)")
            except Exception as e:
                if missing_files(root):
                    raise
                logger.warning("Failed to query latest model info from HF Hub (%s), but local cached files are complete.", e)
        missing = missing_files(root)
        if missing:
            raise FileNotFoundError(f"Incomplete paint checkpoint in {root}: {missing}")
        return Hunyuan3DTexGenConfig(os.path.join(root, "hunyuan3d-delight-v2-0"),
                                     os.path.join(root, subfolder), subfolder, **config_kwargs)

    def __init__(self, config):
        self.config = config
        self.device = getattr(config, 'device', 'cuda' if torch.cuda.is_available() else 'cpu')
        self.models = {}
        self.render = MeshRender(
            default_resolution=self.config.render_size,
            texture_size=self.config.texture_size,
            device=self.device)

        self.load_models()

    def to(self, device):
        self.device = device
        if hasattr(self, 'render') and self.render is not None:
            if hasattr(self.render, 'to'):
                self.render.to(device)
        for model_name, model_obj in self.models.items():
            if model_obj is not None:
                if hasattr(model_obj, 'to'):
                    model_obj.to(device)
                elif hasattr(model_obj, 'pipeline') and model_obj.pipeline is not None:
                    model_obj.pipeline.to(device)
        return self

    def load_models(self):
        # empty cuda cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        # Load model
        if getattr(self.config, 'enable_delight', False):
            self.models['delight_model'] = Light_Shadow_Remover(self.config)
        else:
            self.models['delight_model'] = None
        self.models['multiview_model'] = Multiview_Diffusion_Net(self.config)
        # self.models['super_model'] = Image_Super_Net(self.config)

    def enable_model_cpu_offload(self, gpu_id: Optional[int] = None, device: Union[torch.device, str] = "cuda"):
        if self.models.get('delight_model') is not None and hasattr(self.models['delight_model'], 'pipeline') and self.models['delight_model'].pipeline is not None:
            self.models['delight_model'].pipeline.enable_model_cpu_offload(gpu_id=gpu_id, device=device)
        if self.models.get('multiview_model') is not None and hasattr(self.models['multiview_model'], 'pipeline') and self.models['multiview_model'].pipeline is not None:
            self.models['multiview_model'].pipeline.enable_model_cpu_offload(gpu_id=gpu_id, device=device)

    def render_normal_multiview(self, camera_elevs, camera_azims, use_abs_coor=True):
        normal_maps = []
        for elev, azim in zip(camera_elevs, camera_azims):
            normal_map = self.render.render_normal(
                elev, azim, use_abs_coor=use_abs_coor, return_type='pl')
            normal_maps.append(normal_map)

        return normal_maps

    def render_position_multiview(self, camera_elevs, camera_azims):
        position_maps = []
        for elev, azim in zip(camera_elevs, camera_azims):
            position_map = self.render.render_position(
                elev, azim, return_type='pl')
            position_maps.append(position_map)

        return position_maps

    def bake_from_multiview(self, views, camera_elevs,
                            camera_azims, view_weights, method='graphcut'):
        project_textures, project_weighted_cos_maps = [], []
        project_boundary_maps = []
        for view, camera_elev, camera_azim, weight in zip(
            views, camera_elevs, camera_azims, view_weights):
            project_texture, project_cos_map, project_boundary_map = self.render.back_project(
                view, camera_elev, camera_azim)
            project_cos_map = weight * (project_cos_map ** self.config.bake_exp)
            project_textures.append(project_texture)
            project_weighted_cos_maps.append(project_cos_map)
            project_boundary_maps.append(project_boundary_map)

        if method == 'fast':
            texture, ori_trust_map = self.render.fast_bake_texture(
                project_textures, project_weighted_cos_maps)
        else:
            raise f'no method {method}'
        return texture, ori_trust_map > 1E-8

    def texture_inpaint(self, texture, mask):

        texture_np = self.render.uv_inpaint(texture, mask)
        texture = torch.tensor(texture_np / 255).float().to(texture.device)

        return texture

    def recenter_image(self, image, border_ratio=0.2):
        if image.mode == 'RGB':
            return image
        elif image.mode == 'L':
            return image.convert('RGB')

        alpha_channel = np.array(image)[:, :, 3]
        non_zero_indices = np.argwhere(alpha_channel > 10)
        if non_zero_indices.size == 0:
            non_zero_indices = np.argwhere(alpha_channel > 0)
        if non_zero_indices.size == 0:
            raise ValueError("Image is fully transparent")

        min_row, min_col = non_zero_indices.min(axis=0)
        max_row, max_col = non_zero_indices.max(axis=0)

        cropped_image = image.crop((min_col, min_row, max_col + 1, max_row + 1))

        width, height = cropped_image.size
        border_width = int(width * border_ratio)
        border_height = int(height * border_ratio)

        new_width = width + 2 * border_width
        new_height = height + 2 * border_height

        square_size = max(new_width, new_height)

        new_image = Image.new('RGBA', (square_size, square_size), (255, 255, 255, 0))

        paste_x = (square_size - new_width) // 2 + border_width
        paste_y = (square_size - new_height) // 2 + border_height

        new_image.paste(cropped_image, (paste_x, paste_y))
        return new_image

    @torch.no_grad()
    def __call__(self, mesh, image, render_size=None, texture_size=None, bake_exp=None, enable_delight=None):
        if render_size is not None:
            self.config.render_size = render_size
            if hasattr(self, 'render') and self.render is not None and hasattr(self.render, 'set_default_render_resolution'):
                self.render.set_default_render_resolution(render_size)
        if texture_size is not None:
            self.config.texture_size = texture_size
            if hasattr(self, 'render') and self.render is not None and hasattr(self.render, 'set_default_texture_resolution'):
                self.render.set_default_texture_resolution(texture_size)
        if bake_exp is not None:
            self.config.bake_exp = bake_exp
        if enable_delight is None:
            enable_delight = self.config.enable_delight

        device = getattr(self, 'device', 'cuda' if torch.cuda.is_available() else 'cpu')

        if not isinstance(image, List):
            image = [image]

        images_prompt = []
        for i in range(len(image)):
            if isinstance(image[i], str):
                image_prompt = Image.open(image[i])
            else:
                image_prompt = image[i]
            images_prompt.append(image_prompt)
            
        images_prompt = [self.recenter_image(image_prompt) for image_prompt in images_prompt]

        # Ensure multiview_model is offloaded to CPU during delight and UV unwrapping to prevent VRAM spikes
        if self.models.get('multiview_model') is not None:
            if hasattr(self.models['multiview_model'], 'to'):
                self.models['multiview_model'].to('cpu')
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Stage 1: Delight / Shadow removal (Sequential VRAM management)
        if enable_delight:
            if self.models.get('delight_model') is None:
                self.models['delight_model'] = Light_Shadow_Remover(self.config)
            try:
                if hasattr(self.models['delight_model'], 'to'):
                    self.models['delight_model'].to(device)
                images_prompt = [self.models['delight_model'](img) for img in images_prompt]
            except Exception as e:
                logger.warning(f"Delight processing encountered error ({e}), proceeding with recentered input.")
            finally:
                if hasattr(self.models['delight_model'], 'to'):
                    self.models['delight_model'].to('cpu')
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        logger.info("Texture stage: UV unwrap")
        mesh = mesh_uv_wrap(mesh)

        if hasattr(self.render, 'to'):
            self.render.to(device)
        self.render.load_mesh(mesh)

        selected_camera_elevs, selected_camera_azims, selected_view_weights = \
            self.config.candidate_camera_elevs, self.config.candidate_camera_azims, self.config.candidate_view_weights

        logger.info("Texture stage: render control views")
        normal_maps = self.render_normal_multiview(
            selected_camera_elevs, selected_camera_azims, use_abs_coor=True)
        position_maps = self.render_position_multiview(
            selected_camera_elevs, selected_camera_azims)

        logger.info("Texture stage: multiview diffusion")
        # Stage 2: Multiview generation (Sequential VRAM management)
        camera_info = [(((azim // 30) + 9) % 12) // {-20: 1, 0: 1, 20: 1, -90: 3, 90: 3}[
            elev] + {-20: 0, 0: 12, 20: 24, -90: 36, 90: 40}[elev] for azim, elev in
                       zip(selected_camera_azims, selected_camera_elevs)]

        if 'multiview_model' in self.models and self.models['multiview_model'] is not None:
            try:
                if hasattr(self.models['multiview_model'], 'to'):
                    self.models['multiview_model'].to(device)
                multiviews = self.models['multiview_model'](images_prompt, normal_maps + position_maps, camera_info)
            finally:
                if hasattr(self.models['multiview_model'], 'to'):
                    self.models['multiview_model'].to('cpu')
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        else:
            raise RuntimeError("Multiview diffusion model is not initialized.")

        # Resize all multiviews to target render resolution with high quality Lanczos filter
        render_res = (self.config.render_size, self.config.render_size)
        for i in range(len(multiviews)):
            multiviews[i] = multiviews[i].resize(render_res, Image.Resampling.LANCZOS)

        # Stage 3: Texture baking and inpainting
        logger.info("Texture stage: bake texture")
        texture, mask = self.bake_from_multiview(multiviews,
                                                 selected_camera_elevs, selected_camera_azims, selected_view_weights,
                                                 method=self.config.merge_method)

        mask_np = (mask.squeeze(-1).cpu().numpy() * 255).astype(np.uint8)

        logger.info("Texture stage: inpaint texture")
        texture = self.texture_inpaint(texture, mask_np)

        self.render.set_texture(texture)
        textured_mesh = self.render.save_mesh()

        return textured_mesh

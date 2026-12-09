"""Unit tests for upgraded core, adapter, multi-format, raw_mesh, paint, capabilities, and mesh stats/thumbnail features."""

from __future__ import annotations

import base64
import io
import os
import struct
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image
from fastapi.testclient import TestClient

import gateway
import runpod_handler
from adapters import AdapterStatus, BaseAdapter, Hunyuan3DAdapter, NSFWModerationAdapter
from core.config import load_settings
from core.mesh_utils import MeshProcessor, validate_glb_bytes
from core.validation import get_capabilities, validate_job_input


def make_png_b64(color=(255, 0, 0), size=(32, 32)) -> str:
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def make_minimal_glb() -> bytes:
    content = b'{"asset":{"version":"2.0"},"meshes":[{}],"textures":[{}],"images":[{"bufferView":0}]}  '
    return struct.pack("<4sIIII", b"glTF", 2, 20 + len(content), len(content), 0x4E4F534A) + content


class TestValidationAndCapabilities(unittest.TestCase):
    def setUp(self):
        self.img_b64 = make_png_b64()
        self.mesh_b64 = base64.b64encode(make_minimal_glb()).decode("utf-8")

    def test_capabilities_action_returns_schema_and_limits(self):
        events = list(runpod_handler.handler({"input": {"action": "capabilities"}}))
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["type"], "result")
        self.assertEqual(events[0]["action"], "capabilities")
        data = events[0]["data"]
        self.assertIn("paint", data["actions"])
        self.assertIn("raw_mesh", data["actions"])
        self.assertEqual(data["supported_output_formats"], ["glb", "obj", "ply"])
        self.assertIn("paint_mode", data["parameters"])

    def test_validate_raw_mesh_and_paint_constraints(self):
        valid_raw = validate_job_input(
            {"action": "raw_mesh", "image": self.img_b64, "output_format": "obj", "normalise": True}
        )
        self.assertEqual(valid_raw["output_format"], "obj")
        self.assertTrue(valid_raw["normalise"])

        with self.assertRaises(ValueError):
            validate_job_input({"action": "raw_mesh", "image": self.img_b64, "texture": True})

        with self.assertRaises(ValueError):
            validate_job_input({"action": "paint", "image": self.img_b64})

        with self.assertRaises(ValueError):
            validate_job_input({"action": "paint", "mesh": self.mesh_b64})

        with self.assertRaises(ValueError):
            validate_job_input({"action": "generate3d", "image": self.img_b64, "mesh": self.mesh_b64})

        valid_paint = validate_job_input(
            {
                "action": "paint",
                "mesh": self.mesh_b64,
                "image": self.img_b64,
                "output_format": "ply",
                "include_thumbnail": True,
            }
        )
        self.assertEqual(valid_paint["mesh_base64"], self.mesh_b64)
        self.assertEqual(valid_paint["output_format"], "ply")
        self.assertTrue(valid_paint["include_thumbnail"])

    def test_unsupported_output_format_and_paint_mode_rejected(self):
        with self.assertRaises(ValueError):
            validate_job_input({"action": "generate3d", "image": self.img_b64, "output_format": "fbx"})
        with self.assertRaises(ValueError):
            validate_job_input({"action": "generate3d", "image": self.img_b64, "paint_mode": "unknown"})


class TestAdaptersAndMeshProcessor(unittest.TestCase):
    def test_adapter_abstraction_contracts(self):
        settings = load_settings()
        nsfw = NSFWModerationAdapter()
        hy3d = Hunyuan3DAdapter(settings)
        self.assertIsInstance(nsfw, BaseAdapter)
        self.assertIsInstance(hy3d, BaseAdapter)
        self.assertEqual(nsfw.status, AdapterStatus.UNLOADED)
        self.assertEqual(hy3d.get_supported_formats()["output"], ["glb", "obj", "ply"])
        self.assertIn("output_format", hy3d.get_parameter_schema()["parameters"])

    def test_pbr_21_mode_raises_clear_error_when_missing_root(self):
        settings = load_settings()
        custom_settings = types.SimpleNamespace(**{**settings.__dict__, "hunyuan_21_root": "/nonexistent/path"})
        hy3d_missing = Hunyuan3DAdapter(custom_settings)
        with self.assertRaisesRegex(RuntimeError, "HUNYUAN_21_ROOT"):
            hy3d_missing.load_tex_pipeline(paint_mode="v2_1_pbr")

    def test_mesh_processor_stats_normalise_export_and_thumbnail(self):
        try:
            import numpy as np
            import trimesh
        except ImportError:
            self.skipTest("numpy/trimesh not installed in minimal environment")

        mesh = trimesh.Trimesh(
            vertices=np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=np.float32),
            faces=np.array([[0, 1, 2]], dtype=np.int32),
            process=False,
        )
        stats_before = MeshProcessor.get_mesh_stats(mesh)
        self.assertEqual(stats_before["vertex_count"], 3)
        self.assertEqual(stats_before["face_count"], 1)
        self.assertEqual(stats_before["extents"], [4.0, 2.0, 0.0])

        MeshProcessor.normalise_mesh(mesh)
        stats_after = MeshProcessor.get_mesh_stats(mesh)
        self.assertAlmostEqual(max(stats_after["extents"]), 1.0, places=5)

        obj_bytes = MeshProcessor.export_mesh_bytes(mesh, "obj")
        self.assertIn(b"v ", obj_bytes)
        ply_bytes = MeshProcessor.export_mesh_bytes(mesh, "ply")
        self.assertTrue(ply_bytes.startswith(b"ply"))
        glb_bytes = MeshProcessor.export_mesh_bytes(mesh, "glb")
        validate_glb_bytes(glb_bytes)

        thumb_b64 = MeshProcessor.encode_thumbnail_b64(mesh, size=(64, 64))
        self.assertIsNotNone(thumb_b64)
        decoded = Image.open(io.BytesIO(base64.b64decode(thumb_b64)))
        self.assertEqual(decoded.size, (64, 64))


class TestRunpodNewActions(unittest.TestCase):
    def setUp(self):
        self.img_b64 = make_png_b64()
        self.mesh_b64 = base64.b64encode(make_minimal_glb()).decode("utf-8")

    @patch.object(runpod_handler, "handle_generate3d")
    def test_raw_mesh_delegates_with_texture_false(self, mock_gen):
        mock_gen.return_value = iter([{"type": "done"}])
        events = list(runpod_handler.handler({"input": {"action": "raw_mesh", "image_base64": self.img_b64}}))
        self.assertEqual(events, [{"type": "done"}])
        mock_gen.assert_called_once()
        self.assertFalse(mock_gen.call_args.args[0]["texture"])

    @patch.object(runpod_handler.model_manager, "offload_tex_pipeline")
    @patch.object(runpod_handler.model_manager, "move_tex_pipeline")
    @patch.object(runpod_handler.model_manager, "load_tex_pipeline")
    @patch.object(runpod_handler.model_manager, "load_hunyuan")
    @patch.object(runpod_handler, "decode_base64_mesh")
    def test_paint_action_skips_shapegen_and_streams_requested_format(
        self, mock_decode_mesh, mock_load_hunyuan, mock_load_tex, mock_move, mock_offload
    ):
        mock_mesh = MagicMock()
        mock_mesh.visual.kind = "texture"
        mock_mesh.vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
        mock_mesh.faces = [[0, 1, 2]]
        mock_mesh.export.return_value = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
        mock_decode_mesh.return_value = mock_mesh

        mock_shape = MagicMock()
        mock_load_hunyuan.return_value = {
            "rembg": MagicMock(side_effect=lambda img: img),
            "shape_pipeline": mock_shape,
            "tex_pipeline": None,
        }
        mock_tex_pipe = MagicMock(return_value=mock_mesh)
        mock_load_tex.return_value = mock_tex_pipe

        events = list(
            runpod_handler.handler(
                {
                    "input": {
                        "action": "paint",
                        "mesh_base64": self.mesh_b64,
                        "image_base64": self.img_b64,
                        "output_format": "obj",
                    }
                }
            )
        )

        mock_shape.assert_not_called()
        mock_move.assert_called_once()
        mock_offload.assert_called_once()
        meta = next(e for e in events if e.get("type") == "file_meta")
        self.assertEqual(meta["name"], "model.obj")
        self.assertEqual(meta["format"], "obj")
        done = next(e for e in events if e.get("type") == "done")
        self.assertEqual(done["mesh_stats"]["face_count"], 1)


class TestGatewayNewRoutes(unittest.TestCase):
    def test_capabilities_raw_mesh_and_paint_routes(self):
        png_buf = io.BytesIO()
        Image.new("RGB", (8, 8), "red").save(png_buf, format="PNG")
        png_bytes = png_buf.getvalue()
        glb_bytes = make_minimal_glb()

        class FakeResp:
            def __init__(self, data=None, content=b""):
                self._data = data
                self.content = content

            def json(self):
                return self._data

            def raise_for_status(self):
                return None

        class FakeAsyncClient:
            calls = []

            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                return False

            async def post(self, url, **kwargs):
                FakeAsyncClient.calls.append((url, kwargs))
                if url == gateway.NSFW_URL:
                    return FakeResp(data={"ok": True, "is_nsfw": False})
                return FakeResp(content=glb_bytes)

        with TestClient(gateway.app) as http, patch.dict(os.environ, {"GATEWAY_API_KEY": "secret"}):
            headers = {"Authorization": "Bearer secret"}

            caps = http.get("/capabilities", headers=headers)
            self.assertEqual(caps.status_code, 200)
            self.assertIn("paint", caps.json()["actions"])

            with patch.object(gateway.httpx, "AsyncClient", FakeAsyncClient):
                FakeAsyncClient.calls.clear()
                raw_resp = http.post(
                    "/raw-mesh",
                    headers=headers,
                    files={"image": ("item.png", png_bytes, "image/png")},
                )
                self.assertEqual(raw_resp.status_code, 200)
                self.assertFalse(FakeAsyncClient.calls[-1][1]["json"]["texture"])

                FakeAsyncClient.calls.clear()
                paint_resp = http.post(
                    "/paint",
                    headers=headers,
                    files={
                        "mesh": ("model.glb", glb_bytes, "model/gltf-binary"),
                        "image": ("tex.png", png_bytes, "image/png"),
                    },
                )
                self.assertEqual(paint_resp.status_code, 200)
                paint_payload = FakeAsyncClient.calls[-1][1]["json"]
                self.assertIn("mesh", paint_payload)
                self.assertTrue(paint_payload["texture"])


class TestPerformanceOptimizations(unittest.TestCase):
    def setUp(self):
        self.img_b64 = make_png_b64()

    def test_adapter_enables_hierarchical_decoding_for_non_turbo_21(self):
        settings = load_settings()
        adapter = Hunyuan3DAdapter(settings)
        mock_pipe = MagicMock()
        mock_shapegen_mod = MagicMock()
        mock_shapegen_mod.Hunyuan3DDiTFlowMatchingPipeline.from_pretrained.return_value = mock_pipe

        with patch.dict(
            "sys.modules",
            {
                "hy3dgen": MagicMock(),
                "hy3dgen.rembg": MagicMock(),
                "hy3dgen.shapegen": mock_shapegen_mod,
            },
        ):
            adapter.load_shape_pipeline()

        mock_pipe.enable_flashvdm.assert_called_once_with(
            enabled=True,
            adaptive_kv_selection=False,
            mc_algo="mc",
            replace_vae=False,
        )

    @patch.object(runpod_handler.model_manager, "load_hunyuan")
    def test_explicit_octree_steps_and_chunks_override_defaults(self, mock_load):
        mock_mesh = MagicMock()
        mock_mesh.export.side_effect = lambda f, file_type="glb": f.write(make_minimal_glb())
        mock_shape_pipe = MagicMock(return_value=[mock_mesh])
        mock_load.return_value = {
            "rembg": MagicMock(side_effect=lambda img: img),
            "shape_pipeline": mock_shape_pipe,
        }
        mock_shapegen = MagicMock()
        mock_shapegen.FloaterRemover = MagicMock(return_value=lambda m: m)
        mock_shapegen.DegenerateFaceRemover = MagicMock(return_value=lambda m: m)
        mock_shapegen.FaceReducer = MagicMock(return_value=lambda m, max_facenum: m)

        with patch.dict(
            "sys.modules",
            {
                "hy3dgen": MagicMock(),
                "hy3dgen.shapegen": mock_shapegen,
                "hy3dgen.rembg": MagicMock(),
                "hy3dgen.texgen": MagicMock(),
            },
        ):
            events = list(
                runpod_handler.handler(
                    {
                        "input": {
                            "action": "raw_mesh",
                            "image_base64": self.img_b64,
                            "octree_resolution": 384,
                            "num_inference_steps": 50,
                            "num_chunks": 120000,
                        }
                    }
                )
            )
        self.assertTrue(any(e.get("type") == "done" for e in events))
        kwargs = mock_shape_pipe.call_args.kwargs
        self.assertEqual(kwargs["octree_resolution"], 384)
        self.assertEqual(kwargs["num_inference_steps"], 50)
        self.assertEqual(kwargs["num_chunks"], 120000)

    def test_in_memory_postprocessors_avoid_temp_ply_files(self):
        import importlib.util
        import numpy as np
        import trimesh

        root = Path(__file__).parent / "3d_generative/Hunyuan3D-2-main/hy3dgen/shapegen"
        spec = importlib.util.spec_from_file_location(
            "hy3dgen.shapegen.postprocessors", root / "postprocessors.py"
        )
        mod = importlib.util.module_from_spec(spec)

        fake_mesh = MagicMock()
        fake_mesh.vertex_matrix.return_value = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
        fake_mesh.face_matrix.return_value = np.array([[0, 1, 2]], dtype=np.int32)
        fake_mesh.face_number.return_value = 1

        fake_meshset = MagicMock()
        fake_meshset.current_mesh.return_value = fake_mesh

        fake_pymeshlab = MagicMock()
        fake_pymeshlab.MeshSet.return_value = fake_meshset

        with patch.dict(
            "sys.modules",
            {
                "pymeshlab": fake_pymeshlab,
                "hy3dgen.shapegen.models": MagicMock(),
                "hy3dgen.shapegen.models.autoencoders": MagicMock(),
                "hy3dgen.shapegen.utils": MagicMock(),
            },
        ):
            spec.loader.exec_module(mod)
            mesh = trimesh.Trimesh(
                vertices=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
                faces=np.array([[0, 1, 2]], dtype=np.int32),
                process=False,
            )
            with patch.object(mod.tempfile, "mkstemp", side_effect=AssertionError("must not touch disk")):
                cleaned = mod.cleanup_mesh_in_memory(mesh, max_facenum=40000)
            self.assertEqual(len(cleaned.vertices), 3)
            self.assertEqual(len(cleaned.faces), 1)
            fake_pymeshlab.Mesh.assert_called_once()

    def test_resolve_config_fast_cache_skips_hf_hub_and_delight(self):
        from importlib.util import module_from_spec, spec_from_file_location
        from tempfile import TemporaryDirectory

        root = Path(__file__).parent / "3d_generative/Hunyuan3D-2-main/hy3dgen/texgen"
        spec = spec_from_file_location("hy3dgen.texgen.pipelines_fast_test", root / "pipelines.py")
        paint = module_from_spec(spec)
        with patch.dict(
            "sys.modules",
            {
                f"hy3dgen.texgen.{name}": MagicMock()
                for name in (
                    "differentiable_renderer.mesh_render",
                    "utils.dehighlight_utils",
                    "utils.multiview_utils",
                    "utils.imagesuper_utils",
                    "utils.uv_warp_utils",
                )
            },
        ):
            spec.loader.exec_module(paint)

        with TemporaryDirectory() as tmp:
            repo_dir = Path(tmp) / "tencent/Hunyuan3D-2" / "hunyuan3d-paint-v2-0"
            for rel in (
                "model_index.json",
                "unet/diffusion_pytorch_model.bin",
                "vae/diffusion_pytorch_model.bin",
                "text_encoder/pytorch_model.bin",
            ):
                dest = repo_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(b"{}" if rel.endswith(".json") else b"x" * 1500)

            hub = MagicMock()
            with patch.dict(
                os.environ,
                {
                    "HY3DGEN_MODELS": tmp,
                    "HY3DGEN_FAST_CACHE": "1",
                    "HY3DGEN_SKIP_UNUSED_DELIGHT": "1",
                },
            ), patch.dict("sys.modules", {"huggingface_hub": hub}):
                cfg = paint.Hunyuan3DPaintPipeline.resolve_config(
                    "tencent/Hunyuan3D-2", "hunyuan3d-paint-v2-0", enable_delight=False
                )
            self.assertEqual(cfg.pipe_name, "hunyuanpaint")
            hub.model_info.assert_not_called()
            hub.hf_hub_download.assert_not_called()

    def test_preload_skips_nsfw_ram_load_when_snapshot_cached(self):
        import preload_models
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            snap = Path(tmp) / "hub" / "models--strangerguardhf--nsfw_image_detection" / "snapshots" / "rev1"
            snap.mkdir(parents=True)
            (snap / "config.json").write_text("{}", encoding="utf-8")
            (snap / "preprocessor_config.json").write_text("{}", encoding="utf-8")
            (snap / "model.safetensors").write_bytes(b"weights")

            mock_transformers = MagicMock()
            with patch.dict(os.environ, {"HF_HOME": tmp}), patch.dict(
                "sys.modules",
                {
                    "hy3dgen": MagicMock(),
                    "hy3dgen.rembg": MagicMock(),
                    "transformers": mock_transformers,
                },
            ), patch.object(preload_models, "preload_shape_checkpoint"):
                preload_models.preload(full_texture=False, include_nsfw=True)

            mock_transformers.AutoImageProcessor.from_pretrained.assert_not_called()
            mock_transformers.SiglipForImageClassification.from_pretrained.assert_not_called()

    def test_background_prewarm_loads_nsfw_and_shape(self):
        mgr = runpod_handler.ModelManager()
        with patch.object(mgr, "load_nsfw") as mock_nsfw, patch.object(
            mgr, "load_shape_pipeline"
        ) as mock_shape:
            thread = mgr.start_background_prewarm()
            thread.join(timeout=2.0)
        mock_nsfw.assert_called_once()
        mock_shape.assert_called_once()

    def test_hierarchical_volume_decoding_produces_floating_point_surface_coordinates(self):
        import importlib.util
        import torch

        root = Path(__file__).parent / "3d_generative/Hunyuan3D-2-main/hy3dgen/shapegen/models/autoencoders"
        spec = importlib.util.spec_from_file_location(
            "test_volume_decoders", root / "volume_decoders.py"
        )
        mod = importlib.util.module_from_spec(spec)
        fake_einops = types.SimpleNamespace(
            repeat=lambda x, pattern, b=1: x.unsqueeze(0).expand(b, -1, -1)
        )
        with patch.dict("sys.modules", {"einops": fake_einops}):
            source = (root / "volume_decoders.py").read_text(encoding="utf-8")
            source = source.replace(
                "from .attention_blocks import CrossAttentionDecoder\n"
                "from .attention_processors import FlashVDMCrossAttentionProcessor, FlashVDMTopMCrossAttentionProcessor\n"
                "from ...utils import logger",
                "CrossAttentionDecoder = object\n"
                "FlashVDMCrossAttentionProcessor = object\n"
                "FlashVDMTopMCrossAttentionProcessor = object\n"
                "import logging; logger = logging.getLogger('test_vd')",
            )
            ns = {}
            exec(compile(source, str(root / "volume_decoders.py"), "exec"), ns)

        decoder = ns["HierarchicalVolumeDecoding"]()
        latents = torch.zeros((1, 4, 8), dtype=torch.float32)

        seen_min = []
        seen_max = []

        def sphere_sdf(queries, latents):
            # Signed distance: positive inside sphere of radius 0.5, negative outside
            seen_min.append(float(queries.min()))
            seen_max.append(float(queries.max()))
            dist = torch.linalg.norm(queries, dim=-1, keepdim=True)
            return 0.5 - dist

        grid = decoder(
            latents=latents,
            geo_decoder=sphere_sdf,
            octree_resolution=128,
            num_chunks=65536,
            enable_pbar=False,
        )
        valid = grid[~torch.isnan(grid)]
        self.assertGreater(float(valid.max()), 0.0)
        self.assertLess(float(valid.min()), 0.0)
        # Ensure fine level queries were NOT collapsed to integer (-1, -1, -1)
        self.assertGreater(max(seen_max), 0.25)
        self.assertLess(min(seen_min), -0.25)

    @patch.object(runpod_handler, "HUNYUAN_USE_FLASHVDM", False)
    @patch.object(runpod_handler.model_manager, "load_hunyuan")
    def test_hierarchical_decode_falls_back_to_vanilla_on_empty_mesh(self, mock_load):
        mock_mesh = MagicMock()
        mock_mesh.export.side_effect = lambda f, file_type="glb": f.write(make_minimal_glb())
        mock_shape_pipe = MagicMock()
        mock_shape_pipe._hierarchical_decode_enabled = True
        mock_shape_pipe.side_effect = [[None], [mock_mesh]]
        mock_load.return_value = {
            "rembg": MagicMock(side_effect=lambda img: img),
            "shape_pipeline": mock_shape_pipe,
        }
        mock_shapegen = MagicMock()
        mock_shapegen.FloaterRemover = MagicMock(return_value=lambda m: m)
        mock_shapegen.DegenerateFaceRemover = MagicMock(return_value=lambda m: m)
        mock_shapegen.FaceReducer = MagicMock(return_value=lambda m, max_facenum: m)

        with patch.dict(
            "sys.modules",
            {
                "hy3dgen": MagicMock(),
                "hy3dgen.shapegen": mock_shapegen,
                "hy3dgen.rembg": MagicMock(),
                "hy3dgen.texgen": MagicMock(),
            },
        ):
            events = list(
                runpod_handler.handler(
                    {"input": {"action": "raw_mesh", "image_base64": self.img_b64}}
                )
            )
        mock_shape_pipe.enable_flashvdm.assert_any_call(enabled=False)
        self.assertEqual(mock_shape_pipe.call_count, 2)
        self.assertTrue(any(e.get("type") == "done" for e in events))

    def test_fast_cache_stages_network_volume_files_and_dirs(self):
        from tempfile import TemporaryDirectory
        from core.fast_cache import (
            read_file_sequential_bytes,
            stage_directory_to_local,
            stage_file_to_local,
        )

        with TemporaryDirectory() as vol_dir, TemporaryDirectory() as local_dir:
            vol_path = Path(vol_dir)
            ckpt = vol_path / "models" / "shape" / "model.fp16.ckpt"
            ckpt.parent.mkdir(parents=True)
            ckpt.write_bytes(b"abc123" * 16)

            tex_dir = vol_path / "models" / "tex"
            (tex_dir / "unet").mkdir(parents=True)
            (tex_dir / "model_index.json").write_text("{}", encoding="utf-8")
            (tex_dir / "unet" / "diffusion_pytorch_model.bin").write_bytes(b"weights")
            (tex_dir / "unet" / "diffusion_pytorch_model.safetensors").write_bytes(b"unused")

            with patch.dict(
                os.environ,
                {"RUNPOD_VOLUME_PATH": str(vol_path), "LOCAL_CACHE_DIR": local_dir},
            ):
                staged_ckpt = stage_file_to_local(ckpt, "shape/model.fp16.ckpt", volume_path=str(vol_path))
                self.assertNotEqual(staged_ckpt, ckpt)
                self.assertEqual(staged_ckpt.read_bytes(), ckpt.read_bytes())

                staged_tex = stage_directory_to_local(
                    tex_dir,
                    "tex",
                    volume_path=str(vol_path),
                    skip_rel_paths=("unet/diffusion_pytorch_model.safetensors",),
                )
                self.assertNotEqual(staged_tex, tex_dir)
                self.assertTrue((staged_tex / "unet" / "diffusion_pytorch_model.bin").is_file())
                self.assertFalse((staged_tex / "unet" / "diffusion_pytorch_model.safetensors").exists())

                buf = read_file_sequential_bytes(ckpt, volume_path=str(vol_path))
                self.assertIsNotNone(buf)
                self.assertEqual(buf.read(), ckpt.read_bytes())
                buf.close()

    def test_preload_skips_u2net_session_when_checkpoint_cached(self):
        import preload_models
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            u2net_file = Path(tmp) / "u2net.onnx"
            u2net_file.write_bytes(b"\x00")
            # Simulate a >=100MB cached u2net.onnx sparsely without allocating disk.
            with open(u2net_file, "r+b") as f:
                f.truncate(101 * 1024 * 1024)

            rembg = MagicMock()
            with patch.dict(os.environ, {"U2NET_HOME": tmp}), patch.dict(
                "sys.modules", {"hy3dgen": MagicMock(), "hy3dgen.rembg": rembg}
            ), patch.object(preload_models, "preload_shape_checkpoint"):
                preload_models.preload(full_texture=False, include_nsfw=False)
            rembg.BackgroundRemover.assert_not_called()

    def test_background_prewarm_loads_texture_when_enabled(self):
        mgr = runpod_handler.ModelManager()
        patched_settings = types.SimpleNamespace(
            **{**vars(runpod_handler.settings), "prewarm_texture": True}
        )
        with patch.object(runpod_handler, "settings", patched_settings), patch.object(
            mgr, "load_nsfw"
        ) as mock_nsfw, patch.object(mgr, "load_shape_pipeline") as mock_shape, patch.object(
            mgr, "load_tex_pipeline"
        ) as mock_tex:
            thread = mgr.start_background_prewarm()
            thread.join(timeout=2.0)
        mock_nsfw.assert_called_once()
        mock_shape.assert_called_once()
        mock_tex.assert_called_once()

    def test_preload_marker_skips_redundant_checks(self):
        import preload_models
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as vol_dir:
            vol = Path(vol_dir)
            hf_dir = vol / "huggingface"
            u2net_dir = vol / "cache" / "u2net"
            hf_dir.mkdir(parents=True)
            u2net_dir.mkdir(parents=True)
            u2net_file = u2net_dir / "u2net.onnx"
            u2net_file.write_bytes(b"\x00")
            with open(u2net_file, "r+b") as f:
                f.truncate(101 * 1024 * 1024)

            with patch.dict(
                os.environ,
                {
                    "RUNPOD_VOLUME_PATH": vol_dir,
                    "HF_HOME": str(hf_dir),
                    "U2NET_HOME": str(u2net_dir),
                },
            ), patch.object(preload_models, "preload_shape_checkpoint") as mock_shape:
                preload_models.preload(full_texture=False, include_nsfw=False)
                self.assertEqual(mock_shape.call_count, 1)
                self.assertTrue((vol / ".preload_done.json").is_file())

                # Second call with same config should hit marker and skip shape check.
                preload_models.preload(full_texture=False, include_nsfw=False)
                self.assertEqual(mock_shape.call_count, 1)

    def test_fast_cache_stage_files_parallel(self):
        from core.fast_cache import stage_files_parallel
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as vol_dir, TemporaryDirectory() as cache_dir:
            f1 = Path(vol_dir) / "a.bin"
            f2 = Path(vol_dir) / "b.bin"
            f1.write_bytes(b"alpha-123")
            f2.write_bytes(b"beta-456")
            with patch.dict(
                os.environ,
                {"RUNPOD_VOLUME_PATH": vol_dir, "LOCAL_CACHE_DIR": cache_dir},
            ):
                staged = stage_files_parallel([(f1, "p/a.bin"), (f2, "p/b.bin")], max_workers=2)
            self.assertEqual(staged[f1].read_bytes(), b"alpha-123")
            self.assertEqual(staged[f2].read_bytes(), b"beta-456")
            self.assertEqual(staged[f1].parent, Path(cache_dir) / "bookaria-fast-cache" / "p")

    def test_baked_models_lookup_for_nsfw(self):
        from adapters.nsfw_adapter import NSFWModerationAdapter
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as baked_dir, TemporaryDirectory() as empty_hf:
            snap = (
                Path(baked_dir)
                / "huggingface"
                / "hub"
                / "models--strangerguardhf--nsfw_image_detection"
                / "snapshots"
                / "baked1"
            )
            snap.mkdir(parents=True)
            (snap / "config.json").write_text("{}", encoding="utf-8")
            (snap / "preprocessor_config.json").write_text("{}", encoding="utf-8")
            (snap / "model.safetensors").write_bytes(b"weights")
            with patch.dict(os.environ, {"BAKED_MODELS_DIR": baked_dir, "HF_HOME": empty_hf}):
                found = NSFWModerationAdapter._find_cached_snapshot(
                    "strangerguardhf/nsfw_image_detection"
                )
            self.assertEqual(found, snap)

    def test_default_guidance_scale_from_env(self):
        from core.config import load_settings
        from core.validation import get_parameter_schema

        with patch.dict(os.environ, {"DEFAULT_GUIDANCE_SCALE": "6.5"}):
            loaded = load_settings()
        self.assertEqual(loaded.default_guidance_scale, 6.5)
        schema = get_parameter_schema(loaded)
        self.assertEqual(schema["parameters"]["guidance_scale"]["default"], 6.5)


if __name__ == "__main__":
    unittest.main()

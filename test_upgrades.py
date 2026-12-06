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


if __name__ == "__main__":
    unittest.main()

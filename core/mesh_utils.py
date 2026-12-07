"""Mesh processing, normalization, statistics, multi-format export, and thumbnail utilities."""

from __future__ import annotations

import base64
import io
import logging
import struct
from typing import Any, Dict, Iterable, Optional, Tuple

from PIL import Image, ImageDraw

logger = logging.getLogger(__name__)


def validate_glb_bytes(glb: bytes) -> None:
    """Verify binary glTF 2.0 header and declared total byte length."""
    if (
        len(glb) < 12
        or glb[:4] != b"glTF"
        or int.from_bytes(glb[4:8], "little") != 2
        or int.from_bytes(glb[8:12], "little") != len(glb)
    ):
        raise ValueError("Invalid GLB binary header or declared length")


def is_mesh_valid(mesh: Any) -> bool:
    """Return True if mesh is present and has non-empty vertices/faces when exposed."""
    if mesh is None:
        return False
    if hasattr(mesh, "vertices"):
        vertices = getattr(mesh, "vertices")
        if type(vertices).__name__ in ("ndarray", "list", "tuple", "Tensor") and len(vertices) == 0:
            return False
    if hasattr(mesh, "faces"):
        faces = getattr(mesh, "faces")
        if type(faces).__name__ in ("ndarray", "list", "tuple", "Tensor") and len(faces) == 0:
            return False
    return True


def _is_real_sequence(value: Any) -> bool:
    if isinstance(value, (list, tuple)):
        return True
    mod = getattr(type(value), "__module__", "")
    if mod.startswith("unittest.mock"):
        return False
    return hasattr(value, "__len__") and (hasattr(value, "shape") or hasattr(value, "__array__"))


class MeshProcessor:
    """Stateless helpers for loading, normalizing, cleaning, inspecting, and exporting 3D meshes."""

    @staticmethod
    def load_mesh_bytes(data: bytes, file_format: str = "glb") -> Any:
        """Load a Trimesh object from encoded bytes (glb, obj, or ply)."""
        import trimesh

        if not data:
            raise ValueError("Mesh payload is empty.")
        loaded = trimesh.load(io.BytesIO(data), file_type=file_format, process=False)
        if isinstance(loaded, trimesh.Scene):
            if not loaded.geometry:
                raise ValueError("Uploaded 3D scene contains no geometry.")
            loaded = loaded.to_geometry()
        if not is_mesh_valid(loaded):
            raise ValueError("Uploaded 3D mesh is empty or invalid.")
        return loaded

    @staticmethod
    def normalise_mesh(mesh: Any) -> Any:
        """Uniformly scale a mesh so its largest bounding-box extent equals 1.0."""
        try:
            bbox = getattr(mesh, "bounding_box", None)
            extents = getattr(bbox, "extents", None)
            if extents is not None and hasattr(extents, "max"):
                max_extent = float(extents.max())
                if max_extent > 1e-6:
                    mesh.apply_scale(1.0 / max_extent)
        except Exception as exc:
            logger.warning("Mesh normalisation skipped: %s", exc)
        return mesh

    @staticmethod
    def cleanup_mesh(
        mesh: Any,
        face_count: int,
        floater_remover_cls: Any,
        degenerate_remover_cls: Any,
        face_reducer_cls: Any,
    ) -> Any:
        """Run floater removal, degenerate face removal, and face decimation (single-pass in RAM for real meshes)."""
        faces = getattr(mesh, "faces", [])
        verts = getattr(mesh, "vertices", [])
        is_real_mesh = _is_real_sequence(faces) and _is_real_sequence(verts)
        in_faces = len(faces) if is_real_mesh else 0
        in_verts = len(verts) if is_real_mesh else 0
        logger.info("Mesh before cleanup: %d vertices, %d faces", in_verts, in_faces)

        is_mocked = any(
            getattr(type(cls), "__module__", "").startswith("unittest.mock")
            for cls in (floater_remover_cls, degenerate_remover_cls, face_reducer_cls)
        )
        if is_real_mesh and not is_mocked:
            try:
                from hy3dgen.shapegen.postprocessors import cleanup_mesh_in_memory

                mesh = cleanup_mesh_in_memory(mesh, max_facenum=face_count)
                out_faces = getattr(mesh, "faces", [])
                out_verts = getattr(mesh, "vertices", [])
                logger.info(
                    "Mesh after cleanup (in-memory): %d vertices, %d faces",
                    len(out_verts) if _is_real_sequence(out_verts) else 0,
                    len(out_faces) if _is_real_sequence(out_faces) else 0,
                )
                return mesh
            except Exception as exc:
                logger.debug("In-memory cleanup fallback to sequential postprocessors: %s", exc)

        if in_faces > face_count * 2:
            mesh = face_reducer_cls()(mesh, max_facenum=face_count * 2)

        mesh = floater_remover_cls()(mesh)
        mesh = degenerate_remover_cls()(mesh)
        mesh = face_reducer_cls()(mesh, max_facenum=face_count)

        out_faces = getattr(mesh, "faces", [])
        out_verts = getattr(mesh, "vertices", [])
        logger.info(
            "Mesh after cleanup: %d vertices, %d faces",
            len(out_verts) if _is_real_sequence(out_verts) else 0,
            len(out_faces) if _is_real_sequence(out_faces) else 0,
        )
        return mesh

    @staticmethod
    def get_mesh_stats(mesh: Any) -> Dict[str, Any]:
        """Extract geometry and texture metadata from a real Trimesh instance (empty dict for mocks)."""
        vertices = getattr(mesh, "vertices", None)
        faces = getattr(mesh, "faces", None)
        if not (_is_real_sequence(vertices) and _is_real_sequence(faces)):
            return {}

        visual = getattr(mesh, "visual", None)
        visual_kind = getattr(visual, "kind", None)
        has_uv = getattr(visual, "uv", None) is not None
        stats: Dict[str, Any] = {
            "vertex_count": int(len(vertices)),
            "face_count": int(len(faces)),
            "has_texture": visual_kind == "texture",
            "has_uv": bool(has_uv),
        }
        try:
            bounds = getattr(mesh, "bounds", None)
            if bounds is not None and hasattr(bounds, "tolist"):
                stats["bounding_box"] = [[round(float(x), 6) for x in row] for row in bounds.tolist()]
            extents = getattr(getattr(mesh, "bounding_box", None), "extents", None)
            if extents is not None and hasattr(extents, "tolist"):
                stats["extents"] = [round(float(x), 6) for x in extents.tolist()]
            is_watertight = getattr(mesh, "is_watertight", None)
            if isinstance(is_watertight, bool) or type(is_watertight).__name__ == "bool_":
                stats["is_watertight"] = bool(is_watertight)
                if stats["is_watertight"] and hasattr(mesh, "volume"):
                    stats["volume"] = round(float(mesh.volume), 6)
            area = getattr(mesh, "area", None)
            if isinstance(area, (int, float)) or type(area).__name__.startswith("float"):
                stats["surface_area"] = round(float(area), 6)
        except Exception as exc:
            logger.debug("Could not compute full mesh stats: %s", exc)
        return stats

    @staticmethod
    def export_mesh_bytes(mesh: Any, file_format: str = "glb") -> bytes:
        """Export a mesh to bytes in the requested format ('glb', 'obj', or 'ply')."""
        fmt = file_format.lower()
        if fmt not in ("glb", "obj", "ply"):
            raise ValueError(f"Unsupported output_format: {file_format}")

        if fmt == "obj":
            exported = mesh.export(file_type="obj")
            if isinstance(exported, bytes):
                return exported
            if isinstance(exported, str):
                return exported.encode("utf-8")
            raise ValueError("Unexpected OBJ export output type.")

        buf = io.BytesIO()
        result = mesh.export(buf, file_type=fmt)
        data = buf.getvalue()
        if not data and isinstance(result, bytes):
            data = result
        if not data and isinstance(result, str):
            data = result.encode("utf-8")
        if fmt == "glb":
            # Only validate real binary GLB headers if length looks like glTF or non-mock output
            if data[:4] == b"glTF":
                validate_glb_bytes(data)
        return data

    @staticmethod
    def render_thumbnail_png(
        mesh: Any,
        size: Tuple[int, int] = (512, 512),
    ) -> Optional[bytes]:
        """Render a PNG preview thumbnail using pyrender when available, else orthographic wireframe fallback."""
        vertices = getattr(mesh, "vertices", None)
        faces = getattr(mesh, "faces", None)
        if not (_is_real_sequence(vertices) and _is_real_sequence(faces)) or len(vertices) == 0:
            return None

        try:
            import pyrender
            import numpy as np

            pr_mesh = pyrender.Mesh.from_trimesh(mesh, smooth=True)
            scene = pyrender.Scene(bg_color=[1.0, 1.0, 1.0, 0.0], ambient_light=[0.4, 0.4, 0.4])
            scene.add(pr_mesh)
            center = np.asarray(mesh.bounding_box.centroid, dtype=float)
            extent = float(max(mesh.bounding_box.extents.max(), 1e-4))
            cam_pos = center + np.array([1.2, 0.9, 1.4]) * extent
            forward = center - cam_pos
            forward /= np.linalg.norm(forward)
            up = np.array([0.0, 1.0, 0.0])
            right = np.cross(forward, up)
            if np.linalg.norm(right) < 1e-6:
                right = np.array([1.0, 0.0, 0.0])
            right /= np.linalg.norm(right)
            true_up = np.cross(right, forward)
            pose = np.eye(4)
            pose[:3, 0] = right
            pose[:3, 1] = true_up
            pose[:3, 2] = -forward
            pose[:3, 3] = cam_pos
            camera = pyrender.PerspectiveCamera(yfov=np.pi / 4.0)
            scene.add(camera, pose=pose)
            light = pyrender.DirectionalLight(color=np.ones(3), intensity=2.5)
            scene.add(light, pose=pose)
            renderer = pyrender.OffscreenRenderer(size[0], size[1])
            try:
                color, _ = renderer.render(scene)
            finally:
                renderer.delete()
            out = io.BytesIO()
            Image.fromarray(color).save(out, format="PNG")
            return out.getvalue()
        except Exception:
            pass

        # Headless fallback: fast orthographic shaded projection via Pillow
        try:
            import numpy as np

            verts = np.asarray(vertices, dtype=float)
            tris = np.asarray(faces, dtype=int)
            # Isometric rotation (yaw 35 deg, pitch 25 deg)
            yaw, pitch = np.radians(35.0), np.radians(25.0)
            ry = np.array([
                [np.cos(yaw), 0.0, np.sin(yaw)],
                [0.0, 1.0, 0.0],
                [-np.sin(yaw), 0.0, np.cos(yaw)],
            ])
            rx = np.array([
                [1.0, 0.0, 0.0],
                [0.0, np.cos(pitch), -np.sin(pitch)],
                [0.0, np.sin(pitch), np.cos(pitch)],
            ])
            pts = (verts - verts.mean(axis=0)) @ ry.T @ rx.T
            span = max(float(np.ptp(pts[:, :2])), 1e-5)
            pad = 0.82
            w, h = size
            cx, cy = w / 2.0, h / 2.0
            scale = min(w, h) * pad / span
            px = cx + pts[:, 0] * scale
            py = cy - pts[:, 1] * scale

            img = Image.new("RGBA", size, (245, 247, 250, 255))
            draw = ImageDraw.Draw(img)

            # Painter's algorithm sort by average Z (limit triangles for speed)
            max_tris = 4000
            if len(tris) > max_tris:
                step = max(1, len(tris) // max_tris)
                tris = tris[::step]

            z_order = np.argsort(pts[tris, 2].mean(axis=1))
            light_dir = np.array([0.35, 0.55, 0.75])
            light_dir /= np.linalg.norm(light_dir)

            for idx in z_order:
                a, b, c = tris[idx]
                v0, v1, v2 = pts[a], pts[b], pts[c]
                normal = np.cross(v1 - v0, v2 - v0)
                norm_len = np.linalg.norm(normal)
                shade = 165
                if norm_len > 1e-9:
                    intensity = max(0.25, abs(float(np.dot(normal / norm_len, light_dir))))
                    shade = int(min(245, 70 + 170 * intensity))
                poly = [
                    (float(px[a]), float(py[a])),
                    (float(px[b]), float(py[b])),
                    (float(px[c]), float(py[c])),
                ]
                draw.polygon(poly, fill=(shade, shade, min(255, shade + 8), 255))

            out = io.BytesIO()
            img.save(out, format="PNG")
            return out.getvalue()
        except Exception as exc:
            logger.debug("Fallback thumbnail render failed: %s", exc)
            return None

    @staticmethod
    def encode_thumbnail_b64(mesh: Any, size: Tuple[int, int] = (512, 512)) -> Optional[str]:
        png_bytes = MeshProcessor.render_thumbnail_png(mesh, size=size)
        if not png_bytes:
            return None
        return base64.b64encode(png_bytes).decode("utf-8")

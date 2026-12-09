"""Stage large network-volume checkpoints to fast local storage or sequential RAM buffers."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import io
import logging
import os
from pathlib import Path
import shutil
from typing import Iterable, Optional

logger = logging.getLogger(__name__)

_DEFAULT_MIN_HEADROOM_BYTES = 1024 * 1024 * 1024  # 1 GiB safety margin


def _available_ram_bytes() -> Optional[int]:
    """Return available system RAM in bytes on POSIX systems, or None if unavailable."""
    try:
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    return kb * 1024
    except (OSError, ValueError):
        pass
    if hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_AVPHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return int(pages) * int(page_size)
        except (OSError, ValueError):
            pass
    return None


def is_network_volume_path(path: Path, volume_path: Optional[str] = None) -> bool:
    """Return True if path resides on a RunPod volume mount or staging is forced."""
    if os.getenv("LOCAL_STAGE_CACHE", "").lower() in ("1", "true"):
        return True
    vol = volume_path if volume_path is not None else os.getenv("RUNPOD_VOLUME_PATH", "")
    candidates = [vol] if vol else []
    for fallback in ("/runpod-volume", "/workspace"):
        if fallback not in candidates and os.path.isdir(fallback):
            candidates.append(fallback)
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path
    for base in candidates:
        if not base:
            continue
        try:
            resolved.relative_to(Path(base).resolve())
            return True
        except (OSError, ValueError):
            continue
    return False


def pick_local_cache_root(
    required_bytes: int,
    min_headroom_bytes: int = _DEFAULT_MIN_HEADROOM_BYTES,
) -> Optional[Path]:
    """Select the fastest local directory (/dev/shm or /tmp) with enough free space."""
    override = os.getenv("LOCAL_CACHE_DIR")
    candidates = [Path(override)] if override else [Path("/dev/shm"), Path("/tmp")]
    needed = max(0, int(required_bytes)) + max(0, int(min_headroom_bytes))
    for base in candidates:
        try:
            if not base.is_dir() or not os.access(base, os.W_OK):
                continue
            if shutil.disk_usage(base).free >= needed:
                target = base / "bookaria-fast-cache"
                target.mkdir(parents=True, exist_ok=True)
                return target
        except OSError:
            continue
    return None


def _copy_file_sequential(src: Path, dst: Path, chunk_size: int = 8 * 1024 * 1024) -> None:
    """Copy src to dst using large sequential reads and atomic rename."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    try:
        with src.open("rb") as f_in, tmp.open("wb") as f_out:
            while True:
                buf = f_in.read(chunk_size)
                if not buf:
                    break
                f_out.write(buf)
        os.replace(tmp, dst)
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


def stage_file_to_local(
    src: Path,
    rel_key: str,
    *,
    volume_path: Optional[str] = None,
    chunk_size: int = 8 * 1024 * 1024,
) -> Path:
    """Stage a single network-volume file onto fast local storage if space permits."""
    if os.getenv("HY3DGEN_LOCAL_STAGE", "1").lower() in ("0", "false"):
        return src
    if not src.is_file() or not is_network_volume_path(src, volume_path):
        return src
    try:
        src_size = src.stat().st_size
    except OSError:
        return src

    cache_root = pick_local_cache_root(src_size)
    if cache_root is None:
        return src

    dst = cache_root / rel_key
    try:
        if dst.is_file() and dst.stat().st_size == src_size:
            return dst
        logger.info("Staging %s (%.1f MB) to fast local cache %s...", src.name, src_size / (1024 * 1024), dst)
        _copy_file_sequential(src, dst, chunk_size=chunk_size)
        return dst
    except OSError as exc:
        logger.warning("Fast local stage failed for %s (%s); reading directly.", src, exc)
        return src


def stage_files_parallel(
    items: Iterable[tuple[Path, str]],
    *,
    volume_path: Optional[str] = None,
    max_workers: int = 3,
    chunk_size: int = 8 * 1024 * 1024,
) -> dict[Path, Path]:
    """Stage multiple network-volume files onto fast local storage in parallel."""
    pairs = list(items)
    if not pairs:
        return {}
    workers = max(1, min(max_workers, len(pairs)))
    results: dict[Path, Path] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {
            pool.submit(
                stage_file_to_local,
                src,
                rel_key,
                volume_path=volume_path,
                chunk_size=chunk_size,
            ): src
            for src, rel_key in pairs
        }
        for fut, src in future_map.items():
            try:
                results[src] = fut.result()
            except Exception as exc:
                logger.warning("Parallel stage failed for %s (%s); reading directly.", src, exc)
                results[src] = src
    return results


def stage_directory_to_local(
    src_dir: Path,
    rel_key: str,
    *,
    volume_path: Optional[str] = None,
    max_workers: int = 4,
    skip_exts: Iterable[str] = (".ckpt", ".pt", ".onnx"),
    skip_rel_paths: Iterable[str] = (),
) -> Path:
    """Stage a network-volume model directory onto fast local storage in parallel."""
    if os.getenv("HY3DGEN_LOCAL_STAGE", "1").lower() in ("0", "false"):
        return src_dir
    if not src_dir.is_dir() or not is_network_volume_path(src_dir, volume_path):
        return src_dir

    skip_ext_tuple = tuple(skip_exts)
    skip_rel_set = {p.replace("\\", "/") for p in skip_rel_paths}
    files_to_stage: list[tuple[Path, Path, int]] = []
    total_bytes = 0

    for root, _, filenames in os.walk(src_dir):
        root_path = Path(root)
        for name in filenames:
            src_file = root_path / name
            rel_posix = src_file.relative_to(src_dir).as_posix()
            if skip_ext_tuple and name.endswith(skip_ext_tuple):
                continue
            if rel_posix in skip_rel_set:
                continue
            try:
                size = src_file.stat().st_size
            except OSError:
                continue
            files_to_stage.append((src_file, Path(rel_posix), size))
            total_bytes += size

    if not files_to_stage:
        return src_dir

    cache_root = pick_local_cache_root(total_bytes)
    if cache_root is None:
        return src_dir

    dst_root = cache_root / rel_key
    pending: list[tuple[Path, Path]] = []
    for src_file, rel_path, size in files_to_stage:
        dst_file = dst_root / rel_path
        try:
            if dst_file.is_file() and dst_file.stat().st_size == size:
                continue
        except OSError:
            pass
        pending.append((src_file, dst_file))

    if not pending:
        return dst_root

    logger.info(
        "Staging directory %s (%d/%d files, %.1f MB total) to fast local cache %s...",
        src_dir.name,
        len(pending),
        len(files_to_stage),
        total_bytes / (1024 * 1024),
        dst_root,
    )
    workers = max(1, min(max_workers, len(pending)))
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(_copy_file_sequential, src_f, dst_f, 4 * 1024 * 1024)
                for src_f, dst_f in pending
            ]
            for fut in futures:
                fut.result()
        return dst_root
    except Exception as exc:
        logger.warning("Fast directory stage failed for %s (%s); reading directly.", src_dir, exc)
        return src_dir


def read_file_sequential_bytes(
    src: Path,
    *,
    volume_path: Optional[str] = None,
    chunk_size: int = 8 * 1024 * 1024,
) -> Optional[io.BytesIO]:
    """Read a network-volume file sequentially into RAM if enough memory is available."""
    if not src.is_file() or not is_network_volume_path(src, volume_path):
        return None
    try:
        file_size = src.stat().st_size
    except OSError:
        return None
    avail_ram = _available_ram_bytes()
    if avail_ram is not None and avail_ram < file_size * 2 + _DEFAULT_MIN_HEADROOM_BYTES:
        return None

    buf = io.BytesIO()
    try:
        logger.info("Reading %s (%.1f MB) sequentially into RAM...", src.name, file_size / (1024 * 1024))
        with src.open("rb") as f_in:
            while True:
                chunk = f_in.read(chunk_size)
                if not chunk:
                    break
                buf.write(chunk)
        buf.seek(0)
        return buf
    except Exception as exc:
        buf.close()
        logger.warning("Sequential RAM read failed for %s (%s); falling back.", src, exc)
        return None

"""CPU-based NSFW image moderation adapter using SigLIP classification."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import shutil
import time
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image
import torch

from core.config import NSFW_BAD_LABELS, NSFW_LABELS
from core.fast_cache import stage_directory_to_local

from .base import AdapterStatus, BaseAdapter

logger = logging.getLogger(__name__)


class NSFWModerationAdapter(BaseAdapter):
    """Lazy-loading CPU adapter for strangerguardhf/nsfw_image_detection."""

    def __init__(self, model_name: str = "strangerguardhf/nsfw_image_detection"):
        super().__init__(model_id=model_name, feature_type="image_moderation")
        self.model_name = model_name
        self.processor = None
        self.model = None

    @staticmethod
    def _find_cached_snapshot(model_name: str) -> Optional[Path]:
        baked_hf = Path(os.getenv("BAKED_MODELS_DIR", "/app/baked_models")) / "huggingface"
        hf_home = Path(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")))
        for base in (baked_hf, hf_home):
            for candidate in (model_name, model_name.replace("_", "-")):
                snaps = base / "hub" / f"models--{candidate.replace('/', '--')}" / "snapshots"
                if not snaps.is_dir():
                    continue
                for snap in snaps.iterdir():
                    if (snap / "config.json").is_file() and (snap / "preprocessor_config.json").is_file():
                        if (snap / "model.safetensors").is_file() or (snap / "pytorch_model.bin").is_file():
                            return snap
        return None

    def load(self) -> Tuple[Any, Any]:
        """Lazy-load NSFW classification model and processor on CPU."""
        if self.model is not None and self.processor is not None:
            return self.processor, self.model

        self.status = AdapterStatus.LOADING
        logger.info("Loading NSFW model (%s) on CPU...", self.model_name)
        from transformers import AutoImageProcessor, SiglipForImageClassification

        try:
            cached_snap = self._find_cached_snapshot(self.model_name)
            if cached_snap is not None:
                local_snap = stage_directory_to_local(
                    cached_snap,
                    f"nsfw/{cached_snap.parent.parent.name}/{cached_snap.name}",
                )
                self.processor = AutoImageProcessor.from_pretrained(
                    str(local_snap), local_files_only=True
                )
                self.model = SiglipForImageClassification.from_pretrained(
                    str(local_snap), local_files_only=True
                ).to("cpu")
            else:
                try:
                    self.processor = AutoImageProcessor.from_pretrained(
                        self.model_name, local_files_only=True
                    )
                    self.model = SiglipForImageClassification.from_pretrained(
                        self.model_name, local_files_only=True
                    ).to("cpu")
                except OSError:
                    self.processor = AutoImageProcessor.from_pretrained(self.model_name)
                    self.model = SiglipForImageClassification.from_pretrained(
                        self.model_name
                    ).to("cpu")
        except Exception as exc:
            logger.warning(
                "Initial NSFW load failed (%s). Cleaning corrupt cache and retrying...", exc
            )
            hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
            for repo_name in (
                "models--strangerguardhf--nsfw_image_detection",
                "models--strangerguardhf--nsfw-image-detection",
            ):
                repo_dir = Path(hf_home) / "hub" / repo_name
                if repo_dir.exists():
                    logger.info("Removing corrupt cache at %s", repo_dir)
                    shutil.rmtree(repo_dir, ignore_errors=True)

            fallback_name = (
                "strangerguardhf/nsfw-image-detection"
                if self.model_name == "strangerguardhf/nsfw_image_detection"
                else self.model_name
            )
            try:
                self.processor = AutoImageProcessor.from_pretrained(
                    self.model_name, force_download=True
                )
                self.model = SiglipForImageClassification.from_pretrained(
                    self.model_name, force_download=True
                ).to("cpu")
            except Exception:
                self.processor = AutoImageProcessor.from_pretrained(
                    fallback_name, force_download=True
                )
                self.model = SiglipForImageClassification.from_pretrained(
                    fallback_name, force_download=True
                ).to("cpu")

        self.model.eval()
        self.status = AdapterStatus.LOADED
        logger.info("NSFW model loaded successfully on CPU.")
        return self.processor, self.model

    def unload(self) -> None:
        self.processor = None
        self.model = None
        self.status = AdapterStatus.UNLOADED

    def classify(
        self,
        image: Image.Image,
        processor: Optional[Any] = None,
        model: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Run NSFW classification on a PIL RGB image."""
        if processor is None or model is None:
            processor, model = self.load()

        rgb_img = image.convert("RGB")
        self.status = AdapterStatus.PROCESSING
        try:
            t0 = time.time()
            with torch.no_grad():
                inputs = processor(images=rgb_img, return_tensors="pt").to("cpu")
                logits = model(**inputs).logits
                probs = torch.softmax(logits, dim=-1)[0].tolist()

            inference_ms = int((time.time() - t0) * 1000)
            scores = {
                NSFW_LABELS[i]: round(float(probs[i]), 4)
                for i in range(min(len(NSFW_LABELS), len(probs)))
            }
            top_label = max(scores, key=scores.get)
            is_nsfw = (
                scores.get("Pornography", 0) >= 0.50
                or scores.get("Hentai", 0) >= 0.50
                or scores.get("Enticing or Sensual", 0) >= 0.70
                or top_label in NSFW_BAD_LABELS
            )
            return {
                "ok": True,
                "scores": scores,
                "top_label": top_label,
                "is_nsfw": is_nsfw,
                "inference_ms": inference_ms,
            }
        finally:
            self.status = AdapterStatus.LOADED if self.model is not None else AdapterStatus.UNLOADED

    def process(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        image = inputs.get("image")
        if not isinstance(image, Image.Image):
            raise ValueError("NSFWModerationAdapter requires a PIL.Image under 'image'.")
        return self.classify(image)

    def get_supported_formats(self) -> Dict[str, List[str]]:
        return {"input": ["png", "jpg", "jpeg"], "output": ["json"]}

    def get_parameter_schema(self) -> Dict[str, Any]:
        return {"parameters": {}}

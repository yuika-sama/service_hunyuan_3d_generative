"""Lightweight base adapter abstraction inspired by 3DAIGC-API for Serverless workers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from typing import Any, Dict, List


class AdapterStatus(str, Enum):
    UNLOADED = "unloaded"
    LOADING = "loading"
    LOADED = "loaded"
    PROCESSING = "processing"
    ERROR = "error"


class BaseAdapter(ABC):
    """Base contract for pluggable AI model adapters."""

    def __init__(self, model_id: str, feature_type: str):
        self.model_id = model_id
        self.feature_type = feature_type
        self.status = AdapterStatus.UNLOADED

    @abstractmethod
    def load(self, *args, **kwargs) -> Any:
        """Lazy-load underlying model resources."""

    @abstractmethod
    def unload(self) -> None:
        """Release model weights and clear accelerator cache."""

    @abstractmethod
    def process(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Execute inference for a validated request dictionary."""

    @abstractmethod
    def get_supported_formats(self) -> Dict[str, List[str]]:
        """Return supported input and output formats."""

    @abstractmethod
    def get_parameter_schema(self) -> Dict[str, Any]:
        """Return JSON Schema metadata describing model-specific parameters."""

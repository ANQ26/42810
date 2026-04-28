from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


class ModalityType(Enum):
    TEXT = "text"
    IMAGE = "image"
    TABULAR = "tabular"
    TIME_SERIES = "time_series"
    AUDIO = "audio"
    GENOMIC = "genomic"


class FusionStrategy(Enum):
    EARLY = "early"
    LATE = "late"
    HYBRID = "hybrid"
    ATTENTION = "attention"


@dataclass
class ModalityEmbedding:
    modality_type: ModalityType
    modality_name: str
    embedding: np.ndarray
    raw_data: Optional[Any] = None
    preprocessing_info: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class FusionResult:
    fusion_id: str
    fusion_strategy: str
    fused_embedding: np.ndarray
    modality_contributions: Dict[str, float]
    predictions: List[Dict[str, Any]] = field(default_factory=list)
    confidence: Optional[float] = None
    uncertainty: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseFusion(ABC):
    
    def __init__(
        self,
        modalities: List[ModalityType],
        embedding_dims: Dict[ModalityType, int],
        output_dim: int = 512,
    ):
        self.modalities = modalities
        self.embedding_dims = embedding_dims
        self.output_dim = output_dim
        self._weights: Dict[ModalityType, float] = {}
        self._is_trained: bool = False
    
    @abstractmethod
    def fuse(
        self,
        embeddings: Dict[ModalityType, np.ndarray],
        **kwargs,
    ) -> FusionResult:
        pass
    
    @abstractmethod
    def train(
        self,
        embeddings_list: List[Dict[ModalityType, np.ndarray]],
        labels: np.ndarray,
        **kwargs,
    ) -> Dict[str, Any]:
        pass
    
    def set_weights(self, weights: Dict[ModalityType, float]) -> None:
        total = sum(weights.values())
        if total > 0:
            self._weights = {k: v / total for k, v in weights.items()}
        else:
            self._weights = weights
    
    def get_weights(self) -> Dict[ModalityType, float]:
        return self._weights.copy()
    
    def normalize_embeddings(
        self,
        embeddings: Dict[ModalityType, np.ndarray],
    ) -> Dict[ModalityType, np.ndarray]:
        normalized = {}
        for modality, emb in embeddings.items():
            if len(emb.shape) == 1:
                emb = emb.reshape(1, -1)
            
            norm = np.linalg.norm(emb, axis=-1, keepdims=True)
            norm = np.where(norm == 0, 1, norm)
            normalized[modality] = emb / norm
        
        return normalized
    
    def validate_embeddings(
        self,
        embeddings: Dict[ModalityType, np.ndarray],
    ) -> bool:
        for modality in self.modalities:
            if modality not in embeddings:
                return False
        
        sample_count = None
        for modality, emb in embeddings.items():
            if len(emb.shape) == 1:
                current_count = 1
            else:
                current_count = emb.shape[0]
            
            if sample_count is None:
                sample_count = current_count
            elif sample_count != current_count:
                return False
        
        return True

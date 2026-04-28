from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np


class ModelType(Enum):
    CLASSIFICATION = "classification"
    REGRESSION = "regression"
    SEGMENTATION = "segmentation"
    DETECTION = "detection"
    CLUSTERING = "clustering"


class ModelStatus(Enum):
    NOT_INITIALIZED = "not_initialized"
    READY = "ready"
    TRAINING = "training"
    EVALUATING = "evaluating"
    ERROR = "error"


@dataclass
class ModelConfig:
    model_name: str
    model_type: ModelType
    input_shape: Tuple[int, ...]
    num_classes: Optional[int] = None
    version: str = "1.0.0"
    description: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PredictionResult:
    prediction_id: str
    model_name: str
    model_version: str
    timestamp: datetime = field(default_factory=datetime.now)
    predictions: List[Dict[str, Any]] = field(default_factory=list)
    confidence: Optional[float] = None
    uncertainty: Optional[float] = None
    explanation: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelPerformance:
    accuracy: Optional[float] = None
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1_score: Optional[float] = None
    auc_roc: Optional[float] = None
    specificity: Optional[float] = None
    sensitivity: Optional[float] = None
    confusion_matrix: Optional[List[List[int]]] = None
    metrics: Dict[str, float] = field(default_factory=dict)


class BaseModel(ABC):
    
    def __init__(self, config: ModelConfig):
        self.config = config
        self._model = None
        self._status = ModelStatus.NOT_INITIALIZED
        self._performance: Optional[ModelPerformance] = None
        self._training_history: List[Dict[str, Any]] = []
        self._last_prediction: Optional[PredictionResult] = None
    
    @property
    def status(self) -> ModelStatus:
        return self._status
    
    @property
    def performance(self) -> Optional[ModelPerformance]:
        return self._performance
    
    @abstractmethod
    def build(self, **kwargs) -> None:
        pass
    
    @abstractmethod
    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        validation_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        pass
    
    @abstractmethod
    def predict(self, X: np.ndarray, **kwargs) -> PredictionResult:
        pass
    
    @abstractmethod
    def evaluate(
        self,
        X: np.ndarray,
        y: np.ndarray,
        **kwargs,
    ) -> ModelPerformance:
        pass
    
    @abstractmethod
    def save(self, path: str) -> None:
        pass
    
    @abstractmethod
    def load(self, path: str) -> None:
        pass
    
    def get_info(self) -> Dict[str, Any]:
        return {
            "model_name": self.config.model_name,
            "model_type": self.config.model_type.value,
            "version": self.config.version,
            "status": self._status.value,
            "input_shape": self.config.input_shape,
            "num_classes": self.config.num_classes,
            "description": self.config.description,
            "performance": (
                {k: v for k, v in self._performance.__dict__.items() if v is not None}
                if self._performance
                else None
            ),
        }
    
    def predict_proba(self, X: np.ndarray, **kwargs) -> np.ndarray:
        raise NotImplementedError(f"predict_proba not implemented for {self.__class__.__name__}")
    
    def explain(self, X: np.ndarray, **kwargs) -> Dict[str, Any]:
        raise NotImplementedError(f"explain not implemented for {self.__class__.__name__}")

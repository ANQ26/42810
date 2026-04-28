from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, Union
from uuid import uuid4

import numpy as np

from .base_fusion import (
    BaseFusion, ModalityType, FusionStrategy,
    ModalityEmbedding, FusionResult
)
from .early_fusion import EarlyFusion, ConcatenationFusion, AdditionFusion
from .late_fusion import LateFusion, WeightedAverageFusion, StackingFusion
from .attention_fusion import CrossModalAttention, MultiHeadAttentionFusion, GatedFusion


@dataclass
class MultimodalInput:
    input_id: str = field(default_factory=lambda: str(uuid4()))
    patient_id: str = ""
    timestamp: datetime = field(default_factory=datetime.now)
    embeddings: Dict[ModalityType, np.ndarray] = field(default_factory=dict)
    raw_data: Dict[ModalityType, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MultimodalOutput:
    output_id: str = field(default_factory=lambda: str(uuid4()))
    input_id: str = ""
    patient_id: str = ""
    timestamp: datetime = field(default_factory=datetime.now)
    fusion_result: Optional[FusionResult] = None
    predictions: List[Dict[str, Any]] = field(default_factory=list)
    confidence: Optional[float] = None
    explanation: Optional[str] = None
    modality_contributions: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


class FusionPipeline:
    
    def __init__(
        self,
        modalities: List[ModalityType],
        embedding_dims: Dict[ModalityType, int],
        fusion_strategies: Optional[List[FusionStrategy]] = None,
        output_dim: int = 512,
        hidden_dim: int = 512,
    ):
        self.modalities = modalities
        self.embedding_dims = embedding_dims
        self.fusion_strategies = fusion_strategies or [FusionStrategy.LATE, FusionStrategy.ATTENTION]
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        
        self._fusion_models: Dict[FusionStrategy, BaseFusion] = {}
        self._classifier: Any = None
        self._is_trained: bool = False
        
        self._initialize_fusion_models()
    
    def _initialize_fusion_models(self) -> None:
        for strategy in self.fusion_strategies:
            if strategy == FusionStrategy.EARLY:
                self._fusion_models[strategy] = EarlyFusion(
                    modalities=self.modalities,
                    embedding_dims=self.embedding_dims,
                    output_dim=self.output_dim,
                )
            elif strategy == FusionStrategy.LATE:
                self._fusion_models[strategy] = LateFusion(
                    modalities=self.modalities,
                    embedding_dims=self.embedding_dims,
                    output_dim=self.output_dim,
                )
            elif strategy == FusionStrategy.ATTENTION:
                self._fusion_models[strategy] = MultiHeadAttentionFusion(
                    modalities=self.modalities,
                    embedding_dims=self.embedding_dims,
                    output_dim=self.output_dim,
                    hidden_dim=self.hidden_dim,
                )
            elif strategy == FusionStrategy.HYBRID:
                pass
    
    def add_embedding(
        self,
        modality: ModalityType,
        embedding: np.ndarray,
        raw_data: Optional[Any] = None,
    ) -> MultimodalInput:
        mm_input = MultimodalInput()
        mm_input.embeddings[modality] = embedding
        if raw_data is not None:
            mm_input.raw_data[modality] = raw_data
        return mm_input
    
    def fuse(
        self,
        mm_input: MultimodalInput,
        strategy: Optional[FusionStrategy] = None,
        return_all_strategies: bool = False,
        **kwargs,
    ) -> Union[FusionResult, Dict[FusionStrategy, FusionResult]]:
        if return_all_strategies:
            results = {}
            for strat, model in self._fusion_models.items():
                results[strat] = model.fuse(mm_input.embeddings, **kwargs)
            return results
        
        if strategy is None:
            strategy = self.fusion_strategies[0] if self.fusion_strategies else FusionStrategy.LATE
        
        if strategy not in self._fusion_models:
            raise ValueError(f"Fusion strategy {strategy} not initialized")
        
        return self._fusion_models[strategy].fuse(mm_input.embeddings, **kwargs)
    
    def train(
        self,
        mm_inputs: List[MultimodalInput],
        labels: np.ndarray,
        validation_split: float = 0.2,
        **kwargs,
    ) -> Dict[str, Any]:
        embeddings_list = []
        for mm_input in mm_inputs:
            embeddings_list.append(mm_input.embeddings)
        
        training_results = {}
        
        for strategy, model in self._fusion_models.items():
            try:
                result = model.train(embeddings_list, labels, validation_split=validation_split, **kwargs)
                training_results[strategy.value] = result
            except Exception as e:
                training_results[strategy.value] = {"error": str(e)}
        
        self._is_trained = True
        
        return training_results
    
    def predict(
        self,
        mm_input: MultimodalInput,
        **kwargs,
    ) -> MultimodalOutput:
        fusion_results = self.fuse(mm_input, return_all_strategies=True, **kwargs)
        
        all_embeddings = []
        all_contributions = {}
        
        for strategy, result in fusion_results.items():
            if result.fused_embedding is not None and len(result.fused_embedding) > 0:
                emb = result.fused_embedding
                if len(emb.shape) == 1:
                    emb = emb.reshape(1, -1)
                all_embeddings.append(emb)
                
                for modality, contribution in result.modality_contributions.items():
                    if modality not in all_contributions:
                        all_contributions[modality] = []
                    all_contributions[modality].append(contribution)
        
        if all_embeddings:
            stacked = np.concatenate(all_embeddings, axis=-1)
        else:
            stacked = np.array([])
        
        avg_contributions = {}
        for modality, contributions in all_contributions.items():
            if contributions:
                avg_contributions[modality] = float(np.mean(contributions))
        
        output = MultimodalOutput(
            input_id=mm_input.input_id,
            patient_id=mm_input.patient_id,
            modality_contributions=avg_contributions,
        )
        
        if len(fusion_results) == 1:
            output.fusion_result = list(fusion_results.values())[0]
        
        output.metadata["fusion_strategies_used"] = [s.value for s in fusion_results.keys()]
        output.metadata["fused_embedding_dim"] = stacked.shape[-1] if stacked.size > 0 else 0
        
        return output
    
    def get_fusion_model(self, strategy: FusionStrategy) -> Optional[BaseFusion]:
        return self._fusion_models.get(strategy)
    
    def set_modality_weights(
        self,
        weights: Dict[ModalityType, float],
    ) -> None:
        for model in self._fusion_models.values():
            model.set_weights(weights)


class MultimodalPredictor:
    
    def __init__(
        self,
        fusion_pipeline: FusionPipeline,
        prediction_models: Optional[Dict[str, Any]] = None,
    ):
        self.fusion_pipeline = fusion_pipeline
        self.prediction_models = prediction_models or {}
        self._scaler: Any = None
    
    def add_prediction_model(
        self,
        task_name: str,
        model: Any,
    ) -> None:
        self.prediction_models[task_name] = model
    
    def predict(
        self,
        mm_input: MultimodalInput,
        task_names: Optional[List[str]] = None,
        **kwargs,
    ) -> MultimodalOutput:
        fusion_output = self.fusion_pipeline.predict(mm_input, **kwargs)
        
        if task_names is None:
            task_names = list(self.prediction_models.keys())
        
        predictions = []
        
        for task_name in task_names:
            if task_name not in self.prediction_models:
                continue
            
            model = self.prediction_models[task_name]
            
            if fusion_output.fusion_result is not None:
                fused_emb = fusion_output.fusion_result.fused_embedding
            else:
                fused_emb = None
            
            if fused_emb is None or len(fused_emb) == 0:
                continue
            
            if len(fused_emb.shape) == 1:
                fused_emb = fused_emb.reshape(1, -1)
            
            if self._scaler is not None:
                fused_emb = self._scaler.transform(fused_emb)
            
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(fused_emb)
                if proba.shape[1] == 2:
                    pred_class = int(np.argmax(proba, axis=1)[0])
                    confidence = float(proba[0, pred_class])
                else:
                    pred_class = int(np.argmax(proba, axis=1)[0])
                    confidence = float(proba[0, pred_class])
            else:
                pred = model.predict(fused_emb)
                pred_class = int(pred[0]) if len(pred.shape) > 0 else int(pred)
                confidence = None
            
            predictions.append({
                "task_name": task_name,
                "prediction": pred_class,
                "confidence": confidence,
                "probabilities": proba.tolist() if 'proba' in dir() else None,
            })
        
        fusion_output.predictions = predictions
        
        if predictions:
            confidences = [p["confidence"] for p in predictions if p["confidence"] is not None]
            if confidences:
                fusion_output.confidence = float(np.mean(confidences))
        
        return fusion_output
    
    def train(
        self,
        mm_inputs: List[MultimodalInput],
        labels_dict: Dict[str, np.ndarray],
        **kwargs,
    ) -> Dict[str, Any]:
        fusion_results = []
        for mm_input in mm_inputs:
            result = self.fusion_pipeline.fuse(mm_input)
            fusion_results.append(result.fused_embedding)
        
        X = np.concatenate(fusion_results, axis=0)
        
        training_results = {}
        
        for task_name, labels in labels_dict.items():
            if task_name not in self.prediction_models:
                continue
            
            model = self.prediction_models[task_name]
            
            try:
                model.fit(X, labels)
                score = model.score(X, labels)
                training_results[task_name] = {
                    "train_score": score,
                    "n_samples": X.shape[0],
                }
            except Exception as e:
                training_results[task_name] = {"error": str(e)}
        
        return training_results

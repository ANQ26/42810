from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, Union
from uuid import uuid4

import numpy as np

try:
    from sklearn.linear_model import LogisticRegression, LinearRegression
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

from .base_fusion import (
    BaseFusion, ModalityType, FusionStrategy,
    ModalityEmbedding, FusionResult
)


class LateFusion(BaseFusion):
    
    def __init__(
        self,
        modalities: List[ModalityType],
        embedding_dims: Dict[ModalityType, int],
        output_dim: int = 512,
        combination_method: str = "weighted_average",
    ):
        super().__init__(modalities, embedding_dims, output_dim)
        
        self.combination_method = combination_method
        self._models: Dict[ModalityType, Any] = {}
        self._meta_model: Any = None
        self._scalers: Dict[ModalityType, StandardScaler] = {}
        
        for modality in modalities:
            self._weights[modality] = 1.0 / len(modalities)
    
    def train_per_modality(
        self,
        modality: ModalityType,
        X: np.ndarray,
        y: np.ndarray,
        model_type: str = "logistic_regression",
        **kwargs,
    ) -> Dict[str, Any]:
        if not SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn is required for training late fusion models")
        
        if modality not in self.modalities:
            raise ValueError(f"Modality {modality} not in configured modalities")
        
        if len(X.shape) == 1:
            X = X.reshape(-1, 1)
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        self._scalers[modality] = scaler
        
        is_classification = len(np.unique(y)) <= 20
        
        if is_classification:
            if model_type == "random_forest":
                model = RandomForestClassifier(
                    n_estimators=100,
                    max_depth=10,
                    random_state=42,
                    n_jobs=-1,
                )
            elif model_type == "gradient_boosting":
                model = GradientBoostingClassifier(
                    n_estimators=100,
                    max_depth=6,
                    learning_rate=0.1,
                    random_state=42,
                )
            else:
                model = LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                )
        else:
            model = LinearRegression()
        
        model.fit(X_scaled, y)
        self._models[modality] = model
        
        score = model.score(X_scaled, y)
        
        return {
            "modality": modality.value,
            "model_type": model_type,
            "train_score": score,
            "n_samples": X.shape[0],
        }
    
    def predict_per_modality(
        self,
        modality: ModalityType,
        X: np.ndarray,
        return_proba: bool = True,
    ) -> np.ndarray:
        if modality not in self._models:
            raise ValueError(f"No model trained for modality {modality}")
        
        if len(X.shape) == 1:
            X = X.reshape(-1, 1)
        
        if modality in self._scalers:
            X = self._scalers[modality].transform(X)
        
        model = self._models[modality]
        
        if return_proba and hasattr(model, "predict_proba"):
            proba = model.predict_proba(X)
            if proba.shape[1] == 2:
                return proba[:, 1]
            return proba
        
        return model.predict(X)
    
    def train_meta_model(
        self,
        predictions_dict: Dict[ModalityType, np.ndarray],
        y: np.ndarray,
        **kwargs,
    ) -> Dict[str, Any]:
        if not SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn is required for meta model training")
        
        pred_list = []
        for modality in self.modalities:
            if modality in predictions_dict:
                pred = predictions_dict[modality]
                if len(pred.shape) == 1:
                    pred = pred.reshape(-1, 1)
                pred_list.append(pred)
        
        X_meta = np.concatenate(pred_list, axis=1)
        
        is_classification = len(np.unique(y)) <= 20
        
        if is_classification:
            self._meta_model = LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
            )
        else:
            self._meta_model = LinearRegression()
        
        self._meta_model.fit(X_meta, y)
        
        score = self._meta_model.score(X_meta, y)
        
        if hasattr(self._meta_model, "coef_"):
            coefs = self._meta_model.coef_
            if len(coefs.shape) > 1:
                coefs = coefs[0]
            
            for i, modality in enumerate(self.modalities):
                if i < len(coefs):
                    self._weights[modality] = float(abs(coefs[i]))
            
            total_weight = sum(self._weights.values())
            if total_weight > 0:
                for modality in self._weights:
                    self._weights[modality] /= total_weight
        
        return {
            "meta_model_score": score,
            "modality_weights": {k.value: v for k, v in self._weights.items()},
        }
    
    def fuse(
        self,
        embeddings: Dict[ModalityType, np.ndarray],
        use_trained_models: bool = True,
        **kwargs,
    ) -> FusionResult:
        predictions = {}
        
        for modality in self.modalities:
            if modality in embeddings:
                if use_trained_models and modality in self._models:
                    pred = self.predict_per_modality(modality, embeddings[modality])
                    predictions[modality] = pred
                else:
                    emb = embeddings[modality]
                    if len(emb.shape) == 1:
                        emb = emb.reshape(1, -1)
                    predictions[modality] = emb
        
        if self._meta_model is not None:
            pred_list = []
            for modality in self.modalities:
                if modality in predictions:
                    pred = predictions[modality]
                    if len(pred.shape) == 1:
                        pred = pred.reshape(-1, 1)
                    pred_list.append(pred)
            
            if pred_list:
                X_meta = np.concatenate(pred_list, axis=1)
                if hasattr(self._meta_model, "predict_proba"):
                    fused = self._meta_model.predict_proba(X_meta)
                    if fused.shape[1] == 2:
                        fused = fused[:, 1].reshape(-1, 1)
                else:
                    fused = self._meta_model.predict(X_meta).reshape(-1, 1)
            else:
                fused = np.array([])
        else:
            if self.combination_method == "weighted_average":
                fused = self._weighted_average(predictions)
            elif self.combination_method == "max_pooling":
                fused = self._max_pooling(predictions)
            elif self.combination_method == "min_pooling":
                fused = self._min_pooling(predictions)
            elif self.combination_method == "product":
                fused = self._product(predictions)
            else:
                fused = self._weighted_average(predictions)
        
        contributions = {}
        for modality in self.modalities:
            if modality in embeddings:
                contributions[modality.value] = self._weights.get(modality, 0.0)
        
        return FusionResult(
            fusion_id=str(uuid4()),
            fusion_strategy=FusionStrategy.LATE.value,
            fused_embedding=fused,
            modality_contributions=contributions,
        )
    
    def _weighted_average(
        self,
        predictions: Dict[ModalityType, np.ndarray],
    ) -> np.ndarray:
        weighted_sum = None
        total_weight = 0.0
        
        for modality, pred in predictions.items():
            weight = self._weights.get(modality, 1.0)
            total_weight += weight
            
            if len(pred.shape) == 1:
                pred = pred.reshape(-1, 1)
            
            if weighted_sum is None:
                weighted_sum = pred * weight
            else:
                if pred.shape[-1] != weighted_sum.shape[-1]:
                    if pred.shape[-1] > weighted_sum.shape[-1]:
                        pred = pred[..., :weighted_sum.shape[-1]]
                    else:
                        padding = np.zeros((*pred.shape[:-1], weighted_sum.shape[-1] - pred.shape[-1]))
                        pred = np.concatenate([pred, padding], axis=-1)
                weighted_sum += pred * weight
        
        if weighted_sum is not None and total_weight > 0:
            return weighted_sum / total_weight
        
        return np.array([])
    
    def _max_pooling(
        self,
        predictions: Dict[ModalityType, np.ndarray],
    ) -> np.ndarray:
        max_val = None
        
        for modality, pred in predictions.items():
            if len(pred.shape) == 1:
                pred = pred.reshape(-1, 1)
            
            if max_val is None:
                max_val = pred.copy()
            else:
                if pred.shape[-1] != max_val.shape[-1]:
                    if pred.shape[-1] > max_val.shape[-1]:
                        pred = pred[..., :max_val.shape[-1]]
                    else:
                        padding = np.zeros((*pred.shape[:-1], max_val.shape[-1] - pred.shape[-1]))
                        pred = np.concatenate([pred, padding], axis=-1)
                max_val = np.maximum(max_val, pred)
        
        return max_val if max_val is not None else np.array([])
    
    def _min_pooling(
        self,
        predictions: Dict[ModalityType, np.ndarray],
    ) -> np.ndarray:
        min_val = None
        
        for modality, pred in predictions.items():
            if len(pred.shape) == 1:
                pred = pred.reshape(-1, 1)
            
            if min_val is None:
                min_val = pred.copy()
            else:
                if pred.shape[-1] != min_val.shape[-1]:
                    if pred.shape[-1] > min_val.shape[-1]:
                        pred = pred[..., :min_val.shape[-1]]
                    else:
                        padding = np.zeros((*pred.shape[:-1], min_val.shape[-1] - pred.shape[-1]))
                        pred = np.concatenate([pred, padding], axis=-1)
                min_val = np.minimum(min_val, pred)
        
        return min_val if min_val is not None else np.array([])
    
    def _product(
        self,
        predictions: Dict[ModalityType, np.ndarray],
    ) -> np.ndarray:
        product = None
        
        for modality, pred in predictions.items():
            if len(pred.shape) == 1:
                pred = pred.reshape(-1, 1)
            
            if product is None:
                product = pred.copy()
            else:
                if pred.shape[-1] != product.shape[-1]:
                    if pred.shape[-1] > product.shape[-1]:
                        pred = pred[..., :product.shape[-1]]
                    else:
                        padding = np.ones((*pred.shape[:-1], product.shape[-1] - pred.shape[-1]))
                        pred = np.concatenate([pred, padding], axis=-1)
                product = product * pred
        
        return product if product is not None else np.array([])
    
    def train(
        self,
        embeddings_list: List[Dict[ModalityType, np.ndarray]],
        labels: np.ndarray,
        per_modality_model_type: str = "logistic_regression",
        **kwargs,
    ) -> Dict[str, Any]:
        all_embeddings = {modality: [] for modality in self.modalities}
        
        for emb_dict in embeddings_list:
            for modality in self.modalities:
                if modality in emb_dict:
                    emb = emb_dict[modality]
                    if len(emb.shape) == 1:
                        emb = emb.reshape(1, -1)
                    all_embeddings[modality].append(emb)
        
        stacked_embeddings = {}
        for modality, emb_list in all_embeddings.items():
            if emb_list:
                stacked = np.concatenate(emb_list, axis=0)
                stacked_embeddings[modality] = stacked
        
        training_results = {}
        predictions_dict = {}
        
        for modality in self.modalities:
            if modality in stacked_embeddings:
                result = self.train_per_modality(
                    modality,
                    stacked_embeddings[modality],
                    labels,
                    model_type=per_modality_model_type,
                )
                training_results[modality.value] = result
                
                predictions_dict[modality] = self.predict_per_modality(
                    modality, stacked_embeddings[modality]
                )
        
        if len(predictions_dict) >= 2:
            meta_result = self.train_meta_model(predictions_dict, labels)
            training_results["meta_model"] = meta_result
        
        self._is_trained = True
        
        return training_results


class WeightedAverageFusion(LateFusion):
    
    def __init__(
        self,
        modalities: List[ModalityType],
        embedding_dims: Dict[ModalityType, int],
        weights: Optional[Dict[ModalityType, float]] = None,
    ):
        super().__init__(
            modalities=modalities,
            embedding_dims=embedding_dims,
            combination_method="weighted_average",
        )
        
        if weights:
            self.set_weights(weights)


class StackingFusion(LateFusion):
    
    def __init__(
        self,
        modalities: List[ModalityType],
        embedding_dims: Dict[ModalityType, int],
        meta_model_type: str = "logistic_regression",
    ):
        super().__init__(
            modalities=modalities,
            embedding_dims=embedding_dims,
            combination_method="meta_model",
        )
        
        self.meta_model_type = meta_model_type

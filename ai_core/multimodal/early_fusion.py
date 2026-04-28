from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, Union
from uuid import uuid4

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from .base_fusion import (
    BaseFusion, ModalityType, FusionStrategy,
    ModalityEmbedding, FusionResult
)


class EarlyFusion(BaseFusion):
    
    def __init__(
        self,
        modalities: List[ModalityType],
        embedding_dims: Dict[ModalityType, int],
        output_dim: int = 512,
        projection_layers: int = 2,
        use_batch_norm: bool = True,
        use_dropout: bool = True,
        dropout_rate: float = 0.3,
    ):
        super().__init__(modalities, embedding_dims, output_dim)
        
        self.projection_layers = projection_layers
        self.use_batch_norm = use_batch_norm
        self.use_dropout = use_dropout
        self.dropout_rate = dropout_rate
        
        self._projection_models: Dict[ModalityType, Any] = {}
        self._fusion_model: Any = None
        
        self._initialize_models()
    
    def _initialize_models(self) -> None:
        if not TORCH_AVAILABLE:
            return
        
        for modality in self.modalities:
            input_dim = self.embedding_dims.get(modality, 256)
            
            layers = []
            current_dim = input_dim
            
            for i in range(self.projection_layers):
                next_dim = self.output_dim if i == self.projection_layers - 1 else current_dim
                
                layers.append(nn.Linear(current_dim, next_dim))
                
                if self.use_batch_norm:
                    layers.append(nn.BatchNorm1d(next_dim))
                
                layers.append(nn.ReLU())
                
                if self.use_dropout:
                    layers.append(nn.Dropout(self.dropout_rate))
                
                current_dim = next_dim
            
            self._projection_models[modality] = nn.Sequential(*layers)
        
        fusion_input_dim = len(self.modalities) * self.output_dim
        
        self._fusion_model = nn.Sequential(
            nn.Linear(fusion_input_dim, self.output_dim * 2),
            nn.BatchNorm1d(self.output_dim * 2) if self.use_batch_norm else nn.Identity(),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate) if self.use_dropout else nn.Identity(),
            nn.Linear(self.output_dim * 2, self.output_dim),
        )
    
    def fuse(
        self,
        embeddings: Dict[ModalityType, np.ndarray],
        **kwargs,
    ) -> FusionResult:
        if not self.validate_embeddings(embeddings):
            raise ValueError("Invalid embeddings for fusion")
        
        normalized = self.normalize_embeddings(embeddings)
        
        if TORCH_AVAILABLE and self._projection_models:
            projected_embeddings = {}
            
            for modality, model in self._projection_models.items():
                if modality in normalized:
                    emb = torch.tensor(normalized[modality], dtype=torch.float32)
                    
                    if len(emb.shape) == 1:
                        emb = emb.unsqueeze(0)
                    
                    model.eval()
                    with torch.no_grad():
                        projected = model(emb).numpy()
                    projected_embeddings[modality] = projected
            
            concatenated = np.concatenate(
                [projected_embeddings[m] for m in self.modalities if m in projected_embeddings],
                axis=-1
            )
            
            concatenated_tensor = torch.tensor(concatenated, dtype=torch.float32)
            self._fusion_model.eval()
            with torch.no_grad():
                fused = self._fusion_model(concatenated_tensor).numpy()
        else:
            projected_embeddings = {}
            for modality in self.modalities:
                if modality in normalized:
                    emb = normalized[modality]
                    if len(emb.shape) == 1:
                        emb = emb.reshape(1, -1)
                    
                    target_dim = self.output_dim
                    if emb.shape[-1] != target_dim:
                        if emb.shape[-1] > target_dim:
                            emb = emb[..., :target_dim]
                        else:
                            padding = np.zeros((*emb.shape[:-1], target_dim - emb.shape[-1]))
                            emb = np.concatenate([emb, padding], axis=-1)
                    projected_embeddings[modality] = emb
            
            fused = np.concatenate(
                [projected_embeddings[m] for m in self.modalities if m in projected_embeddings],
                axis=-1
            )
            
            if fused.shape[-1] > self.output_dim:
                fused = fused[..., :self.output_dim]
        
        contributions = {}
        for i, modality in enumerate(self.modalities):
            if modality in embeddings:
                contributions[modality.value] = 1.0 / len(self.modalities)
        
        return FusionResult(
            fusion_id=str(uuid4()),
            fusion_strategy=FusionStrategy.EARLY.value,
            fused_embedding=fused,
            modality_contributions=contributions,
        )
    
    def train(
        self,
        embeddings_list: List[Dict[ModalityType, np.ndarray]],
        labels: np.ndarray,
        validation_split: float = 0.2,
        epochs: int = 50,
        batch_size: int = 32,
        learning_rate: float = 1e-4,
        **kwargs,
    ) -> Dict[str, Any]:
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for training early fusion models")
        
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
        
        n_samples = len(stacked_embeddings[next(iter(stacked_embeddings))])
        
        split_idx = int(n_samples * (1 - validation_split))
        
        train_embeddings = {}
        val_embeddings = {}
        
        for modality, emb in stacked_embeddings.items():
            train_embeddings[modality] = emb[:split_idx]
            val_embeddings[modality] = emb[split_idx:]
        
        train_labels = labels[:split_idx]
        val_labels = labels[split_idx:]
        
        params = []
        for model in self._projection_models.values():
            params.extend(model.parameters())
        params.extend(self._fusion_model.parameters())
        
        optimizer = torch.optim.Adam(params, lr=learning_rate)
        
        is_classification = len(np.unique(labels)) <= 20
        
        if is_classification:
            criterion = nn.CrossEntropyLoss()
            num_classes = len(np.unique(labels))
            classifier = nn.Linear(self.output_dim, num_classes)
        else:
            criterion = nn.MSELoss()
            classifier = nn.Linear(self.output_dim, 1)
        
        history = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
        }
        
        for epoch in range(epochs):
            for model in self._projection_models.values():
                model.train()
            self._fusion_model.train()
            classifier.train()
            
            epoch_loss = 0.0
            correct = 0
            total = 0
            
            n_train = len(train_embeddings[next(iter(train_embeddings))])
            indices = np.random.permutation(n_train)
            
            for start_idx in range(0, n_train, batch_size):
                batch_indices = indices[start_idx:start_idx + batch_size]
                
                batch_embeddings = {}
                for modality, emb in train_embeddings.items():
                    batch_embeddings[modality] = torch.tensor(
                        emb[batch_indices], dtype=torch.float32
                    )
                
                batch_labels = torch.tensor(train_labels[batch_indices], dtype=torch.long if is_classification else torch.float32)
                
                projected = {}
                for modality, model in self._projection_models.items():
                    if modality in batch_embeddings:
                        projected[modality] = model(batch_embeddings[modality])
                
                concatenated = torch.cat(
                    [projected[m] for m in self.modalities if m in projected],
                    dim=-1
                )
                
                fused = self._fusion_model(concatenated)
                outputs = classifier(fused)
                
                if is_classification:
                    loss = criterion(outputs, batch_labels)
                    preds = outputs.argmax(dim=1)
                    correct += (preds == batch_labels).sum().item()
                else:
                    outputs = outputs.squeeze(-1)
                    loss = criterion(outputs, batch_labels)
                
                total += len(batch_labels)
                epoch_loss += loss.item()
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            
            train_loss = epoch_loss / (n_train // batch_size + 1)
            train_acc = correct / total if total > 0 else 0.0
            
            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            
            for model in self._projection_models.values():
                model.eval()
            self._fusion_model.eval()
            classifier.eval()
            
            with torch.no_grad():
                val_emb_tensors = {}
                for modality, emb in val_embeddings.items():
                    val_emb_tensors[modality] = torch.tensor(emb, dtype=torch.float32)
                
                val_labels_tensor = torch.tensor(val_labels, dtype=torch.long if is_classification else torch.float32)
                
                projected = {}
                for modality, model in self._projection_models.items():
                    if modality in val_emb_tensors:
                        projected[modality] = model(val_emb_tensors[modality])
                
                concatenated = torch.cat(
                    [projected[m] for m in self.modalities if m in projected],
                    dim=-1
                )
                
                fused = self._fusion_model(concatenated)
                outputs = classifier(fused)
                
                if is_classification:
                    val_loss = criterion(outputs, val_labels_tensor).item()
                    val_preds = outputs.argmax(dim=1)
                    val_acc = (val_preds == val_labels_tensor).sum().item() / len(val_labels_tensor)
                else:
                    outputs = outputs.squeeze(-1)
                    val_loss = criterion(outputs, val_labels_tensor).item()
                    val_acc = 0.0
                
                history["val_loss"].append(val_loss)
                history["val_acc"].append(val_acc)
        
        self._is_trained = True
        
        return {
            "history": history,
            "final_train_loss": history["train_loss"][-1],
            "final_val_loss": history["val_loss"][-1],
            "final_train_acc": history["train_acc"][-1],
            "final_val_acc": history["val_acc"][-1],
            "epochs_trained": epochs,
        }


class ConcatenationFusion(EarlyFusion):
    
    def __init__(
        self,
        modalities: List[ModalityType],
        embedding_dims: Dict[ModalityType, int],
        output_dim: int = 512,
    ):
        super().__init__(
            modalities=modalities,
            embedding_dims=embedding_dims,
            output_dim=output_dim,
            projection_layers=1,
            use_batch_norm=False,
            use_dropout=False,
        )
    
    def fuse(
        self,
        embeddings: Dict[ModalityType, np.ndarray],
        **kwargs,
    ) -> FusionResult:
        if not self.validate_embeddings(embeddings):
            raise ValueError("Invalid embeddings for fusion")
        
        normalized = self.normalize_embeddings(embeddings)
        
        emb_list = []
        for modality in self.modalities:
            if modality in normalized:
                emb = normalized[modality]
                if len(emb.shape) == 1:
                    emb = emb.reshape(1, -1)
                emb_list.append(emb)
        
        fused = np.concatenate(emb_list, axis=-1)
        
        if fused.shape[-1] > self.output_dim:
            fused = fused[..., :self.output_dim]
        
        contributions = {}
        for i, modality in enumerate(self.modalities):
            if modality in embeddings:
                contributions[modality.value] = 1.0 / len(self.modalities)
        
        return FusionResult(
            fusion_id=str(uuid4()),
            fusion_strategy="concatenation",
            fused_embedding=fused,
            modality_contributions=contributions,
        )


class AdditionFusion(EarlyFusion):
    
    def __init__(
        self,
        modalities: List[ModalityType],
        embedding_dims: Dict[ModalityType, int],
        output_dim: int = 512,
        weights: Optional[Dict[ModalityType, float]] = None,
    ):
        super().__init__(
            modalities=modalities,
            embedding_dims=embedding_dims,
            output_dim=output_dim,
        )
        
        if weights:
            self.set_weights(weights)
        else:
            for modality in modalities:
                self._weights[modality] = 1.0 / len(modalities)
    
    def fuse(
        self,
        embeddings: Dict[ModalityType, np.ndarray],
        **kwargs,
    ) -> FusionResult:
        if not self.validate_embeddings(embeddings):
            raise ValueError("Invalid embeddings for fusion")
        
        normalized = self.normalize_embeddings(embeddings)
        
        fused = None
        weights_sum = 0.0
        
        for modality in self.modalities:
            if modality in normalized:
                emb = normalized[modality]
                if len(emb.shape) == 1:
                    emb = emb.reshape(1, -1)
                
                weight = self._weights.get(modality, 1.0)
                weights_sum += weight
                
                if fused is None:
                    fused = emb * weight
                else:
                    if emb.shape[-1] != fused.shape[-1]:
                        if emb.shape[-1] > fused.shape[-1]:
                            emb = emb[..., :fused.shape[-1]]
                        else:
                            padding = np.zeros((*emb.shape[:-1], fused.shape[-1] - emb.shape[-1]))
                            emb = np.concatenate([emb, padding], axis=-1)
                    
                    fused += emb * weight
        
        if fused is not None and weights_sum > 0:
            fused = fused / weights_sum
        
        contributions = {}
        for modality in self.modalities:
            if modality in embeddings:
                contributions[modality.value] = self._weights.get(modality, 0.0)
        
        return FusionResult(
            fusion_id=str(uuid4()),
            fusion_strategy="weighted_addition",
            fused_embedding=fused if fused is not None else np.array([]),
            modality_contributions=contributions,
        )

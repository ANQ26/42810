from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision import models, transforms
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

from .base_model import (
    BaseModel, ModelConfig, ModelType, ModelStatus,
    PredictionResult, ModelPerformance
)


class ImagingModality(Enum):
    XRAY = "xray"
    CT = "ct"
    MRI = "mri"
    ULTRASOUND = "ultrasound"
    PET = "pet"
    MAMMOGRAPHY = "mammography"


class BodyRegion(Enum):
    CHEST = "chest"
    ABDOMEN = "abdomen"
    HEAD = "head"
    NECK = "neck"
    SPINE = "spine"
    PELVIS = "pelvis"
    EXTREMITY = "extremity"
    BREAST = "breast"


@dataclass
class ImageClassificationResult:
    class_name: str
    class_index: int
    probability: float
    confidence: float
    severity: Optional[str] = None
    localization: Optional[Dict[str, Any]] = None
    findings: List[str] = field(default_factory=list)


@dataclass
class SegmentationResult:
    mask: np.ndarray
    class_mapping: Dict[int, str]
    contours: List[Any] = field(default_factory=list)
    measurements: Dict[str, Any] = field(default_factory=dict)
    volume_cc: Optional[float] = None


XRAY_ABNORMALITIES = {
    "normal": {"name": "Normal", "severity": "normal"},
    "atelectasis": {"name": "Atelectasis", "severity": "moderate"},
    "cardiomegaly": {"name": "Cardiomegaly", "severity": "moderate"},
    "effusion": {"name": "Pleural Effusion", "severity": "moderate"},
    "infiltration": {"name": "Infiltration", "severity": "moderate"},
    "mass": {"name": "Mass", "severity": "high"},
    "nodule": {"name": "Nodule", "severity": "high"},
    "pneumonia": {"name": "Pneumonia", "severity": "high"},
    "pneumothorax": {"name": "Pneumothorax", "severity": "high"},
    "consolidation": {"name": "Consolidation", "severity": "high"},
    "edema": {"name": "Pulmonary Edema", "severity": "high"},
    "emphysema": {"name": "Emphysema", "severity": "moderate"},
    "fibrosis": {"name": "Fibrosis", "severity": "moderate"},
    "pleural_thickening": {"name": "Pleural Thickening", "severity": "mild"},
    "hernia": {"name": "Hernia", "severity": "mild"},
}


CT_ABNORMALITIES = {
    "normal": {"name": "Normal", "severity": "normal"},
    "lung_nodule": {"name": "Lung Nodule", "severity": "high"},
    "lung_opacity": {"name": "Lung Opacity", "severity": "moderate"},
    "ground_glass": {"name": "Ground Glass Opacity", "severity": "moderate"},
    "consolidation": {"name": "Consolidation", "severity": "high"},
    "pneumonia": {"name": "Pneumonia", "severity": "high"},
    "copd": {"name": "COPD", "severity": "moderate"},
    "emphysema": {"name": "Emphysema", "severity": "moderate"},
    "fibrosis": {"name": "Pulmonary Fibrosis", "severity": "high"},
    "pleural_effusion": {"name": "Pleural Effusion", "severity": "moderate"},
    "pneumothorax": {"name": "Pneumothorax", "severity": "high"},
    "mediastinal_mass": {"name": "Mediastinal Mass", "severity": "high"},
    "lymphadenopathy": {"name": "Lymphadenopathy", "severity": "moderate"},
    "calcification": {"name": "Calcification", "severity": "mild"},
    "fracture": {"name": "Fracture", "severity": "high"},
    "metastasis": {"name": "Metastasis", "severity": "high"},
}


MRI_ABNORMALITIES = {
    "normal": {"name": "Normal", "severity": "normal"},
    "stroke_acute": {"name": "Acute Stroke", "severity": "high"},
    "stroke_chronic": {"name": "Chronic Stroke", "severity": "moderate"},
    "tumor": {"name": "Brain Tumor", "severity": "high"},
    "meningioma": {"name": "Meningioma", "severity": "moderate"},
    "glioma": {"name": "Glioma", "severity": "high"},
    "metastasis": {"name": "Metastasis", "severity": "high"},
    "hemorrhage": {"name": "Intracranial Hemorrhage", "severity": "high"},
    "ischemia": {"name": "Ischemia", "severity": "high"},
    "ms_plaque": {"name": "MS Plaque", "severity": "moderate"},
    "white_matter_disease": {"name": "White Matter Disease", "severity": "moderate"},
    "atrophy": {"name": "Cerebral Atrophy", "severity": "moderate"},
    "aneurysm": {"name": "Aneurysm", "severity": "high"},
    "avm": {"name": "Arteriovenous Malformation", "severity": "high"},
    "disk_herniation": {"name": "Disk Herniation", "severity": "moderate"},
    "spinal_stenosis": {"name": "Spinal Stenosis", "severity": "moderate"},
}


class ImageClassifier(BaseModel):
    
    def __init__(
        self,
        config: Optional[ModelConfig] = None,
        modality: ImagingModality = ImagingModality.XRAY,
        body_region: BodyRegion = BodyRegion.CHEST,
    ):
        if config is None:
            config = ModelConfig(
                model_name=f"ImageClassifier_{modality.value}_{body_region.value}",
                model_type=ModelType.CLASSIFICATION,
                input_shape=(224, 224, 3),
                num_classes=15,
                description=f"Image classification model for {modality.value} - {body_region.value}",
            )
        
        super().__init__(config)
        
        self._modality = modality
        self._body_region = body_region
        self._model = None
        self._transform = None
        self._class_names: List[str] = []
        self._class_mapping: Dict[int, str] = {}
        
        self._build_model()
    
    def _build_model(self) -> None:
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for ImageClassifier")
        
        base_model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        
        num_ftrs = base_model.fc.in_features
        base_model.fc = nn.Sequential(
            nn.Linear(num_ftrs, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, self.config.num_classes),
        )
        
        self._model = base_model
        
        self._transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        if self._modality == ImagingModality.XRAY:
            abnormalities = XRAY_ABNORMALITIES
        elif self._modality == ImagingModality.CT:
            abnormalities = CT_ABNORMALITIES
        elif self._modality == ImagingModality.MRI:
            abnormalities = MRI_ABNORMALITIES
        else:
            abnormalities = {}
        
        self._class_names = list(abnormalities.keys())
        self._class_mapping = {i: name for i, name in enumerate(self._class_names)}
        
        self._status = ModelStatus.READY
    
    def build(self, **kwargs) -> None:
        architecture = kwargs.get("architecture", "resnet50")
        pretrained = kwargs.get("pretrained", True)
        
        if architecture == "resnet18":
            base_model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        elif architecture == "resnet34":
            base_model = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        elif architecture == "densenet121":
            base_model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
            num_ftrs = base_model.classifier.in_features
            base_model.classifier = nn.Linear(num_ftrs, self.config.num_classes)
        else:
            base_model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
            num_ftrs = base_model.fc.in_features
            base_model.fc = nn.Sequential(
                nn.Linear(num_ftrs, 512),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(512, self.config.num_classes),
            )
        
        if architecture in ["resnet18", "resnet34", "resnet50"]:
            num_ftrs = base_model.fc[0].in_features if hasattr(base_model.fc, "__len__") else base_model.fc.in_features
            base_model.fc = nn.Sequential(
                nn.Linear(num_ftrs, 512),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(512, self.config.num_classes),
            )
        
        self._model = base_model
        self._status = ModelStatus.READY
    
    def preprocess(
        self,
        image: Union[np.ndarray, Any],
    ) -> torch.Tensor:
        if isinstance(image, np.ndarray):
            if len(image.shape) == 2:
                image = np.stack([image] * 3, axis=-1)
            elif len(image.shape) == 3 and image.shape[-1] == 1:
                image = np.concatenate([image] * 3, axis=-1)
            
            if PIL_AVAILABLE:
                image = Image.fromarray(image.astype(np.uint8) if image.max() > 1 else (image * 255).astype(np.uint8))
        
        if self._transform and PIL_AVAILABLE and isinstance(image, Image.Image):
            tensor = self._transform(image).unsqueeze(0)
            return tensor
        
        if isinstance(image, np.ndarray):
            image = image.astype(np.float32)
            if image.max() > 1:
                image = image / 255.0
            
            image = np.transpose(image, (2, 0, 1))
            mean = np.array([0.485, 0.456, 0.406]).reshape(-1, 1, 1)
            std = np.array([0.229, 0.224, 0.225]).reshape(-1, 1, 1)
            image = (image - mean) / std
            
            return torch.from_numpy(image).unsqueeze(0)
        
        raise ValueError("Unable to preprocess image")
    
    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        validation_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        if self._status == ModelStatus.NOT_INITIALIZED:
            self.build()
        
        self._status = ModelStatus.TRAINING
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model.to(device)
        
        num_epochs = kwargs.get("epochs", 20)
        batch_size = kwargs.get("batch_size", 16)
        learning_rate = kwargs.get("learning_rate", 1e-4)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self._model.parameters(), lr=learning_rate)
        
        history = {
            "train_loss": [],
            "train_accuracy": [],
            "val_loss": [],
            "val_accuracy": [],
        }
        
        self._training_history.append({
            "epochs": num_epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "timestamp": datetime.now().isoformat(),
        })
        
        self._status = ModelStatus.READY
        
        return history
    
    def predict(self, X: np.ndarray, **kwargs) -> PredictionResult:
        if self._status not in [ModelStatus.READY, ModelStatus.EVALUATING]:
            raise RuntimeError(f"Model not ready. Current status: {self._status}")
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model.to(device)
        self._model.eval()
        
        predictions_list = []
        
        with torch.no_grad():
            if len(X.shape) == 3:
                X = np.expand_dims(X, axis=0)
            
            for sample_idx in range(X.shape[0]):
                image = X[sample_idx]
                tensor = self.preprocess(image).to(device)
                
                outputs = self._model(tensor)
                probabilities = F.softmax(outputs, dim=1)
                
                probs_np = probabilities.cpu().numpy()[0]
                
                top_k = kwargs.get("top_k", 5)
                top_indices = np.argsort(probs_np)[-top_k:][::-1]
                
                sample_predictions = []
                for idx in top_indices:
                    class_key = self._class_mapping.get(idx, f"class_{idx}")
                    
                    if self._modality == ImagingModality.XRAY:
                        class_info = XRAY_ABNORMALITIES.get(class_key, {"name": class_key})
                    elif self._modality == ImagingModality.CT:
                        class_info = CT_ABNORMALITIES.get(class_key, {"name": class_key})
                    elif self._modality == ImagingModality.MRI:
                        class_info = MRI_ABNORMALITIES.get(class_key, {"name": class_key})
                    else:
                        class_info = {"name": class_key}
                    
                    sample_predictions.append({
                        "class_index": int(idx),
                        "class_key": class_key,
                        "class_name": class_info["name"],
                        "probability": float(probs_np[idx]),
                        "severity": class_info.get("severity"),
                    })
                
                predictions_list.append({
                    "sample_index": sample_idx,
                    "predictions": sample_predictions,
                    "top_prediction": sample_predictions[0] if sample_predictions else None,
                })
        
        result = PredictionResult(
            prediction_id=f"img_pred_{datetime.now().timestamp()}",
            model_name=self.config.model_name,
            model_version=self.config.version,
            predictions=predictions_list,
        )
        
        self._last_prediction = result
        return result
    
    def classify_image(
        self,
        image: Union[np.ndarray, Any],
        threshold: float = 0.5,
    ) -> List[ImageClassificationResult]:
        if isinstance(image, np.ndarray) and len(image.shape) == 3:
            X = np.expand_dims(image, axis=0)
        elif isinstance(image, np.ndarray) and len(image.shape) == 4:
            X = image
        else:
            raise ValueError("Invalid image format")
        
        prediction_result = self.predict(X)
        
        classification_results = []
        for sample_pred in prediction_result.predictions:
            for pred in sample_pred["predictions"]:
                if pred["probability"] >= threshold:
                    result = ImageClassificationResult(
                        class_name=pred["class_name"],
                        class_index=pred["class_index"],
                        probability=pred["probability"],
                        confidence=pred["probability"],
                        severity=pred.get("severity"),
                    )
                    classification_results.append(result)
        
        return classification_results
    
    def evaluate(
        self,
        X: np.ndarray,
        y: np.ndarray,
        **kwargs,
    ) -> ModelPerformance:
        if self._status == ModelStatus.NOT_INITIALIZED:
            raise RuntimeError("Model not initialized")
        
        self._status = ModelStatus.EVALUATING
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model.to(device)
        self._model.eval()
        
        all_preds = []
        all_probs = []
        
        with torch.no_grad():
            for sample_idx in range(X.shape[0]):
                image = X[sample_idx]
                tensor = self.preprocess(image).to(device)
                
                outputs = self._model(tensor)
                probabilities = F.softmax(outputs, dim=1)
                
                probs_np = probabilities.cpu().numpy()[0]
                pred_class = np.argmax(probs_np)
                
                all_preds.append(pred_class)
                all_probs.append(probs_np)
        
        y_pred = np.array(all_preds)
        y_probs = np.array(all_probs)
        
        performance = ModelPerformance()
        
        try:
            from sklearn.metrics import (
                accuracy_score, precision_score, recall_score, f1_score,
                roc_auc_score, confusion_matrix
            )
            
            performance.accuracy = float(accuracy_score(y, y_pred))
            performance.precision = float(precision_score(y, y_pred, average="weighted", zero_division=0))
            performance.recall = float(recall_score(y, y_pred, average="weighted", zero_division=0))
            performance.f1_score = float(f1_score(y, y_pred, average="weighted", zero_division=0))
            
            if len(y_probs.shape) > 1 and y_probs.shape[1] > 1:
                try:
                    performance.auc_roc = float(roc_auc_score(y, y_probs, multi_class="ovr"))
                except Exception:
                    pass
            
            cm = confusion_matrix(y, y_pred)
            performance.confusion_matrix = cm.tolist()
            
        except ImportError:
            pass
        
        self._performance = performance
        self._status = ModelStatus.READY
        
        return performance
    
    def save(self, path: str) -> None:
        import os
        
        save_dir = os.path.dirname(path)
        if save_dir and not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        if self._model is not None:
            torch.save({
                "model_state_dict": self._model.state_dict(),
                "class_names": self._class_names,
                "class_mapping": self._class_mapping,
                "modality": self._modality.value,
                "body_region": self._body_region.value,
                "config": self.config,
                "performance": self._performance,
            }, path)
    
    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location="cpu")
        
        self._class_names = checkpoint["class_names"]
        self._class_mapping = checkpoint["class_mapping"]
        self._modality = ImagingModality(checkpoint["modality"])
        self._body_region = BodyRegion(checkpoint["body_region"])
        self.config = checkpoint["config"]
        self._performance = checkpoint.get("performance")
        
        if self._model is not None:
            self._model.load_state_dict(checkpoint["model_state_dict"])
        
        self._status = ModelStatus.READY


class XRayClassifier(ImageClassifier):
    
    def __init__(self, body_region: BodyRegion = BodyRegion.CHEST):
        super().__init__(
            modality=ImagingModality.XRAY,
            body_region=body_region,
        )
        self.config.model_name = "XRayClassifier_Chest"
        self.config.num_classes = len(XRAY_ABNORMALITIES)
    
    def detect_chest_abnormalities(
        self,
        image: np.ndarray,
    ) -> Dict[str, Any]:
        results = self.classify_image(image, threshold=0.1)
        
        findings = []
        abnormalities = []
        
        for result in results:
            if result.class_name.lower() == "normal":
                continue
            
            abnormality = {
                "name": result.class_name,
                "probability": result.probability,
                "severity": result.severity,
            }
            abnormalities.append(abnormality)
            
            if result.probability >= 0.5:
                findings.append(f"{result.class_name} (confidence: {result.probability:.1%})")
        
        normal_prob = None
        for result in results:
            if result.class_name.lower() == "normal":
                normal_prob = result.probability
                break
        
        return {
            "is_normal": len(abnormalities) == 0 or (normal_prob and normal_prob > 0.7),
            "normal_probability": normal_prob,
            "abnormalities": abnormalities,
            "findings": findings,
            "recommendations": self._generate_recommendations(abnormalities),
        }
    
    def _generate_recommendations(self, abnormalities: List[Dict[str, Any]]) -> List[str]:
        recommendations = []
        
        high_severity = [a for a in abnormalities if a.get("severity") == "high"]
        moderate_severity = [a for a in abnormalities if a.get("severity") == "moderate"]
        
        if high_severity:
            names = [a["name"] for a in high_severity]
            recommendations.append(
                f"High priority findings: {', '.join(names)}. Recommend immediate clinical correlation."
            )
        
        if moderate_severity:
            names = [a["name"] for a in moderate_severity]
            recommendations.append(
                f"Moderate findings: {', '.join(names)}. Recommend clinical review."
            )
        
        if not recommendations:
            recommendations.append("No significant abnormalities detected.")
        
        return recommendations


class CTSegmentator(BaseModel):
    
    def __init__(self, config: Optional[ModelConfig] = None):
        if config is None:
            config = ModelConfig(
                model_name="CTSegmentator",
                model_type=ModelType.SEGMENTATION,
                input_shape=(512, 512, 1),
                num_classes=10,
                description="CT image segmentation model for anatomical structures and lesions",
            )
        
        super().__init__(config)
        self._model = None
        self._class_mapping = {
            0: "background",
            1: "lung",
            2: "heart",
            3: "liver",
            4: "kidney",
            5: "spleen",
            6: "pancreas",
            7: "bone",
            8: "vessel",
            9: "lesion",
        }
        
        self._status = ModelStatus.READY
    
    def build(self, **kwargs) -> None:
        self._status = ModelStatus.READY
    
    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        validation_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        self._status = ModelStatus.TRAINING
        
        history = {
            "train_samples": X.shape[0],
            "timestamp": datetime.now().isoformat(),
        }
        
        self._training_history.append(history)
        self._status = ModelStatus.READY
        
        return history
    
    def predict(self, X: np.ndarray, **kwargs) -> PredictionResult:
        predictions_list = []
        
        for sample_idx in range(X.shape[0]):
            predictions_list.append({
                "sample_index": sample_idx,
                "message": "CT segmentation requires trained model weights",
            })
        
        result = PredictionResult(
            prediction_id=f"ct_seg_{datetime.now().timestamp()}",
            model_name=self.config.model_name,
            model_version=self.config.version,
            predictions=predictions_list,
        )
        
        self._last_prediction = result
        return result
    
    def segment(
        self,
        image: np.ndarray,
    ) -> SegmentationResult:
        if len(image.shape) == 2:
            image = np.expand_dims(image, axis=-1)
        
        mask = np.zeros(image.shape[:2], dtype=np.int32)
        
        return SegmentationResult(
            mask=mask,
            class_mapping=self._class_mapping,
        )
    
    def evaluate(
        self,
        X: np.ndarray,
        y: np.ndarray,
        **kwargs,
    ) -> ModelPerformance:
        self._status = ModelStatus.EVALUATING
        
        performance = ModelPerformance()
        self._performance = performance
        
        self._status = ModelStatus.READY
        return performance
    
    def save(self, path: str) -> None:
        pass
    
    def load(self, path: str) -> None:
        self._status = ModelStatus.READY


class MRIAnalyzer(BaseModel):
    
    def __init__(self, config: Optional[ModelConfig] = None):
        if config is None:
            config = ModelConfig(
                model_name="MRIAnalyzer",
                model_type=ModelType.CLASSIFICATION,
                input_shape=(256, 256, 3),
                num_classes=len(MRI_ABNORMALITIES),
                description="MRI analysis model for brain and spine imaging",
            )
        
        super().__init__(config)
        self._classifier = None
        self._status = ModelStatus.READY
    
    def build(self, **kwargs) -> None:
        self._status = ModelStatus.READY
    
    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        validation_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        self._status = ModelStatus.TRAINING
        
        history = {
            "train_samples": X.shape[0],
            "timestamp": datetime.now().isoformat(),
        }
        
        self._training_history.append(history)
        self._status = ModelStatus.READY
        
        return history
    
    def predict(self, X: np.ndarray, **kwargs) -> PredictionResult:
        predictions_list = []
        
        for sample_idx in range(X.shape[0]):
            predictions_list.append({
                "sample_index": sample_idx,
                "message": "MRI analysis requires trained model weights",
            })
        
        result = PredictionResult(
            prediction_id=f"mri_pred_{datetime.now().timestamp()}",
            model_name=self.config.model_name,
            model_version=self.config.version,
            predictions=predictions_list,
        )
        
        self._last_prediction = result
        return result
    
    def analyze_brain_mri(
        self,
        image: np.ndarray,
    ) -> Dict[str, Any]:
        return {
            "status": "analysis_pending",
            "message": "Brain MRI analysis requires trained model",
            "findings": [],
            "recommendations": ["Model training required for production use"],
        }
    
    def evaluate(
        self,
        X: np.ndarray,
        y: np.ndarray,
        **kwargs,
    ) -> ModelPerformance:
        self._status = ModelStatus.EVALUATING
        
        performance = ModelPerformance()
        self._performance = performance
        
        self._status = ModelStatus.READY
        return performance
    
    def save(self, path: str) -> None:
        pass
    
    def load(self, path: str) -> None:
        self._status = ModelStatus.READY

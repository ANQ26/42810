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
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        roc_auc_score, confusion_matrix
    )
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

from .base_model import (
    BaseModel, ModelConfig, ModelType, ModelStatus,
    PredictionResult, ModelPerformance
)


class DiagnosisSeverity(Enum):
    MILD = "mild"
    MODERATE = "moderate"
    SEVERE = "severe"
    CRITICAL = "critical"
    UNKNOWN = "unknown"


@dataclass
class DiseasePrediction:
    disease_name: str
    disease_code: str
    probability: float
    confidence: float
    severity: DiagnosisSeverity = DiagnosisSeverity.UNKNOWN
    supporting_symptoms: List[str] = field(default_factory=list)
    differential_diagnosis: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class DiagnosisResult:
    primary_diagnosis: Optional[DiseasePrediction] = None
    differential_diagnoses: List[DiseasePrediction] = field(default_factory=list)
    all_predictions: List[DiseasePrediction] = field(default_factory=list)
    confidence_score: float = 0.0
    risk_factors: List[str] = field(default_factory=list)
    recommended_tests: List[str] = field(default_factory=list)
    explanation: str = ""


COMMON_DISEASES = {
    "diabetes_mellitus": {
        "name": "Diabetes Mellitus",
        "code": "E11",
        "code_system": "ICD-10",
        "key_features": ["blood_glucose", "hba1c", "polyuria", "polydipsia", "weight_loss"],
        "risk_factors": ["obesity", "family_history", "hypertension", "dyslipidemia", "age_over_45"],
    },
    "hypertension": {
        "name": "Hypertension",
        "code": "I10",
        "code_system": "ICD-10",
        "key_features": ["systolic_bp", "diastolic_bp", "headache", "dizziness", "chest_pain"],
        "risk_factors": ["obesity", "family_history", "smoking", "high_salt_intake", "stress"],
    },
    "coronary_artery_disease": {
        "name": "Coronary Artery Disease",
        "code": "I25",
        "code_system": "ICD-10",
        "key_features": ["chest_pain", "shortness_of_breath", "troponin", "ecg_changes", "stress_test"],
        "risk_factors": ["hypertension", "diabetes", "dyslipidemia", "smoking", "family_history"],
    },
    "chronic_kidney_disease": {
        "name": "Chronic Kidney Disease",
        "code": "N18",
        "code_system": "ICD-10",
        "key_features": ["creatinine", "bun", "egfr", "proteinuria", "hematuria"],
        "risk_factors": ["diabetes", "hypertension", "family_history", "cardiovascular_disease"],
    },
    "chronic_obstructive_pulmonary_disease": {
        "name": "COPD",
        "code": "J44",
        "code_system": "ICD-10",
        "key_features": ["fev1", "fvc", "dyspnea", "cough", "sputum_production"],
        "risk_factors": ["smoking", "air_pollution", "occupational_exposure", "alpha1_antitrypsin_deficiency"],
    },
    "heart_failure": {
        "name": "Heart Failure",
        "code": "I50",
        "code_system": "ICD-10",
        "key_features": ["bnp", "nt_probnp", "ejection_fraction", "edema", "orthopnea"],
        "risk_factors": ["hypertension", "coronary_artery_disease", "diabetes", "valvular_heart_disease"],
    },
    "stroke": {
        "name": "Cerebrovascular Disease (Stroke)",
        "code": "I63",
        "code_system": "ICD-10",
        "key_features": ["facial_drooping", "arm_weakness", "speech_difficulty", "sudden_headache", "vision_loss"],
        "risk_factors": ["hypertension", "diabetes", "atrial_fibrillation", "smoking", "dyslipidemia"],
    },
    "asthma": {
        "name": "Asthma",
        "code": "J45",
        "code_system": "ICD-10",
        "key_features": ["wheezing", "cough", "dyspnea", "chest_tightness", "peak_flow"],
        "risk_factors": ["allergies", "family_history", "smoking", "air_pollution", "obesity"],
    },
    "hyperlipidemia": {
        "name": "Hyperlipidemia",
        "code": "E78",
        "code_system": "ICD-10",
        "key_features": ["total_cholesterol", "ldl", "hdl", "triglycerides"],
        "risk_factors": ["obesity", "diet", "inactivity", "family_history", "hypothyroidism"],
    },
    "anemia": {
        "name": "Anemia",
        "code": "D64",
        "code_system": "ICD-10",
        "key_features": ["hemoglobin", "hematocrit", "mcv", "mch", "ferritin"],
        "risk_factors": ["iron_deficiency", "vitamin_b12_deficiency", "folate_deficiency", "chronic_disease"],
    },
}


class CommonDiseaseClassifier(BaseModel):
    
    def __init__(self, config: Optional[ModelConfig] = None):
        if config is None:
            config = ModelConfig(
                model_name="CommonDiseaseClassifier",
                model_type=ModelType.CLASSIFICATION,
                input_shape=(None, 50),
                num_classes=len(COMMON_DISEASES),
                description="Multi-label classifier for common chronic and acute diseases",
            )
        
        super().__init__(config)
        
        self._classifier = None
        self._scaler = None
        self._feature_names: List[str] = []
        self._disease_mapping: Dict[int, str] = {}
        self._thresholds: Dict[str, float] = {}
        self._build_sklearn_model()
    
    def _build_sklearn_model(self) -> None:
        if not SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn is required for CommonDiseaseClassifier")
        
        self._classifier = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        
        self._scaler = StandardScaler()
        
        for idx, (disease_key, disease_info) in enumerate(COMMON_DISEASES.items()):
            self._disease_mapping[idx] = disease_key
            self._thresholds[disease_key] = 0.5
        
        self._status = ModelStatus.READY
    
    def build(self, **kwargs) -> None:
        model_type = kwargs.get("model_type", "random_forest")
        
        if model_type == "xgboost" and XGBOOST_AVAILABLE:
            self._classifier = xgb.XGBClassifier(
                n_estimators=200,
                max_depth=8,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                use_label_encoder=False,
                eval_metric="logloss",
            )
        elif model_type == "gradient_boosting":
            self._classifier = GradientBoostingClassifier(
                n_estimators=200,
                max_depth=8,
                learning_rate=0.05,
                random_state=42,
            )
        elif model_type == "logistic_regression":
            self._classifier = LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
            )
        
        self._status = ModelStatus.READY
    
    def set_feature_names(self, feature_names: List[str]) -> None:
        self._feature_names = feature_names
    
    def set_disease_thresholds(self, thresholds: Dict[str, float]) -> None:
        self._thresholds.update(thresholds)
    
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
        
        if self._scaler is not None:
            X_scaled = self._scaler.fit_transform(X)
        else:
            X_scaled = X
        
        self._classifier.fit(X_scaled, y)
        
        history = {
            "train_samples": X.shape[0],
            "features": X.shape[1],
            "timestamp": datetime.now().isoformat(),
        }
        
        self._training_history.append(history)
        
        if validation_data is not None:
            X_val, y_val = validation_data
            self._status = ModelStatus.EVALUATING
            self._performance = self.evaluate(X_val, y_val)
            history["validation_metrics"] = {
                "accuracy": self._performance.accuracy,
                "f1_score": self._performance.f1_score,
            }
        
        self._status = ModelStatus.READY
        
        return history
    
    def predict(self, X: np.ndarray, **kwargs) -> PredictionResult:
        if self._status not in [ModelStatus.READY, ModelStatus.EVALUATING]:
            raise RuntimeError(f"Model not ready. Current status: {self._status}")
        
        if self._scaler is not None:
            X_scaled = self._scaler.transform(X)
        else:
            X_scaled = X
        
        if hasattr(self._classifier, "predict_proba"):
            probabilities = self._classifier.predict_proba(X_scaled)
        else:
            predictions = self._classifier.predict(X_scaled)
            probabilities = np.eye(len(self._disease_mapping))[predictions]
        
        predictions_list = []
        for sample_idx, sample_probs in enumerate(probabilities):
            sample_predictions = []
            for class_idx, prob in enumerate(sample_probs):
                disease_key = self._disease_mapping.get(class_idx, f"unknown_{class_idx}")
                disease_info = COMMON_DISEASES.get(disease_key, {
                    "name": disease_key,
                    "code": "",
                })
                
                threshold = self._thresholds.get(disease_key, 0.5)
                is_predicted = prob >= threshold
                
                sample_predictions.append({
                    "disease_key": disease_key,
                    "disease_name": disease_info["name"],
                    "disease_code": disease_info.get("code", ""),
                    "probability": float(prob),
                    "threshold": threshold,
                    "is_predicted": is_predicted,
                    "supporting_features": disease_info.get("key_features", []),
                    "risk_factors": disease_info.get("risk_factors", []),
                })
            
            sample_predictions.sort(key=lambda x: x["probability"], reverse=True)
            predictions_list.append({
                "sample_index": sample_idx,
                "predictions": sample_predictions,
                "top_diagnosis": sample_predictions[0] if sample_predictions else None,
            })
        
        result = PredictionResult(
            prediction_id=f"pred_{datetime.now().timestamp()}",
            model_name=self.config.model_name,
            model_version=self.config.version,
            predictions=predictions_list,
        )
        
        self._last_prediction = result
        return result
    
    def predict_with_explanation(
        self,
        X: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> List[DiagnosisResult]:
        prediction_result = self.predict(X)
        
        feature_names = feature_names or self._feature_names
        
        diagnosis_results = []
        for sample_pred in prediction_result.predictions:
            all_diseases = sample_pred["predictions"]
            
            disease_predictions = []
            for pred in all_diseases[:5]:
                severity = self._determine_severity(pred["probability"])
                disease_predictions.append(DiseasePrediction(
                    disease_name=pred["disease_name"],
                    disease_code=pred["disease_code"],
                    probability=pred["probability"],
                    confidence=pred["probability"],
                    severity=severity,
                    supporting_symptoms=pred["supporting_features"][:5] if pred["supporting_features"] else [],
                ))
            
            primary = disease_predictions[0] if disease_predictions else None
            differential = disease_predictions[1:4] if len(disease_predictions) > 1 else []
            
            explanation = self._generate_explanation(primary, differential, sample_pred)
            
            diagnosis_results.append(DiagnosisResult(
                primary_diagnosis=primary,
                differential_diagnoses=differential,
                all_predictions=disease_predictions,
                confidence_score=primary.probability if primary else 0.0,
                risk_factors=primary.supporting_symptoms if primary else [],
                recommended_tests=self._get_recommended_tests(primary),
                explanation=explanation,
            ))
        
        return diagnosis_results
    
    def _determine_severity(self, probability: float) -> DiagnosisSeverity:
        if probability >= 0.9:
            return DiagnosisSeverity.CRITICAL
        elif probability >= 0.7:
            return DiagnosisSeverity.SEVERE
        elif probability >= 0.5:
            return DiagnosisSeverity.MODERATE
        elif probability >= 0.3:
            return DiagnosisSeverity.MILD
        return DiagnosisSeverity.UNKNOWN
    
    def _generate_explanation(
        self,
        primary: Optional[DiseasePrediction],
        differential: List[DiseasePrediction],
        sample_data: Dict[str, Any],
    ) -> str:
        if not primary:
            return "No definitive diagnosis could be made."
        
        explanation_parts = []
        
        confidence_text = "high" if primary.confidence >= 0.7 else "moderate" if primary.confidence >= 0.5 else "low"
        explanation_parts.append(
            f"Primary diagnosis suggests {primary.disease_name} "
            f"with {confidence_text} confidence ({primary.confidence:.1%})."
        )
        
        if primary.supporting_symptoms:
            explanation_parts.append(
                f"Supporting features include: {', '.join(primary.supporting_symptoms[:3])}."
            )
        
        if differential:
            diff_names = [d.disease_name for d in differential[:2]]
            explanation_parts.append(
                f"Consider differential diagnoses: {', '.join(diff_names)}."
            )
        
        return " ".join(explanation_parts)
    
    def _get_recommended_tests(self, diagnosis: Optional[DiseasePrediction]) -> List[str]:
        if not diagnosis:
            return []
        
        test_mapping = {
            "diabetes_mellitus": ["Fasting Blood Glucose", "HbA1c", "Oral Glucose Tolerance Test"],
            "hypertension": ["24-hour Ambulatory BP Monitoring", "ECG", "Renal Function Tests"],
            "coronary_artery_disease": ["ECG", "Troponin", "Stress Test", "Coronary Angiography"],
            "chronic_kidney_disease": ["Serum Creatinine", "eGFR", "Urinalysis", "Renal Ultrasound"],
            "chronic_obstructive_pulmonary_disease": ["Spirometry", "Chest X-ray", "Arterial Blood Gases"],
            "heart_failure": ["BNP", "Echocardiogram", "ECG", "Chest X-ray"],
            "stroke": ["CT Scan", "MRI", "Carotid Doppler", "ECG"],
            "asthma": ["Spirometry", "Peak Flow", "Bronchodilator Response Test"],
            "hyperlipidemia": ["Lipid Panel (Total Cholesterol, LDL, HDL, Triglycerides)"],
            "anemia": ["CBC with Differential", "Iron Studies", "Vitamin B12, Folate Levels"],
        }
        
        for key, tests in test_mapping.items():
            if key in diagnosis.disease_name.lower() or key in diagnosis.disease_code.lower():
                return tests
        
        return ["Further clinical evaluation recommended"]
    
    def evaluate(
        self,
        X: np.ndarray,
        y: np.ndarray,
        **kwargs,
    ) -> ModelPerformance:
        if self._status == ModelStatus.NOT_INITIALIZED:
            raise RuntimeError("Model not initialized")
        
        self._status = ModelStatus.EVALUATING
        
        if self._scaler is not None:
            X_scaled = self._scaler.transform(X)
        else:
            X_scaled = X
        
        y_pred = self._classifier.predict(X_scaled)
        
        if len(y.shape) > 1 and y.shape[1] > 1:
            y_single = y.argmax(axis=1)
            y_pred_single = y_pred.argmax(axis=1) if len(y_pred.shape) > 1 else y_pred
        else:
            y_single = y
            y_pred_single = y_pred
        
        performance = ModelPerformance()
        
        try:
            performance.accuracy = float(accuracy_score(y_single, y_pred_single))
        except Exception:
            pass
        
        try:
            performance.precision = float(precision_score(y_single, y_pred_single, average="weighted", zero_division=0))
        except Exception:
            pass
        
        try:
            performance.recall = float(recall_score(y_single, y_pred_single, average="weighted", zero_division=0))
        except Exception:
            pass
        
        try:
            performance.f1_score = float(f1_score(y_single, y_pred_single, average="weighted", zero_division=0))
        except Exception:
            pass
        
        try:
            if hasattr(self._classifier, "predict_proba"):
                y_proba = self._classifier.predict_proba(X_scaled)
                if len(y_proba.shape) > 1 and y_proba.shape[1] > 1:
                    performance.auc_roc = float(roc_auc_score(y_single, y_proba, multi_class="ovr"))
                else:
                    performance.auc_roc = float(roc_auc_score(y_single, y_proba[:, 1] if len(y_proba.shape) > 1 else y_proba))
        except Exception:
            pass
        
        try:
            cm = confusion_matrix(y_single, y_pred_single)
            performance.confusion_matrix = cm.tolist()
        except Exception:
            pass
        
        self._performance = performance
        self._status = ModelStatus.READY
        
        return performance
    
    def save(self, path: str) -> None:
        import joblib
        import os
        
        save_dir = os.path.dirname(path)
        if save_dir and not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        save_data = {
            "classifier": self._classifier,
            "scaler": self._scaler,
            "feature_names": self._feature_names,
            "disease_mapping": self._disease_mapping,
            "thresholds": self._thresholds,
            "config": self.config,
            "performance": self._performance,
            "training_history": self._training_history,
        }
        
        joblib.dump(save_data, path)
    
    def load(self, path: str) -> None:
        import joblib
        
        save_data = joblib.load(path)
        
        self._classifier = save_data["classifier"]
        self._scaler = save_data["scaler"]
        self._feature_names = save_data["feature_names"]
        self._disease_mapping = save_data["disease_mapping"]
        self._thresholds = save_data["thresholds"]
        self.config = save_data["config"]
        self._performance = save_data.get("performance")
        self._training_history = save_data.get("training_history", [])
        
        self._status = ModelStatus.READY
    
    def get_feature_importance(self, top_n: int = 20) -> Dict[str, float]:
        if not hasattr(self._classifier, "feature_importances_"):
            return {}
        
        importances = self._classifier.feature_importances_
        
        if self._feature_names and len(self._feature_names) == len(importances):
            importance_dict = dict(zip(self._feature_names, importances))
        else:
            importance_dict = {f"feature_{i}": float(imp) for i, imp in enumerate(importances)}
        
        sorted_importance = dict(sorted(
            importance_dict.items(),
            key=lambda x: x[1],
            reverse=True
        )[:top_n])
        
        return sorted_importance

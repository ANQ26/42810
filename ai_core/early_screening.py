from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

try:
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        roc_auc_score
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


class CancerType(Enum):
    LUNG = "lung"
    BREAST = "breast"
    COLORECTAL = "colorectal"
    PROSTATE = "prostate"
    PANCREATIC = "pancreatic"
    OVARIAN = "ovarian"
    GASTRIC = "gastric"
    LIVER = "liver"


class ScreeningResult(Enum):
    NEGATIVE = "negative"
    INDETERMINATE = "indeterminate"
    POSITIVE = "positive"
    HIGH_RISK = "high_risk"


@dataclass
class ScreeningPrediction:
    cancer_type: str
    screening_result: ScreeningResult
    risk_score: float
    probability: float
    confidence: float
    stage_probabilities: Optional[Dict[str, float]] = None
    recommended_actions: List[str] = field(default_factory=list)
    risk_factors: List[Dict[str, Any]] = field(default_factory=list)
    protective_factors: List[Dict[str, Any]] = field(default_factory=list)
    follow_up_timeline_months: Optional[int] = None


@dataclass
class GeneticRiskResult:
    gene: str
    variant: str
    risk_allele_count: int
    relative_risk: float
    absolute_risk: Optional[float] = None
    population_baseline_risk: Optional[float] = None
    classification: str = "unknown"
    clinical_significance: str = ""
    recommendations: List[str] = field(default_factory=list)


CANCER_SCREENING_CONFIGS = {
    "lung": {
        "name": "Lung Cancer",
        "code": "C34",
        "risk_factors": [
            {"name": "age", "weight": 1.0, "threshold": 55},
            {"name": "smoking_current", "weight": 2.0, "threshold": 1},
            {"name": "smoking_pack_years", "weight": 1.5, "threshold": 30},
            {"name": "smoking_quit_years", "weight": -0.5, "threshold": 15},
            {"name": "radon_exposure", "weight": 1.3, "threshold": 1},
            {"name": "occupational_exposure", "weight": 1.2, "threshold": 1},
            {"name": "family_history_lung_cancer", "weight": 1.5, "threshold": 1},
            {"name": "personal_history_cancer", "weight": 1.2, "threshold": 1},
            {"name": "copd", "weight": 1.4, "threshold": 1},
            {"name": "pulmonary_fibrosis", "weight": 1.6, "threshold": 1},
        ],
        "screening_eligibility": {
            "age_min": 50,
            "age_max": 80,
            "smoking_history": "20 pack-years",
            "current_or_quit_15years": True,
        },
        "screening_intervals": {
            "low_risk": 12,
            "moderate_risk": 6,
            "high_risk": 3,
        },
    },
    "breast": {
        "name": "Breast Cancer",
        "code": "C50",
        "risk_factors": [
            {"name": "age", "weight": 1.0, "threshold": 50},
            {"name": "age_at_first_birth", "weight": 0.8, "threshold": 30},
            {"name": "menarche_age", "weight": 0.7, "threshold": 12},
            {"name": "menopause_age", "weight": 0.7, "threshold": 55},
            {"name": "family_history_breast_cancer", "weight": 2.0, "threshold": 1},
            {"name": "brca_mutation", "weight": 5.0, "threshold": 1},
            {"name": "personal_history_breast_disease", "weight": 1.5, "threshold": 1},
            {"name": "hormone_replacement_therapy", "weight": 1.2, "threshold": 1},
            {"name": "obesity_bmi_over_30", "weight": 1.3, "threshold": 1},
            {"name": "alcohol_consumption", "weight": 1.1, "threshold": 1},
            {"name": "density_breast", "weight": 1.4, "threshold": 1},
            {"name": "previous_radiation_chest", "weight": 1.6, "threshold": 1},
        ],
        "screening_eligibility": {
            "age_min": 40,
            "high_risk_earlier": True,
        },
        "screening_intervals": {
            "average_risk": 12,
            "high_risk": 6,
        },
    },
    "colorectal": {
        "name": "Colorectal Cancer",
        "code": "C18",
        "risk_factors": [
            {"name": "age", "weight": 1.0, "threshold": 50},
            {"name": "family_history_colorectal_cancer", "weight": 2.0, "threshold": 1},
            {"name": "personal_history_polyps", "weight": 1.5, "threshold": 1},
            {"name": "ibd", "weight": 1.8, "threshold": 1},
            {"name": "lynch_syndrome", "weight": 4.0, "threshold": 1},
            {"name": "fap", "weight": 5.0, "threshold": 1},
            {"name": "obesity_bmi_over_30", "weight": 1.3, "threshold": 1},
            {"name": "physical_inactivity", "weight": 1.2, "threshold": 1},
            {"name": "diet_red_meat_high", "weight": 1.2, "threshold": 1},
            {"name": "alcohol_consumption", "weight": 1.2, "threshold": 1},
            {"name": "smoking", "weight": 1.3, "threshold": 1},
            {"name": "diabetes", "weight": 1.3, "threshold": 1},
        ],
        "screening_eligibility": {
            "age_min": 45,
            "age_max": 75,
            "high_risk_earlier": True,
        },
        "screening_intervals": {
            "colonoscopy_normal": 120,
            "polyp_removed": 36,
            "high_risk": 12,
        },
    },
    "prostate": {
        "name": "Prostate Cancer",
        "code": "C61",
        "risk_factors": [
            {"name": "age", "weight": 1.5, "threshold": 65},
            {"name": "family_history_prostate_cancer", "weight": 2.0, "threshold": 1},
            {"name": "african_american_ancestry", "weight": 1.5, "threshold": 1},
            {"name": "brca_mutation", "weight": 2.5, "threshold": 1},
            {"name": "obesity_bmi_over_30", "weight": 1.2, "threshold": 1},
            {"name": "smoking", "weight": 1.1, "threshold": 1},
            {"name": "diet_high_fat", "weight": 1.1, "threshold": 1},
            {"name": "vasectomy", "weight": 1.1, "threshold": 1},
            {"name": "inflammation_prostatitis", "weight": 1.2, "threshold": 1},
        ],
        "screening_eligibility": {
            "age_min": 55,
            "age_max": 69,
            "shared_decision_making": True,
        },
        "screening_intervals": {
            "psa_under_2_5": 24,
            "psa_2_5_to_4": 12,
            "psa_over_4": 6,
        },
    },
    "pancreatic": {
        "name": "Pancreatic Cancer",
        "code": "C25",
        "risk_factors": [
            {"name": "age", "weight": 1.0, "threshold": 60},
            {"name": "smoking", "weight": 2.0, "threshold": 1},
            {"name": "family_history_pancreatic_cancer", "weight": 3.0, "threshold": 1},
            {"name": "pancreatitis_chronic", "weight": 2.5, "threshold": 1},
            {"name": "diabetes_longstanding", "weight": 1.5, "threshold": 1},
            {"name": "obesity_bmi_over_30", "weight": 1.2, "threshold": 1},
            {"name": "alcohol_chronic", "weight": 1.3, "threshold": 1},
            {"name": "h_pylori", "weight": 1.2, "threshold": 1},
            {"name": "brca_mutation", "weight": 2.0, "threshold": 1},
            {"name": "lynch_syndrome", "weight": 2.0, "threshold": 1},
            {"name": "peutz_jeghers", "weight": 5.0, "threshold": 1},
        ],
        "screening_eligibility": {
            "high_risk_only": True,
            "familial_risk": True,
            "genetic_syndromes": True,
        },
        "screening_intervals": {
            "high_risk": 12,
        },
    },
    "ovarian": {
        "name": "Ovarian Cancer",
        "code": "C56",
        "risk_factors": [
            {"name": "age", "weight": 1.0, "threshold": 55},
            {"name": "family_history_ovarian_cancer", "weight": 3.0, "threshold": 1},
            {"name": "brca_mutation", "weight": 5.0, "threshold": 1},
            {"name": "lynch_syndrome", "weight": 2.0, "threshold": 1},
            {"name": "nulliparity", "weight": 1.5, "threshold": 1},
            {"name": "early_menarche", "weight": 1.2, "threshold": 12},
            {"name": "late_menopause", "weight": 1.2, "threshold": 55},
            {"name": "hormone_replacement_therapy", "weight": 1.3, "threshold": 1},
            {"name": "obesity_bmi_over_30", "weight": 1.2, "threshold": 1},
            {"name": "endometriosis", "weight": 1.3, "threshold": 1},
            {"name": "pcos", "weight": 1.2, "threshold": 1},
        ],
        "protective_factors": [
            {"name": "oral_contraceptives", "weight": -0.5, "threshold": 5},
            {"name": "tubal_ligation", "weight": -0.5, "threshold": 1},
            {"name": "hysterectomy", "weight": -0.4, "threshold": 1},
            {"name": "breastfeeding", "weight": -0.3, "threshold": 12},
        ],
        "screening_eligibility": {
            "high_risk_only": True,
            "genetic_risk": True,
        },
        "screening_intervals": {
            "high_risk": 6,
        },
    },
}


GENETIC_RISK_GENES = {
    "BRCA1": {
        "name": "BRCA1",
        "full_name": "BRCA1 DNA repair associated",
        "cancer_types": ["breast", "ovarian", "prostate", "pancreatic"],
        "risk_alleles": ["c.68_69delAG", "c.5266dupC", "c.4308C>T"],
        "relative_risk_homozygous": 5.0,
        "relative_risk_heterozygous": 2.5,
        "classification_vus": "variant of uncertain significance",
        "classification_pathogenic": "pathogenic",
        "classification_likely_pathogenic": "likely pathogenic",
        "classification_benign": "benign",
    },
    "BRCA2": {
        "name": "BRCA2",
        "full_name": "BRCA2 DNA repair associated",
        "cancer_types": ["breast", "ovarian", "prostate", "pancreatic", "melanoma"],
        "risk_alleles": ["c.5946delT", "c.6174delT"],
        "relative_risk_homozygous": 4.5,
        "relative_risk_heterozygous": 2.3,
    },
    "MLH1": {
        "name": "MLH1",
        "full_name": "mutL homolog 1",
        "cancer_types": ["colorectal", "endometrial", "gastric", "ovarian"],
        "syndrome": "Lynch Syndrome",
        "relative_risk_homozygous": 3.0,
        "relative_risk_heterozygous": 1.5,
    },
    "MSH2": {
        "name": "MSH2",
        "full_name": "mutS homolog 2",
        "cancer_types": ["colorectal", "endometrial", "gastric", "ovarian"],
        "syndrome": "Lynch Syndrome",
        "relative_risk_homozygous": 3.0,
        "relative_risk_heterozygous": 1.5,
    },
    "APC": {
        "name": "APC",
        "full_name": "APC regulator of WNT signaling pathway",
        "cancer_types": ["colorectal"],
        "syndrome": "Familial Adenomatous Polyposis",
        "relative_risk_homozygous": 10.0,
        "relative_risk_heterozygous": 5.0,
    },
    "MUTYH": {
        "name": "MUTYH",
        "full_name": "MUTYH glycosylase",
        "cancer_types": ["colorectal"],
        "syndrome": "MUTYH-associated polyposis",
        "relative_risk_homozygous": 3.0,
        "relative_risk_heterozygous": 1.2,
    },
    "ATM": {
        "name": "ATM",
        "full_name": "ATM serine/threonine kinase",
        "cancer_types": ["breast", "pancreatic", "prostate"],
        "relative_risk_homozygous": 2.0,
        "relative_risk_heterozygous": 1.2,
    },
    "CHEK2": {
        "name": "CHEK2",
        "full_name": "checkpoint kinase 2",
        "cancer_types": ["breast", "prostate", "colorectal"],
        "relative_risk_homozygous": 2.0,
        "relative_risk_heterozygous": 1.3,
    },
    "PALB2": {
        "name": "PALB2",
        "full_name": "partner and localizer of BRCA2",
        "cancer_types": ["breast", "pancreatic"],
        "relative_risk_homozygous": 3.0,
        "relative_risk_heterozygous": 1.8,
    },
}


class EarlyScreeningModel(BaseModel):
    
    def __init__(
        self,
        config: Optional[ModelConfig] = None,
        cancer_type: CancerType = CancerType.LUNG,
    ):
        if config is None:
            config = ModelConfig(
                model_name=f"EarlyScreening_{cancer_type.value}",
                model_type=ModelType.CLASSIFICATION,
                input_shape=(None, 30),
                num_classes=2,
                description=f"Early detection screening model for {cancer_type.value} cancer",
            )
        
        super().__init__(config)
        
        self._cancer_type = cancer_type
        self._cancer_config = CANCER_SCREENING_CONFIGS.get(cancer_type.value, {})
        self._classifier = None
        self._scaler = None
        self._feature_names: List[str] = []
        self._baseline_risk = 0.02
        
        self._build_model()
    
    def _build_model(self) -> None:
        if not SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn is required for EarlyScreeningModel")
        
        if XGBOOST_AVAILABLE:
            self._classifier = xgb.XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.03,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=10.0,
                random_state=42,
                use_label_encoder=False,
                eval_metric="auc",
            )
        else:
            self._classifier = GradientBoostingClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.03,
                subsample=0.8,
                random_state=42,
            )
        
        self._scaler = StandardScaler()
        
        self._status = ModelStatus.READY
    
    def build(self, **kwargs) -> None:
        self._status = ModelStatus.READY
    
    def set_feature_names(self, feature_names: List[str]) -> None:
        self._feature_names = feature_names
    
    def set_baseline_risk(self, risk: float) -> None:
        self._baseline_risk = risk
    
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
        
        X_scaled = self._scaler.fit_transform(X)
        
        self._classifier.fit(X_scaled, y)
        
        history = {
            "train_samples": X.shape[0],
            "positive_cases": int(y.sum()),
            "negative_cases": int(len(y) - y.sum()),
            "cancer_type": self._cancer_type.value,
            "timestamp": datetime.now().isoformat(),
        }
        
        self._training_history.append(history)
        
        if validation_data is not None:
            X_val, y_val = validation_data
            self._status = ModelStatus.EVALUATING
            self._performance = self.evaluate(X_val, y_val)
            history["validation_metrics"] = {
                "sensitivity": self._performance.sensitivity,
                "specificity": self._performance.specificity,
                "roc_auc": self._performance.auc_roc,
            }
        
        self._status = ModelStatus.READY
        
        return history
    
    def predict(self, X: np.ndarray, **kwargs) -> PredictionResult:
        if self._status not in [ModelStatus.READY, ModelStatus.EVALUATING]:
            raise RuntimeError(f"Model not ready. Current status: {self._status}")
        
        X_scaled = self._scaler.transform(X)
        
        if hasattr(self._classifier, "predict_proba"):
            probabilities = self._classifier.predict_proba(X_scaled)
            if probabilities.shape[1] == 2:
                risk_scores = probabilities[:, 1]
            else:
                risk_scores = probabilities[:, 0]
        else:
            predictions = self._classifier.predict(X_scaled)
            risk_scores = predictions.astype(float)
        
        predictions_list = []
        for sample_idx, risk_score in enumerate(risk_scores):
            screening_result = self._determine_screening_result(risk_score)
            
            predictions_list.append({
                "sample_index": sample_idx,
                "risk_score": float(risk_score),
                "probability": float(risk_score),
                "screening_result": screening_result.value,
                "cancer_type": self._cancer_type.value,
            })
        
        result = PredictionResult(
            prediction_id=f"screen_{datetime.now().timestamp()}",
            model_name=self.config.model_name,
            model_version=self.config.version,
            predictions=predictions_list,
        )
        
        self._last_prediction = result
        return result
    
    def _determine_screening_result(self, risk_score: float) -> ScreeningResult:
        if risk_score >= 0.5:
            return ScreeningResult.HIGH_RISK
        elif risk_score >= 0.3:
            return ScreeningResult.POSITIVE
        elif risk_score >= 0.1:
            return ScreeningResult.INDETERMINATE
        else:
            return ScreeningResult.NEGATIVE
    
    def screen_patient(
        self,
        X: np.ndarray,
        feature_values: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> List[ScreeningPrediction]:
        prediction_result = self.predict(X, **kwargs)
        
        screening_predictions = []
        cancer_config = self._cancer_config
        risk_factors_config = cancer_config.get("risk_factors", [])
        
        for sample_pred in prediction_result.predictions:
            risk_score = sample_pred["risk_score"]
            probability = sample_pred["probability"]
            screening_result = ScreeningResult(sample_pred["screening_result"])
            
            relative_risk = risk_score / self._baseline_risk if self._baseline_risk > 0 else 1.0
            
            contributing = []
            protective = []
            
            if feature_values:
                for factor in risk_factors_config:
                    factor_name = factor["name"]
                    if factor_name in feature_values:
                        value = feature_values[factor_name]
                        threshold = factor["threshold"]
                        weight = factor["weight"]
                        
                        if isinstance(value, (int, float)):
                            if weight > 0 and value > threshold:
                                contributing.append({
                                    "factor": factor_name,
                                    "value": value,
                                    "threshold": threshold,
                                    "weight": weight,
                                })
                            elif weight < 0 and value > threshold:
                                protective.append({
                                    "factor": factor_name,
                                    "value": value,
                                    "threshold": threshold,
                                    "weight": abs(weight),
                                })
            
            recommendations = self._generate_recommendations(
                screening_result, contributing, cancer_config
            )
            
            follow_up = self._determine_follow_up(screening_result, cancer_config)
            
            screening_pred = ScreeningPrediction(
                cancer_type=self._cancer_type.value,
                screening_result=screening_result,
                risk_score=risk_score,
                probability=probability,
                confidence=risk_score if risk_score >= 0.5 else 1 - risk_score,
                recommended_actions=recommendations,
                risk_factors=contributing,
                protective_factors=protective,
                follow_up_timeline_months=follow_up,
            )
            
            screening_predictions.append(screening_pred)
        
        return screening_predictions
    
    def _generate_recommendations(
        self,
        screening_result: ScreeningResult,
        risk_factors: List[Dict[str, Any]],
        cancer_config: Dict[str, Any],
    ) -> List[str]:
        recommendations = []
        
        cancer_name = cancer_config.get("name", "cancer")
        
        if screening_result == ScreeningResult.NEGATIVE:
            recommendations.append(
                f"Screening negative for {cancer_name}. Continue routine surveillance per guidelines."
            )
        elif screening_result == ScreeningResult.INDETERMINATE:
            recommendations.append(
                f"Indeterminate finding. Consider additional testing and clinical correlation."
            )
            recommendations.append(
                "Schedule follow-up imaging or testing in 3-6 months."
            )
        elif screening_result == ScreeningResult.POSITIVE:
            recommendations.append(
                f"Positive screening finding. Recommend urgent clinical evaluation."
            )
            recommendations.append(
                "Consider diagnostic imaging (CT, MRI, or ultrasound as appropriate)."
            )
            recommendations.append(
                "Biopsy may be indicated for histological confirmation."
            )
        elif screening_result == ScreeningResult.HIGH_RISK:
            recommendations.append(
                f"HIGH RISK finding. IMMEDIATE clinical evaluation required."
            )
            recommendations.append(
                "Urgent referral to oncology or surgical specialist recommended."
            )
            recommendations.append(
                "Consider expedited diagnostic workup including biopsy."
            )
        
        if risk_factors:
            modifiable = [f for f in risk_factors if f.get("weight", 0) > 0]
            if modifiable:
                factor_names = [f["factor"] for f in modifiable[:3]]
                recommendations.append(
                    f"Address modifiable risk factors: {', '.join(factor_names)}."
                )
        
        return recommendations
    
    def _determine_follow_up(
        self,
        screening_result: ScreeningResult,
        cancer_config: Dict[str, Any],
    ) -> Optional[int]:
        intervals = cancer_config.get("screening_intervals", {})
        
        if screening_result == ScreeningResult.NEGATIVE:
            return intervals.get("low_risk", intervals.get("average_risk", 12))
        elif screening_result == ScreeningResult.INDETERMINATE:
            return intervals.get("moderate_risk", 6)
        elif screening_result == ScreeningResult.POSITIVE:
            return intervals.get("high_risk", 3)
        elif screening_result == ScreeningResult.HIGH_RISK:
            return 1
        
        return None
    
    def evaluate(
        self,
        X: np.ndarray,
        y: np.ndarray,
        **kwargs,
    ) -> ModelPerformance:
        if self._status == ModelStatus.NOT_INITIALIZED:
            raise RuntimeError("Model not initialized")
        
        self._status = ModelStatus.EVALUATING
        
        X_scaled = self._scaler.transform(X)
        
        if hasattr(self._classifier, "predict_proba"):
            y_proba = self._classifier.predict_proba(X_scaled)
            if y_proba.shape[1] == 2:
                y_score = y_proba[:, 1]
            else:
                y_score = y_proba[:, 0]
            y_pred = (y_score >= 0.5).astype(int)
        else:
            y_pred = self._classifier.predict(X_scaled)
            y_score = y_pred.astype(float)
        
        performance = ModelPerformance()
        
        try:
            performance.accuracy = float(accuracy_score(y, y_pred))
        except Exception:
            pass
        
        try:
            performance.precision = float(precision_score(y, y_pred, pos_label=1, zero_division=0))
        except Exception:
            pass
        
        try:
            performance.sensitivity = float(recall_score(y, y_pred, pos_label=1, zero_division=0))
            performance.recall = performance.sensitivity
        except Exception:
            pass
        
        try:
            performance.specificity = float(recall_score(y, y_pred, pos_label=0, zero_division=0))
        except Exception:
            pass
        
        try:
            performance.f1_score = float(f1_score(y, y_pred, pos_label=1, zero_division=0))
        except Exception:
            pass
        
        try:
            performance.auc_roc = float(roc_auc_score(y, y_score))
        except Exception:
            pass
        
        self._performance = performance
        self._status = ModelStatus.READY
        
        return performance
    
    def get_feature_importance(self, top_n: int = 20) -> Dict[str, float]:
        if hasattr(self._classifier, "feature_importances_"):
            importances = self._classifier.feature_importances_
        elif hasattr(self._classifier, "coef_"):
            importances = np.abs(self._classifier.coef_[0])
        else:
            return {}
        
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
            "cancer_type": self._cancer_type.value,
            "cancer_config": self._cancer_config,
            "baseline_risk": self._baseline_risk,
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
        self._cancer_type = CancerType(save_data["cancer_type"])
        self._cancer_config = save_data.get("cancer_config", {})
        self._baseline_risk = save_data.get("baseline_risk", 0.02)
        self.config = save_data["config"]
        self._performance = save_data.get("performance")
        self._training_history = save_data.get("training_history", [])
        
        self._status = ModelStatus.READY


class CancerDetector(EarlyScreeningModel):
    
    def __init__(self, cancer_type: CancerType = CancerType.LUNG):
        super().__init__(cancer_type=cancer_type)
        self.config.model_name = f"CancerDetector_{cancer_type.value}"
    
    def detect_from_image(
        self,
        image: np.ndarray,
        **kwargs,
    ) -> Dict[str, Any]:
        return {
            "status": "image_analysis_pending",
            "message": "Image-based cancer detection requires imaging model",
            "cancer_type": self._cancer_type.value,
            "recommendations": ["Integrate with imaging models for full functionality"],
        }


class GeneticRiskAssessor(BaseModel):
    
    def __init__(self, config: Optional[ModelConfig] = None):
        if config is None:
            config = ModelConfig(
                model_name="GeneticRiskAssessor",
                model_type=ModelType.CLASSIFICATION,
                input_shape=(None, 10),
                num_classes=2,
                description="Genetic risk assessment for hereditary cancer syndromes",
            )
        
        super().__init__(config)
        self._gene_configs = GENETIC_RISK_GENES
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
                "message": "Genetic risk assessment requires variant data",
            })
        
        result = PredictionResult(
            prediction_id=f"genetic_{datetime.now().timestamp()}",
            model_name=self.config.model_name,
            model_version=self.config.version,
            predictions=predictions_list,
        )
        
        self._last_prediction = result
        return result
    
    def assess_risk(
        self,
        gene: str,
        variant: str,
        allele_count: int,
        family_history: bool = False,
        personal_history: bool = False,
        additional_factors: Optional[Dict[str, Any]] = None,
    ) -> GeneticRiskResult:
        gene_config = self._gene_configs.get(gene.upper(), {})
        
        if not gene_config:
            return GeneticRiskResult(
                gene=gene,
                variant=variant,
                risk_allele_count=allele_count,
                relative_risk=1.0,
                classification="unknown_gene",
                clinical_significance="Gene not in reference database",
                recommendations=["Consult genetic counselor for interpretation"],
            )
        
        if allele_count == 0:
            relative_risk = 1.0
            classification = "wild_type"
        elif allele_count == 1:
            relative_risk = gene_config.get("relative_risk_heterozygous", 1.5)
            classification = "heterozygous"
        else:
            relative_risk = gene_config.get("relative_risk_homozygous", 3.0)
            classification = "homozygous"
        
        if family_history:
            relative_risk *= 1.5
        if personal_history:
            relative_risk *= 2.0
        
        is_pathogenic = self._classify_variant(gene, variant)
        
        if is_pathogenic:
            clinical_significance = "Pathogenic variant"
            relative_risk *= 1.5
        elif is_pathogenic is None:
            clinical_significance = "Variant of uncertain significance (VUS)"
        else:
            clinical_significance = "Likely benign variant"
            relative_risk = max(1.0, relative_risk / 1.5)
        
        recommendations = self._generate_genetic_recommendations(
            gene, classification, relative_risk, is_pathogenic, gene_config
        )
        
        return GeneticRiskResult(
            gene=gene,
            variant=variant,
            risk_allele_count=allele_count,
            relative_risk=relative_risk,
            classification=classification,
            clinical_significance=clinical_significance,
            recommendations=recommendations,
        )
    
    def _classify_variant(self, gene: str, variant: str) -> Optional[bool]:
        gene_config = self._gene_configs.get(gene.upper(), {})
        risk_alleles = gene_config.get("risk_alleles", [])
        
        for known_variant in risk_alleles:
            if known_variant in variant or variant in known_variant:
                return True
        
        pathogenic_patterns = ["del", "dup", "ins", "fs", "*", "X", "nonsense", "frameshift"]
        benign_patterns = ["synonymous", "silent"]
        
        variant_lower = variant.lower()
        
        for pattern in pathogenic_patterns:
            if pattern in variant_lower:
                return True
        
        for pattern in benign_patterns:
            if pattern in variant_lower:
                return False
        
        return None
    
    def _generate_genetic_recommendations(
        self,
        gene: str,
        classification: str,
        relative_risk: float,
        is_pathogenic: Optional[bool],
        gene_config: Dict[str, Any],
    ) -> List[str]:
        recommendations = []
        
        gene_name = gene_config.get("full_name", gene)
        cancer_types = gene_config.get("cancer_types", [])
        
        if classification == "wild_type":
            recommendations.append(
                f"No pathogenic variant detected in {gene_name}."
            )
            recommendations.append(
                "Population-level risk applies. Continue routine age-appropriate screening."
            )
        elif classification in ["heterozygous", "homozygous"]:
            if is_pathogenic:
                recommendations.append(
                    f"Pathogenic variant identified in {gene_name}."
                )
                recommendations.append(
                    f"Estimated relative risk: {relative_risk:.1f}x compared to general population."
                )
                
                if cancer_types:
                    recommendations.append(
                        f"Increased risk for: {', '.join(cancer_types)}."
                    )
                
                recommendations.append(
                    "Referral to genetic counselor and clinical geneticist recommended."
                )
                recommendations.append(
                    "Consider enhanced surveillance protocols and risk-reduction strategies."
                )
                recommendations.append(
                    "Cascade testing of at-risk family members should be discussed."
                )
            
            elif is_pathogenic is None:
                recommendations.append(
                    f"Variant of uncertain significance (VUS) identified in {gene_name}."
                )
                recommendations.append(
                    "Clinical significance is currently unknown."
                )
                recommendations.append(
                    "Consider variant reclassification in future as more data becomes available."
                )
                recommendations.append(
                    "Manage based on personal/family history, not this variant alone."
                )
            
            else:
                recommendations.append(
                    f"Likely benign variant identified in {gene_name}."
                )
                recommendations.append(
                    "This variant is unlikely to increase cancer risk significantly."
                )
                recommendations.append(
                    "Continue routine screening based on personal/family history."
                )
        
        if "syndrome" in gene_config:
            recommendations.append(
                f"Associated syndrome: {gene_config['syndrome']}."
            )
        
        return recommendations
    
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

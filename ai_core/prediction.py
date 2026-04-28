from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

try:
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, RandomForestRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        roc_auc_score, brier_score_loss, mean_squared_error
    )
    from sklearn.calibration import CalibratedClassifierCV
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    from lifelines import CoxPHFitter, KaplanMeierFitter
    from lifelines.utils import concordance_index
    LIFELINES_AVAILABLE = True
except ImportError:
    LIFELINES_AVAILABLE = False

from .base_model import (
    BaseModel, ModelConfig, ModelType, ModelStatus,
    PredictionResult, ModelPerformance
)


class RiskLevel(Enum):
    VERY_LOW = "very_low"
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    VERY_HIGH = "very_high"
    CRITICAL = "critical"


@dataclass
class RiskPrediction:
    disease_name: str
    disease_code: str
    risk_score: float
    risk_percentage: float
    risk_level: RiskLevel
    time_horizon_months: int
    probability: float
    confidence_interval: Optional[Tuple[float, float]] = None
    contributing_factors: List[Dict[str, Any]] = field(default_factory=list)
    protective_factors: List[Dict[str, Any]] = field(default_factory=list)
    risk_modification_strategies: List[str] = field(default_factory=list)
    baseline_risk: Optional[float] = None
    relative_risk: Optional[float] = None


CHRONIC_CONDITIONS = {
    "type_2_diabetes": {
        "name": "Type 2 Diabetes Mellitus",
        "code": "E11",
        "code_system": "ICD-10",
        "prediction_horizons": [12, 24, 36, 60],
        "risk_factors": [
            {"name": "age", "weight": 1.0, "threshold": 45, "direction": "positive"},
            {"name": "bmi", "weight": 1.2, "threshold": 30, "direction": "positive"},
            {"name": "waist_circumference", "weight": 0.8, "threshold": 88, "direction": "positive"},
            {"name": "family_history_diabetes", "weight": 1.5, "threshold": 1, "direction": "positive"},
            {"name": "hypertension", "weight": 1.3, "threshold": 1, "direction": "positive"},
            {"name": "dyslipidemia", "weight": 1.1, "threshold": 1, "direction": "positive"},
            {"name": "gestational_diabetes", "weight": 1.8, "threshold": 1, "direction": "positive"},
            {"name": "physical_activity", "weight": -0.8, "threshold": 150, "direction": "negative"},
            {"name": "hba1c", "weight": 2.0, "threshold": 5.7, "direction": "positive"},
            {"name": "fasting_glucose", "weight": 1.8, "threshold": 100, "direction": "positive"},
        ],
        "modifiable_factors": ["bmi", "waist_circumference", "hypertension", "dyslipidemia", "physical_activity", "hba1c", "fasting_glucose"],
    },
    "cardiovascular_disease": {
        "name": "Cardiovascular Disease",
        "code": "I25",
        "code_system": "ICD-10",
        "prediction_horizons": [12, 24, 36, 60, 120],
        "risk_factors": [
            {"name": "age", "weight": 1.2, "threshold": 55, "direction": "positive"},
            {"name": "gender_male", "weight": 1.3, "threshold": 1, "direction": "positive"},
            {"name": "smoking_current", "weight": 1.5, "threshold": 1, "direction": "positive"},
            {"name": "smoking_pack_years", "weight": 0.8, "threshold": 20, "direction": "positive"},
            {"name": "systolic_bp", "weight": 1.4, "threshold": 140, "direction": "positive"},
            {"name": "total_cholesterol", "weight": 1.0, "threshold": 200, "direction": "positive"},
            {"name": "hdl_cholesterol", "weight": -1.0, "threshold": 40, "direction": "negative"},
            {"name": "family_history_premature_chd", "weight": 1.5, "threshold": 1, "direction": "positive"},
            {"name": "diabetes", "weight": 1.8, "threshold": 1, "direction": "positive"},
            {"name": "bmi", "weight": 0.8, "threshold": 30, "direction": "positive"},
        ],
        "modifiable_factors": ["smoking_current", "smoking_pack_years", "systolic_bp", "total_cholesterol", "hdl_cholesterol", "diabetes", "bmi"],
    },
    "chronic_kidney_disease": {
        "name": "Chronic Kidney Disease",
        "code": "N18",
        "code_system": "ICD-10",
        "prediction_horizons": [12, 24, 36, 60],
        "risk_factors": [
            {"name": "diabetes", "weight": 2.0, "threshold": 1, "direction": "positive"},
            {"name": "hypertension", "weight": 1.8, "threshold": 1, "direction": "positive"},
            {"name": "age", "weight": 1.0, "threshold": 60, "direction": "positive"},
            {"name": "family_history_ckd", "weight": 1.5, "threshold": 1, "direction": "positive"},
            {"name": "creatinine", "weight": 2.5, "threshold": 1.2, "direction": "positive"},
            {"name": "egfr", "weight": -2.0, "threshold": 60, "direction": "negative"},
            {"name": "proteinuria", "weight": 1.8, "threshold": 1, "direction": "positive"},
            {"name": "cardiovascular_disease", "weight": 1.3, "threshold": 1, "direction": "positive"},
            {"name": "smoking", "weight": 1.2, "threshold": 1, "direction": "positive"},
            {"name": "obesity", "weight": 1.1, "threshold": 1, "direction": "positive"},
        ],
        "modifiable_factors": ["hypertension", "creatinine", "egfr", "proteinuria", "cardiovascular_disease", "smoking", "obesity"],
    },
    "dementia": {
        "name": "Dementia/Alzheimer's Disease",
        "code": "G30",
        "code_system": "ICD-10",
        "prediction_horizons": [24, 36, 60, 120],
        "risk_factors": [
            {"name": "age", "weight": 2.0, "threshold": 70, "direction": "positive"},
            {"name": "apoe_e4", "weight": 2.5, "threshold": 1, "direction": "positive"},
            {"name": "family_history_dementia", "weight": 1.8, "threshold": 1, "direction": "positive"},
            {"name": "education_years", "weight": -0.8, "threshold": 12, "direction": "negative"},
            {"name": "hypertension", "weight": 1.3, "threshold": 1, "direction": "positive"},
            {"name": "diabetes", "weight": 1.2, "threshold": 1, "direction": "positive"},
            {"name": "smoking", "weight": 1.4, "threshold": 1, "direction": "positive"},
            {"name": "physical_activity", "weight": -1.0, "threshold": 150, "direction": "negative"},
            {"name": "cognitive_impairment_mci", "weight": 3.0, "threshold": 1, "direction": "positive"},
            {"name": "depression", "weight": 1.3, "threshold": 1, "direction": "positive"},
        ],
        "modifiable_factors": ["hypertension", "diabetes", "smoking", "physical_activity", "depression"],
    },
    "osteoporosis": {
        "name": "Osteoporosis",
        "code": "M81",
        "code_system": "ICD-10",
        "prediction_horizons": [24, 36, 60],
        "risk_factors": [
            {"name": "age", "weight": 1.5, "threshold": 65, "direction": "positive"},
            {"name": "gender_female", "weight": 1.8, "threshold": 1, "direction": "positive"},
            {"name": "menopause_age", "weight": 1.2, "threshold": 45, "direction": "positive"},
            {"name": "family_history_osteoporosis", "weight": 1.5, "threshold": 1, "direction": "positive"},
            {"name": "bmd_t_score", "weight": 2.0, "threshold": -1.0, "direction": "negative"},
            {"name": "fracture_history", "weight": 1.8, "threshold": 1, "direction": "positive"},
            {"name": "low_body_weight", "weight": 1.3, "threshold": 1, "direction": "positive"},
            {"name": "smoking", "weight": 1.2, "threshold": 1, "direction": "positive"},
            {"name": "alcohol_excess", "weight": 1.1, "threshold": 1, "direction": "positive"},
            {"name": "calcium_intake_low", "weight": 1.0, "threshold": 1, "direction": "positive"},
        ],
        "modifiable_factors": ["bmd_t_score", "fracture_history", "low_body_weight", "smoking", "alcohol_excess", "calcium_intake_low"],
    },
}


def calculate_risk_level(risk_percentage: float) -> RiskLevel:
    if risk_percentage < 5:
        return RiskLevel.VERY_LOW
    elif risk_percentage < 10:
        return RiskLevel.LOW
    elif risk_percentage < 20:
        return RiskLevel.MODERATE
    elif risk_percentage < 30:
        return RiskLevel.HIGH
    elif risk_percentage < 50:
        return RiskLevel.VERY_HIGH
    else:
        return RiskLevel.CRITICAL


class ChronicDiseasePredictor(BaseModel):
    
    def __init__(self, config: Optional[ModelConfig] = None, condition: str = "cardiovascular_disease"):
        if config is None:
            config = ModelConfig(
                model_name=f"ChronicDiseasePredictor_{condition}",
                model_type=ModelType.CLASSIFICATION,
                input_shape=(None, 30),
                num_classes=2,
                description=f"Risk prediction model for {condition}",
            )
        
        super().__init__(config)
        
        self._condition = condition
        self._condition_info = CHRONIC_CONDITIONS.get(condition, {})
        self._classifier = None
        self._survival_model = None
        self._scaler = None
        self._feature_names: List[str] = []
        self._time_horizon = 60
        
        self._build_model()
    
    def _build_model(self) -> None:
        if not SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn is required for ChronicDiseasePredictor")
        
        if XGBOOST_AVAILABLE:
            self._classifier = xgb.XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                use_label_encoder=False,
                eval_metric="logloss",
            )
        else:
            self._classifier = GradientBoostingClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.05,
                random_state=42,
            )
        
        self._scaler = StandardScaler()
        
        self._status = ModelStatus.READY
    
    def build(self, **kwargs) -> None:
        model_type = kwargs.get("model_type", "gradient_boosting")
        use_survival = kwargs.get("use_survival_analysis", False)
        
        if use_survival and LIFELINES_AVAILABLE:
            self._survival_model = CoxPHFitter()
        elif model_type == "random_forest":
            self._classifier = RandomForestClassifier(
                n_estimators=300,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            )
        elif model_type == "calibrated":
            base = GradientBoostingClassifier(
                n_estimators=200,
                max_depth=6,
                random_state=42,
            )
            self._classifier = CalibratedClassifierCV(base, method="isotonic", cv=5)
        
        self._status = ModelStatus.READY
    
    def set_time_horizon(self, months: int) -> None:
        self._time_horizon = months
    
    def set_feature_names(self, feature_names: List[str]) -> None:
        self._feature_names = feature_names
    
    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        validation_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        time_to_event: Optional[np.ndarray] = None,
        event_occurred: Optional[np.ndarray] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        if self._status == ModelStatus.NOT_INITIALIZED:
            self.build()
        
        self._status = ModelStatus.TRAINING
        
        X_scaled = self._scaler.fit_transform(X)
        
        if self._survival_model is not None and time_to_event is not None and event_occurred is not None:
            df = pd.DataFrame(X_scaled, columns=[f"f_{i}" for i in range(X.shape[1])])
            df["duration"] = time_to_event
            df["event"] = event_occurred
            self._survival_model.fit(df, duration_col="duration", event_col="event")
        else:
            self._classifier.fit(X_scaled, y)
        
        history = {
            "train_samples": X.shape[0],
            "features": X.shape[1],
            "time_horizon_months": self._time_horizon,
            "condition": self._condition,
            "timestamp": datetime.now().isoformat(),
        }
        
        self._training_history.append(history)
        
        if validation_data is not None:
            X_val, y_val = validation_data
            self._status = ModelStatus.EVALUATING
            self._performance = self.evaluate(X_val, y_val)
            history["validation_metrics"] = {
                "accuracy": self._performance.accuracy,
                "roc_auc": self._performance.auc_roc,
                "f1_score": self._performance.f1_score,
            }
        
        self._status = ModelStatus.READY
        
        return history
    
    def predict(self, X: np.ndarray, **kwargs) -> PredictionResult:
        if self._status not in [ModelStatus.READY, ModelStatus.EVALUATING]:
            raise RuntimeError(f"Model not ready. Current status: {self._status}")
        
        X_scaled = self._scaler.transform(X)
        time_horizon = kwargs.get("time_horizon", self._time_horizon)
        
        if self._survival_model is not None:
            df = pd.DataFrame(X_scaled, columns=[f"f_{i}" for i in range(X.shape[1])])
            survival_functions = self._survival_model.predict_survival_function(df)
            
            predictions_list = []
            for sample_idx in range(X.shape[0]):
                sf = survival_functions.iloc[:, sample_idx]
                time_in_years = time_horizon / 12
                
                closest_time = min(sf.index, key=lambda t: abs(t - time_in_years))
                survival_prob = sf.loc[closest_time]
                risk_prob = 1 - survival_prob
                
                predictions_list.append({
                    "sample_index": sample_idx,
                    "risk_score": float(risk_prob),
                    "risk_percentage": float(risk_prob * 100),
                    "time_horizon_months": time_horizon,
                    "survival_probability": float(survival_prob),
                })
        else:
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
                predictions_list.append({
                    "sample_index": sample_idx,
                    "risk_score": float(risk_score),
                    "risk_percentage": float(risk_score * 100),
                    "time_horizon_months": time_horizon,
                })
        
        result = PredictionResult(
            prediction_id=f"risk_pred_{datetime.now().timestamp()}",
            model_name=self.config.model_name,
            model_version=self.config.version,
            predictions=predictions_list,
        )
        
        self._last_prediction = result
        return result
    
    def predict_risk(
        self,
        X: np.ndarray,
        feature_values: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> List[RiskPrediction]:
        prediction_result = self.predict(X, **kwargs)
        
        risk_predictions = []
        condition_info = self._condition_info
        risk_factors = condition_info.get("risk_factors", [])
        modifiable = condition_info.get("modifiable_factors", [])
        
        for sample_pred in prediction_result.predictions:
            risk_score = sample_pred["risk_score"]
            risk_percentage = sample_pred["risk_percentage"]
            time_horizon = sample_pred.get("time_horizon_months", self._time_horizon)
            
            risk_level = calculate_risk_level(risk_percentage)
            
            contributing = []
            protective = []
            
            if feature_values:
                for factor in risk_factors:
                    factor_name = factor["name"]
                    if factor_name in feature_values:
                        value = feature_values[factor_name]
                        threshold = factor["threshold"]
                        direction = factor["direction"]
                        weight = factor["weight"]
                        
                        if direction == "positive":
                            if isinstance(value, (int, float)) and value > threshold:
                                contribution = (value - threshold) / threshold * weight
                                contributing.append({
                                    "factor": factor_name,
                                    "value": value,
                                    "threshold": threshold,
                                    "contribution": float(contribution),
                                    "modifiable": factor_name in modifiable,
                                })
                        else:
                            if isinstance(value, (int, float)) and value < threshold:
                                contribution = (threshold - value) / threshold * abs(weight)
                                contributing.append({
                                    "factor": factor_name,
                                    "value": value,
                                    "threshold": threshold,
                                    "contribution": float(contribution),
                                    "modifiable": factor_name in modifiable,
                                })
                            elif isinstance(value, (int, float)) and value >= threshold:
                                protection = (value - threshold) / threshold * abs(weight)
                                protective.append({
                                    "factor": factor_name,
                                    "value": value,
                                    "threshold": threshold,
                                    "protection": float(protection),
                                })
            
            strategies = self._generate_risk_modification_strategies(contributing, risk_level)
            
            risk_pred = RiskPrediction(
                disease_name=condition_info.get("name", self._condition),
                disease_code=condition_info.get("code", ""),
                risk_score=risk_score,
                risk_percentage=risk_percentage,
                risk_level=risk_level,
                time_horizon_months=time_horizon,
                probability=risk_score,
                contributing_factors=contributing,
                protective_factors=protective,
                risk_modification_strategies=strategies,
            )
            
            risk_predictions.append(risk_pred)
        
        return risk_predictions
    
    def _generate_risk_modification_strategies(
        self,
        contributing_factors: List[Dict[str, Any]],
        risk_level: RiskLevel,
    ) -> List[str]:
        strategies = []
        
        modifiable_factors = [f for f in contributing_factors if f.get("modifiable", False)]
        
        for factor in modifiable_factors:
            factor_name = factor["factor"]
            value = factor["value"]
            threshold = factor["threshold"]
            
            if factor_name == "bmi" and value > threshold:
                strategies.append(
                    f"Weight management: Target BMI reduction to <{threshold}. "
                    "Consider dietary modifications and increased physical activity."
                )
            elif factor_name in ["systolic_bp", "hypertension"] and value > threshold:
                strategies.append(
                    f"Blood pressure control: Current {value} mmHg exceeds target {threshold} mmHg. "
                    "Consider lifestyle modifications and review medication adherence."
                )
            elif factor_name in ["smoking", "smoking_current"]:
                strategies.append(
                    "Smoking cessation: Strongly recommended. Refer to smoking cessation program."
                )
            elif factor_name == "hba1c" and value > threshold:
                strategies.append(
                    f"Glycemic control: HbA1c {value}% above target {threshold}%. "
                    "Optimize diabetes management."
                )
            elif factor_name == "physical_activity" and value < threshold:
                strategies.append(
                    f"Increase physical activity: Current {value} min/week below target {threshold} min/week. "
                    "Aim for 150 minutes of moderate-intensity exercise weekly."
                )
        
        if risk_level in [RiskLevel.HIGH, RiskLevel.VERY_HIGH, RiskLevel.CRITICAL]:
            strategies.append(
                "High risk identified: Recommend more frequent monitoring and specialist consultation."
            )
        
        if not strategies:
            strategies.append(
                "Continue current health maintenance. Regular screening recommended."
            )
        
        return strategies
    
    def predict_survival_curve(
        self,
        X: np.ndarray,
        time_points: Optional[List[int]] = None,
    ) -> List[Dict[str, Any]]:
        if self._survival_model is None:
            raise RuntimeError("Survival model not trained. Train with time_to_event and event_occurred data.")
        
        X_scaled = self._scaler.transform(X)
        df = pd.DataFrame(X_scaled, columns=[f"f_{i}" for i in range(X.shape[1])])
        
        if time_points is None:
            time_points = [12, 24, 36, 48, 60, 72, 84, 96, 108, 120]
        
        survival_functions = self._survival_model.predict_survival_function(df)
        
        results = []
        for sample_idx in range(X.shape[0]):
            sf = survival_functions.iloc[:, sample_idx]
            
            curve_points = []
            for months in time_points:
                years = months / 12
                if years <= sf.index.max():
                    closest_time = min(sf.index, key=lambda t: abs(t - years))
                    survival_prob = sf.loc[closest_time]
                else:
                    survival_prob = sf.iloc[-1] if len(sf) > 0 else 1.0
                
                curve_points.append({
                    "time_months": months,
                    "time_years": years,
                    "survival_probability": float(survival_prob),
                    "risk_probability": float(1 - survival_prob),
                })
            
            results.append({
                "sample_index": sample_idx,
                "survival_curve": curve_points,
            })
        
        return results
    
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
            performance.recall = float(recall_score(y, y_pred, pos_label=1, zero_division=0))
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
        
        try:
            performance.sensitivity = float(recall_score(y, y_pred, pos_label=1, zero_division=0))
        except Exception:
            pass
        
        try:
            performance.specificity = float(recall_score(y, y_pred, pos_label=0, zero_division=0))
        except Exception:
            pass
        
        try:
            cm = confusion_matrix(y, y_pred)
            performance.confusion_matrix = cm.tolist()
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
            "survival_model": self._survival_model,
            "scaler": self._scaler,
            "feature_names": self._feature_names,
            "condition": self._condition,
            "condition_info": self._condition_info,
            "time_horizon": self._time_horizon,
            "config": self.config,
            "performance": self._performance,
            "training_history": self._training_history,
        }
        
        joblib.dump(save_data, path)
    
    def load(self, path: str) -> None:
        import joblib
        
        save_data = joblib.load(path)
        
        self._classifier = save_data["classifier"]
        self._survival_model = save_data.get("survival_model")
        self._scaler = save_data["scaler"]
        self._feature_names = save_data["feature_names"]
        self._condition = save_data["condition"]
        self._condition_info = save_data.get("condition_info", {})
        self._time_horizon = save_data["time_horizon"]
        self.config = save_data["config"]
        self._performance = save_data.get("performance")
        self._training_history = save_data.get("training_history", [])
        
        self._status = ModelStatus.READY

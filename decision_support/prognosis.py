from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union
from uuid import uuid4

import numpy as np

try:
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        roc_auc_score, mean_squared_error
    )
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    from lifelines import CoxPHFitter, KaplanMeierFitter
    from lifelines.utils import concordance_index
    from lifelines.statistics import logrank_test
    LIFELINES_AVAILABLE = True
except ImportError:
    LIFELINES_AVAILABLE = False


class OutcomeType(Enum):
    MORTALITY = "mortality"
    READMISSION = "readmission"
    DISEASE_PROGRESSION = "disease_progression"
    COMPLICATION = "complication"
    RESPONSE_TO_TREATMENT = "response_to_treatment"
    FUNCTIONAL_DECLINE = "functional_decline"


class RiskCategory(Enum):
    LOW = "low"
    INTERMEDIATE = "intermediate"
    HIGH = "high"
    VERY_HIGH = "very_high"


@dataclass
class PrognosisFactor:
    factor_name: str
    factor_value: Any
    contribution_score: float
    is_protective: bool
    clinical_significance: str = ""
    reference_range: Optional[str] = None


@dataclass
class PrognosisResult:
    prognosis_id: str = field(default_factory=lambda: str(uuid4()))
    patient_id: str = ""
    outcome_type: OutcomeType = OutcomeType.MORTALITY
    
    risk_score: float = 0.0
    risk_percentage: float = 0.0
    risk_category: RiskCategory = RiskCategory.LOW
    
    time_horizon_months: int = 12
    
    probability: float = 0.0
    confidence_interval: Optional[Tuple[float, float]] = None
    
    prognostic_factors: List[PrognosisFactor] = field(default_factory=list)
    
    survival_probability: Optional[float] = None
    
    survival_curve: List[Dict[str, Any]] = field(default_factory=list)
    
    recommendations: List[str] = field(default_factory=list)
    monitoring_plan: List[str] = field(default_factory=list)
    
    created_at: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SurvivalPrediction:
    prediction_id: str = field(default_factory=lambda: str(uuid4()))
    patient_id: str = ""
    
    time_points: List[int] = field(default_factory=list)
    survival_probabilities: List[float] = field(default_factory=list)
    hazard_ratios: List[float] = field(default_factory=list)
    
    median_survival_time: Optional[float] = None
    median_survival_time_unit: str = "months"
    
    survival_at_1_year: Optional[float] = None
    survival_at_3_years: Optional[float] = None
    survival_at_5_years: Optional[float] = None
    
    hazard_ratio: Optional[float] = None
    hazard_ratio_ci: Optional[Tuple[float, float]] = None
    
    prognostic_index: Optional[float] = None
    
    created_at: datetime = field(default_factory=datetime.now)


@dataclass
class OutcomePrediction:
    prediction_id: str = field(default_factory=lambda: str(uuid4()))
    patient_id: str = ""
    outcome_type: OutcomeType = OutcomeType.READMISSION
    
    probability: float = 0.0
    probability_ci: Optional[Tuple[float, float]] = None
    
    risk_factors: List[Dict[str, Any]] = field(default_factory=list)
    protective_factors: List[Dict[str, Any]] = field(default_factory=list)
    
    predicted_time_to_event: Optional[float] = None
    time_unit: str = "days"
    
    recommendations: List[str] = field(default_factory=list)
    intervention_strategies: List[str] = field(default_factory=list)
    
    created_at: datetime = field(default_factory=datetime.now)


class PrognosisEvaluator:
    
    def __init__(self):
        self._prognostic_models: Dict[OutcomeType, Any] = {}
        self._scalers: Dict[OutcomeType, StandardScaler] = {}
        self._cox_models: Dict[OutcomeType, Any] = {}
        self._prognostic_factor_weights: Dict[OutcomeType, List[Dict[str, Any]]] = {}
        
        self._initialize_prognostic_factors()
    
    def _initialize_prognostic_factors(self) -> None:
        self._prognostic_factor_weights = {
            OutcomeType.MORTALITY: [
                {"name": "age", "weight": 1.5, "threshold": 75, "direction": "positive"},
                {"name": "comorbidity_count", "weight": 1.2, "threshold": 3, "direction": "positive"},
                {"name": "functional_status", "weight": -1.3, "threshold": 3, "direction": "negative"},
                {"name": "albumin", "weight": -1.0, "threshold": 3.5, "direction": "negative"},
                {"name": "creatinine", "weight": 1.1, "threshold": 2.0, "direction": "positive"},
                {"name": "hemoglobin", "weight": -0.9, "threshold": 10.0, "direction": "negative"},
                {"name": "cancer_stage", "weight": 2.0, "threshold": 3, "direction": "positive"},
                {"name": "cardiac_function", "weight": 1.5, "threshold": 40, "direction": "negative"},
            ],
            OutcomeType.READMISSION: [
                {"name": "age", "weight": 1.0, "threshold": 65, "direction": "positive"},
                {"name": "previous_readmissions", "weight": 1.8, "threshold": 1, "direction": "positive"},
                {"name": "comorbidity_count", "weight": 1.3, "threshold": 3, "direction": "positive"},
                {"name": "length_of_stay", "weight": 1.2, "threshold": 5, "direction": "positive"},
                {"name": "discharge_destination", "weight": 1.5, "threshold": "nursing_home", "direction": "positive"},
                {"name": "medication_count", "weight": 1.0, "threshold": 10, "direction": "positive"},
                {"name": "social_support", "weight": -1.2, "threshold": 1, "direction": "negative"},
            ],
            OutcomeType.DISEASE_PROGRESSION: [
                {"name": "age", "weight": 1.0, "threshold": 60, "direction": "positive"},
                {"name": "disease_stage", "weight": 2.0, "threshold": 3, "direction": "positive"},
                {"name": "biomarker_level", "weight": 1.5, "threshold": 100, "direction": "positive"},
                {"name": "treatment_response", "weight": -1.8, "threshold": 1, "direction": "negative"},
                {"name": "comorbidities", "weight": 1.2, "threshold": 2, "direction": "positive"},
                {"name": "genetic_risk", "weight": 1.5, "threshold": 1, "direction": "positive"},
            ],
        }
    
    def calculate_risk_score(
        self,
        patient_data: Dict[str, Any],
        outcome_type: OutcomeType,
        time_horizon_months: int = 12,
    ) -> PrognosisResult:
        factors = self._prognostic_factor_weights.get(outcome_type, [])
        
        prognostic_factors = []
        total_score = 0.0
        max_possible_score = 0.0
        
        for factor_config in factors:
            factor_name = factor_config["name"]
            weight = factor_config["weight"]
            threshold = factor_config["threshold"]
            direction = factor_config["direction"]
            
            factor_value = patient_data.get(factor_name)
            max_possible_score += abs(weight)
            
            if factor_value is None:
                continue
            
            contribution_score = 0.0
            is_protective = False
            
            if isinstance(threshold, (int, float)) and isinstance(factor_value, (int, float)):
                if direction == "positive":
                    if factor_value > threshold:
                        contribution_score = weight * min(2.0, (factor_value / threshold))
                else:
                    if factor_value < threshold:
                        contribution_score = abs(weight) * (threshold / max(factor_value, 1))
                        is_protective = True
            
            prognostic_factor = PrognosisFactor(
                factor_name=factor_name,
                factor_value=factor_value,
                contribution_score=contribution_score,
                is_protective=is_protective,
            )
            prognostic_factors.append(prognostic_factor)
            
            if contribution_score > 0:
                total_score += contribution_score
        
        if max_possible_score > 0:
            normalized_score = total_score / max_possible_score
        else:
            normalized_score = 0.5
        
        risk_percentage = min(100.0 * normalized_score)
        
        if risk_percentage < 20:
            risk_category = RiskCategory.LOW
        elif risk_percentage < 40:
            risk_category = RiskCategory.INTERMEDIATE
        elif risk_percentage < 60:
            risk_category = RiskCategory.HIGH
        else:
            risk_category = RiskCategory.VERY_HIGH
        
        survival_probability = 1.0 - normalized_score
        
        time_points = [1, 3, 6, 12, 24, 36, 60]
        survival_curve = []
        
        for months in time_points:
            if months <= time_horizon_months:
                decay = 1.0 - (normalized_score * (months / 60.0))
                sp = max(0.0, min(1.0, survival_probability ** (months / time_horizon_months)))
            else:
                sp = max(0.0, survival_probability ** (months / time_horizon_months))
            
            survival_curve.append({
                "time_months": months,
                "survival_probability": float(sp),
                "risk_probability": float(1.0 - sp),
            })
        
        recommendations = self._generate_recommendations(risk_category, outcome_type)
        monitoring_plan = self._generate_monitoring_plan(risk_category, outcome_type)
        
        return PrognosisResult(
            patient_id=patient_data.get("patient_id", ""),
            outcome_type=outcome_type,
            risk_score=normalized_score,
            risk_percentage=risk_percentage,
            risk_category=risk_category,
            time_horizon_months=time_horizon_months,
            probability=normalized_score,
            prognostic_factors=prognostic_factors,
            survival_probability=survival_probability,
            survival_curve=survival_curve,
            recommendations=recommendations,
            monitoring_plan=monitoring_plan,
        )
    
    def _generate_recommendations(
        self,
        risk_category: RiskCategory,
        outcome_type: OutcomeType,
    ) -> List[str]:
        recommendations = []
        
        if risk_category == RiskCategory.LOW:
            recommendations.append("低风险：继续常规随访和健康维护。")
            recommendations.append("保持健康的生活方式。")
        elif risk_category == RiskCategory.INTERMEDIATE:
            recommendations.append("中风险：考虑更频繁的监测。")
            recommendations.append("优化风险因素干预。")
            recommendations.append("确保药物优化慢性病管理。")
        elif risk_category == RiskCategory.HIGH:
            recommendations.append("高风险：强化干预和密切监测。")
            recommendations.append("考虑专科会诊。")
            recommendations.append("优化治疗方案。")
            recommendations.append("患者和家属教育。")
        else:
            recommendations.append("极高风险：紧急评估和干预。")
            recommendations.append("多学科团队管理。")
            recommendations.append("考虑姑息治疗/支持性护理。")
            recommendations.append("高级护理规划讨论。")
        
        if outcome_type == OutcomeType.MORTALITY:
            recommendations.append("考虑预先护理计划和临终关怀规划。")
        elif outcome_type == OutcomeType.READMISSION:
            recommendations.append("优化出院计划和过渡护理。")
            recommendations.append("考虑家庭健康随访。")
            recommendations.append("药物依从性评估。")
        elif outcome_type == OutcomeType.DISEASE_PROGRESSION:
            recommendations.append("更频繁的疾病监测。")
            recommendations.append("考虑治疗调整。")
            recommendations.append("生活方式干预。")
        
        return recommendations
    
    def _generate_monitoring_plan(
        self,
        risk_category: RiskCategory,
        outcome_type: OutcomeType,
    ) -> List[str]:
        plan = []
        
        if risk_category == RiskCategory.LOW:
            plan.append("常规年度体检。")
            plan.append("常规实验室检查。")
        elif risk_category == RiskCategory.INTERMEDIATE:
            plan.append("每6个月随访。")
            plan.append("半年度实验室检查。")
            plan.append("定期专科随访（如适用）。")
        elif risk_category == RiskCategory.HIGH:
            plan.append("每3个月随访。")
            plan.append("季度实验室检查。")
            plan.append("密切监测症状。")
            plan.append("患者报告结果监测。")
        else:
            plan.append("每月随访。")
            plan.append("频繁的实验室检查。")
            plan.append("症状的密切监测。")
            plan.append("考虑远程患者监测。")
        
        return plan
    
    def train_model(
        self,
        outcome_type: OutcomeType,
        X: np.ndarray,
        y: np.ndarray,
        model_type: str = "random_forest",
        **kwargs,
    ) -> Dict[str, Any]:
        if not SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn is required for training prognostic models")
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        if model_type == "random_forest":
            is_classification = len(np.unique(y)) <= 20
            
            if is_classification:
                model = RandomForestClassifier(
                    n_estimators=200,
                    max_depth=10,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                )
            else:
                model = RandomForestRegressor(
                    n_estimators=200,
                    max_depth=10,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1,
                )
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        model.fit(X_scaled, y)
        
        self._prognostic_models[outcome_type] = model
        self._scalers[outcome_type] = scaler
        
        score = model.score(X_scaled, y)
        
        return {
            "outcome_type": outcome_type.value,
            "model_type": model_type,
            "train_score": score,
            "n_samples": X.shape[0],
            "status": "trained",
        }
    
    def predict_outcome(
        self,
        outcome_type: OutcomeType,
        patient_features: np.ndarray,
        **kwargs,
    ) -> OutcomePrediction:
        if outcome_type not in self._prognostic_models:
            return OutcomePrediction(
                outcome_type=outcome_type,
                probability=0.5,
                recommendations=["模型未训练"],
            )
        
        model = self._prognostic_models[outcome_type]
        scaler = self._scalers.get(outcome_type)
        
        if scaler:
            features_scaled = scaler.transform(patient_features)
        else:
            features_scaled = patient_features
        
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(features_scaled)
            if proba.shape[1] == 2:
                probability = float(proba[0, 1])
            else:
                probability = float(proba[0, 0])
        else:
            prediction = model.predict(features_scaled)
            probability = float(prediction[0]) if len(prediction.shape) > 0 else 0.5
        
        return OutcomePrediction(
            outcome_type=outcome_type,
            probability=probability,
        )


class SurvivalPredictor:
    
    def __init__(self):
        self._cox_models: Dict[str, Any] = {}
        self._km_fitters: Dict[str, Any] = {}
        self._feature_columns: List[str] = []
    
    def train_cox_model(
        self,
        df,
        duration_col: str,
        event_col: str,
        model_name: str = "default",
    ) -> Dict[str, Any]:
        if not LIFELINES_AVAILABLE:
            raise ImportError("lifelines is required for survival analysis models")
        
        cox = CoxPHFitter()
        cox.fit(df, duration_col=duration_col, event_col=event_col)
        
        self._cox_models[model_name] = cox
        
        summary = cox.summary
        
        return {
            "model_name": model_name,
            "n_samples": len(df),
            "concordance_index": cox.score(df),
            "log_likelihood": cox.log_likelihood_,
            "coefficients": {k: v for k, v in summary["coef"].items()},
            "hazard_ratios": {k: np.exp(v) for k, v in summary["coef"].items()},
        }
    
    def predict_survival(
        self,
        patient_data,
        model_name: str = "default",
        time_points: Optional[List[int]] = None,
    ) -> SurvivalPrediction:
        if model_name not in self._cox_models:
            return SurvivalPrediction()
        
        cox = self._cox_models[model_name]
        
        if time_points is None:
            time_points = [1, 3, 6, 12, 24, 36, 60]
        
        survival_curves = cox.predict_survival_function(patient_data)
        
        survival_probabilities = []
        hazard_ratios = []
        
        for months in time_points:
            years = months / 12
            
            if years <= survival_curves.index.max():
                closest_time = min(survival_curves.index, key=lambda t: abs(t - years))
                sp = float(survival_curves.loc[closest_time].iloc[0])
            else:
                sp = float(survival_curves.iloc[-1].iloc[0])
            
            survival_probabilities.append(sp)
        
        hazard_ratio = np.exp(cox.predict_partial_hazard(patient_data).iloc[0])
        
        survival_at_1 = None
        survival_at_3 = None
        survival_at_5 = None
        
        for i, months in enumerate(time_points):
            if months == 12:
                survival_at_1 = survival_probabilities[i]
            elif months == 36:
                survival_at_3 = survival_probabilities[i]
            elif months == 60:
                survival_at_5 = survival_probabilities[i]
        
        return SurvivalPrediction(
            time_points=time_points,
            survival_probabilities=survival_probabilities,
            survival_at_1_year=survival_at_1,
            survival_at_3_years=survival_at_3,
            survival_at_5_years=survival_at_5,
            hazard_ratio=hazard_ratio,
        )
    
    def get_model_summary(self, model_name: str = "default") -> Optional[Dict[str, Any]]:
        if model_name not in self._cox_models:
            return None
        
        cox = self._cox_models[model_name]
        summary = cox.summary
        
        return {
            "model_name": model_name,
            "concordance_index": cox.score,
            "log_likelihood": cox.log_likelihood_,
            "coefficients": {
                k: {
                    "coef": float(summary.loc[k, "coef"]),
                    "exp(coef)": float(summary.loc[k, "exp(coef)"]),
                    "p": float(summary.loc[k, "p"]),
                }
                for k in summary.index
            },
        }


class OutcomePredictor:
    
    def __init__(self):
        self._models: Dict[OutcomeType, Any] = {}
        self._scalers: Dict[OutcomeType, Any] = {}
    
    def predict_readmission(
        self,
        patient_data: Dict[str, Any],
        **kwargs,
    ) -> OutcomePrediction:
        risk_factors = []
        protective_factors = []
        
        readmission_factors = [
            ("previous_readmissions", "既往再入院史", 1, "positive"),
            ("length_of_stay", "住院时长", 5, "positive"),
            ("comorbidity_count", "合并症数量", 3, "positive"),
            ("age", "年龄", 65, "positive"),
            ("discharge_to_nursing_home", "出院至养老院", 1, "positive"),
            ("medication_count", "用药数量", 10, "positive"),
        ]
        
        total_risk = 0.0
        
        for factor_name, display_name, threshold, direction in readmission_factors:
            value = patient_data.get(factor_name)
            if value is None:
                continue
            
            if isinstance(value, (int, float)) and isinstance(threshold, (int, float)):
                if direction == "positive" and value > threshold:
                    risk_score = min(2.0, value / threshold)
                    risk_factors.append({
                        "factor": display_name,
                        "value": value,
                        "contribution": float(risk_score),
                    })
                    total_risk += risk_score
                elif direction == "negative" and value < threshold:
                    protective_factors.append({
                        "factor": display_name,
                        "value": value,
                    })
        
        max_risk = len(readmission_factors) * 2.0
        probability = min(1.0, total_risk / max_risk)
        
        recommendations = []
        intervention_strategies = []
        
        if probability < 0.3:
            recommendations.append("低再入院风险")
            recommendations.append("标准出院计划")
        elif probability < 0.6:
            recommendations.append("中再入院风险")
            recommendations.append("加强出院后随访")
            intervention_strategies.append("药物依从性检查")
            intervention_strategies.append("家庭健康随访")
        else:
            recommendations.append("高再入院风险")
            recommendations.append("强化过渡护理")
            intervention_strategies.append("出院后48小时内随访")
            intervention_strategies.append("药物治疗方案审查")
            intervention_strategies.append("家庭健康服务")
            intervention_strategies.append("远程患者监测")
        
        return OutcomePrediction(
            outcome_type=OutcomeType.READMISSION,
            probability=probability,
            risk_factors=risk_factors,
            protective_factors=protective_factors,
            recommendations=recommendations,
            intervention_strategies=intervention_strategies,
        )
    
    def predict_treatment_response(
        self,
        patient_data: Dict[str, Any],
        treatment_type: str = "",
    ) -> OutcomePrediction:
        response_probability = 0.5
        
        positive_factors = [
            ("early_stage", "早期诊断", 1),
            ("good_performance_status", "良好功能状态", 1),
            ("no_comorbidities", "无严重合并症", 1),
            ("biomarker_favorable", "有利生物标志物", 1),
        ]
        
        negative_factors = [
            ("advanced_stage", "晚期", 1),
            ("poor_performance_status", "差功能状态", 1),
            ("multiple_comorbidities", "多种合并症", 1),
            ("previous_treatment_failure", "既往治疗失败", 1),
        ]
        
        positive_count = 0
        negative_count = 0
        
        for factor_name, _, _ in positive_factors:
            if patient_data.get(factor_name):
                positive_count += 1
        
        for factor_name, _, _ in negative_factors:
            if patient_data.get(factor_name):
                negative_count += 1
        
        if positive_count + negative_count > 0:
            response_probability = positive_count / (positive_count + negative_count)
        
        recommendations = []
        
        if response_probability >= 0.7:
            recommendations.append("治疗反应可能性高")
            recommendations.append("标准治疗方案")
        elif response_probability >= 0.4:
            recommendations.append("治疗反应可能性中等")
            recommendations.append("考虑联合治疗")
        else:
            recommendations.append("治疗反应可能性低")
            recommendations.append("考虑替代治疗方案")
            recommendations.append("临床试验评估")
        
        return OutcomePrediction(
            outcome_type=OutcomeType.RESPONSE_TO_TREATMENT,
            probability=response_probability,
            recommendations=recommendations,
        )

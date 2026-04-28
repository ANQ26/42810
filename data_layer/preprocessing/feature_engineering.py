from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd


@dataclass
class FeatureEngineeringReport:
    total_features_created: int = 0
    feature_groups: Dict[str, int] = field(default_factory=dict)
    columns_modified: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


class TabularFeatures:
    
    def __init__(self):
        self._feature_names: List[str] = []
    
    def create_binned_features(
        self,
        df: pd.DataFrame,
        column: str,
        bins: int = 5,
        labels: Optional[List[str]] = None,
        strategy: str = "quantile",
    ) -> pd.DataFrame:
        if column not in df.columns:
            return df
        
        result = df.copy()
        new_col = f"{column}_binned"
        
        if strategy == "quantile":
            result[new_col] = pd.qcut(result[column], q=bins, labels=labels, duplicates="drop")
        elif strategy == "equal_width":
            result[new_col] = pd.cut(result[column], bins=bins, labels=labels)
        else:
            raise ValueError(f"Unknown binning strategy: {strategy}")
        
        self._feature_names.append(new_col)
        return result
    
    def create_ratio_features(
        self,
        df: pd.DataFrame,
        numerator: str,
        denominator: str,
        new_name: Optional[str] = None,
    ) -> pd.DataFrame:
        if numerator not in df.columns or denominator not in df.columns:
            return df
        
        result = df.copy()
        new_col = new_name or f"{numerator}_over_{denominator}"
        
        result[new_col] = result[numerator] / (result[denominator].replace(0, np.nan))
        result[new_col] = result[new_col].fillna(0)
        
        self._feature_names.append(new_col)
        return result
    
    def create_interaction_features(
        self,
        df: pd.DataFrame,
        col1: str,
        col2: str,
        operation: str = "multiply",
    ) -> pd.DataFrame:
        if col1 not in df.columns or col2 not in df.columns:
            return df
        
        result = df.copy()
        
        if operation == "multiply":
            new_col = f"{col1}_x_{col2}"
            result[new_col] = result[col1] * result[col2]
        elif operation == "add":
            new_col = f"{col1}_plus_{col2}"
            result[new_col] = result[col1] + result[col2]
        elif operation == "subtract":
            new_col = f"{col1}_minus_{col2}"
            result[new_col] = result[col1] - result[col2]
        else:
            raise ValueError(f"Unknown operation: {operation}")
        
        self._feature_names.append(new_col)
        return result
    
    def create_polynomial_features(
        self,
        df: pd.DataFrame,
        columns: List[str],
        degree: int = 2,
    ) -> pd.DataFrame:
        result = df.copy()
        
        for col in columns:
            if col not in result.columns:
                continue
            
            for d in range(2, degree + 1):
                new_col = f"{col}_pow_{d}"
                result[new_col] = result[col] ** d
                self._feature_names.append(new_col)
        
        return result
    
    def create_clinical_ratios(
        self,
        df: pd.DataFrame,
        config: Optional[Dict[str, Tuple[str, str]]] = None,
    ) -> pd.DataFrame:
        default_ratios = {
            "bun_creatinine_ratio": ("urea_nitrogen", "creatinine"),
            "ast_alt_ratio": ("ast", "alt"),
            "mcv_mch_ratio": ("mcv", "mch"),
            "lymphocyte_ratio": ("lymphocytes", "wbc"),
            "neutrophil_ratio": ("neutrophils", "wbc"),
        }
        
        ratios = config or default_ratios
        result = df.copy()
        
        for new_col, (num, den) in ratios.items():
            if num in result.columns and den in result.columns:
                result = self.create_ratio_features(result, num, den, new_name=new_col)
        
        return result


class TimeSeriesFeatures:
    
    def __init__(self, time_col: str = "timestamp"):
        self.time_col = time_col
        self._feature_names: List[str] = []
    
    def extract_time_features(
        self,
        df: pd.DataFrame,
        time_col: Optional[str] = None,
    ) -> pd.DataFrame:
        time_col = time_col or self.time_col
        if time_col not in df.columns:
            return df
        
        result = df.copy()
        
        result[time_col] = pd.to_datetime(result[time_col])
        
        result[f"{time_col}_hour"] = result[time_col].dt.hour
        result[f"{time_col}_dayofweek"] = result[time_col].dt.dayofweek
        result[f"{time_col}_dayofyear"] = result[time_col].dt.dayofyear
        result[f"{time_col}_month"] = result[time_col].dt.month
        result[f"{time_col}_quarter"] = result[time_col].dt.quarter
        result[f"{time_col}_is_weekend"] = result[time_col].dt.dayofweek.isin([5, 6]).astype(int)
        
        self._feature_names.extend([
            f"{time_col}_hour",
            f"{time_col}_dayofweek",
            f"{time_col}_dayofyear",
            f"{time_col}_month",
            f"{time_col}_quarter",
            f"{time_col}_is_weekend",
        ])
        
        return result
    
    def create_rolling_features(
        self,
        df: pd.DataFrame,
        value_col: str,
        window_sizes: List[int] = [3, 6, 12, 24],
        group_col: Optional[str] = None,
    ) -> pd.DataFrame:
        if value_col not in df.columns:
            return df
        
        result = df.copy()
        
        for window in window_sizes:
            if group_col:
                result[f"{value_col}_rolling_mean_{window}"] = (
                    result.groupby(group_col)[value_col]
                    .transform(lambda x: x.rolling(window, min_periods=1).mean())
                )
                result[f"{value_col}_rolling_std_{window}"] = (
                    result.groupby(group_col)[value_col]
                    .transform(lambda x: x.rolling(window, min_periods=1).std())
                )
                result[f"{value_col}_rolling_min_{window}"] = (
                    result.groupby(group_col)[value_col]
                    .transform(lambda x: x.rolling(window, min_periods=1).min())
                )
                result[f"{value_col}_rolling_max_{window}"] = (
                    result.groupby(group_col)[value_col]
                    .transform(lambda x: x.rolling(window, min_periods=1).max())
                )
            else:
                result[f"{value_col}_rolling_mean_{window}"] = (
                    result[value_col].rolling(window, min_periods=1).mean()
                )
                result[f"{value_col}_rolling_std_{window}"] = (
                    result[value_col].rolling(window, min_periods=1).std()
                )
            
            self._feature_names.extend([
                f"{value_col}_rolling_mean_{window}",
                f"{value_col}_rolling_std_{window}",
            ])
        
        return result
    
    def create_lag_features(
        self,
        df: pd.DataFrame,
        value_col: str,
        lags: List[int] = [1, 2, 3, 7],
        group_col: Optional[str] = None,
    ) -> pd.DataFrame:
        if value_col not in df.columns:
            return df
        
        result = df.copy()
        
        for lag in lags:
            if group_col:
                result[f"{value_col}_lag_{lag}"] = (
                    result.groupby(group_col)[value_col].shift(lag)
                )
            else:
                result[f"{value_col}_lag_{lag}"] = result[value_col].shift(lag)
            
            result[f"{value_col}_lag_{lag}"] = result[f"{value_col}_lag_{lag}"].fillna(0)
            self._feature_names.append(f"{value_col}_lag_{lag}")
        
        for lag in lags[1:]:
            if f"{value_col}_lag_{lag}" in result.columns and f"{value_col}_lag_{1}" in result.columns:
                diff_col = f"{value_col}_diff_{lag}"
                result[diff_col] = result[value_col] - result[f"{value_col}_lag_{lag}"]
                self._feature_names.append(diff_col)
        
        return result
    
    def create_vital_sign_features(
        self,
        df: pd.DataFrame,
        vital_type_col: str,
        value_col: str,
    ) -> pd.DataFrame:
        if vital_type_col not in df.columns or value_col not in df.columns:
            return df
        
        result = df.copy()
        
        for vital_type in result[vital_type_col].unique():
            mask = result[vital_type_col] == vital_type
            result.loc[mask, f"{vital_type}_value"] = result.loc[mask, value_col]
        
        return result


class TextFeatures:
    
    def __init__(self):
        self._feature_names: List[str] = []
        self._tfidf_vectorizer = None
        self._vocabulary: Dict[str, int] = {}
    
    def create_basic_features(
        self,
        df: pd.DataFrame,
        text_col: str,
    ) -> pd.DataFrame:
        if text_col not in df.columns:
            return df
        
        result = df.copy()
        
        result[f"{text_col}_char_count"] = result[text_col].str.len()
        result[f"{text_col}_word_count"] = result[text_col].str.split().str.len()
        result[f"{text_col}_sentence_count"] = result[text_col].str.split(r"[.!?]+").str.len()
        result[f"{text_col}_avg_word_length"] = (
            result[text_col].str.split().apply(
                lambda x: np.mean([len(w) for w in x]) if x else 0
            )
        )
        
        self._feature_names.extend([
            f"{text_col}_char_count",
            f"{text_col}_word_count",
            f"{text_col}_sentence_count",
            f"{text_col}_avg_word_length",
        ])
        
        return result
    
    def create_keyword_features(
        self,
        df: pd.DataFrame,
        text_col: str,
        keywords: Dict[str, List[str]],
    ) -> pd.DataFrame:
        if text_col not in df.columns:
            return df
        
        result = df.copy()
        
        for feature_name, keyword_list in keywords.items():
            pattern = "|".join([rf"\b{re.escape(k)}\b" for k in keyword_list])
            result[feature_name] = result[text_col].str.contains(
                pattern, case=False, na=False
            ).astype(int)
            self._feature_names.append(feature_name)
        
        return result
    
    def create_symptom_features(
        self,
        df: pd.DataFrame,
        text_col: str,
    ) -> pd.DataFrame:
        symptom_keywords = {
            "has_pain": ["pain", "ache", "soreness", "discomfort"],
            "has_fever": ["fever", "temperature", "chills", "hot"],
            "has_fatigue": ["fatigue", "tired", "exhausted", "weakness"],
            "has_nausea": ["nausea", "vomit", "queasy", "sick"],
            "has_headache": ["headache", "head pain", "migraine"],
            "has_cough": ["cough", "coughing"],
            "has_shortness_breath": ["shortness of breath", "dyspnea", "breathless"],
            "has_dizziness": ["dizziness", "dizzy", "lightheaded"],
            "has_chest_pain": ["chest pain", "angina"],
            "has_abdominal_pain": ["abdominal pain", "stomach pain", "belly pain"],
        }
        
        return self.create_keyword_features(df, text_col, symptom_keywords)
    
    def create_diagnosis_features(
        self,
        df: pd.DataFrame,
        text_col: str,
    ) -> pd.DataFrame:
        diagnosis_keywords = {
            "diabetes_mention": ["diabetes", "diabetic", "hyperglycemia"],
            "hypertension_mention": ["hypertension", "high blood pressure", "htn"],
            "cardiovascular_mention": ["cardiovascular", "heart", "cardiac", "coronary"],
            "respiratory_mention": ["respiratory", "pulmonary", "lung", "asthma", "copd"],
            "gastrointestinal_mention": ["gastrointestinal", "gi", "stomach", "intestine"],
            "neurological_mention": ["neurological", "neuro", "brain", "nerve", "stroke"],
            "renal_mention": ["renal", "kidney", "nephritis"],
            "hepatic_mention": ["hepatic", "liver", "hepatitis"],
            "hematological_mention": ["hematological", "blood", "anemia", "leukemia"],
            "oncological_mention": ["cancer", "tumor", "malignancy", "carcinoma"],
        }
        
        return self.create_keyword_features(df, text_col, diagnosis_keywords)


import re


class FeatureEngineer:
    
    def __init__(self):
        self.tabular = TabularFeatures()
        self.time_series = TimeSeriesFeatures()
        self.text = TextFeatures()
        self.report = FeatureEngineeringReport()
        self._all_feature_names: List[str] = []
    
    def engineer_features(
        self,
        df: pd.DataFrame,
        config: Optional[Dict[str, Any]] = None,
    ) -> Tuple[pd.DataFrame, FeatureEngineeringReport]:
        self.report = FeatureEngineeringReport()
        result = df.copy()
        
        config = config or {}
        
        if config.get("tabular", {}).get("enable", True):
            result = self._engineer_tabular_features(
                result, config.get("tabular", {})
            )
        
        if config.get("time_series", {}).get("enable", False):
            result = self._engineer_time_series_features(
                result, config.get("time_series", {})
            )
        
        if config.get("text", {}).get("enable", False):
            result = self._engineer_text_features(
                result, config.get("text", {})
            )
        
        self._all_feature_names = (
            self.tabular._feature_names +
            self.time_series._feature_names +
            self.text._feature_names
        )
        
        self.report.total_features_created = len(self._all_feature_names)
        
        return result, self.report
    
    def _engineer_tabular_features(
        self,
        df: pd.DataFrame,
        config: Dict[str, Any],
    ) -> pd.DataFrame:
        result = df.copy()
        count = 0
        
        if config.get("create_ratios", True):
            result = self.tabular.create_clinical_ratios(result)
            count += len(self.tabular._feature_names) - count
        
        if config.get("polynomial", False):
            poly_cols = config.get("polynomial_columns", [])
            if poly_cols:
                result = self.tabular.create_polynomial_features(
                    result, poly_cols, degree=config.get("polynomial_degree", 2)
                )
        
        self.report.feature_groups["tabular"] = len(self.tabular._feature_names)
        return result
    
    def _engineer_time_series_features(
        self,
        df: pd.DataFrame,
        config: Dict[str, Any],
    ) -> pd.DataFrame:
        result = df.copy()
        count = 0
        
        time_col = config.get("time_column", "timestamp")
        
        if config.get("extract_time_features", True):
            result = self.time_series.extract_time_features(result, time_col)
            count += len(self.time_series._feature_names) - count
        
        value_cols = config.get("value_columns", [])
        window_sizes = config.get("window_sizes", [3, 6, 12])
        lags = config.get("lags", [1, 2, 3])
        group_col = config.get("group_column")
        
        for col in value_cols:
            if col in result.columns:
                if config.get("rolling_features", True):
                    result = self.time_series.create_rolling_features(
                        result, col, window_sizes, group_col
                    )
                if config.get("lag_features", True):
                    result = self.time_series.create_lag_features(
                        result, col, lags, group_col
                    )
        
        self.report.feature_groups["time_series"] = len(self.time_series._feature_names)
        return result
    
    def _engineer_text_features(
        self,
        df: pd.DataFrame,
        config: Dict[str, Any],
    ) -> pd.DataFrame:
        result = df.copy()
        count = 0
        
        text_cols = config.get("text_columns", [])
        
        for col in text_cols:
            if col in result.columns:
                if config.get("basic_features", True):
                    result = self.text.create_basic_features(result, col)
                
                if config.get("symptom_features", True):
                    result = self.text.create_symptom_features(result, col)
                
                if config.get("diagnosis_features", True):
                    result = self.text.create_diagnosis_features(result, col)
        
        self.report.feature_groups["text"] = len(self.text._feature_names)
        return result
    
    def get_feature_names(self) -> List[str]:
        return self._all_feature_names.copy()

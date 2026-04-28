from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd


class MissingValueStrategy(Enum):
    DROP = "drop"
    MEAN = "mean"
    MEDIAN = "median"
    MODE = "mode"
    CONSTANT = "constant"
    FORWARD = "forward"
    BACKWARD = "backward"
    INTERPOLATE = "interpolate"
    MODEL_BASED = "model_based"


class OutlierStrategy(Enum):
    REMOVE = "remove"
    CAP = "cap"
    FLAG = "flag"
    TRANSFORM = "transform"


@dataclass
class CleaningReport:
    total_rows: int = 0
    total_columns: int = 0
    missing_values_before: Dict[str, int] = field(default_factory=dict)
    missing_values_after: Dict[str, int] = field(default_factory=dict)
    outliers_detected: int = 0
    outliers_handled: int = 0
    duplicates_removed: int = 0
    invalid_values_removed: int = 0
    columns_dropped: List[str] = field(default_factory=list)
    rows_dropped: int = 0
    warnings: List[str] = field(default_factory=list)


class MissingValueHandler:
    
    def __init__(
        self,
        strategy: MissingValueStrategy = MissingValueStrategy.MEDIAN,
        fill_value: Any = None,
        column_strategies: Optional[Dict[str, MissingValueStrategy]] = None,
    ):
        self.strategy = strategy
        self.fill_value = fill_value
        self.column_strategies = column_strategies or {}
        self._fitted_values: Dict[str, Any] = {}
    
    def fit(self, df: pd.DataFrame, columns: Optional[List[str]] = None) -> "MissingValueHandler":
        target_columns = columns or df.columns.tolist()
        
        for col in target_columns:
            if col not in df.columns:
                continue
            
            strategy = self.column_strategies.get(col, self.strategy)
            col_data = df[col]
            
            if pd.api.types.is_numeric_dtype(col_data):
                if strategy == MissingValueStrategy.MEAN:
                    self._fitted_values[col] = col_data.mean(skipna=True)
                elif strategy == MissingValueStrategy.MEDIAN:
                    self._fitted_values[col] = col_data.median(skipna=True)
                elif strategy == MissingValueStrategy.MODE:
                    mode_val = col_data.mode(dropna=True)
                    self._fitted_values[col] = mode_val.iloc[0] if len(mode_val) > 0 else None
            elif strategy == MissingValueStrategy.MODE:
                mode_val = col_data.mode(dropna=True)
                self._fitted_values[col] = mode_val.iloc[0] if len(mode_val) > 0 else None
        
        return self
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        result = df.copy()
        
        for col in result.columns:
            if col not in self._fitted_values:
                continue
            
            strategy = self.column_strategies.get(col, self.strategy)
            fitted_val = self._fitted_values.get(col)
            
            if strategy in [MissingValueStrategy.MEAN, MissingValueStrategy.MEDIAN, MissingValueStrategy.MODE]:
                if fitted_val is not None:
                    result[col] = result[col].fillna(fitted_val)
            elif strategy == MissingValueStrategy.CONSTANT:
                result[col] = result[col].fillna(self.fill_value)
            elif strategy == MissingValueStrategy.FORWARD:
                result[col] = result[col].fillna(method="ffill")
            elif strategy == MissingValueStrategy.BACKWARD:
                result[col] = result[col].fillna(method="bfill")
            elif strategy == MissingValueStrategy.INTERPOLATE:
                result[col] = result[col].interpolate(method="time" if result.index.is_all_dates else "linear")
            elif strategy == MissingValueStrategy.DROP:
                pass
        
        return result
    
    def fit_transform(self, df: pd.DataFrame, columns: Optional[List[str]] = None) -> pd.DataFrame:
        return self.fit(df, columns).transform(df)
    
    def get_missing_stats(self, df: pd.DataFrame) -> Dict[str, int]:
        return df.isna().sum().to_dict()


class OutlierDetector:
    
    def __init__(
        self,
        method: str = "iqr",
        iqr_factor: float = 1.5,
        zscore_threshold: float = 3.0,
        percentile_range: Tuple[float, float] = (1.0, 99.0),
    ):
        self.method = method.lower()
        self.iqr_factor = iqr_factor
        self.zscore_threshold = zscore_threshold
        self.percentile_range = percentile_range
        self._fitted_params: Dict[str, Dict[str, Any]] = {}
    
    def fit(self, df: pd.DataFrame, columns: Optional[List[str]] = None) -> "OutlierDetector":
        target_columns = columns or self._get_numeric_columns(df)
        
        for col in target_columns:
            if col not in df.columns or not pd.api.types.is_numeric_dtype(df[col]):
                continue
            
            col_data = df[col].dropna()
            
            if len(col_data) == 0:
                continue
            
            if self.method == "iqr":
                q25 = col_data.quantile(0.25)
                q75 = col_data.quantile(0.75)
                iqr = q75 - q25
                lower_bound = q25 - self.iqr_factor * iqr
                upper_bound = q75 + self.iqr_factor * iqr
                
                self._fitted_params[col] = {
                    "method": "iqr",
                    "lower_bound": lower_bound,
                    "upper_bound": upper_bound,
                    "q25": q25,
                    "q75": q75,
                }
            
            elif self.method == "zscore":
                mean_val = col_data.mean()
                std_val = col_data.std()
                
                self._fitted_params[col] = {
                    "method": "zscore",
                    "mean": mean_val,
                    "std": std_val,
                    "lower_bound": mean_val - self.zscore_threshold * std_val,
                    "upper_bound": mean_val + self.zscore_threshold * std_val,
                }
            
            elif self.method == "percentile":
                lower_bound = col_data.quantile(self.percentile_range[0] / 100)
                upper_bound = col_data.quantile(self.percentile_range[1] / 100)
                
                self._fitted_params[col] = {
                    "method": "percentile",
                    "lower_bound": lower_bound,
                    "upper_bound": upper_bound,
                }
        
        return self
    
    def detect(self, df: pd.DataFrame) -> pd.DataFrame:
        result = df.copy()
        outlier_mask = pd.DataFrame(False, index=df.index, columns=df.columns)
        
        for col, params in self._fitted_params.items():
            if col not in df.columns:
                continue
            
            lower_bound = params["lower_bound"]
            upper_bound = params["upper_bound"]
            
            col_data = df[col]
            outlier_mask[col] = (col_data < lower_bound) | (col_data > upper_bound)
        
        return outlier_mask
    
    def get_outlier_indices(self, df: pd.DataFrame) -> pd.Index:
        outlier_mask = self.detect(df)
        return outlier_mask.any(axis=1)[outlier_mask.any(axis=1)].index
    
    def _get_numeric_columns(self, df: pd.DataFrame) -> List[str]:
        return df.select_dtypes(include=[np.number]).columns.tolist()


class DataCleaner:
    
    def __init__(
        self,
        missing_handler: Optional[MissingValueHandler] = None,
        outlier_detector: Optional[OutlierDetector] = None,
        outlier_strategy: OutlierStrategy = OutlierStrategy.CAP,
        remove_duplicates: bool = True,
        validate_types: bool = True,
    ):
        self.missing_handler = missing_handler or MissingValueHandler()
        self.outlier_detector = outlier_detector or OutlierDetector()
        self.outlier_strategy = outlier_strategy
        self.remove_duplicates = remove_duplicates
        self.validate_types = validate_types
        self.report = CleaningReport()
    
    def clean(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> Tuple[pd.DataFrame, CleaningReport]:
        self.report = CleaningReport(
            total_rows=len(df),
            total_columns=len(df.columns),
        )
        
        result = df.copy()
        
        if self.remove_duplicates:
            before_count = len(result)
            result = result.drop_duplicates()
            self.report.duplicates_removed = before_count - len(result)
        
        self.report.missing_values_before = self.missing_handler.get_missing_stats(result)
        
        result = self.missing_handler.fit_transform(result, columns)
        
        self.report.missing_values_after = self.missing_handler.get_missing_stats(result)
        
        numeric_cols = self._get_numeric_columns(result)
        if numeric_cols:
            self.outlier_detector.fit(result, numeric_cols)
            outlier_mask = self.outlier_detector.detect(result)
            
            self.report.outliers_detected = int(outlier_mask.sum().sum())
            
            if self.outlier_strategy == OutlierStrategy.REMOVE:
                row_outliers = outlier_mask.any(axis=1)
                result = result[~row_outliers]
                self.report.outliers_handled = int(row_outliers.sum())
            
            elif self.outlier_strategy == OutlierStrategy.CAP:
                for col, params in self.outlier_detector._fitted_params.items():
                    if col in result.columns:
                        result[col] = result[col].clip(
                            lower=params["lower_bound"],
                            upper=params["upper_bound"]
                        )
                self.report.outliers_handled = self.report.outliers_detected
            
            elif self.outlier_strategy == OutlierStrategy.FLAG:
                for col in outlier_mask.columns:
                    if outlier_mask[col].any():
                        result[f"{col}_is_outlier"] = outlier_mask[col].astype(int)
        
        self.report.rows_dropped = self.report.total_rows - len(result)
        
        return result, self.report
    
    def _get_numeric_columns(self, df: pd.DataFrame) -> List[str]:
        return df.select_dtypes(include=[np.number]).columns.tolist()

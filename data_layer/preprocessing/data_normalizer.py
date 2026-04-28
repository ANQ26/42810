from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class NormalizationStats:
    column_name: str
    method: str
    original_mean: Optional[float] = None
    original_std: Optional[float] = None
    original_min: Optional[float] = None
    original_max: Optional[float] = None
    original_median: Optional[float] = None
    original_q25: Optional[float] = None
    original_q75: Optional[float] = None
    normalized_mean: Optional[float] = None
    normalized_std: Optional[float] = None


@dataclass
class NormalizationReport:
    total_columns: int = 0
    columns_normalized: List[str] = field(default_factory=list)
    stats: Dict[str, NormalizationStats] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


class BaseScaler(ABC):
    
    def __init__(self):
        self._fitted: bool = False
        self._params: Dict[str, Any] = {}
    
    @abstractmethod
    def fit(self, data: Union[np.ndarray, pd.Series, pd.DataFrame]) -> "BaseScaler":
        pass
    
    @abstractmethod
    def transform(self, data: Union[np.ndarray, pd.Series, pd.DataFrame]) -> Union[np.ndarray, pd.Series]:
        pass
    
    @abstractmethod
    def inverse_transform(self, data: Union[np.ndarray, pd.Series]) -> Union[np.ndarray, pd.Series]:
        pass
    
    def fit_transform(self, data: Union[np.ndarray, pd.Series, pd.DataFrame]) -> Union[np.ndarray, pd.Series]:
        return self.fit(data).transform(data)


class MinMaxScaler(BaseScaler):
    
    def __init__(self, feature_range: Tuple[float, float] = (0, 1)):
        super().__init__()
        self.feature_range = feature_range
    
    def fit(self, data: Union[np.ndarray, pd.Series, pd.DataFrame]) -> "MinMaxScaler":
        if isinstance(data, pd.DataFrame):
            self._params = {
                col: {
                    "min": data[col].min(),
                    "max": data[col].max(),
                }
                for col in data.columns
            }
        elif isinstance(data, pd.Series):
            self._params = {
                "min": data.min(),
                "max": data.max(),
            }
        else:
            data = np.asarray(data)
            self._params = {
                "min": np.min(data, axis=0),
                "max": np.max(data, axis=0),
            }
        
        self._fitted = True
        return self
    
    def transform(self, data: Union[np.ndarray, pd.Series, pd.DataFrame]) -> Union[np.ndarray, pd.Series]:
        if not self._fitted:
            raise RuntimeError("Scaler not fitted. Call fit() first.")
        
        min_val, max_val = self.feature_range
        
        if isinstance(data, pd.DataFrame):
            result = data.copy()
            for col in data.columns:
                if col in self._params:
                    col_min = self._params[col]["min"]
                    col_max = self._params[col]["max"]
                    if col_max != col_min:
                        result[col] = (data[col] - col_min) / (col_max - col_min)
                        result[col] = result[col] * (max_val - min_val) + min_val
            return result
        
        elif isinstance(data, pd.Series):
            col_min = self._params["min"]
            col_max = self._params["max"]
            if col_max != col_min:
                scaled = (data - col_min) / (col_max - col_min)
                scaled = scaled * (max_val - min_val) + min_val
                return scaled
            return data
        
        else:
            data = np.asarray(data)
            col_min = self._params["min"]
            col_max = self._params["max"]
            scale = col_max - col_min
            scale[scale == 0] = 1.0
            scaled = (data - col_min) / scale
            scaled = scaled * (max_val - min_val) + min_val
            return scaled
    
    def inverse_transform(self, data: Union[np.ndarray, pd.Series]) -> Union[np.ndarray, pd.Series]:
        if not self._fitted:
            raise RuntimeError("Scaler not fitted. Call fit() first.")
        
        min_val, max_val = self.feature_range
        
        if isinstance(data, pd.Series):
            col_min = self._params["min"]
            col_max = self._params["max"]
            unscaled = (data - min_val) / (max_val - min_val)
            unscaled = unscaled * (col_max - col_min) + col_min
            return unscaled
        
        else:
            data = np.asarray(data)
            col_min = self._params["min"]
            col_max = self._params["max"]
            unscaled = (data - min_val) / (max_val - min_val)
            unscaled = unscaled * (col_max - col_min) + col_min
            return unscaled


class StandardScaler(BaseScaler):
    
    def __init__(self, with_mean: bool = True, with_std: bool = True):
        super().__init__()
        self.with_mean = with_mean
        self.with_std = with_std
    
    def fit(self, data: Union[np.ndarray, pd.Series, pd.DataFrame]) -> "StandardScaler":
        if isinstance(data, pd.DataFrame):
            self._params = {
                col: {
                    "mean": data[col].mean() if self.with_mean else 0,
                    "std": data[col].std() if self.with_std else 1,
                }
                for col in data.columns
            }
        elif isinstance(data, pd.Series):
            self._params = {
                "mean": data.mean() if self.with_mean else 0,
                "std": data.std() if self.with_std else 1,
            }
        else:
            data = np.asarray(data)
            self._params = {
                "mean": np.mean(data, axis=0) if self.with_mean else 0,
                "std": np.std(data, axis=0) if self.with_std else 1,
            }
        
        self._fitted = True
        return self
    
    def transform(self, data: Union[np.ndarray, pd.Series, pd.DataFrame]) -> Union[np.ndarray, pd.Series]:
        if not self._fitted:
            raise RuntimeError("Scaler not fitted. Call fit() first.")
        
        if isinstance(data, pd.DataFrame):
            result = data.copy()
            for col in data.columns:
                if col in self._params:
                    mean_val = self._params[col]["mean"]
                    std_val = self._params[col]["std"]
                    if std_val != 0:
                        if self.with_mean:
                            result[col] = data[col] - mean_val
                        if self.with_std:
                            result[col] = result[col] / std_val
            return result
        
        elif isinstance(data, pd.Series):
            mean_val = self._params["mean"]
            std_val = self._params["std"]
            if std_val == 0:
                return data
            
            result = data.copy()
            if self.with_mean:
                result = result - mean_val
            if self.with_std:
                result = result / std_val
            return result
        
        else:
            data = np.asarray(data)
            mean_val = self._params["mean"]
            std_val = self._params["std"]
            std_val = np.where(std_val == 0, 1, std_val)
            
            result = data.copy()
            if self.with_mean:
                result = result - mean_val
            if self.with_std:
                result = result / std_val
            return result
    
    def inverse_transform(self, data: Union[np.ndarray, pd.Series]) -> Union[np.ndarray, pd.Series]:
        if not self._fitted:
            raise RuntimeError("Scaler not fitted. Call fit() first.")
        
        if isinstance(data, pd.Series):
            mean_val = self._params["mean"]
            std_val = self._params["std"]
            result = data.copy()
            if self.with_std:
                result = result * std_val
            if self.with_mean:
                result = result + mean_val
            return result
        
        else:
            data = np.asarray(data)
            mean_val = self._params["mean"]
            std_val = self._params["std"]
            result = data.copy()
            if self.with_std:
                result = result * std_val
            if self.with_mean:
                result = result + mean_val
            return result


class RobustScaler(BaseScaler):
    
    def __init__(self, with_centering: bool = True, with_scaling: bool = True, quantile_range: Tuple[float, float] = (25.0, 75.0)):
        super().__init__()
        self.with_centering = with_centering
        self.with_scaling = with_scaling
        self.quantile_range = quantile_range
    
    def fit(self, data: Union[np.ndarray, pd.Series, pd.DataFrame]) -> "RobustScaler":
        q_low, q_high = self.quantile_range
        
        if isinstance(data, pd.DataFrame):
            self._params = {
                col: {
                    "median": data[col].median() if self.with_centering else 0,
                    "q25": data[col].quantile(q_low / 100),
                    "q75": data[col].quantile(q_high / 100),
                }
                for col in data.columns
            }
        elif isinstance(data, pd.Series):
            self._params = {
                "median": data.median() if self.with_centering else 0,
                "q25": data.quantile(q_low / 100),
                "q75": data.quantile(q_high / 100),
            }
        else:
            data = np.asarray(data)
            self._params = {
                "median": np.median(data, axis=0) if self.with_centering else 0,
                "q25": np.percentile(data, q_low, axis=0),
                "q75": np.percentile(data, q_high, axis=0),
            }
        
        self._fitted = True
        return self
    
    def transform(self, data: Union[np.ndarray, pd.Series, pd.DataFrame]) -> Union[np.ndarray, pd.Series]:
        if not self._fitted:
            raise RuntimeError("Scaler not fitted. Call fit() first.")
        
        if isinstance(data, pd.DataFrame):
            result = data.copy()
            for col in data.columns:
                if col in self._params:
                    median = self._params[col]["median"]
                    q25 = self._params[col]["q25"]
                    q75 = self._params[col]["q75"]
                    iqr = q75 - q25
                    
                    if iqr != 0:
                        if self.with_centering:
                            result[col] = data[col] - median
                        if self.with_scaling:
                            result[col] = result[col] / iqr
            return result
        
        elif isinstance(data, pd.Series):
            median = self._params["median"]
            q25 = self._params["q25"]
            q75 = self._params["q75"]
            iqr = q75 - q25
            
            if iqr == 0:
                return data
            
            result = data.copy()
            if self.with_centering:
                result = result - median
            if self.with_scaling:
                result = result / iqr
            return result
        
        else:
            data = np.asarray(data)
            median = self._params["median"]
            q25 = self._params["q25"]
            q75 = self._params["q75"]
            iqr = q75 - q25
            iqr = np.where(iqr == 0, 1, iqr)
            
            result = data.copy()
            if self.with_centering:
                result = result - median
            if self.with_scaling:
                result = result / iqr
            return result
    
    def inverse_transform(self, data: Union[np.ndarray, pd.Series]) -> Union[np.ndarray, pd.Series]:
        if not self._fitted:
            raise RuntimeError("Scaler not fitted. Call fit() first.")
        
        if isinstance(data, pd.Series):
            median = self._params["median"]
            q25 = self._params["q25"]
            q75 = self._params["q75"]
            iqr = q75 - q25
            
            result = data.copy()
            if self.with_scaling:
                result = result * iqr
            if self.with_centering:
                result = result + median
            return result
        
        else:
            data = np.asarray(data)
            median = self._params["median"]
            q25 = self._params["q25"]
            q75 = self._params["q75"]
            iqr = q75 - q25
            
            result = data.copy()
            if self.with_scaling:
                result = result * iqr
            if self.with_centering:
                result = result + median
            return result


class DataNormalizer:
    
    def __init__(self, method: str = "standard"):
        self.method = method.lower()
        self._scalers: Dict[str, BaseScaler] = {}
        self.report = NormalizationReport()
    
    def normalize(
        self,
        df: pd.DataFrame,
        columns: List[str],
        method: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, NormalizationReport]:
        method = (method or self.method).lower()
        result = df.copy()
        
        self.report = NormalizationReport(total_columns=len(columns))
        
        for col in columns:
            if col not in result.columns:
                self.report.warnings.append(f"Column {col} not found in DataFrame")
                continue
            
            if not pd.api.types.is_numeric_dtype(result[col]):
                self.report.warnings.append(f"Column {col} is not numeric, skipping")
                continue
            
            original_mean = result[col].mean()
            original_std = result[col].std()
            original_min = result[col].min()
            original_max = result[col].max()
            original_median = result[col].median()
            original_q25 = result[col].quantile(0.25)
            original_q75 = result[col].quantile(0.75)
            
            if method == "minmax":
                scaler = MinMaxScaler()
            elif method == "robust":
                scaler = RobustScaler()
            else:
                scaler = StandardScaler()
            
            result[col] = scaler.fit_transform(result[col])
            self._scalers[col] = scaler
            
            normalized_mean = result[col].mean()
            normalized_std = result[col].std()
            
            stats = NormalizationStats(
                column_name=col,
                method=method,
                original_mean=original_mean,
                original_std=original_std,
                original_min=original_min,
                original_max=original_max,
                original_median=original_median,
                original_q25=original_q25,
                original_q75=original_q75,
                normalized_mean=normalized_mean,
                normalized_std=normalized_std,
            )
            self.report.stats[col] = stats
            self.report.columns_normalized.append(col)
        
        return result, self.report
    
    def inverse_transform(
        self,
        df: pd.DataFrame,
        columns: List[str],
    ) -> pd.DataFrame:
        result = df.copy()
        
        for col in columns:
            if col in self._scalers:
                result[col] = self._scalers[col].inverse_transform(result[col])
        
        return result

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd
import numpy as np

from .base_access import BaseDataAccess, DataSourceInfo, DataSourceType, DataType, RawDataRecord


class LabTestStatus(Enum):
    PENDING = "pending"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    CRITICAL = "critical"


@dataclass
class LabTestResult:
    test_name: str
    test_code: str
    value: Optional[Union[float, str]]
    unit: str
    reference_range: Optional[str]
    status: LabTestStatus
    is_abnormal: bool = False
    is_critical: bool = False
    comment: Optional[str] = None
    performed_at: Optional[datetime] = None


@dataclass
class LabReport:
    report_id: str
    patient_id: str
    lab_name: str
    order_date: Optional[datetime]
    collected_date: Optional[datetime]
    reported_date: Optional[datetime]
    test_results: List[LabTestResult] = field(default_factory=list)
    specimen_type: str = ""
    ordering_physician: str = ""
    clinical_diagnosis: str = ""
    comments: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


class LabTestNormalizer:
    
    STANDARD_UNITS = {
        "glucose": ["mg/dL", "mmol/L"],
        "creatinine": ["mg/dL", "μmol/L"],
        "urea": ["mg/dL", "mmol/L"],
        "sodium": ["mEq/L", "mmol/L"],
        "potassium": ["mEq/L", "mmol/L"],
        "chloride": ["mEq/L", "mmol/L"],
        "calcium": ["mg/dL", "mmol/L"],
        "magnesium": ["mg/dL", "mmol/L"],
        "phosphorus": ["mg/dL", "mmol/L"],
        "bilirubin": ["mg/dL", "μmol/L"],
        "alt": ["U/L", "IU/L"],
        "ast": ["U/L", "IU/L"],
        "alp": ["U/L", "IU/L"],
        "ggt": ["U/L", "IU/L"],
        "ldh": ["U/L", "IU/L"],
        "ck": ["U/L", "IU/L"],
        "troponin": ["ng/mL", "μg/L"],
        "wbc": ["K/μL", "×10^9/L"],
        "rbc": ["M/μL", "×10^12/L"],
        "hb": ["g/dL", "g/L"],
        "hct": ["%"],
        "plt": ["K/μL", "×10^9/L"],
    }
    
    CONVERSION_FACTORS = {
        ("glucose", "mg/dL", "mmol/L"): 0.0555,
        ("glucose", "mmol/L", "mg/dL"): 18.0,
        ("creatinine", "mg/dL", "μmol/L"): 88.4,
        ("creatinine", "μmol/L", "mg/dL"): 0.0113,
        ("urea", "mg/dL", "mmol/L"): 0.357,
        ("urea", "mmol/L", "mg/dL"): 2.8,
        ("calcium", "mg/dL", "mmol/L"): 0.25,
        ("calcium", "mmol/L", "mg/dL"): 4.0,
        ("magnesium", "mg/dL", "mmol/L"): 0.411,
        ("magnesium", "mmol/L", "mg/dL"): 2.43,
        ("phosphorus", "mg/dL", "mmol/L"): 0.323,
        ("phosphorus", "mmol/L", "mg/dL"): 3.1,
        ("bilirubin", "mg/dL", "μmol/L"): 17.1,
        ("bilirubin", "μmol/L", "mg/dL"): 0.0585,
        ("wbc", "K/μL", "×10^9/L"): 1.0,
        ("rbc", "M/μL", "×10^12/L"): 1.0,
        ("hb", "g/dL", "g/L"): 10.0,
        ("hb", "g/L", "g/dL"): 0.1,
        ("plt", "K/μL", "×10^9/L"): 1.0,
    }
    
    def __init__(self, target_unit: str = "SI"):
        self.target_unit = target_unit
    
    def normalize_value(
        self,
        test_name: str,
        value: Union[float, str],
        unit: str,
    ) -> Dict[str, Any]:
        if isinstance(value, str):
            try:
                value = float(value.replace(",", ""))
            except ValueError:
                return {
                    "original_value": value,
                    "normalized_value": None,
                    "unit": unit,
                    "is_numeric": False,
                    "notes": "Non-numeric value"
                }
        
        normalized_value = value
        normalized_unit = unit
        conversion_applied = False
        
        test_key = test_name.lower().replace(" ", "_")
        for key in self.STANDARD_UNITS:
            if key in test_key or test_key in key:
                valid_units = self.STANDARD_UNITS[key]
                if unit in valid_units:
                    if self.target_unit == "SI" and len(valid_units) > 1:
                        target = valid_units[-1]
                        if unit != target:
                            conv_key = (key, unit, target)
                            if conv_key in self.CONVERSION_FACTORS:
                                factor = self.CONVERSION_FACTORS[conv_key]
                                normalized_value = value * factor
                                normalized_unit = target
                                conversion_applied = True
                break
        
        return {
            "original_value": value,
            "normalized_value": normalized_value,
            "unit": unit,
            "normalized_unit": normalized_unit,
            "is_numeric": True,
            "conversion_applied": conversion_applied
        }
    
    def check_abnormal(
        self,
        value: float,
        reference_range: str,
    ) -> Dict[str, Any]:
        is_abnormal = False
        is_low = False
        is_high = False
        parsed_range = self._parse_reference_range(reference_range)
        
        if parsed_range:
            low, high = parsed_range
            if low is not None and value < low:
                is_abnormal = True
                is_low = True
            if high is not None and value > high:
                is_abnormal = True
                is_high = True
        
        return {
            "is_abnormal": is_abnormal,
            "is_low": is_low,
            "is_high": is_high,
            "reference_low": parsed_range[0] if parsed_range else None,
            "reference_high": parsed_range[1] if parsed_range else None
        }
    
    def _parse_reference_range(self, reference_range: str) -> Optional[Tuple[Optional[float], Optional[float]]]:
        if not reference_range or reference_range.strip() == "":
            return None
        
        reference_range = reference_range.strip()
        
        match = re.match(r"([<>≤≥]?)\s*([\d.]+)\s*[-~–]\s*([\d.]+)", reference_range)
        if match:
            try:
                low = float(match.group(2))
                high = float(match.group(3))
                return (low, high)
            except ValueError:
                pass
        
        match = re.match(r"[<≤]\s*([\d.]+)", reference_range)
        if match:
            try:
                return (None, float(match.group(1)))
            except ValueError:
                pass
        
        match = re.match(r"[>≥]\s*([\d.]+)", reference_range)
        if match:
            try:
                return (float(match.group(1)), None)
            except ValueError:
                pass
        
        try:
            single_val = float(reference_range)
            return (single_val, single_val)
        except ValueError:
            pass
        
        return None


import re


class LabDataAccess(BaseDataAccess):
    
    def __init__(
        self,
        source_name: str = "Laboratory Data",
        source_id: str = "lab_main",
        data_path: Optional[Path] = None,
    ):
        self._source_info = DataSourceInfo(
            source_id=source_id,
            source_name=source_name,
            source_type=DataSourceType.LAB,
            data_type=DataType.STRUCTURED,
            description="Laboratory test results including blood work, chemistry, hematology"
        )
        self._data_path = data_path
        self._connected = False
        self._normalizer = LabTestNormalizer()
    
    @property
    def source_info(self) -> DataSourceInfo:
        return self._source_info
    
    def connect(self, **kwargs) -> bool:
        if self._data_path and not self._data_path.exists():
            raise FileNotFoundError(f"Lab data path not found: {self._data_path}")
        self._connected = True
        return True
    
    def disconnect(self) -> bool:
        self._connected = False
        return True
    
    def fetch(self, query: Any = None, **kwargs) -> List[RawDataRecord]:
        if not self._connected:
            raise RuntimeError("Not connected to lab data source")
        
        patient_id = kwargs.get("patient_id")
        test_type = kwargs.get("test_type")
        limit = kwargs.get("limit", 100)
        
        records = []
        
        if self._data_path:
            records = self._fetch_from_files(patient_id, test_type, limit)
        
        return records
    
    def _fetch_from_files(
        self,
        patient_id: Optional[str] = None,
        test_type: Optional[str] = None,
        limit: int = 100,
    ) -> List[RawDataRecord]:
        records = []
        
        patterns = ["*.csv", "*.xlsx", "*.xls", "*.json"]
        files = []
        for pattern in patterns:
            files.extend(list(self._data_path.rglob(pattern)))
        
        count = 0
        for file_path in files:
            if count >= limit:
                break
            
            try:
                if file_path.suffix == ".csv":
                    df = pd.read_csv(file_path)
                elif file_path.suffix in [".xlsx", ".xls"]:
                    df = pd.read_excel(file_path)
                elif file_path.suffix == ".json":
                    df = pd.read_json(file_path)
                else:
                    continue
                
                for idx, row in df.iterrows():
                    if count >= limit:
                        break
                    
                    content = row.to_dict()
                    record = RawDataRecord(
                        record_id=f"{file_path.stem}_{idx}",
                        patient_id=patient_id or content.get("patient_id", "unknown"),
                        source_info=self._source_info,
                        raw_content=content,
                        timestamp=datetime.fromtimestamp(file_path.stat().st_mtime)
                    )
                    records.append(record)
                    count += 1
                
            except Exception as e:
                print(f"Error reading {file_path}: {e}")
                continue
        
        return records
    
    def validate(self, record: RawDataRecord) -> bool:
        if not record.raw_content:
            return False
        
        if isinstance(record.raw_content, dict):
            required_keys = ["test_name", "value"]
            return any(key in record.raw_content for key in required_keys)
        
        return False
    
    def parse_to_lab_report(
        self,
        record: RawDataRecord,
    ) -> LabReport:
        content = record.raw_content
        if not isinstance(content, dict):
            raise ValueError("Raw content must be a dictionary for lab report parsing")
        
        test_results = []
        
        if "test_results" in content:
            for test_data in content["test_results"]:
                test_result = self._parse_single_test(test_data)
                test_results.append(test_result)
        else:
            test_result = self._parse_single_test(content)
            test_results.append(test_result)
        
        return LabReport(
            report_id=record.record_id,
            patient_id=record.patient_id,
            lab_name=content.get("lab_name", ""),
            order_date=self._parse_datetime(content.get("order_date")),
            collected_date=self._parse_datetime(content.get("collected_date")),
            reported_date=self._parse_datetime(content.get("reported_date")),
            test_results=test_results,
            specimen_type=content.get("specimen_type", ""),
            ordering_physician=content.get("ordering_physician", ""),
            clinical_diagnosis=content.get("clinical_diagnosis", ""),
            comments=content.get("comments", ""),
            metadata=record.metadata
        )
    
    def _parse_single_test(self, test_data: Dict[str, Any]) -> LabTestResult:
        test_name = test_data.get("test_name", "")
        test_code = test_data.get("test_code", "")
        value = test_data.get("value")
        unit = test_data.get("unit", "")
        reference_range = test_data.get("reference_range", "")
        is_abnormal = bool(test_data.get("is_abnormal", False))
        is_critical = bool(test_data.get("is_critical", False))
        comment = test_data.get("comment")
        
        if isinstance(value, str):
            value = value.strip()
            if value == "":
                value = None
            else:
                try:
                    value = float(value)
                except ValueError:
                    pass
        
        if not is_abnormal and isinstance(value, float) and reference_range:
            check_result = self._normalizer.check_abnormal(value, reference_range)
            is_abnormal = check_result["is_abnormal"]
        
        status = LabTestStatus.COMPLETED
        if is_critical:
            status = LabTestStatus.CRITICAL
        
        return LabTestResult(
            test_name=test_name,
            test_code=test_code,
            value=value,
            unit=unit,
            reference_range=reference_range,
            status=status,
            is_abnormal=is_abnormal,
            is_critical=is_critical,
            comment=comment,
            performed_at=self._parse_datetime(test_data.get("performed_at"))
        )
    
    def _parse_datetime(self, dt_value: Any) -> Optional[datetime]:
        if dt_value is None:
            return None
        if isinstance(dt_value, datetime):
            return dt_value
        if isinstance(dt_value, str):
            try:
                return pd.to_datetime(dt_value).to_pydatetime()
            except Exception:
                return None
        return None

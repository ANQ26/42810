from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from .base_access import BaseDataAccess, DataSourceInfo, DataSourceType, DataType, RawDataRecord


class VitalSignType(Enum):
    HEART_RATE = "heart_rate"
    BLOOD_PRESSURE = "blood_pressure"
    RESPIRATORY_RATE = "respiratory_rate"
    TEMPERATURE = "temperature"
    SPO2 = "spo2"
    ECG = "ecg"
    GLUCOSE = "glucose"
    WEIGHT = "weight"
    ACTIVITY = "activity"
    SLEEP = "sleep"


@dataclass
class VitalSignsReading:
    reading_id: str
    timestamp: datetime
    vital_type: VitalSignType
    value: Union[float, str, Dict[str, float]]
    unit: str
    device_id: str
    device_type: str
    is_valid: bool = True
    anomaly_score: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class VitalSignsTimeSeries:
    series_id: str
    patient_id: str
    vital_type: VitalSignType
    readings: List[VitalSignsReading] = field(default_factory=list)
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    sampling_interval_seconds: Optional[int] = None
    device_info: Dict[str, Any] = field(default_factory=dict)


class VitalSignsParser:
    
    VITAL_SIGN_CONFIG = {
        VitalSignType.HEART_RATE: {
            "unit": "bpm",
            "normal_range": (60, 100),
            "critical_low": 40,
            "critical_high": 180,
        },
        VitalSignType.BLOOD_PRESSURE: {
            "unit": "mmHg",
            "systolic_normal_range": (90, 140),
            "diastolic_normal_range": (60, 90),
        },
        VitalSignType.RESPIRATORY_RATE: {
            "unit": "breaths/min",
            "normal_range": (12, 20),
        },
        VitalSignType.TEMPERATURE: {
            "unit": "°C",
            "normal_range": (36.5, 37.5),
            "critical_low": 35.0,
            "critical_high": 38.5,
        },
        VitalSignType.SPO2: {
            "unit": "%",
            "normal_range": (95, 100),
            "critical_low": 90,
        },
        VitalSignType.ECG: {
            "unit": "mV",
            "sampling_rate": 250,
        },
        VitalSignType.GLUCOSE: {
            "unit": "mg/dL",
            "normal_range": (70, 140),
            "critical_low": 50,
            "critical_high": 300,
        },
        VitalSignType.WEIGHT: {
            "unit": "kg",
        },
        VitalSignType.ACTIVITY: {
            "unit": "steps",
        },
        VitalSignType.SLEEP: {
            "unit": "hours",
        },
    }
    
    def parse_single_reading(
        self,
        data: Dict[str, Any],
        vital_type: Optional[VitalSignType] = None,
    ) -> VitalSignsReading:
        if vital_type is None:
            vital_type_str = data.get("vital_type", data.get("type", ""))
            if vital_type_str:
                try:
                    vital_type = VitalSignType(vital_type_str.lower())
                except ValueError:
                    pass
        
        if vital_type is None:
            vital_type = VitalSignType.HEART_RATE
        
        value = data.get("value", data.get("reading"))
        timestamp = data.get("timestamp", data.get("time"))
        
        if isinstance(timestamp, str):
            timestamp = pd.to_datetime(timestamp).to_pydatetime()
        elif timestamp is None:
            timestamp = datetime.now()
        
        config = self.VITAL_SIGN_CONFIG.get(vital_type, {})
        unit = data.get("unit", config.get("unit", ""))
        
        is_valid = data.get("is_valid", True)
        anomaly_score = data.get("anomaly_score")
        
        if isinstance(value, (int, float)) and "normal_range" in config:
            low, high = config["normal_range"]
            if value < (low * 0.5) or value > (high * 2):
                is_valid = False
        
        return VitalSignsReading(
            reading_id=data.get("reading_id", data.get("id", "")),
            timestamp=timestamp,
            vital_type=vital_type,
            value=value,
            unit=unit,
            device_id=data.get("device_id", ""),
            device_type=data.get("device_type", ""),
            is_valid=is_valid,
            anomaly_score=anomaly_score,
            metadata={k: v for k, v in data.items() if k not in [
                "reading_id", "id", "timestamp", "time", "vital_type", "type",
                "value", "reading", "unit", "device_id", "device_type",
                "is_valid", "anomaly_score"
            ]}
        )
    
    def parse_time_series(
        self,
        data: List[Dict[str, Any]],
        vital_type: Optional[VitalSignType] = None,
        patient_id: str = "unknown",
    ) -> VitalSignsTimeSeries:
        readings = [self.parse_single_reading(d, vital_type) for d in data]
        
        if readings:
            readings.sort(key=lambda x: x.timestamp)
            start_time = readings[0].timestamp
            end_time = readings[-1].timestamp
            
            if len(readings) > 1:
                intervals = []
                for i in range(1, len(readings)):
                    delta = readings[i].timestamp - readings[i-1].timestamp
                    intervals.append(delta.total_seconds())
                if intervals:
                    sampling_interval = int(np.median(intervals))
                else:
                    sampling_interval = None
            else:
                sampling_interval = None
        else:
            start_time = None
            end_time = None
            sampling_interval = None
        
        detected_vital_type = readings[0].vital_type if readings else (vital_type or VitalSignType.HEART_RATE)
        
        return VitalSignsTimeSeries(
            series_id=f"series_{datetime.now().timestamp()}",
            patient_id=patient_id,
            vital_type=detected_vital_type,
            readings=readings,
            start_time=start_time,
            end_time=end_time,
            sampling_interval_seconds=sampling_interval,
        )
    
    def check_anomaly(
        self,
        reading: VitalSignsReading,
    ) -> Dict[str, Any]:
        config = self.VITAL_SIGN_CONFIG.get(reading.vital_type, {})
        
        is_anomaly = False
        anomaly_type = None
        severity = "low"
        
        if isinstance(reading.value, (int, float)):
            value = float(reading.value)
            
            if "normal_range" in config:
                low, high = config["normal_range"]
                
                if "critical_low" in config and value < config["critical_low"]:
                    is_anomaly = True
                    anomaly_type = "critical_low"
                    severity = "high"
                elif "critical_high" in config and value > config["critical_high"]:
                    is_anomaly = True
                    anomaly_type = "critical_high"
                    severity = "high"
                elif value < low:
                    is_anomaly = True
                    anomaly_type = "low"
                    severity = "medium"
                elif value > high:
                    is_anomaly = True
                    anomaly_type = "high"
                    severity = "medium"
        
        return {
            "is_anomaly": is_anomaly,
            "anomaly_type": anomaly_type,
            "severity": severity,
            "reading_value": reading.value,
            "normal_range": config.get("normal_range"),
        }
    
    def aggregate_statistics(
        self,
        time_series: VitalSignsTimeSeries,
    ) -> Dict[str, Any]:
        if not time_series.readings:
            return {}
        
        valid_readings = [r for r in time_series.readings if r.is_valid]
        
        if not valid_readings:
            return {}
        
        values = []
        for r in valid_readings:
            if isinstance(r.value, (int, float)):
                values.append(float(r.value))
            elif isinstance(r.value, dict):
                for v in r.value.values():
                    if isinstance(v, (int, float)):
                        values.append(float(v))
        
        if not values:
            return {}
        
        values = np.array(values)
        
        anomalies = [self.check_anomaly(r) for r in valid_readings]
        anomaly_count = sum(1 for a in anomalies if a["is_anomaly"])
        
        return {
            "count": len(valid_readings),
            "min": float(values.min()),
            "max": float(values.max()),
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "std": float(values.std()),
            "q25": float(np.percentile(values, 25)),
            "q75": float(np.percentile(values, 75)),
            "anomaly_count": anomaly_count,
            "anomaly_ratio": anomaly_count / len(valid_readings) if valid_readings else 0,
            "time_range_hours": (
                (time_series.end_time - time_series.start_time).total_seconds() / 3600
                if time_series.start_time and time_series.end_time
                else None
            ),
        }


class WearableAccess(BaseDataAccess):
    
    def __init__(
        self,
        source_name: str = "Wearable Device Data",
        source_id: str = "wearable_main",
        data_path: Optional[Path] = None,
    ):
        self._source_info = DataSourceInfo(
            source_id=source_id,
            source_name=source_name,
            source_type=DataSourceType.WEARABLE,
            data_type=DataType.TIME_SERIES,
            description="Wearable device data including vital signs, activity, sleep"
        )
        self._data_path = data_path
        self._connected = False
        self._parser = VitalSignsParser()
    
    @property
    def source_info(self) -> DataSourceInfo:
        return self._source_info
    
    def connect(self, **kwargs) -> bool:
        if self._data_path and not self._data_path.exists():
            raise FileNotFoundError(f"Wearable data path not found: {self._data_path}")
        self._connected = True
        return True
    
    def disconnect(self) -> bool:
        self._connected = False
        return True
    
    def fetch(self, query: Any = None, **kwargs) -> List[RawDataRecord]:
        if not self._connected:
            raise RuntimeError("Not connected to wearable data source")
        
        patient_id = kwargs.get("patient_id")
        vital_type = kwargs.get("vital_type")
        limit = kwargs.get("limit", 100)
        
        records = []
        
        if self._data_path:
            records = self._fetch_from_files(patient_id, vital_type, limit)
        
        return records
    
    def _fetch_from_files(
        self,
        patient_id: Optional[str] = None,
        vital_type: Optional[str] = None,
        limit: int = 100,
    ) -> List[RawDataRecord]:
        records = []
        
        patterns = ["*.csv", "*.json"]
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
                    data_list = df.to_dict("records")
                elif file_path.suffix == ".json":
                    import json
                    with open(file_path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    if isinstance(data, list):
                        data_list = data
                    elif isinstance(data, dict):
                        data_list = [data]
                    else:
                        continue
                else:
                    continue
                
                for idx, data_point in enumerate(data_list):
                    if count >= limit:
                        break
                    
                    record = RawDataRecord(
                        record_id=f"{file_path.stem}_{idx}",
                        patient_id=patient_id or data_point.get("patient_id", "unknown"),
                        source_info=self._source_info,
                        raw_content=data_point,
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
            required_keys = ["timestamp", "value", "vital_type"]
            return any(key in record.raw_content for key in required_keys)
        
        return False
    
    def parse_to_time_series(
        self,
        records: List[RawDataRecord],
        patient_id: str = "unknown",
    ) -> VitalSignsTimeSeries:
        data_list = []
        for record in records:
            if isinstance(record.raw_content, dict):
                data_list.append(record.raw_content)
        
        return self._parser.parse_time_series(data_list, patient_id=patient_id)

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Union


class DataSourceType(Enum):
    EHR = "ehr"
    IMAGE = "image"
    LAB = "lab"
    WEARABLE = "wearable"
    GENOMIC = "genomic"
    PATIENT_SURVEY = "patient_survey"


class DataType(Enum):
    STRUCTURED = "structured"
    TEXT = "text"
    IMAGE = "image"
    VIDEO = "video"
    TIME_SERIES = "time_series"
    GENOMIC = "genomic"


@dataclass
class DataSourceInfo:
    source_id: str
    source_name: str
    source_type: DataSourceType
    data_type: DataType
    description: str = ""
    version: str = "1.0"
    created_at: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RawDataRecord:
    record_id: str
    patient_id: str
    source_info: DataSourceInfo
    raw_content: Union[str, bytes, Dict[str, Any]]
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    data_hash: Optional[str] = None


class BaseDataAccess(ABC):
    
    @abstractmethod
    def connect(self, **kwargs) -> bool:
        pass
    
    @abstractmethod
    def disconnect(self) -> bool:
        pass
    
    @abstractmethod
    def fetch(self, query: Any = None, **kwargs) -> List[RawDataRecord]:
        pass
    
    @abstractmethod
    def validate(self, record: RawDataRecord) -> bool:
        pass
    
    @property
    @abstractmethod
    def source_info(self) -> DataSourceInfo:
        pass

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd

from .base_access import BaseDataAccess, DataSourceInfo, DataSourceType, DataType, RawDataRecord


@dataclass
class EHRSection:
    section_name: str
    content: str
    timestamp: Optional[datetime] = None
    author: Optional[str] = None


@dataclass
class EHRDocument:
    document_id: str
    patient_id: str
    document_type: str
    sections: List[EHRSection] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)


class EHRParser:
    
    SECTION_PATTERNS = {
        "demographics": r"(?:患者信息|人口学信息|Demographics)[：:]\s*([\s\S]*?)(?=\n\n\w|$)",
        "chief_complaint": r"(?:主诉|Chief Complaint)[：:]\s*([\s\S]*?)(?=\n\n\w|$)",
        "history_present_illness": r"(?:现病史|History of Present Illness)[：:]\s*([\s\S]*?)(?=\n\n\w|$)",
        "past_medical_history": r"(?:既往史|Past Medical History)[：:]\s*([\s\S]*?)(?=\n\n\w|$)",
        "medications": r"(?:用药| Medications)[：:]\s*([\s\S]*?)(?=\n\n\w|$)",
        "allergies": r"(?:过敏史|Allergies)[：:]\s*([\s\S]*?)(?=\n\n\w|$)",
        "physical_exam": r"(?:体格检查|Physical Exam)[：:]\s*([\s\S]*?)(?=\n\n\w|$)",
        "diagnosis": r"(?:诊断|Diagnosis)[：:]\s*([\s\S]*?)(?=\n\n\w|$)",
        "plan": r"(?:诊疗计划|Plan)[：:]\s*([\s\S]*?)(?=\n\n\w|$)",
    }
    
    def parse_text(self, text: str) -> List[EHRSection]:
        sections = []
        for section_name, pattern in self.SECTION_PATTERNS.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                content = match.group(1).strip()
                if content:
                    sections.append(EHRSection(
                        section_name=section_name,
                        content=content
                    ))
        
        if not sections:
            sections.append(EHRSection(
                section_name="unstructured",
                content=text.strip()
            ))
        
        return sections
    
    def parse_json(self, json_data: Dict[str, Any]) -> List[EHRSection]:
        sections = []
        for key, value in json_data.items():
            if isinstance(value, str):
                sections.append(EHRSection(
                    section_name=key.lower().replace(" ", "_"),
                    content=value
                ))
            elif isinstance(value, (int, float)):
                sections.append(EHRSection(
                    section_name=key.lower().replace(" ", "_"),
                    content=str(value)
                ))
        return sections
    
    def extract_structured_fields(self, sections: List[EHRSection]) -> Dict[str, Any]:
        fields = {}
        
        for section in sections:
            if section.section_name == "demographics":
                fields.update(self._parse_demographics(section.content))
            elif section.section_name == "diagnosis":
                fields["diagnoses"] = self._parse_diagnosis(section.content)
            elif section.section_name == "medications":
                fields["medications"] = self._parse_medications(section.content)
        
        return fields
    
    def _parse_demographics(self, content: str) -> Dict[str, Any]:
        demographics = {}
        
        age_match = re.search(r"年龄[：:]\s*(\d+)", content)
        if age_match:
            demographics["age"] = int(age_match.group(1))
        
        gender_match = re.search(r"(?:性别|Gender)[：:]\s*(男|女|男|女|Male|Female)", content, re.IGNORECASE)
        if gender_match:
            demographics["gender"] = gender_match.group(1).lower()
        
        return demographics
    
    def _parse_diagnosis(self, content: str) -> List[str]:
        diagnoses = [d.strip() for d in re.split(r"[；;、，,\n]+", content) if d.strip()]
        return diagnoses
    
    def _parse_medications(self, content: str) -> List[Dict[str, str]]:
        medications = []
        lines = content.strip().split("\n")
        for line in lines:
            if line.strip():
                medications.append({"name": line.strip(), "original_text": line})
        return medications


class EHRAccess(BaseDataAccess):
    
    def __init__(
        self,
        source_name: str = "Electronic Health Records",
        source_id: str = "ehr_main",
        data_path: Optional[Path] = None,
    ):
        self._source_info = DataSourceInfo(
            source_id=source_id,
            source_name=source_name,
            source_type=DataSourceType.EHR,
            data_type=DataType.TEXT,
            description="Electronic Health Records including patient history, diagnoses, medications"
        )
        self._data_path = data_path
        self._connected = False
        self._parser = EHRParser()
    
    @property
    def source_info(self) -> DataSourceInfo:
        return self._source_info
    
    def connect(self, **kwargs) -> bool:
        if self._data_path and not self._data_path.exists():
            raise FileNotFoundError(f"EHR data path not found: {self._data_path}")
        self._connected = True
        return True
    
    def disconnect(self) -> bool:
        self._connected = False
        return True
    
    def fetch(self, query: Any = None, **kwargs) -> List[RawDataRecord]:
        if not self._connected:
            raise RuntimeError("Not connected to EHR data source")
        
        patient_id = kwargs.get("patient_id")
        document_type = kwargs.get("document_type")
        limit = kwargs.get("limit", 100)
        
        records = []
        
        if self._data_path:
            records = self._fetch_from_files(patient_id, document_type, limit)
        
        return records
    
    def _fetch_from_files(
        self,
        patient_id: Optional[str] = None,
        document_type: Optional[str] = None,
        limit: int = 100,
    ) -> List[RawDataRecord]:
        records = []
        
        if self._data_path.is_file():
            files = [self._data_path]
        else:
            files = list(self._data_path.rglob("*.txt")) + list(self._data_path.rglob("*.json"))
        
        count = 0
        for file_path in files:
            if count >= limit:
                break
            
            try:
                if file_path.suffix == ".json":
                    with open(file_path, "r", encoding="utf-8") as f:
                        content = json.load(f)
                else:
                    with open(file_path, "r", encoding="utf-8") as f:
                        content = f.read()
                
                record = RawDataRecord(
                    record_id=file_path.stem,
                    patient_id=patient_id or "unknown",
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
        
        if isinstance(record.raw_content, str):
            return len(record.raw_content.strip()) > 0
        
        if isinstance(record.raw_content, dict):
            return len(record.raw_content) > 0
        
        return False
    
    def parse_to_document(self, record: RawDataRecord) -> EHRDocument:
        sections = []
        
        if isinstance(record.raw_content, str):
            sections = self._parser.parse_text(record.raw_content)
        elif isinstance(record.raw_content, dict):
            sections = self._parser.parse_json(record.raw_content)
        
        return EHRDocument(
            document_id=record.record_id,
            patient_id=record.patient_id,
            document_type="EHR",
            sections=sections,
            created_at=record.timestamp,
            metadata=record.metadata
        )

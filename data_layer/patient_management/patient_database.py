from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Union
from uuid import uuid4

from .patient_record import (
    PatientRecord, MedicalRecord, VisitRecord, DiagnosisRecord,
    Allergy, Medication, Procedure, Gender, RecordStatus
)


class QueryOperator(Enum):
    EQ = "eq"
    NE = "ne"
    GT = "gt"
    GTE = "gte"
    LT = "lt"
    LTE = "lte"
    CONTAINS = "contains"
    STARTS_WITH = "starts_with"
    ENDS_WITH = "ends_with"
    IN = "in"
    NOT_IN = "not_in"
    BETWEEN = "between"


@dataclass
class QueryCondition:
    field: str
    operator: QueryOperator
    value: Any
    case_sensitive: bool = True


@dataclass
class PatientQuery:
    conditions: List[QueryCondition] = field(default_factory=list)
    logical_operator: str = "AND"
    sort_by: Optional[str] = None
    sort_order: str = "ASC"
    limit: Optional[int] = None
    offset: int = 0
    
    def add_condition(
        self,
        field: str,
        operator: QueryOperator,
        value: Any,
        case_sensitive: bool = True,
    ) -> "PatientQuery":
        self.conditions.append(QueryCondition(
            field=field,
            operator=operator,
            value=value,
            case_sensitive=case_sensitive
        ))
        return self
    
    def where(self, field: str, value: Any) -> "PatientQuery":
        return self.add_condition(field, QueryOperator.EQ, value)
    
    def where_gt(self, field: str, value: Any) -> "PatientQuery":
        return self.add_condition(field, QueryOperator.GT, value)
    
    def where_gte(self, field: str, value: Any) -> "PatientQuery":
        return self.add_condition(field, QueryOperator.GTE, value)
    
    def where_lt(self, field: str, value: Any) -> "PatientQuery":
        return self.add_condition(field, QueryOperator.LT, value)
    
    def where_lte(self, field: str, value: Any) -> "PatientQuery":
        return self.add_condition(field, QueryOperator.LTE, value)
    
    def where_contains(self, field: str, value: str, case_sensitive: bool = False) -> "PatientQuery":
        return self.add_condition(field, QueryOperator.CONTAINS, value, case_sensitive)
    
    def where_in(self, field: str, values: List[Any]) -> "PatientQuery":
        return self.add_condition(field, QueryOperator.IN, values)
    
    def where_between(self, field: str, low: Any, high: Any) -> "PatientQuery":
        return self.add_condition(field, QueryOperator.BETWEEN, (low, high))
    
    def order_by(self, field: str, ascending: bool = True) -> "PatientQuery":
        self.sort_by = field
        self.sort_order = "ASC" if ascending else "DESC"
        return self
    
    def paginate(self, limit: int, offset: int = 0) -> "PatientQuery":
        self.limit = limit
        self.offset = offset
        return self


class PatientDatabase:
    
    def __init__(self):
        self._patients: Dict[str, PatientRecord] = {}
        self._indexes: Dict[str, Dict[Any, List[str]]] = {
            "last_name": {},
            "gender": {},
            "age": {},
            "status": {},
            "diagnosis_code": {},
        }
    
    def create_patient(
        self,
        first_name: str = "",
        last_name: str = "",
        date_of_birth: Optional[datetime] = None,
        gender: Gender = Gender.UNKNOWN,
        **kwargs,
    ) -> PatientRecord:
        patient = PatientRecord()
        patient.demographics.first_name = first_name
        patient.demographics.last_name = last_name
        patient.demographics.date_of_birth = date_of_birth
        patient.demographics.gender = gender
        
        for key, value in kwargs.items():
            if hasattr(patient.demographics, key):
                setattr(patient.demographics, key, value)
        
        self._patients[patient.patient_id] = patient
        self._update_indexes(patient)
        
        return patient
    
    def get_patient(self, patient_id: str) -> Optional[PatientRecord]:
        return self._patients.get(patient_id)
    
    def get_patients(self, query: Optional[PatientQuery] = None) -> List[PatientRecord]:
        if query is None or not query.conditions:
            patients = list(self._patients.values())
        else:
            patients = self._execute_query(query)
        
        if query and query.sort_by:
            patients = self._sort_patients(patients, query.sort_by, query.sort_order)
        
        if query and query.limit:
            start = query.offset
            end = start + query.limit
            patients = patients[start:end]
        
        return patients
    
    def update_patient(
        self,
        patient_id: str,
        updates: Dict[str, Any],
    ) -> Optional[PatientRecord]:
        patient = self._patients.get(patient_id)
        if patient is None:
            return None
        
        for key, value in updates.items():
            if hasattr(patient, key):
                setattr(patient, key, value)
            elif hasattr(patient.demographics, key):
                setattr(patient.demographics, key, value)
        
        patient.updated_at = datetime.now()
        self._update_indexes(patient)
        
        return patient
    
    def delete_patient(self, patient_id: str, soft_delete: bool = True) -> bool:
        patient = self._patients.get(patient_id)
        if patient is None:
            return False
        
        if soft_delete:
            patient.status = RecordStatus.DELETED
            patient.updated_at = datetime.now()
        else:
            self._remove_from_indexes(patient)
            del self._patients[patient_id]
        
        return True
    
    def add_record_to_patient(
        self,
        patient_id: str,
        record: Union[MedicalRecord, VisitRecord, DiagnosisRecord, Allergy, Medication, Procedure],
    ) -> bool:
        patient = self._patients.get(patient_id)
        if patient is None:
            return False
        
        if isinstance(record, MedicalRecord):
            patient.add_medical_record(record)
        elif isinstance(record, VisitRecord):
            patient.add_visit(record)
        elif isinstance(record, DiagnosisRecord):
            patient.add_diagnosis(record)
        elif isinstance(record, Allergy):
            patient.add_allergy(record)
        elif isinstance(record, Medication):
            patient.add_medication(record)
        elif isinstance(record, Procedure):
            patient.add_procedure(record)
        else:
            return False
        
        self._update_indexes(patient)
        return True
    
    def search_patients(
        self,
        search_term: str,
        fields: Optional[List[str]] = None,
    ) -> List[PatientRecord]:
        search_term = search_term.lower()
        fields = fields or ["first_name", "last_name", "email", "phone"]
        
        results = []
        
        for patient in self._patients.values():
            if patient.status == RecordStatus.DELETED:
                continue
            
            matched = False
            
            for field in fields:
                if hasattr(patient.demographics, field):
                    value = str(getattr(patient.demographics, field)).lower()
                    if search_term in value:
                        matched = True
                        break
            
            if matched:
                results.append(patient)
        
        return results
    
    def get_patients_by_diagnosis(
        self,
        diagnosis_code: str,
        include_inactive: bool = False,
    ) -> List[PatientRecord]:
        results = []
        
        for patient in self._patients.values():
            if patient.status == RecordStatus.DELETED:
                continue
            
            for diagnosis in patient.diagnoses:
                if diagnosis.code == diagnosis_code:
                    if diagnosis.is_active or include_inactive:
                        results.append(patient)
                        break
        
        return results
    
    def get_statistics(self) -> Dict[str, Any]:
        total = len(self._patients)
        active = sum(1 for p in self._patients.values() if p.status == RecordStatus.ACTIVE)
        
        gender_stats = {}
        age_stats = {
            "0-17": 0,
            "18-35": 0,
            "36-50": 0,
            "51-65": 0,
            "66+": 0,
            "unknown": 0,
        }
        
        for patient in self._patients.values():
            gender = patient.demographics.gender.value
            gender_stats[gender] = gender_stats.get(gender, 0) + 1
            
            age = patient.demographics.age
            if age is None:
                age_stats["unknown"] += 1
            elif age <= 17:
                age_stats["0-17"] += 1
            elif age <= 35:
                age_stats["18-35"] += 1
            elif age <= 50:
                age_stats["36-50"] += 1
            elif age <= 65:
                age_stats["51-65"] += 1
            else:
                age_stats["66+"] += 1
        
        return {
            "total_patients": total,
            "active_patients": active,
            "inactive_patients": total - active,
            "gender_distribution": gender_stats,
            "age_distribution": age_stats,
        }
    
    def _execute_query(self, query: PatientQuery) -> List[PatientRecord]:
        results = []
        
        for patient in self._patients.values():
            if patient.status == RecordStatus.DELETED:
                continue
            
            matches = []
            for condition in query.conditions:
                match = self._evaluate_condition(patient, condition)
                matches.append(match)
            
            if query.logical_operator == "AND":
                if all(matches):
                    results.append(patient)
            else:
                if any(matches):
                    results.append(patient)
        
        return results
    
    def _evaluate_condition(
        self,
        patient: PatientRecord,
        condition: QueryCondition,
    ) -> bool:
        value = self._get_nested_value(patient, condition.field)
        target = condition.value
        
        if value is None:
            return condition.operator in [QueryOperator.EQ, QueryOperator.NE]
        
        op = condition.operator
        case_sensitive = condition.case_sensitive
        
        if isinstance(value, str) and not case_sensitive:
            value = value.lower()
            if isinstance(target, str):
                target = target.lower()
        
        if op == QueryOperator.EQ:
            return value == target
        elif op == QueryOperator.NE:
            return value != target
        elif op == QueryOperator.GT:
            return value > target
        elif op == QueryOperator.GTE:
            return value >= target
        elif op == QueryOperator.LT:
            return value < target
        elif op == QueryOperator.LTE:
            return value <= target
        elif op == QueryOperator.CONTAINS:
            return isinstance(value, str) and target in value
        elif op == QueryOperator.STARTS_WITH:
            return isinstance(value, str) and value.startswith(target)
        elif op == QueryOperator.ENDS_WITH:
            return isinstance(value, str) and value.endswith(target)
        elif op == QueryOperator.IN:
            return value in target
        elif op == QueryOperator.NOT_IN:
            return value not in target
        elif op == QueryOperator.BETWEEN:
            return target[0] <= value <= target[1]
        
        return False
    
    def _get_nested_value(self, patient: PatientRecord, field: str) -> Any:
        parts = field.split(".")
        current: Any = patient
        
        for part in parts:
            if hasattr(current, part):
                current = getattr(current, part)
            elif isinstance(current, dict) and part in current:
                current = current[part]
            else:
                return None
        
        if isinstance(current, Enum):
            return current.value
        
        return current
    
    def _sort_patients(
        self,
        patients: List[PatientRecord],
        sort_by: str,
        sort_order: str,
    ) -> List[PatientRecord]:
        def get_sort_key(patient: PatientRecord) -> Any:
            value = self._get_nested_value(patient, sort_by)
            if value is None:
                return ("",)
            return (value,)
        
        reverse = sort_order.upper() == "DESC"
        return sorted(patients, key=get_sort_key, reverse=reverse)
    
    def _update_indexes(self, patient: PatientRecord) -> None:
        last_name = patient.demographics.last_name.lower()
        if last_name:
            if last_name not in self._indexes["last_name"]:
                self._indexes["last_name"][last_name] = []
            if patient.patient_id not in self._indexes["last_name"][last_name]:
                self._indexes["last_name"][last_name].append(patient.patient_id)
        
        gender = patient.demographics.gender.value
        if gender not in self._indexes["gender"]:
            self._indexes["gender"][gender] = []
        if patient.patient_id not in self._indexes["gender"][gender]:
            self._indexes["gender"][gender].append(patient.patient_id)
        
        status = patient.status.value
        if status not in self._indexes["status"]:
            self._indexes["status"][status] = []
        if patient.patient_id not in self._indexes["status"][status]:
            self._indexes["status"][status].append(patient.patient_id)
        
        for diagnosis in patient.diagnoses:
            code = diagnosis.code
            if code:
                if code not in self._indexes["diagnosis_code"]:
                    self._indexes["diagnosis_code"][code] = []
                if patient.patient_id not in self._indexes["diagnosis_code"][code]:
                    self._indexes["diagnosis_code"][code].append(patient.patient_id)
    
    def _remove_from_indexes(self, patient: PatientRecord) -> None:
        for index_name, index in self._indexes.items():
            for key, patient_ids in list(index.items()):
                if patient.patient_id in patient_ids:
                    patient_ids.remove(patient.patient_id)
                if not patient_ids:
                    del index[key]

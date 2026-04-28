from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Union
from uuid import uuid4


class Gender(Enum):
    MALE = "male"
    FEMALE = "female"
    OTHER = "other"
    UNKNOWN = "unknown"


class MaritalStatus(Enum):
    SINGLE = "single"
    MARRIED = "married"
    DIVORCED = "divorced"
    WIDOWED = "widowed"
    SEPARATED = "separated"
    UNKNOWN = "unknown"


class BloodType(Enum):
    A_POSITIVE = "A+"
    A_NEGATIVE = "A-"
    B_POSITIVE = "B+"
    B_NEGATIVE = "B-"
    AB_POSITIVE = "AB+"
    AB_NEGATIVE = "AB-"
    O_POSITIVE = "O+"
    O_NEGATIVE = "O-"
    UNKNOWN = "unknown"


class RecordStatus(Enum):
    ACTIVE = "active"
    INACTIVE = "inactive"
    PENDING = "pending"
    ARCHIVED = "archived"
    DELETED = "deleted"


@dataclass
class Demographics:
    first_name: str = ""
    middle_name: str = ""
    last_name: str = ""
    date_of_birth: Optional[datetime] = None
    gender: Gender = Gender.UNKNOWN
    marital_status: MaritalStatus = MaritalStatus.UNKNOWN
    blood_type: BloodType = BloodType.UNKNOWN
    ssn: str = ""
    email: str = ""
    phone: str = ""
    address_line1: str = ""
    address_line2: str = ""
    city: str = ""
    state: str = ""
    postal_code: str = ""
    country: str = ""
    emergency_contact_name: str = ""
    emergency_contact_phone: str = ""
    emergency_contact_relationship: str = ""
    language: str = "en"
    ethnicity: str = ""
    race: str = ""
    
    @property
    def full_name(self) -> str:
        parts = [self.first_name, self.middle_name, self.last_name]
        return " ".join(p for p in parts if p).strip()
    
    @property
    def age(self) -> Optional[int]:
        if self.date_of_birth is None:
            return None
        today = datetime.now()
        years = today.year - self.date_of_birth.year
        if (today.month, today.day) < (self.date_of_birth.month, self.date_of_birth.day):
            years -= 1
        return years


@dataclass
class InsuranceInfo:
    insurance_id: str = ""
    provider_name: str = ""
    policy_number: str = ""
    group_number: str = ""
    plan_type: str = ""
    effective_date: Optional[datetime] = None
    expiration_date: Optional[datetime] = None
    primary_insured_name: str = ""
    primary_insured_relationship: str = ""
    copay_amount: Optional[float] = None
    deductible_amount: Optional[float] = None


@dataclass
class Allergy:
    allergy_id: str = field(default_factory=lambda: str(uuid4()))
    substance: str = ""
    reaction: str = ""
    severity: str = "mild"
    onset_date: Optional[datetime] = None
    is_active: bool = True
    notes: str = ""


@dataclass
class Medication:
    medication_id: str = field(default_factory=lambda: str(uuid4()))
    name: str = ""
    generic_name: str = ""
    dosage: str = ""
    frequency: str = ""
    route: str = ""
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    is_active: bool = True
    prescribed_by: str = ""
    indication: str = ""
    notes: str = ""


@dataclass
class Procedure:
    procedure_id: str = field(default_factory=lambda: str(uuid4()))
    code: str = ""
    name: str = ""
    date: Optional[datetime] = None
    performer: str = ""
    facility: str = ""
    outcome: str = ""
    notes: str = ""


@dataclass
class FamilyHistory:
    condition: str = ""
    relationship: str = ""
    age_at_diagnosis: Optional[int] = None
    notes: str = ""


@dataclass
class SocialHistory:
    smoking_status: str = ""
    smoking_pack_years: Optional[float] = None
    alcohol_use: str = ""
    alcohol_frequency: str = ""
    illicit_drug_use: str = ""
    occupation: str = ""
    exercise_frequency: str = ""
    diet_type: str = ""
    sexual_orientation: str = ""
    sexual_activity: str = ""


@dataclass
class DiagnosisRecord:
    diagnosis_id: str = field(default_factory=lambda: str(uuid4()))
    code: str = ""
    code_system: str = "ICD-10"
    name: str = ""
    onset_date: Optional[datetime] = None
    resolved_date: Optional[datetime] = None
    is_active: bool = True
    is_primary: bool = False
    severity: str = ""
    stage: str = ""
    confirmed_by: str = ""
    confirmation_date: Optional[datetime] = None
    notes: str = ""
    status: RecordStatus = RecordStatus.ACTIVE


@dataclass
class VisitRecord:
    visit_id: str = field(default_factory=lambda: str(uuid4()))
    visit_type: str = ""
    visit_date: Optional[datetime] = None
    check_in_time: Optional[datetime] = None
    check_out_time: Optional[datetime] = None
    provider_name: str = ""
    provider_id: str = ""
    facility: str = ""
    department: str = ""
    reason_for_visit: str = ""
    chief_complaint: str = ""
    status: RecordStatus = RecordStatus.ACTIVE
    
    @property
    def duration_minutes(self) -> Optional[int]:
        if self.check_in_time and self.check_out_time:
            delta = self.check_out_time - self.check_in_time
            return int(delta.total_seconds() / 60)
        return None


@dataclass
class MedicalRecord:
    record_id: str = field(default_factory=lambda: str(uuid4()))
    patient_id: str = ""
    visit_id: Optional[str] = None
    record_type: str = ""
    record_date: Optional[datetime] = None
    content: str = ""
    structured_content: Dict[str, Any] = field(default_factory=dict)
    author: str = ""
    author_id: str = ""
    reviewed_by: str = ""
    reviewed_date: Optional[datetime] = None
    status: RecordStatus = RecordStatus.ACTIVE
    is_verified: bool = False
    verified_by: str = ""
    verified_date: Optional[datetime] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    
    def add_content(self, key: str, value: Any) -> None:
        self.structured_content[key] = value
        self.updated_at = datetime.now()


@dataclass
class PatientRecord:
    patient_id: str = field(default_factory=lambda: str(uuid4()))
    demographics: Demographics = field(default_factory=Demographics)
    insurance_info: Optional[InsuranceInfo] = None
    
    allergies: List[Allergy] = field(default_factory=list)
    medications: List[Medication] = field(default_factory=list)
    diagnoses: List[DiagnosisRecord] = field(default_factory=list)
    procedures: List[Procedure] = field(default_factory=list)
    visits: List[VisitRecord] = field(default_factory=list)
    medical_records: List[MedicalRecord] = field(default_factory=list)
    
    family_history: List[FamilyHistory] = field(default_factory=list)
    social_history: Optional[SocialHistory] = None
    
    status: RecordStatus = RecordStatus.ACTIVE
    is_deceased: bool = False
    date_of_death: Optional[datetime] = None
    cause_of_death: str = ""
    
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def add_allergy(self, allergy: Allergy) -> None:
        self.allergies.append(allergy)
        self.updated_at = datetime.now()
    
    def add_medication(self, medication: Medication) -> None:
        self.medications.append(medication)
        self.updated_at = datetime.now()
    
    def add_diagnosis(self, diagnosis: DiagnosisRecord) -> None:
        self.diagnoses.append(diagnosis)
        self.updated_at = datetime.now()
    
    def add_procedure(self, procedure: Procedure) -> None:
        self.procedures.append(procedure)
        self.updated_at = datetime.now()
    
    def add_visit(self, visit: VisitRecord) -> None:
        self.visits.append(visit)
        self.updated_at = datetime.now()
    
    def add_medical_record(self, record: MedicalRecord) -> None:
        record.patient_id = self.patient_id
        self.medical_records.append(record)
        self.updated_at = datetime.now()
    
    def get_active_diagnoses(self) -> List[DiagnosisRecord]:
        return [d for d in self.diagnoses if d.is_active and d.status == RecordStatus.ACTIVE]
    
    def get_active_medications(self) -> List[Medication]:
        return [m for m in self.medications if m.is_active]
    
    def get_active_allergies(self) -> List[Allergy]:
        return [a for a in self.allergies if a.is_active]
    
    def get_recent_visits(self, n: int = 10) -> List[VisitRecord]:
        sorted_visits = sorted(
            [v for v in self.visits if v.visit_date],
            key=lambda x: x.visit_date,
            reverse=True
        )
        return sorted_visits[:n]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "patient_id": self.patient_id,
            "demographics": {
                "first_name": self.demographics.first_name,
                "last_name": self.demographics.last_name,
                "date_of_birth": self.demographics.date_of_birth.isoformat() if self.demographics.date_of_birth else None,
                "gender": self.demographics.gender.value,
                "age": self.demographics.age,
            },
            "diagnoses_count": len(self.diagnoses),
            "medications_count": len(self.medications),
            "allergies_count": len(self.allergies),
            "visits_count": len(self.visits),
            "status": self.status.value,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }

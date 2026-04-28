from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Union
from uuid import uuid4


class PHICategory(Enum):
    NAMES = "names"
    DATES = "dates"
    PHONE_NUMBERS = "phone_numbers"
    EMAILS = "emails"
    ADDRESSES = "addresses"
    SSN = "ssn"
    MEDICAL_RECORD_NUMBERS = "medical_record_numbers"
    HEALTH_PLAN_NUMBERS = "health_plan_numbers"
    ACCOUNT_NUMBERS = "account_numbers"
    LICENSE_NUMBERS = "license_numbers"
    VEHICLE_IDS = "vehicle_ids"
    DEVICE_IDS = "device_ids"
    URLs = "urls"
    IP_ADDRESSES = "ip_addresses"
    BIOMETRICS = "biometrics"
    PHOTOS = "photos"
    OTHER_IDENTIFIERS = "other_identifiers"


class DeIdentificationMethod(Enum):
    REMOVAL = "removal"
    MASKING = "masking"
    PSEUDONYMIZATION = "pseudonymization"
    AGGREGATION = "aggregation"
    DATE_SHIFTING = "date_shifting"
    SUPPRESSION = "suppression"


class BreachSeverity(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class NotificationStatus(Enum):
    PENDING = "pending"
    SENT = "sent"
    ACKNOWLEDGED = "acknowledged"
    ESCALATED = "escalated"


@dataclass
class PHIRecord:
    record_id: str = field(default_factory=lambda: str(uuid4()))
    phi_category: PHICategory = PHICategory.OTHER_IDENTIFIERS
    original_value: str = ""
    deidentified_value: Optional[str] = None
    deidentification_method: Optional[DeIdentificationMethod] = None
    
    patient_id: str = ""
    resource_type: str = ""
    resource_id: str = ""
    
    is_encrypted: bool = False
    encryption_key_id: str = ""
    
    access_count: int = 0
    last_accessed_at: Optional[datetime] = None
    last_accessed_by: str = ""
    
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    
    audit_trail: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class DeIdentificationResult:
    success: bool = True
    deidentified_data: Optional[Dict[str, Any]] = None
    phi_identifiers: List[Dict[str, Any]] = field(default_factory=list)
    methods_used: List[str] = field(default_factory=list)
    risk_assessment: str = ""
    warnings: List[str] = field(default_factory=list)


@dataclass
class BreachRecord:
    breach_id: str = field(default_factory=lambda: str(uuid4()))
    
    discovered_at: datetime = field(default_factory=datetime.now)
    occurrence_start: Optional[datetime] = None
    occurrence_end: Optional[datetime] = None
    
    severity: BreachSeverity = BreachSeverity.MEDIUM
    
    description: str = ""
    root_cause: str = ""
    
    affected_patients: int = 0
    affected_patient_ids: List[str] = field(default_factory=list)
    
    phi_types_affected: List[PHICategory] = field(default_factory=list)
    
    is_encrypted_at_rest: bool = False
    is_encrypted_in_transit: bool = False
    
    containment_actions: List[str] = field(default_factory=list)
    remediation_actions: List[str] = field(default_factory=list)
    
    notification_status: NotificationStatus = NotificationStatus.PENDING
    notifications_sent_at: Optional[datetime] = None
    hhs_notified: bool = False
    media_notified: bool = False
    
    status: str = "under_investigation"
    closed_at: Optional[datetime] = None
    
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)


@dataclass
class BusinessAssociateAgreement:
    agreement_id: str = field(default_factory=lambda: str(uuid4()))
    ba_name: str = ""
    ba_contact: str = ""
    ba_role: str = ""
    
    effective_date: datetime = field(default_factory=datetime.now)
    expiration_date: Optional[datetime] = None
    
    permitted_uses: List[str] = field(default_factory=list)
    restrictions: List[str] = field(default_factory=list)
    
    breach_notification_days: int = 60
    termination_conditions: List[str] = field(default_factory=list)
    
    is_active: bool = True
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)


class PHIHandler:
    
    PHI_PATTERNS = {
        PHICategory.SSN: [
            r'\b\d{3}[-\s]?\d{2}[-\s]?\d{4}\b',
        ],
        PHICategory.PHONE_NUMBERS: [
            r'\b(\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b',
        ],
        PHICategory.EMAILS: [
            r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
        ],
        PHICategory.DATES: [
            r'\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b',
            r'\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b',
        ],
        PHICategory.URLs: [
            r'https?://[^\s]+',
        ],
        PHICategory.IP_ADDRESSES: [
            r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b',
        ],
    }
    
    def __init__(self):
        self._phi_records: Dict[str, PHIRecord] = {}
        self._pseudonym_map: Dict[str, str] = {}
        self._reverse_pseudonym_map: Dict[str, str] = {}
    
    def detect_phi(self, text: str) -> List[Dict[str, Any]]:
        import re
        
        detected = []
        
        for category, patterns in self.PHI_PATTERNS.items():
            for pattern in patterns:
                matches = re.finditer(pattern, text, re.IGNORECASE)
                for match in matches:
                    detected.append({
                        "category": category.value,
                        "value": match.group(),
                        "start": match.start(),
                        "end": match.end(),
                    })
        
        detected.sort(key=lambda x: x["start"])
        
        merged = []
        last_end = -1
        
        for item in detected:
            if item["start"] > last_end:
                merged.append(item)
                last_end = item["end"]
        
        return merged
    
    def mask_value(self, value: str, mask_char: str = "*") -> str:
        if len(value) <= 4:
            return mask_char * len(value)
        
        visible_start = 2
        visible_end = 2
        
        return (
            value[:visible_start]
            + mask_char * (len(value) - visible_start - visible_end)
            + value[-visible_end:]
        )
    
    def pseudonymize(
        self,
        original_value: str,
        prefix: str = "PAT",
    ) -> str:
        if original_value in self._pseudonym_map:
            return self._pseudonym_map[original_value]
        
        pseudonym = f"{prefix}_{str(uuid4())[:8]}"
        
        while pseudonym in self._reverse_pseudonym_map:
            pseudonym = f"{prefix}_{str(uuid4())[:8]}"
        
        self._pseudonym_map[original_value] = pseudonym
        self._reverse_pseudonym_map[pseudonym] = original_value
        
        return pseudonym
    
    def shift_date(self, date_str: str, max_days: int = 30) -> str:
        try:
            import random
            from datetime import datetime, timedelta
            
            date_formats = ["%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%m-%d-%Y"]
            
            original_date = None
            for fmt in date_formats:
                try:
                    original_date = datetime.strptime(date_str, fmt)
                    break
                except ValueError:
                    continue
            
            if original_date is None:
                return date_str
            
            shift_days = random.randint(-max_days, max_days)
            shifted_date = original_date + timedelta(days=shift_days)
            
            return shifted_date.strftime("%Y-%m-%d")
        except Exception:
            return date_str
    
    def deidentify_text(
        self,
        text: str,
        methods: Optional[List[DeIdentificationMethod]] = None,
    ) -> DeIdentificationResult:
        if methods is None:
            methods = [
                DeIdentificationMethod.MASKING,
                DeIdentificationMethod.PSEUDONYMIZATION,
                DeIdentificationMethod.DATE_SHIFTING,
            ]
        
        detected_phi = self.detect_phi(text)
        
        if not detected_phi:
            return DeIdentificationResult(
                success=True,
                deidentified_data={"text": text},
                phi_identifiers=[],
                methods_used=[],
                risk_assessment="No PHI detected",
            )
        
        deidentified_text = text
        phi_records = []
        methods_used = []
        warnings = []
        
        processed_ranges = []
        
        for phi_item in detected_phi:
            category = PHICategory(phi_item["category"])
            original_value = phi_item["value"]
            start = phi_item["start"]
            end = phi_item["end"]
            
            overlap = False
            for r_start, r_end in processed_ranges:
                if not (end <= r_start or start >= r_end):
                    overlap = True
                    break
            
            if overlap:
                continue
            
            processed_ranges.append((start, end))
            
            deidentified_value = original_value
            method_used = None
            
            if category == PHICategory.DATES:
                if DeIdentificationMethod.DATE_SHIFTING in methods:
                    deidentified_value = self.shift_date(original_value)
                    method_used = DeIdentificationMethod.DATE_SHIFTING
                elif DeIdentificationMethod.MASKING in methods:
                    deidentified_value = self.mask_value(original_value)
                    method_used = DeIdentificationMethod.MASKING
            
            elif category in [PHICategory.SSN, PHICategory.PHONE_NUMBERS, PHICategory.EMAILS]:
                if DeIdentificationMethod.PSEUDONYMIZATION in methods:
                    deidentified_value = self.pseudonymize(
                        original_value,
                        prefix=category.value.upper()[:3]
                    )
                    method_used = DeIdentificationMethod.PSEUDONYMIZATION
                elif DeIdentificationMethod.MASKING in methods:
                    deidentified_value = self.mask_value(original_value)
                    method_used = DeIdentificationMethod.MASKING
            
            else:
                if DeIdentificationMethod.MASKING in methods:
                    deidentified_value = self.mask_value(original_value)
                    method_used = DeIdentificationMethod.MASKING
            
            if method_used and original_value != deidentified_value:
                if method_used.value not in methods_used:
                    methods_used.append(method_used.value)
                
                phi_records.append({
                    "category": category.value,
                    "original_value": original_value,
                    "deidentified_value": deidentified_value,
                    "method": method_used.value,
                    "position": {"start": start, "end": end},
                })
                
                deidentified_text = (
                    deidentified_text[:start]
                    + deidentified_value
                    + deidentified_text[end:]
                )
                
                length_diff = len(deidentified_value) - (end - start)
                for i in range(len(processed_ranges)):
                    r_start, r_end = processed_ranges[i]
                    if r_start > start:
                        processed_ranges[i] = (
                            r_start + length_diff,
                            r_end + length_diff
                        )
        
        risk_level = "Low" if len(phi_records) == len(detected_phi) else "Medium"
        
        if len(phi_records) < len(detected_phi):
            warnings.append(
                f"Not all detected PHI was de-identified. "
                f"Detected: {len(detected_phi)}, De-identified: {len(phi_records)}"
            )
        
        return DeIdentificationResult(
            success=len(warnings) == 0,
            deidentified_data={"text": deidentified_text},
            phi_identifiers=phi_records,
            methods_used=methods_used,
            risk_assessment=f"{risk_level} risk of re-identification",
            warnings=warnings,
        )
    
    def deidentify_structured(
        self,
        data: Dict[str, Any],
        phi_fields: Dict[str, PHICategory],
    ) -> DeIdentificationResult:
        deidentified_data = data.copy()
        phi_records = []
        methods_used = []
        
        for field, category in phi_fields.items():
            if field in deidentified_data:
                original_value = str(deidentified_data[field])
                
                if category == PHICategory.DATES:
                    deidentified_value = self.shift_date(original_value)
                    method = DeIdentificationMethod.DATE_SHIFTING
                elif category in [PHICategory.SSN, PHICategory.MEDICAL_RECORD_NUMBERS]:
                    deidentified_value = self.pseudonymize(
                        original_value,
                        prefix=category.value.upper()[:3]
                    )
                    method = DeIdentificationMethod.PSEUDONYMIZATION
                else:
                    deidentified_value = self.mask_value(original_value)
                    method = DeIdentificationMethod.MASKING
                
                deidentified_data[field] = deidentified_value
                
                if method.value not in methods_used:
                    methods_used.append(method.value)
                
                phi_records.append({
                    "field": field,
                    "category": category.value,
                    "original_value": original_value,
                    "deidentified_value": deidentified_value,
                    "method": method.value,
                })
        
        risk_level = "Low" if phi_records else "None"
        
        return DeIdentificationResult(
            success=True,
            deidentified_data=deidentified_data,
            phi_identifiers=phi_records,
            methods_used=methods_used,
            risk_assessment=f"{risk_level} risk of re-identification",
        )
    
    def get_pseudonym_original(self, pseudonym: str) -> Optional[str]:
        return self._reverse_pseudonym_map.get(pseudonym)
    
    def log_phi_access(
        self,
        record_id: str,
        user_id: str,
        action: str,
    ) -> None:
        if record_id in self._phi_records:
            record = self._phi_records[record_id]
            record.access_count += 1
            record.last_accessed_at = datetime.now()
            record.last_accessed_by = user_id
            record.audit_trail.append({
                "action": action,
                "user_id": user_id,
                "timestamp": datetime.now().isoformat(),
            })
            record.updated_at = datetime.now()


class HIPAAComplianceManager:
    
    def __init__(
        self,
        breach_notification_days: int = 60,
        large_breach_threshold: int = 500,
    ):
        self._breach_records: Dict[str, BreachRecord] = {}
        self._ba_agreements: Dict[str, BusinessAssociateAgreement] = {}
        self._phi_handler = PHIHandler()
        
        self._breach_notification_days = breach_notification_days
        self._large_breach_threshold = large_breach_threshold
        
        self._access_policies = {
            "minimum_necessary": True,
            "role_based_access": True,
            "audit_trail": True,
            "authentication": True,
            "timeout": 15,
        }
    
    def get_phi_handler(self) -> PHIHandler:
        return self._phi_handler
    
    def report_breach(
        self,
        description: str,
        affected_patients: int,
        severity: BreachSeverity = BreachSeverity.MEDIUM,
        **kwargs,
    ) -> BreachRecord:
        breach = BreachRecord(
            description=description,
            affected_patients=affected_patients,
            severity=severity,
            affected_patient_ids=kwargs.get("affected_patient_ids", []),
            root_cause=kwargs.get("root_cause", ""),
            phi_types_affected=kwargs.get("phi_types_affected", []),
            is_encrypted_at_rest=kwargs.get("is_encrypted_at_rest", False),
            is_encrypted_in_transit=kwargs.get("is_encrypted_in_transit", False),
        )
        
        self._breach_records[breach.breach_id] = breach
        
        return breach
    
    def get_breach(self, breach_id: str) -> Optional[BreachRecord]:
        return self._breach_records.get(breach_id)
    
    def update_breach_status(
        self,
        breach_id: str,
        status: str,
        **kwargs,
    ) -> bool:
        if breach_id not in self._breach_records:
            return False
        
        breach = self._breach_records[breach_id]
        breach.status = status
        
        if status == "closed":
            breach.closed_at = datetime.now()
        
        if "notification_status" in kwargs:
            breach.notification_status = kwargs["notification_status"]
        
        if "containment_actions" in kwargs:
            breach.containment_actions.extend(kwargs["containment_actions"])
        
        if "remediation_actions" in kwargs:
            breach.remediation_actions.extend(kwargs["remediation_actions"])
        
        breach.updated_at = datetime.now()
        
        return True
    
    def assess_breach_risk(self, breach: BreachRecord) -> Dict[str, Any]:
        risk_score = 0
        risk_factors = []
        mitigating_factors = []
        
        if breach.affected_patients >= self._large_breach_threshold:
            risk_score += 30
            risk_factors.append(f"Large breach: {breach.affected_patients} patients affected")
        elif breach.affected_patients >= 100:
            risk_score += 15
            risk_factors.append(f"Moderate breach: {breach.affected_patients} patients affected")
        
        if PHICategory.SSN in breach.phi_types_affected:
            risk_score += 25
            risk_factors.append("SSN compromised - high risk of identity theft")
        
        if PHICategory.MEDICAL_RECORD_NUMBERS in breach.phi_types_affected:
            risk_score += 20
            risk_factors.append("Medical records compromised")
        
        if breach.severity == BreachSeverity.CRITICAL:
            risk_score += 30
            risk_factors.append("Critical severity breach")
        elif breach.severity == BreachSeverity.HIGH:
            risk_score += 20
            risk_factors.append("High severity breach")
        
        if breach.is_encrypted_at_rest:
            mitigating_factors.append("Data encrypted at rest")
            risk_score -= 10
        
        if breach.is_encrypted_in_transit:
            mitigating_factors.append("Data encrypted in transit")
            risk_score -= 5
        
        days_since_discovery = (datetime.now() - breach.discovered_at).days
        if days_since_discovery > self._breach_notification_days:
            risk_factors.append(
                f"Notification overdue by {days_since_discovery - self._breach_notification_days} days"
            )
            risk_score += 20
        
        if risk_score >= 80:
            risk_level = "Critical"
        elif risk_score >= 50:
            risk_level = "High"
        elif risk_score >= 25:
            risk_level = "Medium"
        else:
            risk_level = "Low"
        
        requires_media_notification = (
            breach.affected_patients >= self._large_breach_threshold
        )
        
        requires_hhs_notification = (
            breach.affected_patients >= self._large_breach_threshold
        )
        
        return {
            "breach_id": breach.breach_id,
            "risk_score": max(0, risk_score),
            "risk_level": risk_level,
            "risk_factors": risk_factors,
            "mitigating_factors": mitigating_factors,
            "notification_requirements": {
                "patient_notification_required": True,
                "patient_notification_due_in": max(
                    0,
                    self._breach_notification_days - days_since_discovery
                ),
                "hhs_notification_required": requires_hhs_notification,
                "media_notification_required": requires_media_notification,
            },
        }
    
    def create_ba_agreement(
        self,
        ba_name: str,
        ba_contact: str,
        permitted_uses: List[str],
        **kwargs,
    ) -> BusinessAssociateAgreement:
        agreement = BusinessAssociateAgreement(
            ba_name=ba_name,
            ba_contact=ba_contact,
            ba_role=kwargs.get("ba_role", ""),
            permitted_uses=permitted_uses,
            restrictions=kwargs.get("restrictions", []),
            breach_notification_days=kwargs.get("breach_notification_days", 60),
            expiration_date=kwargs.get("expiration_date"),
        )
        
        self._ba_agreements[agreement.agreement_id] = agreement
        
        return agreement
    
    def get_ba_agreement(self, agreement_id: str) -> Optional[BusinessAssociateAgreement]:
        return self._ba_agreements.get(agreement_id)
    
    def check_ba_agreement(
        self,
        ba_name: str,
        proposed_use: str,
    ) -> Tuple[bool, str]:
        for agreement in self._ba_agreements.values():
            if agreement.ba_name == ba_name and agreement.is_active:
                if proposed_use in agreement.permitted_uses:
                    return True, f"Use permitted under BAA {agreement.agreement_id}"
                else:
                    return False, f"Use not permitted. Allowed uses: {agreement.permitted_uses}"
        
        return False, "No active BAA found for this business associate"
    
    def generate_compliance_report(self) -> Dict[str, Any]:
        now = datetime.now()
        
        active_breaches = [
            b for b in self._breach_records.values()
            if b.status != "closed"
        ]
        
        overdue_breaches = [
            b for b in active_breaches
            if (now - b.discovered_at).days > self._breach_notification_days
        ]
        
        active_baas = [
            b for b in self._ba_agreements.values()
            if b.is_active
        ]
        
        expiring_baas = [
            b for b in active_baas
            if b.expiration_date and (b.expiration_date - now).days < 30
        ]
        
        return {
            "report_generated_at": now.isoformat(),
            "breach_status": {
                "total_breaches": len(self._breach_records),
                "active_breaches": len(active_breaches),
                "overdue_notifications": len(overdue_breaches),
                "large_breaches": sum(
                    1 for b in self._breach_records.values()
                    if b.affected_patients >= self._large_breach_threshold
                ),
            },
            "baa_status": {
                "total_agreements": len(self._ba_agreements),
                "active_agreements": len(active_baas),
                "expiring_soon": len(expiring_baas),
            },
            "policies": {
                "minimum_necessary_required": self._access_policies["minimum_necessary"],
                "role_based_access_enabled": self._access_policies["role_based_access"],
                "audit_trail_enabled": self._access_policies["audit_trail"],
                "authentication_required": self._access_policies["authentication"],
                "session_timeout_minutes": self._access_policies["timeout"],
            },
            "recommendations": self._generate_recommendations(
                active_breaches, overdue_breaches, expiring_baas
            ),
        }
    
    def _generate_recommendations(
        self,
        active_breaches: List[BreachRecord],
        overdue_breaches: List[BreachRecord],
        expiring_baas: List[BusinessAssociateAgreement],
    ) -> List[str]:
        recommendations = []
        
        if overdue_breaches:
            recommendations.append(
                f"URGENT: {len(overdue_breaches)} breach(es) have overdue notifications"
            )
        
        if active_breaches:
            recommendations.append(
                f"There are {len(active_breaches)} active breach(es) requiring attention"
            )
        
        if expiring_baas:
            recommendations.append(
                f"{len(expiring_baas)} BAA(s) will expire within 30 days - review and renew"
            )
        
        recommendations.append(
            "Regularly review audit logs for unusual PHI access patterns"
        )
        
        recommendations.append(
            "Ensure all workforce members complete annual HIPAA training"
        )
        
        recommendations.append(
            "Conduct periodic risk assessments"
        )
        
        return recommendations
    
    def is_phi_sensitive(self, data: str) -> bool:
        detected = self._phi_handler.detect_phi(data)
        return len(detected) > 0

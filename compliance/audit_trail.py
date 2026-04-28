from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Union
from uuid import uuid4

import hashlib
import json


class AuditEventType(Enum):
    ACCESS = "access"
    MODIFICATION = "modification"
    DELETION = "deletion"
    CREATION = "creation"
    EXPORT = "export"
    IMPORT = "import"
    LOGIN = "login"
    LOGOUT = "logout"
    PERMISSION_CHANGE = "permission_change"
    POLICY_VIOLATION = "policy_violation"
    BREACH = "breach"
    QUERY = "query"
    DOWNLOAD = "download"


class AuditEventStatus(Enum):
    SUCCESS = "success"
    FAILURE = "failure"
    DENIED = "denied"
    PENDING = "pending"


class DataSensitivity(Enum):
    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    RESTRICTED = "restricted"
    PHI = "phi"
    PII = "pii"


@dataclass
class AuditLog:
    event_id: str = field(default_factory=lambda: str(uuid4()))
    timestamp: datetime = field(default_factory=datetime.now)
    
    user_id: str = ""
    user_name: str = ""
    user_role: str = ""
    
    event_type: AuditEventType = AuditEventType.ACCESS
    status: AuditEventStatus = AuditEventStatus.SUCCESS
    
    resource_type: str = ""
    resource_id: str = ""
    resource_name: str = ""
    resource_sensitivity: DataSensitivity = DataSensitivity.INTERNAL
    
    ip_address: str = ""
    user_agent: str = ""
    session_id: str = ""
    
    action_description: str = ""
    details: Dict[str, Any] = field(default_factory=dict)
    
    failure_reason: str = ""
    
    before_value: Optional[str] = None
    after_value: Optional[str] = None
    
    hash_chain: str = ""
    previous_hash: str = ""
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def compute_hash(self) -> str:
        hash_data = {
            "event_id": self.event_id,
            "timestamp": self.timestamp.isoformat(),
            "user_id": self.user_id,
            "event_type": self.event_type.value,
            "status": self.status.value,
            "resource_type": self.resource_type,
            "resource_id": self.resource_id,
            "action_description": self.action_description,
            "previous_hash": self.previous_hash,
        }
        
        json_str = json.dumps(hash_data, sort_keys=True)
        return hashlib.sha256(json_str.encode()).hexdigest()
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "timestamp": self.timestamp.isoformat(),
            "user_id": self.user_id,
            "user_name": self.user_name,
            "user_role": self.user_role,
            "event_type": self.event_type.value,
            "status": self.status.value,
            "resource_type": self.resource_type,
            "resource_id": self.resource_id,
            "resource_name": self.resource_name,
            "resource_sensitivity": self.resource_sensitivity.value,
            "ip_address": self.ip_address,
            "user_agent": self.user_agent,
            "session_id": self.session_id,
            "action_description": self.action_description,
            "details": self.details,
            "failure_reason": self.failure_reason,
            "before_value": self.before_value,
            "after_value": self.after_value,
            "hash_chain": self.hash_chain,
            "previous_hash": self.previous_hash,
            "metadata": self.metadata,
        }


@dataclass
class ComplianceReport:
    report_id: str = field(default_factory=lambda: str(uuid4()))
    report_type: str = ""
    generated_at: datetime = field(default_factory=datetime.now)
    period_start: Optional[datetime] = None
    period_end: Optional[datetime] = None
    
    total_events: int = 0
    events_by_type: Dict[str, int] = field(default_factory=dict)
    events_by_status: Dict[str, int] = field(default_factory=dict)
    events_by_user: Dict[str, int] = field(default_factory=dict)
    events_by_resource: Dict[str, int] = field(default_factory=dict)
    
    access_violations: int = 0
    permission_denials: int = 0
    policy_violations: int = 0
    suspicious_activities: List[Dict[str, Any]] = field(default_factory=list)
    
    phi_access_events: int = 0
    phi_access_by_user: Dict[str, int] = field(default_factory=dict)
    
    unusual_access_patterns: List[Dict[str, Any]] = field(default_factory=list)
    
    recommendations: List[str] = field(default_factory=list)
    
    hash_verification: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "report_id": self.report_id,
            "report_type": self.report_type,
            "generated_at": self.generated_at.isoformat(),
            "period_start": self.period_start.isoformat() if self.period_start else None,
            "period_end": self.period_end.isoformat() if self.period_end else None,
            "total_events": self.total_events,
            "events_by_type": self.events_by_type,
            "events_by_status": self.events_by_status,
            "events_by_user": self.events_by_user,
            "events_by_resource": self.events_by_resource,
            "access_violations": self.access_violations,
            "permission_denials": self.permission_denials,
            "policy_violations": self.policy_violations,
            "suspicious_activities": self.suspicious_activities,
            "phi_access_events": self.phi_access_events,
            "phi_access_by_user": self.phi_access_by_user,
            "unusual_access_patterns": self.unusual_access_patterns,
            "recommendations": self.recommendations,
            "hash_verification": self.hash_verification,
        }


class AuditTrailManager:
    
    def __init__(
        self,
        enable_hash_chaining: bool = True,
        retention_days: int = 365,
        immutable: bool = True,
    ):
        self._audit_logs: Dict[str, AuditLog] = {}
        self._enable_hash_chaining = enable_hash_chaining
        self._retention_days = retention_days
        self._immutable = immutable
        self._last_hash: str = ""
        self._log_by_user: Dict[str, List[str]] = {}
        self._log_by_resource: Dict[str, List[str]] = {}
        self._log_by_type: Dict[str, List[str]] = {}
    
    def log_event(
        self,
        event_type: AuditEventType,
        user_id: str,
        resource_type: str,
        resource_id: str,
        status: AuditEventStatus = AuditEventStatus.SUCCESS,
        **kwargs,
    ) -> AuditLog:
        log = AuditLog(
            event_type=event_type,
            user_id=user_id,
            resource_type=resource_type,
            resource_id=resource_id,
            status=status,
            user_name=kwargs.get("user_name", ""),
            user_role=kwargs.get("user_role", ""),
            resource_name=kwargs.get("resource_name", ""),
            resource_sensitivity=kwargs.get("resource_sensitivity", DataSensitivity.INTERNAL),
            ip_address=kwargs.get("ip_address", ""),
            user_agent=kwargs.get("user_agent", ""),
            session_id=kwargs.get("session_id", ""),
            action_description=kwargs.get("action_description", ""),
            details=kwargs.get("details", {}),
            failure_reason=kwargs.get("failure_reason", ""),
            before_value=kwargs.get("before_value"),
            after_value=kwargs.get("after_value"),
            metadata=kwargs.get("metadata", {}),
        )
        
        if self._enable_hash_chaining:
            log.previous_hash = self._last_hash
            log.hash_chain = log.compute_hash()
            self._last_hash = log.hash_chain
        
        self._audit_logs[log.event_id] = log
        
        if user_id not in self._log_by_user:
            self._log_by_user[user_id] = []
        self._log_by_user[user_id].append(log.event_id)
        
        resource_key = f"{resource_type}:{resource_id}"
        if resource_key not in self._log_by_resource:
            self._log_by_resource[resource_key] = []
        self._log_by_resource[resource_key].append(log.event_id)
        
        event_type_key = event_type.value
        if event_type_key not in self._log_by_type:
            self._log_by_type[event_type_key] = []
        self._log_by_type[event_type_key].append(log.event_id)
        
        return log
    
    def get_log(self, event_id: str) -> Optional[AuditLog]:
        return self._audit_logs.get(event_id)
    
    def get_logs_by_user(
        self,
        user_id: str,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> List[AuditLog]:
        logs = []
        
        for event_id in self._log_by_user.get(user_id, []):
            log = self._audit_logs.get(event_id)
            if log:
                if start_time and log.timestamp < start_time:
                    continue
                if end_time and log.timestamp > end_time:
                    continue
                logs.append(log)
        
        return logs
    
    def get_logs_by_resource(
        self,
        resource_type: str,
        resource_id: str,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> List[AuditLog]:
        logs = []
        resource_key = f"{resource_type}:{resource_id}"
        
        for event_id in self._log_by_resource.get(resource_key, []):
            log = self._audit_logs.get(event_id)
            if log:
                if start_time and log.timestamp < start_time:
                    continue
                if end_time and log.timestamp > end_time:
                    continue
                logs.append(log)
        
        return logs
    
    def get_logs_by_type(
        self,
        event_type: AuditEventType,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> List[AuditLog]:
        logs = []
        event_type_key = event_type.value
        
        for event_id in self._log_by_type.get(event_type_key, []):
            log = self._audit_logs.get(event_id)
            if log:
                if start_time and log.timestamp < start_time:
                    continue
                if end_time and log.timestamp > end_time:
                    continue
                logs.append(log)
        
        return logs
    
    def verify_hash_chain(self) -> Tuple[bool, List[str]]:
        if not self._enable_hash_chaining:
            return True, []
        
        sorted_logs = sorted(
            self._audit_logs.values(),
            key=lambda x: x.timestamp
        )
        
        invalid_logs = []
        previous_hash = ""
        
        for log in sorted_logs:
            if log.previous_hash != previous_hash:
                invalid_logs.append(
                    f"Log {log.event_id}: Previous hash mismatch. Expected {previous_hash}, got {log.previous_hash}"
                )
            
            computed_hash = log.compute_hash()
            if computed_hash != log.hash_chain:
                invalid_logs.append(
                    f"Log {log.event_id}: Hash mismatch. Expected {computed_hash}, got {log.hash_chain}"
                )
            
            previous_hash = log.hash_chain
        
        return len(invalid_logs) == 0, invalid_logs
    
    def generate_compliance_report(
        self,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        report_type: str = "daily",
    ) -> ComplianceReport:
        report = ComplianceReport(
            report_type=report_type,
            period_start=start_time,
            period_end=end_time,
        )
        
        filtered_logs = []
        for log in self._audit_logs.values():
            if start_time and log.timestamp < start_time:
                continue
            if end_time and log.timestamp > end_time:
                continue
            filtered_logs.append(log)
        
        report.total_events = len(filtered_logs)
        
        for log in filtered_logs:
            event_type = log.event_type.value
            report.events_by_type[event_type] = report.events_by_type.get(event_type, 0) + 1
            
            status = log.status.value
            report.events_by_status[status] = report.events_by_status.get(status, 0) + 1
            
            if log.user_id:
                report.events_by_user[log.user_id] = report.events_by_user.get(log.user_id, 0) + 1
            
            resource_key = f"{log.resource_type}:{log.resource_id}"
            report.events_by_resource[resource_key] = report.events_by_resource.get(resource_key, 0) + 1
            
            if log.event_type == AuditEventType.POLICY_VIOLATION:
                report.policy_violations += 1
            
            if log.status == AuditEventStatus.DENIED:
                report.permission_denials += 1
            
            if log.resource_sensitivity in [DataSensitivity.PHI, DataSensitivity.PII, DataSensitivity.RESTRICTED]:
                report.phi_access_events += 1
                if log.user_id:
                    report.phi_access_by_user[log.user_id] = report.phi_access_by_user.get(log.user_id, 0) + 1
        
        if self._enable_hash_chaining:
            valid, issues = self.verify_hash_chain()
            report.hash_verification = {
                "valid": valid,
                "issues_count": len(issues),
                "issues": issues[:10],
            }
        
        report.recommendations = self._generate_recommendations(report)
        
        return report
    
    def _generate_recommendations(self, report: ComplianceReport) -> List[str]:
        recommendations = []
        
        if report.policy_violations > 0:
            recommendations.append(
                f"Investigate {report.policy_violations} policy violation(s)"
            )
        
        if report.permission_denials > 0:
            recommendations.append(
                f"Review {report.permission_denials} permission denial(s) - may indicate access issues or suspicious activity"
            )
        
        if report.phi_access_events > 10:
            recommendations.append(
                f"High volume of PHI access ({report.phi_access_events} events) - consider reviewing access patterns"
            )
        
        if len(report.phi_access_by_user) > 5:
            recommendations.append(
                f"PHI accessed by {len(report.phi_access_by_user)} different users - verify all are authorized"
            )
        
        if not recommendations:
            recommendations.append(
                "No compliance issues detected. Continue regular monitoring."
            )
        
        return recommendations
    
    def cleanup_old_logs(self) -> int:
        cutoff_time = datetime.now() - timedelta(days=self._retention_days)
        
        to_remove = []
        for event_id, log in self._audit_logs.items():
            if log.timestamp < cutoff_time:
                to_remove.append(event_id)
        
        for event_id in to_remove:
            del self._audit_logs[event_id]
            
            for user_logs in self._log_by_user.values():
                if event_id in user_logs:
                    user_logs.remove(event_id)
            
            for resource_logs in self._log_by_resource.values():
                if event_id in resource_logs:
                    resource_logs.remove(event_id)
            
            for type_logs in self._log_by_type.values():
                if event_id in type_logs:
                    type_logs.remove(event_id)
        
        return len(to_remove)
    
    def export_logs(
        self,
        format: str = "json",
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> Union[List[Dict[str, Any]], str]:
        filtered_logs = []
        for log in self._audit_logs.values():
            if start_time and log.timestamp < start_time:
                continue
            if end_time and log.timestamp > end_time:
                continue
            filtered_logs.append(log.to_dict())
        
        if format == "json":
            return filtered_logs
        elif format == "json_string":
            return json.dumps(filtered_logs, indent=2, default=str)
        
        return filtered_logs
    
    def log_access(
        self,
        user_id: str,
        resource_type: str,
        resource_id: str,
        **kwargs,
    ) -> AuditLog:
        return self.log_event(
            event_type=AuditEventType.ACCESS,
            user_id=user_id,
            resource_type=resource_type,
            resource_id=resource_id,
            action_description=f"Accessed {resource_type}",
            **kwargs,
        )
    
    def log_modification(
        self,
        user_id: str,
        resource_type: str,
        resource_id: str,
        before_value: Optional[str] = None,
        after_value: Optional[str] = None,
        **kwargs,
    ) -> AuditLog:
        return self.log_event(
            event_type=AuditEventType.MODIFICATION,
            user_id=user_id,
            resource_type=resource_type,
            resource_id=resource_id,
            action_description=f"Modified {resource_type}",
            before_value=before_value,
            after_value=after_value,
            **kwargs,
        )
    
    def log_deletion(
        self,
        user_id: str,
        resource_type: str,
        resource_id: str,
        **kwargs,
    ) -> AuditLog:
        return self.log_event(
            event_type=AuditEventType.DELETION,
            user_id=user_id,
            resource_type=resource_type,
            resource_id=resource_id,
            action_description=f"Deleted {resource_type}",
            **kwargs,
        )
    
    def log_creation(
        self,
        user_id: str,
        resource_type: str,
        resource_id: str,
        **kwargs,
    ) -> AuditLog:
        return self.log_event(
            event_type=AuditEventType.CREATION,
            user_id=user_id,
            resource_type=resource_type,
            resource_id=resource_id,
            action_description=f"Created {resource_type}",
            **kwargs,
        )
    
    def log_export(
        self,
        user_id: str,
        resource_type: str,
        resource_id: str,
        **kwargs,
    ) -> AuditLog:
        return self.log_event(
            event_type=AuditEventType.EXPORT,
            user_id=user_id,
            resource_type=resource_type,
            resource_id=resource_id,
            action_description=f"Exported {resource_type}",
            **kwargs,
        )
    
    def log_login(
        self,
        user_id: str,
        success: bool = True,
        **kwargs,
    ) -> AuditLog:
        return self.log_event(
            event_type=AuditEventType.LOGIN,
            user_id=user_id,
            resource_type="authentication",
            resource_id="login",
            status=AuditEventStatus.SUCCESS if success else AuditEventStatus.FAILURE,
            action_description="User login" + (" successful" if success else " failed"),
            failure_reason="" if success else "Login failed",
            **kwargs,
        )
    
    def log_logout(
        self,
        user_id: str,
        **kwargs,
    ) -> AuditLog:
        return self.log_event(
            event_type=AuditEventType.LOGOUT,
            user_id=user_id,
            resource_type="authentication",
            resource_id="logout",
            action_description="User logout",
            **kwargs,
        )
    
    def log_permission_denied(
        self,
        user_id: str,
        resource_type: str,
        resource_id: str,
        required_permission: str = "",
        **kwargs,
    ) -> AuditLog:
        return self.log_event(
            event_type=AuditEventType.POLICY_VIOLATION,
            user_id=user_id,
            resource_type=resource_type,
            resource_id=resource_id,
            status=AuditEventStatus.DENIED,
            action_description=f"Permission denied for {resource_type}",
            failure_reason=f"Required permission: {required_permission}",
            **kwargs,
        )

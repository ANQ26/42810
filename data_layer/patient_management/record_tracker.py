from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import uuid4


class AuditAction(Enum):
    CREATE = "create"
    READ = "read"
    UPDATE = "update"
    DELETE = "delete"
    EXPORT = "export"
    LOGIN = "login"
    LOGOUT = "logout"
    ACCESS = "access"
    QUERY = "query"
    DOWNLOAD = "download"


class AccessLevel(Enum):
    PUBLIC = "public"
    INTERNAL = "internal"
    RESTRICTED = "restricted"
    CONFIDENTIAL = "confidential"
    SECRET = "secret"


@dataclass
class ChangeLog:
    change_id: str = field(default_factory=lambda: str(uuid4()))
    record_id: str = ""
    record_type: str = ""
    field_name: str = ""
    old_value: Any = None
    new_value: Any = None
    changed_at: datetime = field(default_factory=datetime.now)
    changed_by: str = ""
    reason: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "change_id": self.change_id,
            "record_id": self.record_id,
            "record_type": self.record_type,
            "field_name": self.field_name,
            "old_value": str(self.old_value) if self.old_value is not None else None,
            "new_value": str(self.new_value) if self.new_value is not None else None,
            "changed_at": self.changed_at.isoformat(),
            "changed_by": self.changed_by,
            "reason": self.reason,
        }


@dataclass
class AuditEntry:
    audit_id: str = field(default_factory=lambda: str(uuid4()))
    timestamp: datetime = field(default_factory=datetime.now)
    user_id: str = ""
    user_name: str = ""
    user_role: str = ""
    action: AuditAction = AuditAction.READ
    resource_type: str = ""
    resource_id: str = ""
    resource_name: str = ""
    access_level: AccessLevel = AccessLevel.INTERNAL
    ip_address: str = ""
    user_agent: str = ""
    session_id: str = ""
    success: bool = True
    failure_reason: str = ""
    details: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "audit_id": self.audit_id,
            "timestamp": self.timestamp.isoformat(),
            "user_id": self.user_id,
            "user_name": self.user_name,
            "user_role": self.user_role,
            "action": self.action.value,
            "resource_type": self.resource_type,
            "resource_id": self.resource_id,
            "resource_name": self.resource_name,
            "access_level": self.access_level.value,
            "ip_address": self.ip_address,
            "user_agent": self.user_agent,
            "session_id": self.session_id,
            "success": self.success,
            "failure_reason": self.failure_reason,
            "details": self.details,
        }


class RecordTracker:
    
    def __init__(self, enable_audit: bool = True, enable_change_log: bool = True):
        self._enable_audit = enable_audit
        self._enable_change_log = enable_change_log
        self._audit_logs: List[AuditEntry] = []
        self._change_logs: Dict[str, List[ChangeLog]] = {}
    
    def log_access(
        self,
        user_id: str,
        user_name: str,
        action: AuditAction,
        resource_type: str,
        resource_id: str,
        resource_name: str = "",
        success: bool = True,
        failure_reason: str = "",
        access_level: AccessLevel = AccessLevel.INTERNAL,
        ip_address: str = "",
        user_agent: str = "",
        session_id: str = "",
        details: Optional[Dict[str, Any]] = None,
    ) -> AuditEntry:
        if not self._enable_audit:
            return AuditEntry()
        
        entry = AuditEntry(
            user_id=user_id,
            user_name=user_name,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            resource_name=resource_name,
            success=success,
            failure_reason=failure_reason,
            access_level=access_level,
            ip_address=ip_address,
            user_agent=user_agent,
            session_id=session_id,
            details=details or {},
        )
        
        self._audit_logs.append(entry)
        return entry
    
    def log_change(
        self,
        record_id: str,
        record_type: str,
        field_name: str,
        old_value: Any,
        new_value: Any,
        changed_by: str = "",
        reason: str = "",
    ) -> ChangeLog:
        if not self._enable_change_log:
            return ChangeLog()
        
        change = ChangeLog(
            record_id=record_id,
            record_type=record_type,
            field_name=field_name,
            old_value=old_value,
            new_value=new_value,
            changed_by=changed_by,
            reason=reason,
        )
        
        if record_id not in self._change_logs:
            self._change_logs[record_id] = []
        self._change_logs[record_id].append(change)
        
        return change
    
    def log_changes_batch(
        self,
        record_id: str,
        record_type: str,
        changes: Dict[str, Tuple[Any, Any]],
        changed_by: str = "",
        reason: str = "",
    ) -> List[ChangeLog]:
        logged_changes = []
        for field_name, (old_value, new_value) in changes.items():
            change = self.log_change(
                record_id=record_id,
                record_type=record_type,
                field_name=field_name,
                old_value=old_value,
                new_value=new_value,
                changed_by=changed_by,
                reason=reason,
            )
            logged_changes.append(change)
        return logged_changes
    
    def get_audit_logs(
        self,
        user_id: Optional[str] = None,
        action: Optional[AuditAction] = None,
        resource_type: Optional[str] = None,
        resource_id: Optional[str] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        success: Optional[bool] = None,
    ) -> List[AuditEntry]:
        results = self._audit_logs
        
        if user_id is not None:
            results = [e for e in results if e.user_id == user_id]
        
        if action is not None:
            results = [e for e in results if e.action == action]
        
        if resource_type is not None:
            results = [e for e in results if e.resource_type == resource_type]
        
        if resource_id is not None:
            results = [e for e in results if e.resource_id == resource_id]
        
        if start_time is not None:
            results = [e for e in results if e.timestamp >= start_time]
        
        if end_time is not None:
            results = [e for e in results if e.timestamp <= end_time]
        
        if success is not None:
            results = [e for e in results if e.success == success]
        
        return results
    
    def get_change_logs(
        self,
        record_id: str,
        field_name: Optional[str] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> List[ChangeLog]:
        if record_id not in self._change_logs:
            return []
        
        results = self._change_logs[record_id]
        
        if field_name is not None:
            results = [c for c in results if c.field_name == field_name]
        
        if start_time is not None:
            results = [c for c in results if c.changed_at >= start_time]
        
        if end_time is not None:
            results = [c for c in results if c.changed_at <= end_time]
        
        return results
    
    def get_record_history(self, record_id: str) -> Dict[str, Any]:
        if record_id not in self._change_logs:
            return {
                "record_id": record_id,
                "total_changes": 0,
                "changes": [],
            }
        
        changes = self._change_logs[record_id]
        field_changes: Dict[str, List[Dict[str, Any]]] = {}
        
        for change in changes:
            if change.field_name not in field_changes:
                field_changes[change.field_name] = []
            field_changes[change.field_name].append({
                "change_id": change.change_id,
                "old_value": change.old_value,
                "new_value": change.new_value,
                "changed_at": change.changed_at.isoformat(),
                "changed_by": change.changed_by,
                "reason": change.reason,
            })
        
        return {
            "record_id": record_id,
            "total_changes": len(changes),
            "fields_modified": list(field_changes.keys()),
            "changes_by_field": field_changes,
            "first_change": changes[0].changed_at.isoformat() if changes else None,
            "last_change": changes[-1].changed_at.isoformat() if changes else None,
        }
    
    def get_audit_statistics(
        self,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        logs = self.get_audit_logs(start_time=start_time, end_time=end_time)
        
        action_stats = {}
        success_stats = {"success": 0, "failed": 0}
        resource_stats = {}
        user_stats: Dict[str, int] = {}
        
        for entry in logs:
            action = entry.action.value
            action_stats[action] = action_stats.get(action, 0) + 1
            
            if entry.success:
                success_stats["success"] += 1
            else:
                success_stats["failed"] += 1
            
            resource = entry.resource_type
            resource_stats[resource] = resource_stats.get(resource, 0) + 1
            
            if entry.user_id:
                user_stats[entry.user_id] = user_stats.get(entry.user_id, 0) + 1
        
        return {
            "total_entries": len(logs),
            "actions": action_stats,
            "success_rate": success_stats,
            "resources": resource_stats,
            "unique_users": len(user_stats),
            "top_users": sorted(
                [(k, v) for k, v in user_stats.items()],
                key=lambda x: x[1],
                reverse=True
            )[:10],
        }
    
    def export_audit_logs(
        self,
        format: str = "json",
        **filters,
    ) -> List[Dict[str, Any]]:
        logs = self.get_audit_logs(**filters)
        return [log.to_dict() for log in logs]
    
    def export_change_logs(
        self,
        record_id: str,
        format: str = "json",
    ) -> List[Dict[str, Any]]:
        logs = self.get_change_logs(record_id)
        return [log.to_dict() for log in logs]

from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple, Union, Callable
from uuid import uuid4
from threading import Lock
import json
import os
from pathlib import Path


class Permission(Enum):
    READ = "read"
    WRITE = "write"
    DELETE = "delete"
    ADMIN = "admin"
    EXPORT = "export"
    IMPORT = "import"
    AUDIT = "audit"
    CONFIGURE = "configure"
    PRINT = "print"
    SHARE = "share"
    COPY = "copy"


class ResourceType(Enum):
    PATIENT_RECORD = "patient_record"
    MEDICAL_IMAGE = "medical_image"
    LAB_RESULT = "lab_result"
    PRESCRIPTION = "prescription"
    BILLING = "billing"
    ADMINISTRATIVE = "administrative"
    SYSTEM_CONFIG = "system_config"
    AUDIT_LOG = "audit_log"
    USER_MANAGEMENT = "user_management"
    ROLE_MANAGEMENT = "role_management"


class Role(Enum):
    SUPER_ADMIN = "super_admin"
    ADMIN = "admin"
    PHYSICIAN = "physician"
    NURSE = "nurse"
    PHARMACIST = "pharmacist"
    LAB_TECH = "lab_tech"
    PATIENT = "patient"
    RESEARCHER = "researcher"
    BILLING_STAFF = "billing_staff"
    RECEPTIONIST = "receptionist"
    RADIOLOGIST = "radiologist"
    CARDIOLOGIST = "cardiologist"
    SURGEON = "surgeon"


class AccessAction(Enum):
    VIEW = "view"
    MODIFY = "modify"
    DELETE = "delete"
    EXPORT = "export"
    PRINT = "print"
    SHARE = "share"
    LOGIN = "login"
    LOGOUT = "logout"
    DOWNLOAD = "download"
    UPLOAD = "upload"


class AccessResult(Enum):
    ALLOWED = "allowed"
    DENIED = "denied"
    INACTIVE_USER = "inactive_user"
    RESOURCE_DENIED = "resource_denied"
    PERMISSION_DENIED = "permission_denied"
    SCOPE_DENIED = "scope_denied"
    TIME_DENIED = "time_denied"
    IP_DENIED = "ip_denied"
    INVALID_USER = "invalid_user"
    INVALID_RESOURCE = "invalid_resource"


@dataclass
class AccessScope:
    departments: Set[str] = field(default_factory=set)
    patient_groups: Set[str] = field(default_factory=set)
    data_range_days: Optional[int] = None
    allow_sensitive_data: bool = False
    allow_phi_access: bool = False
    max_records_per_query: Optional[int] = None
    time_windows: List[Dict[str, Any]] = field(default_factory=list)
    allowed_ips: Set[str] = field(default_factory=set)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "departments": list(self.departments),
            "patient_groups": list(self.patient_groups),
            "data_range_days": self.data_range_days,
            "allow_sensitive_data": self.allow_sensitive_data,
            "allow_phi_access": self.allow_phi_access,
            "max_records_per_query": self.max_records_per_query,
            "time_windows": self.time_windows,
            "allowed_ips": list(self.allowed_ips),
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AccessScope":
        return cls(
            departments=set(data.get("departments", [])),
            patient_groups=set(data.get("patient_groups", [])),
            data_range_days=data.get("data_range_days"),
            allow_sensitive_data=data.get("allow_sensitive_data", False),
            allow_phi_access=data.get("allow_phi_access", False),
            max_records_per_query=data.get("max_records_per_query"),
            time_windows=data.get("time_windows", []),
            allowed_ips=set(data.get("allowed_ips", [])),
        )


@dataclass
class AccessLogEntry:
    log_id: str = field(default_factory=lambda: str(uuid4()))
    timestamp: datetime = field(default_factory=datetime.now)
    user_id: str = ""
    user_name: str = ""
    user_role: str = ""
    session_id: str = ""
    ip_address: str = ""
    user_agent: str = ""
    action: AccessAction = AccessAction.VIEW
    resource_type: ResourceType = ResourceType.PATIENT_RECORD
    resource_id: str = ""
    resource_name: str = ""
    result: AccessResult = AccessResult.ALLOWED
    reason: str = ""
    details: Dict[str, Any] = field(default_factory=dict)
    execution_time_ms: float = 0.0
    before_value: Optional[str] = None
    after_value: Optional[str] = None
    hash_chain: str = ""
    previous_hash: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "log_id": self.log_id,
            "timestamp": self.timestamp.isoformat(),
            "user_id": self.user_id,
            "user_name": self.user_name,
            "user_role": self.user_role,
            "session_id": self.session_id,
            "ip_address": self.ip_address,
            "user_agent": self.user_agent,
            "action": self.action.value,
            "resource_type": self.resource_type.value,
            "resource_id": self.resource_id,
            "resource_name": self.resource_name,
            "result": self.result.value,
            "reason": self.reason,
            "details": self.details,
            "execution_time_ms": self.execution_time_ms,
            "before_value": self.before_value,
            "after_value": self.after_value,
            "hash_chain": self.hash_chain,
            "previous_hash": self.previous_hash,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AccessLogEntry":
        return cls(
            log_id=data.get("log_id", str(uuid4())),
            timestamp=datetime.fromisoformat(data["timestamp"]) if "timestamp" in data else datetime.now(),
            user_id=data.get("user_id", ""),
            user_name=data.get("user_name", ""),
            user_role=data.get("user_role", ""),
            session_id=data.get("session_id", ""),
            ip_address=data.get("ip_address", ""),
            user_agent=data.get("user_agent", ""),
            action=AccessAction(data.get("action", "view")),
            resource_type=ResourceType(data.get("resource_type", "patient_record")),
            resource_id=data.get("resource_id", ""),
            resource_name=data.get("resource_name", ""),
            result=AccessResult(data.get("result", "allowed")),
            reason=data.get("reason", ""),
            details=data.get("details", {}),
            execution_time_ms=data.get("execution_time_ms", 0.0),
            before_value=data.get("before_value"),
            after_value=data.get("after_value"),
            hash_chain=data.get("hash_chain", ""),
            previous_hash=data.get("previous_hash", ""),
        )


@dataclass
class RoleDefinition:
    role: Role
    role_name: str
    description: str
    permissions: Dict[ResourceType, Set[Permission]] = field(default_factory=dict)
    inherits_from: List[Role] = field(default_factory=list)
    access_scope: AccessScope = field(default_factory=AccessScope)
    is_system_role: bool = True
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    created_by: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    _permission_cache: Dict[Tuple[ResourceType, Permission], bool] = field(default_factory=dict, repr=False)
    _cache_lock: Lock = field(default_factory=Lock, repr=False)
    
    def clear_cache(self) -> None:
        with self._cache_lock:
            self._permission_cache.clear()
    
    def has_permission(
        self,
        resource_type: ResourceType,
        permission: Permission,
        visited_roles: Optional[Set[Role]] = None,
    ) -> Tuple[bool, str]:
        if visited_roles is None:
            visited_roles = set()
        
        cache_key = (resource_type, permission)
        
        with self._cache_lock:
            if cache_key in self._permission_cache:
                return self._permission_cache[cache_key], "Cache hit"
        
        if self.role in visited_roles:
            return False, f"Circular inheritance detected at role: {self.role.value}"
        
        visited_roles.add(self.role)
        
        if resource_type in self.permissions:
            if permission in self.permissions[resource_type]:
                with self._cache_lock:
                    self._permission_cache[cache_key] = True
                return True, f"Direct permission from role: {self.role.value}"
        
        for parent_role in self.inherits_from:
            if parent_role in visited_roles:
                continue
            
            parent_def = get_default_role_definition(parent_role)
            if not parent_def:
                continue
            
            has_perm, reason = parent_def.has_permission(
                resource_type, permission, visited_roles.copy()
            )
            
            if has_perm:
                with self._cache_lock:
                    self._permission_cache[cache_key] = True
                return True, f"Inherited from {parent_role.value}: {reason}"
        
        with self._cache_lock:
            self._permission_cache[cache_key] = False
        
        return False, "Permission not found in role hierarchy"
    
    def add_permission(
        self,
        resource_type: ResourceType,
        permission: Permission,
    ) -> Tuple[bool, str]:
        try:
            if not isinstance(resource_type, ResourceType):
                return False, f"Invalid resource_type: {resource_type}"
            if not isinstance(permission, Permission):
                return False, f"Invalid permission: {permission}"
            
            if resource_type not in self.permissions:
                self.permissions[resource_type] = set()
            
            if permission in self.permissions[resource_type]:
                return False, f"Permission {permission.value} already exists for {resource_type.value}"
            
            self.permissions[resource_type].add(permission)
            self.updated_at = datetime.now()
            self.clear_cache()
            
            return True, f"Permission {permission.value} added to {resource_type.value}"
        except Exception as e:
            return False, f"Error adding permission: {str(e)}"
    
    def remove_permission(
        self,
        resource_type: ResourceType,
        permission: Permission,
    ) -> Tuple[bool, str]:
        try:
            if not isinstance(resource_type, ResourceType):
                return False, f"Invalid resource_type: {resource_type}"
            if not isinstance(permission, Permission):
                return False, f"Invalid permission: {permission}"
            
            if resource_type not in self.permissions:
                return False, f"No permissions found for {resource_type.value}"
            
            if permission not in self.permissions[resource_type]:
                return False, f"Permission {permission.value} not found for {resource_type.value}"
            
            self.permissions[resource_type].remove(permission)
            self.updated_at = datetime.now()
            self.clear_cache()
            
            if not self.permissions[resource_type]:
                del self.permissions[resource_type]
            
            return True, f"Permission {permission.value} removed from {resource_type.value}"
        except Exception as e:
            return False, f"Error removing permission: {str(e)}"
    
    def add_inheritance(self, parent_role: Role) -> Tuple[bool, str]:
        try:
            if not isinstance(parent_role, Role):
                return False, f"Invalid parent_role: {parent_role}"
            
            if parent_role == self.role:
                return False, "Cannot inherit from self"
            
            if parent_role in self.inherits_from:
                return False, f"Already inheriting from {parent_role.value}"
            
            self.inherits_from.append(parent_role)
            self.updated_at = datetime.now()
            self.clear_cache()
            
            return True, f"Added inheritance from {parent_role.value}"
        except Exception as e:
            return False, f"Error adding inheritance: {str(e)}"
    
    def remove_inheritance(self, parent_role: Role) -> Tuple[bool, str]:
        try:
            if parent_role not in self.inherits_from:
                return False, f"Not inheriting from {parent_role.value}"
            
            self.inherits_from.remove(parent_role)
            self.updated_at = datetime.now()
            self.clear_cache()
            
            return True, f"Removed inheritance from {parent_role.value}"
        except Exception as e:
            return False, f"Error removing inheritance: {str(e)}"
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "role": self.role.value,
            "role_name": self.role_name,
            "description": self.description,
            "permissions": {
                rt.value: [p.value for p in perms]
                for rt, perms in self.permissions.items()
            },
            "inherits_from": [r.value for r in self.inherits_from],
            "access_scope": self.access_scope.to_dict(),
            "is_system_role": self.is_system_role,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "created_by": self.created_by,
            "metadata": self.metadata,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RoleDefinition":
        permissions = {}
        if "permissions" in data:
            for rt_str, perms_list in data["permissions"].items():
                try:
                    rt = ResourceType(rt_str)
                    permissions[rt] = {Permission(p) for p in perms_list}
                except (ValueError, KeyError):
                    continue
        
        inherits_from = []
        if "inherits_from" in data:
            for role_str in data["inherits_from"]:
                try:
                    inherits_from.append(Role(role_str))
                except ValueError:
                    continue
        
        access_scope = AccessScope()
        if "access_scope" in data:
            access_scope = AccessScope.from_dict(data["access_scope"])
        
        created_at = datetime.now()
        if "created_at" in data:
            try:
                created_at = datetime.fromisoformat(data["created_at"])
            except ValueError:
                pass
        
        updated_at = datetime.now()
        if "updated_at" in data:
            try:
                updated_at = datetime.fromisoformat(data["updated_at"])
            except ValueError:
                pass
        
        return cls(
            role=Role(data.get("role", "patient")),
            role_name=data.get("role_name", "Unknown Role"),
            description=data.get("description", ""),
            permissions=permissions,
            inherits_from=inherits_from,
            access_scope=access_scope,
            is_system_role=data.get("is_system_role", True),
            created_at=created_at,
            updated_at=updated_at,
            created_by=data.get("created_by", ""),
            metadata=data.get("metadata", {}),
        )


def get_default_role_definition(role: Role) -> Optional[RoleDefinition]:
    default_roles = {
        Role.SUPER_ADMIN: RoleDefinition(
            role=Role.SUPER_ADMIN,
            role_name="Super Administrator",
            description="Full system access with all permissions",
            permissions={
                rt: {p for p in Permission} for rt in ResourceType
            },
            access_scope=AccessScope(
                allow_sensitive_data=True,
                allow_phi_access=True,
            ),
            is_system_role=True,
        ),
        Role.ADMIN: RoleDefinition(
            role=Role.ADMIN,
            role_name="Administrator",
            description="System administrator with most permissions",
            permissions={
                ResourceType.PATIENT_RECORD: {Permission.READ, Permission.WRITE, Permission.DELETE, Permission.EXPORT, Permission.PRINT},
                ResourceType.MEDICAL_IMAGE: {Permission.READ, Permission.WRITE, Permission.DELETE, Permission.EXPORT},
                ResourceType.LAB_RESULT: {Permission.READ, Permission.WRITE, Permission.DELETE, Permission.EXPORT},
                ResourceType.PRESCRIPTION: {Permission.READ, Permission.WRITE, Permission.DELETE, Permission.EXPORT},
                ResourceType.ADMINISTRATIVE: {Permission.READ, Permission.WRITE, Permission.DELETE},
                ResourceType.SYSTEM_CONFIG: {Permission.READ, Permission.WRITE, Permission.CONFIGURE},
                ResourceType.AUDIT_LOG: {Permission.READ, Permission.AUDIT},
                ResourceType.USER_MANAGEMENT: {Permission.READ, Permission.WRITE, Permission.DELETE},
                ResourceType.ROLE_MANAGEMENT: {Permission.READ, Permission.WRITE, Permission.DELETE},
            },
            access_scope=AccessScope(
                allow_sensitive_data=True,
                allow_phi_access=True,
            ),
            is_system_role=True,
        ),
        Role.PHYSICIAN: RoleDefinition(
            role=Role.PHYSICIAN,
            role_name="Physician",
            description="Medical doctor with patient care responsibilities",
            permissions={
                ResourceType.PATIENT_RECORD: {Permission.READ, Permission.WRITE, Permission.EXPORT, Permission.PRINT},
                ResourceType.MEDICAL_IMAGE: {Permission.READ, Permission.WRITE, Permission.EXPORT},
                ResourceType.LAB_RESULT: {Permission.READ, Permission.WRITE, Permission.EXPORT},
                ResourceType.PRESCRIPTION: {Permission.READ, Permission.WRITE, Permission.EXPORT},
            },
            access_scope=AccessScope(
                allow_sensitive_data=True,
                allow_phi_access=True,
            ),
            is_system_role=True,
        ),
        Role.NURSE: RoleDefinition(
            role=Role.NURSE,
            role_name="Nurse",
            description="Nursing staff with limited patient record access",
            permissions={
                ResourceType.PATIENT_RECORD: {Permission.READ, Permission.WRITE, Permission.PRINT},
                ResourceType.LAB_RESULT: {Permission.READ},
                ResourceType.MEDICAL_IMAGE: {Permission.READ},
                ResourceType.PRESCRIPTION: {Permission.READ},
            },
            access_scope=AccessScope(
                allow_phi_access=True,
            ),
            is_system_role=True,
        ),
        Role.PHARMACIST: RoleDefinition(
            role=Role.PHARMACIST,
            role_name="Pharmacist",
            description="Pharmacy staff with prescription access",
            permissions={
                ResourceType.PRESCRIPTION: {Permission.READ, Permission.WRITE, Permission.EXPORT, Permission.PRINT},
                ResourceType.PATIENT_RECORD: {Permission.READ},
            },
            access_scope=AccessScope(
                allow_phi_access=True,
            ),
            is_system_role=True,
        ),
        Role.LAB_TECH: RoleDefinition(
            role=Role.LAB_TECH,
            role_name="Lab Technician",
            description="Laboratory staff with lab result access",
            permissions={
                ResourceType.LAB_RESULT: {Permission.READ, Permission.WRITE, Permission.EXPORT},
                ResourceType.PATIENT_RECORD: {Permission.READ},
            },
            access_scope=AccessScope(
                allow_phi_access=True,
            ),
            is_system_role=True,
        ),
        Role.PATIENT: RoleDefinition(
            role=Role.PATIENT,
            role_name="Patient",
            description="Patient with limited access to own records",
            permissions={
                ResourceType.PATIENT_RECORD: {Permission.READ, Permission.EXPORT},
                ResourceType.LAB_RESULT: {Permission.READ},
                ResourceType.PRESCRIPTION: {Permission.READ},
            },
            access_scope=AccessScope(
                allow_phi_access=True,
            ),
            is_system_role=True,
        ),
        Role.RESEARCHER: RoleDefinition(
            role=Role.RESEARCHER,
            role_name="Researcher",
            description="Research staff with de-identified data access",
            permissions={
                ResourceType.PATIENT_RECORD: {Permission.READ, Permission.EXPORT},
                ResourceType.LAB_RESULT: {Permission.READ},
            },
            access_scope=AccessScope(
                allow_sensitive_data=False,
                allow_phi_access=False,
            ),
            is_system_role=True,
        ),
        Role.BILLING_STAFF: RoleDefinition(
            role=Role.BILLING_STAFF,
            role_name="Billing Staff",
            description="Billing department staff",
            permissions={
                ResourceType.BILLING: {Permission.READ, Permission.WRITE, Permission.EXPORT, Permission.PRINT},
                ResourceType.PATIENT_RECORD: {Permission.READ},
            },
            access_scope=AccessScope(
                allow_phi_access=True,
            ),
            is_system_role=True,
        ),
        Role.RECEPTIONIST: RoleDefinition(
            role=Role.RECEPTIONIST,
            role_name="Receptionist",
            description="Front desk staff with scheduling access",
            permissions={
                ResourceType.PATIENT_RECORD: {Permission.READ},
                ResourceType.ADMINISTRATIVE: {Permission.READ, Permission.WRITE},
            },
            access_scope=AccessScope(
                allow_phi_access=True,
            ),
            is_system_role=True,
        ),
        Role.RADIOLOGIST: RoleDefinition(
            role=Role.RADIOLOGIST,
            role_name="Radiologist",
            description="Radiology specialist with image access",
            permissions={
                ResourceType.MEDICAL_IMAGE: {Permission.READ, Permission.WRITE, Permission.EXPORT, Permission.PRINT},
                ResourceType.PATIENT_RECORD: {Permission.READ, Permission.WRITE},
                ResourceType.LAB_RESULT: {Permission.READ},
            },
            access_scope=AccessScope(
                allow_sensitive_data=True,
                allow_phi_access=True,
            ),
            is_system_role=True,
        ),
        Role.CARDIOLOGIST: RoleDefinition(
            role=Role.CARDIOLOGIST,
            role_name="Cardiologist",
            description="Cardiology specialist",
            permissions={
                ResourceType.PATIENT_RECORD: {Permission.READ, Permission.WRITE, Permission.EXPORT, Permission.PRINT},
                ResourceType.MEDICAL_IMAGE: {Permission.READ, Permission.EXPORT},
                ResourceType.LAB_RESULT: {Permission.READ, Permission.WRITE},
                ResourceType.PRESCRIPTION: {Permission.READ, Permission.WRITE},
            },
            access_scope=AccessScope(
                allow_sensitive_data=True,
                allow_phi_access=True,
            ),
            is_system_role=True,
        ),
        Role.SURGEON: RoleDefinition(
            role=Role.SURGEON,
            role_name="Surgeon",
            description="Surgical specialist",
            permissions={
                ResourceType.PATIENT_RECORD: {Permission.READ, Permission.WRITE, Permission.EXPORT, Permission.PRINT},
                ResourceType.MEDICAL_IMAGE: {Permission.READ, Permission.EXPORT},
                ResourceType.LAB_RESULT: {Permission.READ, Permission.WRITE},
                ResourceType.PRESCRIPTION: {Permission.READ, Permission.WRITE},
            },
            access_scope=AccessScope(
                allow_sensitive_data=True,
                allow_phi_access=True,
            ),
            is_system_role=True,
        ),
    }
    
    return default_roles.get(role)


@dataclass
class UserAccessRecord:
    record_id: str = field(default_factory=lambda: str(uuid4()))
    user_id: str = ""
    user_name: str = ""
    user_email: str = ""
    role: Role = Role.PATIENT
    custom_roles: List[Role] = field(default_factory=list)
    additional_permissions: Dict[ResourceType, Set[Permission]] = field(default_factory=dict)
    denied_permissions: Dict[ResourceType, Set[Permission]] = field(default_factory=dict)
    access_scope: AccessScope = field(default_factory=AccessScope)
    
    department: str = ""
    position: str = ""
    employee_id: str = ""
    
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    last_login_at: Optional[datetime] = None
    last_activity_at: Optional[datetime] = None
    
    is_active: bool = True
    is_locked: bool = False
    lock_reason: str = ""
    locked_at: Optional[datetime] = None
    
    password_expiry_at: Optional[datetime] = None
    must_change_password: bool = False
    
    allowed_resource_ids: Set[str] = field(default_factory=set)
    denied_resource_ids: Set[str] = field(default_factory=set)
    
    allowed_patient_ids: Set[str] = field(default_factory=set)
    denied_patient_ids: Set[str] = field(default_factory=set)
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "record_id": self.record_id,
            "user_id": self.user_id,
            "user_name": self.user_name,
            "user_email": self.user_email,
            "role": self.role.value,
            "custom_roles": [r.value for r in self.custom_roles],
            "additional_permissions": {
                rt.value: [p.value for p in perms]
                for rt, perms in self.additional_permissions.items()
            },
            "denied_permissions": {
                rt.value: [p.value for p in perms]
                for rt, perms in self.denied_permissions.items()
            },
            "access_scope": self.access_scope.to_dict(),
            "department": self.department,
            "position": self.position,
            "employee_id": self.employee_id,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "last_login_at": self.last_login_at.isoformat() if self.last_login_at else None,
            "last_activity_at": self.last_activity_at.isoformat() if self.last_activity_at else None,
            "is_active": self.is_active,
            "is_locked": self.is_locked,
            "lock_reason": self.lock_reason,
            "locked_at": self.locked_at.isoformat() if self.locked_at else None,
            "password_expiry_at": self.password_expiry_at.isoformat() if self.password_expiry_at else None,
            "must_change_password": self.must_change_password,
            "allowed_resource_ids": list(self.allowed_resource_ids),
            "denied_resource_ids": list(self.denied_resource_ids),
            "allowed_patient_ids": list(self.allowed_patient_ids),
            "denied_patient_ids": list(self.denied_patient_ids),
            "metadata": self.metadata,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "UserAccessRecord":
        additional_permissions = {}
        if "additional_permissions" in data:
            for rt_str, perms_list in data["additional_permissions"].items():
                try:
                    rt = ResourceType(rt_str)
                    additional_permissions[rt] = {Permission(p) for p in perms_list}
                except (ValueError, KeyError):
                    continue
        
        denied_permissions = {}
        if "denied_permissions" in data:
            for rt_str, perms_list in data["denied_permissions"].items():
                try:
                    rt = ResourceType(rt_str)
                    denied_permissions[rt] = {Permission(p) for p in perms_list}
                except (ValueError, KeyError):
                    continue
        
        custom_roles = []
        if "custom_roles" in data:
            for role_str in data["custom_roles"]:
                try:
                    custom_roles.append(Role(role_str))
                except ValueError:
                    continue
        
        access_scope = AccessScope()
        if "access_scope" in data:
            access_scope = AccessScope.from_dict(data["access_scope"])
        
        def parse_datetime(value: Optional[str]) -> Optional[datetime]:
            if not value:
                return None
            try:
                return datetime.fromisoformat(value)
            except ValueError:
                return None
        
        return cls(
            record_id=data.get("record_id", str(uuid4())),
            user_id=data.get("user_id", ""),
            user_name=data.get("user_name", ""),
            user_email=data.get("user_email", ""),
            role=Role(data.get("role", "patient")),
            custom_roles=custom_roles,
            additional_permissions=additional_permissions,
            denied_permissions=denied_permissions,
            access_scope=access_scope,
            department=data.get("department", ""),
            position=data.get("position", ""),
            employee_id=data.get("employee_id", ""),
            created_at=parse_datetime(data.get("created_at")) or datetime.now(),
            updated_at=parse_datetime(data.get("updated_at")) or datetime.now(),
            last_login_at=parse_datetime(data.get("last_login_at")),
            last_activity_at=parse_datetime(data.get("last_activity_at")),
            is_active=data.get("is_active", True),
            is_locked=data.get("is_locked", False),
            lock_reason=data.get("lock_reason", ""),
            locked_at=parse_datetime(data.get("locked_at")),
            password_expiry_at=parse_datetime(data.get("password_expiry_at")),
            must_change_password=data.get("must_change_password", False),
            allowed_resource_ids=set(data.get("allowed_resource_ids", [])),
            denied_resource_ids=set(data.get("denied_resource_ids", [])),
            allowed_patient_ids=set(data.get("allowed_patient_ids", [])),
            denied_patient_ids=set(data.get("denied_patient_ids", [])),
            metadata=data.get("metadata", {}),
        )


class AccessLogManager:
    
    def __init__(
        self,
        log_dir: Optional[str] = None,
        enable_hash_chaining: bool = True,
        max_logs_in_memory: int = 10000,
    ):
        self._logs: List[AccessLogEntry] = []
        self._logs_by_id: Dict[str, AccessLogEntry] = {}
        self._logs_by_user: Dict[str, List[str]] = {}
        self._logs_by_resource: Dict[str, List[str]] = {}
        self._logs_by_action: Dict[str, List[str]] = {}
        
        self._enable_hash_chaining = enable_hash_chaining
        self._max_logs_in_memory = max_logs_in_memory
        self._last_hash: str = ""
        
        self._lock = Lock()
        self._log_dir = log_dir
        
        if self._log_dir:
            os.makedirs(self._log_dir, exist_ok=True)
    
    def _compute_hash(self, entry: AccessLogEntry) -> str:
        import hashlib
        hash_data = {
            "log_id": entry.log_id,
            "timestamp": entry.timestamp.isoformat(),
            "user_id": entry.user_id,
            "action": entry.action.value,
            "resource_type": entry.resource_type.value,
            "resource_id": entry.resource_id,
            "result": entry.result.value,
            "previous_hash": entry.previous_hash,
        }
        
        json_str = json.dumps(hash_data, sort_keys=True)
        return hashlib.sha256(json_str.encode()).hexdigest()
    
    def log_access(
        self,
        user_id: str,
        action: AccessAction,
        resource_type: ResourceType,
        resource_id: str,
        **kwargs,
    ) -> AccessLogEntry:
        start_time = datetime.now()
        
        with self._lock:
            entry = AccessLogEntry(
                user_id=user_id,
                user_name=kwargs.get("user_name", ""),
                user_role=kwargs.get("user_role", ""),
                session_id=kwargs.get("session_id", ""),
                ip_address=kwargs.get("ip_address", ""),
                user_agent=kwargs.get("user_agent", ""),
                action=action,
                resource_type=resource_type,
                resource_id=resource_id,
                resource_name=kwargs.get("resource_name", ""),
                result=kwargs.get("result", AccessResult.ALLOWED),
                reason=kwargs.get("reason", ""),
                details=kwargs.get("details", {}),
                before_value=kwargs.get("before_value"),
                after_value=kwargs.get("after_value"),
                previous_hash=self._last_hash,
            )
            
            execution_time = (datetime.now() - start_time).total_seconds() * 1000
            entry.execution_time_ms = execution_time
            
            if self._enable_hash_chaining:
                entry.hash_chain = self._compute_hash(entry)
                self._last_hash = entry.hash_chain
            
            self._logs.append(entry)
            self._logs_by_id[entry.log_id] = entry
            
            if user_id not in self._logs_by_user:
                self._logs_by_user[user_id] = []
            self._logs_by_user[user_id].append(entry.log_id)
            
            resource_key = f"{resource_type.value}:{resource_id}"
            if resource_key not in self._logs_by_resource:
                self._logs_by_resource[resource_key] = []
            self._logs_by_resource[resource_key].append(entry.log_id)
            
            action_key = action.value
            if action_key not in self._logs_by_action:
                self._logs_by_action[action_key] = []
            self._logs_by_action[action_key].append(entry.log_id)
            
            while len(self._logs) > self._max_logs_in_memory:
                removed = self._logs.pop(0)
                if removed.log_id in self._logs_by_id:
                    del self._logs_by_id[removed.log_id]
                
                if removed.user_id in self._logs_by_user:
                    if removed.log_id in self._logs_by_user[removed.user_id]:
                        self._logs_by_user[removed.user_id].remove(removed.log_id)
                
                resource_key = f"{removed.resource_type.value}:{removed.resource_id}"
                if resource_key in self._logs_by_resource:
                    if removed.log_id in self._logs_by_resource[resource_key]:
                        self._logs_by_resource[resource_key].remove(removed.log_id)
                
                action_key = removed.action.value
                if action_key in self._logs_by_action:
                    if removed.log_id in self._logs_by_action[action_key]:
                        self._logs_by_action[action_key].remove(removed.log_id)
            
            if self._log_dir:
                self._persist_log(entry)
            
            return entry
    
    def _persist_log(self, entry: AccessLogEntry) -> None:
        try:
            date_str = entry.timestamp.strftime("%Y-%m-%d")
            log_file = os.path.join(self._log_dir, f"access_log_{date_str}.json")
            
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")
        except Exception:
            pass
    
    def get_log(self, log_id: str) -> Optional[AccessLogEntry]:
        return self._logs_by_id.get(log_id)
    
    def get_logs_by_user(
        self,
        user_id: str,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        limit: int = 100,
    ) -> List[AccessLogEntry]:
        logs = []
        
        with self._lock:
            log_ids = self._logs_by_user.get(user_id, [])
            
            for log_id in reversed(log_ids):
                log = self._logs_by_id.get(log_id)
                if not log:
                    continue
                
                if start_time and log.timestamp < start_time:
                    continue
                if end_time and log.timestamp > end_time:
                    continue
                
                logs.append(log)
                
                if len(logs) >= limit:
                    break
        
        return logs
    
    def get_logs_by_resource(
        self,
        resource_type: ResourceType,
        resource_id: str,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        limit: int = 100,
    ) -> List[AccessLogEntry]:
        logs = []
        resource_key = f"{resource_type.value}:{resource_id}"
        
        with self._lock:
            log_ids = self._logs_by_resource.get(resource_key, [])
            
            for log_id in reversed(log_ids):
                log = self._logs_by_id.get(log_id)
                if not log:
                    continue
                
                if start_time and log.timestamp < start_time:
                    continue
                if end_time and log.timestamp > end_time:
                    continue
                
                logs.append(log)
                
                if len(logs) >= limit:
                    break
        
        return logs
    
    def get_logs_by_action(
        self,
        action: AccessAction,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        limit: int = 100,
    ) -> List[AccessLogEntry]:
        logs = []
        action_key = action.value
        
        with self._lock:
            log_ids = self._logs_by_action.get(action_key, [])
            
            for log_id in reversed(log_ids):
                log = self._logs_by_id.get(log_id)
                if not log:
                    continue
                
                if start_time and log.timestamp < start_time:
                    continue
                if end_time and log.timestamp > end_time:
                    continue
                
                logs.append(log)
                
                if len(logs) >= limit:
                    break
        
        return logs
    
    def get_denied_access_logs(
        self,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        limit: int = 100,
    ) -> List[AccessLogEntry]:
        logs = []
        
        with self._lock:
            for log in reversed(self._logs):
                if log.result != AccessResult.ALLOWED:
                    if start_time and log.timestamp < start_time:
                        continue
                    if end_time and log.timestamp > end_time:
                        continue
                    
                    logs.append(log)
                    
                    if len(logs) >= limit:
                        break
        
        return logs
    
    def get_suspicious_activity_logs(
        self,
        threshold_per_hour: int = 10,
        lookback_hours: int = 24,
    ) -> List[Dict[str, Any]]:
        suspicious = []
        end_time = datetime.now()
        start_time = end_time - timedelta(hours=lookback_hours)
        
        with self._lock:
            user_access_counts: Dict[str, int] = {}
            user_denied_counts: Dict[str, int] = {}
            
            for log in self._logs:
                if log.timestamp < start_time:
                    continue
                
                user_access_counts[log.user_id] = user_access_counts.get(log.user_id, 0) + 1
                
                if log.result != AccessResult.ALLOWED:
                    user_denied_counts[log.user_id] = user_denied_counts.get(log.user_id, 0) + 1
            
            for user_id, count in user_access_counts.items():
                if count > threshold_per_hour * lookback_hours:
                    suspicious.append({
                        "user_id": user_id,
                        "activity_type": "high_volume_access",
                        "count": count,
                        "threshold": threshold_per_hour * lookback_hours,
                        "severity": "medium",
                    })
            
            for user_id, count in user_denied_counts.items():
                if count > 3:
                    suspicious.append({
                        "user_id": user_id,
                        "activity_type": "multiple_denials",
                        "count": count,
                        "threshold": 3,
                        "severity": "high",
                    })
        
        return suspicious
    
    def verify_hash_chain(self) -> Tuple[bool, List[str]]:
        if not self._enable_hash_chaining:
            return True, []
        
        with self._lock:
            issues = []
            previous_hash = ""
            
            for log in self._logs:
                if log.previous_hash != previous_hash:
                    issues.append(
                        f"Log {log.log_id}: Previous hash mismatch. "
                        f"Expected: {previous_hash}, Got: {log.previous_hash}"
                    )
                
                computed_hash = self._compute_hash(log)
                if computed_hash != log.hash_chain:
                    issues.append(
                        f"Log {log.log_id}: Hash chain invalid. "
                        f"Expected: {computed_hash}, Got: {log.hash_chain}"
                    )
                
                previous_hash = log.hash_chain
        
        return len(issues) == 0, issues
    
    def export_logs(
        self,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        format: str = "json",
    ) -> Union[List[Dict[str, Any]], str]:
        logs = []
        
        with self._lock:
            for log in self._logs:
                if start_time and log.timestamp < start_time:
                    continue
                if end_time and log.timestamp > end_time:
                    continue
                
                logs.append(log.to_dict())
        
        if format == "json_string":
            return json.dumps(logs, indent=2, ensure_ascii=False, default=str)
        
        return logs
    
    def clear_old_logs(self, older_than_days: int = 90) -> int:
        cutoff = datetime.now() - timedelta(days=older_than_days)
        removed_count = 0
        
        with self._lock:
            to_remove = [log for log in self._logs if log.timestamp < cutoff]
            removed_count = len(to_remove)
            
            for log in to_remove:
                if log.log_id in self._logs_by_id:
                    del self._logs_by_id[log.log_id]
                
                if log.user_id in self._logs_by_user:
                    if log.log_id in self._logs_by_user[log.user_id]:
                        self._logs_by_user[log.user_id].remove(log.log_id)
                
                resource_key = f"{log.resource_type.value}:{log.resource_id}"
                if resource_key in self._logs_by_resource:
                    if log.log_id in self._logs_by_resource[resource_key]:
                        self._logs_by_resource[resource_key].remove(log.log_id)
                
                action_key = log.action.value
                if action_key in self._logs_by_action:
                    if log.log_id in self._logs_by_action[action_key]:
                        self._logs_by_action[action_key].remove(log.log_id)
            
            self._logs = [log for log in self._logs if log.timestamp >= cutoff]
        
        return removed_count
    
    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            now = datetime.now()
            last_24h = now - timedelta(hours=24)
            last_7d = now - timedelta(days=7)
            
            stats = {
                "total_logs": len(self._logs),
                "unique_users": len(self._logs_by_user),
                "unique_resources": len(self._logs_by_resource),
                "last_24h": {
                    "total": 0,
                    "allowed": 0,
                    "denied": 0,
                },
                "last_7d": {
                    "total": 0,
                    "allowed": 0,
                    "denied": 0,
                },
                "action_distribution": {},
                "resource_distribution": {},
            }
            
            for log in self._logs:
                action_key = log.action.value
                if action_key not in stats["action_distribution"]:
                    stats["action_distribution"][action_key] = 0
                stats["action_distribution"][action_key] += 1
                
                if log.timestamp >= last_24h:
                    stats["last_24h"]["total"] += 1
                    if log.result == AccessResult.ALLOWED:
                        stats["last_24h"]["allowed"] += 1
                    else:
                        stats["last_24h"]["denied"] += 1
                
                if log.timestamp >= last_7d:
                    stats["last_7d"]["total"] += 1
                    if log.result == AccessResult.ALLOWED:
                        stats["last_7d"]["allowed"] += 1
                    else:
                        stats["last_7d"]["denied"] += 1
            
            return stats


class AccessControlManager:
    
    def __init__(
        self,
        enable_least_privilege: bool = True,
        enable_audit: bool = True,
        log_dir: Optional[str] = None,
        persistence_path: Optional[str] = None,
    ):
        self._role_definitions: Dict[Role, RoleDefinition] = {}
        self._user_access: Dict[str, UserAccessRecord] = {}
        
        self._enable_least_privilege = enable_least_privilege
        self._enable_audit = enable_audit
        
        self._log_manager = AccessLogManager(log_dir=log_dir)
        self._persistence_path = persistence_path
        
        self._permission_cache: Dict[Tuple[str, ResourceType, Permission], Tuple[bool, str]] = {}
        self._cache_ttl_seconds = 60
        self._cache_timestamps: Dict[Tuple[str, ResourceType, Permission], datetime] = {}
        
        self._lock = Lock()
        
        self._initialize_default_roles()
        
        if self._persistence_path:
            self._load_from_persistence()
    
    def _initialize_default_roles(self) -> None:
        for role in Role:
            role_def = get_default_role_definition(role)
            if role_def:
                self._role_definitions[role] = role_def
    
    def _clear_cache(self) -> None:
        with self._lock:
            self._permission_cache.clear()
            self._cache_timestamps.clear()
    
    def _is_cache_valid(self, cache_key: Tuple[str, ResourceType, Permission]) -> bool:
        if cache_key not in self._cache_timestamps:
            return False
        
        timestamp = self._cache_timestamps[cache_key]
        age = (datetime.now() - timestamp).total_seconds()
        
        return age < self._cache_ttl_seconds
    
    def _load_from_persistence(self) -> None:
        if not self._persistence_path:
            return
        
        try:
            persistence_path = Path(self._persistence_path)
            
            roles_file = persistence_path / "roles.json"
            if roles_file.exists():
                with open(roles_file, "r", encoding="utf-8") as f:
                    roles_data = json.load(f)
                    for role_str, role_def_dict in roles_data.items():
                        try:
                            role_def = RoleDefinition.from_dict(role_def_dict)
                            self._role_definitions[role_def.role] = role_def
                        except Exception:
                            pass
            
            users_file = persistence_path / "users.json"
            if users_file.exists():
                with open(users_file, "r", encoding="utf-8") as f:
                    users_data = json.load(f)
                    for user_id, user_dict in users_data.items():
                        try:
                            user_record = UserAccessRecord.from_dict(user_dict)
                            self._user_access[user_id] = user_record
                        except Exception:
                            pass
        
        except Exception:
            pass
    
    def _save_to_persistence(self) -> None:
        if not self._persistence_path:
            return
        
        try:
            persistence_path = Path(self._persistence_path)
            persistence_path.mkdir(parents=True, exist_ok=True)
            
            roles_data = {}
            for role, role_def in self._role_definitions.items():
                roles_data[role.value] = role_def.to_dict()
            
            roles_file = persistence_path / "roles.json"
            with open(roles_file, "w", encoding="utf-8") as f:
                json.dump(roles_data, f, indent=2, ensure_ascii=False, default=str)
            
            users_data = {}
            for user_id, user_record in self._user_access.items():
                users_data[user_id] = user_record.to_dict()
            
            users_file = persistence_path / "users.json"
            with open(users_file, "w", encoding="utf-8") as f:
                json.dump(users_data, f, indent=2, ensure_ascii=False, default=str)
        
        except Exception:
            pass
    
    def _validate_input(
        self,
        user_id: Optional[str] = None,
        resource_type: Optional[ResourceType] = None,
        permission: Optional[Permission] = None,
        resource_id: Optional[str] = None,
    ) -> Tuple[bool, str]:
        if user_id is not None:
            if not isinstance(user_id, str) or len(user_id.strip()) == 0:
                return False, f"Invalid user_id: must be non-empty string"
        
        if resource_type is not None:
            if not isinstance(resource_type, ResourceType):
                return False, f"Invalid resource_type: must be ResourceType enum"
        
        if permission is not None:
            if not isinstance(permission, Permission):
                return False, f"Invalid permission: must be Permission enum"
        
        if resource_id is not None:
            if not isinstance(resource_id, str):
                return False, f"Invalid resource_id: must be string"
        
        return True, "Valid"
    
    def get_role_definition(self, role: Role) -> Optional[RoleDefinition]:
        try:
            valid, reason = self._validate_input(resource_type=None)
            if not valid:
                return None
            
            return self._role_definitions.get(role)
        except Exception:
            return None
    
    def add_role_definition(self, role_def: RoleDefinition) -> Tuple[bool, str]:
        try:
            if not isinstance(role_def, RoleDefinition):
                return False, "Invalid role definition"
            
            if role_def.role in self._role_definitions:
                existing = self._role_definitions[role_def.role]
                if existing.is_system_role:
                    return False, f"Cannot modify system role: {role_def.role.value}"
            
            self._role_definitions[role_def.role] = role_def
            self._clear_cache()
            self._save_to_persistence()
            
            return True, f"Role {role_def.role.value} added successfully"
        except Exception as e:
            return False, f"Error adding role: {str(e)}"
    
    def create_user_access(
        self,
        user_id: str,
        user_name: str,
        role: Role,
        **kwargs,
    ) -> Tuple[Optional[UserAccessRecord], str]:
        try:
            valid, reason = self._validate_input(user_id=user_id)
            if not valid:
                return None, reason
            
            if not isinstance(role, Role):
                return None, f"Invalid role: {role}"
            
            if role not in self._role_definitions:
                return None, f"Role not defined: {role.value}"
            
            if user_id in self._user_access:
                return None, f"User access record already exists for: {user_id}"
            
            access_record = UserAccessRecord(
                user_id=user_id,
                user_name=user_name,
                user_email=kwargs.get("user_email", ""),
                role=role,
                custom_roles=kwargs.get("custom_roles", []),
                additional_permissions=kwargs.get("additional_permissions", {}),
                denied_permissions=kwargs.get("denied_permissions", {}),
                access_scope=kwargs.get("access_scope", AccessScope()),
                department=kwargs.get("department", ""),
                position=kwargs.get("position", ""),
                employee_id=kwargs.get("employee_id", ""),
                is_active=kwargs.get("is_active", True),
            )
            
            self._user_access[user_id] = access_record
            self._save_to_persistence()
            
            if self._enable_audit:
                self._log_manager.log_access(
                    user_id="system",
                    action=AccessAction.MODIFY,
                    resource_type=ResourceType.USER_MANAGEMENT,
                    resource_id=user_id,
                    user_name="System",
                    user_role="system",
                    result=AccessResult.ALLOWED,
                    reason=f"Created user access record for {user_id}",
                    details={"role": role.value, "user_name": user_name},
                )
            
            return access_record, f"User access record created for {user_id}"
        except Exception as e:
            return None, f"Error creating user access: {str(e)}"
    
    def get_user_access(self, user_id: str) -> Optional[UserAccessRecord]:
        try:
            valid, reason = self._validate_input(user_id=user_id)
            if not valid:
                return None
            
            return self._user_access.get(user_id)
        except Exception:
            return None
    
    def update_user_role(
        self,
        user_id: str,
        new_role: Role,
        **kwargs,
    ) -> Tuple[bool, str]:
        try:
            valid, reason = self._validate_input(user_id=user_id)
            if not valid:
                return False, reason
            
            if user_id not in self._user_access:
                return False, f"User access record not found: {user_id}"
            
            if not isinstance(new_role, Role):
                return False, f"Invalid role: {new_role}"
            
            if new_role not in self._role_definitions:
                return False, f"Role not defined: {new_role.value}"
            
            old_role = self._user_access[user_id].role
            self._user_access[user_id].role = new_role
            self._user_access[user_id].updated_at = datetime.now()
            
            self._clear_cache()
            self._save_to_persistence()
            
            if self._enable_audit:
                self._log_manager.log_access(
                    user_id=kwargs.get("operator_id", "system"),
                    action=AccessAction.MODIFY,
                    resource_type=ResourceType.USER_MANAGEMENT,
                    resource_id=user_id,
                    user_name=kwargs.get("operator_name", "System"),
                    result=AccessResult.ALLOWED,
                    reason=f"Updated user role from {old_role.value} to {new_role.value}",
                    details={
                        "old_role": old_role.value,
                        "new_role": new_role.value,
                    },
                    before_value=old_role.value,
                    after_value=new_role.value,
                )
            
            return True, f"User role updated from {old_role.value} to {new_role.value}"
        except Exception as e:
            return False, f"Error updating user role: {str(e)}"
    
    def add_user_permission(
        self,
        user_id: str,
        resource_type: ResourceType,
        permission: Permission,
        **kwargs,
    ) -> Tuple[bool, str]:
        try:
            valid, reason = self._validate_input(
                user_id=user_id,
                resource_type=resource_type,
                permission=permission,
            )
            if not valid:
                return False, reason
            
            if user_id not in self._user_access:
                return False, f"User access record not found: {user_id}"
            
            access = self._user_access[user_id]
            
            if resource_type not in access.additional_permissions:
                access.additional_permissions[resource_type] = set()
            
            if permission in access.additional_permissions[resource_type]:
                return False, f"Permission already exists for user"
            
            access.additional_permissions[resource_type].add(permission)
            access.updated_at = datetime.now()
            
            self._clear_cache()
            self._save_to_persistence()
            
            if self._enable_audit:
                self._log_manager.log_access(
                    user_id=kwargs.get("operator_id", "system"),
                    action=AccessAction.MODIFY,
                    resource_type=ResourceType.USER_MANAGEMENT,
                    resource_id=user_id,
                    user_name=kwargs.get("operator_name", "System"),
                    result=AccessResult.ALLOWED,
                    reason=f"Added permission {permission.value} for {resource_type.value}",
                    details={
                        "resource_type": resource_type.value,
                        "permission": permission.value,
                    },
                )
            
            return True, f"Permission added successfully"
        except Exception as e:
            return False, f"Error adding user permission: {str(e)}"
    
    def remove_user_permission(
        self,
        user_id: str,
        resource_type: ResourceType,
        permission: Permission,
        **kwargs,
    ) -> Tuple[bool, str]:
        try:
            valid, reason = self._validate_input(
                user_id=user_id,
                resource_type=resource_type,
                permission=permission,
            )
            if not valid:
                return False, reason
            
            if user_id not in self._user_access:
                return False, f"User access record not found: {user_id}"
            
            access = self._user_access[user_id]
            
            if resource_type not in access.additional_permissions:
                return False, f"No permissions found for {resource_type.value}"
            
            if permission not in access.additional_permissions[resource_type]:
                return False, f"Permission not found for user"
            
            access.additional_permissions[resource_type].remove(permission)
            access.updated_at = datetime.now()
            
            if not access.additional_permissions[resource_type]:
                del access.additional_permissions[resource_type]
            
            self._clear_cache()
            self._save_to_persistence()
            
            if self._enable_audit:
                self._log_manager.log_access(
                    user_id=kwargs.get("operator_id", "system"),
                    action=AccessAction.MODIFY,
                    resource_type=ResourceType.USER_MANAGEMENT,
                    resource_id=user_id,
                    user_name=kwargs.get("operator_name", "System"),
                    result=AccessResult.ALLOWED,
                    reason=f"Removed permission {permission.value} for {resource_type.value}",
                    details={
                        "resource_type": resource_type.value,
                        "permission": permission.value,
                    },
                )
            
            return True, f"Permission removed successfully"
        except Exception as e:
            return False, f"Error removing user permission: {str(e)}"
    
    def _check_time_window(self, access_scope: AccessScope) -> Tuple[bool, str]:
        if not access_scope.time_windows:
            return True, "No time restrictions"
        
        now = datetime.now()
        current_day = now.weekday()
        current_hour = now.hour
        current_minute = now.minute
        
        for window in access_scope.time_windows:
            try:
                days = window.get("days", [0, 1, 2, 3, 4])
                start_hour = window.get("start_hour", 8)
                end_hour = window.get("end_hour", 18)
                
                if current_day not in days:
                    continue
                
                if start_hour <= current_hour < end_hour:
                    return True, f"Access allowed in time window {start_hour}:00-{end_hour}:00"
            except Exception:
                continue
        
        return False, "Access denied outside of allowed time windows"
    
    def _check_ip_restriction(self, access_scope: AccessScope, ip_address: str) -> Tuple[bool, str]:
        if not access_scope.allowed_ips:
            return True, "No IP restrictions"
        
        if ip_address in access_scope.allowed_ips:
            return True, f"IP {ip_address} is allowed"
        
        return False, f"IP {ip_address} is not in allowed list"
    
    def _check_scope_restrictions(
        self,
        access_scope: AccessScope,
        resource_type: ResourceType,
        resource_id: str,
        patient_id: Optional[str] = None,
        department: Optional[str] = None,
        ip_address: Optional[str] = None,
    ) -> Tuple[bool, str]:
        if access_scope.departments and department:
            if department not in access_scope.departments:
                return False, f"Access denied: department {department} not in allowed list"
        
        if access_scope.time_windows:
            allowed, reason = self._check_time_window(access_scope)
            if not allowed:
                return False, reason
        
        if access_scope.allowed_ips and ip_address:
            allowed, reason = self._check_ip_restriction(access_scope, ip_address)
            if not allowed:
                return False, reason
        
        return True, "All scope restrictions satisfied"
    
    def check_permission(
        self,
        user_id: str,
        resource_type: ResourceType,
        permission: Permission,
        resource_id: Optional[str] = None,
        patient_id: Optional[str] = None,
        department: Optional[str] = None,
        ip_address: Optional[str] = None,
        session_id: Optional[str] = None,
        user_agent: Optional[str] = None,
        **kwargs,
    ) -> Tuple[AccessResult, str]:
        start_time = datetime.now()
        result = AccessResult.ALLOWED
        reason = ""
        
        try:
            valid, validation_reason = self._validate_input(
                user_id=user_id,
                resource_type=resource_type,
                permission=permission,
                resource_id=resource_id,
            )
            if not valid:
                result = AccessResult.INVALID_RESOURCE
                reason = validation_reason
                return result, reason
            
            cache_key = (user_id, resource_type, permission)
            
            with self._lock:
                if self._is_cache_valid(cache_key):
                    cached_result, cached_reason = self._permission_cache[cache_key]
                    if cached_result:
                        result = AccessResult.ALLOWED
                        reason = cached_reason + " (cached)"
                    else:
                        result = AccessResult.PERMISSION_DENIED
                        reason = cached_reason + " (cached)"
                    
                    if self._enable_audit:
                        execution_time = (datetime.now() - start_time).total_seconds() * 1000
                        access = self._user_access.get(user_id)
                        self._log_manager.log_access(
                            user_id=user_id,
                            action=self._permission_to_action(permission),
                            resource_type=resource_type,
                            resource_id=resource_id or "unknown",
                            user_name=access.user_name if access else "",
                            user_role=access.role.value if access else "",
                            session_id=session_id or "",
                            ip_address=ip_address or "",
                            user_agent=user_agent or "",
                            result=result,
                            reason=reason,
                            execution_time_ms=execution_time,
                        )
                    
                    return result, reason
            
            if user_id not in self._user_access:
                result = AccessResult.INVALID_USER
                reason = f"User access record not found: {user_id}"
                
                if self._enable_audit:
                    execution_time = (datetime.now() - start_time).total_seconds() * 1000
                    self._log_manager.log_access(
                        user_id=user_id,
                        action=self._permission_to_action(permission),
                        resource_type=resource_type,
                        resource_id=resource_id or "unknown",
                        session_id=session_id or "",
                        ip_address=ip_address or "",
                        user_agent=user_agent or "",
                        result=result,
                        reason=reason,
                        execution_time_ms=execution_time,
                    )
                
                return result, reason
            
            access = self._user_access[user_id]
            
            if not access.is_active:
                result = AccessResult.INACTIVE_USER
                reason = "User access is inactive"
            
            elif access.is_locked:
                result = AccessResult.DENIED
                reason = f"User account is locked: {access.lock_reason}"
            
            else:
                if resource_type in access.denied_permissions:
                    if permission in access.denied_permissions[resource_type]:
                        result = AccessResult.PERMISSION_DENIED
                        reason = "Permission explicitly denied"
                
                else:
                    role_def = self._role_definitions.get(access.role)
                    has_permission = False
                    
                    if role_def:
                        has_permission, reason = role_def.has_permission(resource_type, permission)
                    
                    if not has_permission:
                        for custom_role in access.custom_roles:
                            custom_role_def = self._role_definitions.get(custom_role)
                            if custom_role_def:
                                has_custom_perm, custom_reason = custom_role_def.has_permission(
                                    resource_type, permission
                                )
                                if has_custom_perm:
                                    has_permission = True
                                    reason = custom_reason
                                    break
                    
                    if not has_permission:
                        if resource_type in access.additional_permissions:
                            if permission in access.additional_permissions[resource_type]:
                                has_permission = True
                                reason = "Permission granted via additional permissions"
                    
                    if not has_permission:
                        result = AccessResult.PERMISSION_DENIED
                        reason = f"Permission {permission.value} not granted for {resource_type.value}"
            
            if result == AccessResult.ALLOWED:
                if resource_id and resource_id in access.denied_resource_ids:
                    result = AccessResult.RESOURCE_DENIED
                    reason = "Access to specific resource denied"
                
                elif patient_id and patient_id in access.denied_patient_ids:
                    result = AccessResult.RESOURCE_DENIED
                    reason = "Access to specific patient denied"
                
                else:
                    has_explicit_resource_access = (
                        resource_id and resource_id in access.allowed_resource_ids
                    )
                    has_explicit_patient_access = (
                        patient_id and patient_id in access.allowed_patient_ids
                    )
                    
                    if (
                        access.allowed_resource_ids
                        and not access.allowed_patient_ids
                        and not has_explicit_resource_access
                    ):
                        result = AccessResult.SCOPE_DENIED
                        reason = "Resource not in allowed list"
                    
                    elif (
                        access.allowed_patient_ids
                        and not has_explicit_patient_access
                    ):
                        result = AccessResult.SCOPE_DENIED
                        reason = "Patient not in allowed list"
                    
                    else:
                        scopes_to_check = [
                            role_def.access_scope
                            for role_def in [self._role_definitions.get(access.role)]
                            if role_def
                        ]
                        
                        scopes_to_check.append(access.access_scope)
                        
                        for scope in scopes_to_check:
                            allowed, scope_reason = self._check_scope_restrictions(
                                scope, resource_type, resource_id or "",
                                patient_id, department, ip_address
                            )
                            if not allowed:
                                result = AccessResult.SCOPE_DENIED
                                reason = scope_reason
                                break
            
            with self._lock:
                self._permission_cache[cache_key] = (result == AccessResult.ALLOWED, reason)
                self._cache_timestamps[cache_key] = datetime.now()
        
        except Exception as e:
            result = AccessResult.DENIED
            reason = f"Error checking permission: {str(e)}"
        
        if self._enable_audit:
            execution_time = (datetime.now() - start_time).total_seconds() * 1000
            access = self._user_access.get(user_id)
            self._log_manager.log_access(
                user_id=user_id,
                action=self._permission_to_action(permission),
                resource_type=resource_type,
                resource_id=resource_id or "unknown",
                user_name=access.user_name if access else "",
                user_role=access.role.value if access else "",
                session_id=session_id or "",
                ip_address=ip_address or "",
                user_agent=user_agent or "",
                result=result,
                reason=reason,
                execution_time_ms=execution_time,
                details=kwargs.get("details", {}),
                before_value=kwargs.get("before_value"),
                after_value=kwargs.get("after_value"),
            )
        
        return result, reason
    
    def _permission_to_action(self, permission: Permission) -> AccessAction:
        permission_to_action_map = {
            Permission.READ: AccessAction.VIEW,
            Permission.WRITE: AccessAction.MODIFY,
            Permission.DELETE: AccessAction.DELETE,
            Permission.EXPORT: AccessAction.EXPORT,
            Permission.PRINT: AccessAction.PRINT,
            Permission.SHARE: AccessAction.SHARE,
            Permission.COPY: AccessAction.VIEW,
            Permission.ADMIN: AccessAction.MODIFY,
            Permission.AUDIT: AccessAction.VIEW,
            Permission.CONFIGURE: AccessAction.MODIFY,
            Permission.IMPORT: AccessAction.UPLOAD,
        }
        return permission_to_action_map.get(permission, AccessAction.VIEW)
    
    def can_read(
        self,
        user_id: str,
        resource_type: ResourceType,
        resource_id: Optional[str] = None,
        **kwargs,
    ) -> bool:
        valid, _ = self._validate_input(user_id=user_id, resource_type=resource_type)
        if not valid:
            return False
        
        result, _ = self.check_permission(
            user_id=user_id,
            resource_type=resource_type,
            permission=Permission.READ,
            resource_id=resource_id,
            **kwargs,
        )
        return result == AccessResult.ALLOWED
    
    def can_write(
        self,
        user_id: str,
        resource_type: ResourceType,
        resource_id: Optional[str] = None,
        **kwargs,
    ) -> bool:
        valid, _ = self._validate_input(user_id=user_id, resource_type=resource_type)
        if not valid:
            return False
        
        result, _ = self.check_permission(
            user_id=user_id,
            resource_type=resource_type,
            permission=Permission.WRITE,
            resource_id=resource_id,
            **kwargs,
        )
        return result == AccessResult.ALLOWED
    
    def can_delete(
        self,
        user_id: str,
        resource_type: ResourceType,
        resource_id: Optional[str] = None,
        **kwargs,
    ) -> bool:
        valid, _ = self._validate_input(user_id=user_id, resource_type=resource_type)
        if not valid:
            return False
        
        result, _ = self.check_permission(
            user_id=user_id,
            resource_type=resource_type,
            permission=Permission.DELETE,
            resource_id=resource_id,
            **kwargs,
        )
        return result == AccessResult.ALLOWED
    
    def can_export(
        self,
        user_id: str,
        resource_type: ResourceType,
        resource_id: Optional[str] = None,
        **kwargs,
    ) -> bool:
        valid, _ = self._validate_input(user_id=user_id, resource_type=resource_type)
        if not valid:
            return False
        
        result, _ = self.check_permission(
            user_id=user_id,
            resource_type=resource_type,
            permission=Permission.EXPORT,
            resource_id=resource_id,
            **kwargs,
        )
        return result == AccessResult.ALLOWED
    
    def is_admin(self, user_id: str) -> bool:
        valid, _ = self._validate_input(user_id=user_id)
        if not valid:
            return False
        
        if user_id not in self._user_access:
            return False
        
        user_role = self._user_access[user_id].role
        return user_role in [Role.SUPER_ADMIN, Role.ADMIN]
    
    def deactivate_user(
        self,
        user_id: str,
        reason: str = "",
        **kwargs,
    ) -> Tuple[bool, str]:
        try:
            valid, validation_reason = self._validate_input(user_id=user_id)
            if not valid:
                return False, validation_reason
            
            if user_id not in self._user_access:
                return False, f"User access record not found: {user_id}"
            
            access = self._user_access[user_id]
            
            if not access.is_active:
                return False, f"User {user_id} is already inactive"
            
            old_status = access.is_active
            access.is_active = False
            access.updated_at = datetime.now()
            
            self._clear_cache()
            self._save_to_persistence()
            
            if self._enable_audit:
                self._log_manager.log_access(
                    user_id=kwargs.get("operator_id", "system"),
                    action=AccessAction.MODIFY,
                    resource_type=ResourceType.USER_MANAGEMENT,
                    resource_id=user_id,
                    user_name=kwargs.get("operator_name", "System"),
                    result=AccessResult.ALLOWED,
                    reason=f"Deactivated user {user_id}. Reason: {reason or 'Not specified'}",
                    details={
                        "old_status": old_status,
                        "new_status": False,
                        "deactivation_reason": reason,
                    },
                    before_value=str(old_status),
                    after_value="False",
                )
            
            return True, f"User {user_id} deactivated successfully"
        except Exception as e:
            return False, f"Error deactivating user: {str(e)}"
    
    def reactivate_user(
        self,
        user_id: str,
        **kwargs,
    ) -> Tuple[bool, str]:
        try:
            valid, validation_reason = self._validate_input(user_id=user_id)
            if not valid:
                return False, validation_reason
            
            if user_id not in self._user_access:
                return False, f"User access record not found: {user_id}"
            
            access = self._user_access[user_id]
            
            if access.is_active:
                return False, f"User {user_id} is already active"
            
            old_status = access.is_active
            access.is_active = True
            access.is_locked = False
            access.lock_reason = ""
            access.locked_at = None
            access.updated_at = datetime.now()
            
            self._clear_cache()
            self._save_to_persistence()
            
            if self._enable_audit:
                self._log_manager.log_access(
                    user_id=kwargs.get("operator_id", "system"),
                    action=AccessAction.MODIFY,
                    resource_type=ResourceType.USER_MANAGEMENT,
                    resource_id=user_id,
                    user_name=kwargs.get("operator_name", "System"),
                    result=AccessResult.ALLOWED,
                    reason=f"Reactivated user {user_id}",
                    details={
                        "old_status": old_status,
                        "new_status": True,
                    },
                    before_value=str(old_status),
                    after_value="True",
                )
            
            return True, f"User {user_id} reactivated successfully"
        except Exception as e:
            return False, f"Error reactivating user: {str(e)}"
    
    def lock_user(
        self,
        user_id: str,
        reason: str = "",
        **kwargs,
    ) -> Tuple[bool, str]:
        try:
            valid, validation_reason = self._validate_input(user_id=user_id)
            if not valid:
                return False, validation_reason
            
            if user_id not in self._user_access:
                return False, f"User access record not found: {user_id}"
            
            access = self._user_access[user_id]
            
            if access.is_locked:
                return False, f"User {user_id} is already locked"
            
            old_locked = access.is_locked
            access.is_locked = True
            access.lock_reason = reason
            access.locked_at = datetime.now()
            access.updated_at = datetime.now()
            
            self._clear_cache()
            self._save_to_persistence()
            
            if self._enable_audit:
                self._log_manager.log_access(
                    user_id=kwargs.get("operator_id", "system"),
                    action=AccessAction.MODIFY,
                    resource_type=ResourceType.USER_MANAGEMENT,
                    resource_id=user_id,
                    user_name=kwargs.get("operator_name", "System"),
                    result=AccessResult.ALLOWED,
                    reason=f"Locked user {user_id}. Reason: {reason or 'Not specified'}",
                    details={
                        "old_locked": old_locked,
                        "new_locked": True,
                        "lock_reason": reason,
                    },
                    before_value=str(old_locked),
                    after_value="True",
                )
            
            return True, f"User {user_id} locked successfully"
        except Exception as e:
            return False, f"Error locking user: {str(e)}"
    
    def unlock_user(
        self,
        user_id: str,
        **kwargs,
    ) -> Tuple[bool, str]:
        try:
            valid, validation_reason = self._validate_input(user_id=user_id)
            if not valid:
                return False, validation_reason
            
            if user_id not in self._user_access:
                return False, f"User access record not found: {user_id}"
            
            access = self._user_access[user_id]
            
            if not access.is_locked:
                return False, f"User {user_id} is not locked"
            
            old_locked = access.is_locked
            access.is_locked = False
            access.lock_reason = ""
            access.updated_at = datetime.now()
            
            self._clear_cache()
            self._save_to_persistence()
            
            if self._enable_audit:
                self._log_manager.log_access(
                    user_id=kwargs.get("operator_id", "system"),
                    action=AccessAction.MODIFY,
                    resource_type=ResourceType.USER_MANAGEMENT,
                    resource_id=user_id,
                    user_name=kwargs.get("operator_name", "System"),
                    result=AccessResult.ALLOWED,
                    reason=f"Unlocked user {user_id}",
                    details={
                        "old_locked": old_locked,
                        "new_locked": False,
                    },
                    before_value=str(old_locked),
                    after_value="False",
                )
            
            return True, f"User {user_id} unlocked successfully"
        except Exception as e:
            return False, f"Error unlocking user: {str(e)}"
    
    def update_last_login(
        self,
        user_id: str,
        ip_address: str = "",
        user_agent: str = "",
    ) -> Tuple[bool, str]:
        try:
            valid, validation_reason = self._validate_input(user_id=user_id)
            if not valid:
                return False, validation_reason
            
            if user_id not in self._user_access:
                return False, f"User access record not found: {user_id}"
            
            access = self._user_access[user_id]
            access.last_login_at = datetime.now()
            access.last_activity_at = datetime.now()
            access.updated_at = datetime.now()
            
            self._save_to_persistence()
            
            if self._enable_audit:
                self._log_manager.log_access(
                    user_id=user_id,
                    action=AccessAction.LOGIN,
                    resource_type=ResourceType.USER_MANAGEMENT,
                    resource_id=user_id,
                    user_name=access.user_name,
                    user_role=access.role.value,
                    ip_address=ip_address,
                    user_agent=user_agent,
                    result=AccessResult.ALLOWED,
                    reason="User login recorded",
                    details={
                        "ip_address": ip_address,
                        "user_agent": user_agent,
                    },
                )
            
            return True, "Last login updated successfully"
        except Exception as e:
            return False, f"Error updating last login: {str(e)}"
    
    def grant_resource_access(
        self,
        user_id: str,
        resource_id: str,
        **kwargs,
    ) -> Tuple[bool, str]:
        try:
            valid, validation_reason = self._validate_input(
                user_id=user_id,
                resource_id=resource_id,
            )
            if not valid:
                return False, validation_reason
            
            if user_id not in self._user_access:
                return False, f"User access record not found: {user_id}"
            
            if not isinstance(resource_id, str) or len(resource_id.strip()) == 0:
                return False, "Invalid resource_id: must be non-empty string"
            
            access = self._user_access[user_id]
            
            if resource_id in access.allowed_resource_ids:
                return False, f"Resource {resource_id} already in allowed list"
            
            access.allowed_resource_ids.add(resource_id)
            access.updated_at = datetime.now()
            
            self._clear_cache()
            self._save_to_persistence()
            
            if self._enable_audit:
                self._log_manager.log_access(
                    user_id=kwargs.get("operator_id", "system"),
                    action=AccessAction.MODIFY,
                    resource_type=ResourceType.USER_MANAGEMENT,
                    resource_id=user_id,
                    user_name=kwargs.get("operator_name", "System"),
                    result=AccessResult.ALLOWED,
                    reason=f"Granted access to resource {resource_id} for user {user_id}",
                    details={
                        "resource_id": resource_id,
                    },
                )
            
            return True, f"Resource access granted successfully"
        except Exception as e:
            return False, f"Error granting resource access: {str(e)}"
    
    def revoke_resource_access(
        self,
        user_id: str,
        resource_id: str,
        **kwargs,
    ) -> Tuple[bool, str]:
        try:
            valid, validation_reason = self._validate_input(
                user_id=user_id,
                resource_id=resource_id,
            )
            if not valid:
                return False, validation_reason
            
            if user_id not in self._user_access:
                return False, f"User access record not found: {user_id}"
            
            if not isinstance(resource_id, str) or len(resource_id.strip()) == 0:
                return False, "Invalid resource_id: must be non-empty string"
            
            access = self._user_access[user_id]
            
            if resource_id not in access.allowed_resource_ids:
                return False, f"Resource {resource_id} not in allowed list"
            
            access.allowed_resource_ids.discard(resource_id)
            access.updated_at = datetime.now()
            
            self._clear_cache()
            self._save_to_persistence()
            
            if self._enable_audit:
                self._log_manager.log_access(
                    user_id=kwargs.get("operator_id", "system"),
                    action=AccessAction.MODIFY,
                    resource_type=ResourceType.USER_MANAGEMENT,
                    resource_id=user_id,
                    user_name=kwargs.get("operator_name", "System"),
                    result=AccessResult.ALLOWED,
                    reason=f"Revoked access to resource {resource_id} for user {user_id}",
                    details={
                        "resource_id": resource_id,
                    },
                )
            
            return True, f"Resource access revoked successfully"
        except Exception as e:
            return False, f"Error revoking resource access: {str(e)}"
    
    def deny_resource_access(
        self,
        user_id: str,
        resource_id: str,
        **kwargs,
    ) -> Tuple[bool, str]:
        try:
            valid, validation_reason = self._validate_input(
                user_id=user_id,
                resource_id=resource_id,
            )
            if not valid:
                return False, validation_reason
            
            if user_id not in self._user_access:
                return False, f"User access record not found: {user_id}"
            
            if not isinstance(resource_id, str) or len(resource_id.strip()) == 0:
                return False, "Invalid resource_id: must be non-empty string"
            
            access = self._user_access[user_id]
            
            if resource_id in access.denied_resource_ids:
                return False, f"Resource {resource_id} already in denied list"
            
            access.denied_resource_ids.add(resource_id)
            access.updated_at = datetime.now()
            
            self._clear_cache()
            self._save_to_persistence()
            
            if self._enable_audit:
                self._log_manager.log_access(
                    user_id=kwargs.get("operator_id", "system"),
                    action=AccessAction.MODIFY,
                    resource_type=ResourceType.USER_MANAGEMENT,
                    resource_id=user_id,
                    user_name=kwargs.get("operator_name", "System"),
                    result=AccessResult.ALLOWED,
                    reason=f"Added resource {resource_id} to deny list for user {user_id}",
                    details={
                        "resource_id": resource_id,
                    },
                )
            
            return True, f"Resource added to deny list successfully"
        except Exception as e:
            return False, f"Error adding resource to deny list: {str(e)}"
    
    def get_user_permissions(
        self,
        user_id: str,
    ) -> Optional[Dict[str, Any]]:
        try:
            valid, _ = self._validate_input(user_id=user_id)
            if not valid:
                return None
            
            if user_id not in self._user_access:
                return None
            
            access = self._user_access[user_id]
            role_def = self._role_definitions.get(access.role)
            
            permissions = {}
            if role_def:
                for resource_type, perms in role_def.permissions.items():
                    rt_key = resource_type.value
                    if rt_key not in permissions:
                        permissions[rt_key] = {"from_role": set(), "additional": set(), "denied": set()}
                    for p in perms:
                        permissions[rt_key]["from_role"].add(p.value)
            
            for resource_type, perms in access.additional_permissions.items():
                rt_key = resource_type.value
                if rt_key not in permissions:
                    permissions[rt_key] = {"from_role": set(), "additional": set(), "denied": set()}
                for p in perms:
                    permissions[rt_key]["additional"].add(p.value)
            
            for resource_type, perms in access.denied_permissions.items():
                rt_key = resource_type.value
                if rt_key not in permissions:
                    permissions[rt_key] = {"from_role": set(), "additional": set(), "denied": set()}
                for p in perms:
                    permissions[rt_key]["denied"].add(p.value)
            
            for rt_key in permissions:
                for key in ["from_role", "additional", "denied"]:
                    permissions[rt_key][key] = sorted(permissions[rt_key][key])
            
            return {
                "user_id": user_id,
                "user_name": access.user_name,
                "role": access.role.value,
                "is_active": access.is_active,
                "is_locked": access.is_locked,
                "permissions": permissions,
                "allowed_resources": sorted(list(access.allowed_resource_ids)),
                "denied_resources": sorted(list(access.denied_resource_ids)),
                "last_login_at": access.last_login_at.isoformat() if access.last_login_at else None,
                "last_activity_at": access.last_activity_at.isoformat() if access.last_activity_at else None,
                "updated_at": access.updated_at.isoformat(),
            }
        except Exception:
            return None
    
    def get_audit_log_manager(self) -> AccessLogManager:
        return self._log_manager
    
    def get_access_matrix(self) -> Dict[str, Any]:
        matrix = {
            "users": {},
            "roles": {},
            "summary": {
                "total_users": len(self._user_access),
                "active_users": 0,
                "locked_users": 0,
                "inactive_users": 0,
                "total_roles": len(self._role_definitions),
            },
        }
        
        for user_id, access in self._user_access.items():
            matrix["users"][user_id] = {
                "user_name": access.user_name,
                "role": access.role.value,
                "is_active": access.is_active,
                "is_locked": access.is_locked,
                "created_at": access.created_at.isoformat(),
                "last_login_at": access.last_login_at.isoformat() if access.last_login_at else None,
            }
            
            if access.is_active:
                matrix["summary"]["active_users"] += 1
            else:
                matrix["summary"]["inactive_users"] += 1
            
            if access.is_locked:
                matrix["summary"]["locked_users"] += 1
        
        for role, role_def in self._role_definitions.items():
            matrix["roles"][role.value] = {
                "role_name": role_def.role_name,
                "description": role_def.description,
                "is_system_role": role_def.is_system_role,
                "permission_count": sum(len(perms) for perms in role_def.permissions.values()),
                "inherits_from": [r.value for r in role_def.inherits_from],
            }
        
        return matrix
    
    def get_stats(self) -> Dict[str, Any]:
        stats = {
            "user_stats": {
                "total": len(self._user_access),
                "active": 0,
                "inactive": 0,
                "locked": 0,
                "by_role": {},
            },
            "role_stats": {
                "total": len(self._role_definitions),
                "system_roles": 0,
                "custom_roles": 0,
            },
            "audit_stats": self._log_manager.get_stats(),
            "cache_stats": {
                "cache_size": len(self._permission_cache),
                "cache_ttl_seconds": self._cache_ttl_seconds,
            },
        }
        
        for access in self._user_access.values():
            if access.is_active:
                stats["user_stats"]["active"] += 1
            else:
                stats["user_stats"]["inactive"] += 1
            
            if access.is_locked:
                stats["user_stats"]["locked"] += 1
            
            role_key = access.role.value
            if role_key not in stats["user_stats"]["by_role"]:
                stats["user_stats"]["by_role"][role_key] = 0
            stats["user_stats"]["by_role"][role_key] += 1
        
        for role_def in self._role_definitions.values():
            if role_def.is_system_role:
                stats["role_stats"]["system_roles"] += 1
            else:
                stats["role_stats"]["custom_roles"] += 1
        
        return stats


class RoleBasedAccess:
    """
    Role-Based Access Control (RBAC) wrapper for AccessControlManager.
    Provides simplified interface for common RBAC operations.
    """
    
    def __init__(
        self,
        enable_least_privilege: bool = True,
        enable_audit: bool = True,
        log_dir: Optional[str] = None,
        persistence_path: Optional[str] = None,
    ):
        self._acm = AccessControlManager(
            enable_least_privilege=enable_least_privilege,
            enable_audit=enable_audit,
            log_dir=log_dir,
            persistence_path=persistence_path,
        )
    
    def add_user(
        self,
        user_id: str,
        user_name: str,
        role: Role,
        **kwargs,
    ) -> Tuple[Optional[UserAccessRecord], str]:
        return self._acm.create_user_access(user_id, user_name, role, **kwargs)
    
    def remove_user(self, user_id: str, **kwargs) -> Tuple[bool, str]:
        try:
            if user_id not in self._acm._user_access:
                return False, f"User not found: {user_id}"
            
            del self._acm._user_access[user_id]
            self._acm._clear_cache()
            self._acm._save_to_persistence()
            
            if self._acm._enable_audit:
                self._acm._log_manager.log_access(
                    user_id=kwargs.get("operator_id", "system"),
                    action=AccessAction.DELETE,
                    resource_type=ResourceType.USER_MANAGEMENT,
                    resource_id=user_id,
                    user_name=kwargs.get("operator_name", "System"),
                    result=AccessResult.ALLOWED,
                    reason=f"Removed user {user_id}",
                )
            
            return True, f"User {user_id} removed successfully"
        except Exception as e:
            return False, f"Error removing user: {str(e)}"
    
    def assign_role(
        self,
        user_id: str,
        role: Role,
        **kwargs,
    ) -> Tuple[bool, str]:
        return self._acm.update_user_role(user_id, role, **kwargs)
    
    def check_access(
        self,
        user_id: str,
        resource_type: ResourceType,
        permission: Permission,
        **kwargs,
    ) -> bool:
        result, _ = self._acm.check_permission(user_id, resource_type, permission, **kwargs)
        return result == AccessResult.ALLOWED
    
    def is_allowed(
        self,
        user_id: str,
        action: str,
        resource: str,
        **kwargs,
    ) -> bool:
        action_map = {
            "read": Permission.READ,
            "view": Permission.READ,
            "write": Permission.WRITE,
            "modify": Permission.WRITE,
            "update": Permission.WRITE,
            "delete": Permission.DELETE,
            "remove": Permission.DELETE,
            "export": Permission.EXPORT,
            "download": Permission.EXPORT,
            "print": Permission.PRINT,
            "share": Permission.SHARE,
            "admin": Permission.ADMIN,
            "configure": Permission.CONFIGURE,
            "audit": Permission.AUDIT,
        }
        
        resource_map = {
            "patient": ResourceType.PATIENT_RECORD,
            "patient_record": ResourceType.PATIENT_RECORD,
            "record": ResourceType.PATIENT_RECORD,
            "image": ResourceType.MEDICAL_IMAGE,
            "medical_image": ResourceType.MEDICAL_IMAGE,
            "lab": ResourceType.LAB_RESULT,
            "lab_result": ResourceType.LAB_RESULT,
            "prescription": ResourceType.PRESCRIPTION,
            "rx": ResourceType.PRESCRIPTION,
            "billing": ResourceType.BILLING,
            "invoice": ResourceType.BILLING,
            "admin": ResourceType.ADMINISTRATIVE,
            "config": ResourceType.SYSTEM_CONFIG,
            "system_config": ResourceType.SYSTEM_CONFIG,
            "audit_log": ResourceType.AUDIT_LOG,
            "log": ResourceType.AUDIT_LOG,
            "user": ResourceType.USER_MANAGEMENT,
            "user_management": ResourceType.USER_MANAGEMENT,
            "role": ResourceType.ROLE_MANAGEMENT,
            "role_management": ResourceType.ROLE_MANAGEMENT,
        }
        
        permission = action_map.get(action.lower())
        if not permission:
            return False
        
        resource_type = resource_map.get(resource.lower())
        if not resource_type:
            try:
                resource_type = ResourceType(resource.lower())
            except ValueError:
                return False
        
        return self.check_access(user_id, resource_type, permission, **kwargs)
    
    def get_user_role(self, user_id: str) -> Optional[Role]:
        access = self._acm.get_user_access(user_id)
        return access.role if access else None
    
    def list_user_permissions(self, user_id: str) -> Optional[Dict[str, Any]]:
        return self._acm.get_user_permissions(user_id)
    
    def activate_user(self, user_id: str, **kwargs) -> Tuple[bool, str]:
        return self._acm.reactivate_user(user_id, **kwargs)
    
    def deactivate_user(self, user_id: str, reason: str = "", **kwargs) -> Tuple[bool, str]:
        return self._acm.deactivate_user(user_id, reason, **kwargs)
    
    def lock_user(self, user_id: str, reason: str = "", **kwargs) -> Tuple[bool, str]:
        return self._acm.lock_user(user_id, reason, **kwargs)
    
    def unlock_user(self, user_id: str, **kwargs) -> Tuple[bool, str]:
        return self._acm.unlock_user(user_id, **kwargs)
    
    def get_access_control_manager(self) -> AccessControlManager:
        return self._acm
    
    def get_audit_logs(
        self,
        user_id: Optional[str] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        limit: int = 100,
    ) -> List[AccessLogEntry]:
        if user_id:
            return self._acm._log_manager.get_logs_by_user(user_id, start_time, end_time, limit)
        
        logs = []
        for log in self._acm._log_manager._logs[-limit:]:
            if start_time and log.timestamp < start_time:
                continue
            if end_time and log.timestamp > end_time:
                continue
            logs.append(log)
        
        return logs
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Union
from uuid import uuid4


class Permission(Enum):
    READ = "read"
    WRITE = "write"
    DELETE = "delete"
    ADMIN = "admin"
    EXPORT = "export"
    IMPORT = "import"
    AUDIT = "audit"
    CONFIGURE = "configure"


class ResourceType(Enum):
    PATIENT_RECORD = "patient_record"
    MEDICAL_IMAGE = "medical_image"
    LAB_RESULT = "lab_result"
    PRESCRIPTION = "prescription"
    BILLING = "billing"
    ADMINISTRATIVE = "administrative"
    SYSTEM_CONFIG = "system_config"
    AUDIT_LOG = "audit_log"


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


@dataclass
class RoleDefinition:
    role: Role
    role_name: str
    description: str
    permissions: Dict[ResourceType, Set[Permission]] = field(default_factory=dict)
    inherits_from: List[Role] = field(default_factory=list)
    is_system_role: bool = True
    created_at: datetime = field(default_factory=datetime.now)
    
    def has_permission(self, resource_type: ResourceType, permission: Permission) -> bool:
        if resource_type in self.permissions:
            if permission in self.permissions[resource_type]:
                return True
        
        for parent_role in self.inherits_from:
            parent_def = get_default_role_definition(parent_role)
            if parent_def and parent_def.has_permission(resource_type, permission):
                return True
        
        return False
    
    def add_permission(self, resource_type: ResourceType, permission: Permission) -> None:
        if resource_type not in self.permissions:
            self.permissions[resource_type] = set()
        self.permissions[resource_type].add(permission)
    
    def remove_permission(self, resource_type: ResourceType, permission: Permission) -> bool:
        if resource_type in self.permissions:
            if permission in self.permissions[resource_type]:
                self.permissions[resource_type].remove(permission)
                return True
        return False


def get_default_role_definition(role: Role) -> Optional[RoleDefinition]:
    default_roles = {
        Role.SUPER_ADMIN: RoleDefinition(
            role=Role.SUPER_ADMIN,
            role_name="Super Administrator",
            description="Full system access with all permissions",
            permissions={
                rt: {p for p in Permission} for rt in ResourceType
            },
        ),
        Role.ADMIN: RoleDefinition(
            role=Role.ADMIN,
            role_name="Administrator",
            description="System administrator with most permissions",
            permissions={
                ResourceType.PATIENT_RECORD: {Permission.READ, Permission.WRITE, Permission.DELETE},
                ResourceType.MEDICAL_IMAGE: {Permission.READ, Permission.WRITE, Permission.DELETE},
                ResourceType.LAB_RESULT: {Permission.READ, Permission.WRITE, Permission.DELETE},
                ResourceType.PRESCRIPTION: {Permission.READ, Permission.WRITE, Permission.DELETE},
                ResourceType.ADMINISTRATIVE: {Permission.READ, Permission.WRITE, Permission.DELETE},
                ResourceType.SYSTEM_CONFIG: {Permission.READ, Permission.WRITE, Permission.CONFIGURE},
                ResourceType.AUDIT_LOG: {Permission.READ, Permission.AUDIT},
            },
        ),
        Role.PHYSICIAN: RoleDefinition(
            role=Role.PHYSICIAN,
            role_name="Physician",
            description="Medical doctor with patient care responsibilities",
            permissions={
                ResourceType.PATIENT_RECORD: {Permission.READ, Permission.WRITE},
                ResourceType.MEDICAL_IMAGE: {Permission.READ, Permission.WRITE},
                ResourceType.LAB_RESULT: {Permission.READ, Permission.WRITE},
                ResourceType.PRESCRIPTION: {Permission.READ, Permission.WRITE},
            },
        ),
        Role.NURSE: RoleDefinition(
            role=Role.NURSE,
            role_name="Nurse",
            description="Nursing staff with limited patient record access",
            permissions={
                ResourceType.PATIENT_RECORD: {Permission.READ, Permission.WRITE},
                ResourceType.LAB_RESULT: {Permission.READ},
                ResourceType.MEDICAL_IMAGE: {Permission.READ},
                ResourceType.PRESCRIPTION: {Permission.READ},
            },
        ),
        Role.PHARMACIST: RoleDefinition(
            role=Role.PHARMACIST,
            role_name="Pharmacist",
            description="Pharmacy staff with prescription access",
            permissions={
                ResourceType.PRESCRIPTION: {Permission.READ, Permission.WRITE},
                ResourceType.PATIENT_RECORD: {Permission.READ},
            },
        ),
        Role.LAB_TECH: RoleDefinition(
            role=Role.LAB_TECH,
            role_name="Lab Technician",
            description="Laboratory staff with lab result access",
            permissions={
                ResourceType.LAB_RESULT: {Permission.READ, Permission.WRITE},
                ResourceType.PATIENT_RECORD: {Permission.READ},
            },
        ),
        Role.PATIENT: RoleDefinition(
            role=Role.PATIENT,
            role_name="Patient",
            description="Patient with limited access to own records",
            permissions={
                ResourceType.PATIENT_RECORD: {Permission.READ},
                ResourceType.LAB_RESULT: {Permission.READ},
            },
        ),
        Role.RESEARCHER: RoleDefinition(
            role=Role.RESEARCHER,
            role_name="Researcher",
            description="Research staff with de-identified data access",
            permissions={
                ResourceType.PATIENT_RECORD: {Permission.READ},
                ResourceType.LAB_RESULT: {Permission.READ},
            },
        ),
        Role.BILLING_STAFF: RoleDefinition(
            role=Role.BILLING_STAFF,
            role_name="Billing Staff",
            description="Billing department staff",
            permissions={
                ResourceType.BILLING: {Permission.READ, Permission.WRITE},
                ResourceType.PATIENT_RECORD: {Permission.READ},
            },
        ),
        Role.RECEPTIONIST: RoleDefinition(
            role=Role.RECEPTIONIST,
            role_name="Receptionist",
            description="Front desk staff with scheduling access",
            permissions={
                ResourceType.PATIENT_RECORD: {Permission.READ},
                ResourceType.ADMINISTRATIVE: {Permission.READ, Permission.WRITE},
            },
        ),
    }
    
    return default_roles.get(role)


@dataclass
class UserAccessRecord:
    record_id: str = field(default_factory=lambda: str(uuid4()))
    user_id: str = ""
    user_name: str = ""
    role: Role = Role.PATIENT
    custom_roles: List[Role] = field(default_factory=list)
    additional_permissions: Dict[ResourceType, Set[Permission]] = field(default_factory=dict)
    denied_permissions: Dict[ResourceType, Set[Permission]] = field(default_factory=dict)
    
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    is_active: bool = True
    
    allowed_resource_ids: Set[str] = field(default_factory=set)
    denied_resource_ids: Set[str] = field(default_factory=set)


class AccessControlManager:
    
    def __init__(self, enable_least_privilege: bool = True, enable_audit: bool = True):
        self._role_definitions: Dict[Role, RoleDefinition] = {}
        self._user_access: Dict[str, UserAccessRecord] = {}
        self._enable_least_privilege = enable_least_privilege
        self._enable_audit = enable_audit
        
        self._initialize_default_roles()
    
    def _initialize_default_roles(self) -> None:
        for role in Role:
            role_def = get_default_role_definition(role)
            if role_def:
                self._role_definitions[role] = role_def
    
    def get_role_definition(self, role: Role) -> Optional[RoleDefinition]:
        return self._role_definitions.get(role)
    
    def add_role_definition(self, role_def: RoleDefinition) -> None:
        self._role_definitions[role_def.role] = role_def
    
    def create_user_access(
        self,
        user_id: str,
        user_name: str,
        role: Role,
        additional_permissions: Optional[Dict[ResourceType, Set[Permission]]] = None,
        denied_permissions: Optional[Dict[ResourceType, Set[Permission]]] = None,
    ) -> UserAccessRecord:
        access_record = UserAccessRecord(
            user_id=user_id,
            user_name=user_name,
            role=role,
            additional_permissions=additional_permissions or {},
            denied_permissions=denied_permissions or {},
        )
        
        self._user_access[user_id] = access_record
        
        return access_record
    
    def get_user_access(self, user_id: str) -> Optional[UserAccessRecord]:
        return self._user_access.get(user_id)
    
    def update_user_role(
        self,
        user_id: str,
        new_role: Role,
    ) -> bool:
        if user_id not in self._user_access:
            return False
        
        self._user_access[user_id].role = new_role
        self._user_access[user_id].updated_at = datetime.now()
        
        return True
    
    def add_user_permission(
        self,
        user_id: str,
        resource_type: ResourceType,
        permission: Permission,
    ) -> bool:
        if user_id not in self._user_access:
            return False
        
        access = self._user_access[user_id]
        
        if resource_type not in access.additional_permissions:
            access.additional_permissions[resource_type] = set()
        
        access.additional_permissions[resource_type].add(permission)
        access.updated_at = datetime.now()
        
        return True
    
    def remove_user_permission(
        self,
        user_id: str,
        resource_type: ResourceType,
        permission: Permission,
    ) -> bool:
        if user_id not in self._user_access:
            return False
        
        access = self._user_access[user_id]
        
        if resource_type in access.additional_permissions:
            if permission in access.additional_permissions[resource_type]:
                access.additional_permissions[resource_type].remove(permission)
                access.updated_at = datetime.now()
                return True
        
        return False
    
    def check_permission(
        self,
        user_id: str,
        resource_type: ResourceType,
        permission: Permission,
        resource_id: Optional[str] = None,
    ) -> Tuple[bool, str]:
        if user_id not in self._user_access:
            return False, "User access record not found"
        
        access = self._user_access[user_id]
        
        if not access.is_active:
            return False, "User access is inactive"
        
        role_def = self._role_definitions.get(access.role)
        
        if access.denied_permissions:
            if resource_type in access.denied_permissions:
                if permission in access.denied_permissions[resource_type]:
                    return False, "Permission explicitly denied"
        
        if resource_id and resource_id in access.denied_resource_ids:
            return False, "Access to specific resource denied"
        
        has_permission = False
        reason = ""
        
        if role_def and role_def.has_permission(resource_type, permission):
            has_permission = True
            reason = f"Permission granted via role: {access.role.value}"
        
        if access.additional_permissions:
            if resource_type in access.additional_permissions:
                if permission in access.additional_permissions[resource_type]:
                    has_permission = True
                    reason = "Permission granted via additional permissions"
        
        if resource_id and resource_id in access.allowed_resource_ids:
            has_permission = True
            reason = "Permission granted via specific resource access"
        
        if self._enable_least_privilege and not has_permission:
            return False, "Permission denied (least privilege principle)"
        
        return has_permission, reason
    
    def can_read(
        self,
        user_id: str,
        resource_type: ResourceType,
        resource_id: Optional[str] = None,
    ) -> bool:
        allowed, _ = self.check_permission(user_id, resource_type, Permission.READ, resource_id)
        return allowed
    
    def can_write(
        self,
        user_id: str,
        resource_type: ResourceType,
        resource_id: Optional[str] = None,
    ) -> bool:
        allowed, _ = self.check_permission(user_id, resource_type, Permission.WRITE, resource_id)
        return allowed
    
    def can_delete(
        self,
        user_id: str,
        resource_type: ResourceType,
        resource_id: Optional[str] = None,
    ) -> bool:
        allowed, _ = self.check_permission(user_id, resource_type, Permission.DELETE, resource_id)
        return allowed
    
    def can_export(
        self,
        user_id: str,
        resource_type: ResourceType,
        resource_id: Optional[str] = None,
    ) -> bool:
        allowed, _ = self.check_permission(user_id, resource_type, Permission.EXPORT, resource_id)
        return allowed
    
    def is_admin(self, user_id: str) -> bool:
        if user_id not in self._user_access:
            return False
        
        access = self._user_access[user_id]
        return access.role in [Role.SUPER_ADMIN, Role.ADMIN]
    
    def grant_resource_access(
        self,
        user_id: str,
        resource_id: str,
    ) -> bool:
        if user_id not in self._user_access:
            return False
        
        self._user_access[user_id].allowed_resource_ids.add(resource_id)
        self._user_access[user_id].updated_at = datetime.now()
        
        return True
    
    def revoke_resource_access(
        self,
        user_id: str,
        resource_id: str,
    ) -> bool:
        if user_id not in self._user_access:
            return False
        
        if resource_id in self._user_access[user_id].allowed_resource_ids:
            self._user_access[user_id].allowed_resource_ids.discard(resource_id)
            self._user_access[user_id].updated_at = datetime.now()
            return True
        
        return False
    
    def deactivate_user(self, user_id: str) -> bool:
        if user_id not in self._user_access:
            return False
        
        self._user_access[user_id].is_active = False
        self._user_access[user_id].updated_at = datetime.now()
        
        return True
    
    def reactivate_user(self, user_id: str) -> bool:
        if user_id not in self._user_access:
            return False
        
        self._user_access[user_id].is_active = True
        self._user_access[user_id].updated_at = datetime.now()
        
        return True
    
    def get_user_permissions(
        self,
        user_id: str,
    ) -> Dict[str, Any]:
        if user_id not in self._user_access:
            return {}
        
        access = self._user_access[user_id]
        role_def = self._role_definitions.get(access.role)
        
        permissions = {}
        
        if role_def:
            for resource_type, perms in role_def.permissions.items():
                if resource_type not in permissions:
                    permissions[resource_type.value] = set()
                for p in perms:
                    permissions[resource_type.value].add(p.value)
        
        for resource_type, perms in access.additional_permissions.items():
            if resource_type.value not in permissions:
                permissions[resource_type.value] = set()
            for p in perms:
                permissions[resource_type.value].add(p.value)
        
        for resource_type in permissions:
            permissions[resource_type] = sorted(permissions[resource_type])
        
        return {
            "user_id": user_id,
            "role": access.role.value,
            "is_active": access.is_active,
            "permissions": permissions,
            "allowed_resources": list(access.allowed_resource_ids),
        }
    
    def generate_access_matrix(self) -> Dict[str, Any]:
        matrix = {}
        
        for user_id, access in self._user_access.items():
            matrix[user_id] = {
                "user_name": access.user_name,
                "role": access.role.value,
                "is_active": access.is_active,
            }
        
        return matrix

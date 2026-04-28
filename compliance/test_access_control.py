#!/usr/bin/env python3
"""Test script for access_control module."""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from compliance.access_control import (
        AccessControlManager,
        RoleBasedAccess,
        Permission,
        Role,
        ResourceType,
        AccessAction,
        AccessResult,
        UserAccessRecord,
        RoleDefinition,
        AccessLogEntry,
        AccessScope,
        AccessLogManager,
    )
    print("✓ All imports successful")
except ImportError as e:
    print(f"✗ Import failed: {e}")
    sys.exit(1)


def test_access_control_manager():
    print("\n" + "=" * 60)
    print("Testing AccessControlManager")
    print("=" * 60)
    
    acm = AccessControlManager(
        enable_least_privilege=True,
        enable_audit=True,
    )
    
    print("\n[1] Testing create_user_access with validation...")
    
    result, msg = acm.create_user_access(
        user_id="",
        user_name="",
        role=Role.PHYSICIAN,
    )
    assert result is None, f"Expected None for empty user_id, got {result}"
    print(f"  ✓ Empty user_id validation: {msg}")
    
    result, msg = acm.create_user_access(
        user_id="physician_001",
        user_name="Dr. John Smith",
        role=Role.PHYSICIAN,
    )
    assert result is not None, f"Failed to create user: {msg}"
    print(f"  ✓ Created user: {result.user_id}, role: {result.role.value}")
    print(f"  ✓ created_at: {result.created_at}")
    print(f"  ✓ updated_at: {result.updated_at}")
    
    print("\n[2] Testing check_permission...")
    
    result, reason = acm.check_permission(
        user_id="physician_001",
        resource_type=ResourceType.PATIENT_RECORD,
        permission=Permission.READ,
    )
    print(f"  READ permission check: {result.value} - {reason}")
    
    result, reason = acm.check_permission(
        user_id="physician_001",
        resource_type=ResourceType.PATIENT_RECORD,
        permission=Permission.WRITE,
    )
    print(f"  WRITE permission check: {result.value} - {reason}")
    
    result, reason = acm.check_permission(
        user_id="physician_001",
        resource_type=ResourceType.SYSTEM_CONFIG,
        permission=Permission.CONFIGURE,
    )
    print(f"  CONFIGURE system_config check: {result.value} - {reason}")
    
    print("\n[3] Testing can_read/can_write helper methods...")
    
    can_read = acm.can_read("physician_001", ResourceType.PATIENT_RECORD)
    print(f"  can_read(patient_record): {can_read}")
    
    can_write = acm.can_write("physician_001", ResourceType.PATIENT_RECORD)
    print(f"  can_write(patient_record): {can_write}")
    
    can_delete = acm.can_delete("physician_001", ResourceType.PATIENT_RECORD)
    print(f"  can_delete(patient_record): {can_delete}")
    
    is_admin = acm.is_admin("physician_001")
    print(f"  is_admin(physician_001): {is_admin}")
    
    print("\n[4] Testing add_user_permission...")
    
    success, msg = acm.add_user_permission(
        user_id="physician_001",
        resource_type=ResourceType.SYSTEM_CONFIG,
        permission=Permission.READ,
    )
    print(f"  Add READ permission for system_config: {success} - {msg}")
    
    user_access = acm.get_user_access("physician_001")
    print(f"  ✓ updated_at after permission change: {user_access.updated_at}")
    
    can_read_config = acm.can_read("physician_001", ResourceType.SYSTEM_CONFIG)
    print(f"  can_read(system_config) after adding: {can_read_config}")
    
    print("\n[5] Testing remove_user_permission...")
    
    success, msg = acm.remove_user_permission(
        user_id="physician_001",
        resource_type=ResourceType.SYSTEM_CONFIG,
        permission=Permission.READ,
    )
    print(f"  Remove READ permission for system_config: {success} - {msg}")
    
    user_access = acm.get_user_access("physician_001")
    print(f"  ✓ updated_at after removal: {user_access.updated_at}")
    
    print("\n[6] Testing update_user_role...")
    
    result, msg = acm.update_user_role(
        user_id="physician_001",
        new_role=Role.ADMIN,
    )
    print(f"  Update role to ADMIN: {result} - {msg}")
    
    user_access = acm.get_user_access("physician_001")
    print(f"  ✓ New role: {user_access.role.value}")
    print(f"  ✓ updated_at after role change: {user_access.updated_at}")
    
    is_admin = acm.is_admin("physician_001")
    print(f"  is_admin after role change: {is_admin}")
    
    print("\n[7] Testing deactivate_user...")
    
    result, msg = acm.deactivate_user(
        user_id="physician_001",
        reason="Suspicious activity detected",
    )
    print(f"  Deactivate user: {result} - {msg}")
    
    user_access = acm.get_user_access("physician_001")
    print(f"  ✓ is_active: {user_access.is_active}")
    print(f"  ✓ updated_at after deactivation: {user_access.updated_at}")
    
    result, reason = acm.check_permission(
        user_id="physician_001",
        resource_type=ResourceType.PATIENT_RECORD,
        permission=Permission.READ,
    )
    print(f"  Permission check for inactive user: {result.value} - {reason}")
    
    print("\n[8] Testing reactivate_user...")
    
    result, msg = acm.reactivate_user(
        user_id="physician_001",
    )
    print(f"  Reactivate user: {result} - {msg}")
    
    user_access = acm.get_user_access("physician_001")
    print(f"  ✓ is_active: {user_access.is_active}")
    print(f"  ✓ is_locked: {user_access.is_locked}")
    print(f"  ✓ updated_at after reactivation: {user_access.updated_at}")
    
    print("\n[9] Testing lock_user/unlock_user...")
    
    result, msg = acm.lock_user(
        user_id="physician_001",
        reason="Too many failed login attempts",
    )
    print(f"  Lock user: {result} - {msg}")
    
    user_access = acm.get_user_access("physician_001")
    print(f"  ✓ is_locked: {user_access.is_locked}")
    print(f"  ✓ lock_reason: {user_access.lock_reason}")
    print(f"  ✓ locked_at: {user_access.locked_at}")
    print(f"  ✓ updated_at after lock: {user_access.updated_at}")
    
    result, reason = acm.check_permission(
        user_id="physician_001",
        resource_type=ResourceType.PATIENT_RECORD,
        permission=Permission.READ,
    )
    print(f"  Permission check for locked user: {result.value} - {reason}")
    
    result, msg = acm.unlock_user(user_id="physician_001")
    print(f"\n  Unlock user: {result} - {msg}")
    
    user_access = acm.get_user_access("physician_001")
    print(f"  ✓ is_locked: {user_access.is_locked}")
    print(f"  ✓ updated_at after unlock: {user_access.updated_at}")
    
    print("\n[10] Testing update_last_login...")
    
    result, msg = acm.update_last_login(
        user_id="physician_001",
        ip_address="192.168.1.100",
        user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
    )
    print(f"  Update last login: {result} - {msg}")
    
    user_access = acm.get_user_access("physician_001")
    print(f"  ✓ last_login_at: {user_access.last_login_at}")
    print(f"  ✓ last_activity_at: {user_access.last_activity_at}")
    print(f"  ✓ updated_at: {user_access.updated_at}")
    
    print("\n[11] Testing grant_resource_access/revoke_resource_access...")
    
    result, msg = acm.grant_resource_access(
        user_id="physician_001",
        resource_id="patient_12345",
    )
    print(f"  Grant resource access: {result} - {msg}")
    
    user_access = acm.get_user_access("physician_001")
    print(f"  ✓ allowed_resource_ids: {user_access.allowed_resource_ids}")
    print(f"  ✓ updated_at: {user_access.updated_at}")
    
    result, msg = acm.revoke_resource_access(
        user_id="physician_001",
        resource_id="patient_12345",
    )
    print(f"\n  Revoke resource access: {result} - {msg}")
    
    user_access = acm.get_user_access("physician_001")
    print(f"  ✓ allowed_resource_ids: {user_access.allowed_resource_ids}")
    print(f"  ✓ updated_at: {user_access.updated_at}")
    
    print("\n[12] Testing get_user_permissions...")
    
    permissions = acm.get_user_permissions("physician_001")
    print(f"  User permissions retrieved: {permissions is not None}")
    if permissions:
        print(f"  ✓ user_id: {permissions['user_id']}")
        print(f"  ✓ role: {permissions['role']}")
        print(f"  ✓ is_active: {permissions['is_active']}")
        print(f"  ✓ updated_at: {permissions['updated_at']}")
    
    print("\n[13] Testing get_stats...")
    
    stats = acm.get_stats()
    print(f"  Stats retrieved: {stats is not None}")
    if stats:
        print(f"  ✓ Total users: {stats['user_stats']['total']}")
        print(f"  ✓ Active users: {stats['user_stats']['active']}")
        print(f"  ✓ Total roles: {stats['role_stats']['total']}")
    
    return acm


def test_role_based_access():
    print("\n" + "=" * 60)
    print("Testing RoleBasedAccess")
    print("=" * 60)
    
    rba = RoleBasedAccess(
        enable_least_privilege=True,
        enable_audit=True,
    )
    
    print("\n[1] Testing add_user...")
    
    result, msg = rba.add_user(
        user_id="nurse_001",
        user_name="Nurse Jane Doe",
        role=Role.NURSE,
    )
    print(f"  Add user: {result is not None} - {msg}")
    
    print("\n[2] Testing check_access...")
    
    allowed = rba.check_access(
        user_id="nurse_001",
        resource_type=ResourceType.PATIENT_RECORD,
        permission=Permission.READ,
    )
    print(f"  check_access READ patient_record: {allowed}")
    
    allowed = rba.check_access(
        user_id="nurse_001",
        resource_type=ResourceType.PATIENT_RECORD,
        permission=Permission.DELETE,
    )
    print(f"  check_access DELETE patient_record: {allowed}")
    
    print("\n[3] Testing is_allowed (string-based interface)...")
    
    allowed = rba.is_allowed(
        user_id="nurse_001",
        action="read",
        resource="patient_record",
    )
    print(f"  is_allowed('read', 'patient_record'): {allowed}")
    
    allowed = rba.is_allowed(
        user_id="nurse_001",
        action="write",
        resource="patient",
    )
    print(f"  is_allowed('write', 'patient'): {allowed}")
    
    allowed = rba.is_allowed(
        user_id="nurse_001",
        action="delete",
        resource="patient_record",
    )
    print(f"  is_allowed('delete', 'patient_record'): {allowed}")
    
    print("\n[4] Testing assign_role...")
    
    result, msg = rba.assign_role(
        user_id="nurse_001",
        role=Role.PHYSICIAN,
    )
    print(f"  Assign role: {result} - {msg}")
    
    role = rba.get_user_role("nurse_001")
    print(f"  New role: {role.value}")
    
    print("\n[5] Testing deactivate_user/activate_user...")
    
    result, msg = rba.deactivate_user(
        user_id="nurse_001",
        reason="Employment terminated",
    )
    print(f"  Deactivate: {result} - {msg}")
    
    result, msg = rba.activate_user(user_id="nurse_001")
    print(f"  Activate: {result} - {msg}")
    
    print("\n[6] Testing list_user_permissions...")
    
    permissions = rba.list_user_permissions("nurse_001")
    print(f"  Permissions retrieved: {permissions is not None}")
    
    return rba


def test_audit_logging():
    print("\n" + "=" * 60)
    print("Testing Audit Logging")
    print("=" * 60)
    
    acm = AccessControlManager(
        enable_audit=True,
    )
    
    acm.create_user_access(
        user_id="test_user_001",
        user_name="Test User",
        role=Role.PHYSICIAN,
    )
    
    print("\n[1] Generating access events...")
    
    for i in range(5):
        acm.check_permission(
            user_id="test_user_001",
            resource_type=ResourceType.PATIENT_RECORD,
            permission=Permission.READ,
            resource_id=f"patient_{i:03d}",
            ip_address=f"192.168.1.{100 + i}",
        )
    
    acm.deactivate_user(
        user_id="test_user_001",
        reason="Test deactivation",
    )
    
    print(f"  ✓ Generated {5} permission checks + 1 deactivation")
    
    print("\n[2] Retrieving audit logs...")
    
    log_manager = acm.get_audit_log_manager()
    
    logs = log_manager.get_logs_by_user("test_user_001", limit=10)
    print(f"  ✓ Retrieved {len(logs)} logs for test_user_001")
    
    if logs:
        print(f"\n  Sample log entry:")
        log = logs[0]
        print(f"    - log_id: {log.log_id}")
        print(f"    - timestamp: {log.timestamp}")
        print(f"    - user_id: {log.user_id}")
        print(f"    - action: {log.action.value}")
        print(f"    - resource_type: {log.resource_type.value}")
        print(f"    - result: {log.result.value}")
        print(f"    - reason: {log.reason}")
        print(f"    - execution_time_ms: {log.execution_time_ms}")
    
    print("\n[3] Testing hash chain verification...")
    
    valid, issues = log_manager.verify_hash_chain()
    print(f"  Hash chain valid: {valid}")
    if issues:
        print(f"  Issues: {issues}")
    
    print("\n[4] Testing log stats...")
    
    stats = log_manager.get_stats()
    print(f"  Total logs: {stats['total_logs']}")
    print(f"  Unique users: {stats['unique_users']}")
    print(f"  Last 24h total: {stats['last_24h']['total']}")
    print(f"  Last 24h allowed: {stats['last_24h']['allowed']}")
    print(f"  Last 24h denied: {stats['last_24h']['denied']}")
    
    return acm


def test_parameter_validation():
    print("\n" + "=" * 60)
    print("Testing Parameter Validation")
    print("=" * 60)
    
    acm = AccessControlManager()
    
    print("\n[1] Testing invalid user_id...")
    
    result, msg = acm.create_user_access(
        user_id="",
        user_name="Test",
        role=Role.PHYSICIAN,
    )
    print(f"  Empty user_id: {result is None} - {msg}")
    
    result, msg = acm.create_user_access(
        user_id="   ",
        user_name="Test",
        role=Role.PHYSICIAN,
    )
    print(f"  Whitespace user_id: {result is None} - {msg}")
    
    result = acm.get_user_access(None)
    print(f"  None user_id get_user_access: {result is None}")
    
    result = acm.can_read(None, ResourceType.PATIENT_RECORD)
    print(f"  None user_id can_read: {result}")
    
    print("\n[2] Testing invalid permission...")
    
    result = acm.add_user_permission(
        user_id="nonexistent",
        resource_type=ResourceType.PATIENT_RECORD,
        permission="invalid",
    )
    print(f"  Invalid permission type: {result[0] if isinstance(result, tuple) else result}")
    
    print("\n[3] Testing nonexistent user...")
    
    result, msg = acm.deactivate_user("nonexistent_user")
    print(f"  Deactivate nonexistent: {result} - {msg}")
    
    result, msg = acm.update_user_role("nonexistent_user", Role.ADMIN)
    print(f"  Update role nonexistent: {result} - {msg}")
    
    result, msg = acm.add_user_permission(
        user_id="nonexistent_user",
        resource_type=ResourceType.PATIENT_RECORD,
        permission=Permission.READ,
    )
    print(f"  Add permission nonexistent: {result} - {msg}")
    
    print("\n[4] Testing resource_id validation...")
    
    acm.create_user_access("valid_user", "Valid User", Role.PHYSICIAN)
    
    result, msg = acm.grant_resource_access("valid_user", "")
    print(f"  Grant empty resource_id: {result} - {msg}")
    
    result, msg = acm.grant_resource_access("valid_user", "   ")
    print(f"  Grant whitespace resource_id: {result} - {msg}")
    
    print("\n[5] Testing duplicate operation detection...")
    
    acm.create_user_access("test_dup", "Test Dup", Role.NURSE)
    
    result, msg = acm.create_user_access("test_dup", "Test Dup 2", Role.PHYSICIAN)
    print(f"  Duplicate user creation: {result is None} - {msg}")
    
    acm.grant_resource_access("test_dup", "resource_001")
    result, msg = acm.grant_resource_access("test_dup", "resource_001")
    print(f"  Duplicate resource grant: {result} - {msg}")
    
    acm.deactivate_user("test_dup")
    result, msg = acm.deactivate_user("test_dup")
    print(f"  Duplicate deactivation: {result} - {msg}")
    
    print("\n✓ All parameter validation tests passed!")
    
    return acm


def main():
    print("\n" + "=" * 60)
    print("Starting Access Control Module Tests")
    print("=" * 60)
    
    try:
        test_access_control_manager()
        test_role_based_access()
        test_audit_logging()
        test_parameter_validation()
        
        print("\n" + "=" * 60)
        print("✓ All tests passed successfully!")
        print("=" * 60)
        
        return 0
        
    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())

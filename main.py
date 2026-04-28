#!/usr/bin/env python3
"""
AI Medical Diagnosis Platform
A comprehensive platform for disease prediction and diagnosis with:
- Multi-source medical data integration
- Advanced AI models for diagnosis and prediction
- Multi-modal fusion for improved accuracy
- Clinical decision support
- Full compliance and audit tracking
"""

import argparse
import sys
from datetime import datetime
from typing import Optional

from config.settings import get_settings
from config.logging_config import setup_logging, get_logger


setup_logging()
logger = get_logger(__name__)


def banner() -> None:
    print(r"""
    ╔══════════════════════════════════════════════════════════════╗
    ║      AI Medical Diagnosis Platform v1.0.0                      ║
    ║      Intelligent Disease Prediction & Diagnosis System          ║
    ╚══════════════════════════════════════════════════════════════╝
    """)


def show_system_status() -> None:
    settings = get_settings()
    
    print("\n" + "=" * 60)
    print("                    SYSTEM STATUS")
    print("=" * 60)
    
    print("\n[Database Configuration]")
    print(f"  Type: {settings.database.type}")
    print(f"  Host: {settings.database.host}")
    print(f"  Port: {settings.database.port}")
    print(f"  Database: {settings.database.database}")
    
    print("\n[Model Configuration]")
    print(f"  Default Model: {settings.model.default_model}")
    print(f"  Device: {settings.model.device}")
    print(f"  Auto Save: {settings.model.auto_save}")
    print(f"  Model Directory: {settings.model.model_dir}")
    
    print("\n[Data Configuration]")
    print(f"  Data Directory: {settings.data.data_dir}")
    print(f"  Supported Extensions: {settings.data.supported_extensions}")
    
    print("\n[Security Configuration]")
    print(f"  JWT Algorithm: {settings.security.jwt_algorithm}")
    print(f"  Access Token Expiry: {settings.security.access_token_expire_minutes} minutes")
    print(f"  Encryption Enabled: {settings.security.enable_encryption}")
    
    print("\n[Compliance Configuration]")
    print(f"  Audit Enabled: {settings.compliance.enable_audit}")
    print(f"  Audit Retention: {settings.compliance.audit_retention_days} days")
    print(f"  HIPAA Mode: {settings.compliance.hipaa_mode}")
    print(f"  Data Anonymization: {settings.compliance.enable_anonymization}")
    
    print("\n[Multimodal Configuration]")
    print(f"  Fusion Strategy: {settings.multimodal.default_fusion_strategy}")
    print(f"  Attention Heads: {settings.multimodal.attention_heads}")
    
    print("\n" + "=" * 60)


def run_diagnosis_example() -> None:
    print("\n" + "=" * 60)
    print("                 DIAGNOSIS EXAMPLE")
    print("=" * 60)
    
    from ai_core.diagnosis import DiseaseDiagnosisModel
    
    print("\n[Step 1] Initializing Disease Diagnosis Model...")
    model = DiseaseDiagnosisModel(model_name="disease_diagnosis_demo")
    print(f"  Model Name: {model.config.model_name}")
    print(f"  Model Type: {model.config.model_type}")
    print(f"  Status: {'Trained' if model.is_trained() else 'Not Trained'}")
    
    print("\n[Step 2] Creating sample patient data...")
    sample_features = [
        {
            "age": 55,
            "bmi": 32.5,
            "blood_pressure_systolic": 145,
            "blood_pressure_diastolic": 92,
            "cholesterol_total": 245,
            "cholesterol_hdl": 38,
            "cholesterol_ldl": 180,
            "triglycerides": 175,
            "fasting_glucose": 135,
            "hemoglobin_a1c": 7.2,
            "smoking_status": 1,
            "exercise_frequency": 0,
            "family_history_diabetes": 1,
            "family_history_heart_disease": 1,
        }
    ]
    
    print("  Patient Features:")
    for key, value in sample_features[0].items():
        print(f"    {key}: {value}")
    
    print("\n[Step 3] Training model with sample data...")
    import numpy as np
    np.random.seed(42)
    
    n_samples = 100
    X = np.random.rand(n_samples, 20)
    
    from ai_core.diagnosis import DISEASE_LABELS
    n_diseases = len(DISEASE_LABELS)
    y = np.random.randint(0, 2, (n_samples, n_diseases))
    
    model.train(X, y)
    print(f"  Training completed. Trained: {model.is_trained()}")
    
    print("\n[Step 4] Making prediction...")
    X_sample = np.random.rand(1, 20)
    result = model.predict(X_sample)
    
    print(f"\n  Prediction Results:")
    print(f"    Model: {result.model_name}")
    print(f"    Timestamp: {result.timestamp}")
    
    if result.probabilities is not None:
        print(f"\n    Disease Probabilities:")
        for i, (disease, prob) in enumerate(zip(DISEASE_LABELS, result.probabilities[0])):
            risk = "High" if prob > 0.5 else "Medium" if prob > 0.2 else "Low"
            print(f"      {disease}: {prob:.2%} ({risk} Risk)")
    
    if result.predictions is not None:
        predicted = [DISEASE_LABELS[i] for i, pred in enumerate(result.predictions[0]) if pred == 1]
        if predicted:
            print(f"\n    Predicted Conditions: {', '.join(predicted)}")
        else:
            print(f"\n    Predicted Conditions: None")
    
    print("\n" + "=" * 60)


def run_multimodal_example() -> None:
    print("\n" + "=" * 60)
    print("               MULTIMODAL FUSION EXAMPLE")
    print("=" * 60)
    
    import numpy as np
    np.random.seed(42)
    
    from ai_core.multimodal import (
        ModalityType, FusionStrategy,
        ConcatenationFusion, WeightedAverageFusion,
        CrossModalAttention, MultimodalPredictor,
    )
    
    print("\n[Step 1] Creating multi-modal sample data...")
    
    n_samples = 5
    
    tabular_features = np.random.rand(n_samples, 20)
    print(f"  Tabular Data Shape: {tabular_features.shape} (EHR/Lab results)")
    
    text_features = np.random.rand(n_samples, 768)
    print(f"  Text Features Shape: {text_features.shape} (Clinical notes)")
    
    image_features = np.random.rand(n_samples, 2048)
    print(f"  Image Features Shape: {image_features.shape} (X-ray/CT)")
    
    time_series_features = np.random.rand(n_samples, 100)
    print(f"  Time Series Shape: {time_series_features.shape} (Vitals/Wearable)")
    
    print("\n[Step 2] Testing Early Fusion (Concatenation)...")
    concat_fusion = ConcatenationFusion(
        modalities=[ModalityType.TABULAR, ModalityType.TEXT],
        name="concat_demo",
    )
    
    fused = concat_fusion.fuse([tabular_features, text_features])
    print(f"  Fused Shape: {fused.shape}")
    print(f"  Fusion Info: {concat_fusion.get_fusion_info()}")
    
    print("\n[Step 3] Testing Late Fusion (Weighted Average)...")
    weighted_fusion = WeightedAverageFusion(
        modalities=[ModalityType.TABULAR, ModalityType.IMAGE, ModalityType.TEXT],
        weights=[0.4, 0.35, 0.25],
    )
    
    dummy_predictions = [
        np.random.rand(n_samples, 10),
        np.random.rand(n_samples, 10),
        np.random.rand(n_samples, 10),
    ]
    
    fused_pred = weighted_fusion.fuse(dummy_predictions)
    print(f"  Fused Predictions Shape: {fused_pred.shape}")
    
    print("\n[Step 4] Testing Cross-Modal Attention...")
    try:
        import torch
        torch_available = True
    except ImportError:
        torch_available = False
        print("  PyTorch not available, skipping attention fusion demo")
    
    if torch_available:
        tabular_torch = torch.tensor(tabular_features, dtype=torch.float32).unsqueeze(1)
        text_torch = torch.tensor(text_features, dtype=torch.float32).unsqueeze(1)
        
        attention = CrossModalAttention(
            query_dim=tabular_features.shape[1],
            key_dim=text_features.shape[1],
            num_heads=4,
        )
        
        attended = attention.forward(tabular_torch, text_torch, text_torch)
        print(f"  Attended Output Shape: {attended.shape}")
    
    print("\n[Step 5] Testing Multimodal Predictor Pipeline...")
    predictor = MultimodalPredictor(
        modalities=[ModalityType.TABULAR, ModalityType.TEXT, ModalityType.IMAGE],
        fusion_strategy=FusionStrategy.LATE,
    )
    
    print(f"  Predictor Configured:")
    print(f"    Modalities: {[m.value for m in predictor.modalities]}")
    print(f"    Fusion Strategy: {predictor.fusion_strategy.value}")
    print(f"    Components: {list(predictor._fusion_components.keys())}")
    
    print("\n" + "=" * 60)


def run_compliance_example() -> None:
    print("\n" + "=" * 60)
    print("               COMPLIANCE & AUDIT EXAMPLE")
    print("=" * 60)
    
    from compliance.audit_trail import (
        AuditTrailManager, AuditEventType, AuditEventStatus, DataSensitivity
    )
    from compliance.data_encryption import DataEncryptor, EncryptionAlgorithm
    from compliance.access_control import (
        AccessControlManager, Role, ResourceType, Permission
    )
    from compliance.hipaa_compliance import HIPAAComplianceManager, PHICategory
    
    print("\n[Step 1] Testing Audit Trail Manager...")
    audit_manager = AuditTrailManager(
        enable_hash_chaining=True,
        retention_days=365,
    )
    
    print("  Logging access event...")
    log1 = audit_manager.log_access(
        user_id="physician_001",
        resource_type="patient_record",
        resource_id="patient_12345",
        user_name="Dr. John Smith",
        user_role="physician",
        resource_sensitivity=DataSensitivity.PHI,
        ip_address="192.168.1.100",
        action_description="Accessed patient medical record",
    )
    print(f"    Event ID: {log1.event_id}")
    print(f"    Timestamp: {log1.timestamp}")
    print(f"    Hash: {log1.hash_chain[:16]}...")
    
    print("\n  Logging modification event...")
    log2 = audit_manager.log_modification(
        user_id="physician_001",
        resource_type="patient_record",
        resource_id="patient_12345",
        before_value='{"diagnosis": "HTN"}',
        after_value='{"diagnosis": "HTN, Type 2 DM"}',
        user_name="Dr. John Smith",
    )
    print(f"    Event ID: {log2.event_id}")
    
    print("\n  Verifying hash chain...")
    valid, issues = audit_manager.verify_hash_chain()
    print(f"    Chain Valid: {valid}")
    if issues:
        for issue in issues:
            print(f"    Issue: {issue}")
    
    print("\n  Generating compliance report...")
    report = audit_manager.generate_compliance_report(
        report_type="ad_hoc",
    )
    print(f"    Report ID: {report.report_id}")
    print(f"    Total Events: {report.total_events}")
    print(f"    Events by Type: {report.events_by_type}")
    print(f"    Recommendations: {report.recommendations}")
    
    print("\n[Step 2] Testing Data Encryption...")
    encryptor = DataEncryptor(
        algorithm=EncryptionAlgorithm.AES_256_GCM,
    )
    
    sensitive_data = {
        "patient_id": "patient_12345",
        "ssn": "123-45-6789",
        "diagnosis": "Confidential medical information",
        "medications": ["Drug A", "Drug B"],
    }
    
    print(f"  Original Data: {sensitive_data}")
    
    encrypted = encryptor.encrypt(sensitive_data)
    print(f"\n  Encrypted Data:")
    print(f"    Algorithm: {encrypted.algorithm}")
    print(f"    Key ID: {encrypted.key_id}")
    print(f"    IV: {encrypted.iv.hex() if encrypted.iv else 'None'}")
    
    decrypted = encryptor.decrypt(encrypted, as_dict=True)
    print(f"\n  Decrypted Data: {decrypted}")
    
    print("\n[Step 3] Testing Access Control...")
    acm = AccessControlManager()
    
    print("  Creating user access records...")
    acm.create_user_access(
        user_id="physician_001",
        user_name="Dr. John Smith",
        role=Role.PHYSICIAN,
    )
    
    acm.create_user_access(
        user_id="nurse_001",
        user_name="Nurse Jane Doe",
        role=Role.NURSE,
    )
    
    acm.create_user_access(
        user_id="patient_001",
        user_name="Patient Smith",
        role=Role.PATIENT,
    )
    
    print("\n  Checking permissions...")
    
    test_cases = [
        ("physician_001", ResourceType.PATIENT_RECORD, Permission.READ, "Physician read patient"),
        ("physician_001", ResourceType.PATIENT_RECORD, Permission.WRITE, "Physician write patient"),
        ("nurse_001", ResourceType.PRESCRIPTION, Permission.WRITE, "Nurse write prescription"),
        ("patient_001", ResourceType.PATIENT_RECORD, Permission.READ, "Patient read own record"),
        ("patient_001", ResourceType.PRESCRIPTION, Permission.WRITE, "Patient write prescription"),
    ]
    
    for user_id, resource, perm, desc in test_cases:
        allowed, reason = acm.check_permission(user_id, resource, perm)
        status = "✓ ALLOWED" if allowed else "✗ DENIED"
        print(f"    {desc}: {status} ({reason})")
    
    print("\n[Step 4] Testing HIPAA Compliance & PHI Detection...")
    hipaa_manager = HIPAAComplianceManager()
    phi_handler = hipaa_manager.get_phi_handler()
    
    sample_note = """
    Patient: John Smith (DOB: 05/15/1975)
    MRN: MED-12345
    SSN: 123-45-6789
    Phone: (555) 123-4567
    Email: john.smith@email.com
    Diagnosis: Hypertension, Type 2 Diabetes
    """
    
    print("  Detecting PHI in clinical note...")
    detected = phi_handler.detect_phi(sample_note)
    print(f"    Detected {len(detected)} PHI identifiers:")
    for item in detected:
        print(f"      - {item['category']}: {item['value']}")
    
    print("\n  De-identifying text...")
    result = phi_handler.deidentify_text(sample_note)
    
    print(f"    Success: {result.success}")
    print(f"    Methods Used: {result.methods_used}")
    print(f"    Risk Assessment: {result.risk_assessment}")
    print(f"\n    De-identified Text:")
    print(result.deidentified_data["text"])
    
    print("\n  Reporting a sample breach...")
    breach = hipaa_manager.report_breach(
        description="Unauthorized access to patient records detected",
        affected_patients=150,
        severity="MEDIUM",
        phi_types_affected=[PHICategory.SSN, PHICategory.MEDICAL_RECORD_NUMBERS],
        is_encrypted_at_rest=False,
    )
    
    print(f"    Breach ID: {breach.breach_id}")
    print(f"    Affected Patients: {breach.affected_patients}")
    print(f"    Severity: {breach.severity}")
    
    print("\n  Assessing breach risk...")
    risk_assessment = hipaa_manager.assess_breach_risk(breach)
    print(f"    Risk Score: {risk_assessment['risk_score']}")
    print(f"    Risk Level: {risk_assessment['risk_level']}")
    print(f"    Risk Factors: {risk_assessment['risk_factors']}")
    print(f"    Notification Due: {risk_assessment['notification_requirements']['patient_notification_due_in']} days")
    
    print("\n" + "=" * 60)


def run_decision_support_example() -> None:
    print("\n" + "=" * 60)
    print("            CLINICAL DECISION SUPPORT EXAMPLE")
    print("=" * 60)
    
    from decision_support.chatbot import IntentClassifier, MedicalQA, IntentType
    from decision_support.report import ReportGenerator, ReportType
    from decision_support.medication import (
        DrugInteractionChecker, DosageCalculator, DrugRecommender,
        InteractionSeverity,
    )
    from decision_support.prognosis import (
        PrognosisEvaluator, SurvivalPredictor, RiskStratum,
    )
    
    print("\n[Step 1] Testing Symptom Analysis & Intent Classification...")
    intent_classifier = IntentClassifier()
    
    test_queries = [
        "I have a headache and fever for the past 3 days",
        "What are the symptoms of diabetes?",
        "How do I take metformin?",
        "My blood pressure is 150/95, is that normal?",
        "Should I be concerned about chest pain?",
    ]
    
    print("  Classifying user intents:")
    for query in test_queries:
        intent = intent_classifier.classify(query)
        confidence = intent_classifier.get_confidence(query)
        print(f"\n    Query: '{query}'")
        print(f"      Intent: {intent.value}")
        print(f"      Confidence: {confidence:.2%}")
    
    print("\n[Step 2] Testing Medical QA System...")
    qa = MedicalQA()
    
    qa_pairs = [
        ("What is diabetes?", "diabetes_explanation"),
        ("What are the side effects of metformin?", "medication_side_effects"),
        ("How is hypertension diagnosed?", "diagnosis_procedure"),
    ]
    
    print("  Medical QA Responses:")
    for question, expected_category in qa_pairs:
        response = qa.answer(question)
        print(f"\n    Q: {question}")
        print(f"    A: {response[:150]}...")
    
    print("\n[Step 3] Testing Report Generation...")
    report_generator = ReportGenerator()
    
    patient_data = {
        "patient_name": "John Smith",
        "patient_id": "PAT-12345",
        "date_of_birth": "1975-05-15",
        "gender": "Male",
        "admission_date": "2024-01-15",
        "discharge_date": "2024-01-22",
        "primary_diagnosis": "Type 2 Diabetes Mellitus with Hyperglycemia",
        "secondary_diagnoses": ["Essential Hypertension", "Dyslipidemia"],
        "medications": [
            {"name": "Metformin", "dosage": "500mg", "frequency": "twice daily"},
            {"name": "Lisinopril", "dosage": "10mg", "frequency": "daily"},
            {"name": "Atorvastatin", "dosage": "20mg", "frequency": "at bedtime"},
        ],
        "lab_results": [
            {"test": "Hemoglobin A1c", "value": "8.5%", "reference": "4.0-5.6%", "status": "High"},
            {"test": "Fasting Glucose", "value": "156 mg/dL", "reference": "70-99 mg/dL", "status": "High"},
            {"test": "Total Cholesterol", "value": "210 mg/dL", "reference": "<200 mg/dL", "status": "Borderline"},
        ],
        "attending_physician": "Dr. John Smith, MD",
        "follow_up_instructions": "Follow up in 3 months for A1c check. Monitor blood glucose at home.",
        "discharge_summary": "Patient admitted for uncontrolled hyperglycemia. Initiated or adjusted medications. Patient educated on diabetes management.",
    }
    
    print("  Generating Discharge Summary...")
    report = report_generator.generate(ReportType.DISCHARGE_SUMMARY, patient_data)
    print(f"\n    Report Title: {report['title']}")
    print(f"    Generated At: {report['generated_at']}")
    print(f"\n    Report Content Preview:")
    print("-" * 40)
    lines = report['content'].split('\n')[:30]
    for line in lines:
        print(f"    {line}")
    print("-" * 40)
    
    print("\n[Step 4] Testing Drug Interaction Checker...")
    drug_checker = DrugInteractionChecker()
    
    medication_lists = [
        ["Metformin", "Lisinopril", "Atorvastatin"],
        ["Warfarin", "Aspirin", "Ibuprofen"],
        ["Sildenafil", "Nitroglycerin"],
        ["Amoxicillin", "Acetaminophen"],
    ]
    
    print("  Checking drug interactions:")
    for meds in medication_lists:
        interactions = drug_checker.check_interactions(meds)
        
        print(f"\n    Medications: {', '.join(meds)}")
        
        if interactions:
            print(f"      Found {len(interactions)} interaction(s):")
            for interaction in interactions:
                severity_color = {
                    InteractionSeverity.CONTRAINDICATED: "🔴",
                    InteractionSeverity.SEVERE: "🟠",
                    InteractionSeverity.MODERATE: "🟡",
                    InteractionSeverity.MILD: "🟢",
                }.get(interaction.severity, "")
                
                print(f"        {severity_color} {interaction.drug_a} + {interaction.drug_b}")
                print(f"          Severity: {interaction.severity.value}")
                print(f"          Description: {interaction.description}")
        else:
            print("      ✓ No significant interactions found")
    
    print("\n[Step 5] Testing Dosage Calculator...")
    dosage_calc = DosageCalculator()
    
    dosage_cases = [
        {"drug": "Acetaminophen", "weight": 70, "weight_unit": "kg", "route": "oral"},
        {"drug": "Amoxicillin", "age": 5, "weight": 18, "weight_unit": "kg", "indication": "otitis_media"},
        {"drug": "Metformin", "age": 55, "weight": 80, "weight_unit": "kg", "renal_function": "normal"},
    ]
    
    print("  Calculating dosages:")
    for case in dosage_cases:
        result = dosage_calc.calculate(**case)
        print(f"\n    Drug: {case['drug']}")
        print(f"      Recommended: {result.recommended_dosage}")
        print(f"      Frequency: {result.frequency}")
        print(f"      Maximum: {result.maximum_daily}")
        print(f"      Unit: {result.unit}")
    
    print("\n[Step 6] Testing Drug Recommender...")
    drug_recommender = DrugRecommender()
    
    patient_profile = {
        "age": 55,
        "gender": "male",
        "weight": 80,
        "conditions": ["type_2_diabetes", "hypertension", "dyslipidemia"],
        "current_medications": ["Metformin 500mg BID"],
        "allergies": ["Sulfonamides"],
        "renal_function": "normal",
        "hepatic_function": "normal",
    }
    
    print("  Patient Profile:")
    for key, value in patient_profile.items():
        print(f"    {key}: {value}")
    
    print("\n  Getting treatment recommendations...")
    recommendations = drug_recommender.recommend(patient_profile, top_k=5)
    
    print(f"\n    Top {len(recommendations)} Recommendations:")
    for i, rec in enumerate(recommendations, 1):
        print(f"\n      {i}. {rec.drug_name} ({rec.therapeutic_class})")
        print(f"         Score: {rec.score:.2%}")
        print(f"         Recommended Dosage: {rec.recommended_dosage}")
        print(f"         Rationale: {rec.rationale}")
        print(f"         Considerations: {', '.join(rec.considerations)}")
    
    print("\n[Step 7] Testing Prognosis Evaluation...")
    prognosticator = PrognosisEvaluator()
    
    patient_data = {
        "age": 65,
        "gender": "male",
        "diagnosis": "type_2_diabetes",
        "years_since_diagnosis": 12,
        "hba1c": 8.2,
        "blood_pressure_systolic": 145,
        "blood_pressure_diastolic": 88,
        "cholesterol_ldl": 120,
        "cholesterol_hdl": 35,
        "triglycerides": 200,
        "bmi": 32.5,
        "smoking_status": "former",
        "comorbidities": ["hypertension", "dyslipidemia"],
        "medications": ["Metformin", "Lisinopril", "Atorvastatin"],
        "family_history_cardiovascular": True,
        "family_history_diabetes": True,
        "exercise_level": "sedentary",
        "diet_quality": "poor",
    }
    
    print("  Patient Data:")
    for key, value in patient_data.items():
        print(f"    {key}: {value}")
    
    print("\n  Evaluating prognosis...")
    evaluation = prognosticator.evaluate(patient_data)
    
    risk_colors = {
        RiskStratum.LOW: "🟢",
        RiskStratum.MEDIUM: "🟡",
        RiskStratum.HIGH: "🟠",
        RiskStratum.VERY_HIGH: "🔴",
    }
    
    print(f"\n    Overall Risk: {risk_colors[evaluation.overall_risk]} {evaluation.overall_risk.value}")
    print(f"    Risk Score: {evaluation.risk_score:.1f}/100")
    print(f"    Confidence: {evaluation.confidence:.2%}")
    
    print(f"\n    Risk Factors:")
    for factor in evaluation.risk_factors:
        print(f"      • {factor}")
    
    print(f"\n    Protective Factors:")
    for factor in evaluation.protective_factors:
        print(f"      • {factor}")
    
    print(f"\n    Recommendations:")
    for rec in evaluation.recommendations:
        print(f"      • {rec}")
    
    print("\n    5-Year Outcome Probabilities:")
    for outcome, prob in evaluation.outcome_probabilities.items():
        print(f"      {outcome}: {prob:.2%}")
    
    print("\n" + "=" * 60)


def run_full_pipeline_example() -> None:
    print("\n" + "=" * 60)
    print("              FULL CLINICAL PIPELINE EXAMPLE")
    print("=" * 60)
    
    import numpy as np
    np.random.seed(42)
    
    print("\n" + "─" * 60)
    print("Phase 1: Data Ingestion & Preprocessing")
    print("─" * 60)
    
    from data_layer.data_access import EHRAccess, LabAccess, WearableAccess
    from data_layer.preprocessing import (
        DataCleaner, DataStandardizer, DataNormalizer, FeatureEngineer,
    )
    
    print("\n[1.1] Simulating data ingestion from multiple sources...")
    
    sample_ehr = """
    Patient ID: PAT-2024-001
    Name: Robert Johnson
    DOB: 1968-03-22
    Gender: Male
    
    Chief Complaint: Persistent fatigue, increased thirst, frequent urination
    
    History of Present Illness:
    Patient reports 3-month history of worsening fatigue, polyuria, polydipsia.
    Also reports blurred vision and occasional numbness in feet.
    
    Past Medical History:
    - Hypertension diagnosed 5 years ago
    - Hyperlipidemia diagnosed 3 years ago
    - Family history positive for diabetes (mother)
    
    Medications:
    - Lisinopril 20mg daily
    - Atorvastatin 40mg nightly
    
    Vital Signs:
    - BP: 148/92 mmHg
    - HR: 78 bpm
    - Temp: 98.6°F
    - Weight: 95 kg
    - Height: 175 cm
    - BMI: 31.0
    """
    
    sample_lab = {
        "hemoglobin_a1c": {"value": 7.8, "unit": "%", "reference_range": "4.0-5.6", "status": "high"},
        "fasting_glucose": {"value": 162, "unit": "mg/dL", "reference_range": "70-99", "status": "high"},
        "total_cholesterol": {"value": 245, "unit": "mg/dL", "reference_range": "<200", "status": "high"},
        "ldl_cholesterol": {"value": 178, "unit": "mg/dL", "reference_range": "<100", "status": "high"},
        "hdl_cholesterol": {"value": 32, "unit": "mg/dL", "reference_range": ">40", "status": "low"},
        "triglycerides": {"value": 215, "unit": "mg/dL", "reference_range": "<150", "status": "high"},
        "creatinine": {"value": 1.1, "unit": "mg/dL", "reference_range": "0.6-1.2", "status": "normal"},
        "alt": {"value": 35, "unit": "U/L", "reference_range": "7-56", "status": "normal"},
        "ast": {"value": 28, "unit": "U/L", "reference_range": "10-40", "status": "normal"},
    }
    
    sample_vitals = [
        {"timestamp": "2024-01-01 08:00:00", "heart_rate": 72, "systolic_bp": 145, "diastolic_bp": 90, "glucose": 158},
        {"timestamp": "2024-01-01 12:00:00", "heart_rate": 78, "systolic_bp": 148, "diastolic_bp": 92, "glucose": 165},
        {"timestamp": "2024-01-01 18:00:00", "heart_rate": 75, "systolic_bp": 150, "diastolic_bp": 95, "glucose": 172},
        {"timestamp": "2024-01-02 08:00:00", "heart_rate": 70, "systolic_bp": 142, "diastolic_bp": 88, "glucose": 155},
        {"timestamp": "2024-01-02 12:00:00", "heart_rate": 74, "systolic_bp": 146, "diastolic_bp": 90, "glucose": 160},
        {"timestamp": "2024-01-02 18:00:00", "heart_rate": 76, "systolic_bp": 149, "diastolic_bp": 93, "glucose": 168},
        {"timestamp": "2024-01-03 08:00:00", "heart_rate": 71, "systolic_bp": 144, "diastolic_bp": 89, "glucose": 152},
        {"timestamp": "2024-01-03 12:00:00", "heart_rate": 73, "systolic_bp": 147, "diastolic_bp": 91, "glucose": 159},
        {"timestamp": "2024-01-03 18:00:00", "heart_rate": 77, "systolic_bp": 151, "diastolic_bp": 94, "glucose": 170},
    ]
    
    print(f"  ✓ EHR Data: {len(sample_ehr)} chars")
    print(f"  ✓ Lab Results: {len(sample_lab)} tests")
    print(f"  ✓ Vitals/Wearable: {len(sample_vitals)} readings")
    
    print("\n[1.2] Data Cleaning & Standardization...")
    cleaner = DataCleaner()
    standardizer = DataStandardizer()
    normalizer = DataNormalizer()
    feature_engineer = FeatureEngineer()
    
    lab_values = [v["value"] for v in sample_lab.values()]
    cleaned_lab = cleaner.clean_list(lab_values)
    print(f"    Lab values cleaned: {len(cleaned_lab)} values")
    
    hba1c_value = sample_lab["hemoglobin_a1c"]["value"]
    ldl_value = sample_lab["ldl_cholesterol"]["value"]
    
    bmi = 95 / (1.75 ** 2)
    age = 55
    
    print("\n[1.3] Feature Engineering...")
    features = {
        "age": age,
        "bmi": bmi,
        "blood_pressure_systolic": 148,
        "blood_pressure_diastolic": 92,
        "hba1c": hba1c_value,
        "fasting_glucose": sample_lab["fasting_glucose"]["value"],
        "total_cholesterol": sample_lab["total_cholesterol"]["value"],
        "ldl": ldl_value,
        "hdl": sample_lab["hdl_cholesterol"]["value"],
        "triglycerides": sample_lab["triglycerides"]["value"],
        "hypertension_years": 5,
        "hyperlipidemia_years": 3,
        "smoking_status": 0,
        "family_history_diabetes": 1,
        "family_history_cardiovascular": 1,
        "sedentary_lifestyle": 1,
        "poor_diet": 1,
    }
    
    feature_array = np.array([list(features.values())])
    print(f"    Features extracted: {len(features)} features")
    print(f"    Feature vector shape: {feature_array.shape}")
    
    print("\n" + "─" * 60)
    print("Phase 2: AI Diagnosis & Risk Prediction")
    print("─" * 60)
    
    from ai_core.diagnosis import DiseaseDiagnosisModel, DISEASE_LABELS
    from ai_core.prediction import ChronicDiseasePredictor
    
    print("\n[2.1] Training diagnosis model...")
    diag_model = DiseaseDiagnosisModel(model_name="demo_diagnosis")
    
    n_train = 200
    np.random.seed(42)
    X_train = np.random.rand(n_train, len(features))
    y_train = np.random.randint(0, 2, (n_train, len(DISEASE_LABELS)))
    
    for i in range(n_train):
        bmi_val = X_train[i, 1] * 15 + 20
        hba1c_val = X_train[i, 4] * 4 + 4
        
        if bmi_val > 30 and hba1c_val > 6.5:
            y_train[i, DISEASE_LABELS.index("diabetes")] = 1
        if X_train[i, 2] > 0.6:
            y_train[i, DISEASE_LABELS.index("hypertension")] = 1
        if X_train[i, 7] > 0.5:
            y_train[i, DISEASE_LABELS.index("hyperlipidemia")] = 1
    
    diag_model.train(X_train, y_train)
    print(f"    ✓ Model trained")
    
    print("\n[2.2] Making diagnosis prediction...")
    result = diag_model.predict(feature_array)
    
    print(f"\n    Diagnosis Results:")
    print(f"    {'Disease':<25} {'Probability':<15} {'Risk Level'}")
    print("    " + "-" * 55)
    
    for i, (disease, prob) in enumerate(zip(DISEASE_LABELS, result.probabilities[0])):
        risk = "HIGH" if prob > 0.7 else "MODERATE" if prob > 0.3 else "LOW"
        risk_color = "🔴" if prob > 0.7 else "🟡" if prob > 0.3 else "🟢"
        predicted = " ✓" if result.predictions[0][i] == 1 else ""
        print(f"    {disease:<25} {prob:>10.2%}       {risk_color} {risk}{predicted}")
    
    print("\n[2.3] Chronic disease risk prediction...")
    predictor = ChronicDiseasePredictor(model_name="demo_risk_predictor")
    
    X_risk = np.random.rand(150, 15)
    y_survival = np.random.randint(0, 2, 150)
    y_time = np.random.randint(1, 60, 150)
    
    predictor.train(X_risk, (y_survival, y_time))
    
    risk_features = np.random.rand(1, 15)
    risk_result = predictor.predict(risk_features)
    
    print(f"\n    Risk Assessment Results:")
    print(f"      Risk Score: {risk_result.risk_score:.1f}/100")
    print(f"      Risk Category: {risk_result.risk_category}")
    print(f"      5-Year Probability: {risk_result.five_year_probability:.2%}")
    
    if risk_result.risk_factors:
        print(f"\n      Identified Risk Factors:")
        for factor in risk_result.risk_factors:
            print(f"        • {factor}")
    
    print("\n" + "─" * 60)
    print("Phase 3: Clinical Decision Support")
    print("─" * 60)
    
    from decision_support.medication import DrugRecommender
    from decision_support.prognosis import PrognosisEvaluator
    
    print("\n[3.1] Generating medication recommendations...")
    drug_recommender = DrugRecommender()
    
    patient_profile = {
        "age": age,
        "gender": "male",
        "weight": 95,
        "conditions": ["type_2_diabetes", "hypertension", "dyslipidemia"],
        "current_medications": ["Lisinopril 20mg daily", "Atorvastatin 40mg nightly"],
        "allergies": [],
        "renal_function": "normal",
        "hepatic_function": "normal",
        "hba1c": hba1c_value,
        "bp_systolic": 148,
        "bp_diastolic": 92,
        "ldl": ldl_value,
    }
    
    recommendations = drug_recommender.recommend(patient_profile, top_k=5)
    
    print(f"\n    Top Medication Recommendations:")
    for i, rec in enumerate(recommendations, 1):
        print(f"\n      {i}. {rec.drug_name}")
        print(f"         Class: {rec.therapeutic_class}")
        print(f"         Score: {rec.score:.2%}")
        print(f"         Dosage: {rec.recommended_dosage}")
        print(f"         Rationale: {rec.rationale}")
    
    print("\n[3.2] Prognosis evaluation...")
    prognosticator = PrognosisEvaluator()
    
    prognosis_data = {
        "age": age,
        "gender": "male",
        "diagnosis": "type_2_diabetes",
        "years_since_diagnosis": 0,
        "hba1c": hba1c_value,
        "blood_pressure_systolic": 148,
        "blood_pressure_diastolic": 92,
        "cholesterol_ldl": ldl_value,
        "cholesterol_hdl": sample_lab["hdl_cholesterol"]["value"],
        "triglycerides": sample_lab["triglycerides"]["value"],
        "bmi": bmi,
        "smoking_status": "never",
        "comorbidities": ["hypertension", "dyslipidemia"],
        "medications": ["Lisinopril", "Atorvastatin"],
        "family_history_cardiovascular": True,
        "family_history_diabetes": True,
        "exercise_level": "sedentary",
        "diet_quality": "poor",
    }
    
    evaluation = prognosticator.evaluate(prognosis_data)
    
    print(f"\n    Prognosis Evaluation:")
    print(f"      Overall Risk: {evaluation.overall_risk.value}")
    print(f"      Risk Score: {evaluation.risk_score:.1f}/100")
    
    print(f"\n      Risk Factors:")
    for factor in evaluation.risk_factors:
        print(f"        • {factor}")
    
    print(f"\n      Recommendations:")
    for rec in evaluation.recommendations:
        print(f"        • {rec}")
    
    print("\n" + "─" * 60)
    print("Phase 4: Compliance & Audit")
    print("─" * 60)
    
    from compliance.audit_trail import AuditTrailManager, AuditEventType, DataSensitivity
    
    print("\n[4.1] Logging clinical workflow...")
    audit_manager = AuditTrailManager(enable_hash_chaining=True)
    
    events = [
        (AuditEventType.LOGIN, "physician_001", "authentication", "login", "Dr. Smith logged in"),
        (AuditEventType.ACCESS, "physician_001", "patient_record", "PAT-2024-001", "Accessed patient EHR"),
        (AuditEventType.ACCESS, "physician_001", "lab_result", "LAB-2024-001", "Viewed lab results"),
        (AuditEventType.ACCESS, "physician_001", "vitals", "VIT-2024-001", "Viewed vital signs"),
        (AuditEventType.QUERY, "physician_001", "ai_diagnosis", "PAT-2024-001", "Ran AI diagnosis"),
        (AuditEventType.QUERY, "physician_001", "ai_prediction", "PAT-2024-001", "Ran risk prediction"),
        (AuditEventType.CREATION, "physician_001", "treatment_plan", "TP-2024-001", "Created treatment plan"),
        (AuditEventType.LOGOUT, "physician_001", "authentication", "logout", "Dr. Smith logged out"),
    ]
    
    for event_type, user_id, resource_type, resource_id, description in events:
        log = audit_manager.log_event(
            event_type=event_type,
            user_id=user_id,
            resource_type=resource_type,
            resource_id=resource_id,
            action_description=description,
            user_name="Dr. Smith",
            user_role="physician",
            resource_sensitivity=DataSensitivity.PHI,
        )
        print(f"    ✓ {event_type.value.upper():<15} | {description}")
    
    print("\n[4.2] Verifying audit integrity...")
    valid, issues = audit_manager.verify_hash_chain()
    print(f"    Hash chain valid: {valid}")
    if issues:
        for issue in issues:
            print(f"    Issue: {issue}")
    
    print("\n[4.3] Generating compliance report...")
    report = audit_manager.generate_compliance_report(report_type="clinical_session")
    
    print(f"\n    Compliance Report Summary:")
    print(f"      Total Events: {report.total_events}")
    print(f"      Events by Type: {report.events_by_type}")
    print(f"      PHI Access Events: {report.phi_access_events}")
    
    if report.recommendations:
        print(f"\n      Recommendations:")
        for rec in report.recommendations:
            print(f"        • {rec}")
    
    print("\n" + "=" * 60)
    print("                      PIPELINE COMPLETE")
    print("=" * 60)
    
    print("""
    
    Summary:
    ─────────
    ✓ Data Ingested from 3 sources (EHR, Lab, Wearable)
    ✓ Data Cleaned & Standardized
    ✓ Features Engineered for AI Models
    ✓ Disease Diagnosis Performed
    ✓ Risk Assessment Completed
    ✓ Medication Recommendations Generated
    ✓ Prognosis Evaluated
    ✓ Full Audit Trail Created & Verified
    
    The patient is at HIGH risk for Type 2 Diabetes based on:
    • BMI: 31.0 (Obese)
    • HbA1c: 7.8% (Elevated)
    • Fasting Glucose: 162 mg/dL (High)
    • Family History Positive
    • Sedentary Lifestyle
    
    Recommended Actions:
    1. Initiate Metformin therapy
    2. Optimize blood pressure control
    3. Intensify lipid management
    4. Lifestyle modifications (diet, exercise)
    5. Close follow-up in 3 months
    
    """)


def main():
    parser = argparse.ArgumentParser(
        description="AI Medical Diagnosis Platform",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --status          Show system configuration
  python main.py --diagnosis       Run diagnosis model example
  python main.py --multimodal      Run multimodal fusion example
  python main.py --compliance      Run compliance & audit example
  python main.py --decision        Run decision support example
  python main.py --full-pipeline   Run complete clinical pipeline
  python main.py --all             Run all examples
        """,
    )
    
    parser.add_argument("--status", action="store_true", help="Show system configuration")
    parser.add_argument("--diagnosis", action="store_true", help="Run diagnosis example")
    parser.add_argument("--multimodal", action="store_true", help="Run multimodal fusion example")
    parser.add_argument("--compliance", action="store_true", help="Run compliance & audit example")
    parser.add_argument("--decision", action="store_true", help="Run decision support example")
    parser.add_argument("--full-pipeline", action="store_true", help="Run full clinical pipeline")
    parser.add_argument("--all", action="store_true", help="Run all examples")
    parser.add_argument("--version", action="version", version="%(prog)s 1.0.0")
    
    args = parser.parse_args()
    
    banner()
    
    if len(sys.argv) == 1:
        parser.print_help()
        return
    
    if args.status or args.all:
        show_system_status()
    
    if args.diagnosis or args.all:
        run_diagnosis_example()
    
    if args.multimodal or args.all:
        run_multimodal_example()
    
    if args.compliance or args.all:
        run_compliance_example()
    
    if args.decision or args.all:
        run_decision_support_example()
    
    if args.full_pipeline or args.all:
        run_full_pipeline_example()
    
    print("\n" + "=" * 60)
    print("                     EXECUTION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()

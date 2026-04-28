from .config.settings import Settings, get_settings
from .config.logging_config import setup_logging, get_logger

from .data_layer.data_access import (
    BaseDataAccess, DataSourceInfo, RawDataRecord,
    EHRAccess, ImageAccess, LabAccess, WearableAccess,
)
from .data_layer.preprocessing import (
    DataCleaner, DataStandardizer, DataNormalizer, FeatureEngineer,
)
from .data_layer.patient_management import (
    PatientRecord, MedicalRecord, PatientDatabase, RecordTracker,
)

from .ai_core import (
    BaseModel, ModelConfig, PredictionResult, ModelPerformance,
    DiseaseDiagnosisModel, ChronicDiseasePredictor,
    MedicalImageAnalyzer, EarlyScreeningModel,
)
from .ai_core.multimodal import (
    ModalityType, FusionStrategy, BaseFusion,
    ConcatenationFusion, AdditionFusion,
    WeightedAverageFusion, StackingFusion,
    CrossModalAttention, GatedFusion,
    MultimodalPredictor,
)

from .decision_support import (
    IntentClassifier, ConversationManager, MedicalQA,
    ReportGenerator, ReportType,
    DrugInteractionChecker, DosageCalculator, DrugRecommender,
    PrognosisEvaluator, SurvivalPredictor, OutcomePredictor,
)

from .compliance import (
    AuditTrailManager, AuditLog, ComplianceReport,
    DataEncryptor, EncryptionManager, HashManager,
    AccessControlManager, RoleBasedAccess, Permission,
    HIPAAComplianceManager, PHIHandler, BreachNotification,
)

__version__ = "1.0.0"
__author__ = "AI Medical Platform Team"

__all__ = [
    "Settings", "get_settings",
    "setup_logging", "get_logger",
    "BaseDataAccess", "DataSourceInfo", "RawDataRecord",
    "EHRAccess", "ImageAccess", "LabAccess", "WearableAccess",
    "DataCleaner", "DataStandardizer", "DataNormalizer", "FeatureEngineer",
    "PatientRecord", "MedicalRecord", "PatientDatabase", "RecordTracker",
    "BaseModel", "ModelConfig", "PredictionResult", "ModelPerformance",
    "DiseaseDiagnosisModel", "ChronicDiseasePredictor",
    "MedicalImageAnalyzer", "EarlyScreeningModel",
    "ModalityType", "FusionStrategy", "BaseFusion",
    "ConcatenationFusion", "AdditionFusion",
    "WeightedAverageFusion", "StackingFusion",
    "CrossModalAttention", "GatedFusion",
    "MultimodalPredictor",
    "IntentClassifier", "ConversationManager", "MedicalQA",
    "ReportGenerator", "ReportType",
    "DrugInteractionChecker", "DosageCalculator", "DrugRecommender",
    "PrognosisEvaluator", "SurvivalPredictor", "OutcomePredictor",
    "AuditTrailManager", "AuditLog", "ComplianceReport",
    "DataEncryptor", "EncryptionManager", "HashManager",
    "AccessControlManager", "RoleBasedAccess", "Permission",
    "HIPAAComplianceManager", "PHIHandler", "BreachNotification",
]

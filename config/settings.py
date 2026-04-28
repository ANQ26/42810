import os
from pathlib import Path
from typing import List, Optional
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


class DatabaseConfig(BaseModel):
    url: str = "sqlite:///./medical_ai.db"
    echo: bool = False
    pool_size: int = 10


class ModelConfig(BaseModel):
    base_path: Path = Path("./models")
    device: str = "cuda"
    batch_size: int = 32
    learning_rate: float = 1e-4
    epochs: int = 50


class DataConfig(BaseModel):
    raw_data_path: Path = Path("./data/raw")
    processed_data_path: Path = Path("./data/processed")
    image_data_path: Path = Path("./data/images")
    ehr_data_path: Path = Path("./data/ehr")
    allowed_image_formats: List[str] = ["jpg", "jpeg", "png", "dicom", "nii.gz"]
    max_file_size: int = 100 * 1024 * 1024


class SecurityConfig(BaseModel):
    secret_key: str = Field(default_factory=lambda: os.urandom(32).hex())
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 60 * 24
    encryption_key: str = Field(default_factory=lambda: os.urandom(32).hex())


class ComplianceConfig(BaseModel):
    enable_audit_trail: bool = True
    log_retention_days: int = 365
    require_authorization: bool = True
    data_anonymization: bool = True


class MultimodalConfig(BaseModel):
    enable_text_encoder: bool = True
    enable_image_encoder: bool = True
    enable_tabular_encoder: bool = True
    fusion_strategy: str = "attention"
    embedding_dim: int = 768


class Settings(BaseSettings):
    app_name: str = "Medical AI Diagnosis System"
    version: str = "1.0.0"
    debug: bool = False
    environment: str = "development"
    
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)
    compliance: ComplianceConfig = Field(default_factory=ComplianceConfig)
    multimodal: MultimodalConfig = Field(default_factory=MultimodalConfig)
    
    class Config:
        env_file = ".env"
        env_nested_delimiter = "__"
        case_sensitive = False


_settings: Optional[Settings] = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings

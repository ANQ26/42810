from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union
from uuid import uuid4

import numpy as np


class MedicationType(Enum):
    PRESCRIPTION = "prescription"
    OVER_THE_COUNTER = "over_the_counter"
    HERBAL = "herbal"
    SUPPLEMENT = "supplement"


class AdministrationRoute(Enum):
    ORAL = "oral"
    INTRAVENOUS = "intravenous"
    INTRAMUSCULAR = "intramuscular"
    SUBCUTANEOUS = "subcutaneous"
    TOPICAL = "topical"
    INHALATION = "inhalation"
    RECTAL = "rectal"
    VAGINAL = "vaginal"
    OPHTHALMIC = "ophthalmic"
    OTIC = "otic"


class InteractionSeverity(Enum):
    MINOR = "minor"
    MODERATE = "moderate"
    MAJOR = "major"
    CONTRAINDICATED = "contraindicated"


@dataclass
class Medication:
    medication_id: str = field(default_factory=lambda: str(uuid4()))
    name: str = ""
    generic_name: str = ""
    brand_names: List[str] = field(default_factory=list)
    drug_class: str = ""
    medication_type: MedicationType = MedicationType.PRESCRIPTION
    
    dosage_form: str = ""
    available_strengths: List[str] = field(default_factory=list)
    default_strength: str = ""
    
    indications: List[str] = field(default_factory=list)
    contraindications: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    
    side_effects: List[Dict[str, Any]] = field(default_factory=list)
    adverse_reactions: List[Dict[str, Any]] = field(default_factory=list)
    
    interactions: List[Dict[str, Any]] = field(default_factory=list)
    
    pregnancy_category: str = ""
    lactation_risk: str = ""
    
    renal_adjustment: Optional[Dict[str, Any]] = None
    hepatic_adjustment: Optional[Dict[str, Any]] = None
    
    created_at: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Prescription:
    prescription_id: str = field(default_factory=lambda: str(uuid4()))
    patient_id: str = ""
    medication_name: str = ""
    medication_id: str = ""
    
    dosage: str = ""
    strength: str = ""
    route: AdministrationRoute = AdministrationRoute.ORAL
    frequency: str = ""
    duration: str = ""
    quantity: float = 0.0
    quantity_unit: str = ""
    
    refills_allowed: int = 0
    refills_used: int = 0
    
    indication: str = ""
    instructions: str = ""
    additional_notes: str = ""
    
    prescribed_by: str = ""
    prescribed_date: datetime = field(default_factory=datetime.now)
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    
    status: str = "active"
    is_prn: bool = False
    
    created_at: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DrugInteraction:
    interaction_id: str = field(default_factory=lambda: str(uuid4()))
    medication1: str = ""
    medication2: str = ""
    severity: InteractionSeverity = InteractionSeverity.MODERATE
    
    description: str = ""
    mechanism: str = ""
    clinical_significance: str = ""
    
    risk_increase: Optional[float] = None
    affected_parameter: str = ""
    
    management: List[str] = field(default_factory=list)
    monitoring: List[str] = field(default_factory=list)
    
    evidence_level: str = ""
    references: List[str] = field(default_factory=list)
    
    created_at: datetime = field(default_factory=datetime.now)


@dataclass
class DosageRecommendation:
    medication_name: str = ""
    medication_id: str = ""
    
    recommended_dosage: str = ""
    recommended_strength: str = ""
    recommended_frequency: str = ""
    recommended_route: AdministrationRoute = AdministrationRoute.ORAL
    
    min_dosage: Optional[float] = None
    max_dosage: Optional[float] = None
    dosage_unit: str = ""
    
    rationale: str = ""
    adjustments: List[str] = field(default_factory=list)
    
    warnings: List[str] = field(default_factory=list)
    monitoring_parameters: List[str] = field(default_factory=list)
    
    confidence: float = 0.0


class DrugInteractionChecker:
    
    def __init__(self):
        self._interaction_database: Dict[Tuple[str, str], DrugInteraction] = {}
        self._medication_database: Dict[str, Medication] = {}
        self._initialize_common_interactions()
    
    def _initialize_common_interactions(self) -> None:
        common_interactions = [
            {
                "med1": "aspirin",
                "med2": "warfarin",
                "severity": InteractionSeverity.MAJOR,
                "description": "阿司匹林可能增强华法林的抗凝作用，增加出血风险。",
                "mechanism": "阿司匹林抑制血小板聚集，华法林抑制维生素K依赖性凝血因子。两者合用显著增加出血风险。",
                "management": [
                    "避免同时使用，如必须合用需密切监测INR值",
                    "考虑使用替代药物",
                    "教育患者识别出血征象",
                ],
                "monitoring": ["INR", "血红蛋白", "血细胞比容"],
            },
            {
                "med1": "ibuprofen",
                "med2": "lisinopril",
                "severity": InteractionSeverity.MODERATE,
                "description": "布洛芬可能降低赖诺普利的降压效果并增加肾损伤风险。",
                "mechanism": "NSAIDs抑制前列腺素合成，可能影响ACE抑制剂的降压效果和肾脏灌注。",
                "management": [
                    "短期使用时监测血压和肾功能",
                    "考虑使用对乙酰氨基酚替代",
                    "避免长期合用",
                ],
                "monitoring": ["血压", "血清肌酐", "血钾"],
            },
            {
                "med1": "metformin",
                "med2": "contrast_media",
                "severity": InteractionSeverity.MAJOR,
                "description": "二甲双胍与造影剂合用可能增加乳酸性酸中毒风险。",
                "mechanism": "造影剂可能影响肾功能，导致二甲双胍蓄积，增加乳酸性酸中毒风险。",
                "management": [
                    "造影检查前48小时停用二甲双胍",
                    "检查后48小时肾功能正常后可恢复使用",
                    "检查期间充分水化",
                ],
                "monitoring": ["血清肌酐", "eGFR", "血乳酸"],
            },
            {
                "med1": "simvastatin",
                "med2": "erythromycin",
                "severity": InteractionSeverity.CONTRAINDICATED,
                "description": "红霉素显著增加辛伐他汀血药浓度，增加横纹肌溶解风险。",
                "mechanism": "红霉素是CYP3A4抑制剂，辛伐他汀主要经CYP3A4代谢。两者合用导致辛伐他汀清除减少。",
                "management": [
                    "禁止合用",
                    "考虑使用其他抗生素或其他他汀类药物",
                    "如必须合用需密切监测肌痛等症状",
                ],
                "monitoring": ["CK", "肌痛症状", "肾功能"],
            },
            {
                "med1": "warfarin",
                "med2": "sulfamethoxazole",
                "severity": InteractionSeverity.MAJOR,
                "description": "磺胺甲恶唑增强华法林的抗凝作用，显著增加出血风险。",
                "mechanism": "磺胺甲恶唑抑制华法林代谢并可能影响维生素K循环。",
                "management": [
                    "密切监测INR，可能需要减少华法林剂量",
                    "考虑使用替代抗生素",
                    "教育患者识别出血征象",
                ],
                "monitoring": ["INR", "血红蛋白"],
            },
            {
                "med1": "digoxin",
                "med2": "amiodarone",
                "severity": InteractionSeverity.MAJOR,
                "description": "胺碘酮显著增加地高辛血药浓度，可能导致地高辛中毒。",
                "mechanism": "胺碘酮抑制地高辛的肾脏和非肾脏清除。",
                "management": [
                    "地高辛剂量应减少50%",
                    "密切监测地高辛血药浓度",
                    "监测心率和心电图",
                ],
                "monitoring": ["地高辛血药浓度", "心率", "ECG"],
            },
        ]
        
        for interaction_data in common_interactions:
            key1 = (interaction_data["med1"], interaction_data["med2"])
            key2 = (interaction_data["med2"], interaction_data["med1"])
            
            interaction = DrugInteraction(
                medication1=interaction_data["med1"],
                medication2=interaction_data["med2"],
                severity=interaction_data["severity"],
                description=interaction_data["description"],
                mechanism=interaction_data["mechanism"],
                management=interaction_data["management"],
                monitoring=interaction_data["monitoring"],
            )
            
            self._interaction_database[key1] = interaction
            self._interaction_database[key2] = interaction
    
    def check_interaction(
        self,
        medication1: str,
        medication2: str,
    ) -> Optional[DrugInteraction]:
        key1 = (medication1.lower(), medication2.lower())
        key2 = (medication2.lower(), medication1.lower())
        
        if key1 in self._interaction_database:
            return self._interaction_database[key1]
        if key2 in self._interaction_database:
            return self._interaction_database[key2]
        
        return None
    
    def check_multiple_interactions(
        self,
        medications: List[str],
    ) -> List[DrugInteraction]:
        interactions = []
        
        for i in range(len(medications)):
            for j in range(i + 1, len(medications)):
                interaction = self.check_interaction(medications[i], medications[j])
                if interaction:
                    interactions.append(interaction)
        
        return interactions
    
    def get_interaction_summary(
        self,
        medications: List[str],
    ) -> Dict[str, Any]:
        interactions = self.check_multiple_interactions(medications)
        
        severity_counts = {
            "contraindicated": 0,
            "major": 0,
            "moderate": 0,
            "minor": 0,
        }
        
        for interaction in interactions:
            severity_counts[interaction.severity.value] += 1
        
        recommendations = []
        
        if severity_counts["contraindicated"] > 0:
            recommendations.append("存在禁忌合用的药物组合，应避免同时使用")
        
        if severity_counts["major"] > 0:
            recommendations.append("存在严重相互作用，需要密切监测或调整治疗方案")
        
        if severity_counts["moderate"] > 0:
            recommendations.append("存在中度相互作用，建议监测相关参数")
        
        return {
            "total_medications": len(medications),
            "total_interactions": len(interactions),
            "severity_breakdown": severity_counts,
            "interactions": [
                {
                    "medication1": i.medication1,
                    "medication2": i.medication2,
                    "severity": i.severity.value,
                    "description": i.description,
                    "management": i.management,
                }
                for i in interactions
            ],
            "recommendations": recommendations,
            "overall_risk": self._assess_overall_risk(severity_counts),
        }
    
    def _assess_overall_risk(self, severity_counts: Dict[str, int]) -> str:
        if severity_counts["contraindicated"] > 0:
            return "critical"
        elif severity_counts["major"] >= 2 or severity_counts["major"] > 0 and severity_counts["moderate"] >= 2:
            return "high"
        elif severity_counts["major"] > 0 or severity_counts["moderate"] >= 2:
            return "moderate"
        elif severity_counts["moderate"] > 0 or severity_counts["minor"] > 0:
            return "low"
        else:
            return "minimal"
    
    def add_interaction(
        self,
        medication1: str,
        medication2: str,
        severity: InteractionSeverity,
        description: str,
        **kwargs,
    ) -> DrugInteraction:
        interaction = DrugInteraction(
            medication1=medication1.lower(),
            medication2=medication2.lower(),
            severity=severity,
            description=description,
            mechanism=kwargs.get("mechanism", ""),
            clinical_significance=kwargs.get("clinical_significance", ""),
            management=kwargs.get("management", []),
            monitoring=kwargs.get("monitoring", []),
        )
        
        key1 = (medication1.lower(), medication2.lower())
        key2 = (medication2.lower(), medication1.lower())
        
        self._interaction_database[key1] = interaction
        self._interaction_database[key2] = interaction
        
        return interaction


class DosageCalculator:
    
    def __init__(self):
        self._dosage_database: Dict[str, Dict[str, Any]] = {}
        self._initialize_dosage_data()
    
    def _initialize_dosage_data(self) -> None:
        self._dosage_database = {
            "metformin": {
                "indication_dosages": {
                    "type_2_diabetes": {
                        "initial": "500 mg PO BID or 850 mg PO daily",
                        "maintenance": "500-850 mg PO BID-TID",
                        "max_daily": 2550,
                        "unit": "mg",
                    },
                },
                "renal_adjustment": {
                    "eGFR_30_45": "Consider dose reduction",
                    "eGFR_less_30": "Contraindicated",
                },
                "administration": "With meals to reduce GI upset",
            },
            "lisinopril": {
                "indication_dosages": {
                    "hypertension": {
                        "initial": "10 mg PO daily",
                        "maintenance": "10-40 mg PO daily",
                        "max_daily": 80,
                        "unit": "mg",
                    },
                    "heart_failure": {
                        "initial": "2.5-5 mg PO daily",
                        "maintenance": "20-40 mg PO daily",
                        "max_daily": 40,
                        "unit": "mg",
                    },
                },
                "renal_adjustment": {
                    "CrCl_10_30": "Reduce dose by 50%",
                    "CrCl_less_10": "Use caution",
                },
                "administration": "May take with or without food",
            },
            "atorvastatin": {
                "indication_dosages": {
                    "hyperlipidemia": {
                        "initial": "10-20 mg PO daily",
                        "maintenance": "10-80 mg PO daily",
                        "max_daily": 80,
                        "unit": "mg",
                    },
                    "high_risk_primary_prevention": {
                        "initial": "20-40 mg PO daily",
                        "max_daily": 80,
                        "unit": "mg",
                    },
                },
                "hepatic_adjustment": {
                    "moderate_hepatic_impairment": "Consider dose reduction",
                    "severe_hepatic_impairment": "Use with caution",
                },
                "administration": "May take with or without food, at any time of day",
            },
            "metoprolol": {
                "indication_dosages": {
                    "hypertension": {
                        "initial": "25-50 mg PO BID",
                        "maintenance": "100-450 mg PO daily in divided doses",
                        "max_daily": 450,
                        "unit": "mg",
                    },
                    "angina": {
                        "initial": "50 mg PO BID",
                        "maintenance": "100-400 mg PO daily in divided doses",
                        "max_daily": 400,
                        "unit": "mg",
                    },
                    "heart_failure": {
                        "initial": "12.5-25 mg PO daily",
                        "maintenance": "50-200 mg PO daily",
                        "max_daily": 200,
                        "unit": "mg",
                    },
                },
                "administration": "With food to increase absorption",
            },
            "omeprazole": {
                "indication_dosages": {
                    "gastroesophageal_reflux": {
                        "initial": "20 mg PO daily for 4 weeks",
                        "maintenance": "20 mg PO daily",
                        "max_daily": 40,
                        "unit": "mg",
                    },
                    "gastric_ulcer": {
                        "initial": "20 mg PO daily for 4-8 weeks",
                        "max_daily": 40,
                        "unit": "mg",
                    },
                    "h_pylori_eradication": {
                        "initial": "20 mg PO BID for 10-14 days with antibiotics",
                        "max_daily": 40,
                        "unit": "mg",
                    },
                },
                "hepatic_adjustment": {
                    "hepatic_impairment": "Consider dose reduction",
                },
                "administration": "Take 30-60 minutes before meals",
            },
            "amoxicillin": {
                "indication_dosages": {
                    "mild_to_moderate_infection": {
                        "initial": "250-500 mg PO q8h",
                        "max_daily": 3000,
                        "unit": "mg",
                    },
                    "severe_infection": {
                        "initial": "875 mg PO q12h or 500 mg PO q8h",
                        "max_daily": 4000,
                        "unit": "mg",
                    },
                    "h_pylori_eradication": {
                        "initial": "1000 mg PO BID with other agents",
                        "max_daily": 2000,
                        "unit": "mg",
                    },
                },
                "renal_adjustment": {
                    "CrCl_10_30": "250-500 mg PO q12h",
                    "CrCl_less_10": "250-500 mg PO q24h",
                },
                "administration": "May take with or without food",
            },
        }
    
    def calculate_dosage(
        self,
        medication_name: str,
        indication: str,
        patient_weight_kg: Optional[float] = None,
        renal_function: Optional[Dict[str, float]] = None,
        hepatic_function: Optional[Dict[str, float]] = None,
        **kwargs,
    ) -> DosageRecommendation:
        med_data = self._dosage_database.get(medication_name.lower(), {})
        
        indication_data = med_data.get("indication_dosages", {}).get(indication, {})
        
        if not indication_data:
            all_indications = list(med_data.get("indication_dosages", {}).keys())
            if all_indications:
                indication_data = med_data["indication_dosages"][all_indications[0]]
        
        recommendation = DosageRecommendation(
            medication_name=medication_name,
            recommended_dosage=indication_data.get("initial", ""),
            recommended_frequency="",
            rationale="",
        )
        
        if indication_data:
            recommendation.min_dosage = indication_data.get("max_daily")
            recommendation.max_dosage = indication_data.get("max_daily")
            recommendation.dosage_unit = indication_data.get("unit", "mg")
            
            if "initial" in indication_data:
                recommendation.recommended_dosage = indication_data["initial"]
            if "maintenance" in indication_data:
                recommendation.recommended_frequency = "See maintenance dosage"
            
            if renal_function:
                renal_adjustment = med_data.get("renal_adjustment", {})
                if renal_adjustment:
                    egfr = renal_function.get("eGFR")
                    crcl = renal_function.get("CrCl")
                    
                    adjustments = []
                    if egfr and egfr < 30:
                        if "eGFR_less_30" in renal_adjustment:
                            adjustments.append(renal_adjustment["eGFR_less_30"])
                    elif egfr and 30 <= egfr < 45:
                        if "eGFR_30_45" in renal_adjustment:
                            adjustments.append(renal_adjustment["eGFR_30_45"])
                    
                    recommendation.adjustments = adjustments
            
            if hepatic_function:
                hepatic_adjustment = med_data.get("hepatic_adjustment", {})
                if hepatic_adjustment:
                    recommendation.adjustments.extend(list(hepatic_adjustment.values()))
            
            admin_note = med_data.get("administration")
            if admin_note:
                recommendation.warnings = [admin_note]
        
        return recommendation
    
    def get_available_indications(
        self,
        medication_name: str,
    ) -> List[str]:
        med_data = self._dosage_database.get(medication_name.lower(), {})
        return list(med_data.get("indication_dosages", {}).keys())
    
    def get_medication_info(
        self,
        medication_name: str,
    ) -> Dict[str, Any]:
        return self._dosage_database.get(medication_name.lower(), {})


class DrugRecommender:
    
    def __init__(
        self,
        interaction_checker: Optional[DrugInteractionChecker] = None,
        dosage_calculator: Optional[DosageCalculator] = None,
    ):
        self.interaction_checker = interaction_checker or DrugInteractionChecker()
        self.dosage_calculator = dosage_calculator or DosageCalculator()
        
        self._drug_database: Dict[str, Dict[str, Any]] = {}
        self._initialize_drug_database()
    
    def _initialize_drug_database(self) -> None:
        self._drug_database = {
            "hypertension": {
                "first_line": [
                    {"name": "lisinopril", "class": "ACE inhibitor", "notes": "First line for most patients"},
                    {"name": "losartan", "class": "ARB", "notes": "Alternative for ACE inhibitor intolerant patients"},
                    {"name": "hydrochlorothiazide", "class": "Thiazide diuretic", "notes": "Good for elderly African American patients"},
                    {"name": "amlodipine", "class": "Calcium channel blocker", "notes": "Good for elderly patients"},
                ],
                "second_line": [
                    {"name": "metoprolol", "class": "Beta blocker", "notes": "Good if comorbid CAD"},
                    {"name": "carvedilol", "class": "Alpha/beta blocker", "notes": "Good for heart failure"},
                    {"name": "spironolactone", "class": "Aldosterone antagonist", "notes": "Good for heart failure"},
                ],
                "lifestyle_modifications": [
                    "DASH diet",
                    "Sodium restriction < 2300 mg/day",
                    "Weight loss if overweight/obese",
                    "Regular physical activity",
                    "Limit alcohol consumption",
                    "Smoking cessation",
                ],
            },
            "type_2_diabetes": {
                "first_line": [
                    {"name": "metformin", "class": "Biguanide", "notes": "First line unless contraindicated"},
                ],
                "second_line": [
                    {"name": "empagliflozin", "class": "SGLT2 inhibitor", "notes": "Consider if CVD or CKD present"},
                    {"name": "liraglutide", "class": "GLP-1 agonist", "notes": "Consider if CVD or weight loss desired"},
                    {"name": "glipizide", "class": "Sulfonylurea", "notes": "Risk of hypoglycemia"},
                    {"name": "sitagliptin", "class": "DPP-4 inhibitor", "notes": "Low risk of hypoglycemia"},
                    {"name": "insulin glargine", "class": "Long-acting insulin", "notes": "When oral agents insufficient"},
                ],
                "lifestyle_modifications": [
                    "Medical nutrition therapy",
                    "Weight loss of 5-10% if overweight/obese",
                    "Regular physical activity",
                    "Smoking cessation",
                    "Limit alcohol consumption",
                ],
            },
            "dyslipidemia": {
                "first_line": [
                    {"name": "atorvastatin", "class": "Statin (high intensity)", "notes": "For high risk patients"},
                    {"name": "rosuvastatin", "class": "Statin (high intensity)", "notes": "For high risk patients"},
                    {"name": "simvastatin", "class": "Statin (moderate intensity)", "notes": "For moderate risk patients"},
                    {"name": "pravastatin", "class": "Statin (moderate intensity)", "notes": "Lower drug interaction risk"},
                ],
                "second_line": [
                    {"name": "ezetimibe", "class": "Cholesterol absorption inhibitor", "notes": "Add to statin if not at goal"},
                    {"name": "fenofibrate", "class": "Fibrate", "notes": "For severe hypertriglyceridemia"},
                    {"name": "evolocumab", "class": "PCSK9 inhibitor", "notes": "For very high risk patients"},
                ],
                "lifestyle_modifications": [
                    "Heart-healthy diet",
                    "Weight loss if overweight/obese",
                    "Regular physical activity",
                    "Smoking cessation",
                    "Limit alcohol consumption",
                ],
            },
            "gastroesophageal_reflux": {
                "first_line": [
                    {"name": "omeprazole", "class": "PPI", "notes": "First line for severe symptoms"},
                    {"name": "lansoprazole", "class": "PPI", "notes": "Similar to omeprazole"},
                    {"name": "pantoprazole", "class": "PPI", "notes": "Good IV option"},
                ],
                "second_line": [
                    {"name": "ranitidine", "class": "H2 blocker", "notes": "For mild symptoms"},
                    {"name": "famotidine", "class": "H2 blocker", "notes": "For mild symptoms"},
                    {"name": "antacids", "class": "Antacid", "notes": "For immediate relief"},
                ],
                "lifestyle_modifications": [
                    "Weight loss if overweight/obese",
                    "Elevate head of bed",
                    "Avoid large meals before bedtime",
                    "Avoid trigger foods (fatty, spicy, caffeine, chocolate)",
                    "Smoking cessation",
                    "Limit alcohol consumption",
                ],
            },
        }
    
    def recommend_drugs(
        self,
        condition: str,
        patient_factors: Optional[Dict[str, Any]] = None,
        current_medications: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        condition_data = self._drug_database.get(condition.lower(), {})
        
        if not condition_data:
            return {
                "condition": condition,
                "found": False,
                "message": f"No treatment recommendations found for condition: {condition}",
            }
        
        recommendations = {
            "condition": condition,
            "found": True,
            "first_line_therapies": [],
            "second_line_therapies": [],
            "lifestyle_modifications": condition_data.get("lifestyle_modifications", []),
            "interactions": {},
            "warnings": [],
        }
        
        for drug in condition_data.get("first_line", []):
            drug_info = drug.copy()
            
            if current_medications:
                interactions = []
                for curr_med in current_medications:
                    interaction = self.interaction_checker.check_interaction(drug["name"], curr_med)
                    if interaction:
                        interactions.append({
                            "with_medication": curr_med,
                            "severity": interaction.severity.value,
                            "description": interaction.description,
                        })
                
                if interactions:
                    drug_info["potential_interactions"] = interactions
                    
                    severe = [i for i in interactions if i["severity"] in ["major", "contraindicated"]]
                    if severe:
                        drug_info["warning"] = "Potential severe interactions with current medications"
                        recommendations["warnings"].append(
                            f"{drug['name']} may have severe interactions with current medications"
                        )
            
            recommendations["first_line_therapies"].append(drug_info)
        
        for drug in condition_data.get("second_line", []):
            drug_info = drug.copy()
            
            if current_medications:
                interactions = []
                for curr_med in current_medications:
                    interaction = self.interaction_checker.check_interaction(drug["name"], curr_med)
                    if interaction:
                        interactions.append({
                            "with_medication": curr_med,
                            "severity": interaction.severity.value,
                            "description": interaction.description,
                        })
                
                if interactions:
                    drug_info["potential_interactions"] = interactions
            
            recommendations["second_line_therapies"].append(drug_info)
        
        if current_medications and len(current_medications) >= 2:
            interaction_summary = self.interaction_checker.get_interaction_summary(current_medications)
            recommendations["current_medication_interactions"] = interaction_summary
        
        return recommendations
    
    def get_available_conditions(self) -> List[str]:
        return list(self._drug_database.keys())
    
    def add_condition_recommendations(
        self,
        condition: str,
        first_line: List[Dict[str, Any]],
        second_line: List[Dict[str, Any]],
        lifestyle_modifications: List[str],
    ) -> None:
        self._drug_database[condition.lower()] = {
            "first_line": first_line,
            "second_line": second_line,
            "lifestyle_modifications": lifestyle_modifications,
        }

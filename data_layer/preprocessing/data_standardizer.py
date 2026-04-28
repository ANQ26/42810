from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd


@dataclass
class StandardizationReport:
    columns_standardized: List[str] = field(default_factory=list)
    units_converted: Dict[str, Tuple[str, str]] = field(default_factory=dict)
    codes_mapped: Dict[str, int] = field(default_factory=dict)
    categorical_encoded: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


class UnitConverter:
    
    CONVERSION_FACTORS = {
        ("mg/dL", "mmol/L", "glucose"): 0.0555,
        ("mmol/L", "mg/dL", "glucose"): 18.0,
        ("mg/dL", "μmol/L", "creatinine"): 88.4,
        ("μmol/L", "mg/dL", "creatinine"): 0.0113,
        ("mg/dL", "mmol/L", "urea"): 0.357,
        ("mmol/L", "mg/dL", "urea"): 2.8,
        ("mg/dL", "mmol/L", "calcium"): 0.25,
        ("mmol/L", "mg/dL", "calcium"): 4.0,
        ("mg/dL", "mmol/L", "magnesium"): 0.411,
        ("mmol/L", "mg/dL", "magnesium"): 2.43,
        ("mg/dL", "mmol/L", "phosphorus"): 0.323,
        ("mmol/L", "mg/dL", "phosphorus"): 3.1,
        ("mg/dL", "μmol/L", "bilirubin"): 17.1,
        ("μmol/L", "mg/dL", "bilirubin"): 0.0585,
        ("°F", "°C"): lambda x: (x - 32) * 5/9,
        ("°C", "°F"): lambda x: (x * 9/5) + 32,
        ("kg", "lb"): 2.20462,
        ("lb", "kg"): 0.453592,
        ("cm", "in"): 0.393701,
        ("in", "cm"): 2.54,
        ("m", "ft"): 3.28084,
        ("ft", "m"): 0.3048,
    }
    
    def __init__(self, target_system: str = "SI"):
        self.target_system = target_system
        self._conversion_history: Dict[str, Tuple[str, str]] = {}
    
    def convert(
        self,
        value: Union[float, np.ndarray, pd.Series],
        from_unit: str,
        to_unit: str,
        analyte: Optional[str] = None,
    ) -> Union[float, np.ndarray, pd.Series]:
        if analyte:
            key = (from_unit, to_unit, analyte.lower())
            if key in self.CONVERSION_FACTORS:
                factor = self.CONVERSION_FACTORS[key]
                if callable(factor):
                    return factor(value)
                return value * factor
        
        key = (from_unit, to_unit)
        if key in self.CONVERSION_FACTORS:
            factor = self.CONVERSION_FACTORS[key]
            if callable(factor):
                return factor(value)
            return value * factor
        
        return value
    
    def convert_column(
        self,
        df: pd.DataFrame,
        column_name: str,
        from_unit: str,
        to_unit: str,
        analyte: Optional[str] = None,
        inplace: bool = False,
    ) -> pd.DataFrame:
        if column_name not in df.columns:
            raise ValueError(f"Column {column_name} not found in DataFrame")
        
        if not inplace:
            df = df.copy()
        
        df[column_name] = self.convert(
            df[column_name],
            from_unit,
            to_unit,
            analyte
        )
        
        self._conversion_history[column_name] = (from_unit, to_unit)
        
        return df
    
    def get_conversion_history(self) -> Dict[str, Tuple[str, str]]:
        return self._conversion_history.copy()


class CodeMapper:
    
    ICD10_CATEGORIES = {
        "A00-B99": "Certain infectious and parasitic diseases",
        "C00-D49": "Neoplasms",
        "D50-D89": "Diseases of the blood and blood-forming organs",
        "E00-E89": "Endocrine, nutritional and metabolic diseases",
        "F01-F99": "Mental, behavioural and neurodevelopmental disorders",
        "G00-G99": "Diseases of the nervous system",
        "H00-H59": "Diseases of the eye and adnexa",
        "H60-H95": "Diseases of the ear and mastoid process",
        "I00-I99": "Diseases of the circulatory system",
        "J00-J99": "Diseases of the respiratory system",
        "K00-K95": "Diseases of the digestive system",
        "L00-L99": "Diseases of the skin and subcutaneous tissue",
        "M00-M99": "Diseases of the musculoskeletal system",
        "N00-N99": "Diseases of the genitourinary system",
        "O00-O9A": "Pregnancy, childbirth and the puerperium",
        "P00-P96": "Certain conditions originating in the perinatal period",
        "Q00-Q99": "Congenital malformations",
        "R00-R99": "Symptoms, signs and abnormal clinical findings",
        "S00-T88": "Injury, poisoning and certain other consequences",
        "V00-Y99": "External causes of morbidity",
        "Z00-Z99": "Factors influencing health status",
    }
    
    LOINC_COMMON = {
        "718-7": "Hemoglobin [Mass/volume] in Blood",
        "787-2": "Erythrocytes [#/volume] in Blood",
        "789-8": "Erythrocyte mean corpuscular hemoglobin",
        "790-6": "Erythrocyte mean corpuscular volume",
        "2345-7": "Glucose [Mass/volume] in Blood",
        "3094-0": "Urea nitrogen [Mass/volume] in Serum",
        "2160-0": "Creatinine [Mass/volume] in Serum",
        "1751-7": "Albumin [Mass/volume] in Serum",
        "1742-6": "Alanine aminotransferase [Activity/volume] in Serum",
        "1920-8": "Aspartate aminotransferase [Activity/volume] in Serum",
        "6768-6": "Alkaline phosphatase [Activity/volume] in Serum",
        "30522-7": "Sodium [Moles/volume] in Serum",
        "2823-3": "Potassium [Moles/volume] in Serum",
        "2069-3": "Chloride [Moles/volume] in Serum",
        "17861-6": "Calcium [Mass/volume] in Serum",
        "711-2": "Leukocytes [#/volume] in Blood",
        "777-3": "Platelets [#/volume] in Blood",
    }
    
    def __init__(self):
        self._code_mappings: Dict[str, Dict[str, str]] = {}
    
    def categorize_icd10(self, icd10_code: str) -> Optional[str]:
        icd10_code = icd10_code.upper().strip()
        
        for range_code, category in self.ICD10_CATEGORIES.items():
            start, end = range_code.split("-")
            
            code_prefix = icd10_code[:3] if len(icd10_code) >= 3 else icd10_code
            
            if self._code_in_range(code_prefix, start, end):
                return category
        
        return None
    
    def map_loinc_to_name(self, loinc_code: str) -> Optional[str]:
        return self.LOINC_COMMON.get(loinc_code)
    
    def _code_in_range(self, code: str, start: str, end: str) -> bool:
        try:
            code_num = int(''.join([c for c in code if c.isdigit()]))
            start_num = int(''.join([c for c in start if c.isdigit()]))
            end_num = int(''.join([c for c in end if c.isdigit()]))
            
            code_letter = ''.join([c for c in code if c.isalpha()])
            start_letter = ''.join([c for c in start if c.isalpha()])
            end_letter = ''.join([c for c in end if c.isalpha()])
            
            if code_letter < start_letter or code_letter > end_letter:
                return False
            
            if code_letter == start_letter and code_num < start_num:
                return False
            
            if code_letter == end_letter and code_num > end_num:
                return False
            
            return True
        except Exception:
            return False


class DataStandardizer:
    
    def __init__(
        self,
        unit_converter: Optional[UnitConverter] = None,
        code_mapper: Optional[CodeMapper] = None,
        encoding_method: str = "onehot",
    ):
        self.unit_converter = unit_converter or UnitConverter()
        self.code_mapper = code_mapper or CodeMapper()
        self.encoding_method = encoding_method
        self._encoders: Dict[str, Any] = {}
        self.report = StandardizationReport()
    
    def standardize_units(
        self,
        df: pd.DataFrame,
        column_configs: Dict[str, Dict[str, str]],
    ) -> pd.DataFrame:
        result = df.copy()
        
        for col, config in column_configs.items():
            if col not in result.columns:
                continue
            
            from_unit = config.get("from_unit")
            to_unit = config.get("to_unit")
            analyte = config.get("analyte")
            
            if from_unit and to_unit:
                result = self.unit_converter.convert_column(
                    result, col, from_unit, to_unit, analyte, inplace=True
                )
                self.report.units_converted[col] = (from_unit, to_unit)
        
        return result
    
    def encode_categorical(
        self,
        df: pd.DataFrame,
        columns: List[str],
        drop_first: bool = True,
    ) -> pd.DataFrame:
        result = df.copy()
        
        for col in columns:
            if col not in result.columns:
                continue
            
            if self.encoding_method == "onehot":
                dummies = pd.get_dummies(
                    result[col],
                    prefix=col,
                    drop_first=drop_first,
                    dummy_na=False
                )
                result = pd.concat([result, dummies], axis=1)
                result = result.drop(columns=[col])
                
                self.report.categorical_encoded.append(col)
            
            elif self.encoding_method == "label":
                if col not in self._encoders:
                    from sklearn.preprocessing import LabelEncoder
                    le = LabelEncoder()
                    self._encoders[col] = le
                    result[col] = le.fit_transform(result[col].astype(str))
                else:
                    le = self._encoders[col]
                    result[col] = le.transform(result[col].astype(str))
                
                self.report.categorical_encoded.append(col)
        
        return result
    
    def categorize_diagnoses(
        self,
        df: pd.DataFrame,
        diagnosis_columns: List[str],
    ) -> pd.DataFrame:
        result = df.copy()
        
        for col in diagnosis_columns:
            if col not in result.columns:
                continue
            
            category_col = f"{col}_category"
            result[category_col] = result[col].apply(
                lambda x: self.code_mapper.categorize_icd10(str(x)) if pd.notna(x) else None
            )
            
            self.report.codes_mapped[col] = result[category_col].nunique()
        
        return result
    
    def standardize(
        self,
        df: pd.DataFrame,
        unit_configs: Optional[Dict[str, Dict[str, str]]] = None,
        categorical_columns: Optional[List[str]] = None,
        diagnosis_columns: Optional[List[str]] = None,
    ) -> Tuple[pd.DataFrame, StandardizationReport]:
        self.report = StandardizationReport()
        result = df.copy()
        
        if unit_configs:
            result = self.standardize_units(result, unit_configs)
        
        if diagnosis_columns:
            result = self.categorize_diagnoses(result, diagnosis_columns)
        
        if categorical_columns:
            result = self.encode_categorical(result, categorical_columns)
        
        self.report.columns_standardized = list(
            set(self.report.units_converted.keys()) |
            set(self.report.categorical_encoded) |
            set(self.report.codes_mapped.keys())
        )
        
        return result, self.report

import io
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

try:
    import pydicom
    from pydicom.dataset import Dataset
    PYDICOM_AVAILABLE = True
except ImportError:
    PYDICOM_AVAILABLE = False

try:
    import nibabel as nib
    NIBABEL_AVAILABLE = True
except ImportError:
    NIBABEL_AVAILABLE = False

from .base_access import BaseDataAccess, DataSourceInfo, DataSourceType, DataType, RawDataRecord


@dataclass
class ImageMetadata:
    image_id: str
    patient_id: str
    modality: str
    image_shape: Tuple[int, ...]
    pixel_spacing: Optional[Tuple[float, ...]] = None
    study_date: Optional[datetime] = None
    study_description: str = ""
    series_description: str = ""
    body_part: str = ""
    window_center: Optional[float] = None
    window_width: Optional[float] = None
    manufacturer: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MedicalImage:
    image_data: np.ndarray
    metadata: ImageMetadata
    raw_bytes: Optional[bytes] = None


class DICOMParser:
    
    def __init__(self):
        if not PYDICOM_AVAILABLE:
            raise ImportError("pydicom is required for DICOM parsing. Install with: pip install pydicom")
    
    def parse(self, dicom_data: bytes) -> Tuple[np.ndarray, ImageMetadata]:
        dataset = pydicom.dcmread(io.BytesIO(dicom_data))
        
        image_data = self._extract_pixel_data(dataset)
        
        metadata = ImageMetadata(
            image_id=getattr(dataset, 'SOPInstanceUID', 'unknown'),
            patient_id=getattr(dataset, 'PatientID', 'unknown'),
            modality=getattr(dataset, 'Modality', 'UNKNOWN'),
            image_shape=image_data.shape,
            pixel_spacing=self._get_pixel_spacing(dataset),
            study_date=self._parse_date(getattr(dataset, 'StudyDate', None)),
            study_description=getattr(dataset, 'StudyDescription', ''),
            series_description=getattr(dataset, 'SeriesDescription', ''),
            body_part=getattr(dataset, 'BodyPartExamined', ''),
            window_center=self._get_window_center(dataset),
            window_width=self._get_window_width(dataset),
            manufacturer=getattr(dataset, 'Manufacturer', ''),
            metadata=self._extract_all_metadata(dataset)
        )
        
        return image_data, metadata
    
    def _extract_pixel_data(self, dataset: Dataset) -> np.ndarray:
        pixel_array = dataset.pixel_array.astype(np.float32)
        
        if hasattr(dataset, 'RescaleSlope') and hasattr(dataset, 'RescaleIntercept'):
            slope = dataset.RescaleSlope
            intercept = dataset.RescaleIntercept
            if slope != 1:
                pixel_array = pixel_array * slope
            if intercept != 0:
                pixel_array = pixel_array + intercept
        
        return pixel_array
    
    def _get_pixel_spacing(self, dataset: Dataset) -> Optional[Tuple[float, ...]]:
        if hasattr(dataset, 'PixelSpacing'):
            return tuple(float(x) for x in dataset.PixelSpacing)
        return None
    
    def _parse_date(self, date_str: Optional[str]) -> Optional[datetime]:
        if not date_str:
            return None
        try:
            return datetime.strptime(date_str, "%Y%m%d")
        except ValueError:
            return None
    
    def _get_window_center(self, dataset: Dataset) -> Optional[float]:
        if hasattr(dataset, 'WindowCenter'):
            wc = dataset.WindowCenter
            if isinstance(wc, list):
                return float(wc[0])
            return float(wc)
        return None
    
    def _get_window_width(self, dataset: Dataset) -> Optional[float]:
        if hasattr(dataset, 'WindowWidth'):
            ww = dataset.WindowWidth
            if isinstance(ww, list):
                return float(ww[0])
            return float(ww)
        return None
    
    def _extract_all_metadata(self, dataset: Dataset) -> Dict[str, Any]:
        metadata = {}
        for elem in dataset:
            if elem.keyword and elem.value is not None:
                try:
                    value = elem.value
                    if isinstance(value, bytes):
                        continue
                    metadata[elem.keyword] = str(value)
                except Exception:
                    continue
        return metadata


class NIFTIParser:
    
    def __init__(self):
        if not NIBABEL_AVAILABLE:
            raise ImportError("nibabel is required for NIfTI parsing. Install with: pip install nibabel")
    
    def parse(self, nifti_path: Union[str, Path]) -> Tuple[np.ndarray, ImageMetadata]:
        img = nib.load(str(nifti_path))
        
        image_data = img.get_fdata().astype(np.float32)
        
        header = img.header
        affine = img.affine
        
        pixel_spacing = None
        if hasattr(header, 'get_zooms'):
            zooms = header.get_zooms()
            if len(zooms) >= 2:
                pixel_spacing = tuple(float(z) for z in zooms[:3])
        
        metadata = ImageMetadata(
            image_id=Path(nifti_path).stem,
            patient_id="unknown",
            modality="NIFTI",
            image_shape=image_data.shape,
            pixel_spacing=pixel_spacing,
            metadata={
                "affine": affine.tolist() if affine is not None else None,
                "header_info": self._extract_header_info(header)
            }
        )
        
        return image_data, metadata
    
    def _extract_header_info(self, header) -> Dict[str, Any]:
        info = {}
        try:
            for key in header:
                try:
                    value = header[key]
                    if isinstance(value, (str, int, float, list, tuple)):
                        info[key] = value
                except Exception:
                    continue
        except Exception:
            pass
        return info


class ImageAccess(BaseDataAccess):
    
    def __init__(
        self,
        source_name: str = "Medical Images",
        source_id: str = "image_main",
        data_path: Optional[Path] = None,
    ):
        self._source_info = DataSourceInfo(
            source_id=source_id,
            source_name=source_name,
            source_type=DataSourceType.IMAGE,
            data_type=DataType.IMAGE,
            description="Medical images including DICOM, NIfTI, and standard image formats"
        )
        self._data_path = data_path
        self._connected = False
        self._dicom_parser = DICOMParser() if PYDICOM_AVAILABLE else None
        self._nifti_parser = NIFTIParser() if NIBABEL_AVAILABLE else None
    
    @property
    def source_info(self) -> DataSourceInfo:
        return self._source_info
    
    def connect(self, **kwargs) -> bool:
        if self._data_path and not self._data_path.exists():
            raise FileNotFoundError(f"Image data path not found: {self._data_path}")
        self._connected = True
        return True
    
    def disconnect(self) -> bool:
        self._connected = False
        return True
    
    def fetch(self, query: Any = None, **kwargs) -> List[RawDataRecord]:
        if not self._connected:
            raise RuntimeError("Not connected to image data source")
        
        patient_id = kwargs.get("patient_id")
        modality = kwargs.get("modality")
        limit = kwargs.get("limit", 100)
        
        records = []
        
        if self._data_path:
            records = self._fetch_from_files(patient_id, modality, limit)
        
        return records
    
    def _fetch_from_files(
        self,
        patient_id: Optional[str] = None,
        modality: Optional[str] = None,
        limit: int = 100,
    ) -> List[RawDataRecord]:
        records = []
        
        patterns = ["*.dcm", "*.dicom", "*.nii", "*.nii.gz", "*.jpg", "*.jpeg", "*.png"]
        files = []
        for pattern in patterns:
            files.extend(list(self._data_path.rglob(pattern)))
        
        count = 0
        for file_path in files:
            if count >= limit:
                break
            
            try:
                with open(file_path, "rb") as f:
                    content = f.read()
                
                record = RawDataRecord(
                    record_id=file_path.stem,
                    patient_id=patient_id or "unknown",
                    source_info=self._source_info,
                    raw_content=content,
                    timestamp=datetime.fromtimestamp(file_path.stat().st_mtime)
                )
                records.append(record)
                count += 1
                
            except Exception as e:
                print(f"Error reading {file_path}: {e}")
                continue
        
        return records
    
    def validate(self, record: RawDataRecord) -> bool:
        if not record.raw_content:
            return False
        
        if isinstance(record.raw_content, bytes):
            return len(record.raw_content) > 0
        
        return False
    
    def parse_to_medical_image(
        self,
        record: RawDataRecord,
        file_format: Optional[str] = None
    ) -> MedicalImage:
        if not isinstance(record.raw_content, bytes):
            raise ValueError("Raw content must be bytes for image parsing")
        
        image_data = None
        metadata = None
        
        if file_format in ["dcm", "dicom"] or (
            self._dicom_parser and self._is_dicom(record.raw_content)
        ):
            image_data, metadata = self._dicom_parser.parse(record.raw_content)
        
        elif file_format in ["nii", "nii.gz"]:
            temp_path = Path("temp.nii.gz")
            with open(temp_path, "wb") as f:
                f.write(record.raw_content)
            try:
                image_data, metadata = self._nifti_parser.parse(temp_path)
            finally:
                temp_path.unlink()
        
        else:
            image = Image.open(io.BytesIO(record.raw_content))
            image_data = np.array(image).astype(np.float32)
            if image.mode == "RGB":
                image_data = image_data.transpose(2, 0, 1)
            
            metadata = ImageMetadata(
                image_id=record.record_id,
                patient_id=record.patient_id,
                modality="STANDARD",
                image_shape=image_data.shape
            )
        
        return MedicalImage(
            image_data=image_data,
            metadata=metadata,
            raw_bytes=record.raw_content
        )
    
    def _is_dicom(self, data: bytes) -> bool:
        try:
            if len(data) < 132:
                return False
            return data[128:132] == b"DICM"
        except Exception:
            return False
    
    def apply_windowing(
        self,
        image_data: np.ndarray,
        window_center: float,
        window_width: float
    ) -> np.ndarray:
        min_val = window_center - window_width / 2
        max_val = window_center + window_width / 2
        
        windowed = np.clip(image_data, min_val, max_val)
        windowed = (windowed - min_val) / (max_val - min_val)
        
        return windowed

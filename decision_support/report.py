from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Union
from uuid import uuid4

import numpy as np


class ReportType(Enum):
    DISCHARGE_SUMMARY = "discharge_summary"
    PROGRESS_NOTE = "progress_note"
    CONSULT_NOTE = "consult_note"
    OPERATIVE_NOTE = "operative_note"
    LAB_REPORT = "lab_report"
    IMAGING_REPORT = "imaging_report"
    PATHOLOGY_REPORT = "pathology_report"
    DISCHARGE_PRESCRIPTION = "discharge_prescription"
    FOLLOW_UP_PLAN = "follow_up_plan"


class ReportStatus(Enum):
    DRAFT = "draft"
    PENDING_REVIEW = "pending_review"
    REVIEWED = "reviewed"
    SIGNED = "signed"
    AMENDED = "amended"


@dataclass
class ReportSection:
    section_name: str
    section_title: str = ""
    content: str = ""
    structured_content: Dict[str, Any] = field(default_factory=dict)
    order: int = 0
    is_required: bool = False


@dataclass
class ClinicalReport:
    report_id: str = field(default_factory=lambda: str(uuid4()))
    report_type: ReportType = ReportType.DISCHARGE_SUMMARY
    patient_id: str = ""
    encounter_id: str = ""
    
    title: str = ""
    status: ReportStatus = ReportStatus.DRAFT
    
    author: str = ""
    author_id: str = ""
    reviewed_by: str = ""
    reviewed_date: Optional[datetime] = None
    signed_by: str = ""
    signed_date: Optional[datetime] = None
    
    sections: List[ReportSection] = field(default_factory=list)
    references: List[str] = field(default_factory=list)
    
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def add_section(
        self,
        section_name: str,
        content: str,
        order: Optional[int] = None,
        structured_content: Optional[Dict[str, Any]] = None,
    ) -> None:
        if order is None:
            order = len(self.sections)
        
        section = ReportSection(
            section_name=section_name,
            content=content,
            order=order,
            structured_content=structured_content or {},
        )
        
        self.sections.append(section)
        self.updated_at = datetime.now()
    
    def get_section(self, section_name: str) -> Optional[ReportSection]:
        for section in self.sections:
            if section.section_name == section_name:
                return section
        return None
    
    def to_text(self) -> str:
        lines = []
        
        lines.append(f"{'='*60}")
        lines.append(f"{self.title}")
        lines.append(f"{'='*60}")
        lines.append(f"Report ID: {self.report_id}")
        lines.append(f"Report Type: {self.report_type.value}")
        lines.append(f"Status: {self.status.value}")
        lines.append(f"Patient ID: {self.patient_id}")
        lines.append(f"Author: {self.author}")
        lines.append(f"Created: {self.created_at.strftime('%Y-%m-%d %H:%M')}")
        lines.append(f"{'='*60}")
        lines.append("")
        
        sorted_sections = sorted(self.sections, key=lambda x: x.order)
        for section in sorted_sections:
            lines.append(f"【{section.section_name}】")
            lines.append(f"{'-'*40}")
            lines.append(section.content)
            lines.append("")
        
        if self.references:
            lines.append(f"{'='*60}")
            lines.append("【参考文献/参考资料】")
            for i, ref in enumerate(self.references, 1):
                lines.append(f"{i}. {ref}")
        
        if self.reviewed_by:
            lines.append(f"\nReviewed by: {self.reviewed_by}")
            if self.reviewed_date:
                lines.append(f"Reviewed on: {self.reviewed_date.strftime('%Y-%m-%d %H:%M')}")
        
        if self.signed_by:
            lines.append(f"\nSigned by: {self.signed_by}")
            if self.signed_date:
                lines.append(f"Signed on: {self.signed_date.strftime('%Y-%m-%d %H:%M')}")
        
        lines.append(f"\n{'='*60}")
        lines.append("【重要声明】")
        lines.append("本报告由AI辅助生成，仅供参考。")
        lines.append("医疗决策需由专业医生根据临床情况判断。")
        lines.append(f"{'='*60}")
        
        return "\n".join(lines)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "report_id": self.report_id,
            "report_type": self.report_type.value,
            "patient_id": self.patient_id,
            "encounter_id": self.encounter_id,
            "title": self.title,
            "status": self.status.value,
            "author": self.author,
            "author_id": self.author_id,
            "sections": [
                {
                    "section_name": s.section_name,
                    "section_title": s.section_title,
                    "content": s.content,
                    "structured_content": s.structured_content,
                    "order": s.order,
                }
                for s in self.sections
            ],
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "metadata": self.metadata,
        }


@dataclass
class StructuredReport:
    report_id: str = field(default_factory=lambda: str(uuid4()))
    report_type: ReportType = ReportType.LAB_REPORT
    patient_id: str = ""
    
    patient_demographics: Dict[str, Any] = field(default_factory=dict)
    clinical_summary: Dict[str, Any] = field(default_factory=dict)
    diagnoses: List[Dict[str, Any]] = field(default_factory=list)
    medications: List[Dict[str, Any]] = field(default_factory=list)
    procedures: List[Dict[str, Any]] = field(default_factory=list)
    lab_results: List[Dict[str, Any]] = field(default_factory=list)
    imaging_findings: List[Dict[str, Any]] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
    follow_up_plan: Dict[str, Any] = field(default_factory=dict)
    
    created_at: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_clinical_report(self, title: str = "") -> ClinicalReport:
        report = ClinicalReport(
            report_type=self.report_type,
            patient_id=self.patient_id,
            title=title or f"{self.report_type.value.replace('_', ' ').title()} Report",
        )
        
        if self.patient_demographics:
            demo_content = []
            for key, value in self.patient_demographics.items():
                demo_content.append(f"{key}: {value}")
            report.add_section("患者基本信息", "\n".join(demo_content), order=1)
        
        if self.clinical_summary:
            summary_content = []
            for key, value in self.clinical_summary.items():
                summary_content.append(f"{key}: {value}")
            report.add_section("临床摘要", "\n".join(summary_content), order=2)
        
        if self.diagnoses:
            diag_content = []
            for i, diag in enumerate(self.diagnoses, 1):
                diag_str = f"{i}. {diag.get('name', 'Unknown')}"
                if diag.get("code"):
                    diag_str += f" ({diag['code']})"
                if diag.get("status"):
                    diag_str += f" - {diag['status']}"
                diag_content.append(diag_str)
            report.add_section("诊断", "\n".join(diag_content), order=3)
        
        if self.medications:
            med_content = []
            for i, med in enumerate(self.medications, 1):
                med_str = f"{i}. {med.get('name', 'Unknown')}"
                if med.get("dosage"):
                    med_str += f" - {med['dosage']}"
                if med.get("frequency"):
                    med_str += f" {med['frequency']}"
                med_content.append(med_str)
            report.add_section("用药", "\n".join(med_content), order=4)
        
        if self.lab_results:
            lab_content = []
            for i, lab in enumerate(self.lab_results, 1):
                lab_str = f"{i}. {lab.get('test_name', 'Unknown')}: {lab.get('value', '')}"
                if lab.get('unit'):
                    lab_str += f" {lab['unit']}"
                if lab.get('reference_range'):
                    lab_str += f" (参考: {lab['reference_range']})"
                if lab.get('is_abnormal'):
                    lab_str += " [异常]"
                lab_content.append(lab_str)
            report.add_section("检验结果", "\n".join(lab_content), order=5)
        
        if self.recommendations:
            rec_content = []
            for i, rec in enumerate(self.recommendations, 1):
                rec_content.append(f"{i}. {rec}")
            report.add_section("建议", "\n".join(rec_content), order=6)
        
        if self.follow_up_plan:
            fu_content = []
            for key, value in self.follow_up_plan.items():
                fu_content.append(f"{key}: {value}")
            report.add_section("随访计划", "\n".join(fu_content), order=7)
        
        return report


class ReportGenerator:
    
    def __init__(self):
        self._templates: Dict[ReportType, List[ReportSection]] = {}
        self._initialize_templates()
    
    def _initialize_templates(self) -> None:
        self._templates = {
            ReportType.DISCHARGE_SUMMARY: [
                ReportSection(section_name="入院诊断", order=1, is_required=True),
                ReportSection(section_name="入院原因", order=2, is_required=True),
                ReportSection(section_name="住院经过", order=3, is_required=True),
                ReportSection(section_name="出院诊断", order=4, is_required=True),
                ReportSection(section_name="出院用药", order=5, is_required=True),
                ReportSection(section_name="出院医嘱", order=6, is_required=True),
                ReportSection(section_name="随访计划", order=7, is_required=False),
            ],
            ReportType.PROGRESS_NOTE: [
                ReportSection(section_name="主诉", order=1, is_required=True),
                ReportSection(section_name="现病史", order=2, is_required=True),
                ReportSection(section_name="体格检查", order=3, is_required=False),
                ReportSection(section_name="辅助检查", order=4, is_required=False),
                ReportSection(section_name="初步诊断", order=5, is_required=True),
                ReportSection(section_name="诊疗计划", order=6, is_required=True),
            ],
            ReportType.LAB_REPORT: [
                ReportSection(section_name="检验项目", order=1, is_required=True),
                ReportSection(section_name="检验结果", order=2, is_required=True),
                ReportSection(section_name="参考范围", order=3, is_required=True),
                ReportSection(section_name="异常提示", order=4, is_required=False),
                ReportSection(section_name="备注", order=5, is_required=False),
            ],
            ReportType.IMAGING_REPORT: [
                ReportSection(section_name="检查部位", order=1, is_required=True),
                ReportSection(section_name="检查方法", order=2, is_required=True),
                ReportSection(section_name="影像表现", order=3, is_required=True),
                ReportSection(section_name="诊断意见", order=4, is_required=True),
                ReportSection(section_name="建议", order=5, is_required=False),
            ],
        }
    
    def create_report(
        self,
        report_type: ReportType,
        patient_id: str = "",
        title: str = "",
        author: str = "",
    ) -> ClinicalReport:
        report = ClinicalReport(
            report_type=report_type,
            patient_id=patient_id,
            title=title or self._get_default_title(report_type),
            author=author,
        )
        
        if report_type in self._templates:
            for template_section in self._templates[report_type]:
                report.add_section(
                    section_name=template_section.section_name,
                    content="",
                    order=template_section.order,
                )
        
        return report
    
    def generate_from_data(
        self,
        report_type: ReportType,
        structured_data: StructuredReport,
        title: str = "",
        author: str = "",
    ) -> ClinicalReport:
        report = structured_data.to_clinical_report(title)
        report.report_type = report_type
        report.author = author
        
        return report
    
    def generate_discharge_summary(
        self,
        patient_id: str,
        admission_diagnosis: str,
        admission_reason: str,
        hospital_stay: str,
        discharge_diagnosis: str,
        discharge_medications: List[Dict[str, Any]],
        discharge_instructions: List[str],
        follow_up_plan: Optional[Dict[str, Any]] = None,
        title: str = "",
        author: str = "",
    ) -> ClinicalReport:
        report = self.create_report(
            report_type=ReportType.DISCHARGE_SUMMARY,
            patient_id=patient_id,
            title=title or "出院小结",
            author=author,
        )
        
        for section in report.sections:
            if section.section_name == "入院诊断":
                section.content = admission_diagnosis
            elif section.section_name == "入院原因":
                section.content = admission_reason
            elif section.section_name == "住院经过":
                section.content = hospital_stay
            elif section.section_name == "出院诊断":
                section.content = discharge_diagnosis
            elif section.section_name == "出院用药":
                meds_text = []
                for i, med in enumerate(discharge_medications, 1):
                    med_str = f"{i}. {med.get('name', '')}"
                    if med.get('dosage'):
                        med_str += f" - {med['dosage']}"
                    if med.get('frequency'):
                        med_str += f" {med['frequency']}"
                    meds_text.append(med_str)
                section.content = "\n".join(meds_text)
            elif section.section_name == "出院医嘱":
                instructions_text = []
                for i, inst in enumerate(discharge_instructions, 1):
                    instructions_text.append(f"{i}. {inst}")
                section.content = "\n".join(instructions_text)
            elif section.section_name == "随访计划" and follow_up_plan:
                fu_text = []
                for key, value in follow_up_plan.items():
                    fu_text.append(f"{key}: {value}")
                section.content = "\n".join(fu_text)
        
        return report
    
    def generate_lab_report(
        self,
        patient_id: str,
        lab_results: List[Dict[str, Any]],
        test_name: str = "",
        title: str = "",
        author: str = "",
    ) -> ClinicalReport:
        report = self.create_report(
            report_type=ReportType.LAB_REPORT,
            patient_id=patient_id,
            title=title or f"{test_name}检验报告",
            author=author,
        )
        
        test_names = list(set([r.get('test_name', '') for r in lab_results if r.get('test_name')]))
        
        for section in report.sections:
            if section.section_name == "检验项目":
                section.content = test_name or ", ".join(test_names)
            elif section.section_name == "检验结果":
                results_text = []
                for i, result in enumerate(lab_results, 1):
                    result_str = f"{i}. {result.get('test_name', 'Unknown')}: {result.get('value', '')}"
                    if result.get('unit'):
                        result_str += f" {result['unit']}"
                    results_text.append(result_str)
                section.content = "\n".join(results_text)
            elif section.section_name == "参考范围":
                refs_text = []
                for i, result in enumerate(lab_results, 1):
                    if result.get('reference_range'):
                        refs_text.append(f"{i}. {result.get('test_name', 'Unknown')}: {result['reference_range']}")
                section.content = "\n".join(refs_text) if refs_text else "无参考范围"
            elif section.section_name == "异常提示":
                abnormal_text = []
                for result in lab_results:
                    if result.get('is_abnormal', False):
                        abnormal_str = f"{result.get('test_name', 'Unknown')}: {result.get('value', '')}"
                        if result.get('reference_range'):
                            abnormal_str += f" (参考: {result['reference_range']})"
                        abnormal_text.append(abnormal_str)
                section.content = "\n".join(abnormal_text) if abnormal_text else "无异常"
        
        return report
    
    def _get_default_title(self, report_type: ReportType) -> str:
        title_mapping = {
            ReportType.DISCHARGE_SUMMARY: "出院小结",
            ReportType.PROGRESS_NOTE: "病程记录",
            ReportType.CONSULT_NOTE: "会诊记录",
            ReportType.OPERATIVE_NOTE: "手术记录",
            ReportType.LAB_REPORT: "检验报告",
            ReportType.IMAGING_REPORT: "影像报告",
            ReportType.PATHOLOGY_REPORT: "病理报告",
            ReportType.DISCHARGE_PRESCRIPTION: "出院处方",
            ReportType.FOLLOW_UP_PLAN: "随访计划",
        }
        return title_mapping.get(report_type, "医疗报告")
    
    def validate_report(self, report: ClinicalReport) -> Tuple[bool, List[str]]:
        errors = []
        
        if not report.patient_id:
            errors.append("缺少患者ID")
        
        if not report.title:
            errors.append("缺少报告标题")
        
        if report_type := report.report_type:
            if report_type in self._templates:
                for template_section in self._templates[report_type]:
                    if template_section.is_required:
                        found = False
                        for actual_section in report.sections:
                            if actual_section.section_name == template_section.section_name:
                                found = True
                                if not actual_section.content.strip():
                                    errors.append(f"必填章节 '{template_section.section_name}' 内容为空")
                                break
                        if not found:
                            errors.append(f"缺少必填章节: {template_section.section_name}")
        
        return len(errors) == 0, errors

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union
from uuid import uuid4

import numpy as np


class IntentType(Enum):
    SYMPTOM_DESCRIPTION = "symptom_description"
    DIAGNOSIS_QUERY = "diagnosis_query"
    TREATMENT_QUERY = "treatment_query"
    MEDICATION_QUERY = "medication_query"
    APPOINTMENT_BOOKING = "appointment_booking"
    MEDICAL_RECORD_QUERY = "medical_record_query"
    LAB_RESULT_QUERY = "lab_result_query"
    HEALTH_ADVICE = "health_advice"
    EMERGENCY = "emergency"
    GREETING = "greeting"
    CLARIFICATION = "clarification"
    UNKNOWN = "unknown"


class EntityType(Enum):
    SYMPTOM = "symptom"
    DISEASE = "disease"
    DRUG = "drug"
    LAB_TEST = "lab_test"
    BODY_PART = "body_part"
    TIME = "time"
    DATE = "date"
    DURATION = "duration"
    SEVERITY = "severity"
    MEDICAL_PROCEDURE = "medical_procedure"
    SPECIALTY = "specialty"


@dataclass
class Entity:
    entity_type: EntityType
    entity_value: str
    start_index: Optional[int] = None
    end_index: Optional[int] = None
    confidence: float = 1.0
    normalized_value: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class IntentResult:
    intent_type: IntentType
    confidence: float
    entities: List[Entity] = field(default_factory=list)
    intent_scores: Dict[str, float] = field(default_factory=dict)
    raw_text: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ConversationTurn:
    turn_id: str = field(default_factory=lambda: str(uuid4()))
    timestamp: datetime = field(default_factory=datetime.now)
    user_input: str = ""
    system_response: str = ""
    intent_result: Optional[IntentResult] = None
    entities: List[Entity] = field(default_factory=list)
    context_updates: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0


@dataclass
class ConversationContext:
    conversation_id: str = field(default_factory=lambda: str(uuid4()))
    patient_id: str = ""
    user_id: str = ""
    start_time: datetime = field(default_factory=datetime.now)
    end_time: Optional[datetime] = None
    turns: List[ConversationTurn] = field(default_factory=list)
    accumulated_entities: Dict[EntityType, List[Entity]] = field(default_factory=dict)
    current_intent: Optional[IntentType] = None
    pending_clarifications: List[str] = field(default_factory=list)
    state: str = "active"
    metadata: Dict[str, Any] = field(default_factory=dict)


class IntentClassifier:
    
    def __init__(self):
        self._intent_patterns: Dict[IntentType, List[str]] = {}
        self._entity_extractors: Dict[EntityType, Any] = {}
        self._initialize_patterns()
        
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.linear_model import LogisticRegression
            self._tfidf = TfidfVectorizer(
                ngram_range=(1, 3),
                max_features=5000,
            )
            self._classifier = LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=42,
            )
            self._is_trained = False
        except ImportError:
            self._tfidf = None
            self._classifier = None
            self._is_trained = False
    
    def _initialize_patterns(self) -> None:
        self._intent_patterns = {
            IntentType.SYMPTOM_DESCRIPTION: [
                "我感觉", "我有", "我感到", "我的", "我最近",
                "I feel", "I have", "I am experiencing", "my",
                "疼痛", "痛", "不舒服", "难受", "头晕", "头疼",
                "pain", "ache", "sore", "hurt", "headache", "dizzy",
            ],
            IntentType.DIAGNOSIS_QUERY: [
                "我是不是得了", "我可能有", "这是什么病", "可能是什么",
                "what could this be", "what disease", "do I have",
                "诊断", "确诊", "是什么", "什么情况",
            ],
            IntentType.TREATMENT_QUERY: [
                "怎么治疗", "如何治疗", "治疗方法", "该怎么办",
                "how to treat", "treatment", "what should I do",
                "怎么治", "吃什么药", "用什么药",
            ],
            IntentType.MEDICATION_QUERY: [
                "这个药", "用药", "吃药", "药物",
                "medication", "drug", "medicine", "pill",
                "副作用", "用法", "剂量", "吃多少",
            ],
            IntentType.APPOINTMENT_BOOKING: [
                "预约", "挂号", "看医生", "看病",
                "appointment", "book", "schedule", "see doctor",
                "什么时候", "哪个医生", "专家号",
            ],
            IntentType.MEDICAL_RECORD_QUERY: [
                "我的病历", "看病记录", "历史记录",
                "medical record", "history", "past records",
                "之前的", "以前的", "检查结果",
            ],
            IntentType.LAB_RESULT_QUERY: [
                "检验报告", "检查结果", "化验单", "验血",
                "lab result", "test result", "blood work",
                "指标", "数值", "报告出来了",
            ],
            IntentType.HEALTH_ADVICE: [
                "建议", "意见", "应该注意", "怎么调理",
                "advice", "suggest", "recommend", "tips",
                "怎么保养", "注意什么", "日常",
            ],
            IntentType.EMERGENCY: [
                "紧急", "急救", "救命", "严重",
                "emergency", "urgent", "severe", "critical",
                "呼吸困难", "胸痛", "晕倒", "休克",
            ],
            IntentType.GREETING: [
                "你好", "您好", "hi", "hello", "hey",
                "早上好", "晚上好", "下午好",
                "good morning", "good evening", "good afternoon",
            ],
        }
    
    def classify(self, text: str) -> IntentResult:
        text_lower = text.lower()
        
        intent_scores: Dict[str, float] = {}
        
        for intent_type, patterns in self._intent_patterns.items():
            score = 0.0
            matches = 0
            
            for pattern in patterns:
                if pattern.lower() in text_lower:
                    matches += 1
                    score += 0.1
            
            if matches > 0:
                score = min(1.0, score + matches * 0.05)
            
            intent_scores[intent_type.value] = score
        
        if self._classifier and self._is_trained and self._tfidf:
            try:
                text_vec = self._tfidf.transform([text])
                ml_scores = self._classifier.predict_proba(text_vec)[0]
                
                for idx, class_label in enumerate(self._classifier.classes_):
                    if isinstance(class_label, IntentType):
                        class_key = class_label.value
                    else:
                        class_key = str(class_label)
                    
                    if class_key in intent_scores:
                        intent_scores[class_key] = intent_scores[class_key] * 0.5 + ml_scores[idx] * 0.5
                    else:
                        intent_scores[class_key] = ml_scores[idx]
            except Exception:
                pass
        
        if intent_scores:
            best_intent = max(intent_scores.items(), key=lambda x: x[1])
            best_intent_type = IntentType(best_intent[0])
            best_score = best_intent[1]
        else:
            best_intent_type = IntentType.UNKNOWN
            best_score = 0.0
        
        if best_score < 0.1:
            best_intent_type = IntentType.UNKNOWN
        
        entities = self._extract_entities(text)
        
        return IntentResult(
            intent_type=best_intent_type,
            confidence=best_score,
            entities=entities,
            intent_scores=intent_scores,
            raw_text=text,
        )
    
    def _extract_entities(self, text: str) -> List[Entity]:
        entities = []
        
        symptom_keywords = [
            "疼痛", "痛", "疼", "头晕", "头疼", "头痛",
            "恶心", "呕吐", "腹泻", "便秘", "发热", "发烧",
            "咳嗽", "气喘", "呼吸困难", "胸闷", "胸痛",
            "乏力", "疲劳", "失眠", "嗜睡", "麻木",
            "pain", "ache", "sore", "headache", "dizzy",
            "nausea", "vomit", "fever", "cough", "fatigue",
        ]
        
        for keyword in symptom_keywords:
            if keyword in text:
                start_idx = text.find(keyword)
                entities.append(Entity(
                    entity_type=EntityType.SYMPTOM,
                    entity_value=keyword,
                    start_index=start_idx,
                    end_index=start_idx + len(keyword),
                    confidence=0.9,
                ))
        
        severity_keywords = [
            ("轻微", "mild"), ("轻度", "mild"),
            ("中等", "moderate"), ("中度", "moderate"),
            ("严重", "severe"), ("剧烈", "severe"), ("重度", "severe"),
            ("very", "severe"), ("bad", "severe"), ("terrible", "severe"),
        ]
        
        for keyword, severity in severity_keywords:
            if keyword in text:
                start_idx = text.find(keyword)
                entities.append(Entity(
                    entity_type=EntityType.SEVERITY,
                    entity_value=severity,
                    start_index=start_idx,
                    end_index=start_idx + len(keyword),
                    confidence=0.85,
                    normalized_value=severity,
                ))
        
        duration_patterns = [
            (r"\d+\s*天", "days"),
            (r"\d+\s*小时", "hours"),
            (r"\d+\s*分钟", "minutes"),
            (r"\d+\s*周", "weeks"),
            (r"\d+\s*月", "months"),
            (r"\d+\s*年", "years"),
        ]
        
        import re
        for pattern, unit in duration_patterns:
            matches = re.finditer(pattern, text)
            for match in matches:
                entities.append(Entity(
                    entity_type=EntityType.DURATION,
                    entity_value=match.group(),
                    start_index=match.start(),
                    end_index=match.end(),
                    confidence=0.9,
                    normalized_value=unit,
                ))
        
        return entities
    
    def train(
        self,
        texts: List[str],
        intents: List[IntentType],
    ) -> Dict[str, Any]:
        if not self._tfidf or not self._classifier:
            raise ImportError("scikit-learn is required for training")
        
        X = self._tfidf.fit_transform(texts)
        
        intent_labels = [i.value for i in intents]
        
        self._classifier.fit(X, intent_labels)
        self._is_trained = True
        
        return {
            "n_samples": len(texts),
            "n_classes": len(set(intent_labels)),
            "status": "trained",
        }


class Chatbot:
    
    def __init__(
        self,
        intent_classifier: Optional[IntentClassifier] = None,
        conversation_manager: Optional["ConversationManager"] = None,
    ):
        self.intent_classifier = intent_classifier or IntentClassifier()
        self.conversation_manager = conversation_manager or ConversationManager()
        
        self._response_templates: Dict[IntentType, List[str]] = {}
        self._initialize_templates()
    
    def _initialize_templates(self) -> None:
        self._response_templates = {
            IntentType.GREETING: [
                "您好！我是您的AI医疗助手。请问有什么可以帮助您的？",
                "您好！很高兴为您服务。您有什么健康相关的问题吗？",
                "你好！我是AI医疗助手。请问您有什么症状或问题需要咨询？",
            ],
            IntentType.SYMPTOM_DESCRIPTION: [
                "我理解您的症状。为了更准确地帮助您，请问症状持续了多久？是否有其他伴随症状？",
                "感谢您描述症状。这些症状什么时候开始的？您最近有做过什么检查吗？",
                "我注意到您描述的症状。请问症状的严重程度如何？是否有加重或缓解的情况？",
            ],
            IntentType.DIAGNOSIS_QUERY: [
                "根据您描述的情况，我建议您进一步咨询专业医生。AI可以提供一些参考，但不能替代专业诊断。",
                "我理解您对健康的担忧。请记住，AI的建议仅供参考，您应该寻求专业医生的诊断。",
                "我可以帮您分析症状模式，但准确的诊断需要专业医生的评估。您想了解可能的相关疾病吗？",
            ],
            IntentType.TREATMENT_QUERY: [
                "关于治疗方案，我建议您咨询专业医生。AI可以提供一般信息，但具体治疗方案需要医生根据您的情况制定。",
                "治疗方案因人而异。我可以帮您了解一般的治疗原则，但请务必咨询医生获取个性化建议。",
            ],
            IntentType.MEDICATION_QUERY: [
                "关于用药问题，我建议您咨询医生或药师。用药需要考虑很多因素，包括您的整体健康状况和其他用药情况。",
                "药物使用需要谨慎。我可以提供一些一般性信息，但请务必遵循医生或药师的具体指导。",
            ],
            IntentType.EMERGENCY: [
                "⚠️ 您描述的情况可能需要紧急医疗关注！请立即联系急救服务或前往最近的急诊室。",
                "🚨 这可能是紧急情况！请不要等待，立即寻求专业医疗帮助。",
            ],
            IntentType.APPOINTMENT_BOOKING: [
                "我可以帮您预约。请问您想预约哪个科室？什么时间比较方便？",
                "预约需要一些信息。请问您偏好的医生或科室是什么？希望预约什么时候？",
            ],
            IntentType.HEALTH_ADVICE: [
                "保持健康需要综合管理：均衡饮食、规律运动、充足睡眠、定期体检。您想了解哪个方面的具体建议？",
                "健康生活方式包括：合理膳食、适量运动、戒烟限酒、心理平衡。您有特定的关注点吗？",
            ],
            IntentType.UNKNOWN: [
                "抱歉，我不太理解您的问题。能否请您更详细地描述一下？",
                "我需要更多信息才能帮助您。请问您能更详细地描述您的症状或问题吗？",
                "抱歉，我可能无法完全理解您的问题。您能换一种方式描述吗？",
            ],
        }
    
    def process_message(
        self,
        user_input: str,
        conversation_id: Optional[str] = None,
        patient_id: str = "",
    ) -> ConversationTurn:
        if conversation_id:
            context = self.conversation_manager.get_conversation(conversation_id)
        else:
            context = self.conversation_manager.start_conversation(patient_id=patient_id)
            conversation_id = context.conversation_id
        
        intent_result = self.intent_classifier.classify(user_input)
        
        response = self._generate_response(intent_result, context)
        
        turn = ConversationTurn(
            user_input=user_input,
            system_response=response,
            intent_result=intent_result,
            entities=intent_result.entities,
            confidence=intent_result.confidence,
        )
        
        self.conversation_manager.add_turn(conversation_id, turn)
        
        return turn
    
    def _generate_response(
        self,
        intent_result: IntentResult,
        context: ConversationContext,
    ) -> str:
        intent_type = intent_result.intent_type
        confidence = intent_result.confidence
        
        if intent_type in self._response_templates:
            templates = self._response_templates[intent_type]
            
            if confidence < 0.3:
                templates = self._response_templates.get(IntentType.UNKNOWN, templates)
            
            import random
            response = random.choice(templates)
            
            symptoms = [e for e in intent_result.entities if e.entity_type == EntityType.SYMPTOM]
            if symptoms and intent_type == IntentType.SYMPTOM_DESCRIPTION:
                symptom_names = ", ".join([e.entity_value for e in symptoms])
                response = f"您提到的症状包括：{symptom_names}。{response}"
            
            return response
        
        return "抱歉，我需要更多信息来帮助您。能否请您详细描述一下？"
    
    def get_conversation_history(
        self,
        conversation_id: str,
    ) -> List[ConversationTurn]:
        return self.conversation_manager.get_turns(conversation_id)


class ConversationManager:
    
    def __init__(self):
        self._conversations: Dict[str, ConversationContext] = {}
        self._max_turns: int = 50
    
    def start_conversation(
        self,
        patient_id: str = "",
        user_id: str = "",
    ) -> ConversationContext:
        context = ConversationContext(
            patient_id=patient_id,
            user_id=user_id,
            state="active",
        )
        
        self._conversations[context.conversation_id] = context
        
        return context
    
    def get_conversation(self, conversation_id: str) -> Optional[ConversationContext]:
        return self._conversations.get(conversation_id)
    
    def add_turn(
        self,
        conversation_id: str,
        turn: ConversationTurn,
    ) -> bool:
        if conversation_id not in self._conversations:
            return False
        
        context = self._conversations[conversation_id]
        
        context.turns.append(turn)
        
        for entity in turn.entities:
            if entity.entity_type not in context.accumulated_entities:
                context.accumulated_entities[entity.entity_type] = []
            context.accumulated_entities[entity.entity_type].append(entity)
        
        if turn.intent_result:
            context.current_intent = turn.intent_result.intent_type
        
        if len(context.turns) > self._max_turns:
            context.turns = context.turns[-self._max_turns:]
        
        return True
    
    def get_turns(
        self,
        conversation_id: str,
        n: Optional[int] = None,
    ) -> List[ConversationTurn]:
        if conversation_id not in self._conversations:
            return []
        
        turns = self._conversations[conversation_id].turns
        
        if n:
            return turns[-n:]
        
        return turns
    
    def get_accumulated_entities(
        self,
        conversation_id: str,
    ) -> Dict[EntityType, List[Entity]]:
        if conversation_id not in self._conversations:
            return {}
        
        return self._conversations[conversation_id].accumulated_entities.copy()
    
    def end_conversation(self, conversation_id: str) -> bool:
        if conversation_id not in self._conversations:
            return False
        
        context = self._conversations[conversation_id]
        context.end_time = datetime.now()
        context.state = "ended"
        
        return True
    
    def get_active_conversations(self) -> List[ConversationContext]:
        return [
            ctx for ctx in self._conversations.values()
            if ctx.state == "active"
        ]


class MedicalQA:
    
    def __init__(self):
        self._knowledge_base: Dict[str, Dict[str, Any]] = {}
        self._initialize_knowledge_base()
    
    def _initialize_knowledge_base(self) -> None:
        self._knowledge_base = {
            "hypertension": {
                "description": "高血压是指血液在血管中流动时对血管壁产生的压力持续高于正常值。",
                "symptoms": ["头痛", "头晕", "鼻出血", "视力模糊", "胸闷", "通常无症状"],
                "risk_factors": ["家族史", "肥胖", "高盐饮食", "缺乏运动", "吸烟", "过量饮酒", "压力", "年龄增长"],
                "treatment": ["生活方式改变", "降压药物", "定期监测", "体重管理", "减少钠盐摄入"],
                "complications": ["心脏病", "中风", "肾病", "视力问题", "血管损伤"],
            },
            "diabetes": {
                "description": "糖尿病是一组以高血糖为特征的代谢性疾病，由于胰岛素分泌缺陷或其生物作用受损引起。",
                "symptoms": ["多尿", "多饮", "多食", "体重减轻", "疲劳", "视力模糊", "伤口愈合缓慢"],
                "risk_factors": ["家族史", "肥胖", "久坐生活方式", "年龄", "妊娠糖尿病史", "多囊卵巢综合征"],
                "treatment": ["血糖监测", "饮食控制", "运动", "口服降糖药", "胰岛素治疗", "定期体检"],
                "complications": ["心血管疾病", "肾病", "神经损伤", "眼部问题", "足部问题", "皮肤问题"],
            },
            "common_cold": {
                "description": "普通感冒是一种常见的急性上呼吸道病毒性感染性疾病。",
                "symptoms": ["流鼻涕", "鼻塞", "咽痛", "咳嗽", "头痛", "轻度发热", "乏力"],
                "risk_factors": ["接触病毒", "免疫力低下", "季节变化", "拥挤环境", "压力"],
                "treatment": ["休息", "充足饮水", "对症治疗", "退烧药", "止咳药", "鼻腔盐水冲洗"],
                "complications": ["鼻窦炎", "中耳炎", "支气管炎", "肺炎（罕见）"],
            },
            "headache": {
                "description": "头痛是指头部或颈部任何区域的疼痛，可能是原发性或继发性的。",
                "symptoms": ["头部疼痛", "压力感", "搏动性疼痛", "恶心", "对光敏感", "对声音敏感"],
                "risk_factors": ["压力", "睡眠不足", "脱水", "某些食物", "激素变化", "眼睛疲劳"],
                "treatment": ["休息", "止痛药", "放松技巧", "避免触发因素", "规律作息", "充足饮水"],
                "complications": ["慢性头痛", "生活质量下降", "药物过度使用性头痛"],
            },
            "back_pain": {
                "description": "背痛是指背部任何区域的疼痛，常见于下背部。",
                "symptoms": ["背部疼痛", "僵硬", "活动受限", "放射痛", "肌肉痉挛"],
                "risk_factors": ["年龄", "缺乏运动", "肥胖", "坐姿不良", "重体力劳动", "压力"],
                "treatment": ["休息", "热敷/冷敷", "止痛药", "物理治疗", "锻炼核心肌群", "改善姿势"],
                "complications": ["慢性疼痛", "活动受限", "生活质量下降", "神经损伤"],
            },
        }
    
    def query(self, query: str) -> Dict[str, Any]:
        query_lower = query.lower()
        
        matches = []
        for condition, info in self._knowledge_base.items():
            if condition in query_lower or info["description"].lower() in query_lower:
                matches.append((condition, info))
        
        if matches:
            condition, info = matches[0]
            return {
                "condition": condition,
                "found": True,
                "description": info["description"],
                "symptoms": info["symptoms"],
                "risk_factors": info["risk_factors"],
                "treatment": info["treatment"],
                "complications": info.get("complications", []),
                "disclaimer": "此信息仅供参考，不能替代专业医疗建议。如有疑问，请咨询医生。",
            }
        
        return {
            "found": False,
            "message": "抱歉，我无法找到相关的医疗信息。建议您咨询专业医生获取准确的信息。",
            "disclaimer": "AI医疗助手的信息仅供参考，不能替代专业医疗诊断。",
        }
    
    def add_to_knowledge_base(
        self,
        condition: str,
        info: Dict[str, Any],
    ) -> bool:
        self._knowledge_base[condition.lower()] = info
        return True

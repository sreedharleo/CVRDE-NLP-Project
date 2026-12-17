from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

BucketName = Literal[
    "fetch_deliver",
    "navigate_move",
    "information_query",
    "device_control",
    "reminder_schedule",
    "communication",
    "status_monitor",
    "general_unclear",
]


class RunnerUp(BaseModel):
    bucket: str
    confidence: float


class TimingsMs(BaseModel):
    stt: float = 0.0
    classify: float = 0.0
    extract: float = 0.0
    total: float = 0.0


class FetchDeliverTemplate(BaseModel):
    item: Optional[str] = None
    variant: Optional[str] = None
    quantity: Optional[int] = 1
    source: Optional[str] = None
    destination: Optional[str] = "speaker_location"
    deadline: Optional[str] = "asap"
    distance_m: Optional[float] = None
    priority: str = "normal"


class NavigateMoveTemplate(BaseModel):
    destination: Optional[str] = None
    route_preference: Optional[str] = "shortest"
    speed: Optional[str] = "normal"
    deadline: Optional[str] = "asap"


class InformationQueryTemplate(BaseModel):
    topic: Optional[str] = None
    target: Optional[str] = None
    time_scope: Optional[str] = "current"


class DeviceControlTemplate(BaseModel):
    device: Optional[str] = None
    action: Optional[str] = None
    value: Optional[str] = None
    location: Optional[str] = "speaker_location"


class ReminderScheduleTemplate(BaseModel):
    task: Optional[str] = None
    time: Optional[str] = None
    repeat: Optional[str] = "none"


class CommunicationTemplate(BaseModel):
    recipient: Optional[str] = None
    message: Optional[str] = None
    channel: Optional[str] = "default"


class StatusMonitorTemplate(BaseModel):
    what_to_watch: Optional[str] = None
    threshold: Optional[str] = None
    action: Optional[str] = "alert"


class GeneralUnclearTemplate(BaseModel):
    raw_text: str
    best_guess_bucket: Optional[str] = None
    confidence: float = 0.0


TEMPLATE_MODELS: Dict[str, type[BaseModel]] = {
    "fetch_deliver": FetchDeliverTemplate,
    "navigate_move": NavigateMoveTemplate,
    "information_query": InformationQueryTemplate,
    "device_control": DeviceControlTemplate,
    "reminder_schedule": ReminderScheduleTemplate,
    "communication": CommunicationTemplate,
    "status_monitor": StatusMonitorTemplate,
    "general_unclear": GeneralUnclearTemplate,
}


class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=1)
    use_llm_fallback: Optional[bool] = None


class CommandResponse(BaseModel):
    raw_text: str
    wake_word: Optional[str] = None
    bucket: BucketName
    confidence: float
    runner_up: Optional[RunnerUp] = None
    priority: str = "normal"
    timestamp: str
    template: Dict[str, Any]
    missing_required: List[str] = Field(default_factory=list)
    clarification_question: Optional[str] = None
    timings_ms: TimingsMs = Field(default_factory=TimingsMs)

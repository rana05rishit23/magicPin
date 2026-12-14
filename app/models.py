from typing import Any, Dict, List, Literal, Optional, Union
from pydantic import BaseModel, Field


VALID_SCOPES = {"category", "merchant", "customer", "trigger"}


class HealthzResponse(BaseModel):
    status: str = "ok"
    uptime_seconds: int
    contexts_loaded: Dict[str, int]


class MetadataResponse(BaseModel):
    team_name: str
    team_members: List[str]
    model: str
    approach: str
    contact_email: str
    version: str
    submitted_at: str


class ContextPushRequest(BaseModel):
    scope: str
    context_id: str
    version: int
    payload: Dict[str, Any]
    delivered_at: Optional[str] = None


class ContextPushAccepted(BaseModel):
    accepted: bool = True
    ack_id: str
    stored_at: str


class ContextPushConflict(BaseModel):
    accepted: bool = False
    reason: str = "stale_version"
    current_version: int


class TickRequest(BaseModel):
    now: str
    available_triggers: List[str] = Field(default_factory=list)


class TickAction(BaseModel):
    conversation_id: str
    merchant_id: str
    customer_id: Optional[str] = None
    send_as: Literal["vera", "merchant_on_behalf"]
    trigger_id: str
    template_name: str
    template_params: List[str] = Field(default_factory=list)
    body: str
    cta: str
    suppression_key: str
    rationale: str


class TickResponse(BaseModel):
    actions: List[TickAction] = Field(default_factory=list)


class ReplyRequest(BaseModel):
    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    from_role: str = "merchant"
    message: str
    received_at: Optional[str] = None
    turn_number: int = 2


class ReplySendResponse(BaseModel):
    action: Literal["send"] = "send"
    body: str
    cta: str = "open_ended"
    rationale: str


class ReplyWaitResponse(BaseModel):
    action: Literal["wait"] = "wait"
    wait_seconds: int
    rationale: str


class ReplyEndResponse(BaseModel):
    action: Literal["end"] = "end"
    rationale: str


ReplyResponse = Union[ReplySendResponse, ReplyWaitResponse, ReplyEndResponse]


class TeardownResponse(BaseModel):
    status: str = "cleared"
    contexts_cleared: int
    conversations_cleared: int

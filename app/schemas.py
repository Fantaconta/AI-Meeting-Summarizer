from datetime import datetime
from pydantic import BaseModel, ConfigDict


class ActionItemRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    task: str
    owner: str | None
    due: str | None


class DecisionRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    text: str


class MeetingStatus(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    title: str
    status: str
    error: str | None
    attempts: int


class MeetingResult(MeetingStatus):
    transcript: str | None
    summary: str | None
    decisions: list[DecisionRead]
    action_items: list[ActionItemRead]
    created_at: datetime

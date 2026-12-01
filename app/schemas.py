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


class SectionRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    idx: int
    start_sec: float | None
    end_sec: float | None
    title: str | None
    summary: str | None


class MeetingStatus(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    title: str
    status: str
    style: str
    error: str | None
    attempts: int


class MeetingResult(MeetingStatus):
    transcript: str | None
    summary: str | None
    sections: list[SectionRead]
    decisions: list[DecisionRead]
    action_items: list[ActionItemRead]
    created_at: datetime

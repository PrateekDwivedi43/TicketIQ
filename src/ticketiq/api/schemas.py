"""Request and response models."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Track = Literal["support", "incident"]
Project = Literal["cassandra", "hadoop", "hbase", "spark"]


class TicketIn(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    track: Track = "support"
    subject: str = Field(default="", max_length=300)
    body: str = Field(min_length=1, max_length=20_000)
    project: Project | None = None


class SearchIn(TicketIn):
    k: int = Field(default=5, ge=1, le=20)


class FeedbackIn(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    task: Literal["queue", "type", "priority", "incident_priority"]
    label: str = Field(min_length=1, max_length=80)


class PredictionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True, protected_namespaces=())

    task: str
    label: str
    confidence: float | None
    model_version: str


class FeedbackOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    task: str
    label: str
    created_at: datetime


class TicketOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    track: Track
    subject: str
    body: str
    sentiment: str | None
    created_at: datetime
    predictions: list[PredictionOut]
    feedback: list[FeedbackOut]

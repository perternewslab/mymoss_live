"""Validation contract for the optional lesson assessment."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field


class Payload(BaseModel):
    model_config = ConfigDict(strict=True, str_strip_whitespace=True, extra="forbid")


Feedback = Annotated[str, Field(min_length=1, max_length=300)]


class Assessment(Payload):
    accuracy: Feedback
    clarity: Feedback
    completeness: Feedback
    advice: Feedback


class Reply(Payload):
    reply: Feedback
    assessment: Assessment | None = None

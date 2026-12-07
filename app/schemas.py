from pydantic import BaseModel, Field, field_validator
from typing import Literal

class TextInput(BaseModel):
    text: str = Field(min_length=1)

    @field_validator("text")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Text must not be empty or contain only whitespace.")
        return value


class PredictionResponse(BaseModel):
    prediction: Literal["negative", "positive"]
    positive_probability: float = Field(ge=0.0, le=1.0)
    model_id: str
    model_version: str


class HealthResponse(BaseModel):
    status: str
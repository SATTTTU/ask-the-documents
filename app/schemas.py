"""Request and response models for the public API."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="A shopper's question, in English or Hebrew.",
        examples=["How much does standard delivery cost?"],
    )

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be blank")
        return value


class Source(BaseModel):
    document: str = Field(..., description="File name of the source document.")
    passage: str = Field(..., description="Text of the retrieved chunk.")


class AskResponse(BaseModel):
    answer: str
    answerable: bool
    sources: list[Source]


class HealthResponse(BaseModel):
    status: str
    index_ready: bool
    documents: int
    chunks: int
    embedding_model: str
    llm_model: str

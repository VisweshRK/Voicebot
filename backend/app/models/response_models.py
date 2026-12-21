from typing import Any, Optional
from pydantic import BaseModel, Field


class ProductCard(BaseModel):
    product_id: str
    product_name: str
    category: Optional[str] = None
    description: Optional[str] = None
    price: Optional[float] = None
    currency: str = "INR"
    colour: Optional[str] = None
    material: Optional[str] = None
    dimensions: Optional[str] = None
    seating_capacity: Optional[int] = None
    availability: Optional[str] = None
    image_url: Optional[str] = None


class ChatResponse(BaseModel):
    session_id: str
    assistant_message: str
    products: list[ProductCard] = Field(default_factory=list)
    comparison_mode: bool = False
    intent: Optional[str] = None
    filters_applied: dict[str, Any] = Field(default_factory=dict)
    retrieval_source: str = "none"  # langflow | mock_dev | unavailable | none
    warnings: list[str] = Field(default_factory=list)
    needs_clarification: bool = False


class AudioInfo(BaseModel):
    available: bool = False
    audio_url: Optional[str] = None
    audio_base64: Optional[str] = None
    audio_format: Optional[str] = None
    backend: Optional[str] = None
    cached: Optional[bool] = None
    fallback_used: Optional[bool] = None
    error: Optional[str] = None


class VoiceResponse(ChatResponse):
    recognized_text: str = ""
    raw_text: Optional[str] = None
    normalized_text: Optional[str] = None
    detected_language: Optional[str] = None
    stt_status: str = "unknown"
    stt_engine: Optional[str] = None
    stt_fallback_used: Optional[bool] = None
    audio: AudioInfo = Field(default_factory=AudioInfo)


class SessionStateResponse(BaseModel):
    session_id: str
    preferred_category: Optional[str] = None
    max_price: Optional[float] = None
    preferred_colour: Optional[str] = None
    excluded_colours: list[str] = Field(default_factory=list)
    wall_colour: Optional[str] = None
    preferred_material: Optional[str] = None
    seating_capacity: Optional[int] = None
    bed_size: Optional[str] = None
    requires_storage: Optional[bool] = None
    dimensions: Optional[str] = None
    available_only: Optional[bool] = None
    other_preferences: dict[str, Any] = Field(default_factory=dict)
    displayed_product_ids: list[str] = Field(default_factory=list)
    current_product_id: Optional[str] = None
    previous_product_id: Optional[str] = None
    comparison_product_ids: list[str] = Field(default_factory=list)
    last_retrieved_product_ids: list[str] = Field(default_factory=list)
    pending_clarification: Optional[str] = None
    last_intent: Optional[str] = None
    language_style: str = "tanglish"
    history_length: int = 0
    history: list[dict[str, str]] = Field(default_factory=list)


class NewSessionResponse(BaseModel):
    session_id: str
    message: str = "New session created."


class ServiceStatus(BaseModel):
    configured: bool
    status: str  # ok | unconfigured | error | mock_dev
    detail: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    app_name: str
    services: dict[str, ServiceStatus] = Field(default_factory=dict)
    session_storage: str = "SQLite when configured, otherwise in-memory"

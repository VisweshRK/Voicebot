from typing import Any, Optional
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128, description="Client session identifier")
    user_message: str = Field(..., min_length=1, max_length=2000, description="Customer text message")
    language: Optional[str] = Field(default=None, description="Optional language hint (e.g. ta, en, tanglish)")
    metadata: Optional[dict[str, Any]] = Field(default=None, description="Optional conversation metadata")


class ExtractedIntent(BaseModel):
    intent: str = "search"  # search | refine | compare | availability | alternative | clarification | greeting | other
    category: Optional[str] = None
    max_price: Optional[float] = None
    colour: Optional[str] = None
    exclude_colour: Optional[str] = None
    wall_colour: Optional[str] = None
    material: Optional[str] = None
    seating_capacity: Optional[int] = None
    bed_size: Optional[str] = None
    requires_storage: Optional[bool] = None
    dimensions: Optional[str] = None
    available_only: Optional[bool] = None
    wants_cheaper: bool = False
    wants_alternative: bool = False
    wants_comparison: bool = False
    topic_changed: bool = False
    refers_to_previous: bool = False
    language_style: str = "tanglish"  # tanglish | english | tamil
    search_query: Optional[str] = None

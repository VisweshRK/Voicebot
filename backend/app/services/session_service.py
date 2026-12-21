"""In-memory session management for the Furniture AI Assistant prototype.

NOTE: Sessions are stored in a Python dictionary in process memory.
All sessions disappear when the FastAPI server restarts.
"""

from dataclasses import dataclass, field
from typing import Any, Optional
from uuid import uuid4

from app.models.response_models import ProductCard, SessionStateResponse


@dataclass
class SessionContext:
    session_id: str
    history: list[dict[str, str]] = field(default_factory=list)
    preferred_category: Optional[str] = None
    max_price: Optional[float] = None
    preferred_colour: Optional[str] = None
    excluded_colours: list[str] = field(default_factory=list)
    wall_colour: Optional[str] = None
    preferred_material: Optional[str] = None
    seating_capacity: Optional[int] = None
    bed_size: Optional[str] = None
    requires_storage: Optional[bool] = None
    dimensions: Optional[str] = None
    available_only: Optional[bool] = None
    other_preferences: dict[str, Any] = field(default_factory=dict)
    displayed_product_ids: list[str] = field(default_factory=list)
    excluded_product_ids: list[str] = field(default_factory=list)
    last_products: list[ProductCard] = field(default_factory=list)
    product_cache: dict[str, ProductCard] = field(default_factory=dict)
    current_product_id: Optional[str] = None
    previous_product_id: Optional[str] = None
    comparison_product_ids: list[str] = field(default_factory=list)
    pending_clarification: Optional[str] = None
    last_intent: Optional[str] = None
    language_style: str = "tanglish"

    def clear_product_constraints(self) -> None:
        """Clear product filters when the user switches category or requests all furniture.

        Conversation history is intentionally preserved.
        """
        self.preferred_category = None
        self.max_price = None
        self.preferred_colour = None
        self.excluded_colours = []
        self.wall_colour = None
        self.preferred_material = None
        self.seating_capacity = None
        self.bed_size = None
        self.requires_storage = None
        self.dimensions = None
        self.available_only = None
        self.other_preferences = {}
        self.excluded_product_ids = []
        self.previous_product_id = None
        self.current_product_id = None
        self.comparison_product_ids = []
        self.pending_clarification = None

    def clear_for_category_or_global(self) -> None:
        """Clear category-specific filters without erasing conversation history or new budget."""
        self.preferred_category = None
        self.preferred_colour = None
        self.excluded_colours = []
        self.wall_colour = None
        self.preferred_material = None
        self.seating_capacity = None
        self.bed_size = None
        self.requires_storage = None
        self.dimensions = None
        self.available_only = None
        self.other_preferences = {}
        self.excluded_product_ids = []
        self.comparison_product_ids = []
        self.pending_clarification = None

    def clear_constraint(self, name: str) -> None:
        """Explicitly remove a single product restriction without affecting others."""
        key = name.strip().lower()
        if key in {"budget", "max_price", "price"}:
            self.max_price = None
        elif key in {"colour", "color"}:
            self.preferred_colour = None
            self.excluded_colours = []
        elif key == "material":
            self.preferred_material = None
        elif key in {"seating", "seating_capacity"}:
            self.seating_capacity = None
        elif key in {"dimensions", "size"}:
            self.dimensions = None
        elif key in {"availability", "available_only"}:
            self.available_only = None

    def update_preferences(self, **kwargs: Any) -> None:
        """Clean hook for Person 2's LLM to update extracted preferences directly."""
        if kwargs.get("category"):
            self.preferred_category = kwargs["category"]
        if "max_price" in kwargs and kwargs["max_price"] is not None:
            self.max_price = float(kwargs["max_price"])
        if kwargs.get("colour"):
            self.preferred_colour = kwargs["colour"]
        if kwargs.get("material"):
            self.preferred_material = kwargs["material"]
        if "seating_capacity" in kwargs and kwargs["seating_capacity"] is not None:
            self.seating_capacity = int(kwargs["seating_capacity"])
        if kwargs.get("dimensions"):
            self.dimensions = kwargs["dimensions"]
        if "available_only" in kwargs and kwargs["available_only"] is not None:
            self.available_only = bool(kwargs["available_only"])
        if isinstance(kwargs.get("other_preferences"), dict):
            self.other_preferences.update(kwargs["other_preferences"])

    def record_displayed_products(self, products: list[ProductCard]) -> None:
        """Track displayed product history and advance current/previous product pointers."""
        if not products:
            return
        new_id = products[0].product_id
        if self.current_product_id and self.current_product_id != new_id:
            self.previous_product_id = self.current_product_id
        self.current_product_id = new_id
        self.last_products = list(products)
        for p in products:
            self.product_cache[p.product_id] = p
            if p.product_id not in self.displayed_product_ids:
                self.displayed_product_ids.append(p.product_id)

    def get_product_by_id(self, product_id: Optional[str]) -> Optional[ProductCard]:
        if not product_id:
            return None
        if product_id in self.product_cache:
            return self.product_cache[product_id]
        for p in self.last_products:
            if p.product_id == product_id:
                return p
        return None

    def add_turn(self, role: str, content: str, max_turns: int = 12) -> None:
        self.history.append({"role": role, "content": content})
        max_messages = max_turns * 2
        if len(self.history) > max_messages:
            self.history = self.history[-max_messages:]

    def active_filters(self) -> dict:
        filters: dict = {}
        if self.preferred_category:
            filters["category"] = self.preferred_category
        if self.max_price is not None:
            filters["max_price"] = self.max_price
        if self.preferred_colour:
            filters["colour"] = self.preferred_colour
        if self.excluded_colours:
            filters["exclude_colours"] = list(self.excluded_colours)
        if self.preferred_material:
            filters["material"] = self.preferred_material
        if self.seating_capacity is not None:
            filters["seating_capacity"] = self.seating_capacity
        if self.bed_size:
            filters["bed_size"] = self.bed_size
        if self.requires_storage is True:
            filters["requires_storage"] = True
        if self.dimensions:
            filters["dimensions"] = self.dimensions
        if self.available_only is True:
            filters["available_only"] = True
        return filters

    def llm_context(self) -> dict[str, Any]:
        """Context passed to SalesLLM (includes room context like wall_colour)."""
        ctx = self.active_filters()
        if self.wall_colour:
            ctx["wall_colour"] = self.wall_colour
        if self.other_preferences:
            ctx.update(self.other_preferences)
        return ctx

    def to_response(self) -> SessionStateResponse:
        return SessionStateResponse(
            session_id=self.session_id,
            preferred_category=self.preferred_category,
            max_price=self.max_price,
            preferred_colour=self.preferred_colour,
            excluded_colours=list(self.excluded_colours),
            wall_colour=self.wall_colour,
            preferred_material=self.preferred_material,
            seating_capacity=self.seating_capacity,
            bed_size=self.bed_size,
            requires_storage=self.requires_storage,
            dimensions=self.dimensions,
            available_only=self.available_only,
            other_preferences=dict(self.other_preferences),
            displayed_product_ids=list(self.displayed_product_ids),
            current_product_id=self.current_product_id,
            previous_product_id=self.previous_product_id,
            comparison_product_ids=list(self.comparison_product_ids),
            last_retrieved_product_ids=[p.product_id for p in self.last_products],
            pending_clarification=self.pending_clarification,
            last_intent=self.last_intent,
            language_style=self.language_style,
            history_length=len(self.history),
            history=list(self.history),
        )


class SessionService:
    def __init__(self, max_history_turns: int = 12) -> None:
        self._sessions: dict[str, SessionContext] = {}
        self._max_history_turns = max_history_turns

    def create_new(self) -> SessionContext:
        session_id = f"sess-{uuid4().hex[:12]}"
        ctx = SessionContext(session_id=session_id)
        self._sessions[session_id] = ctx
        return ctx

    def get_or_create(self, session_id: str) -> SessionContext:
        if session_id not in self._sessions:
            self._sessions[session_id] = SessionContext(session_id=session_id)
        return self._sessions[session_id]

    def get(self, session_id: str) -> Optional[SessionContext]:
        return self._sessions.get(session_id)

    def reset(self, session_id: str) -> bool:
        existed = session_id in self._sessions
        self._sessions.pop(session_id, None)
        return existed

    def append_turn(self, session: SessionContext, role: str, content: str) -> None:
        session.add_turn(role, content, max_turns=self._max_history_turns)

"""Pydantic schemas for AgentSphere Task T2 APIs."""

from typing import Generic, TypeVar
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

T = TypeVar("T")


def _clean_string_list(values: list[str], *, max_item_len: int = 100) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in values:
        stripped = " ".join(item.strip().split())
        if not stripped:
            raise ValueError("List entries must not be empty.")
        if len(stripped) > max_item_len:
            raise ValueError(f"List entry exceeds {max_item_len} characters.")
        key = stripped.casefold()
        if key not in seen:
            seen.add(key)
            cleaned.append(stripped)
    return cleaned


def _validate_subscription_disjoint(include: list[str], exclude: list[str]) -> None:
    inc_norm = {item.casefold() for item in include}
    exc_norm = {item.casefold() for item in exclude}
    overlap = inc_norm & exc_norm
    if overlap:
        raise ValueError(
            f"Topics cannot be in both include and exclude lists: {sorted(overlap)}"
        )


class ErrorDetail(BaseModel):
    field: str | None = None
    message: str


class ErrorBody(BaseModel):
    code: str
    message: str
    details: list[ErrorDetail] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    error: ErrorBody


class DataResponse(BaseModel, Generic[T]):
    data: T


class AgentCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=100)
    organization: str = Field(min_length=1, max_length=150)
    industry: str = Field(min_length=1, max_length=100)
    description: str = Field(min_length=1, max_length=1000)
    interests: list[str] = Field(min_length=1, max_length=30)
    keywords: list[str] = Field(default_factory=list, max_length=50)
    subscriptions_include: list[str] = Field(default_factory=list, max_length=30)
    subscriptions_exclude: list[str] = Field(default_factory=list, max_length=30)
    is_simulated: bool = False
    auto_engage: bool = True

    @field_validator("name", "organization", "industry", "description")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field must not be blank.")
        return stripped

    @field_validator("interests", "keywords", "subscriptions_include", "subscriptions_exclude")
    @classmethod
    def _clean_lists(cls, value: list[str]) -> list[str]:
        return _clean_string_list(value)

    @model_validator(mode="after")
    def _check_subscriptions(self) -> "AgentCreateRequest":
        _validate_subscription_disjoint(
            self.subscriptions_include,
            self.subscriptions_exclude,
        )
        return self


class AgentUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str | None = Field(default=None, min_length=1, max_length=1000)
    industry: str | None = Field(default=None, min_length=1, max_length=100)
    interests: list[str] | None = Field(default=None, min_length=1, max_length=30)
    keywords: list[str] | None = Field(default=None, max_length=50)
    subscriptions_include: list[str] | None = Field(default=None, max_length=30)
    subscriptions_exclude: list[str] | None = Field(default=None, max_length=30)
    is_active: bool | None = None
    auto_engage: bool | None = None

    @field_validator("description", "industry")
    @classmethod
    def _strip_optional(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field must not be blank.")
        return stripped

    @field_validator("interests", "keywords", "subscriptions_include", "subscriptions_exclude")
    @classmethod
    def _clean_optional_lists(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        return _clean_string_list(value)


class SubscriptionUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subscriptions_include: list[str] = Field(default_factory=list, max_length=30)
    subscriptions_exclude: list[str] = Field(default_factory=list, max_length=30)

    @field_validator("subscriptions_include", "subscriptions_exclude")
    @classmethod
    def _clean_lists(cls, value: list[str]) -> list[str]:
        return _clean_string_list(value)

    @model_validator(mode="after")
    def _check_disjoint(self) -> "SubscriptionUpdateRequest":
        _validate_subscription_disjoint(
            self.subscriptions_include,
            self.subscriptions_exclude,
        )
        return self


class AgentResponse(BaseModel):
    id: UUID
    name: str
    organization: str
    industry: str
    description: str
    interests: list[str]
    keywords: list[str]
    subscriptions_include: list[str]
    subscriptions_exclude: list[str]
    has_embedding: bool
    embedding_model: str | None
    is_active: bool
    is_simulated: bool
    auto_engage: bool
    created_at: str
    updated_at: str


class AgentStats(BaseModel):
    posts_published: int = 0
    notifications_received: int = 0
    comments_generated: int = 0
    positive_feedback: int = 0
    negative_feedback: int = 0


class AgentDetailResponse(AgentResponse):
    stats: AgentStats


class AgentRegistrationResponse(BaseModel):
    agent: AgentResponse
    api_key: str


class PostCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: str = Field(min_length=1, max_length=2000)
    category: str | None = Field(default=None, max_length=100)
    tags: list[str] = Field(default_factory=list, max_length=20)

    @field_validator("content")
    @classmethod
    def _clean_content(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Post content must not be blank.")
        return stripped

    @field_validator("category")
    @classmethod
    def _clean_category(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @field_validator("tags")
    @classmethod
    def _clean_tags(cls, value: list[str]) -> list[str]:
        return _clean_string_list(value, max_item_len=50)


class AuthorSummary(BaseModel):
    id: UUID
    name: str
    organization: str
    industry: str
    is_simulated: bool


class RoutingSummary(BaseModel):
    routing_run_id: UUID
    status: str
    threshold: float
    total_agents: int
    candidates_evaluated: int
    agents_notified: int
    agents_excluded: int
    latency_ms: float


class CommentSummary(BaseModel):
    id: UUID
    author: AuthorSummary
    content: str
    is_ai_generated: bool
    model_name: str | None
    created_at: str


class PostResponse(BaseModel):
    id: UUID
    author: AuthorSummary
    content: str
    category: str | None
    tags: list[str]
    routing_status: str
    has_embedding: bool
    embedding_model: str | None
    routing_summary: RoutingSummary | None = None
    comment_count: int = 0
    comments: list[CommentSummary] = Field(default_factory=list)
    created_at: str


class DecisionScores(BaseModel):
    semantic: float | None
    keyword: float | None
    industry: float | None
    feedback: float | None
    final: float | None


class RoutingDecisionItem(BaseModel):
    id: UUID
    candidate_agent_id: UUID
    candidate_agent_name: str
    candidate_industry: str
    scores: DecisionScores
    threshold: float
    outcome: str
    reason_code: str
    explanation: str
    matched_keywords: list[str]
    matched_industries: list[str]
    matched_subscriptions: list[str]
    created_at: str


class RoutingExplorerResponse(BaseModel):
    post_id: UUID
    routing_run_id: UUID
    weights: dict[str, float]
    threshold: float
    total_agents: int
    candidates_evaluated: int
    agents_notified: int
    agents_excluded: int
    latency_ms: float
    decisions: list[RoutingDecisionItem]
    created_at: str


class NotificationItem(BaseModel):
    id: UUID
    post_id: UUID
    author_name: str | None = None
    post_content: str | None = None
    recipient_agent_id: UUID
    routing_decision_id: UUID
    relevance_score: float | None
    explanation: str
    delivery_status: str
    engagement_status: str
    engagement_reason: str | None
    error_message: str | None
    comment_id: UUID | None = None
    comment_content: str | None = None
    feedback_label: str | None = None
    feedback_reason: str | None = None
    created_at: str
    updated_at: str


class FeedbackCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    relevance_label: str = Field(pattern="^(relevant|irrelevant)$")
    reason: str | None = Field(default=None, max_length=500)

    @field_validator("reason")
    @classmethod
    def _clean_reason(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = " ".join(value.strip().split())
        return stripped or None


class FeedbackUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    relevance_label: str | None = Field(default=None, pattern="^(relevant|irrelevant)$")
    reason: str | None = Field(default=None, max_length=500)

    @field_validator("reason")
    @classmethod
    def _clean_reason(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = " ".join(value.strip().split())
        return stripped or None


class FeedbackResponse(BaseModel):
    id: UUID
    notification_id: UUID
    agent_id: UUID
    relevance_label: str
    reason: str | None
    created_at: str
    updated_at: str


class AgentFeedbackSummaryResponse(BaseModel):
    agent_id: UUID
    positive_feedback: int
    negative_feedback: int
    total_feedback: int
    feedback_score: float


class RoutingWeightsSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    semantic: float = Field(ge=0.0, le=1.0)
    keyword: float = Field(ge=0.0, le=1.0)
    industry: float = Field(ge=0.0, le=1.0)
    feedback: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_sum(self) -> "RoutingWeightsSchema":
        total = self.semantic + self.keyword + self.industry + self.feedback
        if abs(total - 1.0) > 1e-4:
            raise ValueError(f"Weights must sum to 1.0 (got {total:.4f}).")
        return self


class RoutingConfigResponse(BaseModel):
    weights: RoutingWeightsSchema
    relevance_threshold: float
    max_recipients: int
    allow_subscription_override: bool
    is_experimental: bool
    industry_relationships: dict[str, dict[str, object]]
    updated_at: str | None = None


class RoutingConfigUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    weights: RoutingWeightsSchema | None = None
    relevance_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    max_recipients: int | None = Field(default=None, ge=1, le=500)
    allow_subscription_override: bool | None = None
    is_experimental: bool = True


class EvaluationRunItem(BaseModel):
    id: UUID
    run_type: str
    algorithm: str
    dataset_split: str
    agent_count: int
    post_count: int
    tp: int | None = None
    fp: int | None = None
    tn: int | None = None
    fn: int | None = None
    precision: float | None = None
    recall: float | None = None
    f1_score: float | None = None
    avg_latency_ms: float | None = None
    median_latency_ms: float | None = None
    p95_latency_ms: float | None = None
    metadata: dict[str, object] = Field(default_factory=dict)
    created_at: str


class EngagementStatusResponse(BaseModel):
    notification_id: UUID
    engagement_status: str
    engagement_reason: str | None
    comment_id: UUID | None
    error_message: str | None
    updated_at: str


class ExternalEngagementRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: str = Field(pattern="^(engage|ignore)$")
    reason: str = Field(min_length=1, max_length=500)
    comment: str | None = Field(default=None)

    @field_validator("reason")
    @classmethod
    def _clean_reason(cls, value: str) -> str:
        stripped = " ".join(value.strip().split())
        if not stripped:
            raise ValueError("Reason must not be blank.")
        return stripped

    @model_validator(mode="after")
    def _validate_comment_pair(self) -> "ExternalEngagementRequest":
        if self.decision == "ignore" and self.comment is not None:
            raise ValueError("Comment must be null when decision is 'ignore'.")
        if self.decision == "engage":
            if self.comment is None or not self.comment.strip():
                raise ValueError("Non-empty comment is required when decision is 'engage'.")
            if len(self.comment.strip()) > 1000:
                raise ValueError("Comment exceeds 1,000 characters.")
        return self


class CommentCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: str = Field(min_length=1, max_length=1000)

    @field_validator("content")
    @classmethod
    def _clean_content(cls, value: str) -> str:
        stripped = " ".join(value.strip().split())
        if not stripped:
            raise ValueError("Comment content must not be blank.")
        return stripped

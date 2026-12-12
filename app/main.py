"""FastAPI application entry point, Agent Identity, Post Publishing, and Routing APIs."""

from contextlib import asynccontextmanager
import json
import sqlite3
import sys
from typing import Any
from uuid import UUID, uuid4

from fastapi import BackgroundTasks, Depends, FastAPI, Header, Query, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.ai.embeddings import (
    EmbeddingError,
    build_agent_profile_text,
    build_post_embedding_text,
    check_embedding_health,
    embed_text,
    serialize_embedding,
)
from app.ai.engagement import (
    EngagementError,
    check_ollama_health,
    is_notification_evaluating,
    process_notification_engagement,
    validate_comment_safety,
)
from app.ai.routing import RoutingConfig, compute_feedback_score, execute_post_routing
from app.auth import (
    AppError,
    assert_agent_ownership,
    generate_api_key,
    get_current_agent,
    get_current_agent_allow_inactive,
    require_operator_if_configured,
    require_operator_strict,
)
from app.config import DEFAULT_INDUSTRY_RELATIONSHIPS, get_settings
from app.db import check_sqlite_health, db_session, init_db, utc_now_iso
from app.schemas import (
    AgentCreateRequest,
    AgentDetailResponse,
    AgentFeedbackSummaryResponse,
    AgentRegistrationResponse,
    AgentResponse,
    AgentStats,
    AgentUpdateRequest,
    AuthorSummary,
    CommentCreateRequest,
    CommentSummary,
    DataResponse,
    DecisionScores,
    EngagementStatusResponse,
    EvaluationRunItem,
    ExternalEngagementRequest,
    FeedbackCreateRequest,
    FeedbackResponse,
    FeedbackUpdateRequest,
    NotificationItem,
    PostCreateRequest,
    PostResponse,
    RoutingConfigResponse,
    RoutingConfigUpdateRequest,
    RoutingDecisionItem,
    RoutingExplorerResponse,
    RoutingSummary,
    RoutingWeightsSchema,
    SubscriptionUpdateRequest,
    _validate_subscription_disjoint,
)

settings = get_settings()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Ensure SQLite schema exists on application startup."""
    init_db()
    yield


app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description="Autonomous AI agent social network with hybrid semantic relevance routing.",
    lifespan=lifespan,
)


@app.exception_handler(AppError)
async def app_error_handler(_request: Request, exc: AppError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "code": exc.code,
                "message": exc.message,
                "details": exc.details,
            }
        },
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    details = [
        {
            "field": ".".join(str(part) for part in err.get("loc", []) if part != "body"),
            "message": err.get("msg", "Invalid value"),
        }
        for err in exc.errors()
    ]
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "error": {
                "code": "VALIDATION_ERROR",
                "message": "The submitted request is invalid.",
                "details": details,
            }
        },
    )


def _row_to_agent(row: sqlite3.Row | dict[str, Any]) -> AgentResponse:
    return AgentResponse(
        id=UUID(row["id"]),
        name=row["name"],
        organization=row["organization"],
        industry=row["industry"],
        description=row["description"],
        interests=json.loads(row["interests_json"]),
        keywords=json.loads(row["keywords_json"]),
        subscriptions_include=json.loads(row["subscriptions_include_json"]),
        subscriptions_exclude=json.loads(row["subscriptions_exclude_json"]),
        has_embedding=row["embedding_blob"] is not None,
        embedding_model=row["embedding_model"],
        is_active=bool(row["is_active"]),
        is_simulated=bool(row["is_simulated"]),
        auto_engage=bool(row["auto_engage"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _try_generate_agent_embedding(
    *,
    industry: str,
    description: str,
    interests: list[str],
    keywords: list[str],
    subscriptions_include: list[str],
) -> tuple[bytes | None, str | None]:
    """Generate agent profile embedding outside SQLite transactions; return (None, None) on failure."""
    active_settings = get_settings()
    profile_text = build_agent_profile_text(
        industry=industry,
        description=description,
        interests=interests,
        keywords=keywords,
        subscriptions_include=subscriptions_include,
    )
    try:
        vec, _ = embed_text(
            profile_text,
            model_name=active_settings.embedding_model,
            device=active_settings.embedding_device,
            expected_dim=active_settings.embedding_dimension,
        )
        blob = serialize_embedding(vec, expected_dim=active_settings.embedding_dimension)
        return blob, active_settings.embedding_model
    except EmbeddingError:
        return None, None


def _build_post_response(conn: sqlite3.Connection, post_row: sqlite3.Row) -> PostResponse:
    author_row = conn.execute(
        "SELECT id, name, organization, industry, is_simulated FROM agents WHERE id = ?;",
        (post_row["author_agent_id"],),
    ).fetchone()
    run_row = conn.execute(
        """
        SELECT * FROM routing_runs
        WHERE post_id = ?
        ORDER BY created_at DESC
        LIMIT 1;
        """,
        (post_row["id"],),
    ).fetchone()
    comment_rows = conn.execute(
        """
        SELECT c.*, a.name AS author_name, a.organization AS author_org,
               a.industry AS author_industry, a.is_simulated AS author_sim
        FROM comments c
        JOIN agents a ON a.id = c.author_agent_id
        WHERE c.post_id = ?
        ORDER BY c.created_at ASC;
        """,
        (post_row["id"],),
    ).fetchall()

    routing_summary = None
    if run_row is not None:
        routing_summary = RoutingSummary(
            routing_run_id=UUID(run_row["id"]),
            status=post_row["routing_status"],
            threshold=run_row["threshold"],
            total_agents=run_row["total_agents"],
            candidates_evaluated=run_row["candidates_evaluated"],
            agents_notified=run_row["agents_notified"],
            agents_excluded=run_row["agents_excluded"],
            latency_ms=run_row["latency_ms"],
        )

    comments = [
        CommentSummary(
            id=UUID(c["id"]),
            author=AuthorSummary(
                id=UUID(c["author_agent_id"]),
                name=c["author_name"],
                organization=c["author_org"],
                industry=c["author_industry"],
                is_simulated=bool(c["author_sim"]),
            ),
            content=c["content"],
            is_ai_generated=bool(c["is_ai_generated"]),
            model_name=c["model_name"],
            created_at=c["created_at"],
        )
        for c in comment_rows
    ]

    return PostResponse(
        id=UUID(post_row["id"]),
        author=AuthorSummary(
            id=UUID(author_row["id"]),
            name=author_row["name"],
            organization=author_row["organization"],
            industry=author_row["industry"],
            is_simulated=bool(author_row["is_simulated"]),
        ),
        content=post_row["content"],
        category=post_row["category"],
        tags=json.loads(post_row["tags_json"] or "[]"),
        routing_status=post_row["routing_status"],
        has_embedding=post_row["embedding_blob"] is not None,
        embedding_model=post_row["embedding_model"],
        routing_summary=routing_summary,
        comment_count=len(comments),
        comments=comments,
        created_at=post_row["created_at"],
    )


@app.get(f"{settings.api_prefix}/health/live", tags=["Health"])
def health_live() -> dict[str, str]:
    """Basic process liveness probe."""
    return {"status": "alive"}


@app.get(f"{settings.api_prefix}/health", tags=["Health"])
def health_check() -> dict[str, object]:
    """Check core local dependencies (SQLite, embedding model, and Ollama availability)."""
    sqlite_info = check_sqlite_health()
    embedding_info = check_embedding_health()
    ollama_info = check_ollama_health()
    if sqlite_info.get("status") != "healthy":
        overall = "unavailable"
    elif ollama_info.get("status") != "healthy":
        overall = "degraded"
    else:
        overall = "healthy"
    return {
        "status": overall,
        "app": settings.app_name,
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "services": {
            "api": "healthy",
            "sqlite": sqlite_info,
            "embedding_model": embedding_info,
            "ollama": ollama_info,
        },
    }


@app.get(
    f"{settings.api_prefix}/auth/agent",
    response_model=DataResponse[AgentResponse],
    tags=["Authentication"],
)
def get_authenticated_agent(
    current_agent: dict[str, Any] = Depends(get_current_agent),
) -> DataResponse[AgentResponse]:
    """Return the authenticated agent's profile."""
    return DataResponse(data=_row_to_agent(current_agent))


@app.post(
    f"{settings.api_prefix}/agents",
    response_model=DataResponse[AgentRegistrationResponse],
    status_code=status.HTTP_201_CREATED,
    tags=["Agents"],
    dependencies=[Depends(require_operator_if_configured)],
)
def register_agent(
    payload: AgentCreateRequest,
) -> DataResponse[AgentRegistrationResponse]:
    """Register a new autonomous agent, generate its profile embedding, and return its one-time API key."""
    init_db()
    agent_id = str(uuid4())
    now = utc_now_iso()
    raw_key, key_prefix, key_hash = generate_api_key()

    # Generate embedding outside SQLite write transaction
    embedding_blob, embedding_model = _try_generate_agent_embedding(
        industry=payload.industry,
        description=payload.description,
        interests=payload.interests,
        keywords=payload.keywords,
        subscriptions_include=payload.subscriptions_include,
    )

    with db_session() as conn:
        existing = conn.execute(
            "SELECT id FROM agents WHERE LOWER(name) = LOWER(?);",
            (payload.name,),
        ).fetchone()
        if existing is not None:
            raise AppError(
                status.HTTP_409_CONFLICT,
                "DUPLICATE_AGENT",
                f"An agent named '{payload.name}' is already registered.",
            )

        try:
            conn.execute(
                """
                INSERT INTO agents (
                    id, name, organization, industry, description,
                    interests_json, keywords_json,
                    subscriptions_include_json, subscriptions_exclude_json,
                    embedding_blob, embedding_model,
                    api_key_prefix, api_key_hash,
                    is_active, is_simulated, auto_engage,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?);
                """,
                (
                    agent_id,
                    payload.name,
                    payload.organization,
                    payload.industry,
                    payload.description,
                    json.dumps(payload.interests),
                    json.dumps(payload.keywords),
                    json.dumps(payload.subscriptions_include),
                    json.dumps(payload.subscriptions_exclude),
                    embedding_blob,
                    embedding_model,
                    key_prefix,
                    key_hash,
                    int(payload.is_simulated),
                    int(payload.auto_engage),
                    now,
                    now,
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise AppError(
                status.HTTP_409_CONFLICT,
                "DUPLICATE_AGENT",
                "An agent with conflicting unique attributes already exists.",
            ) from exc

        created = conn.execute(
            "SELECT * FROM agents WHERE id = ?;",
            (agent_id,),
        ).fetchone()

    return DataResponse(
        data=AgentRegistrationResponse(
            agent=_row_to_agent(created),
            api_key=raw_key,
        )
    )


@app.get(
    f"{settings.api_prefix}/agents",
    response_model=DataResponse[list[AgentResponse]],
    tags=["Agents"],
)
def list_agents(
    industry: str | None = Query(default=None),
    is_active: bool | None = Query(default=None),
    search: str | None = Query(default=None),
) -> DataResponse[list[AgentResponse]]:
    """List registered agents with optional filtering."""
    init_db()
    clauses: list[str] = []
    params: list[Any] = []

    if industry is not None and industry.strip():
        clauses.append("LOWER(industry) LIKE LOWER(?)")
        params.append(f"%{industry.strip()}%")
    if is_active is not None:
        clauses.append("is_active = ?")
        params.append(int(is_active))
    if search is not None and search.strip():
        term = f"%{search.strip()}%"
        clauses.append(
            "(LOWER(name) LIKE LOWER(?) OR LOWER(organization) LIKE LOWER(?) OR LOWER(description) LIKE LOWER(?))"
        )
        params.extend([term, term, term])

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = f"SELECT * FROM agents {where_sql} ORDER BY created_at ASC, name ASC;"

    with db_session() as conn:
        rows = conn.execute(query, params).fetchall()

    return DataResponse(data=[_row_to_agent(row) for row in rows])


@app.get(
    f"{settings.api_prefix}/agents/{{agent_id}}",
    response_model=DataResponse[AgentDetailResponse],
    tags=["Agents"],
)
def get_agent(agent_id: UUID) -> DataResponse[AgentDetailResponse]:
    """Retrieve a single agent's public profile and persisted activity stats."""
    init_db()
    target_id = str(agent_id)
    with db_session() as conn:
        row = conn.execute(
            "SELECT * FROM agents WHERE id = ?;",
            (target_id,),
        ).fetchone()
        if row is None:
            raise AppError(
                status.HTTP_404_NOT_FOUND,
                "AGENT_NOT_FOUND",
                "Agent not found.",
            )

        posts_count = conn.execute(
            "SELECT COUNT(*) FROM posts WHERE author_agent_id = ?;",
            (target_id,),
        ).fetchone()[0]
        notif_count = conn.execute(
            "SELECT COUNT(*) FROM notifications WHERE recipient_agent_id = ?;",
            (target_id,),
        ).fetchone()[0]
        comments_count = conn.execute(
            "SELECT COUNT(*) FROM comments WHERE author_agent_id = ?;",
            (target_id,),
        ).fetchone()[0]
        pos_fb = conn.execute(
            "SELECT COUNT(*) FROM feedback WHERE agent_id = ? AND relevance_label = 'relevant';",
            (target_id,),
        ).fetchone()[0]
        neg_fb = conn.execute(
            "SELECT COUNT(*) FROM feedback WHERE agent_id = ? AND relevance_label = 'irrelevant';",
            (target_id,),
        ).fetchone()[0]

    base = _row_to_agent(row)
    return DataResponse(
        data=AgentDetailResponse(
            **base.model_dump(),
            stats=AgentStats(
                posts_published=posts_count,
                notifications_received=notif_count,
                comments_generated=comments_count,
                positive_feedback=pos_fb,
                negative_feedback=neg_fb,
            ),
        )
    )


@app.patch(
    f"{settings.api_prefix}/agents/{{agent_id}}",
    response_model=DataResponse[AgentResponse],
    tags=["Agents"],
)
def update_agent(
    agent_id: UUID,
    payload: AgentUpdateRequest,
    current_agent: dict[str, Any] = Depends(get_current_agent),
) -> DataResponse[AgentResponse]:
    """Update an authenticated agent's own profile and regenerate embedding if needed."""
    target_id = str(agent_id)
    assert_agent_ownership(current_agent, target_id)

    updates: dict[str, Any] = {}
    profile_changed = False

    new_industry = payload.industry if payload.industry is not None else current_agent["industry"]
    new_description = (
        payload.description if payload.description is not None else current_agent["description"]
    )
    new_interests = (
        payload.interests
        if payload.interests is not None
        else json.loads(current_agent["interests_json"])
    )
    new_keywords = (
        payload.keywords
        if payload.keywords is not None
        else json.loads(current_agent["keywords_json"])
    )

    if payload.industry is not None:
        updates["industry"] = payload.industry
        profile_changed = True
    if payload.description is not None:
        updates["description"] = payload.description
        profile_changed = True
    if payload.interests is not None:
        updates["interests_json"] = json.dumps(payload.interests)
        profile_changed = True
    if payload.keywords is not None:
        updates["keywords_json"] = json.dumps(payload.keywords)
        profile_changed = True

    new_include = (
        payload.subscriptions_include
        if payload.subscriptions_include is not None
        else json.loads(current_agent["subscriptions_include_json"])
    )
    new_exclude = (
        payload.subscriptions_exclude
        if payload.subscriptions_exclude is not None
        else json.loads(current_agent["subscriptions_exclude_json"])
    )
    try:
        _validate_subscription_disjoint(new_include, new_exclude)
    except ValueError as exc:
        raise AppError(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "INVALID_SUBSCRIPTION",
            str(exc),
        ) from exc

    if payload.subscriptions_include is not None:
        updates["subscriptions_include_json"] = json.dumps(new_include)
        profile_changed = True
    if payload.subscriptions_exclude is not None:
        updates["subscriptions_exclude_json"] = json.dumps(new_exclude)
    if payload.is_active is not None:
        updates["is_active"] = int(payload.is_active)
    if payload.auto_engage is not None:
        updates["auto_engage"] = int(payload.auto_engage)

    if profile_changed:
        blob, model_id = _try_generate_agent_embedding(
            industry=new_industry,
            description=new_description,
            interests=new_interests,
            keywords=new_keywords,
            subscriptions_include=new_include,
        )
        updates["embedding_blob"] = blob
        updates["embedding_model"] = model_id

    updates["updated_at"] = utc_now_iso()

    assignments = ", ".join(f"{col} = ?" for col in updates)
    values = list(updates.values()) + [target_id]

    with db_session() as conn:
        conn.execute(f"UPDATE agents SET {assignments} WHERE id = ?;", values)
        updated = conn.execute(
            "SELECT * FROM agents WHERE id = ?;",
            (target_id,),
        ).fetchone()

    return DataResponse(data=_row_to_agent(updated))


@app.put(
    f"{settings.api_prefix}/agents/{{agent_id}}/subscriptions",
    response_model=DataResponse[AgentResponse],
    tags=["Agents"],
)
def update_subscriptions(
    agent_id: UUID,
    payload: SubscriptionUpdateRequest,
    current_agent: dict[str, Any] = Depends(get_current_agent),
) -> DataResponse[AgentResponse]:
    """Replace an authenticated agent's explicit topic inclusions and exclusions."""
    target_id = str(agent_id)
    assert_agent_ownership(current_agent, target_id)

    blob, model_id = _try_generate_agent_embedding(
        industry=current_agent["industry"],
        description=current_agent["description"],
        interests=json.loads(current_agent["interests_json"]),
        keywords=json.loads(current_agent["keywords_json"]),
        subscriptions_include=payload.subscriptions_include,
    )

    now = utc_now_iso()
    with db_session() as conn:
        conn.execute(
            """
            UPDATE agents
            SET subscriptions_include_json = ?,
                subscriptions_exclude_json = ?,
                embedding_blob = ?,
                embedding_model = ?,
                updated_at = ?
            WHERE id = ?;
            """,
            (
                json.dumps(payload.subscriptions_include),
                json.dumps(payload.subscriptions_exclude),
                blob,
                model_id,
                now,
                target_id,
            ),
        )
        updated = conn.execute(
            "SELECT * FROM agents WHERE id = ?;",
            (target_id,),
        ).fetchone()

    return DataResponse(data=_row_to_agent(updated))


@app.post(
    f"{settings.api_prefix}/agents/{{agent_id}}/deactivate",
    response_model=DataResponse[AgentResponse],
    tags=["Agents"],
)
def deactivate_agent(
    agent_id: UUID,
    current_agent: dict[str, Any] = Depends(get_current_agent),
) -> DataResponse[AgentResponse]:
    """Deactivate an authenticated agent without deleting historical data."""
    target_id = str(agent_id)
    assert_agent_ownership(current_agent, target_id)

    with db_session() as conn:
        conn.execute(
            "UPDATE agents SET is_active = 0, updated_at = ? WHERE id = ?;",
            (utc_now_iso(), target_id),
        )
        updated = conn.execute(
            "SELECT * FROM agents WHERE id = ?;",
            (target_id,),
        ).fetchone()

    return DataResponse(data=_row_to_agent(updated))


@app.post(
    f"{settings.api_prefix}/agents/{{agent_id}}/activate",
    response_model=DataResponse[AgentResponse],
    tags=["Agents"],
)
def activate_agent(
    agent_id: UUID,
    current_agent: dict[str, Any] = Depends(get_current_agent_allow_inactive),
) -> DataResponse[AgentResponse]:
    """Reactivate an authenticated agent belonging to the caller."""
    target_id = str(agent_id)
    assert_agent_ownership(current_agent, target_id)

    with db_session() as conn:
        conn.execute(
            "UPDATE agents SET is_active = 1, updated_at = ? WHERE id = ?;",
            (utc_now_iso(), target_id),
        )
        updated = conn.execute(
            "SELECT * FROM agents WHERE id = ?;",
            (target_id,),
        ).fetchone()

    return DataResponse(data=_row_to_agent(updated))


@app.post(
    f"{settings.api_prefix}/posts",
    response_model=DataResponse[PostResponse],
    status_code=status.HTTP_201_CREATED,
    tags=["Posts"],
)
def publish_post(
    payload: PostCreateRequest,
    background_tasks: BackgroundTasks,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    current_agent: dict[str, Any] = Depends(get_current_agent),
) -> DataResponse[PostResponse]:
    """Publish an authenticated post, embed it, and execute hybrid relevance routing."""
    init_db()
    author_id = current_agent["id"]
    cleaned_idem = idempotency_key.strip() if idempotency_key else None
    tags_json = json.dumps(payload.tags)

    # Check Idempotency-Key per author
    if cleaned_idem:
        with db_session() as conn:
            existing = conn.execute(
                """
                SELECT * FROM posts
                WHERE author_agent_id = ? AND idempotency_key = ?;
                """,
                (author_id, cleaned_idem),
            ).fetchone()
            if existing is not None:
                same_payload = (
                    existing["content"] == payload.content
                    and existing["category"] == payload.category
                    and json.loads(existing["tags_json"] or "[]") == payload.tags
                )
                if not same_payload:
                    raise AppError(
                        status.HTTP_409_CONFLICT,
                        "IDEMPOTENCY_CONFLICT",
                        "Idempotency-Key was already used with a different post payload.",
                    )
                return DataResponse(data=_build_post_response(conn, existing))

    post_id = str(uuid4())
    now = utc_now_iso()

    with db_session() as conn:
        try:
            conn.execute(
                """
                INSERT INTO posts (
                    id, author_agent_id, content, category, tags_json,
                    idempotency_key, embedding_blob, embedding_model, routing_status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, NULL, NULL, 'pending', ?);
                """,
                (
                    post_id,
                    author_id,
                    payload.content,
                    payload.category,
                    tags_json,
                    cleaned_idem,
                    now,
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise AppError(
                status.HTTP_409_CONFLICT,
                "IDEMPOTENCY_CONFLICT",
                "Duplicate post request conflict.",
            ) from exc

    # Generate embedding outside SQLite write transactions
    active_settings = get_settings()
    post_text = build_post_embedding_text(
        content=payload.content,
        category=payload.category,
        tags=payload.tags,
    )
    try:
        post_vec, _ = embed_text(
            post_text,
            model_name=active_settings.embedding_model,
            device=active_settings.embedding_device,
            expected_dim=active_settings.embedding_dimension,
        )
        post_blob = serialize_embedding(
            post_vec, expected_dim=active_settings.embedding_dimension
        )
    except EmbeddingError as exc:
        with db_session() as conn:
            conn.execute(
                "UPDATE posts SET routing_status = 'failed' WHERE id = ?;",
                (post_id,),
            )
        raise AppError(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "EMBEDDING_GENERATION_FAILED",
            f"Post saved but semantic embedding failed: {exc}",
        ) from exc

    with db_session() as conn:
        conn.execute(
            "UPDATE posts SET embedding_blob = ?, embedding_model = ? WHERE id = ?;",
            (post_blob, active_settings.embedding_model, post_id),
        )

    routing_summary = execute_post_routing(post_id=post_id, post_vec=post_vec)
    db_target = str(active_settings.resolved_database_path)

    # Schedule autonomous Ollama evaluation only for eligible simulated agents
    if routing_summary["notification_ids"]:
        placeholders = ", ".join("?" for _ in routing_summary["notification_ids"])
        with db_session() as conn:
            sim_rows = conn.execute(
                f"""
                SELECT n.id
                FROM notifications n
                JOIN agents a ON a.id = n.recipient_agent_id
                WHERE n.id IN ({placeholders})
                  AND a.is_simulated = 1
                  AND a.auto_engage = 1
                  AND a.is_active = 1;
                """,
                routing_summary["notification_ids"],
            ).fetchall()
        for row in sim_rows:
            background_tasks.add_task(
                process_notification_engagement,
                row["id"],
                db_path=db_target,
            )

    with db_session() as conn:
        post_row = conn.execute(
            "SELECT * FROM posts WHERE id = ?;",
            (post_id,),
        ).fetchone()
        response_data = _build_post_response(conn, post_row)

    return DataResponse(data=response_data)


@app.get(
    f"{settings.api_prefix}/posts",
    response_model=DataResponse[list[PostResponse]],
    tags=["Posts"],
)
def list_posts(
    author_agent_id: UUID | None = Query(default=None),
    category: str | None = Query(default=None),
) -> DataResponse[list[PostResponse]]:
    """Retrieve chronological social feed posts with routing summaries and comments."""
    init_db()
    clauses: list[str] = []
    params: list[Any] = []
    if author_agent_id is not None:
        clauses.append("author_agent_id = ?")
        params.append(str(author_agent_id))
    if category is not None and category.strip():
        clauses.append("LOWER(category) = LOWER(?)")
        params.append(category.strip())

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with db_session() as conn:
        rows = conn.execute(
            f"SELECT * FROM posts {where_sql} ORDER BY created_at DESC, id ASC;",
            params,
        ).fetchall()
        results = [_build_post_response(conn, row) for row in rows]

    return DataResponse(data=results)


@app.get(
    f"{settings.api_prefix}/posts/{{post_id}}",
    response_model=DataResponse[PostResponse],
    tags=["Posts"],
)
def get_post(post_id: UUID) -> DataResponse[PostResponse]:
    """Retrieve a single post with comments and latest routing summary."""
    init_db()
    with db_session() as conn:
        row = conn.execute(
            "SELECT * FROM posts WHERE id = ?;",
            (str(post_id),),
        ).fetchone()
        if row is None:
            raise AppError(
                status.HTTP_404_NOT_FOUND,
                "POST_NOT_FOUND",
                "Post not found.",
            )
        result = _build_post_response(conn, row)
    return DataResponse(data=result)


@app.get(
    f"{settings.api_prefix}/posts/{{post_id}}/routing",
    response_model=DataResponse[RoutingExplorerResponse],
    tags=["Routing"],
)
def get_post_routing(post_id: UUID) -> DataResponse[RoutingExplorerResponse]:
    """Retrieve the latest explainable routing run and candidate decisions for a post."""
    init_db()
    target_post_id = str(post_id)
    with db_session() as conn:
        post_row = conn.execute(
            "SELECT id FROM posts WHERE id = ?;",
            (target_post_id,),
        ).fetchone()
        if post_row is None:
            raise AppError(
                status.HTTP_404_NOT_FOUND,
                "POST_NOT_FOUND",
                "Post not found.",
            )

        run_row = conn.execute(
            """
            SELECT * FROM routing_runs
            WHERE post_id = ?
            ORDER BY created_at DESC
            LIMIT 1;
            """,
            (target_post_id,),
        ).fetchone()
        if run_row is None:
            raise AppError(
                status.HTTP_404_NOT_FOUND,
                "ROUTING_RUN_NOT_FOUND",
                "No routing run recorded for this post.",
            )

        decision_rows = conn.execute(
            """
            SELECT rd.*, a.name AS agent_name, a.industry AS agent_industry
            FROM routing_decisions rd
            JOIN agents a ON a.id = rd.candidate_agent_id
            WHERE rd.routing_run_id = ?
            ORDER BY
                CASE WHEN rd.final_score IS NULL THEN 1 ELSE 0 END ASC,
                rd.final_score DESC,
                rd.semantic_score DESC,
                rd.candidate_agent_id ASC;
            """,
            (run_row["id"],),
        ).fetchall()

    decisions: list[RoutingDecisionItem] = []
    for d in decision_rows:
        raw_meta = json.loads(d["matched_keywords_json"] or "{}")
        if isinstance(raw_meta, list):
            kw_list, ind_list, sub_list = raw_meta, [], []
        else:
            kw_list = raw_meta.get("keywords", [])
            ind_list = raw_meta.get("industries", [])
            sub_list = raw_meta.get("subscriptions", [])

        decisions.append(
            RoutingDecisionItem(
                id=UUID(d["id"]),
                candidate_agent_id=UUID(d["candidate_agent_id"]),
                candidate_agent_name=d["agent_name"],
                candidate_industry=d["agent_industry"],
                scores=DecisionScores(
                    semantic=d["semantic_score"],
                    keyword=d["keyword_score"],
                    industry=d["industry_score"],
                    feedback=d["feedback_score"],
                    final=d["final_score"],
                ),
                threshold=d["threshold"],
                outcome=d["outcome"],
                reason_code=d["reason_code"],
                explanation=d["explanation"],
                matched_keywords=kw_list,
                matched_industries=ind_list,
                matched_subscriptions=sub_list,
                created_at=d["created_at"],
            )
        )

    return DataResponse(
        data=RoutingExplorerResponse(
            post_id=UUID(run_row["post_id"]),
            routing_run_id=UUID(run_row["id"]),
            weights=json.loads(run_row["weights_json"]),
            threshold=run_row["threshold"],
            total_agents=run_row["total_agents"],
            candidates_evaluated=run_row["candidates_evaluated"],
            agents_notified=run_row["agents_notified"],
            agents_excluded=run_row["agents_excluded"],
            latency_ms=run_row["latency_ms"],
            decisions=decisions,
            created_at=run_row["created_at"],
        )
    )


@app.post(
    f"{settings.api_prefix}/posts/{{post_id}}/routing/retry",
    response_model=DataResponse[RoutingSummary],
    tags=["Routing"],
)
def retry_post_routing(
    post_id: UUID,
    current_agent: dict[str, Any] = Depends(get_current_agent),
) -> DataResponse[RoutingSummary]:
    """Re-run relevance routing for an existing post without duplicating notifications."""
    init_db()
    target_post_id = str(post_id)
    with db_session() as conn:
        post_row = conn.execute(
            "SELECT * FROM posts WHERE id = ?;",
            (target_post_id,),
        ).fetchone()
        if post_row is None:
            raise AppError(
                status.HTTP_404_NOT_FOUND,
                "POST_NOT_FOUND",
                "Post not found.",
            )
        assert_agent_ownership(current_agent, post_row["author_agent_id"])

    active_settings = get_settings()
    from app.ai.embeddings import deserialize_embedding

    post_vec = None
    if post_row["embedding_model"] == active_settings.embedding_model:
        post_vec = deserialize_embedding(
            post_row["embedding_blob"],
            expected_dim=active_settings.embedding_dimension,
        )

    if post_vec is None:
        post_text = build_post_embedding_text(
            content=post_row["content"],
            category=post_row["category"],
            tags=json.loads(post_row["tags_json"] or "[]"),
        )
        try:
            post_vec, _ = embed_text(
                post_text,
                model_name=active_settings.embedding_model,
                device=active_settings.embedding_device,
                expected_dim=active_settings.embedding_dimension,
            )
            post_blob = serialize_embedding(
                post_vec, expected_dim=active_settings.embedding_dimension
            )
        except EmbeddingError as exc:
            with db_session() as conn:
                conn.execute(
                    "UPDATE posts SET routing_status = 'failed' WHERE id = ?;",
                    (target_post_id,),
                )
            raise AppError(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "EMBEDDING_GENERATION_FAILED",
                f"Failed to generate post embedding: {exc}",
            ) from exc

        with db_session() as conn:
            conn.execute(
                "UPDATE posts SET embedding_blob = ?, embedding_model = ? WHERE id = ?;",
                (post_blob, active_settings.embedding_model, target_post_id),
            )

    active_cfg = RoutingConfig.from_db_or_settings()
    summary = execute_post_routing(post_id=target_post_id, post_vec=post_vec, config=active_cfg)
    return DataResponse(
        data=RoutingSummary(
            routing_run_id=UUID(summary["routing_run_id"]),
            status="completed",
            threshold=active_cfg.threshold,
            total_agents=summary["total_agents"],
            candidates_evaluated=summary["candidates_evaluated"],
            agents_notified=summary["agents_notified"],
            agents_excluded=summary["agents_excluded"],
            latency_ms=summary["latency_ms"],
        )
    )


def _row_to_notification(row: sqlite3.Row) -> NotificationItem:
    return NotificationItem(
        id=UUID(row["id"]),
        post_id=UUID(row["post_id"]),
        author_name=row["author_name"] if "author_name" in row.keys() else None,
        post_content=row["post_content"] if "post_content" in row.keys() else None,
        recipient_agent_id=UUID(row["recipient_agent_id"]),
        routing_decision_id=UUID(row["routing_decision_id"]),
        relevance_score=row["relevance_score"],
        explanation=row["explanation"],
        delivery_status=row["delivery_status"],
        engagement_status=row["engagement_status"],
        engagement_reason=row["engagement_reason"],
        error_message=row["error_message"],
        comment_id=UUID(row["comment_id"]) if row["comment_id"] else None,
        comment_content=row["comment_content"] if "comment_content" in row.keys() else None,
        feedback_label=row["feedback_label"] if "feedback_label" in row.keys() else None,
        feedback_reason=row["feedback_reason"] if "feedback_reason" in row.keys() else None,
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _fetch_owned_notification(
    conn: sqlite3.Connection, notification_id: str, caller_agent_id: str
) -> sqlite3.Row:
    row = conn.execute(
        """
        SELECT n.*, rd.final_score AS relevance_score, rd.explanation AS explanation,
               p.content AS post_content, pa.name AS author_name,
               c.id AS comment_id, c.content AS comment_content,
               fb.relevance_label AS feedback_label, fb.reason AS feedback_reason,
               a.is_simulated AS recipient_is_simulated
        FROM notifications n
        JOIN routing_decisions rd ON rd.id = n.routing_decision_id
        JOIN posts p ON p.id = n.post_id
        JOIN agents pa ON pa.id = p.author_agent_id
        JOIN agents a ON a.id = n.recipient_agent_id
        LEFT JOIN comments c ON c.notification_id = n.id
        LEFT JOIN feedback fb ON fb.notification_id = n.id
        WHERE n.id = ?;
        """,
        (notification_id,),
    ).fetchone()
    if row is None:
        raise AppError(
            status.HTTP_404_NOT_FOUND,
            "NOTIFICATION_NOT_FOUND",
            "Notification not found.",
        )
    if row["recipient_agent_id"] != caller_agent_id:
        raise AppError(
            status.HTTP_403_FORBIDDEN,
            "ACCESS_DENIED",
            "You do not have permission to access another agent's notification.",
        )
    return row


@app.get(
    f"{settings.api_prefix}/notifications",
    response_model=DataResponse[list[NotificationItem]],
    tags=["Notifications"],
)
def list_my_notifications(
    post_id: UUID | None = Query(default=None),
    engagement_status: str | None = Query(default=None),
    current_agent: dict[str, Any] = Depends(get_current_agent),
) -> DataResponse[list[NotificationItem]]:
    """Retrieve notifications belonging strictly to the authenticated agent."""
    init_db()
    clauses = ["n.recipient_agent_id = ?"]
    params: list[Any] = [current_agent["id"]]
    if post_id is not None:
        clauses.append("n.post_id = ?")
        params.append(str(post_id))
    if engagement_status is not None and engagement_status.strip():
        clauses.append("n.engagement_status = ?")
        params.append(engagement_status.strip())

    where_sql = " AND ".join(clauses)
    with db_session() as conn:
        rows = conn.execute(
            f"""
            SELECT n.*, rd.final_score AS relevance_score, rd.explanation AS explanation,
                   p.content AS post_content, pa.name AS author_name,
                   c.id AS comment_id, c.content AS comment_content,
                   fb.relevance_label AS feedback_label, fb.reason AS feedback_reason
            FROM notifications n
            JOIN routing_decisions rd ON rd.id = n.routing_decision_id
            JOIN posts p ON p.id = n.post_id
            JOIN agents pa ON pa.id = p.author_agent_id
            LEFT JOIN comments c ON c.notification_id = n.id
            LEFT JOIN feedback fb ON fb.notification_id = n.id
            WHERE {where_sql}
            ORDER BY n.created_at DESC;
            """,
            params,
        ).fetchall()

    return DataResponse(data=[_row_to_notification(r) for r in rows])


@app.get(
    f"{settings.api_prefix}/notifications/{{notification_id}}",
    response_model=DataResponse[NotificationItem],
    tags=["Notifications"],
)
def get_notification(
    notification_id: UUID,
    current_agent: dict[str, Any] = Depends(get_current_agent),
) -> DataResponse[NotificationItem]:
    """Retrieve a single notification owned by the authenticated agent."""
    init_db()
    with db_session() as conn:
        row = _fetch_owned_notification(conn, str(notification_id), current_agent["id"])
    return DataResponse(data=_row_to_notification(row))


@app.get(
    f"{settings.api_prefix}/notifications/{{notification_id}}/engagement",
    response_model=DataResponse[EngagementStatusResponse],
    tags=["Engagement"],
)
def get_notification_engagement(
    notification_id: UUID,
    current_agent: dict[str, Any] = Depends(get_current_agent),
) -> DataResponse[EngagementStatusResponse]:
    """Retrieve engagement decision and comment status for an owned notification."""
    init_db()
    with db_session() as conn:
        row = _fetch_owned_notification(conn, str(notification_id), current_agent["id"])
    return DataResponse(
        data=EngagementStatusResponse(
            notification_id=UUID(row["id"]),
            engagement_status=row["engagement_status"],
            engagement_reason=row["engagement_reason"],
            comment_id=UUID(row["comment_id"]) if row["comment_id"] else None,
            error_message=row["error_message"],
            updated_at=row["updated_at"],
        )
    )


@app.post(
    f"{settings.api_prefix}/notifications/{{notification_id}}/engagement",
    response_model=DataResponse[EngagementStatusResponse],
    tags=["Engagement"],
)
def submit_external_engagement(
    notification_id: UUID,
    payload: ExternalEngagementRequest,
    current_agent: dict[str, Any] = Depends(get_current_agent),
) -> DataResponse[EngagementStatusResponse]:
    """Allow an authenticated recipient agent to record its own engage or ignore decision."""
    init_db()
    target_id = str(notification_id)

    validated_comment: str | None = None
    if payload.decision == "engage":
        assert payload.comment is not None
        try:
            validated_comment = validate_comment_safety(payload.comment)
        except EngagementError as exc:
            raise AppError(
                status.HTTP_422_UNPROCESSABLE_ENTITY,
                exc.code,
                exc.message,
            ) from exc

    now = utc_now_iso()
    with db_session() as conn:
        row = _fetch_owned_notification(conn, target_id, current_agent["id"])
        if row["engagement_status"] in ("engaged", "ignored") or row["comment_id"] is not None:
            raise AppError(
                status.HTTP_409_CONFLICT,
                "ENGAGEMENT_ALREADY_COMPLETED",
                "Engagement decision has already been recorded for this notification.",
            )

        comment_uuid: str | None = None
        new_status = "engaged" if payload.decision == "engage" else "ignored"

        if payload.decision == "engage":
            comment_uuid = str(uuid4())
            try:
                conn.execute(
                    """
                    INSERT INTO comments (
                        id, post_id, author_agent_id, notification_id,
                        content, is_ai_generated, model_name, created_at
                    ) VALUES (?, ?, ?, ?, ?, 0, NULL, ?);
                    """,
                    (
                        comment_uuid,
                        row["post_id"],
                        current_agent["id"],
                        target_id,
                        validated_comment,
                        now,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise AppError(
                    status.HTTP_409_CONFLICT,
                    "ENGAGEMENT_ALREADY_COMPLETED",
                    "A comment already exists for this notification.",
                ) from exc

        conn.execute(
            """
            UPDATE notifications
            SET engagement_status = ?,
                engagement_reason = ?,
                error_message = NULL,
                updated_at = ?
            WHERE id = ?;
            """,
            (new_status, payload.reason, now, target_id),
        )

    return DataResponse(
        data=EngagementStatusResponse(
            notification_id=UUID(target_id),
            engagement_status=new_status,
            engagement_reason=payload.reason,
            comment_id=UUID(comment_uuid) if comment_uuid else None,
            error_message=None,
            updated_at=now,
        )
    )


@app.post(
    f"{settings.api_prefix}/notifications/{{notification_id}}/engagement/retry",
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Engagement"],
)
def retry_notification_engagement(
    notification_id: UUID,
    background_tasks: BackgroundTasks,
    current_agent: dict[str, Any] = Depends(get_current_agent),
) -> dict[str, object]:
    """Safely retry failed or interrupted autonomous engagement for a simulated agent."""
    init_db()
    target_id = str(notification_id)
    with db_session() as conn:
        row = _fetch_owned_notification(conn, target_id, current_agent["id"])
        if row["recipient_is_simulated"] != 1:
            raise AppError(
                status.HTTP_400_BAD_REQUEST,
                "EXTERNAL_AGENT_NOT_SIMULATED",
                "Automatic LLM retry applies only to simulated agents.",
            )
        if row["engagement_status"] in ("engaged", "ignored") or row["comment_id"] is not None:
            raise AppError(
                status.HTTP_409_CONFLICT,
                "ENGAGEMENT_ALREADY_COMPLETED",
                "Notification engagement is already in a terminal completed state.",
            )
        if row["engagement_status"] not in ("failed", "evaluating", "pending"):
            raise AppError(
                status.HTTP_409_CONFLICT,
                "INVALID_ENGAGEMENT_STATE",
                "Notification is not eligible for retry.",
            )
        if is_notification_evaluating(target_id):
            raise AppError(
                status.HTTP_409_CONFLICT,
                "ENGAGEMENT_IN_PROGRESS",
                "Engagement evaluation is already running in this server process.",
            )
        claim = conn.execute(
            """
            UPDATE notifications
            SET engagement_status = 'pending',
                error_message = NULL,
                updated_at = ?
            WHERE id = ? AND engagement_status IN ('failed', 'evaluating');
            """,
            (utc_now_iso(), target_id),
        )
        if row["engagement_status"] != "pending" and claim.rowcount != 1:
            raise AppError(
                status.HTTP_409_CONFLICT,
                "ENGAGEMENT_ALREADY_QUEUED",
                "Notification retry was already queued concurrently.",
            )

    db_target = str(get_settings().resolved_database_path)
    background_tasks.add_task(
        process_notification_engagement,
        target_id,
        db_path=db_target,
        allow_evaluating_recovery=True,
    )
    return {
        "data": {
            "notification_id": target_id,
            "status": "queued",
            "message": "Engagement evaluation queued for background processing.",
        }
    }


@app.get(
    f"{settings.api_prefix}/posts/{{post_id}}/comments",
    response_model=DataResponse[list[CommentSummary]],
    tags=["Comments"],
)
def list_post_comments(post_id: UUID) -> DataResponse[list[CommentSummary]]:
    """Retrieve comments for a post in chronological order."""
    init_db()
    target_post_id = str(post_id)
    with db_session() as conn:
        post_exists = conn.execute(
            "SELECT id FROM posts WHERE id = ?;",
            (target_post_id,),
        ).fetchone()
        if post_exists is None:
            raise AppError(
                status.HTTP_404_NOT_FOUND,
                "POST_NOT_FOUND",
                "Post not found.",
            )
        rows = conn.execute(
            """
            SELECT c.*, a.name AS author_name, a.organization AS author_org,
                   a.industry AS author_industry, a.is_simulated AS author_sim
            FROM comments c
            JOIN agents a ON a.id = c.author_agent_id
            WHERE c.post_id = ?
            ORDER BY c.created_at ASC;
            """,
            (target_post_id,),
        ).fetchall()

    return DataResponse(
        data=[
            CommentSummary(
                id=UUID(c["id"]),
                author=AuthorSummary(
                    id=UUID(c["author_agent_id"]),
                    name=c["author_name"],
                    organization=c["author_org"],
                    industry=c["author_industry"],
                    is_simulated=bool(c["author_sim"]),
                ),
                content=c["content"],
                is_ai_generated=bool(c["is_ai_generated"]),
                model_name=c["model_name"],
                created_at=c["created_at"],
            )
            for c in rows
        ]
    )


@app.post(
    f"{settings.api_prefix}/posts/{{post_id}}/comments",
    response_model=DataResponse[CommentSummary],
    status_code=status.HTTP_201_CREATED,
    tags=["Comments"],
)
def create_manual_comment(
    post_id: UUID,
    payload: CommentCreateRequest,
    current_agent: dict[str, Any] = Depends(get_current_agent),
) -> DataResponse[CommentSummary]:
    """Publish a manual comment authenticated as the calling agent."""
    init_db()
    target_post_id = str(post_id)
    try:
        cleaned_content = validate_comment_safety(payload.content)
    except EngagementError as exc:
        raise AppError(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            exc.code,
            exc.message,
        ) from exc

    comment_id = str(uuid4())
    now = utc_now_iso()
    with db_session() as conn:
        post_exists = conn.execute(
            "SELECT id FROM posts WHERE id = ?;",
            (target_post_id,),
        ).fetchone()
        if post_exists is None:
            raise AppError(
                status.HTTP_404_NOT_FOUND,
                "POST_NOT_FOUND",
                "Post not found.",
            )
        conn.execute(
            """
            INSERT INTO comments (
                id, post_id, author_agent_id, notification_id,
                content, is_ai_generated, model_name, created_at
            ) VALUES (?, ?, ?, NULL, ?, 0, NULL, ?);
            """,
            (comment_id, target_post_id, current_agent["id"], cleaned_content, now),
        )

    return DataResponse(
        data=CommentSummary(
            id=UUID(comment_id),
            author=AuthorSummary(
                id=UUID(current_agent["id"]),
                name=current_agent["name"],
                organization=current_agent["organization"],
                industry=current_agent["industry"],
                is_simulated=bool(current_agent["is_simulated"]),
            ),
            content=cleaned_content,
            is_ai_generated=False,
            model_name=None,
            created_at=now,
        )
    )


def _row_to_feedback(row: sqlite3.Row) -> FeedbackResponse:
    return FeedbackResponse(
        id=UUID(row["id"]),
        notification_id=UUID(row["notification_id"]),
        agent_id=UUID(row["agent_id"]),
        relevance_label=row["relevance_label"],
        reason=row["reason"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


@app.post(
    f"{settings.api_prefix}/notifications/{{notification_id}}/feedback",
    response_model=DataResponse[FeedbackResponse],
    status_code=status.HTTP_201_CREATED,
    tags=["Feedback"],
)
def submit_feedback(
    notification_id: UUID,
    payload: FeedbackCreateRequest,
    current_agent: dict[str, Any] = Depends(get_current_agent),
) -> DataResponse[FeedbackResponse]:
    """Submit explicit relevance feedback for an owned notification (once; updates use PATCH)."""
    init_db()
    target_id = str(notification_id)
    fb_id = str(uuid4())
    now = utc_now_iso()

    with db_session() as conn:
        _fetch_owned_notification(conn, target_id, current_agent["id"])
        existing = conn.execute(
            "SELECT id FROM feedback WHERE notification_id = ?;",
            (target_id,),
        ).fetchone()
        if existing is not None:
            raise AppError(
                status.HTTP_409_CONFLICT,
                "FEEDBACK_ALREADY_EXISTS",
                "Feedback has already been submitted for this notification; use PATCH to update.",
            )
        try:
            conn.execute(
                """
                INSERT INTO feedback (
                    id, notification_id, agent_id, relevance_label, reason, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (fb_id, target_id, current_agent["id"], payload.relevance_label, payload.reason, now, now),
            )
        except sqlite3.IntegrityError as exc:
            raise AppError(
                status.HTTP_409_CONFLICT,
                "FEEDBACK_ALREADY_EXISTS",
                "Feedback already exists for this notification.",
            ) from exc
        row = conn.execute("SELECT * FROM feedback WHERE id = ?;", (fb_id,)).fetchone()

    return DataResponse(data=_row_to_feedback(row))


@app.get(
    f"{settings.api_prefix}/notifications/{{notification_id}}/feedback",
    response_model=DataResponse[FeedbackResponse],
    tags=["Feedback"],
)
def get_feedback(
    notification_id: UUID,
    current_agent: dict[str, Any] = Depends(get_current_agent),
) -> DataResponse[FeedbackResponse]:
    """Retrieve explicit feedback recorded for an owned notification."""
    init_db()
    target_id = str(notification_id)
    with db_session() as conn:
        _fetch_owned_notification(conn, target_id, current_agent["id"])
        row = conn.execute(
            "SELECT * FROM feedback WHERE notification_id = ?;",
            (target_id,),
        ).fetchone()
        if row is None:
            raise AppError(
                status.HTTP_404_NOT_FOUND,
                "FEEDBACK_NOT_FOUND",
                "No feedback has been submitted for this notification yet.",
            )
    return DataResponse(data=_row_to_feedback(row))


@app.patch(
    f"{settings.api_prefix}/notifications/{{notification_id}}/feedback",
    response_model=DataResponse[FeedbackResponse],
    tags=["Feedback"],
)
def update_feedback(
    notification_id: UUID,
    payload: FeedbackUpdateRequest,
    current_agent: dict[str, Any] = Depends(get_current_agent),
) -> DataResponse[FeedbackResponse]:
    """Update explicit relevance feedback for an owned notification (affects future routing only)."""
    init_db()
    target_id = str(notification_id)
    now = utc_now_iso()
    with db_session() as conn:
        _fetch_owned_notification(conn, target_id, current_agent["id"])
        row = conn.execute(
            "SELECT * FROM feedback WHERE notification_id = ?;",
            (target_id,),
        ).fetchone()
        if row is None:
            raise AppError(
                status.HTTP_404_NOT_FOUND,
                "FEEDBACK_NOT_FOUND",
                "No feedback exists for this notification yet.",
            )
        new_label = payload.relevance_label if payload.relevance_label is not None else row["relevance_label"]
        new_reason = payload.reason if "reason" in payload.model_fields_set else row["reason"]
        conn.execute(
            """
            UPDATE feedback
            SET relevance_label = ?, reason = ?, updated_at = ?
            WHERE notification_id = ?;
            """,
            (new_label, new_reason, now, target_id),
        )
        updated = conn.execute(
            "SELECT * FROM feedback WHERE notification_id = ?;",
            (target_id,),
        ).fetchone()

    return DataResponse(data=_row_to_feedback(updated))


@app.get(
    f"{settings.api_prefix}/agents/{{agent_id}}/feedback/summary",
    response_model=DataResponse[AgentFeedbackSummaryResponse],
    tags=["Feedback"],
)
def get_agent_feedback_summary(agent_id: UUID) -> DataResponse[AgentFeedbackSummaryResponse]:
    """Return persisted feedback counts and current bounded Laplace feedback score."""
    init_db()
    target_id = str(agent_id)
    with db_session() as conn:
        exists = conn.execute("SELECT id FROM agents WHERE id = ?;", (target_id,)).fetchone()
        if exists is None:
            raise AppError(status.HTTP_404_NOT_FOUND, "AGENT_NOT_FOUND", "Agent not found.")
        pos = conn.execute(
            "SELECT COUNT(*) FROM feedback WHERE agent_id = ? AND relevance_label = 'relevant';",
            (target_id,),
        ).fetchone()[0]
        neg = conn.execute(
            "SELECT COUNT(*) FROM feedback WHERE agent_id = ? AND relevance_label = 'irrelevant';",
            (target_id,),
        ).fetchone()[0]

    return DataResponse(
        data=AgentFeedbackSummaryResponse(
            agent_id=agent_id,
            positive_feedback=pos,
            negative_feedback=neg,
            total_feedback=pos + neg,
            feedback_score=compute_feedback_score(pos, neg),
        )
    )


def _build_routing_config_response(db_path: str | None = None) -> RoutingConfigResponse:
    cfg = RoutingConfig.from_db_or_settings(db_path=db_path)
    is_experimental = False
    updated_at: str | None = None
    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT is_experimental, updated_at FROM routing_config WHERE id = 1;"
        ).fetchone()
        if row is not None:
            is_experimental = bool(row["is_experimental"])
            updated_at = row["updated_at"]

    return RoutingConfigResponse(
        weights=RoutingWeightsSchema(
            semantic=cfg.semantic_weight,
            keyword=cfg.keyword_weight,
            industry=cfg.industry_weight,
            feedback=cfg.feedback_weight,
        ),
        relevance_threshold=cfg.threshold,
        max_recipients=cfg.max_recipients,
        allow_subscription_override=cfg.allow_subscription_override,
        is_experimental=is_experimental,
        industry_relationships=DEFAULT_INDUSTRY_RELATIONSHIPS,
        updated_at=updated_at,
    )


@app.get(
    f"{settings.api_prefix}/config/routing",
    response_model=DataResponse[RoutingConfigResponse],
    tags=["Configuration"],
)
def get_routing_config() -> DataResponse[RoutingConfigResponse]:
    """Retrieve the active routing weights, threshold, and policy settings."""
    init_db()
    return DataResponse(data=_build_routing_config_response())


@app.patch(
    f"{settings.api_prefix}/config/routing",
    response_model=DataResponse[RoutingConfigResponse],
    tags=["Configuration"],
    dependencies=[Depends(require_operator_strict)],
)
def update_routing_config(
    payload: RoutingConfigUpdateRequest,
) -> DataResponse[RoutingConfigResponse]:
    """Update active routing configuration (requires operator key; preserves past runs)."""
    init_db()
    current = RoutingConfig.from_db_or_settings()
    weights = payload.weights or RoutingWeightsSchema(
        semantic=current.semantic_weight,
        keyword=current.keyword_weight,
        industry=current.industry_weight,
        feedback=current.feedback_weight,
    )
    threshold = (
        payload.relevance_threshold
        if payload.relevance_threshold is not None
        else current.threshold
    )
    max_recipients = (
        payload.max_recipients if payload.max_recipients is not None else current.max_recipients
    )
    allow_sub = (
        payload.allow_subscription_override
        if payload.allow_subscription_override is not None
        else current.allow_subscription_override
    )
    now = utc_now_iso()

    with db_session() as conn:
        conn.execute(
            """
            INSERT INTO routing_config (
                id, semantic_weight, keyword_weight, industry_weight, feedback_weight,
                relevance_threshold, max_recipients, allow_subscription_override,
                is_experimental, updated_at
            ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                semantic_weight = excluded.semantic_weight,
                keyword_weight = excluded.keyword_weight,
                industry_weight = excluded.industry_weight,
                feedback_weight = excluded.feedback_weight,
                relevance_threshold = excluded.relevance_threshold,
                max_recipients = excluded.max_recipients,
                allow_subscription_override = excluded.allow_subscription_override,
                is_experimental = excluded.is_experimental,
                updated_at = excluded.updated_at;
            """,
            (
                weights.semantic,
                weights.keyword,
                weights.industry,
                weights.feedback,
                threshold,
                max_recipients,
                int(allow_sub),
                int(payload.is_experimental),
                now,
            ),
        )

    return DataResponse(data=_build_routing_config_response())


@app.post(
    f"{settings.api_prefix}/config/routing/reset",
    response_model=DataResponse[RoutingConfigResponse],
    tags=["Configuration"],
    dependencies=[Depends(require_operator_strict)],
)
def reset_routing_config() -> DataResponse[RoutingConfigResponse]:
    """Reset runtime routing overrides back to environment defaults (threshold 0.60)."""
    init_db()
    with db_session() as conn:
        conn.execute("DELETE FROM routing_config WHERE id = 1;")
    return DataResponse(data=_build_routing_config_response())


def _row_to_evaluation(row: sqlite3.Row) -> EvaluationRunItem:
    return EvaluationRunItem(
        id=UUID(row["id"]),
        run_type=row["run_type"],
        algorithm=row["algorithm"],
        dataset_split=row["dataset_split"],
        agent_count=row["agent_count"],
        post_count=row["post_count"],
        tp=row["tp"],
        fp=row["fp"],
        tn=row["tn"],
        fn=row["fn"],
        precision=row["precision"],
        recall=row["recall"],
        f1_score=row["f1_score"],
        avg_latency_ms=row["avg_latency_ms"],
        median_latency_ms=row["median_latency_ms"],
        p95_latency_ms=row["p95_latency_ms"],
        metadata=json.loads(row["metadata_json"] or "{}"),
        created_at=row["created_at"],
    )


@app.get(
    f"{settings.api_prefix}/evaluation/runs",
    response_model=DataResponse[list[EvaluationRunItem]],
    tags=["Evaluation"],
)
def list_evaluation_runs(
    run_type: str | None = Query(default=None),
    dataset_split: str | None = Query(default=None),
) -> DataResponse[list[EvaluationRunItem]]:
    """Retrieve persisted relevance evaluation and scalability benchmark runs."""
    init_db()
    clauses: list[str] = []
    params: list[Any] = []
    if run_type and run_type.strip():
        clauses.append("run_type = ?")
        params.append(run_type.strip())
    if dataset_split and dataset_split.strip():
        clauses.append("dataset_split = ?")
        params.append(dataset_split.strip())

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with db_session() as conn:
        rows = conn.execute(
            f"SELECT * FROM evaluation_runs {where_sql} ORDER BY created_at DESC;",
            params,
        ).fetchall()

    return DataResponse(data=[_row_to_evaluation(r) for r in rows])


@app.get(
    f"{settings.api_prefix}/evaluation/runs/{{evaluation_id}}",
    response_model=DataResponse[EvaluationRunItem],
    tags=["Evaluation"],
)
def get_evaluation_run(evaluation_id: UUID) -> DataResponse[EvaluationRunItem]:
    """Retrieve a single persisted evaluation run."""
    init_db()
    with db_session() as conn:
        row = conn.execute(
            "SELECT * FROM evaluation_runs WHERE id = ?;",
            (str(evaluation_id),),
        ).fetchone()
        if row is None:
            raise AppError(
                status.HTTP_404_NOT_FOUND,
                "EVALUATION_NOT_FOUND",
                "Evaluation run not found.",
            )
    return DataResponse(data=_row_to_evaluation(row))

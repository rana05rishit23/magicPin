import time
from datetime import datetime, timezone
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from app.composer import compose  # noqa: F401 - exported at module root per challenge-brief.md §7.1
from app.config import settings
from app.llm_client import clear_memo_cache
from app.models import (
    VALID_SCOPES,
    ContextPushAccepted,
    ContextPushRequest,
    HealthzResponse,
    MetadataResponse,
    ReplyRequest,
    TeardownResponse,
    TickRequest,
    TickResponse,
)
from app.reply_handler import handle_reply
from app.store import store
from app.triage import process_tick

app = FastAPI(
    title="Vera Better — magicpin AI Challenge Bot",
    version=settings.BOT_VERSION,
    description="4-context grounded WhatsApp merchant & customer AI composer.",
)


@app.get("/")
async def root():
    return {
        "service": "Vera Better Bot",
        "status": "ok",
        "endpoints": [
            "/v1/healthz",
            "/v1/metadata",
            "/v1/context",
            "/v1/tick",
            "/v1/reply",
            "/v1/teardown",
        ],
    }


@app.get("/v1/healthz", response_model=HealthzResponse)
async def healthz():
    counts = await store.get_contexts_count()
    return HealthzResponse(
        status="ok",
        uptime_seconds=int(time.time() - store.started_at),
        contexts_loaded=counts,
    )


@app.get("/v1/metadata", response_model=MetadataResponse)
async def metadata():
    return MetadataResponse(
        team_name=settings.TEAM_NAME,
        team_members=settings.team_members_list,
        model=settings.LLM_MODEL,
        approach=settings.APPROACH,
        contact_email=settings.CONTACT_EMAIL,
        version=settings.BOT_VERSION,
        submitted_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )


@app.post("/v1/context", response_model=ContextPushAccepted)
async def push_context(body: ContextPushRequest):
    if body.scope not in VALID_SCOPES:
        return JSONResponse(
            status_code=400,
            content={
                "accepted": False,
                "reason": "invalid_scope",
                "details": f"scope must be one of {sorted(VALID_SCOPES)}",
            },
        )
    if not body.context_id or not body.context_id.strip():
        return JSONResponse(
            status_code=400,
            content={
                "accepted": False,
                "reason": "invalid_context_id",
                "details": "context_id must not be empty",
            },
        )

    status_code, resp_body = await store.push_context(
        scope=body.scope,
        context_id=body.context_id.strip(),
        version=body.version,
        payload=body.payload,
        delivered_at=body.delivered_at,
    )
    return JSONResponse(status_code=status_code, content=resp_body)


@app.post("/v1/tick", response_model=TickResponse)
async def tick(body: TickRequest):
    actions = await process_tick(body.now, body.available_triggers)
    return TickResponse(actions=actions)


@app.post("/v1/reply")
async def reply(body: ReplyRequest):
    return await handle_reply(body)


@app.post("/v1/teardown", response_model=TeardownResponse)
async def teardown():
    ctx_count, conv_count = await store.teardown()
    clear_memo_cache()
    return TeardownResponse(
        status="cleared",
        contexts_cleared=ctx_count,
        conversations_cleared=conv_count,
    )

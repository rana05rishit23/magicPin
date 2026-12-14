import json
import re
from typing import Any, Dict, List, Optional

from .composer import ALLOWED_CTAS, sanitize_message_body
from .grounding import determine_salutation, extract_verified_facts
from .llm_client import complete_json
from .models import (
    ReplyEndResponse,
    ReplyRequest,
    ReplyResponse,
    ReplySendResponse,
    ReplyWaitResponse,
)
from .store import ConversationState, parse_iso_dt, store

AUTO_REPLY_PHRASES = [
    "thank you for contacting",
    "thanks for contacting",
    "thanks for reaching out",
    "thank you for reaching out",
    "our team will respond shortly",
    "will respond shortly",
    "we will get back to you",
    "automated assistant",
    "automated reply",
    "auto-reply",
    "away message",
    "out of office",
    "currently unavailable",
    "team tak pahuncha",
    "baad mein sampark",
]

HOSTILE_PHRASES = [
    "stop messaging",
    "stop sending",
    "useless spam",
    "this is spam",
    "stop this spam",
    "unsubscribe",
    "opt out",
    "opt-out",
    "not interested",
    "don't message",
    "do not message",
    "bothering me",
    "leave me alone",
    "block you",
]

WAIT_PHRASES = [
    "busy right now",
    "message later",
    "ping later",
    "call later",
    "in a meeting",
    "later today",
    "next week",
    "after some time",
]

ACTION_INTENT_PHRASES = [
    "let's do it",
    "lets do it",
    "what's next",
    "whats next",
    "go ahead",
    "yes please",
    "yes, send",
    "send me",
    "send the",
    "ok send",
    "do it",
    "draft it",
    "i want to join",
    "want to join",
    "mujhe magicpin",
    "chalega",
    "kar do",
    "confirm",
    "sounds good",
    "ready",
    "let's start",
    "lets start",
]

OFF_TOPIC_KEYWORDS = [
    "gst filing",
    "file my gst",
    "income tax",
    "itr",
    "aadhar",
    "pan card",
    "passport",
    "cricket score",
    "weather forecast",
    "personal loan",
]

QUALIFYING_PHRASES_TO_AVOID = ["would you", "do you", "can you tell", "what if", "how about"]


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()


def _is_auto_reply(message: str, conv: ConversationState) -> bool:
    low = message.lower()
    if any(p in low for p in AUTO_REPLY_PHRASES):
        return True
    norm = _normalize(message)
    if not norm:
        return False
    prev_incoming = [
        _normalize(t.get("body", ""))
        for t in conv.turns[:-1]
        if t.get("from") in {"merchant", "customer"}
    ]
    return norm in prev_incoming


def _is_hostile(message: str) -> bool:
    low = message.lower()
    return any(p in low for p in HOSTILE_PHRASES)


def _is_deferral(message: str) -> bool:
    low = message.lower()
    return any(p in low for p in WAIT_PHRASES)


def _is_action_intent(message: str) -> bool:
    low = message.lower().strip()
    if low in {"yes", "haan", "ha", "ok", "okay", "sure", "confirm", "1", "2"}:
        return True
    return any(p in low for p in ACTION_INTENT_PHRASES)


def _is_off_topic(message: str) -> bool:
    low = message.lower()
    return any(k in low for k in OFF_TOPIC_KEYWORDS)


def _remove_qualifying_questions(text: str) -> str:
    cleaned = text
    for qp in QUALIFYING_PHRASES_TO_AVOID:
        cleaned = re.sub(re.escape(qp), "to proceed", cleaned, flags=re.IGNORECASE)
    return cleaned


def _deterministic_action_mode_reply(
    merchant: Optional[Dict[str, Any]],
    category: Optional[Dict[str, Any]],
    conv: ConversationState,
    message: str,
) -> ReplySendResponse:
    m_name = (merchant or {}).get("identity", {}).get("name", "your business")
    loc = (merchant or {}).get("identity", {}).get("locality", "")
    cat_slug = (category or {}).get("slug") or (merchant or {}).get("category_slug") or ""
    sal = determine_salutation(cat_slug, merchant) if merchant else "there"
    offers = [o.get("title") for o in ((merchant or {}).get("offers") or []) if o.get("status") == "active"]
    offer_str = offers[0] if offers else "your core service offer"
    perf = (merchant or {}).get("performance") or {}
    views = perf.get("views")
    scope_note = f" ({views} 30d views in {loc})" if views and loc else ""
    digest = (category or {}).get("digest") or []

    low = message.lower()
    if "abstract" in low and digest:
        top = digest[0]
        body = (
            f"Sending the 2-min summary now ({top.get('source', 'clinical digest')}): {top.get('title')}. "
            f"{top.get('summary', '')} Next step drafted — patient WhatsApp & Google post ready around {offer_str}. "
            f"Reply CONFIRM to publish and proceed."
        )
    else:
        body = (
            f"Done, {sal} — moving straight into execution for {m_name}{scope_note}. "
            f"Here is the ready-to-send campaign draft featuring {offer_str}, plus your updated Google Business post. "
            f"Reply CONFIRM to go live immediately."
        )

    taboos = list(((category or {}).get("voice") or {}).get("vocab_taboo") or [])
    body = sanitize_message_body(_remove_qualifying_questions(body), taboos)
    return ReplySendResponse(
        action="send",
        body=body,
        cta="binary_confirm_cancel",
        rationale="Merchant signaled explicit commitment; switched directly to action execution with concrete deliverables.",
    )


async def handle_reply(req: ReplyRequest) -> ReplyResponse:
    now_dt = parse_iso_dt(req.received_at)
    conv = await store.get_or_create_conversation(
        conversation_id=req.conversation_id,
        merchant_id=req.merchant_id,
        customer_id=req.customer_id,
        from_role=req.from_role,
        message=req.message,
        received_at=req.received_at,
    )

    merchant = await store.get_context("merchant", conv.merchant_id)
    category = None
    if merchant and merchant.get("category_slug"):
        category = await store.get_context("category", merchant["category_slug"])
    customer = await store.get_context("customer", conv.customer_id) if conv.customer_id else None
    trigger = await store.get_context("trigger", conv.trigger_id) if conv.trigger_id else None

    # 1. Hostile / explicit opt-out -> graceful exit + global suppression
    if _is_hostile(req.message):
        await store.update_conversation_after_reply(
            conv.conversation_id,
            action="end",
            opt_out_merchant=True,
        )
        return ReplyEndResponse(
            action="end",
            rationale="Merchant explicitly opted out or expressed frustration; closing conversation cleanly and suppressing future outreach.",
        )

    # 2. WhatsApp Business auto-reply detection
    if _is_auto_reply(req.message, conv):
        norm = _normalize(req.message)
        merchant_streak = await store.record_merchant_auto_reply(conv.merchant_id, norm)
        conv_streak = conv.auto_reply_streak + 1
        effective_streak = max(merchant_streak, conv_streak)

        if effective_streak >= 3:
            await store.update_conversation_after_reply(
                conv.conversation_id, action="end", auto_reply_streak=effective_streak
            )
            return ReplyEndResponse(
                action="end",
                rationale=f"Detected repeated canned auto-reply ({effective_streak}x); zero owner engagement signal, closing conversation.",
            )
        elif effective_streak == 2:
            await store.update_conversation_after_reply(
                conv.conversation_id,
                action="wait",
                wait_seconds=86400,
                now_dt=now_dt,
                auto_reply_streak=effective_streak,
            )
            return ReplyWaitResponse(
                action="wait",
                wait_seconds=86400,
                rationale="Same canned auto-reply twice in a row; backing off 24h for owner availability.",
            )
        else:
            body = "Looks like an automated reply — when the owner checks this, just reply YES if you'd like me to proceed."
            if body in conv.bot_bodies:
                await store.update_conversation_after_reply(
                    conv.conversation_id, action="wait", wait_seconds=86400, now_dt=now_dt, auto_reply_streak=effective_streak
                )
                return ReplyWaitResponse(
                    action="wait",
                    wait_seconds=86400,
                    rationale="Auto-reply detected and prompt already sent; waiting 24h.",
                )
            await store.update_conversation_after_reply(
                conv.conversation_id, action="send", body=body, auto_reply_streak=effective_streak
            )
            return ReplySendResponse(
                action="send",
                body=body,
                cta="binary_yes_no",
                rationale="Detected canned WhatsApp auto-reply; flagged once clearly for the business owner.",
            )

    # Real non-auto-reply received; clear auto-reply streak
    await store.clear_merchant_auto_reply(conv.merchant_id)

    # 3. Explicit deferral / busy -> wait
    if _is_deferral(req.message):
        await store.update_conversation_after_reply(
            conv.conversation_id, action="wait", wait_seconds=14400, now_dt=now_dt
        )
        return ReplyWaitResponse(
            action="wait",
            wait_seconds=14400,
            rationale="Merchant requested to defer; backing off 4 hours before follow-up.",
        )

    # 4. Intent transition / off-topic / contextual LLM reply
    action_intent = _is_action_intent(req.message)
    off_topic = _is_off_topic(req.message)

    taboos = list(((category or {}).get("voice") or {}).get("vocab_taboo") or [])
    context_summary: Dict[str, Any] = {
        "conversation_turns": conv.turns[-6:],
        "latest_incoming_message": req.message,
        "turn_number": req.turn_number,
        "detected_intent": "action_commitment" if action_intent else ("off_topic_curveball" if off_topic else "general_discussion"),
        "previous_bot_messages": conv.bot_bodies,
    }
    if category and merchant and trigger:
        context_summary["verified_facts"] = extract_verified_facts(category, merchant, trigger, customer)
    elif merchant:
        context_summary["merchant"] = {
            "identity": merchant.get("identity"),
            "performance": merchant.get("performance"),
            "offers": merchant.get("offers"),
        }
        if category:
            context_summary["category_digest"] = (category.get("digest") or [])[:3]

    sys_prompt = """You are Vera, magicpin's merchant WhatsApp assistant handling an ongoing multi-turn reply.

RULES:
1. INTENT TRANSITION: If the merchant says YES, 'let's do it', 'what's next', 'go ahead', or asks to proceed/join/send, IMMEDIATELY switch to ACTION mode: say 'Done' / 'Sending' / 'Drafted', provide the concrete deliverable using verified facts, and ask for simple CONFIRM. NEVER ask another qualifying question (do NOT use 'would you', 'do you', 'can you tell', 'what if', or 'how about').
2. OFF-TOPIC CURVEBALL: If they ask something unrelated (e.g., GST filing, ITR, personal tasks), ALWAYS respond with action="send": decline politely in 1 short sentence ('I'll leave that to your specialist — outside what I handle here.') and steer straight back to their business/trigger.
3. ZERO FABRICATION & NO URLs: Never invent offers/stats not in context; never include http/https links.
4. NO REPETITION: Your body MUST be meaningfully different from `previous_bot_messages`.
5. Keep to 2-4 concise sentences.

Respond ONLY in valid JSON:
{
  "action": "send" | "wait" | "end",
  "body": "<required if action==send>",
  "cta": "binary_yes_no" | "binary_confirm_cancel" | "open_ended" | "none",
  "wait_seconds": <int if action==wait>,
  "rationale": "<short explanation of move>"
}"""

    usr_prompt = f"Produce the next move JSON for this reply state:\n{json.dumps(context_summary, ensure_ascii=False, separators=(',', ':'))}"
    llm_res = await complete_json(sys_prompt, usr_prompt, use_cache=False)

    if llm_res and llm_res.get("action") in {"send", "wait", "end"}:
        act = llm_res["action"]
        if act == "end" and not action_intent and not off_topic:
            await store.update_conversation_after_reply(conv.conversation_id, action="end")
            return ReplyEndResponse(action="end", rationale=str(llm_res.get("rationale") or "Conversation complete."))
        if act == "wait" and not action_intent and not off_topic:
            ws = int(llm_res.get("wait_seconds") or 14400)
            await store.update_conversation_after_reply(conv.conversation_id, action="wait", wait_seconds=ws, now_dt=now_dt)
            return ReplyWaitResponse(action="wait", wait_seconds=ws, rationale=str(llm_res.get("rationale") or "Waiting per merchant cue."))

        raw_body = str(llm_res.get("body") or "").strip()
        if raw_body:
            body = sanitize_message_body(raw_body, taboos)
            if action_intent:
                body = _remove_qualifying_questions(body)
                if not any(w in body.lower() for w in ["done", "sending", "draft", "here", "confirm", "proceed", "next"]):
                    body = f"Done — {body}"
            if body and body not in conv.bot_bodies:
                cta = str(llm_res.get("cta") or ("binary_confirm_cancel" if action_intent else "open_ended"))
                if cta not in ALLOWED_CTAS:
                    cta = "open_ended"
                await store.update_conversation_after_reply(
                    conv.conversation_id,
                    action="send",
                    body=body,
                    intent_committed=action_intent or conv.intent_committed,
                )
                return ReplySendResponse(
                    action="send",
                    body=body,
                    cta=cta,
                    rationale=str(llm_res.get("rationale") or "Contextual grounded follow-up."),
                )

    # Deterministic fallbacks
    if action_intent:
        resp = _deterministic_action_mode_reply(merchant, category, conv, req.message)
        await store.update_conversation_after_reply(conv.conversation_id, action="send", body=resp.body, intent_committed=True)
        return resp

    if off_topic:
        topic_hint = (trigger or {}).get("kind", "your listing update").replace("_", " ")
        m_name = (merchant or {}).get("identity", {}).get("name", "your business")
        body = (
            f"I'll have to leave that to your CA or specialist — that's outside what I handle directly. "
            f"Coming back to {m_name}'s {topic_hint}, shall I prepare the draft update for you now?"
        )
        body = sanitize_message_body(body, taboos)
        await store.update_conversation_after_reply(conv.conversation_id, action="send", body=body)
        return ReplySendResponse(
            action="send",
            body=body,
            cta="open_ended",
            rationale="Politely declined off-topic request and redirected back to the business mission.",
        )

    # General deterministic reply (avoid verbatim repeats)
    sal = determine_salutation((category or {}).get("slug", ""), merchant) if merchant else "there"
    m_name = (merchant or {}).get("identity", {}).get("name", "your business")
    body = f"Got it, {sal}. I've noted that for {m_name} — would you like me to draft the next update now so you can review?"
    if body in conv.bot_bodies:
        body = f"Understood, {sal}. Ready whenever you want to publish this for {m_name} — reply CONFIRM to go live."
    body = sanitize_message_body(body, taboos)
    await store.update_conversation_after_reply(conv.conversation_id, action="send", body=body)
    return ReplySendResponse(
        action="send",
        body=body,
        cta="open_ended",
        rationale="Acknowledged merchant input and proposed concrete low-friction next step.",
    )

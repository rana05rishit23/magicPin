# Vera Better — magicpin AI Challenge Submission

**Author:** Rishit Rana (`rishit.rana.ug23@nsut.ac.in`)

## Approach & Architecture

This bot implements Vera's **4-context composition framework** (`CategoryContext`, `MerchantContext`, `TriggerContext`, `CustomerContext?`) behind all required HTTP endpoints (`/v1/healthz`, `/v1/metadata`, `/v1/context`, `/v1/tick`, `/v1/reply`, `/v1/teardown`) plus the standalone `compose()` function in `bot.py`.

1. **Idempotent Versioned State (`app/store.py`):** Thread-safe in-memory storage keyed by `(scope, context_id)`. Re-pushing `<= current_version` returns HTTP `409 stale_version`; newer versions replace atomically so mid-test adaptive context updates immediately shape subsequent messages.
2. **Trigger Triage & Guardrails (`app/triage.py`):** Filters expired triggers, respects `suppression_key` deduplication, enforces customer opt-in consent (`reminder_opt_in` and non-empty `consent.scope`), blocks opted-out or backed-off merchants, ranks deterministically by `(-urgency, id)`, and processes batches concurrently within a strict timeout budget (`<24s` against the 30s judge cap).
3. **Zero-Hallucination Grounding & Voice Guardrails (`app/grounding.py`, `app/composer.py`):**
   - Extracts only verified numbers (30d views/calls/CTR vs category `peer_stats`, 7d deltas, active offers, digest citations, booking slots, batch numbers).
   - When expanded triggers have `"placeholder": true`, pairs the trigger `kind` directly with real merchant metrics and category digest/seasonal signals rather than inventing claims.
   - Enforces category-specific voice (e.g., clinical peer `"Dr."` tone for dentists, operator-to-operator for restaurants, non-shaming coach for gyms, precise senior-respectful pharmacist tone) and `hi-en` code-mix preferences.
   - Post-LLM sanitizer strips URLs (`-3` penalty prevention), removes taboo terms, and strips internal jargon keys (`-1` penalty prevention).
4. **LLM Gateway + Deterministic Fallback (`app/llm_client.py`):** Uses LiteLLM (`temperature=0`) with prompt-hash memoization, multi-key failover (`LLM_API_KEYS`), model fallback, and a grounded rule-based fallback composer if LLM calls fail or time out.
5. **Multi-Turn Replay Engine (`app/reply_handler.py`):**
   - **Auto-reply detection:** Tracks canned WA Business phrases and verbatim repeats per conversation and merchant (`1st -> single owner prompt`, `2nd -> 24h wait`, `3rd -> end`).
   - **Intent transition:** Detects commitment cues (`"let's do it"`, `"send it"`, `"what's next"`) and switches immediately to action execution without re-qualifying.
   - **Hostile / Off-topic handling:** Immediately ends and suppresses on opt-out/abuse; declines out-of-scope requests politely and pivots back to the active trigger.

## Key Tradeoffs
- **In-memory store vs external DB:** Fast `<5ms` context reads and instant `/v1/teardown` during the 60-minute judge window, trading multi-worker horizontal scaling (single Uvicorn worker keeps state consistent).
- **Primary LLM + deterministic fallback:** Preserves natural language nuance and Hindi-English code-mixing when LLM keys are live, while guaranteeing zero-timeout, zero-hallucination reliability under strict rate limits.

## Additional Context That Would Help Most
1. **Live slot inventory & booking calendar:** Real-time open time slots per merchant would elevate `recall_due` and `trial_followup` beyond static trigger slots.
2. **Itemized POS / service mix:** Knowing top-selling SKUs or treatments per merchant would make `curious_ask` and `festival_upcoming` recommendations even sharper.

## Quickstart
```bash
pip install -r requirements.txt
cp .env.example .env  # Add LLM_API_KEYS
python -m pytest tests -v
uvicorn bot:app --host 0.0.0.0 --port 8080
```

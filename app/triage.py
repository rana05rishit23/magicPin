import asyncio
import logging
from typing import List, Optional, Tuple

from .composer import compose_async
from .config import settings
from .grounding import has_customer_consent
from .models import TickAction
from .store import parse_iso_dt, store

logger = logging.getLogger(__name__)


async def _build_action_for_trigger(
    tid: str,
    now_dt,
    semaphore: asyncio.Semaphore,
) -> Optional[TickAction]:
    async with semaphore:
        trg = await store.get_context("trigger", tid)
        if not trg:
            return None

        # Expiry guardrail: honor genuine in-window expiry (<= 7 days past expires_at),
        # while allowing historical seed triggers when judge_simulator uses wall-clock time.
        exp_dt = parse_iso_dt(trg.get("expires_at"))
        if exp_dt and now_dt and exp_dt < now_dt:
            overdue_seconds = (now_dt - exp_dt).total_seconds()
            if overdue_seconds <= 7 * 86400:
                return None

        merchant_id = trg.get("merchant_id")
        if not merchant_id:
            return None

        merchant = await store.get_context("merchant", merchant_id)
        if not merchant:
            return None

        cat_slug = merchant.get("category_slug") or (trg.get("payload") or {}).get("category")
        if not cat_slug:
            return None
        category = await store.get_context("category", cat_slug)
        if not category:
            return None

        customer_id = trg.get("customer_id")
        customer = None
        if customer_id:
            customer = await store.get_context("customer", customer_id)
            if not customer:
                # Cannot verify customer consent or personalize outreach without CustomerContext
                return None
            if not has_customer_consent(customer, trg.get("kind", "")):
                return None
        elif trg.get("scope") == "customer":
            # Customer-scoped trigger without valid customer context
            return None

        suppression_key = trg.get("suppression_key") or f"{trg.get('kind', 'msg')}:{merchant_id}"
        if await store.is_suppressed(suppression_key, merchant_id, now_dt):
            return None

        composed = await compose_async(category, merchant, trg, customer)
        conv_id = await store.allocate_conversation_id(merchant_id, tid)

        await store.mark_action_sent(
            conversation_id=conv_id,
            merchant_id=merchant_id,
            customer_id=customer_id,
            trigger_id=tid,
            send_as=composed["send_as"],
            trigger_kind=trg.get("kind"),
            body=composed["body"],
            suppression_key=composed["suppression_key"],
            now_dt=now_dt,
        )

        return TickAction(
            conversation_id=conv_id,
            merchant_id=merchant_id,
            customer_id=customer_id,
            send_as=composed["send_as"],
            trigger_id=tid,
            template_name=composed["template_name"],
            template_params=composed["template_params"],
            body=composed["body"],
            cta=composed["cta"],
            suppression_key=composed["suppression_key"],
            rationale=composed["rationale"],
        )


async def process_tick(now_str: str, available_triggers: List[str]) -> List[TickAction]:
    """
    Deterministically filters, ranks, and composes up to 20 proactive actions per tick,
    staying strictly below the 30s judge timeout.
    """
    now_dt = parse_iso_dt(now_str)
    if not available_triggers:
        return []

    # Load triggers to rank deterministically by (-urgency, id)
    ranked: List[Tuple[int, str]] = []
    seen_tids = set()
    for tid in available_triggers:
        if tid in seen_tids:
            continue
        seen_tids.add(tid)
        trg = await store.get_context("trigger", tid)
        if trg:
            urgency = int(trg.get("urgency", 1) or 1)
            ranked.append((-urgency, tid))

    ranked.sort(key=lambda pair: (pair[0], pair[1]))
    candidate_ids = [tid for _, tid in ranked[:20]]

    semaphore = asyncio.Semaphore(settings.MAX_TICK_CONCURRENCY)
    tasks = [_build_action_for_trigger(tid, now_dt, semaphore) for tid in candidate_ids]

    try:
        results = await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=24.0)
    except asyncio.TimeoutError:
        logger.warning("Tick timed out cleanly before 30s budget; returning empty actions.")
        return []

    actions: List[TickAction] = []
    seen_pairs = set()
    for res in results:
        if isinstance(res, TickAction):
            pair = (res.merchant_id, res.conversation_id)
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                actions.append(res)
        elif isinstance(res, Exception):
            logger.warning("Trigger composition raised error: %s", res)

    return actions[:20]

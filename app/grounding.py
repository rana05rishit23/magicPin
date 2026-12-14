from typing import Any, Dict, List, Optional, Tuple


INTERNAL_JARGON = [
    "ctr_below_peer_median",
    "high_risk_adult_cohort",
    "lapsed_soft",
    "lapsed_hard",
    "stale_posts",
    "dormant_with_vera",
    "winback_eligible",
    "perf_dip_severe",
    "perf_dip_post_expiry",
    "unverified_gbp",
    "no_active_offers",
    "above_peer_ctr",
    "above_peer_calls",
    "trigger_id",
    "suppression_key",
    "send_as",
    "merchant_id",
    "customer_id",
    "placeholder",
]


def has_customer_consent(customer: Optional[Dict[str, Any]], trigger_kind: str) -> bool:
    if not customer:
        return True
    prefs = customer.get("preferences") or {}
    consent = customer.get("consent") or {}
    if prefs.get("reminder_opt_in") is False:
        return False
    if prefs.get("channel") == "none_recorded":
        return False
    scope = consent.get("scope") or []
    if not scope:
        return False
    return True


def find_relevant_digest_item(category: Dict[str, Any], trigger: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    digest = category.get("digest") or []
    t_payload = trigger.get("payload") or {}
    target_ids = {
        t_payload.get("top_item_id"),
        t_payload.get("alert_id"),
        t_payload.get("digest_item_id"),
    }
    target_ids.discard(None)

    for item in digest:
        if item.get("id") in target_ids:
            return item

    kind = trigger.get("kind", "")
    kind_map = {
        "research_digest": "research",
        "regulation_change": "compliance",
        "cde_opportunity": "cde",
        "supply_alert": "alert",
        "category_seasonal": "seasonal",
        "competitor_opened": "compete",
    }
    desired_kind = kind_map.get(kind)
    if desired_kind:
        for item in digest:
            if item.get("kind") == desired_kind:
                return item
        return None

    return digest[0] if digest else None


def determine_salutation(category_slug: str, merchant: Dict[str, Any]) -> str:
    identity = merchant.get("identity") or {}
    owner = (identity.get("owner_first_name") or "").strip()
    biz_name = (identity.get("name") or "Team").strip()
    if category_slug == "dentists" and owner:
        if owner.lower().startswith("dr"):
            return owner
        return f"Dr. {owner}"
    return owner or biz_name


def extract_verified_facts(
    category: Dict[str, Any],
    merchant: Dict[str, Any],
    trigger: Dict[str, Any],
    customer: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    cat_slug = category.get("slug") or merchant.get("category_slug") or "unknown"
    identity = merchant.get("identity") or {}
    perf = merchant.get("performance") or {}
    peer = category.get("peer_stats") or {}
    sub = merchant.get("subscription") or {}
    offers = merchant.get("offers") or []
    active_offers = [o.get("title") for o in offers if o.get("status") == "active" and o.get("title")]
    expired_offers = [o.get("title") for o in offers if o.get("status") == "expired" and o.get("title")]
    catalog_offers = [
        o.get("title")
        for o in (category.get("offer_catalog") or [])
        if o.get("title") and o.get("type") != "percentage_discount"
    ]
    if not catalog_offers:
        catalog_offers = [o.get("title") for o in (category.get("offer_catalog") or []) if o.get("title")]

    cust_agg = merchant.get("customer_aggregate") or {}
    delta_7d = perf.get("delta_7d") or {}
    digest_item = find_relevant_digest_item(category, trigger)
    trends = category.get("trend_signals") or []
    seasonal = category.get("seasonal_beats") or []
    content_lib = category.get("patient_content_library") or []
    review_themes = merchant.get("review_themes") or []
    history = merchant.get("conversation_history") or []
    voice = category.get("voice") or {}

    taboos = list(voice.get("vocab_taboo") or voice.get("vocab_taboos") or [])
    salutation = determine_salutation(cat_slug, merchant)

    send_as = "merchant_on_behalf" if (customer is not None or trigger.get("scope") == "customer") else "vera"

    # Build quantitative peer comparison facts
    peer_comparisons: List[str] = []
    if perf.get("ctr") is not None and peer.get("avg_ctr"):
        m_ctr = round(perf["ctr"] * 100, 1)
        p_ctr = round(peer["avg_ctr"] * 100, 1)
        rel = "below" if perf["ctr"] < peer["avg_ctr"] else "above"
        peer_comparisons.append(f"Your 30d click-through rate is {m_ctr}% ({rel} the metro category average of {p_ctr}%)")
    if perf.get("views") is not None and peer.get("avg_views_30d"):
        peer_comparisons.append(f"30d views: {perf['views']} (category avg: {peer['avg_views_30d']})")
    if perf.get("calls") is not None and peer.get("avg_calls_30d"):
        peer_comparisons.append(f"30d calls: {perf['calls']} (category avg: {peer['avg_calls_30d']})")

    # Build 7d delta facts
    delta_facts: List[str] = []
    if delta_7d.get("views_pct") is not None:
        vp = int(round(delta_7d["views_pct"] * 100))
        sign = "+" if vp > 0 else ""
        delta_facts.append(f"7-day views change: {sign}{vp}%")
    if delta_7d.get("calls_pct") is not None:
        cp = int(round(delta_7d["calls_pct"] * 100))
        sign = "+" if cp > 0 else ""
        delta_facts.append(f"7-day calls change: {sign}{cp}%")

    t_payload = trigger.get("payload") or {}
    is_placeholder = bool(t_payload.get("placeholder"))

    return {
        "send_as": send_as,
        "category_slug": cat_slug,
        "category_display": category.get("display_name", cat_slug),
        "salutation": salutation,
        "voice_tone": voice.get("tone", "warm_practical"),
        "voice_register": voice.get("register", "peer"),
        "vocab_allowed": voice.get("vocab_allowed") or [],
        "vocab_taboo": taboos,
        "merchant_name": identity.get("name", "your business"),
        "owner_first_name": identity.get("owner_first_name", ""),
        "city": identity.get("city", ""),
        "locality": identity.get("locality", ""),
        "verified_gbp": identity.get("verified", True),
        "merchant_languages": identity.get("languages") or ["en"],
        "subscription": sub,
        "performance": perf,
        "peer_stats": peer,
        "peer_comparisons": peer_comparisons,
        "delta_facts": delta_facts,
        "active_offers": active_offers,
        "expired_offers": expired_offers,
        "catalog_offers": catalog_offers,
        "customer_aggregate": cust_agg,
        "review_themes": review_themes,
        "recent_history": history[-3:] if history else [],
        "trigger_id": trigger.get("id", ""),
        "trigger_kind": trigger.get("kind", ""),
        "trigger_source": trigger.get("source", ""),
        "trigger_urgency": trigger.get("urgency", 2),
        "trigger_payload": {} if is_placeholder else t_payload,
        "trigger_is_placeholder": is_placeholder,
        "suppression_key": trigger.get("suppression_key", f"{trigger.get('kind', 'msg')}:{merchant.get('merchant_id', 'm')}"),
        "digest_item": digest_item,
        "all_digest_items": (category.get("digest") or [])[:4],
        "trend_signals": trends[:3],
        "seasonal_beats": seasonal[:3],
        "patient_content": content_lib[0] if content_lib else None,
        "customer": customer,
    }

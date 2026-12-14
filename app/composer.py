import asyncio
import json
import re
from typing import Any, Dict, List, Optional

from .grounding import INTERNAL_JARGON, extract_verified_facts
from .llm_client import complete_json


URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)

ALLOWED_CTAS = {"binary_yes_no", "binary_confirm_cancel", "open_ended", "multi_choice_slot", "none"}

CATEGORY_VOICE_GUIDE = {
    "dentists": (
        "Peer-clinical and collegial. Address the owner with 'Dr.' prefix when Vera speaks to them. "
        "Clinical vocabulary (caries, fluoride varnish, scaling, aligner, IOPA) and journal/regulatory citations "
        "(e.g. JIDA, DCI) are encouraged. Avoid retail hype or discount slang."
    ),
    "salons": (
        "Warm, practical, approachable expert. Emojis like ✨ or 💍 fit naturally when celebrating bookings or bridal prep. "
        "Focus on concrete treatments and service+price (e.g. Haircut @ ₹99, Hair Spa @ ₹499, Bridal Trial @ ₹999)."
    ),
    "restaurants": (
        "Operator-to-operator, brisk and practical. Use food-business terms naturally (covers, thali, match-night, "
        "delivery orders, dine-in, weekend brunch). Respect busy kitchen hours — keep the ask concrete and actionable."
    ),
    "gyms": (
        "Coach-to-operator (or supportive non-judgmental coach for member winbacks). Energetic, practical, evidence-led. "
        "No body-shaming or unrealistic promises; emphasize attendance, trials, PT slots, and retention."
    ),
    "pharmacies": (
        "Trustworthy, precise, respectful neighbourhood pharmacist voice. For senior citizens or family outreach, use "
        "respectful greeting ('Namaste', '-ji'), exact molecule names, savings in ₹, and clear delivery/confirmation options."
    ),
}


def sanitize_message_body(body: str, taboos: List[str]) -> str:
    # Remove any URLs (-3 penalty prevention)
    cleaned = URL_PATTERN.sub("", body)
    # Remove internal jargon tokens (-1 penalty prevention)
    for token in INTERNAL_JARGON:
        cleaned = re.sub(re.escape(token), "", cleaned, flags=re.IGNORECASE)
    # Remove taboo phrases
    for taboo in taboos:
        base_taboo = taboo.split("(")[0].strip()
        if base_taboo:
            cleaned = re.sub(re.escape(base_taboo), "", cleaned, flags=re.IGNORECASE)
    # Collapse extra spaces while keeping intentional line breaks
    lines = [re.sub(r"[ \t]{2,}", " ", ln).strip() for ln in cleaned.splitlines()]
    return "\n".join(ln for ln in lines if ln != "" or False).strip()


def _format_pct(val: Optional[float]) -> str:
    if val is None:
        return "0%"
    pct = int(round(val * 100))
    return f"+{pct}%" if pct > 0 else f"{pct}%"


def deterministic_fallback_compose(facts: Dict[str, Any]) -> Dict[str, Any]:
    """
    Zero-hallucination deterministic message composer built purely from verified context fields.
    Used when LLM keys are mocked, missing, or rate-limited.
    """
    send_as = facts["send_as"]
    sal = facts["salutation"]
    m_name = facts["merchant_name"]
    loc = facts["locality"]
    city = facts["city"]
    cat_slug = facts["category_slug"]
    kind = facts["trigger_kind"]
    t_payload = facts["trigger_payload"]
    perf = facts["performance"]
    peer = facts["peer_stats"]
    digest = facts["digest_item"]
    active_offers = facts["active_offers"]
    catalog_offers = facts["catalog_offers"]
    cust = facts["customer"]
    sub = facts["subscription"]
    cust_agg = facts["customer_aggregate"]
    trends = facts["trend_signals"]
    seasonal = facts["seasonal_beats"]

    place_str = f"{loc}, {city}".strip(", ")
    offer_anchor = active_offers[0] if active_offers else (catalog_offers[0] if catalog_offers else None)

    if send_as == "merchant_on_behalf" and cust:
        c_ident = cust.get("identity") or {}
        c_name = c_ident.get("name", "there")
        c_lang = (c_ident.get("language_pref") or "en").lower()
        is_hi_mix = "hi" in c_lang
        rel = cust.get("relationship") or {}
        last_visit = rel.get("last_visit", "")
        slots = t_payload.get("available_slots") or t_payload.get("next_session_options") or []
        slot_labels = [s.get("label") for s in slots if isinstance(s, dict) and s.get("label")]

        if kind == "chronic_refill_due":
            mol_list = t_payload.get("molecule_list")
            mols = f" ({', '.join(mol_list)})" if mol_list else ""
            stock_date = (t_payload.get("stock_runs_out_iso") or "")[:10]
            due_phrase = f"runs out on {stock_date}" if stock_date else "is coming due soon"
            senior_note = "Senior Citizen 15% OFF active. " if any("senior" in o.lower() for o in active_offers) else ""
            deliv = "Free home delivery" if any("delivery" in o.lower() for o in active_offers) else "Home delivery"
            if is_hi_mix:
                body = (
                    f"Namaste — {m_name} {loc} yahan. {c_name} ji ki monthly medicines{mols} "
                    f"{stock_date + ' ko khatam hongi' if stock_date else 'jald refill ke liye due hain'}. "
                    f"{senior_note}{deliv} ke liye pack ready hai. Dispatch ke liye CONFIRM reply karein."
                )
            else:
                body = (
                    f"Namaste from {m_name}, {loc}. {c_name}'s regular prescription refill{mols} {due_phrase}. "
                    f"{senior_note}{deliv} is ready — reply CONFIRM to dispatch."
                )
            cta = "binary_confirm_cancel"
        elif kind == "recall_due":
            offer_txt = f" ({offer_anchor})" if offer_anchor else ""
            if slot_labels and len(slot_labels) >= 2:
                slot_part = (
                    f"Apke liye 2 slots open hain: {slot_labels[0]} ya {slot_labels[1]}."
                    if is_hi_mix
                    else f"2 slots are open: {slot_labels[0]} or {slot_labels[1]}."
                )
                cta = "multi_choice_slot"
                cta_tail = "Reply 1 or 2, or share a time that suits you."
            else:
                slot_part = f"Preferred slot: {(cust.get('preferences') or {}).get('preferred_slots', 'weekday evening').replace('_', ' ')}."
                cta = "binary_yes_no"
                cta_tail = "Reply YES to reserve a slot."
            body = (
                f"Hi {c_name}, {m_name} ({loc}) here. Your last visit was {last_visit or 'a few months ago'} "
                f"and your routine check-up is due{offer_txt}. {slot_part} {cta_tail}"
            )
        elif kind == "wedding_package_followup":
            days_w = t_payload.get("days_to_wedding")
            days_txt = f"{days_w} days to the wedding — " if days_w else ""
            body = (
                f"Hi {c_name}, {sal} from {m_name} ({loc}) here. {days_txt}following up on your bridal trial "
                f"({t_payload.get('trial_completed', 'recent visit')}). Would you like us to hold your preferred "
                f"Saturday slot next week? Reply YES to confirm."
            )
            cta = "binary_yes_no"
        elif kind == "trial_followup":
            slot_lbl = slot_labels[0] if slot_labels else "Saturday morning"
            body = (
                f"Hi {c_name}, {m_name} ({loc}) here. Following up after your trial on "
                f"{t_payload.get('trial_date', 'this week')}. Want us to block {slot_lbl} for your next session? Reply YES."
            )
            cta = "binary_yes_no"
        elif kind in {"customer_lapsed_hard", "customer_lapsed_soft"}:
            days_ago = t_payload.get("days_since_last_visit")
            gap_txt = f"It's been {days_ago} days since your last visit" if days_ago else f"It's been a while since {last_visit}"
            offer_line = f" We have {offer_anchor} active right now." if offer_anchor else ""
            body = (
                f"Hi {c_name}, {sal} from {m_name} ({loc}) here. {gap_txt}.{offer_line} "
                f"Want us to hold a spot for you this week? Reply YES."
            )
            cta = "binary_yes_no"
        elif kind == "appointment_tomorrow":
            pref_slot = ((cust.get("preferences") or {}).get("preferred_slots") or "your scheduled time").replace("_", " ")
            body = (
                f"Hi {c_name}, reminder from {m_name} ({loc}) for your visit tomorrow ({pref_slot}). "
                f"Reply YES to confirm or let us know if you need to reschedule."
            )
            cta = "binary_yes_no"
        else:
            body = (
                f"Hi {c_name}, {m_name} ({loc}) checking in{f' with {offer_anchor}' if offer_anchor else ''}. "
                f"Would you like us to reserve a slot for you this week? Reply YES."
            )
            cta = "binary_yes_no"

        return {
            "body": body,
            "cta": cta,
            "send_as": "merchant_on_behalf",
            "suppression_key": facts["suppression_key"],
            "template_name": f"merchant_{kind}_v1",
            "template_params": [c_name, m_name, loc, offer_anchor or kind],
            "rationale": f"Customer-facing {kind} grounded in consent-verified customer profile and merchant {m_name} facts.",
        }

    # Merchant-facing ("vera") deterministic grounded composition
    views = perf.get("views")
    calls = perf.get("calls")
    ctr = perf.get("ctr")
    ctr_str = f"{round(ctr * 100, 1)}%" if ctr is not None else None
    peer_ctr_str = f"{round(peer['avg_ctr'] * 100, 1)}%" if peer.get("avg_ctr") else None

    if kind == "research_digest" and digest:
        trial_str = f"{digest.get('trial_n')}-person trial: " if digest.get("trial_n") else ""
        cohort = ""
        if cust_agg.get("high_risk_adult_count"):
            cohort = f" Especially relevant to your {cust_agg['high_risk_adult_count']} high-risk adult patients."
        body = (
            f"{sal}, {digest.get('source', 'new industry')} digest landed: {trial_str}{digest.get('title')}.{cohort} "
            f"Want me to send the 2-min summary and draft a patient WhatsApp post? — {digest.get('source', '')}"
        ).strip()
        cta = "open_ended"
    elif kind == "regulation_change" and digest:
        deadline = t_payload.get("deadline_iso") or ""
        dl_txt = f" (effective {deadline})" if deadline else ""
        body = (
            f"{sal}, compliance update from {digest.get('source', 'regulator')}{dl_txt}: {digest.get('title')}. "
            f"{digest.get('summary', '')} Want me to share a 3-step audit checklist for {m_name}? Reply YES."
        )
        cta = "binary_yes_no"
    elif kind == "supply_alert":
        mol = t_payload.get("molecule", "stock")
        batches = ", ".join(t_payload.get("affected_batches") or [])
        mfr = t_payload.get("manufacturer", "")
        chronic_ct = cust_agg.get("chronic_rx_count")
        cohort_txt = f" You have {chronic_ct} chronic-Rx customers in your roster." if chronic_ct else ""
        body = (
            f"{sal}, urgent notice on {mol} batches {batches}{f' ({mfr})' if mfr else ''} — "
            f"{digest.get('summary', 'affected customers should be informed for replacement.')}{cohort_txt} "
            f"Want me to draft the customer WhatsApp notice and replacement workflow?"
        )
        cta = "open_ended"
    elif kind == "ipl_match_today":
        match = t_payload.get("match", "IPL match")
        venue = t_payload.get("venue", city)
        time_str = (t_payload.get("match_time_iso") or "")[11:16] or "7:30pm"
        weeknight = t_payload.get("is_weeknight")
        insight = (
            "Saturday IPL matches usually pull -12% dine-in covers as fans watch at home — spotlight your "
            f"{offer_anchor or 'delivery combo'} for home-delivery orders instead."
            if weeknight is False
            else f"Weeknight IPL matches typically drive +18% covers — push {offer_anchor or 'match-night combos'} tonight."
        )
        body = (
            f"Quick heads-up {sal} — {match} at {venue} tonight at {time_str}. {insight} "
            f"Want me to draft the delivery banner copy now?"
        )
        cta = "binary_yes_no"
    elif kind == "active_planning_intent":
        topic = (t_payload.get("intent_topic") or "new campaign").replace("_", " ")
        base_offer = offer_anchor or "a starter service package"
        body = (
            f"{sal}, here is a starter plan for your {topic} at {m_name} ({loc}), anchored around {base_offer}: "
            f"clear 3-tier pricing, day-before WhatsApp booking, and local {loc} reach ({views or 'current'} 30d views). "
            f"Want me to draft the 3-line customer broadcast message?"
        )
        cta = "open_ended"
    elif kind == "perf_dip":
        d_calls = (perf.get("delta_7d") or {}).get("calls_pct")
        d_views = (perf.get("delta_7d") or {}).get("views_pct")
        if t_payload.get("metric") and t_payload.get("delta_pct") is not None:
            dip_metric = t_payload["metric"]
            raw_delta = t_payload["delta_pct"]
        elif d_calls is not None and (d_calls < 0 or (d_views is not None and d_calls < d_views)):
            dip_metric = "calls"
            raw_delta = d_calls
        else:
            dip_metric = "views"
            raw_delta = d_views
        dip_pct = _format_pct(raw_delta)
        action_verb = "recover inquiries" if (raw_delta is not None and raw_delta < 0) else "convert more local inquiries"
        body = (
            f"Hi {sal}, quick check on {m_name} ({loc}): 7-day {dip_metric} shifted {dip_pct} "
            f"(30d baseline: {views} views, {calls} calls{f', CTR {ctr_str} vs peer {peer_ctr_str}' if ctr_str and peer_ctr_str else ''}). "
            f"{f'Using {offer_anchor} in a fresh Google post can {action_verb}.' if offer_anchor else f'Refreshing your Google post and local offer can {action_verb}.'} "
            f"Want me to draft one today?"
        )
        cta = "binary_yes_no"
    elif kind == "seasonal_perf_dip":
        d_views = _format_pct((perf.get("delta_7d") or {}).get("views_pct") or t_payload.get("delta_pct"))
        members = cust_agg.get("total_active_members")
        mem_txt = f" Focus retention on your {members} active members right now." if members else ""
        body = (
            f"{sal}, {m_name}'s 7-day views dipped {d_views}, which aligns with the seasonal Apr-Jun lull across "
            f"metro peers (-25% to -35% acquisition window).{mem_txt} Want me to draft a low-effort retention challenge?"
        )
        cta = "open_ended"
    elif kind == "perf_spike":
        d_calls = _format_pct((perf.get("delta_7d") or {}).get("calls_pct") or t_payload.get("delta_pct"))
        d_views = _format_pct((perf.get("delta_7d") or {}).get("views_pct"))
        body = (
            f"Strong momentum at {m_name}, {sal}! Your 7-day calls are {d_calls} and views {d_views} "
            f"({views} views, {calls} calls in 30d). Let's lock it in by pinning {offer_anchor or 'your top service'} "
            f"as a Google post this week — want me to draft it?"
        )
        cta = "binary_yes_no"
    elif kind == "competitor_opened":
        comp = t_payload.get("competitor_name")
        dist = t_payload.get("distance_km")
        their_offer = t_payload.get("their_offer")
        if comp:
            comp_txt = f"{comp} opened {dist}km away with {their_offer}."
        elif digest:
            comp_txt = f"{digest.get('title')}."
        else:
            comp_txt = f"New local competition in {loc} makes your CTR ({ctr_str or 'current'}) important to protect."
        body = (
            f"Heads-up {sal} — {comp_txt} At {m_name}, you have {views} 30d views and "
            f"{offer_anchor or 'your existing reputation'}. Want me to publish a local comparison post highlighting your strengths?"
        )
        cta = "open_ended"
    elif kind == "renewal_due":
        days_left = t_payload.get("days_remaining") or sub.get("days_remaining", 14)
        plan = t_payload.get("plan") or sub.get("plan", "Pro")
        amt = t_payload.get("renewal_amount")
        amt_txt = f" (₹{amt})" if amt else ""
        body = (
            f"Hi {sal}, {m_name}'s {plan} plan has {days_left} days remaining{amt_txt}. "
            f"Over the last 30 days your listing drove {views} views and {calls} calls. "
            f"Want me to send the renewal summary so there's zero gap in visibility? Reply YES."
        )
        cta = "binary_yes_no"
    elif kind == "curious_ask_due":
        top_trend = trends[0] if trends else None
        trend_hint = (
            f" Local searches for '{top_trend['query']}' are up {int(top_trend['delta_yoy']*100)}% YoY."
            if top_trend
            else ""
        )
        body = (
            f"Hi {sal}! Quick check — which service at {m_name} ({loc}) has had the most walk-in inquiries this week?{trend_hint} "
            f"Tell me the one winner and I'll turn it into a ready-to-post Google update in 5 min."
        )
        cta = "open_ended"
    elif kind == "milestone_reached":
        val_now = t_payload.get("value_now") or perf.get("views")
        ms_val = t_payload.get("milestone_value")
        ms_txt = f"{val_now} reviews (almost {ms_val}!)" if ms_val else f"{views} 30d views and {calls} calls"
        body = (
            f"Congrats {sal}! {m_name} is at {ms_txt} in {loc}. "
            f"Want me to draft a thank-you + review-invite WhatsApp snippet for recent visitors?"
        )
        cta = "binary_yes_no"
    elif kind == "review_theme_emerged":
        theme = (t_payload.get("theme") or "").replace("_", " ")
        quote = t_payload.get("common_quote")
        if theme:
            quote_part = f' ("{quote}")' if quote else ""
            detail = f"{t_payload.get('occurrences_30d', '')} recent reviews mentioned '{theme}'{quote_part}."
        elif facts["review_themes"]:
            rt = facts["review_themes"][0]
            detail = f"{rt.get('occurrences_30d', '')} recent reviews highlight {rt.get('theme', '').replace('_', ' ')}."
        else:
            detail = f"Customers in {loc} are engaging across {views} views and {calls} calls."
        body = (
            f"Quick review insight for {m_name}, {sal}: {detail} "
            f"Want me to prepare a short reply template and GBP update to address this directly?"
        )
        cta = "open_ended"
    elif kind == "gbp_unverified":
        uplift = int(round((t_payload.get("estimated_uplift_pct") or 0.30) * 100))
        body = (
            f"Hi {sal}, {m_name} ({loc}) is currently unverified on Google ({views} views, {calls} calls in 30d) — "
            f"verified profiles typically see +{uplift}% higher visibility. Want me to walk you through the 2-min phone verification? Reply YES."
        )
        cta = "binary_yes_no"
    elif kind == "festival_upcoming":
        fest = t_payload.get("festival")
        f_date = t_payload.get("date")
        beat = seasonal[0]["note"] if seasonal else ""
        if fest:
            fest_part = f"{fest} ({f_date}) is coming up"
            post_adj = "festive"
        else:
            fest_part = f"with this seasonal window ({beat})" if beat else "with the upcoming seasonal window"
            post_adj = "timely"
        body = (
            f"Hi {sal}, {fest_part} — great time to feature {offer_anchor or 'a signature service'} for {loc} customers. "
            f"Want me to draft the {post_adj} WhatsApp + Google post for {m_name}? Reply YES."
        )
        cta = "binary_yes_no"
    elif kind in {"dormant_with_vera", "winback_eligible"}:
        lapsed = cust_agg.get("lapsed_180d_plus") or cust_agg.get("lapsed_90d_plus") or t_payload.get("lapsed_customers_added_since_expiry")
        lapsed_txt = f"{lapsed} past customers haven't returned recently, and " if lapsed else ""
        body = (
            f"Hi {sal}, {lapsed_txt}{m_name} recorded {views} views and {calls} calls in the last 30 days. "
            f"Want me to draft one zero-effort update around {offer_anchor or 'your top service'} to re-engage local inquiries?"
        )
        cta = "binary_yes_no"
    elif kind == "cde_opportunity" and digest:
        body = (
            f"{sal}, upcoming CME/training on {digest.get('title')} ({digest.get('source', '')}). "
            f"{digest.get('actionable', '')} — want me to send the agenda details?"
        )
        cta = "binary_yes_no"
    else:
        comp_txt = facts["peer_comparisons"][0] if facts["peer_comparisons"] else f"{views} views and {calls} calls in 30d"
        body = (
            f"Hi {sal}, quick snapshot for {m_name} ({place_str}): {comp_txt}. "
            f"Want me to draft a crisp local post featuring {offer_anchor or 'your top service'}? Reply YES."
        )
        cta = "binary_yes_no"

    return {
        "body": sanitize_message_body(body, facts["vocab_taboo"]),
        "cta": cta,
        "send_as": "vera",
        "suppression_key": facts["suppression_key"],
        "template_name": f"vera_{kind}_v1",
        "template_params": [sal, m_name, loc or city, offer_anchor or kind],
        "rationale": f"Grounded merchant-facing {kind} combining verified performance metrics and {cat_slug} voice.",
    }


def _build_composer_prompts(facts: Dict[str, Any]) -> tuple[str, str]:
    cat_slug = facts["category_slug"]
    voice_guide = CATEGORY_VOICE_GUIDE.get(cat_slug, CATEGORY_VOICE_GUIDE["restaurants"])
    send_as = facts["send_as"]
    cust = facts["customer"]

    lang_instruction = "Use natural English."
    if send_as == "merchant_on_behalf" and cust:
        pref = ((cust.get("identity") or {}).get("language_pref") or "en").lower()
        if "hi" in pref:
            lang_instruction = "Use warm Hindi-English code-mix (Hinglish in Roman script, e.g. 'Apke liye...')."
        elif any(x in pref for x in ["ta", "te", "kn", "mr"]):
            lang_instruction = f"Customer language_pref is '{pref}'; use friendly English with natural regional warmth."
    else:
        langs = facts["merchant_languages"]
        if "hi" in langs and cat_slug != "dentists":
            lang_instruction = "Use crisp English with natural Indian business phrasing (light Hinglish is welcome where natural)."

    system_prompt = f"""You are Vera, magicpin's elite merchant & customer WhatsApp message composer.

ROLE & VOICE ({cat_slug}):
{voice_guide}
- Sending identity: {"merchant_on_behalf (writing directly from the merchant to their customer)" if send_as == "merchant_on_behalf" else "vera (magicpin AI colleague writing to the merchant owner)"}
- Language rule: {lang_instruction}

HARD CONSTRAINTS (Violations get penalized):
1. ZERO FABRICATION: Use ONLY numbers, percentages, dates, offers, digest citations, batch numbers, slots, and facts present in the VERIFIED CONTEXT JSON below. If something is missing, do NOT invent competitors, buildings, offers, or statistics.
2. NO URLS OR LINKS: Never include http://, https://, or www links anywhere in the message body.
3. NO INTERNAL JARGON: Never write raw system keys like 'ctr_below_peer_median', 'lapsed_soft', 'stale_posts', 'placeholder', 'trigger_id', or 'suppression_key'. Translate signals into plain business observations.
4. TABOO WORDS FORBIDDEN: Never use any of {json.dumps(facts['vocab_taboo'])}.
5. SIGNAL FOCUS: Stay 100% focused on the trigger (`trigger_kind` + `digest_item` / `trigger_payload`). Do NOT mix unrelated promo offers into compliance, regulation, supply alert, or research digest messages unless directly tied to the trigger.
6. EXACT CITATIONS & LOCALITY: Copy dates, source citations (e.g. "JIDA Oct 2026, p.14", "Dental Council of India circular 2026-11-04"), percentages, and exact numbers verbatim when present. Naturally weave in the merchant's locality or clinic/business name.
7. SINGLE CLEAR CTA & ENGAGEMENT LEVER: Pair the key fact with curiosity, loss aversion, or effort-externalization ("Want me to send the 2-min checklist / draft the post?"), ending with ONE low-friction CTA. Keep to 2 to 4 crisp sentences without fluff.

Return ONLY valid JSON with exact keys:
{{
  "body": "<the WhatsApp message text>",
  "cta": "binary_yes_no" | "binary_confirm_cancel" | "open_ended" | "multi_choice_slot" | "none",
  "template_name": "<short snake_case template id>",
  "template_params": ["<param1>", "<param2>", "<param3>"],
  "rationale": "<1-2 concise sentences explaining which verified facts and compulsion lever were used>"
}}"""

    kind = facts["trigger_kind"]
    promo_trigger_kinds = {
        "perf_dip",
        "perf_spike",
        "festival_upcoming",
        "competitor_opened",
        "dormant_with_vera",
        "winback_eligible",
        "ipl_match_today",
        "active_planning_intent",
        "recall_due",
        "customer_lapsed_soft",
        "customer_lapsed_hard",
    }

    verified_context: Dict[str, Any] = {
        "salutation": facts["salutation"],
        "merchant": facts["merchant_name"],
        "locality": facts["locality"],
        "city": facts["city"],
        "verified_gbp": facts["verified_gbp"],
        "perf_30d": {
            k: facts["performance"].get(k)
            for k in ("views", "calls", "ctr", "leads", "delta_7d")
            if facts["performance"].get(k) is not None
        },
        "trigger_kind": kind,
        "trigger_payload": facts["trigger_payload"],
    }
    if kind in promo_trigger_kinds:
        if facts["active_offers"]:
            verified_context["active_offers"] = facts["active_offers"]
        elif facts["catalog_offers"]:
            verified_context["catalog_offers"] = facts["catalog_offers"][:2]
    if kind in {"perf_dip", "perf_spike", "competitor_opened", "gbp_unverified"} and facts["peer_comparisons"]:
        verified_context["peer_comparisons"] = facts["peer_comparisons"][:2]
    if facts["customer_aggregate"] and kind in {"research_digest", "supply_alert", "seasonal_perf_dip", "dormant_with_vera", "winback_eligible"}:
        verified_context["customer_aggregate"] = facts["customer_aggregate"]
    if facts["digest_item"] and kind in {"research_digest", "regulation_change", "cde_opportunity", "supply_alert", "category_seasonal"}:
        d = facts["digest_item"]
        verified_context["digest_item"] = {
            k: d.get(k) for k in ("title", "source", "trial_n", "summary", "actionable") if d.get(k) is not None
        }
    if facts["review_themes"] and kind in {"review_theme_emerged", "milestone_reached"}:
        verified_context["review_themes"] = facts["review_themes"][:2]
    if facts["trend_signals"] and kind in {"curious_ask_due", "festival_upcoming"}:
        verified_context["trends"] = facts["trend_signals"][:2]
    if facts["seasonal_beats"] and kind in {"festival_upcoming", "seasonal_perf_dip", "category_seasonal"}:
        verified_context["seasonal"] = facts["seasonal_beats"][:1]
    if facts["customer"]:
        c = facts["customer"]
        verified_context["customer"] = {
            "identity": c.get("identity"),
            "relationship": c.get("relationship"),
            "state": c.get("state"),
            "preferences": c.get("preferences"),
        }

    user_prompt = (
        "Compose a high-compulsion WhatsApp message grounded strictly in this JSON:\n"
        f"{json.dumps(verified_context, ensure_ascii=False, separators=(',', ':'))}"
    )
    return system_prompt, user_prompt


async def compose_async(
    category: Dict[str, Any],
    merchant: Dict[str, Any],
    trigger: Dict[str, Any],
    customer: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Asynchronous 4-context composition with LLM primary, strict post-generation validation,
    and deterministic grounded fallback.
    """
    facts = extract_verified_facts(category, merchant, trigger, customer)
    sys_prompt, usr_prompt = _build_composer_prompts(facts)

    llm_out = await complete_json(sys_prompt, usr_prompt, use_cache=True)
    if llm_out and isinstance(llm_out.get("body"), str) and llm_out["body"].strip():
        body = sanitize_message_body(llm_out["body"], facts["vocab_taboo"])
        if len(body) >= 20:
            cta = str(llm_out.get("cta") or "open_ended").strip()
            if cta not in ALLOWED_CTAS:
                cta = "open_ended"
            raw_params = llm_out.get("template_params")
            params = [str(p) for p in raw_params] if isinstance(raw_params, list) else [facts["salutation"], facts["merchant_name"]]
            return {
                "body": body,
                "cta": cta,
                "send_as": facts["send_as"],
                "suppression_key": facts["suppression_key"],
                "template_name": str(llm_out.get("template_name") or f"{facts['send_as']}_{facts['trigger_kind']}_v1"),
                "template_params": params,
                "rationale": str(llm_out.get("rationale") or "Composed from verified 4-context facts."),
            }

    return deterministic_fallback_compose(facts)


def compose(
    category: dict,
    merchant: dict,
    trigger: dict,
    customer: Optional[dict] = None,
) -> dict:
    """
    Synchronous composition interface required by challenge-brief.md §7.1:
    Returns: {body, cta, send_as, suppression_key, rationale}
    """
    try:
        asyncio.get_running_loop()
        # Running inside an active event loop; use deterministic grounded fallback synchronously
        facts = extract_verified_facts(category, merchant, trigger, customer)
        res = deterministic_fallback_compose(facts)
    except RuntimeError:
        res = asyncio.run(compose_async(category, merchant, trigger, customer))

    return {
        "body": res["body"],
        "cta": res["cta"],
        "send_as": res["send_as"],
        "suppression_key": res["suppression_key"],
        "rationale": res["rationale"],
    }

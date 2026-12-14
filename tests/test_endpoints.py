import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from bot import app, compose


DATASET_DIR = Path(__file__).resolve().parent.parent / "dataset"


@pytest.fixture(autouse=True)
def reset_state():
    with TestClient(app) as client:
        client.post("/v1/teardown")
        yield client
        client.post("/v1/teardown")


def _load_seed_fixtures():
    dentists = json.loads((DATASET_DIR / "categories" / "dentists.json").read_text(encoding="utf-8"))
    pharmacies = json.loads((DATASET_DIR / "categories" / "pharmacies.json").read_text(encoding="utf-8"))
    merchants = {
        m["merchant_id"]: m
        for m in json.loads((DATASET_DIR / "merchants_seed.json").read_text(encoding="utf-8"))["merchants"]
    }
    customers = {
        c["customer_id"]: c
        for c in json.loads((DATASET_DIR / "customers_seed.json").read_text(encoding="utf-8"))["customers"]
    }
    triggers = {
        t["id"]: t
        for t in json.loads((DATASET_DIR / "triggers_seed.json").read_text(encoding="utf-8"))["triggers"]
    }
    return dentists, pharmacies, merchants, customers, triggers


def test_healthz_and_metadata(reset_state: TestClient):
    r_h = reset_state.get("/v1/healthz")
    assert r_h.status_code == 200
    h = r_h.json()
    assert h["status"] == "ok"
    assert h["contexts_loaded"] == {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}

    r_m = reset_state.get("/v1/metadata")
    assert r_m.status_code == 200
    m = r_m.json()
    assert m["contact_email"] == "rishit.rana.ug23@nsut.ac.in"
    assert isinstance(m["team_members"], list) and len(m["team_members"]) == 1


def test_context_push_idempotency_and_versioning(reset_state: TestClient):
    dentists, _, merchants, _, _ = _load_seed_fixtures()

    bad = reset_state.post(
        "/v1/context",
        json={"scope": "unknown", "context_id": "x", "version": 1, "payload": {}, "delivered_at": "2026-04-26T10:00:00Z"},
    )
    assert bad.status_code == 400
    assert bad.json()["reason"] == "invalid_scope"

    ok1 = reset_state.post(
        "/v1/context",
        json={"scope": "category", "context_id": "dentists", "version": 1, "payload": dentists, "delivered_at": "2026-04-26T10:00:00Z"},
    )
    assert ok1.status_code == 200
    assert ok1.json()["accepted"] is True

    # Same version re-pushed -> 409 stale_version
    dup = reset_state.post(
        "/v1/context",
        json={"scope": "category", "context_id": "dentists", "version": 1, "payload": dentists, "delivered_at": "2026-04-26T10:01:00Z"},
    )
    assert dup.status_code == 409
    assert dup.json()["reason"] == "stale_version"
    assert dup.json()["current_version"] == 1

    # Higher version -> 200 replaces
    ok2 = reset_state.post(
        "/v1/context",
        json={"scope": "category", "context_id": "dentists", "version": 2, "payload": dentists, "delivered_at": "2026-04-26T10:02:00Z"},
    )
    assert ok2.status_code == 200
    assert ok2.json()["accepted"] is True

    m_resp = reset_state.post(
        "/v1/context",
        json={
            "scope": "merchant",
            "context_id": "m_001_drmeera_dentist_delhi",
            "version": 1,
            "payload": merchants["m_001_drmeera_dentist_delhi"],
            "delivered_at": "2026-04-26T10:02:00Z",
        },
    )
    assert m_resp.status_code == 200

    h = reset_state.get("/v1/healthz").json()
    assert h["contexts_loaded"]["category"] == 1
    assert h["contexts_loaded"]["merchant"] == 1


def test_tick_merchant_and_customer_grounding_and_suppression(reset_state: TestClient):
    dentists, _, merchants, customers, triggers = _load_seed_fixtures()
    reset_state.post("/v1/context", json={"scope": "category", "context_id": "dentists", "version": 1, "payload": dentists})
    reset_state.post("/v1/context", json={"scope": "merchant", "context_id": "m_001_drmeera_dentist_delhi", "version": 1, "payload": merchants["m_001_drmeera_dentist_delhi"]})
    reset_state.post("/v1/context", json={"scope": "customer", "context_id": "c_001_priya_for_m001", "version": 1, "payload": customers["c_001_priya_for_m001"]})
    reset_state.post("/v1/context", json={"scope": "trigger", "context_id": "trg_001_research_digest_dentists", "version": 1, "payload": triggers["trg_001_research_digest_dentists"]})
    reset_state.post("/v1/context", json={"scope": "trigger", "context_id": "trg_003_recall_due_priya", "version": 1, "payload": triggers["trg_003_recall_due_priya"]})

    tick_resp = reset_state.post(
        "/v1/tick",
        json={
            "now": "2026-04-26T10:35:00Z",
            "available_triggers": ["trg_001_research_digest_dentists", "trg_003_recall_due_priya"],
        },
    )
    assert tick_resp.status_code == 200
    actions = tick_resp.json()["actions"]
    assert len(actions) == 2

    by_trg = {a["trigger_id"]: a for a in actions}
    a_mer = by_trg["trg_001_research_digest_dentists"]
    assert a_mer["send_as"] == "vera"
    assert "Dr. Meera" in a_mer["body"]
    assert "http" not in a_mer["body"].lower()
    assert "ctr_below_peer_median" not in a_mer["body"]

    a_cust = by_trg["trg_003_recall_due_priya"]
    assert a_cust["send_as"] == "merchant_on_behalf"
    assert a_cust["customer_id"] == "c_001_priya_for_m001"
    assert "Priya" in a_cust["body"]

    # Second tick with same suppression keys -> suppressed
    tick_resp_2 = reset_state.post(
        "/v1/tick",
        json={
            "now": "2026-04-26T10:40:00Z",
            "available_triggers": ["trg_001_research_digest_dentists", "trg_003_recall_due_priya"],
        },
    )
    assert tick_resp_2.json()["actions"] == []


def test_tick_handles_wallclock_seed_dates_and_recent_expiry(reset_state: TestClient):
    dentists, _, merchants, _, triggers = _load_seed_fixtures()
    reset_state.post("/v1/context", json={"scope": "category", "context_id": "dentists", "version": 1, "payload": dentists})
    reset_state.post("/v1/context", json={"scope": "merchant", "context_id": "m_001_drmeera_dentist_delhi", "version": 1, "payload": merchants["m_001_drmeera_dentist_delhi"]})

    # Recently expired trigger (1 hour ago in test window) should be skipped
    recent_exp = dict(triggers["trg_001_research_digest_dentists"])
    recent_exp["id"] = "trg_recent_exp"
    recent_exp["suppression_key"] = "recent_exp_key"
    recent_exp["expires_at"] = "2026-04-26T09:00:00Z"
    reset_state.post("/v1/context", json={"scope": "trigger", "context_id": "trg_recent_exp", "version": 1, "payload": recent_exp})

    res_exp = reset_state.post("/v1/tick", json={"now": "2026-04-26T10:00:00Z", "available_triggers": ["trg_recent_exp"]})
    assert res_exp.json()["actions"] == []

    # Historical seed trigger evaluated with current wall-clock time (>7d after seed) still composes
    reset_state.post("/v1/context", json={"scope": "trigger", "context_id": "trg_001_research_digest_dentists", "version": 1, "payload": triggers["trg_001_research_digest_dentists"]})
    res_wall = reset_state.post("/v1/tick", json={"now": "2026-12-14T18:48:00Z", "available_triggers": ["trg_001_research_digest_dentists"]})
    assert len(res_wall.json()["actions"]) == 1


def test_consent_block_on_unopted_customer(reset_state: TestClient):
    _, pharmacies, merchants, customers, triggers = _load_seed_fixtures()
    reset_state.post("/v1/context", json={"scope": "category", "context_id": "pharmacies", "version": 1, "payload": pharmacies})
    reset_state.post("/v1/context", json={"scope": "merchant", "context_id": "m_010_sunrisepharm_pharmacy_lucknow", "version": 1, "payload": merchants["m_010_sunrisepharm_pharmacy_lucknow"]})
    reset_state.post("/v1/context", json={"scope": "customer", "context_id": "c_015_anonymous_for_m010", "version": 1, "payload": customers["c_015_anonymous_for_m010"]})

    unconsented_trg = {
        "id": "trg_unconsented",
        "scope": "customer",
        "kind": "recall_due",
        "source": "internal",
        "merchant_id": "m_010_sunrisepharm_pharmacy_lucknow",
        "customer_id": "c_015_anonymous_for_m010",
        "payload": {},
        "urgency": 3,
        "suppression_key": "test:unconsented",
        "expires_at": "2026-12-30T00:00:00Z",
    }
    reset_state.post("/v1/context", json={"scope": "trigger", "context_id": "trg_unconsented", "version": 1, "payload": unconsented_trg})

    res = reset_state.post("/v1/tick", json={"now": "2026-04-26T10:35:00Z", "available_triggers": ["trg_unconsented"]})
    assert res.status_code == 200
    assert res.json()["actions"] == []


def test_reply_auto_reply_hell(reset_state: TestClient):
    canned = "Thank you for contacting us! Our team will respond shortly."
    r1 = reset_state.post("/v1/reply", json={"conversation_id": "conv_auto_1", "merchant_id": "m_001_drmeera_dentist_delhi", "from_role": "merchant", "message": canned, "turn_number": 2}).json()
    assert r1["action"] == "send"
    r2 = reset_state.post("/v1/reply", json={"conversation_id": "conv_auto_2", "merchant_id": "m_001_drmeera_dentist_delhi", "from_role": "merchant", "message": canned, "turn_number": 3}).json()
    assert r2["action"] == "wait"
    r3 = reset_state.post("/v1/reply", json={"conversation_id": "conv_auto_3", "merchant_id": "m_001_drmeera_dentist_delhi", "from_role": "merchant", "message": canned, "turn_number": 4}).json()
    assert r3["action"] == "end"


def test_reply_intent_transition_hostile_and_off_topic(reset_state: TestClient):
    dentists, _, merchants, _, _ = _load_seed_fixtures()
    reset_state.post("/v1/context", json={"scope": "category", "context_id": "dentists", "version": 1, "payload": dentists})
    reset_state.post("/v1/context", json={"scope": "merchant", "context_id": "m_001_drmeera_dentist_delhi", "version": 1, "payload": merchants["m_001_drmeera_dentist_delhi"]})

    # Intent transition -> action mode, no qualifying phrases
    intent = reset_state.post(
        "/v1/reply",
        json={"conversation_id": "conv_intent", "merchant_id": "m_001_drmeera_dentist_delhi", "from_role": "merchant", "message": "Ok lets do it. Whats next?", "turn_number": 2},
    ).json()
    assert intent["action"] == "send"
    body_low = intent["body"].lower()
    assert any(w in body_low for w in ["done", "sending", "draft", "here", "confirm", "proceed", "next"])
    assert not any(q in body_low for q in ["would you", "do you", "can you tell", "what if", "how about"])

    # Off-topic curveball -> politely deflect back
    curve = reset_state.post(
        "/v1/reply",
        json={"conversation_id": "conv_curve", "merchant_id": "m_001_drmeera_dentist_delhi", "from_role": "merchant", "message": "Btw can you also help me file my GST this month?", "turn_number": 2},
    ).json()
    assert curve["action"] == "send"
    assert any(w in curve["body"].lower() for w in ["outside", "specialist", "ca", "cannot", "can't", "unable", "leave", "focus"])

    # Hostile -> immediate end
    hostile = reset_state.post(
        "/v1/reply",
        json={"conversation_id": "conv_hostile", "merchant_id": "m_001_drmeera_dentist_delhi", "from_role": "merchant", "message": "Stop messaging me. This is useless spam.", "turn_number": 2},
    ).json()
    assert hostile["action"] == "end"


def test_standalone_compose_function():
    dentists, _, merchants, _, triggers = _load_seed_fixtures()
    out = compose(dentists, merchants["m_001_drmeera_dentist_delhi"], triggers["trg_001_research_digest_dentists"], None)
    assert set(["body", "cta", "send_as", "suppression_key", "rationale"]).issubset(out.keys())
    assert out["send_as"] == "vera"
    assert "Dr. Meera" in out["body"]

import asyncio
import copy
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Set, Tuple


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def parse_iso_dt(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        normalized = value.strip()
        if normalized.endswith("Z"):
            normalized = normalized[:-1] + "+00:00"
        dt = datetime.fromisoformat(normalized)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


@dataclass
class ConversationState:
    conversation_id: str
    merchant_id: str
    customer_id: Optional[str] = None
    trigger_id: Optional[str] = None
    send_as: str = "vera"
    trigger_kind: Optional[str] = None
    trigger_topic: Optional[str] = None
    status: str = "active"  # active | waiting | ended
    wait_until: Optional[datetime] = None
    auto_reply_streak: int = 0
    turns: List[Dict[str, Any]] = field(default_factory=list)
    bot_bodies: List[str] = field(default_factory=list)
    intent_committed: bool = False


class BotStore:
    """Thread/async-safe stateful store for contexts, conversations, and suppression state."""

    def __init__(self) -> None:
        self.started_at: float = time.time()
        self._lock = asyncio.Lock()
        self.contexts: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self.conversations: Dict[str, ConversationState] = {}
        self.suppressed_keys: Set[str] = set()
        self.opted_out_merchants: Set[str] = set()
        self.merchant_wait_until: Dict[str, datetime] = {}
        self.merchant_auto_reply_streak: Dict[str, Tuple[str, int]] = {}
        self.used_conversation_ids: Set[str] = set()
        self.merchant_last_touched_at: Dict[str, datetime] = {}

    async def push_context(
        self, scope: str, context_id: str, version: int, payload: Dict[str, Any], delivered_at: Optional[str]
    ) -> Tuple[int, Dict[str, Any]]:
        async with self._lock:
            key = (scope, context_id)
            cur = self.contexts.get(key)
            if cur is not None and version <= cur["version"]:
                return 409, {
                    "accepted": False,
                    "reason": "stale_version",
                    "current_version": cur["version"],
                }

            stored_at = utc_now_iso()
            self.contexts[key] = {
                "version": version,
                "payload": copy.deepcopy(payload),
                "delivered_at": delivered_at,
                "stored_at": stored_at,
            }
            return 200, {
                "accepted": True,
                "ack_id": f"ack_{context_id}_v{version}",
                "stored_at": stored_at,
            }

    async def get_context(self, scope: str, context_id: str) -> Optional[Dict[str, Any]]:
        async with self._lock:
            entry = self.contexts.get((scope, context_id))
            return copy.deepcopy(entry["payload"]) if entry else None

    async def get_contexts_count(self) -> Dict[str, int]:
        async with self._lock:
            counts = {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
            for (scope, _), _ in self.contexts.items():
                counts[scope] = counts.get(scope, 0) + 1
            return counts

    async def list_trigger_ids(self) -> List[str]:
        async with self._lock:
            return [cid for (scope, cid) in self.contexts.keys() if scope == "trigger"]

    async def is_suppressed(self, suppression_key: str, merchant_id: str, now_dt: Optional[datetime]) -> bool:
        async with self._lock:
            if suppression_key and suppression_key in self.suppressed_keys:
                return True
            if merchant_id in self.opted_out_merchants:
                return True
            wait_dt = self.merchant_wait_until.get(merchant_id)
            if wait_dt and now_dt and now_dt < wait_dt:
                return True
            return False

    async def mark_action_sent(
        self,
        conversation_id: str,
        merchant_id: str,
        customer_id: Optional[str],
        trigger_id: str,
        send_as: str,
        trigger_kind: Optional[str],
        body: str,
        suppression_key: str,
        now_dt: Optional[datetime],
    ) -> None:
        async with self._lock:
            if suppression_key:
                self.suppressed_keys.add(suppression_key)
            self.used_conversation_ids.add(conversation_id)
            if now_dt:
                self.merchant_last_touched_at[merchant_id] = now_dt
            conv = ConversationState(
                conversation_id=conversation_id,
                merchant_id=merchant_id,
                customer_id=customer_id,
                trigger_id=trigger_id,
                send_as=send_as,
                trigger_kind=trigger_kind,
                status="active",
                turns=[{"from": send_as, "body": body, "ts": utc_now_iso()}],
                bot_bodies=[body],
            )
            self.conversations[conversation_id] = conv

    async def allocate_conversation_id(self, merchant_id: str, trigger_id: str) -> str:
        async with self._lock:
            base = f"conv_{merchant_id[:18]}_{trigger_id[:22]}"
            candidate = base
            idx = 2
            while candidate in self.used_conversation_ids or candidate in self.conversations:
                candidate = f"{base}_{idx}"
                idx += 1
            self.used_conversation_ids.add(candidate)
            return candidate

    async def get_or_create_conversation(
        self,
        conversation_id: str,
        merchant_id: Optional[str],
        customer_id: Optional[str],
        from_role: str,
        message: str,
        received_at: Optional[str],
    ) -> ConversationState:
        async with self._lock:
            conv = self.conversations.get(conversation_id)
            if conv is None:
                resolved_mid = merchant_id or "unknown_merchant"
                conv = ConversationState(
                    conversation_id=conversation_id,
                    merchant_id=resolved_mid,
                    customer_id=customer_id,
                )
                self.conversations[conversation_id] = conv
            elif merchant_id and conv.merchant_id == "unknown_merchant":
                conv.merchant_id = merchant_id

            conv.turns.append({
                "from": from_role,
                "body": message,
                "ts": received_at or utc_now_iso(),
            })
            return copy.deepcopy(conv)

    async def update_conversation_after_reply(
        self,
        conversation_id: str,
        action: str,
        body: Optional[str] = None,
        wait_seconds: Optional[int] = None,
        now_dt: Optional[datetime] = None,
        auto_reply_streak: Optional[int] = None,
        opt_out_merchant: bool = False,
        intent_committed: Optional[bool] = None,
    ) -> None:
        async with self._lock:
            conv = self.conversations.get(conversation_id)
            if conv is None:
                return
            if auto_reply_streak is not None:
                conv.auto_reply_streak = auto_reply_streak
            if intent_committed is not None:
                conv.intent_committed = intent_committed

            if action == "send" and body:
                conv.status = "active"
                conv.turns.append({"from": conv.send_as, "body": body, "ts": utc_now_iso()})
                conv.bot_bodies.append(body)
            elif action == "wait":
                conv.status = "waiting"
                base_dt = now_dt or datetime.now(timezone.utc)
                conv.wait_until = base_dt + timedelta(seconds=wait_seconds or 3600)
                if conv.merchant_id and conv.merchant_id != "unknown_merchant":
                    self.merchant_wait_until[conv.merchant_id] = conv.wait_until
            elif action == "end":
                conv.status = "ended"
                if opt_out_merchant and conv.merchant_id and conv.merchant_id != "unknown_merchant":
                    self.opted_out_merchants.add(conv.merchant_id)

    async def record_merchant_auto_reply(self, merchant_id: str, normalized_msg: str) -> int:
        async with self._lock:
            prev_msg, count = self.merchant_auto_reply_streak.get(merchant_id, ("", 0))
            new_count = count + 1 if prev_msg == normalized_msg else 1
            self.merchant_auto_reply_streak[merchant_id] = (normalized_msg, new_count)
            return new_count

    async def clear_merchant_auto_reply(self, merchant_id: str) -> None:
        async with self._lock:
            self.merchant_auto_reply_streak.pop(merchant_id, None)

    async def teardown(self) -> Tuple[int, int]:
        async with self._lock:
            ctx_count = len(self.contexts)
            conv_count = len(self.conversations)
            self.contexts.clear()
            self.conversations.clear()
            self.suppressed_keys.clear()
            self.opted_out_merchants.clear()
            self.merchant_wait_until.clear()
            self.merchant_auto_reply_streak.clear()
            self.used_conversation_ids.clear()
            self.merchant_last_touched_at.clear()
            return ctx_count, conv_count


store = BotStore()

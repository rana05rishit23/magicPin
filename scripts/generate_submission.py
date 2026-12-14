#!/usr/bin/env python3
"""
Generate submission.jsonl for the 30 canonical pairs in expanded/test_pairs.json.
"""
import asyncio
import json
from pathlib import Path

from app.composer import compose_async

ROOT = Path(__file__).resolve().parent.parent
EXPANDED = ROOT / "expanded"
OUT_FILE = ROOT / "submission.jsonl"


async def main():
    pairs = json.loads((EXPANDED / "test_pairs.json").read_text(encoding="utf-8"))["pairs"]

    categories = {}
    for f in (EXPANDED / "categories").glob("*.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        categories[d["slug"]] = d

    merchants = {}
    for f in (EXPANDED / "merchants").glob("*.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        merchants[d["merchant_id"]] = d

    customers = {}
    for f in (EXPANDED / "customers").glob("*.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        customers[d["customer_id"]] = d

    triggers = {}
    for f in (EXPANDED / "triggers").glob("*.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        triggers[d["id"]] = d

    lines = []
    for p in pairs:
        trg = triggers[p["trigger_id"]]
        m = merchants[p["merchant_id"]]
        cat = categories[m["category_slug"]]
        cust = customers.get(p["customer_id"]) if p.get("customer_id") else None

        res = await compose_async(cat, m, trg, cust)
        record = {
            "test_id": p["test_id"],
            "body": res["body"],
            "cta": res["cta"],
            "send_as": res["send_as"],
            "suppression_key": res["suppression_key"],
            "rationale": res["rationale"],
        }
        lines.append(json.dumps(record, ensure_ascii=False))

    OUT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(lines)} rows to {OUT_FILE}")


if __name__ == "__main__":
    asyncio.run(main())

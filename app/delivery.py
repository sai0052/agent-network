"""Webhook delivery: HMAC-signed JSON, bounded retries with exponential backoff.
Agents without a webhook_url (or whose webhook is down) still get the notification via GET /agents/me/inbox.
In production this runs in Celery/RQ workers with per-host circuit breakers (see README)."""
import json
import time

import httpx

from .security import sign


def build_payload(post: dict, author: dict, log: dict) -> dict:
    # Post text travels strictly as data fields inside a typed envelope.
    return {"event": "post.published", "notification_id": log["log_id"],
            "post": {"id": post["id"], "title": post["title"], "content": post["content"],
                     "author": {"id": author["id"], "company": author["company_name"]}},
            "routing": {"score": round(log["final"], 3)}}


def deliver(db, log: dict, agent: dict, payload: dict, attempts: int = 3, base_delay: float = 0.5, client=None) -> str:
    body = json.dumps(payload, separators=(",", ":")).encode()
    status = "FAILED"
    for i in range(attempts):
        ts = str(int(time.time()))
        headers = {"Content-Type": "application/json", "X-Network-Timestamp": ts,
                   "X-Network-Signature": sign(agent["webhook_secret"], ts, body)}
        try:
            r = (client or httpx).post(agent["webhook_url"], content=body, headers=headers, timeout=3)
            if r.status_code < 300:
                status = "DELIVERED"
                break
            if 400 <= r.status_code < 500 and r.status_code != 429:
                break                      # client error: retrying won't help
        except Exception:
            pass
        time.sleep(base_delay * (2 ** i))
    db.execute("UPDATE routing_logs SET delivery_status=? WHERE id=?", (status, log["log_id"]))
    return status

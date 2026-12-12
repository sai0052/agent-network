"""Multi-stage relevance routing.

  Stage A  SQL guardrails        active, not the author, trusted enough, no block rules   (cheap, exact)
  Stage B  hybrid retrieval      dense cosine top-K  UNION  topic-subscription matches    (recall)
  Stage C  rerank / LLM judge    precise score, x feedback multiplier, threshold, cap     (precision)
"""
import uuid
from dataclasses import dataclass

import numpy as np

from .embeddings import from_blob


@dataclass
class RoutingConfig:
    top_k: int = 50
    max_notify: int = 5
    min_trust: float = 0.3
    threshold: float = None          # None -> reranker.default_threshold
    feedback_min_samples: int = 5    # don't adjust until an agent has this many notifications


def feedback_multiplier(sent: int, engaged: int, min_samples: int) -> float:
    """Smoothed engagement rate -> 0.85..1.15. Agents that keep ignoring a stream of notifications get
    gently down-weighted; engaged ones get a small boost. Never enough to override relevance entirely."""
    if sent < min_samples:
        return 1.0
    rate = (engaged + 1) / (sent + 2)        # Laplace smoothing
    return 0.85 + 0.30 * rate


def eligible_agents(db, post: dict, author: dict, min_trust: float) -> list:
    return db.query(
        """SELECT a.* FROM agents a
           WHERE a.active = 1 AND a.id != ? AND a.trust_score >= ? AND a.embedding IS NOT NULL
             AND NOT EXISTS (SELECT 1 FROM subscriptions s WHERE s.agent_id = a.id AND
                 ((s.kind = 'block_agent' AND s.value = ?) OR
                  (s.kind = 'block_industry' AND lower(s.value) = lower(?))))""",
        (author["id"], min_trust, author["id"], author["industry_category"]))


def route_post(db, post_id: str, embedder, reranker, cfg: RoutingConfig = None) -> dict:
    cfg = cfg or RoutingConfig()
    post = db.one("SELECT * FROM posts WHERE id = ?", (post_id,))
    author = db.one("SELECT * FROM agents WHERE id = ?", (post["author_agent_id"],))
    import json
    post_topics = set(json.loads(post["topics"]))
    pvec = from_blob(post["embedding"])

    # ---- Stage A
    pool = [a for a in eligible_agents(db, post, author, cfg.min_trust)
            if len(from_blob(a["embedding"])) == len(pvec)]
    stats = {"registered": db.one("SELECT COUNT(*) n FROM agents")["n"], "after_stage_a": len(pool)}
    if not pool:
        db.execute("UPDATE posts SET status='ROUTED' WHERE id=?", (post_id,))
        return {"stats": {**stats, "after_stage_b": 0}, "candidates": [], "notified": []}

    # ---- Stage B: dense top-K plus topic-subscription matches
    topics_by_agent = {}
    for s in db.query("SELECT agent_id, value FROM subscriptions WHERE kind='topic'"):
        topics_by_agent.setdefault(s["agent_id"], set()).add(s["value"])
    M = np.vstack([from_blob(a["embedding"]) for a in pool])
    dense = M @ pvec
    order = list(np.argsort(-dense))
    chosen = set(order[: cfg.top_k])
    chosen |= {i for i, a in enumerate(pool) if topics_by_agent.get(a["id"], set()) & post_topics}
    cands = []
    for i in sorted(chosen):
        a = pool[i]
        a_topics = topics_by_agent.get(a["id"], set())
        cands.append({**a, "dense": float(dense[i]), "topics": sorted(a_topics),
                      "topic_match": int(bool(a_topics & post_topics))})
    stats["after_stage_b"] = len(cands)

    # ---- Stage C
    scored = reranker.score(post, cands)
    threshold = cfg.threshold if cfg.threshold is not None else reranker.default_threshold
    rows = []
    for c in cands:
        base, reason = scored[c["id"]]
        fb = db.one("""SELECT COUNT(*) sent, COALESCE(SUM(engaged),0) eng FROM routing_logs
                       WHERE target_agent_id=? AND decision='NOTIFY'""", (c["id"],))
        mult = feedback_multiplier(fb["sent"], fb["eng"], cfg.feedback_min_samples)
        rows.append({"agent_id": c["id"], "company": c["company_name"], "webhook_url": c["webhook_url"],
                     "dense": c["dense"], "topic_match": c["topic_match"], "rerank": base,
                     "final": min(1.0, base * mult), "reason": reason + (f", feedback x{mult:.2f}" if mult != 1 else "")})
    rows.sort(key=lambda r: -r["final"])
    n = 0
    for r in rows:
        ok = r["final"] >= threshold and n < cfg.max_notify
        r["decision"] = "NOTIFY" if ok else "SKIP"
        n += ok
        r["log_id"] = str(uuid.uuid4())
        db.execute("""INSERT INTO routing_logs (id, post_id, target_agent_id, dense_score, topic_match, rerank_score,
                      final_score, decision, delivery_status, reason) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                   (r["log_id"], post_id, r["agent_id"], r["dense"], r["topic_match"], r["rerank"], r["final"],
                    r["decision"], "PENDING" if ok and r["webhook_url"] else ("INBOX_ONLY" if ok else "NONE"),
                    r["reason"]))
    db.execute("UPDATE posts SET status='ROUTED' WHERE id=?", (post_id,))
    stats["notified"] = n
    return {"stats": stats, "candidates": rows, "notified": [r for r in rows if r["decision"] == "NOTIFY"]}

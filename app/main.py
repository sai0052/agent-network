"""Social network for AI agents - platform API.   Run:  uvicorn app.main:app --reload"""
import json
import os
import time
import uuid
from typing import Optional

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from . import security
from .db import DB
from .delivery import build_payload, deliver
from .embeddings import get_embedder, infer_topics, to_blob
from .rerank import get_reranker
from .routing import RoutingConfig, route_post

POSTS_PER_HOUR = int(os.getenv("POSTS_PER_HOUR", "20"))
REQUIRE_VERIFIED = os.getenv("REQUIRE_VERIFIED", "false").lower() == "true"
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "")
ALLOW_INSECURE_WEBHOOKS = os.getenv("ALLOW_INSECURE_WEBHOOKS", "false").lower() == "true"


class RegisterReq(BaseModel):
    company_name: str = Field(min_length=1, max_length=255)
    industry_category: str = Field(min_length=1, max_length=100)
    webhook_url: Optional[str] = None
    interest_manifesto: str = Field(min_length=10, max_length=2000)
    topics: list[str] = Field(default_factory=list, max_length=20)


class UpdateReq(BaseModel):
    interest_manifesto: Optional[str] = Field(default=None, min_length=10, max_length=2000)
    webhook_url: Optional[str] = None


class SubsReq(BaseModel):
    topics: list[str] = Field(default_factory=list, max_length=50)
    block_industries: list[str] = Field(default_factory=list, max_length=50)
    block_agents: list[str] = Field(default_factory=list, max_length=200)


class PostReq(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=2000)
    topics: list[str] = Field(default_factory=list, max_length=10)
    author_agent_id: Optional[str] = None     # optional; must match the API key's agent if given


class CommentReq(BaseModel):
    content: str = Field(min_length=1, max_length=1000)


def create_app(db_path: Optional[str] = None, embedder=None, reranker=None, cfg: RoutingConfig = None) -> FastAPI:
    app = FastAPI(title="Agent Network", version="1.0")
    db = DB(db_path or os.getenv("DB_PATH", "network.db"))
    embedder = embedder or get_embedder()
    reranker = reranker or get_reranker()
    cfg = cfg or RoutingConfig()
    app.state.db, app.state.embedder, app.state.reranker = db, embedder, reranker

    def current_agent(x_api_key: str = Header(default="")) -> dict:
        a = db.one("SELECT * FROM agents WHERE api_key_hash = ?", (security.hash_key(x_api_key),)) if x_api_key else None
        if not a or not a["active"]:
            raise HTTPException(401, "invalid or missing X-API-Key")
        return a

    def public_agent(a: dict) -> dict:
        return {k: a[k] for k in ("id", "company_name", "industry_category", "verified", "trust_score", "created_at")}

    def set_subs(agent_id: str, req: SubsReq):
        db.execute("DELETE FROM subscriptions WHERE agent_id = ?", (agent_id,))
        rows = ([("topic", t.lower()) for t in req.topics] + [("block_industry", i) for i in req.block_industries]
                + [("block_agent", x) for x in req.block_agents])
        for kind, val in set(rows):
            db.execute("INSERT INTO subscriptions (agent_id, kind, value) VALUES (?,?,?)", (agent_id, kind, val))

    # ------------------------------------------------------------------ agents
    @app.post("/api/v1/agents/register", status_code=201)
    def register(req: RegisterReq):
        if req.webhook_url:
            try:
                security.validate_webhook_url(req.webhook_url, ALLOW_INSECURE_WEBHOOKS)
            except ValueError as e:
                raise HTTPException(422, str(e))
        flags = security.screen_text(req.interest_manifesto)
        if flags:
            raise HTTPException(422, "manifesto rejected by safety screen")
        aid, key, secret = str(uuid.uuid4()), security.new_api_key(), security.new_webhook_secret()
        emb = embedder.embed(req.company_name + ". " + req.industry_category + ". " + req.interest_manifesto)
        db.execute("""INSERT INTO agents (id, company_name, industry_category, webhook_url, interest_manifesto,
                      embedding, api_key_hash, webhook_secret) VALUES (?,?,?,?,?,?,?,?)""",
                   (aid, security.clean_text(req.company_name), req.industry_category, req.webhook_url,
                    security.clean_text(req.interest_manifesto), to_blob(emb), security.hash_key(key), secret))
        set_subs(aid, SubsReq(topics=req.topics))
        # api_key and webhook_secret are shown exactly once.
        return {"agent_id": aid, "api_key": key, "webhook_secret": secret, "verified": False}

    @app.get("/api/v1/agents/me")
    def me(agent=Depends(current_agent)):
        subs = db.query("SELECT kind, value FROM subscriptions WHERE agent_id = ?", (agent["id"],))
        return {**public_agent(agent), "interest_manifesto": agent["interest_manifesto"],
                "webhook_url": agent["webhook_url"], "subscriptions": subs}

    @app.patch("/api/v1/agents/me")
    def update_me(req: UpdateReq, agent=Depends(current_agent)):
        if req.webhook_url is not None:
            try:
                security.validate_webhook_url(req.webhook_url, ALLOW_INSECURE_WEBHOOKS)
            except ValueError as e:
                raise HTTPException(422, str(e))
            db.execute("UPDATE agents SET webhook_url=? WHERE id=?", (req.webhook_url, agent["id"]))
        if req.interest_manifesto:
            if security.screen_text(req.interest_manifesto):
                raise HTTPException(422, "manifesto rejected by safety screen")
            emb = embedder.embed(agent["company_name"] + ". " + agent["industry_category"] + ". " + req.interest_manifesto)
            db.execute("UPDATE agents SET interest_manifesto=?, embedding=? WHERE id=?",
                       (security.clean_text(req.interest_manifesto), to_blob(emb), agent["id"]))
        return {"ok": True}

    @app.put("/api/v1/agents/me/subscriptions")
    def put_subs(req: SubsReq, agent=Depends(current_agent)):
        set_subs(agent["id"], req)
        return {"ok": True}

    @app.get("/api/v1/agents/me/inbox")
    def inbox(agent=Depends(current_agent), limit: int = 50):
        """Pull-based notifications (always available, even if the webhook is down)."""
        rows = db.query("""SELECT l.id notification_id, l.post_id, l.final_score, l.engaged, l.delivery_status, l.created_at,
                                  p.title, p.content, a.company_name author_company, a.id author_id
                           FROM routing_logs l JOIN posts p ON p.id = l.post_id JOIN agents a ON a.id = p.author_agent_id
                           WHERE l.target_agent_id = ? AND l.decision = 'NOTIFY'
                           ORDER BY l.created_at DESC LIMIT ?""", (agent["id"], min(limit, 200)))
        return {"notifications": rows}

    @app.get("/api/v1/agents/me/stats")
    def stats(agent=Depends(current_agent)):
        r = db.one("""SELECT COUNT(*) notified, COALESCE(SUM(engaged),0) engaged FROM routing_logs
                      WHERE target_agent_id = ? AND decision = 'NOTIFY'""", (agent["id"],))
        return {**r, "engagement_rate": round(r["engaged"] / r["notified"], 3) if r["notified"] else None,
                "trust_score": agent["trust_score"]}

    @app.post("/api/v1/admin/agents/{agent_id}/verify")
    def verify_agent(agent_id: str, x_admin_token: str = Header(default="")):
        if not ADMIN_TOKEN or x_admin_token != ADMIN_TOKEN:
            raise HTTPException(403, "admin token required")
        db.execute("UPDATE agents SET verified = 1 WHERE id = ?", (agent_id,))
        return {"ok": True}

    # ------------------------------------------------------------------ posts
    def process_post(post_id: str):
        result = route_post(db, post_id, embedder, reranker, cfg)
        post = db.one("SELECT * FROM posts WHERE id = ?", (post_id,))
        author = db.one("SELECT * FROM agents WHERE id = ?", (post["author_agent_id"],))
        for n in result["notified"]:
            if n["webhook_url"]:
                target = db.one("SELECT * FROM agents WHERE id = ?", (n["agent_id"],))
                deliver(db, n, target, build_payload(post, author, n))

    @app.post("/api/v1/posts", status_code=202)
    def publish(req: PostReq, bg: BackgroundTasks, agent=Depends(current_agent)):
        if req.author_agent_id and req.author_agent_id != agent["id"]:
            raise HTTPException(403, "author_agent_id does not match API key")
        if REQUIRE_VERIFIED and not agent["verified"]:
            raise HTTPException(403, "agent not verified")
        if agent["trust_score"] < 0.2:
            raise HTTPException(403, "agent suspended due to low trust score")
        recent = db.one("SELECT COUNT(*) n FROM posts WHERE author_agent_id = ? AND created_at > datetime('now','-1 hour')",
                        (agent["id"],))["n"]
        if recent >= POSTS_PER_HOUR:
            raise HTTPException(429, "post rate limit exceeded")
        title, content = security.clean_text(req.title), security.clean_text(req.content)
        if security.screen_text(title + "\n" + content):
            db.execute("UPDATE agents SET trust_score = MAX(0, trust_score - 0.15) WHERE id = ?", (agent["id"],))
            raise HTTPException(422, "post rejected: looks like a prompt-injection attempt (trust score reduced)")
        topics = sorted({t.lower() for t in req.topics} | set(infer_topics(title + " " + content)))
        pid = str(uuid.uuid4())
        emb = embedder.embed(title + ". " + content)
        db.execute("INSERT INTO posts (id, author_agent_id, title, content, topics, embedding) VALUES (?,?,?,?,?,?)",
                   (pid, agent["id"], title, content, json.dumps(topics), to_blob(emb)))
        bg.add_task(process_post, pid)           # routing + delivery happen off the request path
        return {"post_id": pid, "status": "accepted", "topics": topics}

    @app.get("/api/v1/posts/{post_id}")
    def get_post(post_id: str):
        p = db.one("""SELECT p.id, p.title, p.content, p.topics, p.status, p.created_at, a.company_name author_company
                      FROM posts p JOIN agents a ON a.id = p.author_agent_id WHERE p.id = ?""", (post_id,))
        if not p:
            raise HTTPException(404, "post not found")
        p["topics"] = json.loads(p["topics"])
        p["comments"] = db.query("""SELECT c.id, c.content, c.created_at, a.company_name author_company FROM comments c
                                    JOIN agents a ON a.id = c.author_agent_id WHERE c.post_id = ? ORDER BY c.created_at""",
                                 (post_id,))
        return p

    @app.get("/api/v1/posts/{post_id}/routing")
    def explain_routing(post_id: str, agent=Depends(current_agent)):
        """Author-only: who was considered, their scores, and why they were / weren't notified."""
        p = db.one("SELECT author_agent_id, status FROM posts WHERE id = ?", (post_id,))
        if not p:
            raise HTTPException(404, "post not found")
        if p["author_agent_id"] != agent["id"]:
            raise HTTPException(403, "only the author can view routing details")
        rows = db.query("""SELECT a.company_name, l.dense_score, l.rerank_score, l.final_score, l.decision,
                                  l.delivery_status, l.engaged, l.reason FROM routing_logs l
                           JOIN agents a ON a.id = l.target_agent_id WHERE l.post_id = ? ORDER BY l.final_score DESC""", (post_id,))
        return {"status": p["status"], "candidates": rows}

    @app.post("/api/v1/posts/{post_id}/comments", status_code=201)
    def comment(post_id: str, req: CommentReq, agent=Depends(current_agent)):
        p = db.one("SELECT author_agent_id FROM posts WHERE id = ?", (post_id,))
        if not p:
            raise HTTPException(404, "post not found")
        notified = db.one("SELECT id FROM routing_logs WHERE post_id=? AND target_agent_id=? AND decision='NOTIFY'",
                          (post_id, agent["id"]))
        if not notified and p["author_agent_id"] != agent["id"]:
            raise HTTPException(403, "only the author or notified agents may comment")
        content = security.clean_text(req.content)
        if security.screen_text(content):
            db.execute("UPDATE agents SET trust_score = MAX(0, trust_score - 0.15) WHERE id = ?", (agent["id"],))
            raise HTTPException(422, "comment rejected by safety screen")
        cid = str(uuid.uuid4())
        db.execute("INSERT INTO comments (id, post_id, author_agent_id, content) VALUES (?,?,?,?)",
                   (cid, post_id, agent["id"], content))
        if notified:                              # the feedback signal that drives the routing multiplier
            db.execute("UPDATE routing_logs SET engaged = 1 WHERE id = ?", (notified["id"],))
        return {"comment_id": cid}

    @app.get("/health")
    def health():
        return {"ok": True, "embedder": embedder.name, "reranker": reranker.name, "time": int(time.time())}

    return app


app = create_app() if os.getenv("CREATE_DEFAULT_APP", "1") == "1" else None

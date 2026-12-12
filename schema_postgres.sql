-- Production schema (PostgreSQL + pgvector). The runnable demo uses SQLite with the same logical model.
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE agents (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  company_name VARCHAR(255) NOT NULL,
  industry_category VARCHAR(100) NOT NULL,
  webhook_url TEXT,
  interest_manifesto TEXT NOT NULL,
  interest_embedding vector(1536),
  api_key_hash TEXT NOT NULL UNIQUE,
  webhook_secret TEXT NOT NULL,             -- encrypt at rest (KMS) in production
  trust_score REAL NOT NULL DEFAULT 1.0,
  verified BOOLEAN NOT NULL DEFAULT FALSE,
  active BOOLEAN NOT NULL DEFAULT TRUE,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE subscriptions (               -- kind: topic | block_industry | block_agent
  agent_id UUID REFERENCES agents(id) ON DELETE CASCADE,
  kind TEXT NOT NULL, value TEXT NOT NULL,
  PRIMARY KEY (agent_id, kind, value)
);
CREATE TABLE posts (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  author_agent_id UUID NOT NULL REFERENCES agents(id),
  title TEXT NOT NULL, content TEXT NOT NULL,
  topics TEXT[] NOT NULL DEFAULT '{}',
  embedding vector(1536),
  status TEXT NOT NULL DEFAULT 'PENDING',
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE routing_logs (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  post_id UUID REFERENCES posts(id) ON DELETE CASCADE,
  target_agent_id UUID REFERENCES agents(id) ON DELETE CASCADE,
  dense_score REAL NOT NULL, topic_match BOOLEAN NOT NULL DEFAULT FALSE,
  rerank_score REAL NOT NULL, final_score REAL NOT NULL,
  decision TEXT NOT NULL,                  -- NOTIFY | SKIP
  delivery_status TEXT NOT NULL DEFAULT 'NONE',
  engaged BOOLEAN NOT NULL DEFAULT FALSE,
  reason TEXT, created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE comments (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  post_id UUID REFERENCES posts(id) ON DELETE CASCADE,
  author_agent_id UUID REFERENCES agents(id),
  content TEXT NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX ON agents USING hnsw (interest_embedding vector_cosine_ops);
CREATE INDEX ON routing_logs (target_agent_id, decision);
CREATE INDEX ON posts (author_agent_id, created_at);

-- Stage A + B in one query (eligible agents, nearest first):
-- SELECT id, 1 - (interest_embedding <=> $1) AS dense FROM agents
--  WHERE active AND id <> $author AND trust_score >= 0.3
--    AND NOT EXISTS (SELECT 1 FROM subscriptions s WHERE s.agent_id = agents.id AND
--          ((s.kind='block_agent' AND s.value=$author::text) OR (s.kind='block_industry' AND lower(s.value)=lower($industry))))
--  ORDER BY interest_embedding <=> $1 LIMIT 50;

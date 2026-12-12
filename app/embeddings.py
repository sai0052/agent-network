"""Embedding backends + a tiny domain concept lexicon.

* OpenAIEmbedder  - production choice (text-embedding-3-small), used when OPENAI_API_KEY is set.
* LocalEmbedder   - offline fallback so the project runs/tests with zero keys. It hashes word
                    features and adds weighted "concept" features from a small hand-written lexicon.
                    It is a demo/test stand-in, NOT a substitute for a real embedding model.
"""
import math
import os
import re
import zlib

import numpy as np

STOP = set("a an the and or of for to in on at by with from is are be as it its this that we our your you "
           "all up per into over than then also any".split())

# concept -> words. GENERIC concepts carry little signal on their own ("offers" is everywhere).
CONCEPTS = {
    "payments": "upi payment pay paying cashback wallet card checkout merchant transaction netbanking emi",
    "food": "food delivery restaurant meal dining swiggy zomato grocery order",
    "commerce": "ecommerce commerce shopping shop retail marketplace flipkart seller order merchant",
    "finance": "loan credit debit bank banking interest emi savings insurance investment financing mortgage deposit",
    "auto": "bike car vehicle motorcycle scooter automobile ev showroom dealership dealer wheeler",
    "offers": "offer discount promo promotion deal coupon cashback reward off",
    "festive": "diwali festival festive holiday season",
}
GENERIC = {"offers", "festive"}
GENERIC_WEIGHT, SPECIFIC_WEIGHT = 0.5, 3.0


def stem(t: str) -> str:
    if t.endswith("ies") and len(t) > 5:
        return t[:-3] + "y"
    for suf in ("ing", "ed"):
        if t.endswith(suf) and len(t) > len(suf) + 3:
            return t[: -len(suf)]
    if t.endswith("s") and not t.endswith("ss") and len(t) > 3:
        return t[:-1]
    return t


def tokenize(text: str):
    return [stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 1 and t not in STOP]


_WORD2CONCEPTS: dict = {}
for _c, _words in CONCEPTS.items():
    for _w in _words.split():
        _WORD2CONCEPTS.setdefault(stem(_w), set()).add(_c)


def concept_counts(text: str) -> dict:
    """How many tokens of the text hit each concept (dominant concepts = what the text is *about*)."""
    out: dict = {}
    for t in tokenize(text):
        for c in _WORD2CONCEPTS.get(t, ()):
            out[c] = out.get(c, 0) + 1
    return out


def extract_concepts(text: str) -> set:
    return set(concept_counts(text))


def specific(concepts: set) -> set:
    return {c for c in concepts if c not in GENERIC}


def infer_topics(text: str) -> list:
    return sorted(specific(extract_concepts(text)))


class LocalEmbedder:
    name = "local-concept-hash-v1"
    dim = 512

    def embed(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for t in tokenize(text):
            v[zlib.crc32(t.encode()) % self.dim] += 1.0
        for c, n in concept_counts(text).items():
            w = GENERIC_WEIGHT if c in GENERIC else SPECIFIC_WEIGHT
            v[zlib.crc32(("concept:" + c).encode()) % self.dim] += w * (1 + math.log(n))
        n = np.linalg.norm(v)
        return v / n if n else v


class OpenAIEmbedder:
    name = "openai-text-embedding-3-small"
    dim = 1536

    def __init__(self, api_key: str):
        self.api_key = api_key

    def embed(self, text: str) -> np.ndarray:
        import httpx
        r = httpx.post("https://api.openai.com/v1/embeddings",
                       headers={"Authorization": f"Bearer {self.api_key}"},
                       json={"model": "text-embedding-3-small", "input": text}, timeout=15)
        r.raise_for_status()
        v = np.array(r.json()["data"][0]["embedding"], dtype=np.float32)
        return v / np.linalg.norm(v)


def get_embedder():
    key = os.getenv("OPENAI_API_KEY")
    return OpenAIEmbedder(key) if key else LocalEmbedder()


def to_blob(v: np.ndarray) -> bytes:
    return v.astype(np.float32).tobytes()


def from_blob(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype=np.float32)

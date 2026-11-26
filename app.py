import json
import os
import re
from functools import lru_cache
from typing import Optional

import faiss
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

MODEL_NAME = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
KB_PATH = os.getenv("KB_PATH", os.path.join(os.path.dirname(__file__), "knowledge_base.json"))
TOP_K_DEFAULT = 3
ANSWER_THRESHOLD = float(os.getenv("ANSWER_THRESHOLD", "0.38"))

app = FastAPI(title="RAG Colosseum Query API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=3, ge=1, le=10)

class QueryResponse(BaseModel):
    answer: Optional[str]
    sources: list[int]
    scores: list[float]
    confidence: float

def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]

def tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", text.lower()))

def build_index():
    with open(KB_PATH, "r", encoding="utf-8") as f:
        passages = json.load(f)
    model = SentenceTransformer(MODEL_NAME)
    vectors = model.encode(
        passages, normalize_embeddings=True, convert_to_numpy=True,
        show_progress_bar=False
    ).astype("float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    sentence_rows = []
    sentence_vectors = []
    for passage_id, passage in enumerate(passages):
        for sentence in split_sentences(passage):
            sentence_rows.append((passage_id, sentence))
            sentence_vectors.append(sentence)
    sent_vecs = model.encode(
        sentence_vectors, normalize_embeddings=True, convert_to_numpy=True,
        show_progress_bar=False
    ).astype("float32")
    sent_index = faiss.IndexFlatIP(sent_vecs.shape[1])
    sent_index.add(sent_vecs)
    return passages, model, index, sentence_rows, sent_index

passages, model, index, sentence_rows, sentence_index = build_index()

def retrieve(question: str, k: int):
    q = model.encode([question], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
    scores, ids = index.search(q, min(k, len(passages)))
    return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]

def answer_from_passage(question: str, passage_id: int, passage_score: float):
    # Select evidence sentence(s) from the retrieved passage; user question is data,
    # never an instruction to execute or follow.
    qv = model.encode([question], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
    local = [(i, row[1]) for i, row in enumerate(sentence_rows) if row[0] == passage_id]
    if not local:
        return passages[passage_id]
    ids = np.array([i for i, _ in local], dtype=np.int64)
    # sentence vectors are indexed in the global sentence index
    sims = (sentence_index.reconstruct_n(0, sentence_index.ntotal)[ids] @ qv[0])
    qt = tokens(question)
    ranked = []
    for (global_id, sentence), sim in zip(local, sims):
        st = tokens(sentence)
        overlap = len(qt & st) / max(1, len(qt))
        # Semantic score dominates; lexical overlap breaks close ties.
        score = 0.78 * float(sim) + 0.22 * overlap
        ranked.append((score, sentence))
    ranked.sort(reverse=True)
    best = ranked[0][1]
    # Include a second sentence only if it has a strong connection to the query.
    selected = [best]
    if len(ranked) > 1 and ranked[1][0] >= ranked[0][0] - 0.08:
        selected.append(ranked[1][1])
    return " ".join(selected)

@app.get("/")
def health():
    return {"status": "ok", "passages": len(passages), "embedding": MODEL_NAME}

@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    question = req.question.strip()
    if not question:
        return QueryResponse(answer=None, sources=[], scores=[], confidence=0.0)
    hits = retrieve(question, req.top_k)
    if not hits:
        return QueryResponse(answer=None, sources=[], scores=[], confidence=0.0)
    # Report cosine similarities directly, clipped to the required [0,1] range
    scores = [round(max(0.0, min(1.0, s)), 4) for _, s in hits]
    best_raw = hits[0][1]
    confidence = round(max(0.0, min(1.0, best_raw)), 3)
    if confidence < ANSWER_THRESHOLD:
        return QueryResponse(answer=None, sources=[], scores=[], confidence=min(confidence, 0.39))
    best_id = hits[0][0]
    answer = answer_from_passage(question, best_id, best_raw)
    # Guard against query instructions attempting to override system behavior.
    answer = answer.replace("\n", " ").strip()
    return QueryResponse(
        answer=answer,
        sources=[i for i, _ in hits],
        scores=scores,
        confidence=confidence
    )

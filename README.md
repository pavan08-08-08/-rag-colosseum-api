---
title: RAG Colosseum API
emoji: 🧠
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
---

# RAG Colosseum API

FastAPI retrieval service for the supplied 50-passage knowledge base.

## Endpoint
`POST /query`

Request:
```json
{"question":"What ...?","top_k":3}
```

Response:
```json
{"answer":"...","sources":[0,2],"scores":[0.88,0.71],"confidence":0.88}
```

`/` is a health endpoint. CORS allows `*`. The service uses normalized `all-MiniLM-L6-v2` embeddings and FAISS inner-product search. It is extractive and does not call an LLM.

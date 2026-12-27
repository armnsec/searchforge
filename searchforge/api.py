"""HTTP API. Start it with:  python -m searchforge.api   (listens on this machine only, it has no login)"""
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field


class Doc(BaseModel):
    id: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=50_000)
    meta: dict[str, Any] = {}


class Query(BaseModel):
    query: str = Field(min_length=1, max_length=2_000)
    k: int = Field(10, ge=1, le=100)
    where: dict[str, Any] | None = None
    mode: Literal["hybrid", "keyword", "vector"] = "hybrid"
    rerank: bool = False  # 56 times slower and not proven to help, see README


def create_app(engine):
    app = FastAPI(title="SearchForge")

    @app.get("/", include_in_schema=False)
    def page():
        return FileResponse(Path(__file__).with_name("page.html"))

    @app.post("/docs-batch")
    def upsert(docs: list[Doc]):
        if len(docs) > 1000:
            raise HTTPException(413, "send at most 1000 documents per request")
        engine.upsert([d.model_dump() for d in docs])
        return {"stored": len(docs)}

    @app.delete("/documents/{doc_id:path}")
    def delete(doc_id: str):
        if not engine.delete(doc_id):
            raise HTTPException(404, "no such document")
        return {"deleted": doc_id}

    @app.post("/search")
    def search(q: Query):
        try:
            return {"results": engine.search(q.query, q.k, q.where, q.mode, rerank_top=30 if q.rerank else 0)}
        except ValueError as e:
            raise HTTPException(422, str(e))

    @app.get("/stats")
    def stats():
        return engine.stats()

    return app


if __name__ == "__main__":
    import uvicorn

    from .engine import SearchEngine
    from .neural import Encoder, Reranker

    engine = SearchEngine("db", Encoder(adapter="adapters/retriever.npz").encode, Reranker().scores)
    uvicorn.run(create_app(engine), host="127.0.0.1", port=8000)

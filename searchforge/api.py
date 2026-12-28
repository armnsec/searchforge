"""HTTP API. Start it with:  python -m searchforge.api   (listens on this machine only, it has no login)"""
import json
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, Response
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
    rerank: bool = False  # 74 times slower and not proven to help, see README


class Claim(BaseModel):
    claim: str = Field(min_length=1, max_length=2_000)


def create_app(engine, checker=None):
    app = FastAPI(title="SearchForge")

    @app.exception_handler(RequestValidationError)
    def invalid(request, e):  # FastAPI repeats the bad input in its answer and fails when that is NaN or half an emoji
        return Response(json.dumps({"detail": [{"type": x["type"], "loc": x["loc"], "msg": x["msg"]} for x in e.errors()]}), 422, media_type="application/json")

    @app.get("/", include_in_schema=False)
    def page():
        return FileResponse(Path(__file__).with_name("page.html"))

    @app.post("/docs-batch")
    def upsert(docs: list[Doc]):
        if len(docs) > 1000:
            raise HTTPException(413, "send at most 1000 documents per request")
        try:
            engine.upsert([d.model_dump() for d in docs])
        except ValueError as e:
            raise HTTPException(422, str(e))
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

    @app.post("/check")
    def check(q: Claim):
        if checker is None:
            raise HTTPException(501, "this server was started without the fact checker")
        try:
            return checker.check_with_search(q.claim, engine)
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
    from .verdict import Checker

    engine = SearchEngine("db", Encoder(adapter="adapters/retriever.npz").encode, Reranker().scores)
    uvicorn.run(create_app(engine, Checker()), host="127.0.0.1", port=8000)

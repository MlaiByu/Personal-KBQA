"""重排推理服务：独立容器，只负责给 (query, passage) 打分。"""
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from ..config import settings
from ..services import reranker


def _warmup() -> None:
    try:
        reranker.get_reranker()
    except Exception as e:
        print(f"[warn] 重排模型预热失败: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=_warmup, daemon=True, name="rerank-warmup").start()
    yield


app = FastAPI(title="kb-rerank", lifespan=lifespan, docs_url=None, redoc_url=None)


class RerankRequest(BaseModel):
    query: str
    passages: list[str]


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model": settings.RERANKER_MODEL,
        "loaded": reranker.status() is True,
    }


@app.post("/rerank")
def rerank(req: RerankRequest) -> dict:
    return {"scores": reranker.score_local(req.query, req.passages)}

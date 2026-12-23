"""嵌入推理服务：独立容器，只负责把文本编码成向量。"""
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from ..config import settings
from ..services import embedding


def _warmup() -> None:
    try:
        embedding.get_embedder()
    except Exception as e:
        print(f"[warn] 嵌入模型预热失败: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=_warmup, daemon=True, name="embed-warmup").start()
    yield


app = FastAPI(title="kb-embed", lifespan=lifespan, docs_url=None, redoc_url=None)


class EmbedRequest(BaseModel):
    texts: list[str]


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model": settings.EMBEDDING_MODEL,
        "loaded": embedding.is_loaded(),
    }


@app.post("/embed")
def embed(req: EmbedRequest) -> dict:
    return {"vectors": embedding.encode_local(req.texts)}

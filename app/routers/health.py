from pathlib import Path

from fastapi import APIRouter

from ..config import settings
from ..schemas import HealthResponse
from ..services import embedding, keyword, llm, reranker, retriever, store

router = APIRouter(tags=["health"])


def _model_name(raw: str) -> str:
    """本地目录只显示模型文件夹名，HuggingFace 模型 ID 原样返回。"""
    if not raw:
        return ""
    path = Path(raw)
    return path.name if path.is_absolute() else raw


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    try:
        documents, chunks = store.stats_cached()
    except Exception as e:
        print(f"[warn] 读取向量库失败: {e}")
        documents, chunks = 0, 0
    return HealthResponse(
        status="ok",
        documents=documents,
        chunks=chunks,
        llm_configured=llm.is_configured(),
        llm_model=llm.current_model(),
        embedder_loaded=embedding.is_loaded(),
        reranker_available=reranker.status(),
        embedding_model=_model_name(settings.EMBEDDING_MODEL),
        reranker_model=_model_name(settings.RERANKER_MODEL),
        bm25_ready=retriever.bm25_ready(),
        vector_backend=store.backend_label(),
        keyword_backend="es" if keyword.enabled() else "local",
    )

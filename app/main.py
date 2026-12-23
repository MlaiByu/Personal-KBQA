import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import BASE_DIR, settings
from .routers import chat, documents, health, learning, model_settings, sessions
from .services import embedding, llm_settings, reranker
from .services.retriever import rebuild_bm25

STATIC_DIR = BASE_DIR / "app" / "static"


def _warmup_models() -> None:
    # 走独立推理服务时本进程不加载模型，预热交给对应容器
    if not settings.EMBED_URL:
        try:
            embedding.get_embedder()
        except Exception as e:
            print(f"[warn] 预热嵌入模型失败: {e}")
    if not settings.RERANK_URL:
        try:
            reranker.get_reranker()
        except Exception as e:
            print(f"[warn] 预热重排模型失败: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.DOCS_DIR.mkdir(parents=True, exist_ok=True)
    # 页面里保存过的大模型配置优先于 .env，启动时立即生效
    llm_settings.apply()
    try:
        rebuild_bm25()
    except Exception as e:
        print(f"[warn] 启动时构建 BM25 索引失败: {e}")
    if settings.WARMUP_MODELS:
        threading.Thread(
            target=_warmup_models,
            daemon=True,
            name="model-warmup",
        ).start()
    yield


app = FastAPI(
    title="个人知识库问答",
    description="基于向量检索 + BM25 + 重排的本地知识库问答",
    version="0.3.0",
    lifespan=lifespan,
)

app.include_router(health.router, prefix="/api")
app.include_router(chat.router, prefix="/api")
app.include_router(documents.router, prefix="/api")
app.include_router(model_settings.router, prefix="/api")
app.include_router(learning.router, prefix="/api")
app.include_router(sessions.router, prefix="/api")

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    # 页面是单文件，改动后必须让浏览器重新取，避免继续用缓存里的旧界面
    return FileResponse(
        STATIC_DIR / "index.html",
        headers={"Cache-Control": "no-store, must-revalidate"},
    )

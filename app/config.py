from pathlib import Path
from dotenv import load_dotenv
import os

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _resolve_dir(value: str, default: str) -> Path:
    """目录配置：相对路径一律相对项目根目录解析。"""
    path = Path(os.getenv(value, default))
    if not path.is_absolute():
        path = BASE_DIR / path
    return path


def _resolve_model(value: str, default: str) -> str:
    """模型配置：以 ./ 或 ../ 开头视为本地目录并转成绝对路径，否则当作 HuggingFace 模型 ID。"""
    raw = os.getenv(value, default).strip()
    if raw.startswith(("./", "../", ".\\", "..\\")):
        return str((BASE_DIR / raw).resolve())
    return raw


class Settings:
    # LLM 配置
    LLM_MODEL       = os.getenv("LLM_MODEL", "")
    LLM_BASE_URL    = os.getenv("LLM_BASE_URL", "").rstrip("/")
    LLM_API_KEY     = os.getenv("LLM_API_KEY", "")
    LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.3"))
    LLM_MAX_TOKENS  = int(os.getenv("LLM_MAX_TOKENS", "1024"))
    LLM_TIMEOUT     = float(os.getenv("LLM_TIMEOUT", "60"))
    LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))

    # 多轮对话
    QUERY_REWRITE        = os.getenv("QUERY_REWRITE", "true").lower() in {"1", "true", "yes", "on"}
    HISTORY_MAX_MESSAGES = int(os.getenv("HISTORY_MAX_MESSAGES", "10"))
    HISTORY_MAX_CHARS    = int(os.getenv("HISTORY_MAX_CHARS", "4000"))

    # 检索模型配置
    EMBEDDING_MODEL  = _resolve_model("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
    RERANKER_MODEL   = _resolve_model("RERANKER_MODEL", "BAAI/bge-reranker-base")

    # 推理服务地址：留空则在本进程内加载模型（本机开发用），填写后走独立容器
    EMBED_URL       = os.getenv("EMBED_URL", "").rstrip("/")
    RERANK_URL      = os.getenv("RERANK_URL", "").rstrip("/")
    INFER_TIMEOUT   = float(os.getenv("INFER_TIMEOUT", "60"))

    # 数据目录
    DATA_DIR        = _resolve_dir("DATA_DIR", "data")
    CHROMA_DIR      = _resolve_dir("CHROMA_DIR", "data/chroma_db")
    DOCS_DIR        = _resolve_dir("DOCS_DIR", "data/docs")
    CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "knowledge_base")

    # 向量库连接方式：embedded = 进程内嵌 SQLite，http = 独立 Chroma 服务
    CHROMA_MODE     = os.getenv("CHROMA_MODE", "embedded").strip().lower()
    CHROMA_HOST     = os.getenv("CHROMA_HOST", "127.0.0.1").strip()
    CHROMA_PORT     = int(os.getenv("CHROMA_PORT", "8000"))
    CHROMA_SSL      = os.getenv("CHROMA_SSL", "false").lower() in {"1", "true", "yes", "on"}
    CHROMA_CONNECT_TIMEOUT = float(os.getenv("CHROMA_CONNECT_TIMEOUT", "10"))

    # 关键词检索：local = 进程内 BM25，es = Elasticsearch
    BM25_BACKEND    = os.getenv("BM25_BACKEND", "local").strip().lower()
    ES_URL          = os.getenv("ES_URL", "http://127.0.0.1:9200").rstrip("/")
    ES_INDEX        = os.getenv("ES_INDEX", "personal-kb-chunks").strip()
    ES_TIMEOUT      = float(os.getenv("ES_TIMEOUT", "10"))

    # 检索参数
    VECTOR_TOP_K   = int(os.getenv("VECTOR_TOP_K", "6"))
    BM25_TOP_K     = int(os.getenv("BM25_TOP_K", "6"))
    RERANK_TOP_N   = int(os.getenv("RERANK_TOP_N", "3"))
    RERANK_MIN_SCORE = float(os.getenv("RERANK_MIN_SCORE", "0.1"))
    # 送进重排模型的候选上限与单条正文上限：CPU 上重排是主要延迟来源
    RERANK_MAX_CANDIDATES = int(os.getenv("RERANK_MAX_CANDIDATES", "8"))
    RERANK_MAX_CHARS = int(os.getenv("RERANK_MAX_CHARS", "512"))
    RERANK_MAX_TOKENS = int(os.getenv("RERANK_MAX_TOKENS", "480"))
    RERANK_CACHE_SIZE = int(os.getenv("RERANK_CACHE_SIZE", "2048"))
    CHUNK_SIZE     = int(os.getenv("CHUNK_SIZE", "400"))
    CHUNK_OVERLAP  = int(os.getenv("CHUNK_OVERLAP", "80"))
    RRF_K          = int(os.getenv("RRF_K", "60"))

    # 上传限制
    MAX_UPLOAD_MB  = int(os.getenv("MAX_UPLOAD_MB", "20"))

    # 启动预热
    WARMUP_MODELS  = os.getenv("WARMUP_MODELS", "true").lower() in {"1", "true", "yes", "on"}


settings = Settings()

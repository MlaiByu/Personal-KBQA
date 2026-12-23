from pydantic import BaseModel, Field


class SearchHit(BaseModel):
    """一条检索命中的知识片段。"""
    id: str
    text: str
    source: str = Field(description="来源文件名")
    title: str | None = Field(default=None, description="文档标题")
    section: str = Field(default="", description="所属章节路径")
    kind: str = Field(default="document", description="片段类型：document / correction")
    chunk_index: int = 0
    score: float | None = Field(default=None, description="最终得分（重排分为准）")
    vector_score: float | None = Field(default=None, description="向量余弦相似度")
    bm25_score: float | None = Field(default=None, description="BM25 得分")


class ChatMessage(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(min_length=1, max_length=8000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    use_rerank: bool = True
    history: list[ChatMessage] = Field(default_factory=list, max_length=20)
    sources: list[str] | None = Field(
        default=None, max_length=200, description="只在这些来源里检索；不传表示全部资料"
    )


class ChatResponse(BaseModel):
    answer: str
    citations: list[SearchHit]
    took_ms: float
    standalone_query: str | None = Field(
        default=None, description="多轮对话中改写后的独立检索问题"
    )
    near_misses: list[SearchHit] = Field(
        default_factory=list, description="无结果时最接近的低分片段，只展示不喂模型"
    )
    suggestions: list[str] = Field(default_factory=list, description="推荐追问")
    model: str = ""
    context_chars: int = 0
    mode: str = Field(default="llm", description="llm / extractive / no_result")


class IngestRequest(BaseModel):
    """不传 paths 时重建整个文档目录。"""
    paths: list[str] | None = Field(default=None, description="相对 data/docs 的文件路径")
    rebuild: bool = Field(default=False, description="true 时清空索引后全量重建")


class IngestResult(BaseModel):
    files: int
    chunks: int
    skipped: int
    total_chunks: int
    took_ms: float
    details: list[str] = Field(default_factory=list)


class UploadResult(BaseModel):
    source: str
    size: int
    ingest: IngestResult
    duplicate: bool = False
    message: str = ""


class NoteRequest(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    content: str = Field(min_length=1, max_length=200000)


class NoteResult(BaseModel):
    ok: bool = True
    source: str
    title: str = ""
    ingest: IngestResult | None = None


class DeleteResult(BaseModel):
    source: str
    deleted_chunks: int
    file_deleted: bool


class HealthResponse(BaseModel):
    status: str
    documents: int
    chunks: int
    llm_configured: bool
    llm_model: str = ""
    embedder_loaded: bool
    reranker_available: bool | None
    embedding_model: str = ""
    reranker_model: str = ""
    bm25_ready: bool
    vector_backend: str = "embedded"
    keyword_backend: str = "local"


class LLMSettingsResponse(BaseModel):
    base_url: str = ""
    model: str = ""
    api_key_set: bool = False
    api_key_preview: str = ""
    temperature: float = 0.3
    max_tokens: int = 1024
    timeout: float = 60
    max_retries: int = 2
    configured: bool = False
    source: str = "env"


class LLMKeyResponse(BaseModel):
    api_key: str = ""


class LLMSettingsUpdate(BaseModel):
    base_url: str = Field(min_length=1, max_length=500)
    model: str = Field(min_length=1, max_length=200)
    api_key: str | None = Field(default=None, max_length=500)
    temperature: float = Field(default=0.3, ge=0, le=2)
    max_tokens: int = Field(default=1024, ge=1, le=32768)
    timeout: float = Field(default=60, ge=1, le=600)
    max_retries: int = Field(default=2, ge=0, le=10)


class LLMTestRequest(LLMSettingsUpdate):
    pass


class LLMTestResult(BaseModel):
    ok: bool = True
    latency_ms: float
    message: str
    model: str


class LLMModelsRequest(BaseModel):
    base_url: str = Field(min_length=1, max_length=500)
    api_key: str | None = Field(default=None, max_length=500)
    timeout: float = Field(default=20, ge=1, le=60)


class LLMModelsResponse(BaseModel):
    models: list[str]


class DocumentInfo(BaseModel):
    source: str
    title: str | None
    chunks: int
    module: str = "其他"


class DocumentChunk(BaseModel):
    chunk_index: int
    text: str
    section: str = ""


class DocumentPreview(BaseModel):
    source: str
    title: str | None = None
    chunks: int
    module: str = "其他"
    module_auto: bool = True
    items: list[DocumentChunk]


class ModuleAssignment(BaseModel):
    source: str = Field(min_length=1, max_length=500)
    module: str | None = Field(default=None, max_length=40)


class ModuleAssignmentResult(BaseModel):
    source: str
    module: str
    module_auto: bool


class FeedbackRequest(BaseModel):
    """回答反馈：点赞/点踩及可选原因。"""

    turn_id: str = Field(default="", max_length=80)
    session_id: str = Field(default="", max_length=80)
    verdict: str = Field(pattern="^(up|down)$")
    reason: str = Field(default="", max_length=100)
    question: str = Field(default="", max_length=2000)
    answer: str = Field(default="", max_length=8000)
    standalone_query: str = Field(default="", max_length=500)
    citations: list[dict] = Field(default_factory=list, max_length=20)
    model: str = Field(default="", max_length=200)


class FeedbackResult(BaseModel):
    ok: bool = True
    file: str = ""


class FeedbackItem(BaseModel):
    ts: str = ""
    turn_id: str = ""
    session_id: str = ""
    verdict: str = "down"
    reason: str = ""
    question: str = ""
    answer: str = ""
    standalone_query: str = ""
    citations: list[dict] = Field(default_factory=list)
    model: str = ""


class FeedbackListResult(BaseModel):
    items: list[FeedbackItem] = Field(default_factory=list)
    total: int = 0


class FeedbackResolveRequest(BaseModel):
    turn_id: str = Field(min_length=1, max_length=80)
    status: str = Field(pattern="^(resolved|ignored)$")


class FeedbackResolveResult(BaseModel):
    ok: bool = True
    turn_id: str = ""
    status: str = ""


class CorrectionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    answer: str = Field(min_length=1, max_length=8000)
    note: str = Field(default="", max_length=1000)
    turn_id: str = Field(default="", max_length=80)


class CorrectionResult(BaseModel):
    ok: bool = True
    source: str
    title: str = ""
    ingest: IngestResult | None = None


class SessionTurn(BaseModel):
    id: str = Field(default="", max_length=80)
    question: str = Field(default="", max_length=4000)
    answer: str = Field(default="", max_length=30000)
    citations: list[dict] = Field(default_factory=list, max_length=20)
    standalone: str = Field(default="", max_length=1000)
    stopped: bool = False
    feedback: str = Field(default="", pattern="^(|up|down)$")
    feedbackReason: str = Field(default="", max_length=100)
    mode: str = Field(default="", max_length=20)
    model: str = Field(default="", max_length=200)
    contextChars: int = 0
    suggestions: list[str] = Field(default_factory=list, max_length=6)
    nearMisses: list[dict] = Field(default_factory=list, max_length=5)


class SessionPayload(BaseModel):
    title: str = Field(default="新对话", max_length=100)
    createdAt: int = 0
    updatedAt: int = 0
    turns: list[SessionTurn] = Field(default_factory=list, max_length=100)


class SessionModel(SessionPayload):
    id: str

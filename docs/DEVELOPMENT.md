# 开发流程

这份文档讲「怎么改这个项目」。装环境、跑起来、日常使用在 [readme](../readme.md)。

## 1. 环境

| 项 | 说明 |
| --- | --- |
| Python | 3.12（`pyproject.toml` 里写死 `requires-python`） |
| 依赖管理 | `uv sync`，版本锁在 `uv.lock`，不要用 pip 直接改环境 |
| 模型 | `./models/bge-small-zh-v1.5`、`./models/bge-reranker-base`，代码只读不写 |
| 配置 | `cp .env.example .env`，至少填 `LLM_API_KEY` / `LLM_MODEL` |
| 解释器 | Windows `.venv/Scripts/python`，其他平台 `.venv/bin/python` |

模型目录缺失不会启动失败，只会在首次检索时报错。想把启动压到最快：`WARMUP_MODELS=false`。

## 2. 分层与边界

```
static/index.html    单文件前端，只吃 /api，不参与构建
routers/             参数校验、响应组装，不写业务逻辑
services/            业务实现，不 import fastapi
config.py            只读环境变量，不做 IO
```

依赖方向只能从上往下。判断一段代码该放哪：**换掉 FastAPI 它还能不能活**——能，就是 services；不能，就是 routers。

`services` 内部的调用链是单向的，不要反向引用：

```
ingest.py  ──> embedding.py
           └─> store.py（唯一接触 Chroma 的地方）
retriever.py ─> store.py / embedding.py / reranker.py / keyword.py
llm.py     ──> 无内部依赖
conversation.py ─> llm.py
```

`store.py` 是唯一允许出现 `chromadb` 的文件。想换向量库，只改这一个文件加 `retriever._vector_search`。

两条链路的完整步骤、参数、失败降级见 [FLOW.md](FLOW.md)。

## 3. 一次改动的循环

```bash
.venv/Scripts/python -m uvicorn app.main:app --reload --port 8010
```

1. 改代码，`--reload` 自动重启（模型会重新加载，所以首次请求会慢十几秒）
2. 用 `/docs` 或 curl 验证
3. 涉及索引的改动重建一次（见下）
4. 提交

### 什么时候必须重建索引

只有两种情况**必须**手动 `--rebuild`：

- 改了 `store.py` 里的集合配置（`hnsw:space` 之类）
- 想彻底清掉已删除文件的残留块

其余情况靠 `data/chroma_db/ingest_manifest.json` 自动判断：它记录每个文件的 sha256 和一份 signature（collection、embedding_model、chunk_size、chunk_overlap、chunker）。签名一变，整个清单失效，下次入库会把所有文件重新走一遍。

**这里有个坑**：如果你改了 `chunk_document` 的切块实现，但签名没变，旧文件会被当成「未变化」直接跳过，切块逻辑等于没生效。改切块算法时，一定同时改 `ingest._manifest_signature()` 里的 `chunker` 版本串。

## 4. 常见改动手册

### 4.1 调召回

改 `.env` 即可，不用动代码：

| 想要的效果 | 改哪个 |
| --- | --- |
| 召回更多候选，提高命中 | 调大 `VECTOR_TOP_K` / `BM25_TOP_K` |
| 少给模型几段依据 | 调小 `RERANK_TOP_N` |
| 过滤更多弱相关片段 | 调高 `RERANK_MIN_SCORE`（0 关闭过滤） |
| 两路权重更均衡 | `RRF_K`，默认 60，调大更平权 |

权衡：召回放宽会线性增加重排耗时，重排是当前最贵的一步。

### 4.2 换模型

- **换嵌入模型**：改 `EMBEDDING_MODEL`。注意维度必须和已有索引一致，否则 upsert 会报错——换之前先清 `data/chroma_db` 再重建。模型本身要求不超过 512 token，这和 `CHUNK_SIZE=400` 是绑定的。
- **换重排模型**：改 `RERANKER_MODEL`，不需要重建索引（重排不落盘）。`FlagReranker` 的 `query_max_length=128` 是按 BGE 系列写的，换别的模型要一起改。

### 4.3 支持一种新文件格式

三处，按顺序加：

1. `ingest.py` 的 `SUPPORTED_SUFFIXES` 加后缀
2. 写一个 `_load_xxx(path) -> str`，返回纯文本
3. `load_text()` 里按后缀分派

如果格式自带结构（像 Markdown 的标题），建议在 `chunk_document` 里给每个块生成 `section` 路径——它会拼进向量化的输入，是提升召回最划算的手段。

### 4.4 加一个接口

`routers/` 下加函数 + `schemas.py` 加请求响应模型，`main.py` 里 `include_router` 已经带 `/api` 前缀，不用重复加。

CPU 密集的操作（检索、入库、向量化）必须用 `run_in_threadpool` 包一层，否则会堵住事件循环，SSE 会卡。参考 `chat.py` 里 `retrieve` 的写法。

### 4.5 改前端

`static/index.html` 单文件，没有构建步骤，改完刷新即生效。

唯一要守的契约是 SSE 事件格式，在 `chat.py` 的 `_sse()` 里：

```
event: meta    → {"citations", "standalone_query", "model", "context_chars",
                  "context_chunks", "mode", "suggestions", "near_misses"}
event: delta   → {"text": "增量片段"}
event: mode    → {"mode": "extractive", "model": ""}   # 仅流式降级时出现
event: done    → {"took_ms": 1234}
event: error   → {"message": "..."}
```

`meta` 必须先到，因为引用在回答之前展示。改这块时前后端一起改，没有类型检查兜底。

### 4.6 压延迟

按效果排序：

1. `RERANK_MAX_CANDIDATES`（默认 8）—— 重排耗时基本线性于候选数
2. `RERANK_MAX_CHARS`（默认 512）—— 重排耗时随正文长度超线性增长，片段平均 217 字，截到 200 左右有明显收益
3. `VECTOR_TOP_K` / `BM25_TOP_K` —— 间接影响候选数
4. `EMBED_URL` / `RERANK_URL` 把推理拆成独立进程 —— 省的是重启成本，不是单次延迟

`RERANK_MAX_TOKENS` 调小基本没用：真实片段够不到那个上限，限制的是 padding 不是内容。

## 5. 索引的生命周期

```
data/docs/**  ──load_text──> 纯文本 ──chunk_document──> [{text, section}]
                                                          │
                                          embed(section+text) ──> 向量
                                                          │
                        store.upsert_chunks(ids, text, vector, meta)
                                                          │
                                             Chroma（data/chroma_db）
```

要点：

- **id 是 `sha1("{source}:{chunk_index}")[:24]`**，同一文件同一位置的块 id 稳定，所以重切后不会产生重复块
- **manifest 只是跳过依据，不是真相来源**。真相在 Chroma。两者不一致时以 Chroma 为准，`--rebuild` 一次最省事
- **删除**走 `store.delete_by_source` + `ingest.forget_source`，两步都要，少一步就会出现「文件删了但重传时被跳过」
- **全量重建**会 `reset_collection` + 清清单，60 段耗时约 3 秒，不用心疼

## 6. 调试

| 想知道 | 怎么做 |
| --- | --- |
| 服务状态 | `GET /api/health`，含后端类型、文档数、模型是否就绪 |
| 接口怎么调 | `http://127.0.0.1:8010/docs` |
| 某次检索召回什么 | 在 Python 中调用 `retriever.retrieve()`，看 `vector_score` 和 `bm25_score` 各自给了多少 |
| 索引里到底有什么 | 见下面那段 |
| 参数改动值不值 | `python -m app.evaluate`（见 readme 的评测一节） |

看索引内容最快的方式（不用记 HTTP 路径）：

```bash
.venv/Scripts/python -c "
from app.services import store
ids, docs, metas = store.fetched_all()
print(len(ids), '段')
for i, d, m in zip(ids, docs, metas):
    print(m['source'], '#', m['chunk_index'], len(d), '字')
"
```

日志靠标准输出，所有非致命问题前缀是 `[warn]`，包括重排加载失败、删除索引失败、清单保存失败。看到 `[warn]` 不会影响主流程，但值得查。

## 7. 约定

- 配置项新增时同步改三个地方：`config.py`、`.env.example`、readme 的配置表。只改代码不改文档，下一个人（包括三个月后的你）会踩坑。
- 服务层函数失败要降级不要抛：重排挂了退 RRF，改写挂了用原问题，统计挂了返回 0。只有 LLM 调用失败会向上抛 `LLMError`。
- 新依赖走 `uv add`，改 `pyproject.toml` 和 `uv.lock` 两个文件。
- commit message 用 `feat(rag): ...` / `fix: ...` / `chore: ...`，和现有历史保持一致。

## 8. 备份与迁移

- **不可再生**：`data/docs/uploads/`（你上传的原始文件）、`data/docs/` 下的手放资料、`.env`
- **可再生**：`data/chroma_db/`（重建几秒）、`models/`（能重新下载）
- 换机器：拷 `data/` + `models/` + `.env`，`uv sync`，起服务，必要时重建索引

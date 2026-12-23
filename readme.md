# 个人知识库问答

本地优先的个人 RAG 知识库：把 Markdown、TXT、PDF、DOCX 放进本机，检索、重排都在本地完成；只有问答时，才把命中的少量片段发给你自己配置的 OpenAI 兼容大模型。回答带可点击的 `[1][2]` 引用，支持 Mermaid 流程图、范围限定、仅检索兜底和「点踩 → 纠错 → 入库」的学习闭环。

> 数据默认只保存在本机，服务默认只监听 `127.0.0.1`。没有账号、权限、协作和分布式组件，专为个人使用设计。

## 功能特性

- **本地优先的混合检索**：`bge-small-zh-v1.5` 向量召回 + BM25 中文二元组召回 + RRF 融合 + `bge-reranker-base` 重排精选，低分片段直接拒答。
- **章节感知切块**：Markdown 按标题层级分节，块间固定 80 字重叠；围栏代码块（如 Mermaid）整块保留，纯标题块不入库；支持 TXT / PDF / DOCX。
- **有依据的流式问答**：SSE 流式输出，`[n]` 引用可点击跳转到原文；自动把 Mermaid 代码块渲染为流程图；多轮追问按需改写成独立问题。
- **仅检索 / 离线兜底**：未配置大模型、断网或额度用完时自动切换为抽取式回答，直接用 `[1][2]` 摘录检索片段，不再直接报错。
- **范围限定**：可以只在某个模块或某一篇资料里提问；模块按标题关键词自动归类，也可在资料预览里手动调整。
- **学习闭环**：点踩回答后进入「待改进」，可以补充资料、写一条纠错或忽略；纠错以固定格式保存并入库，检索重排时加权优先参考。
- **回答沉淀**：支持复制回答（保留 Mermaid 源码和引用编号）、原问题和历史重试、把问题和回答存为笔记并加入资料架。
- **上传增强**：全窗口拖拽上传、多文件队列、进度条、SHA-256 内容去重（同内容不同文件名直接跳过）、SHA-256 增量入库。
- **无结果兜底**：没有命中时展示最接近的 2 个低分片段（只展示、不喂模型），并引导补充资料或换问法；回答后给出 2–3 个模板追问。
- **数据流向透明**：SSE `meta` 返回发送的片段数与字数，回答下方提示「本次发送 N 段（约 M 字）给 `<model>`，其余留在本机」。
- **服务器端历史与页面配置**：对话历史保存在 `data/sessions.json`，支持搜索、重命名、删除；大模型配置可在页面里保存、测试连接、拉取模型列表，优先于 `.env`。
- **单进程 / 单容器部署**：本机 `uv` 直接运行，或 Docker Compose 一键启动；模型只读挂载、数据目录持久化。

## 工作流程

```
入库：data/docs/**  →  解析  →  章节感知切块  →  bge-small-zh 向量化  →  Chroma
                                                              ↘  BM25 内存索引 + 入库清单

问答：问题  →  追问改写  →  向量召回 + BM25 召回  →  RRF 融合  →  bge-reranker 重排
                                                              →  大模型流式作答  →  SSE
```

- 检索链路两路互补：向量擅长语义相近，BM25 擅长人名、编号、专有名词精确命中。
- 重排只保留高于阈值的片段；同一 `source` 最多保留 2 条，避免 top_k 被同一篇相邻块占满。
- 纠错块（`kind="correction"`）在重排后固定加 `+0.15`，有纠错候选时先按 `RERANK_MAX_CANDIDATES` 重排再截断到最终 top_k。
- 没有命中或大模型不可用时都有降级路径，不会把错误直接甩给用户。
- 更细的链路说明见 [docs/FLOW.md](docs/FLOW.md)，改动约定见 [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md)。

## 快速开始

### 准备模型

需要 Python 3.12（本机运行）和 [uv](https://docs.astral.sh/uv/)；或者只准备 Docker。模型合计约 2.2GB，只需下载一次，放到项目根的 `models/` 目录：

```bash
pip install -U huggingface_hub

hf download BAAI/bge-small-zh-v1.5 --local-dir ./models/bge-small-zh-v1.5
hf download BAAI/bge-reranker-base --local-dir ./models/bge-reranker-base
```

下载慢可以设置镜像：`HF_ENDPOINT=https://hf-mirror.com`。Docker 镜像内强制离线模式，模型必须提前放在 `./models/`。

### 方式一：Docker Compose（推荐）

```bash
# 1. 生成配置，填写 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL
#    任意 OpenAI 兼容服务都可以；也可以启动后在网页「模型配置」里填写
cp .env.example .env

# 2. 构建并启动（首次会构建镜像）
docker compose up -d --build
```

打开 <http://127.0.0.1:8010>，接口文档在 <http://127.0.0.1:8010/docs>。

说明：
- 容器内服务监听 `0.0.0.0:8000`，宿主机默认只绑定 `127.0.0.1:8010`。
- 模型目录 `./models` 以只读方式挂载，资料与索引 `./data` 以可写方式挂载；改代码后重新 `docker compose up -d --build` 不会丢数据。
- `.env` 在运行时注入，不会打进镜像。
- 需要局域网访问时设置 `KB_HOST=0.0.0.0`（本服务没有内置登录认证，请自行评估网络环境）；改端口设置 `KB_PORT`。

### 方式二：本机运行

```bash
# 1. 安装依赖（版本锁定在 uv.lock）
uv sync

# 2. 配置
cp .env.example .env      # PowerShell: Copy-Item .env.example .env

# 3. 启动
.venv/Scripts/python -m uvicorn app.main:app --reload --port 8010   # Windows
# .venv/bin/python -m uvicorn app.main:app --reload --port 8010     # macOS / Linux
```

首次检索会加载嵌入模型和重排模型（几秒到十几秒）；默认 `WARMUP_MODELS=true` 会在启动后后台预热，之后常驻内存。

> 本机运行和 Docker 容器不要同时启动：两者都会占用 `8010` 端口，并且嵌入式 Chroma 只支持单写进程。

## 使用指南

### 界面布局

左侧图标栏依次是：

- **问答**：主对话区，底部输入框上方有「范围」下拉，可选择全部资料、某个模块或某一篇资料。
- **资料架**：上传、重建索引、查看资料分段 / 预览 / 改模块 / 删除；删除使用站内确认弹窗。
- **对话历史**：搜索标题或对话内容、重命名、删除、新建对话；历史同步到服务端。
- **待改进**：点踩过且未处理的回答列表，可补充资料、写纠错或忽略。
- **模型配置**：填写服务地址、API Key、模型名称、温度、超时等，支持测试连接、拉取模型列表、恢复 `.env`。

### 资料与笔记

- 网页左侧点「上传资料」，或者直接把文件拖进浏览器窗口任意位置；支持一次多个文件，旁边有进度条和逐文件结果。
- 上传时先算 SHA-256，与 `ingest_manifest.json` 里的记录比对；内容重复会提示「内容与《X》相同，已跳过」，不会重复入库。
- 文件默认放在 `data/docs/`，网页上传的放在 `data/docs/uploads/` 并自动重名编号。
- 点击资料可预览分段内容、调整所属模块，或点「就这篇提问」把检索范围限定为这一篇。
- 回答下方点「存为笔记」会把问题、回答和引用拼成 Markdown 写入 `data/docs/notes/` 并加入资料架。
- 命令行批量入库：

```bash
.venv/Scripts/python -m app.services.ingest            # 增量，只处理变化过的文件
.venv/Scripts/python -m app.services.ingest --rebuild  # 清空索引后全量重建
# macOS / Linux 把 .venv/Scripts/python 换成 .venv/bin/python
```

- 网页删除资料会同时删除文件、索引、入库清单记录和模块归类；接口 `DELETE /api/documents?source=...&remove_file=false` 可以只删索引。

### 问答与反馈闭环

- **回答操作**：每条回答下方有「有用 / 没用 / 复制 / 存为笔记 / 重试」。点踩后可以选择原因（没查到依据、答非所问、内容过时、内容有误），并立即出现「写一条纠错」入口。
- **写纠错**：在弹窗里填写问题、标准答案和可选备注，提交后写入 `data/docs/corrections/<id>.md` 并立即建立索引。纠错文件按「问题 / 标准答案 / 备注」固定格式保存，metadata 标记 `kind="correction"`，不会混进资料架，但检索时会加权优先参考。
- **待改进处理**：在左侧「待改进」里可以看到所有点踩且未处理的问题，逐条选择「补充资料 / 写纠错 / 忽略」。写纠错会自动把对应反馈标记为已解决；忽略状态也保存在 `data/feedback_status.json`。
- **仅检索模式**：未配置大模型或模型接口调用失败时，自动把命中的片段按 `[1][2]` 拼成摘录回答，并提示「当前为仅检索模式」；断网也能查资料。
- **无结果**：知识库没有命中时，回答区展示最接近的 2 个低分片段（明确标注仅供参考、未用于生成回答），并提供「补充资料 / 换问法」按钮。
- **推荐追问**：回答完成后根据命中的标题和章节生成 2–3 个可点击的模板追问，不额外调用大模型。

### 模型配置

- 可以直接编辑 `.env`，也可以在网页「模型配置」中填写并保存。
- 页面保存的配置写入 `data/llm_settings.json`，优先级高于 `.env`；「恢复 .env」会删除页面保存的配置。
- 支持测试连接、拉取 `/models` 列表辅助选择模型、显示/隐藏/清除 API Key。
- 任意 OpenAI 兼容接口均可使用；本地 Ollama / vLLM 通常不需要 API Key。

## 配置（.env）

完整示例见 [.env.example](.env.example)，常用项如下。

### 模型与生成

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `LLM_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL` | — | OpenAI 兼容服务地址、Key、模型名；本地服务可留空 Key |
| `LLM_TEMPERATURE` / `LLM_MAX_TOKENS` | `0.3` / `1024` | 回答温度与最大输出 |
| `LLM_TIMEOUT` / `LLM_MAX_RETRIES` | `60` / `2` | 超时秒数与 429/5xx/网络错误重试次数 |
| `EMBEDDING_MODEL` / `RERANKER_MODEL` | `./models/...` | 本地目录或 HuggingFace 模型 ID |

### 召回与重排

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `VECTOR_TOP_K` / `BM25_TOP_K` | `6` / `6` | 两路各召回多少条 |
| `RERANK_TOP_N` | `3` | 最终交给大模型的片段数 |
| `RERANK_MIN_SCORE` | `0.1` | 重排阈值，低于它直接丢弃；设 0 关闭过滤 |
| `RERANK_MAX_CANDIDATES` | `8` | 送进重排的候选上限，直接决定重排耗时 |
| `RERANK_MAX_CHARS` / `RERANK_MAX_TOKENS` | `512` / `480` | 参与打分的正文长度上限 |
| `RERANK_CACHE_SIZE` | `2048` | 重排打分缓存条数 |
| `RRF_K` | `60` | RRF 平滑系数，越大越平权 |

### 切块与对话

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `400` / `80` | 字符数；400 字约 370 token，落在模型 512 窗口内 |
| `MAX_UPLOAD_MB` | `20` | 网页上传单文件上限 |
| `QUERY_REWRITE` | `true` | 追问改写；仅短问题或含指代时才真的调模型 |
| `HISTORY_MAX_MESSAGES` / `HISTORY_MAX_CHARS` | `10` / `4000` | 送给模型的历史预算 |

### 存储与后端

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `DATA_DIR` / `DOCS_DIR` / `CHROMA_DIR` | `data` / `data/docs` / `data/chroma_db` | 数据、资料与索引目录 |
| `CHROMA_COLLECTION` | `knowledge_base` | Chroma 集合名 |
| `CHROMA_MODE` | `embedded` | `embedded` 进程内嵌；`http` 外接 Chroma 服务 |
| `CHROMA_HOST` / `CHROMA_PORT` / `CHROMA_SSL` | `127.0.0.1` / `8000` / `false` | `CHROMA_MODE=http` 时使用 |
| `BM25_BACKEND` | `local` | `local` 进程内 BM25；`es` 外接 Elasticsearch |
| `ES_URL` / `ES_INDEX` | `http://127.0.0.1:9200` / `personal-kb-chunks` | `BM25_BACKEND=es` 时使用 |
| `EMBED_URL` / `RERANK_URL` / `INFER_TIMEOUT` | 空 / 空 / `60` | 把推理拆到独立进程时填写 |
| `WARMUP_MODELS` | `true` | 启动后后台预热嵌入/重排模型 |

默认 `embedded + local`，不需要任何外部服务；外接 Chroma / Elasticsearch 和独立推理进程都是可选项。

### 可选：把推理拆成独立进程

想让主进程不背模型（改代码重启更快、内存更可控）：

```bash
# 终端 A / B
.venv/Scripts/python -m uvicorn app.serve.embedding_api:app --port 8011
.venv/Scripts/python -m uvicorn app.serve.rerank_api:app --port 8012

# 终端 C
EMBED_URL=http://127.0.0.1:8011 RERANK_URL=http://127.0.0.1:8012 \
  .venv/Scripts/python -m uvicorn app.main:app --port 8010
```

不设置这两个变量即默认单进程模式，行为一致。

## 支持的文件

| 格式 | 处理方式 |
| --- | --- |
| `.md` / `.markdown` | 按标题层级分节切块，章节路径只用于向量化；围栏代码块整块保留；纯标题块过滤 |
| `.txt` | 按段落切块，UTF-8 / GB18030 自动识别 |
| `.pdf` | `pypdf` 逐页提取，合并中文行内断行、去掉英文断词连字符；扫描件需先 OCR；加密 PDF 会报错 |
| `.docx` | `python-docx` 按正文顺序取段落和表格，标题层级转成 Markdown `#` |

## 接口一览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/health` | 服务状态、文档/片段数、模型加载与所用模型名 |
| POST | `/api/chat` | 检索 + 作答，一次性返回；支持 `sources` 范围限定 |
| POST | `/api/chat/stream` | SSE 流式问答：`meta` → `delta` → `done` |
| GET | `/api/documents` | 已入库资料列表（不含纠错块）及模块归类 |
| GET | `/api/documents/preview?source=...` | 查看某份资料的分段内容与模块 |
| PUT | `/api/documents/module` | 手动设置/恢复资料的模块归类 |
| POST | `/api/documents/upload` | 上传单个文件并立即入库，重复内容返回跳过提示 |
| DELETE | `/api/documents?source=...` | 删除资料及其索引，`remove_file=false` 只删索引 |
| POST | `/api/ingest` | 扫描 `data/docs`，`{"rebuild": true}` 全量重建 |
| POST | `/api/notes` | `{title, content}` 存为笔记并入库，返回 `source` |
| POST | `/api/feedback` | 记录回答的点赞/点踩与原因 |
| GET | `/api/feedback` | 待改进列表：最新 verdict 为点踩且未处理的记录 |
| POST | `/api/feedback/resolve` | 标记反馈为 `resolved` / `ignored` |
| POST | `/api/corrections` | 写纠错文件到 `corrections/` 并入库 |
| GET | `/api/sessions` | 读取全部对话历史 |
| PUT | `/api/sessions/{id}` | 新建/覆盖保存会话（含重命名） |
| DELETE | `/api/sessions/{id}` | 删除会话 |
| GET | `/api/settings/llm` | 读取当前生效的大模型配置（Key 脱敏） |
| GET | `/api/settings/llm/key` | 读取完整 Key，供配置弹窗显示，禁止缓存 |
| PUT | `/api/settings/llm` | 保存页面配置到 `data/llm_settings.json` |
| POST | `/api/settings/llm/reset` | 删除页面配置，恢复 `.env` |
| POST | `/api/settings/llm/test` | 用表单配置测试连接 |
| POST | `/api/settings/llm/models` | 拉取 OpenAI 兼容服务的模型列表 |

流式问答示例：

```bash
curl -N -X POST http://127.0.0.1:8010/api/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "检索服务端口是多少"}'
```

SSE 事件：

```
event: meta   {"citations": [...], "standalone_query": "...", "model": "...",
               "context_chars": 537, "context_chunks": 2, "mode": "llm",
               "suggestions": [...], "near_misses": [...]}
event: delta  {"text": "增量文本"}
event: mode   {"mode": "extractive", "model": ""}    # 仅当流式调用大模型失败降级时出现
event: done   {"took_ms": 1234}
event: error  {"message": "..."}                    # 兼容保留，正常情况下改为兜底回答
```

`ChatRequest` 可传 `sources: ["uploads/xxx.md"]` 只在这些来源里检索；`mode` 为 `llm` / `extractive` / `no_result`。

## 数据与持久化

| 路径 | 内容 | 可再生 |
| --- | --- | --- |
| `data/docs/` | 原始资料；上传在 `uploads/`，笔记在 `notes/`，纠错在 `corrections/` | **否** |
| `data/chroma_db/` | 向量索引与 `ingest_manifest.json` 入库清单 | 是，`--rebuild` 可重建 |
| `data/sessions.json` | 对话历史 | 否（建议备份） |
| `data/feedback.jsonl` / `data/feedback_status.json` | 反馈记录与处理状态 | 否 |
| `data/llm_settings.json` | 页面保存的大模型配置（含 Key） | 否 |
| `data/modules.json` | 手动模块归类 | 否 |
| `models/` | 本地嵌入 / 重排模型 | 可重新下载 |
| `.env` | 环境配置与 LLM Key | 否 |

运行时数据、模型、`data/docs/uploads/` 等均已加入 `.gitignore`，不会进入版本库。

## 目录结构

```
app/
  main.py            FastAPI 入口、页面挂载、模型预热
  config.py          环境变量配置
  schemas.py         请求 / 响应模型
  evaluate.py        检索评测 CLI
  routers/
    health.py        健康检查与模型状态
    chat.py          同步 / SSE 问答、仅检索兜底、推荐追问
    documents.py     资料列表 / 预览 / 上传 / 删除 / 笔记 / 模块
    learning.py      反馈、待改进、纠错入库
    model_settings.py 页面大模型配置、测试连接、模型列表
    sessions.py      服务端对话历史
  services/
    ingest.py        解析、切块、增量入库、内容去重（含 CLI）
    store.py         Chroma 访问层（唯一接触向量库的地方）
    embedding.py     本地向量化
    retriever.py     向量 + BM25 召回、RRF、重排、纠错加权、范围过滤
    keyword.py       Elasticsearch 关键词检索（可选）
    reranker.py      本地 / 远程重排与打分缓存
    llm.py           OpenAI 兼容调用（同步 / 流式 / 重试）
    llm_settings.py  运行时大模型配置
    conversation.py  历史预算与追问改写
    modules.py       资料模块自动归类与手动映射
  serve/             可选独立推理服务（embedding_api / rerank_api）
  static/
    index.html       单文件网页界面（无构建步骤）
    mermaid.min.js   本地 Mermaid 渲染库
data/                运行时数据（默认被 git 忽略）
docs/                流程与开发文档
eval/                评测语料与题目
tests/               pytest 测试
models/              本地模型目录（被 git 忽略）
Dockerfile / compose.yaml / .env.example / .dockerignore
pyproject.toml / uv.lock
```

## 检索评测

内置小语料和 7 道题（5 正例 + 2 负例），使用独立临时索引，不碰你的数据：

```bash
.venv/Scripts/python -m app.evaluate --demo
```

对自己的索引评测，题目用 JSONL：

```json
{"question": "白露项目的服务端口是多少？", "sources": ["bailu.md"], "answerable": true}
{"question": "食堂午饭几点开始？", "sources": [], "answerable": false}
```

```bash
.venv/Scripts/python -m app.evaluate eval/questions.jsonl --top-k 3 \
  --vector-top-k 10 --bm25-top-k 10 --min-score 0.2
```

输出 `Hit@K`、`Recall@K`、`MRR`、负例拒答率和平均耗时，调参前后各跑一次即可对比。

## 测试

```bash
.venv/Scripts/python -m pytest
# macOS / Linux: .venv/bin/python -m pytest
```

测试覆盖切块、检索融合与纠错加权、问答降级、入库清单、反馈与纠错闭环、会话存储等。

## 常见问题

**启动报端口被占用**：换端口，例如 `--port 8011` 或设置 `KB_PORT=8011`；检查是否同时开了 Docker 容器和本机进程。

**第一次提问要等十几秒**：模型在加载。保持 `WARMUP_MODELS=true`，启动后先等后台预热完成（可以访问 `/api/health` 看 `embedder_loaded`）。

**回答总是「没有找到相关内容」**：先看 `/api/health` 的 `chunks` 是否为 0；不是 0 就检查「范围」下拉是否限定得太窄、`RERANK_MIN_SCORE` 是否过高，或查看 SSE `meta` 里实际命中了哪些片段。

**模型接口报错 / 断网了怎么办**：会自动切换为仅检索模式，回答下方提示「当前为仅检索模式」，直接摘录命中片段；恢复网络后在页面「模型配置」里点测试连接即可。

**改了切块参数但效果没变**：入库清单按 SHA-256 判断文件是否变化，切块参数变了需要重建：`python -m app.services.ingest --rebuild`，或在资料架点「重建索引」。

**上传提示「内容与《X》相同，已跳过」**：上传前会用 SHA-256 对比已入库文件，同内容不同文件名不会重复入库；确实需要两份可以修改内容或先删除原资料。

**纠错为什么不在资料架里**：纠错块标记为 `kind="correction"`，专门用于检索加权，不会混进普通资料列表；在「待改进」里写纠错后会自动标记对应反馈为已解决。

**模型下载慢**：设置 `HF_ENDPOINT=https://hf-mirror.com` 后重新下载；Docker 运行需要先把模型放到项目根的 `models/` 下。

**能在局域网访问吗**：默认不能，只监听 `127.0.0.1`。需要时设置 `KB_HOST=0.0.0.0`，但本服务没有内置登录认证，且模型配置接口可读取已保存的 Key，请只在可信本机网络使用或放在带认证的反向代理后面。

**数据备份**：至少备份 `data/docs/`、`data/sessions.json`、`data/feedback.jsonl`、`data/feedback_status.json`、`data/llm_settings.json`、`data/modules.json` 和 `.env`；`data/chroma_db/` 与 `models/` 可以重建或重新下载。

## 开发与文档

- 开发流程、分层边界、常见改动手册：[docs/DEVELOPMENT.md](docs/DEVELOPMENT.md)
- 入库链与问答链的完整步骤、参数、失败降级：[docs/FLOW.md](docs/FLOW.md)

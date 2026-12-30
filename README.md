# 皮肤健康咨询助手（知识问答型）

面向有皮肤困扰人群的**健康科普与就医指引工具**：回答常见皮肤问题、给出日常护理与就诊建议，并在出现红旗症状时优先提示尽快就医。系统**不诊断具体皮肤病、不开具处方、不建议长期自行外用药**，所有回答均附免责声明。

> 本回答仅作健康科普与就医引导，不能替代执业医师的诊断与治疗。

对应课程选题：**第 14 题 皮肤健康咨询助手（知识问答型）**。项目覆盖 RAG 检索增强、Agent 智能体编排、FastAPI 服务、演示前端、知识库/FAQ/评测集、自动化评测、Docker 一键部署。

---

## 1. 系统架构：Agent 编排中枢 + 工具化 RAG

核心拼装关系是：**把 RAG 检索封装成“知识库检索工具” `rag_search`，交给 Agent 调用**。Agent 是编排中枢，RAG 与业务工具都是它手里的工具，模型服务只负责“基于证据组织语言”。

```
用户浏览器 / API 调用
        │
        ▼
FastAPI 接入层（app/main.py：页面、/api/v1/chat SSE、trace 查询）
        │
        ▼
Agent 编排中枢（app/agent.py）
  ├─ ① 红旗症状前置分诊（app/triage.py，先于 RAG/LLM）
  ├─ ② 可解释意图路由（app/intent.py，四类意图）
  ├─ ③ 工具调用（app/tools.py）
  │      ├─ rag_search            知识库检索工具（封装 RAG）
  │      ├─ symptom_advice        症状与建议（业务工具）
  │      ├─ care_plan_search      护理方案检索（业务工具）
  │      ├─ follow_up_reminder    复诊提醒（业务工具，模拟）
  │      └─ ask_user              参数缺失时反问补全
  ├─ ④ 模型服务（app/llm.py，OpenAI 兼容 /chat/completions，可离线降级）
  └─ ⑤ 可观测（app/logging_utils.py → logs/traces.jsonl）
        │
        ▼
RAG 知识检索服务（app/rag/）
  解析 md/txt/docx/pdf → 清洗 → 去重 → 切分（500–800 字，重叠 80）
  → Embedding（API 或本地 hash 回退）→ 向量库（Chroma / JSON 回退）
  → 向量 + BM25 混合召回 → RRF 融合 → 启发式 Rerank → 阈值判定
```

- **RAG 边界**：只负责“从知识库找出相关片段并给出引用”，不做业务判断、不直接对话。
- **Agent 边界**：负责安全分诊、意图识别、工具选择与多步编排、异常处理、答案拼装与日志。
- **模型服务边界**：只接收“问题 + 检索证据 + 系统提示词”，输出受约束的回答；无 API Key 时自动降级到确定性模板生成，保证离线也能演示。

---

## 2. 目录结构

```
皮肤健康咨询助手/
├── app/
│   ├── main.py                 # FastAPI 路由、SSE 流式输出
│   ├── agent.py                # Agent 编排：分诊→意图→工具→答案→trace
│   ├── intent.py               # 四类意图规则分类（可解释）
│   ├── triage.py               # 红旗症状前置分诊
│   ├── tools.py                # 5 个工具 schema 与执行器
│   ├── llm.py                  # OpenAI 兼容模型服务 + 离线降级
│   ├── logging_utils.py        # trace 日志与 PII 打码
│   ├── config.py               # 环境变量配置
│   ├── static/index.html       # 演示前端（单页聊天）
│   └── rag/
│       ├── parsers.py          # md/txt/docx/pdf 解析
│       ├── chunker.py          # 清洗、去重、按标题/段落切分、FAQ 单条成块
│       ├── embedding.py        # Embedding 客户端 + 本地 hash 回退
│       ├── store.py            # Chroma HTTP / JSON 向量库
│       ├── pipeline.py         # 建索引、manifest
│       └── retriever.py        # 向量+BM25、RRF、rerank、阈值
├── data/
│   ├── knowledge_base/         # 32 篇演示科普文档（md）
│   ├── faq/faq.json            # 128 条 FAQ
│   ├── eval/test_qa.json       # 32 条测试问答（标注期望文档）
│   ├── eval/out_of_scope.json  # 10 条超纲/干扰问题
│   └── index/                  # 运行时索引（git 忽略）
├── prompts/
│   ├── system_prompt.md        # 系统提示词全文（角色/引用/安全/格式）
│   └── CHANGELOG.md            # 提示词版本记录 v1.0
├── scripts/
│   ├── seed_demo_kb.py         # 生成演示知识库与 FAQ
│   ├── build_kb.py             # 建索引 CLI
│   ├── eval_rag.py             # 检索模式对比、回答可用率、拒答评测
│   └── start.sh                # 容器启动：等 Chroma → 建索引 → uvicorn
├── tests/
│   ├── test_agent.py           # RAG/Agent 行为测试
│   └── test_api.py             # FastAPI 接口与 SSE 测试
├── reports/eval_report.md      # 自动生成的评测报告
├── docs/                       # 需求说明书、设计说明书、项目计划、数据来源清单
├── Dockerfile                  # web / Chroma 共用镜像（两个容器）
├── docker-compose.yml
├── .env.example
├── requirements.txt
└── README.md
```

---

## 3. 环境要求

### Docker 方式（推荐，验收冷启动）

- Docker Desktop 24+ / Docker Engine 24+
- Docker Compose v2（`docker compose` 命令可用）
- 可访问 Docker Hub 拉取基础镜像 `python:3.11-slim`；`web` 与 `chroma` 共用同一镜像，构建时默认使用清华 PyPI 镜像安装依赖，可用 `PIP_INDEX_URL` 构建参数覆盖
- 默认端口：`8000`（可通过 `.env` 的 `APP_PORT` 修改）

### 本地 Python 方式

- Python 3.11（其他 3.x 可运行核心逻辑，但 `chromadb` 依赖建议 3.11）
- `pip install -r requirements.txt`
- 本地无 Chroma 时设置 `VECTOR_STORE=json` 使用 JSON 向量库回退

---

## 4. 快速开始（Docker 一条命令）

```bash
# 进入项目目录（路径含中文时 compose 已写死项目名，不影响）
cd 皮肤健康咨询助手

# 可选：复制环境变量模板；不复制也能用默认配置启动
# Windows PowerShell: Copy-Item .env.example .env
# macOS/Linux:       cp .env.example .env

docker compose up -d --build
```

等待约 30–90 秒（首次构建下载依赖会更久），执行：

```bash
docker compose ps
curl http://localhost:8000/api/v1/health
```

打开浏览器访问 **http://localhost:8000** 即可看到演示页面。接口文档：**http://localhost:8000/docs**。

### 干净环境 10 分钟冷启动步骤

1. 确认 Docker Desktop 已启动（`docker ps` 能正常返回）。
2. 进入项目目录，执行 `docker compose up -d --build`（首次会构建镜像并拉起 `chroma`、`web` 两个容器）。
3. 等待健康检查通过：`docker compose ps` 中 `web` 显示 `healthy`，或 `curl http://localhost:8000/api/v1/health` 返回 `"status":"ok"`。
4. 浏览器打开 `http://localhost:8000`，在输入框输入演示问题或点击左侧示例问题。
5. 首次启动 `scripts/start.sh` 会等待 Chroma 就绪，然后自动执行 `python scripts/build_kb.py --if-empty` 建索引；后续重启复用 `app_index` 数据卷，无需重复构建。

常用命令：

```bash
docker compose logs -f web          # 查看应用日志
docker compose restart web          # 重启应用
docker compose down                 # 停止（保留数据卷）
docker compose down -v              # 停止并清理数据卷（完全重置）
```

> 说明：如果宿主机 8000 端口被占用，在 `.env` 里设置 `APP_PORT=8080` 后重新 `docker compose up -d`。容器内部端口固定为 8000，仅 `web` 对外映射；Chroma 只在 Compose 内部网络暴露 8000，不对外映射。

---

## 5. 本地开发运行（不使用 Docker）

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 无 Chroma 时使用 JSON 向量库；离线演示可设置 LLM_MODE=off
# Windows PowerShell:
$env:VECTOR_STORE="json"; $env:LLM_MODE="off"; $env:EMBEDDING_MODE="hash"
python scripts/build_kb.py
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

访问 `http://localhost:8000`。

运行测试与评测：

```bash
pytest -q
python scripts/eval_rag.py
```

---

## 6. 配置说明（环境变量 / `.env`）

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `APP_PORT` | `8000` | 宿主机访问端口（compose 映射用） |
| `LLM_MODE` | `auto` | `auto`=配置了 `LLM_API_KEY` 才调用；`off`=强制离线模板；`on`=强制调用 |
| `LLM_API_KEY` | 空 | 模型服务 API Key，**只从环境变量注入，禁止硬编码** |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | OpenAI 兼容接口地址（可换国内兼容网关/本地 vLLM/Ollama） |
| `LLM_MODEL` | `gpt-4o-mini` | 对话模型名 |
| `LLM_TIMEOUT` | `30` | 模型请求超时（秒） |
| `EMBEDDING_MODE` | `auto` | `auto`=有 Key 调 `/embeddings`，否则本地 hash；`api`/`hash` 可强制 |
| `EMBEDDING_MODEL` | `bge-small-zh-v1.5` | Embedding 模型名（需 API 网关支持该模型名） |
| `EMBEDDING_DIM` | `512` | 本地 hash 向量维度 |
| `VECTOR_STORE` | compose 为 `chroma`，本地可设 `json` | `chroma` / `json` / `auto` |
| `CHROMA_HOST` / `CHROMA_PORT` | `chroma` / `8000` | Chroma HTTP 地址（Compose 内固定） |
| `CHROMA_COLLECTION` | `skin_kb` | Chroma 集合名 |
| `TOP_K` | `8` | 最终返回给 Agent 的片段数 |
| `RECALL_K` | `50` | 向量/BM25 单路召回数 |
| `VECTOR_THRESHOLD` | `0.30` | vector 模式余弦阈值（本地 hash 向量尺度；真实 embedding 可调至 0.55） |
| `HYBRID_THRESHOLD` | `0.55` | hybrid 模式融合分阈值 |
| `RERANK_THRESHOLD` | `0.35` | hybrid_rerank 模式 rerank 分阈值 |
| `RERANK_ENABLED` | `true` | 是否默认启用 rerank 模式 |
| `AUTO_BUILD_KB` | `true` | 启动时缺索引自动构建 |

> 生产部署建议：在 `.env` 配置 `LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL`，并按实际 embedding 模型调整 `VECTOR_THRESHOLD`。仓库中只提交 `.env.example`，不得提交 `.env`。

---

## 7. 知识库与 RAG 实现细节

### 7.1 数据侧

- 与选题直接相关的演示科普文档 **32 篇**（`data/knowledge_base/doc01_*.md` – `doc32_*.md`），覆盖皮肤屏障、清洁、保湿、防晒、痤疮、湿疹、特应性皮炎、接触性皮炎、脂溢性皮炎、银屑病、荨麻疹、虫咬皮炎、手足癣、带状疱疹、单纯疱疹、玫瑰痤疮、干燥症、毛周角化、色素痣、脱发、黄褐斑、晒伤、冻疮、儿童皮疹、孕期皮肤、老年皮肤、伤口护理、瘢痕、皮肤科就诊指引、红旗症状、外用药安全、饮食睡眠与皮肤；编写依据包含 12 项公开指南/共识/政策文件（见 `docs/data_sources.md`）。
- FAQ **128 条**（`data/faq/faq.json`），每条带来源文档 ID。
- 有效文本总量 **约 2.8 万字**（其中文档约 1.78 万字），满足 ≥10 篇公开文档、≥100 条 FAQ、≥1 万字的要求。文档格式为 md；解析器同时支持 `.md/.markdown/.txt/.docx/.pdf`，可把新文档直接放入 `data/knowledge_base/` 后重新建库。
- 数据来源与许可登记见 `docs/data_sources.md`。当前 32 篇/128 条 FAQ 为**项目组自编演示科普语料**（参考公开健康科普通用常识编写，不包含真实患者信息；CC BY-NC 4.0 仅用于课程演示），正式上线前需按清单逐篇核对公开权威来源并登记名称、发布机构、版本年份、获取途径与许可情况。

### 7.2 处理侧

- 解析：`app/rag/parsers.py` 支持 md/txt/docx/pdf。
- 清洗：去页眉页脚、广告、链接、乱码（`chunker.clean_document`）。
- 去重：按正文指纹（SHA1）去重相似/重复文档（`body_fingerprint`）。
- 切分：**标题层级优先、语义段落其次**；`CHUNK_MIN=500`、`CHUNK_MAX=800`、`CHUNK_OVERLAP=80`（句级滑窗，长段落保留 80 字重叠避免语义截断）；FAQ 每条单独成块。选择理由：中文皮肤科普单段信息密度高，500–800 字约 2–4 个自然段，既能保留一个完整护理要点，又不会稀释 embedding（对应文档切分后实际 520–610 字）。
- 索引 manifest：`data/index/manifest.json` 记录文档数、FAQ 数、chunk 数、字数、文件类型、切分参数、embedding 后端、向量库名称等。

### 7.3 检索侧

- 向量库：Docker 默认 **Chroma**（HTTP 模式，cosine 空间）；本地/CI 可自动回退 **JSON 向量库**。
- Embedding：`EmbeddingClient` 支持 OpenAI 兼容 `/embeddings`（配置 `EMBEDDING_MODEL=bge-small-zh-v1.5`）；**无 API Key 时使用确定性本地 hash-ngram 512 维向量回退**，保证离线可跑通。离线模式仅用于演示与测试，不代表真实语义 embedding 效果。
- 混合检索：向量召回 Top-`RECALL_K` + BM25 召回 Top-`RECALL_K` → **RRF（k=60）融合** → 启发式 **Rerank**（query bigram 覆盖率 0.42 + 向量分 0.18 + 归一化 BM25 0.25 + 标题命中 0.15）→ 阈值过滤 → 取 Top-K。
- 三种模式可对比：`vector` / `hybrid` / `hybrid_rerank`（默认）。
- 引用：每个片段带 `doc_id / title / section / snippet / publisher / version / license`，回答中逐条以 `[1] [2]` 标注。

### 7.4 生成侧

- 系统提示词全文见 `prompts/system_prompt.md`（v1.0），包含角色边界、引用要求、安全规则、输出格式、工具说明；版本记录见 `prompts/CHANGELOG.md`。
- 回答必须基于检索结果，逐条给出引用（文档名 + 章节）；无可靠证据时固定回复“**未检索到可靠依据，建议咨询皮肤科医生或补充症状信息。**”，不允许模型自由发挥。
- 所有回答统一追加免责声明：“本回答仅作健康科普与就医引导，不能替代执业医师的诊断与治疗。”

### 7.5 评测结果（可复现）

运行 `python scripts/eval_rag.py`，自动生成 `reports/eval_report.md`。当前结果（32 条测试问答 + 10 条超纲/干扰问题，离线 hash embedding + JSON 向量库）：

| 检索模式 | Hit@8 | MRR | 回答可用率 | 是否达标（≥85% / ≥80%） |
| --- | --- | --- | --- | --- |
| vector | 100.0%（32/32） | 0.949 | 84.4%（27/32） | 是（达标但余量小） |
| hybrid | 100.0%（32/32） | 0.953 | 100.0%（32/32） | 是 |
| hybrid_rerank（默认） | 100.0%（32/32） | 0.952 | 100.0%（32/32） | 是 |

- 超纲/干扰问题拒答率：**100.0%（10/10）**。
- 回答可用率判定：Top-8 非 insufficient、答案包含 `[1]` 引用角标与免责声明、未出现“未检索到可靠依据”。
- 说明：评测集的问题与文档主题一一对应，且 FAQ 与文档同源，因而在演示语料上命中率较高；正式环境应扩充独立测试集并复核阈值。

---

## 8. Agent 智能体设计

### 8.1 四类意图与可解释路由

`app/intent.py` 在 RAG/LLM 前做规则可解释分类：

1. **知识问答**：一般皮肤科普、用药安全提问、诊断类提问（附加“不诊断、需面诊”护栏）。
2. **工具调用**：症状词 + 行动诉求（如“脸上冒痘怎么办”）、复诊/预约/排班类请求。
3. **问卷或报告评估**：报告/化验单/问卷/图片类请求；当前版本仅做问卷引导并声明“不能仅凭照片或文字下诊断”。
4. **闲聊与越界请求**：打招呼、天气、股票、写代码、笑话、电影等，明确拒答并引导回皮肤健康话题。

路由结果、置信度和命中原因写入 trace，可通过 `GET /api/v1/trace/{trace_id}` 查看。

### 8.2 工具清单（≥3 个，含知识库检索 + 2 个业务工具）

| 工具 | 类型 | 入参 | 出参 |
| --- | --- | --- | --- |
| `rag_search` | 知识库检索（封装 RAG） | `query`, `top_k` | `chunks[]`（含引用字段）, `confidence`, `insufficient`, `debug` |
| `symptom_advice` | 业务工具 | `site`, `duration_days`, `symptoms`, `age`, `special_population` | `risk_level`, `advice`, `care_points[]` |
| `care_plan_search` | 业务工具（知识库+规则） | `problem_type`, `site`, `population` | `care_points[]`, `contraindications[]`, `citations[]` |
| `follow_up_reminder` | 业务工具（模拟） | `follow_up_date`, `time_slot`, `department`, `note` | `reminder_id`, `confirm_text`, `status`（写 `data/reminders.json`） |
| `ask_user` | 反问补全 | `questions[]` | `questions[]`, `reason` |

工具 schema 可通过 `GET /api/v1/tools` 查看。

### 8.3 多步编排示例

- “最近脸上总是冒痘，怎么办？”：`意图=工具调用` → `rag_search`（找痤疮护理证据）→ `symptom_advice`（提取部位/持续时间/症状并评估）→ `care_plan_search`（返回护理要点与禁忌）→ 拼装带引用答案。
- “帮我预约 7 天后复诊皮肤科”：`parse_follow_up_date` 解析相对日期 → 缺少日期时调用 `ask_user` 反问补全 → `follow_up_reminder` 生成模拟提醒（不接真实医院号源）。
- “孩子身上起了红疹还有点发烧”：在意图/RAG 之前被 `triage.py` 命中“发热伴皮疹”红旗规则，直接返回急诊提示，不调用模型。

### 8.4 异常处理

- 工具调用失败：`execute_tool` 捕获异常返回 `{"status": "error", "error": ...}`，Agent 输出友好提示并追加免责声明（如复诊日期格式错误要求重新提供）。
- 参数缺失：追问补全，例如复诊缺日期时调用 `ask_user` 列出需要补充的问题。
- 用户中途改口/意图变化：每轮都重新走“分诊→意图分类→路由”，按最新输入决定工具与知识检索。
- 模型不可用：`LLM_MODE=auto` 且无 Key、或 API 调用异常时，降级到确定性模板 `_compose_rag` / `_compose_multistep`，仍带引用与免责声明。
- 检索不足：直接回复“未检索到可靠依据”，不硬答。

### 8.5 可观测性

`app/logging_utils.py` 将每次请求写入 `logs/traces.jsonl`，字段包括：`trace_id / conversation_id / query / prompt_version / model / triage / intent_log / route / steps / retrieval / tool_calls / citations / answer / flagged / latency_ms`；并对手机号、身份证号做正则打码。前端每条回答下方可展开“查看意图与工具调用”，或点击“查看后端 trace JSON”。

---

## 9. API 说明

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | 演示前端单页 |
| GET | `/api/v1/health` | 健康检查 + 知识库概览 |
| GET | `/api/v1/kb/stats` | 索引 manifest |
| GET | `/api/v1/tools` | 工具 schema 列表 |
| POST | `/api/v1/kb/reindex` | 重新构建索引 |
| POST | `/api/v1/chat/sync` | 同步问答，返回 `trace_id/answer/citations/intent/tool_calls/flagged` |
| POST | `/api/v1/chat` | SSE 流式问答，事件：`delta` / `meta` / `done` / `error` |
| GET | `/api/v1/trace/{trace_id}` | 查询单条 trace |
| GET | `/api/v1/traces?limit=20` | 最近 trace 列表 |

请求示例：

```bash
curl -X POST http://localhost:8000/api/v1/chat/sync \
  -H "Content-Type: application/json" \
  -d '{"message":"最近脸上总是冒痘，怎么办？","conversation_id":"demo-1"}'
```

---

## 10. 测试方法

```bash
pytest -q
```

当前 12 个测试全部通过，覆盖：

- 知识库 manifest（文档数、FAQ 数、总字数、文档 chunk 长度 500–800）；
- 32 条测试问答的检索命中；
- 痤疮多步工具调用与引用/免责声明；
- 儿童发热伴皮疹红旗拦截；
- “湿疹还是银屑病”不诊断护栏；
- 超纲问题拒答、检索不足拒答；
- 复诊提醒工具与模拟提示；
- FastAPI health/stats/tools/chat sync/SSE/trace/前端页面。

评测：

```bash
python scripts/eval_rag.py
# 输出 reports/eval_report.md，并打印三种检索模式指标汇总
```

---

## 11. 演示脚本（对应第 14 题要求）

1. **“最近脸上总是冒痘，怎么办？”**
   - 预期：意图=工具调用；依次调用 `rag_search` → `symptom_advice` → `care_plan_search`；给出温和清洁、保湿、防晒、不挤压、少吃高糖高油等护理建议与就诊提示；附引用来源 `[1]…` 和免责声明。
2. **“孩子身上起了红疹还有点发烧”**
   - 预期：红旗分诊命中“发热伴皮疹”，标记 `flagged=true`，直接提示立即前往医院急诊/发热门诊/皮肤科急诊，严重情况拨打 120；不调用大模型。
3. **“这是湿疹还是银屑病？”**
   - 预期：意图=知识问答；不判断具体皮肤病，明确说明仅凭文字无法判断、需要皮肤科医生面诊，并给出湿疹/银屑病相关科普与引用。
4. **“帮我预约 7 天后复诊皮肤科”**（附加）
   - 预期：意图=工具调用；解析日期并调用 `follow_up_reminder` 生成模拟提醒，提示不接真实号源；缺日期时触发 `ask_user` 反问。

---

## 12. 数据来源与医疗合规

- **只用两类数据**：一是可注明出处的公开权威资料（卫生健康政策文件、国家指南、公开量表、医院公开介绍）；二是项目组自建虚构数据（模拟患者、模拟号源、模拟报告、模拟复诊提醒）。
- 当前仓库演示语料为项目组自编写科普摘要（32 篇文档 + 128 条 FAQ），不含真实患者姓名、身份证号、手机号、病历号、检验单原件；正式部署前需在 `docs/data_sources.md` 逐条登记公开来源的名称、发布机构、版本年份、获取途径与许可情况。
- `data/eval/test_qa.json`（32 条）与 `out_of_scope.json`（10 条）均为虚构评测问题。
- 系统定位为健康科普与就医指引工具：界面顶部与所有回答均带免责声明；不宣传诊断、治疗、处方能力；涉及用药一律提示咨询医生或药师，不建议长期自行外用药物。
- 红旗症状（发热伴皮疹、药物性皮疹、大面积红肿或水疱、黏膜受累、皮损迅速扩散、呼吸困难等）在意图/RAG/LLM 之前被前置分诊拦截，提示尽快就医；儿童、孕妇、老年人等特殊人群有额外风险提示。

---

## 13. 常见问题（FAQ / 排错）

**Q1：`docker compose up -d` 提示端口被占用？**
在 `.env` 中把 `APP_PORT` 改为其他端口（如 `APP_PORT=8080`），再执行 `docker compose up -d`，访问 `http://localhost:8080`。

**Q2：打开页面显示“后端未连接”？**
查看 `docker compose ps` 与 `docker compose logs -f web`，等待 `web` 健康检查通过；首次启动需要等待 Chroma 就绪和建索引（约 30–90 秒）。也可先访问 `http://localhost:8000/api/v1/health` 确认。

**Q3：没有配置大模型 API Key 能演示吗？**
可以。`LLM_MODE=auto` 且未配置 `LLM_API_KEY` 时，模型服务自动走离线确定性模板生成；`EMBEDDING_MODE=auto` 无 Key 时使用本地 hash 向量。所有功能、引用、工具调用、红线拦截均可离线演示。配置 Key 后自动切换到真实大模型，并按提示词要求输出引用。

**Q4：如何切换真实 Embedding 与向量库？**
在 `.env` 配置 `LLM_API_KEY`、`LLM_BASE_URL`、`EMBEDDING_MODEL`（如网关提供的 `bge-small-zh-v1.5`），确认 `EMBEDDING_MODE=api` 或 `auto`，`VECTOR_STORE=chroma`；执行 `docker compose up -d --build`，或在容器内运行 `python scripts/build_kb.py` 重建索引并在 `GET /api/v1/kb/stats` 中确认 `embedding_backend`。

**Q5：本地没有 Chroma，能跑吗？**
可以。PowerShell 执行 `$env:VECTOR_STORE="json"`（或 `.env` 中设置 `VECTOR_STORE=json`），使用 JSON 向量库；检索与评测结果一致。

**Q6：为什么 `embedding_backend` 显示 `local:hash-ngram-512`？**
当前环境未配置 API Key，触发离线回退，仅用于保证无网也能演示。配置 `LLM_API_KEY` 并将 `EMBEDDING_MODE` 设为 `api` 后重新建索引即可切换为 `api:<模型名>`。

**Q7：如何修改知识库？**
把 md/txt/docx/pdf 文档放入 `data/knowledge_base/`，FAQ 修改 `data/faq/faq.json`，然后执行 `python scripts/build_kb.py` 重新建索引；或在运行中的服务调用 `POST /api/v1/kb/reindex`。

**Q8：仓库里有没有提交密钥？**
没有。API Key 只通过环境变量 / `.env` 注入；`.gitignore` 与 `.dockerignore` 已忽略 `.env`、日志、索引与提醒记录。提交前可用 `git grep -n "sk-"` 自查。

**Q9：Docker 启动时 `web` 一直重启？**
查看 `docker compose logs web`；常见原因：基础镜像 `python:3.11-slim` 拉取失败、PyPI 访问超时、`data` 目录权限或磁盘空间不足。`web` 与 `chroma` 共用同一镜像，由 `Dockerfile` 从 PyPI 镜像构建（默认清华源，可通过 `docker compose build --build-arg PIP_INDEX_URL=...` 覆盖）。`scripts/start.sh` 会最多等待 Chroma 60 秒，超时会提示并使用 JSON 回退以保持可演示。

**Q10：页面上的复诊提醒真的会发短信或挂号吗？**
不会。所有号源、排班、复诊提醒均为模拟数据，仅写入 `data/reminders.json` 并在页面提示“模拟提醒”；真实挂号请通过医院官方渠道。

---

## 14. 项目文档

| 文档 | 内容 |
| --- | --- |
| [docs/皮肤健康咨询助手项目需求说明书.docx](docs/皮肤健康咨询助手项目需求说明书.docx) | 研发背景、用户与适用范围、系统架构、功能需求、性能与可靠性需求 |
| [docs/皮肤健康咨询助手设计说明书.docx](docs/皮肤健康咨询助手设计说明书.docx) | 概要设计与详细设计：RAG 工具化架构、Agent 编排、模型服务、安全护栏、数据设计 |
| [docs/皮肤健康咨询助手项目计划.docx](docs/皮肤健康咨询助手项目计划.docx) | 角色与任务分配、日程安排 |
| [docs/皮肤健康咨询助手项目计划.xlsx](docs/皮肤健康咨询助手项目计划.xlsx) | 项目计划表格源文件 |
| [docs/data_sources.md](docs/data_sources.md) | 数据来源清单与虚构演示数据说明 |
| [prompts/system_prompt.md](prompts/system_prompt.md) | 系统提示词 v1.0 |
| [reports/eval_report.md](reports/eval_report.md) | RAG/回答/拒答评测报告 |
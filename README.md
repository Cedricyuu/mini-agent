# Mini Agent

一个从零实现的本地 Agent。Python 负责模型决策、工具循环、上下文管理和 SQLite 持久化，FastAPI 提供接口，React + TypeScript 展示聊天和执行轨迹。主流程不依赖 Agent 框架。

## 笔试材料导航

- **项目运行**　[启动项目](#启动项目) 后，无需密钥即可按 [演示流程](#演示流程) 验证双窗口、工具追问和滚动摘要。自由对话请先完成 [模型配置](#模型配置)。
- **实现说明**　[系统设计](#系统设计) · [记忆召回与放置](#记忆召回与放置)
- **测试验收**　[验收清单](#验收清单) · [运行测试](#运行测试)
- **开发记录**　[AI Prompt 与问题解决记录](AI_PROMPTS.md)
- **架构设计题**　[第 4 题 · Agent 的幂等性与重试设计](ARCHITECTURE.md)

## 启动项目

下面的命令使用 **PowerShell 7.1+**，从含 `backend` 和 `frontend` 的项目根目录开始。需要安装 [uv](https://docs.astral.sh/uv/) 和 [Node.js](https://nodejs.org/)（推荐 22.12+ 或 24）。后端用 `.python-version` 固定 Python 3.12，uv 可按需安装对应解释器。首次安装依赖需要联网或已有包缓存。

### 首次启动本地演示

在一个新终端中依次执行。前端构建完成后由后端提供页面，只需保留一个服务。

```powershell
Set-Location .\frontend
npm.cmd ci
npm.cmd run build

Set-Location ..\backend
uv sync --locked
Remove-Item Env:OPENAI_API_KEY -ErrorAction SilentlyContinue
$env:MINI_AGENT_TOKENIZER = 'bytes'
uv run --locked uvicorn app.main:app --host 127.0.0.1 --port 8000
```

看到 `Application startup complete` 后打开 [聊天工作台](http://127.0.0.1:8000/)。页头应显示 **本地演示**。[配置接口](http://127.0.0.1:8000/api/config) 会返回 `demo: true` 和 6 个工具名。[交互式 API 文档](http://127.0.0.1:8000/docs) 可用于手动发请求。

- `Ctrl+C` 停止服务。相同终端、相同配置下再次启动，只需在 `backend` 中执行最后一行。
- 环境变量只在当前终端及其子进程生效。`bytes` 让演示无需下载分词表。安装完依赖后，演示不需要模型服务或天气服务。
- 修改前端后重新构建。开发时也可以保持后端在 8000 端口运行，另开终端进入 `frontend`，执行 `npm.cmd run dev`，打开 Vite 输出的网址。`/api` 会代理到本机 8000 端口。

## 演示流程

**演示模式仅识别预设问题。** 可点击示例卡片直接发送，也可逐字复制下表的消息，保留标点、空格和乘号 `×`。模型决策由本地脚本模拟，天气采用固定样例。计算、知识库检索、待办写入、摘要保存和执行日志均走实际代码。

首次启动会生成 3 个示例会话。为了让下列结果可重复，每组操作都从 **新建会话** 开始。刷新会保留会话地址与已保存消息。两个窗口打开同一个 `/chat/{id}` 会看到同一段历史。

### 复现原题的两个窗口

同一浏览器开两个标签页，都进入工作台，**每个标签页各点一次「新建会话」**，确认地址末尾的 ID 不同。

| 步骤 | 操作 | 预期结果 |
| --- | --- | --- |
| 1 · 窗口 A | 点「天气与提醒」，或发送 `帮我查一下上海明天的天气，如果下雨就记个带伞的待办。` | `weather → todo_add`，模拟小雨，新增「出门记得带伞」 |
| 2 · 窗口 B | 点「周报与待办」，或发送 `帮我写周报并记个提交周报的待办。本周完成登录联调，下周做回归测试。` | `search → todo_add`，按模拟模板生成周报，新增「提交周报」 |
| 3 · 两个窗口 | 分别刷新后发送 `我的待办有哪些？` | 每个窗口通过 `todo_list` 只查到自己的一条待办 |
| 4 · 窗口 A | 发送 `把刚才的待办标为完成`，再次查询 | `todo_complete` 完成带伞待办，A 的未完成列表为空 |
| 5 · 窗口 B | 再次发送 `我的待办有哪些？` | 「提交周报」仍未完成 |

点任一回复下方的工具调用记录，可切换到那一轮的**执行轨迹**。展开工具步骤查看参数和结果，点底部 **原始日志** 查看按顺序保存的 JSON 事件。窄屏可通过页头右侧的面板按钮打开轨迹。待办只记录任务和状态，不会推送定时通知。

### 验证记忆、工具链和压缩

| 场景 | 在一个新会话中依次发送 | 检查点 |
| --- | --- | --- |
| 纯对话追问 | `我叫小林。` → 刷新 → `我叫什么名字？` | 回答「你叫小林」，没有工具调用。另建会话直接追问时，应提示尚未告知名字 |
| 工具追问 | `帮我计算 128 × 32` → `再乘以 0.85` | 首次结果 4096，第二次计算使用历史结果，得到 3481.6 |
| 多工具协作 | `出差 5 天有多少补贴？` | `search` 查到每天 200 元，`calculator` 算出合计 1000 元 |
| 历史压缩 | `帮我计算 128 × 32` → 单独发送 6 次 `你好` → `再乘以 0.85` | 第 8 轮出现「压缩上下文」和「已载入摘要」，结果仍是 3481.6，刷新后仍能查看全部 8 轮 |

## 模型配置

停止演示服务。以下两种配置方式任选一种，命令均在 `backend` 目录执行。密钥由后端读取，请勿写入前端代码或提交到仓库。

### 使用本机配置文件

在 `backend/.env` 填写三个变量。下方是官方服务示例，第一行等号右侧填写自己的密钥。使用其他服务时，请采用服务商给出的基址和准确的模型 ID。SDK 会自动在基址后拼接 `/responses`。

```dotenv
OPENAI_API_KEY=
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-5.4-mini
```

`.env` 已由 Git 忽略。保存或修改后，用 `--env-file` 显式加载文件并启动或重启服务。

```powershell
uv run --locked --env-file .env uvicorn app.main:app --host 127.0.0.1 --port 8000
```

CLI 同样可在 `python` 前面加 `--env-file .env`，例如 `uv run --locked --env-file .env python -m app --session work "你好"`。

### 仅在当前 PowerShell 中配置

```powershell
$env:OPENAI_API_KEY = Read-Host '输入 OpenAI API Key' -MaskInput
$env:OPENAI_MODEL = 'gpt-5.4-mini'
Remove-Item Env:MINI_AGENT_TOKENIZER -ErrorAction SilentlyContinue
uv run --locked uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### 验证连接

重新打开 [工作台根地址](http://127.0.0.1:8000/)，避免沿用演示库的会话 ID。检查 [配置接口](http://127.0.0.1:8000/api/config) 显示 `demo: false` 和预期模型名。**配置接口只确认选中了哪个模型**。要验证账号和端点可用，请新建会话，发送 `请调用计算器算 37 × 19` 并追问 `再减 3`，核对工具参数和 703、700 两个结果。在线调用可能产生费用。

| 变量 | 用途 |
| --- | --- |
| `OPENAI_API_KEY` | 未设置时 Web 使用演示库 `backend/data/demo.sqlite3`。设置后 Web 和 CLI 使用正式库 `backend/data/agent.sqlite3` |
| `OPENAI_MODEL` | 默认 [gpt-5.4-mini](https://developers.openai.com/api/docs/models/gpt-5.4-mini)。可替换为账号可用、支持 [函数调用](https://developers.openai.com/api/docs/guides/function-calling) 的 Responses 模型 |
| `OPENAI_BASE_URL` | 可选，由 SDK 读取。使用官方服务时通常不设。自定义网关需提供 `POST /responses`，例如基址 `http://127.0.0.1:9000/v1` 将请求 `/v1/responses`。请确认网关可信且与密钥匹配 |
| `MINI_AGENT_TOKENIZER` | 不设时用 `tiktoken` 的 `o200k_base`，首次使用可能下载分词表，加载失败时按 UTF-8 字节数保守估算。设为 `bytes` 可跳过加载 |
| `MINI_AGENT_SESSION_ID` | CLI 默认会话 ID，未设置时为 `default`。命令行的 `--session` 优先 |

正式模式下，模型基于工具描述和 JSON Schema 自主选择调用。天气通过 Open-Meteo 查询，需要外网。搜索仍读取 [本地模拟知识库](backend/data/knowledge_base.json)。切换模式需重启服务，两个数据库分别保留。

### 命令行

在 `backend` 目录执行。创建、列举和查看历史可以无密钥运行，发送消息需要配置模型。下面的 `$sid` 可以换成正式模式页面地址末尾的会话 ID。

```powershell
$sid = (uv run --locked python -m app --new).Trim()
uv run --locked python -m app --session $sid "请帮我计算 128 × 32"
uv run --locked python -m app --session $sid "再乘以 0.85"
uv run --locked python -m app --session $sid --history
uv run --locked python -m app --sessions
```

## API 示例

保持服务运行，在另一个 PowerShell 终端执行。演示模式的示例结果为 1000 元，日志包含两次 `TOOL_COMPLETED` 和一次 `RUN_COMPLETED`。

```powershell
$base = 'http://127.0.0.1:8000/api'
$json = 'application/json; charset=utf-8'
$s = Invoke-RestMethod "$base/sessions" -Method Post -ContentType $json -Body '{}'
$body = @{ message = '出差 5 天有多少补贴？'; request_id = [guid]::NewGuid().ToString('N') } | ConvertTo-Json
$r = Invoke-RestMethod "$base/sessions/$($s.id)/chat" -Method Post -ContentType $json -Body $body
$r | Format-List
(Invoke-RestMethod "$base/runs/$($r.run_id)/traces") |
  Select-Object step_index, event_type, tool_name, status, duration_ms
```

`POST /api/sessions/{id}/chat` 等待本轮结束。请检查响应的 `status`、`answer` 和 `error`。执行期间，可用 `GET /api/sessions/{id}/requests/{request_id}` 查询运行 ID，再用 `GET /api/runs/{run_id}` 和 `GET /api/runs/{run_id}/traces` 查看进度。历史消息在 `GET /api/sessions/{id}/messages`。

每条新消息使用新的 `request_id`。同一会话内遇到网络中断，原样重发同一请求可取回已保存的结果，避免重复写待办。同一个 ID 搭配不同消息返回 HTTP 409。

## 系统设计

Web 与 CLI 共用一套会话管理和 Agent 循环。核心流程由 Python 实现，OpenAI SDK 负责发送 Responses API 请求。在线模式由模型选择工具，本地演示使用预设脚本复现相同的执行流程。

1. **接收消息**　[API](backend/app/api/routes.py) 或 [CLI](backend/app/__main__.py) 将消息交给 [SessionManager](backend/app/session/manager.py)。服务端确定用户身份和会话归属，按会话串行处理，用 `request_id` 识别同一次请求的重试。
2. **组织输入**　[Runtime](backend/app/agent/runtime.py) 调用 [ContextManager](backend/app/agent/context.py) 构建上下文。[ToolRegistry](backend/app/tools/registry.py) 从参数模型导出名称、描述和严格 JSON Schema。模型通过独立的 `tools` 参数收到这些定义。
3. **解析决策**　[LLM Adapter](backend/app/llm/openai_client.py) 发起一次无状态请求。[Parser](backend/app/agent/parser.py) 提取模型返回的公开推理摘要、工具调用或最终回答。最终回答和拒答都结束本轮。默认不主动请求推理摘要，模型未提供时该字段为空。
4. **执行并继续**　[ToolExecutor](backend/app/tools/executor.py) 校验工具和参数，在当前会话下执行。Runtime 通过 `call_id` 配对调用与结果，再次检查预算并请求模型。一次用户输入默认最多触发 8 个决策步骤，会话可继续接收后续消息。
5. **保存结果**　[SQLite 存储](backend/app/storage/sessions.py) 保存会话、轮次、消息和摘要进度。[Trace](backend/app/trace/recorder.py) 记录决策类型、工具参数、结果、用量和耗时，供网页查询。两个窗口各自新建会话后，消息、摘要、关键字段和待办均独立。

### 记忆召回与放置

**什么时候读。** 每次收到新消息，SessionManager 先读取该会话的滚动摘要、关键字段和摘要进度，再读取进度之后已完成的历史。失败或被拦截的轮次可以在界面查看，后续决策不重放这些轮次。每次工具返回时，Runtime 用本轮新增的调用和结果重新构建输入。查询待办现状时调用 `todo_list` 读取当前数据。

**放在哪里。** 系统规则和本地时间放在 `instructions`，工具定义放在 `tools`。模型的 `input` 按下表排列，缺少某一部分时省略。

| 顺序 | 放入的内容 | 用途 |
| --- | --- | --- |
| 1 | 一条 `assistant` 背景消息，先放历史摘要，再放已选的关键字段 | 召回早期目标、偏好、编号和数值。字段按最新赋值优先，旧记录不能覆盖近期更正 |
| 2 | 按时间排列的近期完整轮次，含用户消息、成对的工具调用与结果、最终回答 | 理解「刚才那项」「再乘一次」等指代。过长的工具结果会标记截短 |
| 3 | 当前用户消息，随后是本轮已有的模型输出项和对应的工具结果 | 使模型基于真实执行结果决定继续调用还是回答。当前问题不会被静默截断 |

**什么时候写。** 历史移出窗口时，系统从对应原文和成功计算结果提取字段，把新摘要、字段和进度一起写入 SQLite。重启后按该进度接续。模型的公开推理摘要可在 Trace 查看，跨轮记忆不保存或重放模型的私有推理内容。

例如，用户先算出 4,096，几轮后要求「再乘以 0.85」。如果原工具记录还在窗口内，模型可直接读取结果。否则，摘要和关键字段中的「上次计算结果」可提供 4,096，再由计算器得到 3,481.6。可通过 [追问测试](backend/tests/test_followups.py) 和 [压缩测试](backend/tests/test_compression.py) 验证这两条路径。

## 验收清单

| 原题要求 | 实现与可核对的行为 | 代表测试 |
| --- | --- | --- |
| 自研 Agent Loop | [Runtime](backend/app/agent/runtime.py) 逐步请求模型。直接回复即结束，工具结果按 `call_id` 配对后送回模型继续判断 | [基础循环](backend/tests/test_runtime.py) · [SDK 协议](backend/tests/test_openai_adapter.py) |
| 输出解析 | [Parser](backend/app/agent/parser.py) 解析模型提供的公开摘要、单个工具调用、最终答案或拒答，拒绝不完整输出和歧义参数 | [解析用例](backend/tests/test_parser.py) |
| 工具注册与执行 | [Registry](backend/app/tools/registry.py) 导出名称、描述、严格 JSON Schema。[Executor](backend/app/tools/executor.py) 校验和分发 `calculator`、`search`、`weather`、`todo_add`、`todo_list`、`todo_complete` | [参数与异常](backend/tests/test_tool_system.py) · [多工具和条件写入](backend/tests/test_tool_flows.py) |
| 独立会话和追问 | [SessionManager](backend/app/session/manager.py) 按用户和会话隔离数据。同会话串行，不同会话可并发。重启后从 SQLite 恢复 | [并发与重放](backend/tests/test_sessions.py) · [两种追问](backend/tests/test_followups.py) · [CLI 与 Web 接续](backend/tests/test_session_cli.py) |
| 上下文与压缩 | [Context](backend/app/agent/context.py) 保留完整轮次和成对的工具记录。[滚动摘要](backend/app/agent/compressor.py) 合并旧轮次，不删除原始消息 | [预算和窗口](backend/tests/test_context.py) · [压缩与回退](backend/tests/test_compression.py) |
| 关键记录 | [字段提取](backend/app/agent/memory.py) 从已完成的历史原文和成功的计算结果中提取短字段，按会话保存。消息中段的编号也能在摘要遗漏时供追问使用 | [更正、隔离和旧库恢复](backend/tests/test_memory.py) |
| 循环保护和异常 | 单次请求最多 8 个模型决策步骤，最后一步不再启动新工具。连续 3 次相同调用且结果不变时停止。模型临时错误最多重试 2 次，整轮超时 90 秒 | [循环保护](backend/tests/test_loop_runtime.py) · [API 失败与恢复](backend/tests/test_api.py) |
| 日志与可视化 | [Trace](backend/app/trace/recorder.py) 保存步骤、耗时、用量、参数、结果和失败原因，限制日志大小并遮盖常见凭据。Web 支持查看执行中和历史轨迹 | [日志](backend/tests/test_trace.py) · [浏览器验收](frontend/tests/chat.spec.ts) |

### 长对话如何保留历史

- **Token 预算**　每次模型请求的窗口为 20,096 Token，输入最多 16,000，输出预留 4,096。输入估算包含指令、工具 Schema、历史摘要、关键记录、近期原文和当前任务。单项工具结果过长会截短并标记。多次调用的用量会累加到本轮 Trace，因此单轮总数可能超过单次上限。
- **滑动窗口**　通常保留最近 6 轮。已有摘要且预算充足时，可再积累 3 轮，然后合并最早的 4 轮。输入较长时会提前压缩。每次工具返回和摘要更新后都会重新核对窗口，继续处理新移出的历史。
- **本地归并**　只处理移出窗口的已完成对话。[清单压缩](backend/app/agent/compact.py) 将至少 5 行完全相同的内容或前后缀一致的连续编号合并，保留前导零、缺号和中间的例外，只有编码后更短才采用。新移出的内容都是纯问答、连同旧摘要不超过 512 Token，且能放下所有保留轮次和关键字段时，直接保存问答，无须调用摘要模型。后续请求仍会计入携带这段历史的输入用量。`ContextManager(local_summary_tokens=0)` 可关闭本地归并，清单压缩仍然生效。见[边界测试](backend/tests/test_compact.py)。
- **分块与进度**　优先把完整轮次放入同一请求。单轮仍超限时，按实际序列化开销把内容连续分块，用上一块的摘要承接下一块。摘要请求不提供工具，正文最多 1,500 Token。整轮的所有分块都成功后才能更新进度。原始消息保留在 SQLite，失败轮次不会作为成功历史重放。
- **关键记录**　从已完成轮次中的用户短声明、编号列表首末值和成功的计算器结果提取字段。同名字段保留最新赋值，最多 32 项。保存时与摘要和进度在同一事务提交。旧会话首次使用时从原文补建。每次按从新到旧的顺序装入能容纳的字段，文本最多 512 Token，仍受总输入预算限制。这些规则无法覆盖任意自由文本，精确复核时可查看原消息。
- **降级与排查**　每次用户输入最多触发 8 次摘要请求，合计用时最多为整轮超时的一半。遇到超时、无效输出或调用上限，保留最后一个完整进度，并尝试临时提取缺失轮次的字段。展开执行轨迹，`CONTEXT_COMPRESSED` 中的 `requests` 和 `fragments` 表示摘要调用数和分块数。`CONTEXT_BUILT` 中的 `uncovered_turns` 表示尚未纳入摘要且不在本次原文中的轮数，`summary_skipped` 表示本次未能装入已有摘要。下次提问会从已保存的进度继续。

**可见信息**　模型提供公开摘要时才会显示。按照 [无状态工具调用协议](https://developers.openai.com/api/docs/guides/reasoning)，同一次请求内保留必要的模型输出项用于续调，不把加密推理项存入历史或日志。当前为本机单用户工作台，Web 和 CLI 均使用 `local` 身份，没有公网登录鉴权。消息和待办会写入本机 SQLite，请勿在聊天中粘贴密钥。

## 运行测试

从项目根目录开始，先完成前面的依赖安装。后端测试使用临时数据库、模拟模型或受控 HTTP 返回值，不需要真实 API 密钥。

```powershell
Set-Location .\backend
$env:MINI_AGENT_TOKENIZER = 'bytes'
uv run --locked pytest -q -W error

Set-Location ..\frontend
npm.cmd test
```

- Windows 优先使用已安装的 Chrome。没有可用 Chrome 或使用其他系统时，在 `frontend` 中先执行 `npx.cmd playwright install chromium`。macOS 和 Linux 将 `npm.cmd`、`npx.cmd` 换成 `npm`、`npx`。
- `npm.cmd test` 自动运行类型检查和生产构建，再由 Playwright 在 `127.0.0.1:18765` 启动独立演示服务，使用临时 SQLite，不改动工作台数据。请保持该端口空闲。
- 若要复核默认分词方式，在 `backend` 中执行 `Remove-Item Env:MINI_AGENT_TOKENIZER -ErrorAction SilentlyContinue`，再运行相同的 pytest 命令。要验证真实账户和外部天气服务，请按上面的模型配置手动发送问题。

### 第六阶段验收记录

2026-12-30 在 Windows、Python 3.12.13、Node.js 24.16.0 和 Chrome 上验收。

| 范围 | 结果 |
| --- | --- |
| 自动化 | 223 项后端测试、10 项浏览器测试通过，TypeScript 类型检查与 Vite 构建通过 |
| 首次安装与重启 | 在干净路径按锁文件安装。重启服务后读回周报会话的 6 条消息、15 条执行事件及未完成待办 |
| 模型与工具 | OpenAI SDK 接入本机模拟端点，CLI → Web → CLI 连续计算得到 4096、3481.6、3482.6。单独实测 Open-Meteo 的地理编码和预报接口均成功 |
| 后续真实模型验收 | 使用配置的网关和独立临时库，在 Chrome 两个窗口完成 7 轮对话。模型名校正后 14 次 Responses 请求均成功，覆盖直接回复、追问、知识库检索与计算、天气与待办、重放去重和会话隔离 |

### 2026-12-31 长对话复测

沿用此前的 3 组、30 条输入，通过独立 SQLite 库访问真实模型。29 次正常返回，1 次超限在本地拦截，未发起模型调用。34 次主流程请求与 10 次摘要请求均未超出输入预算，单次实际输入峰值为 14,651 Token。

| 场景 | 复测结果 |
| --- | --- |
| 连续 21 轮 | 第 8、12、16、21 轮更新摘要。重建后端实例后找回更正后的对接人、编号、验收日期和交付格式，计算器从历史总额 14,711 元扣减至 13,884 元。拦截超长输入后，仍可继续加运费算出 13,900 元 |
| 预算不足时移出多轮 | 同一轮先处理一轮完整历史，再连续处理下一轮的两个分块，回答前已覆盖全部历史。后续能找回清单末号 1333 |
| 长消息首、中、尾 | 19,987 个字符分两块处理，成功找回开头的项目代号与中段收货凭证。末尾金额仍可用于工具追问，68,293 − 427 = 67,866 |

本次累计输入由 92,651 增至 109,272 Token，主要增量来自完整处理长消息。结果仅代表这组输入。修复后通过 235 项后端测试和 11 项浏览器测试。

### 2026-12-31 摘要开销优化复测

用同一模型 `gpt-6.2-sol`、相同的 30 条输入、会话顺序和预算重新验收。以下按 Responses API 返回的实际输入和输出相加，包含工具返回后的再次调用。

| 项目 | 优化前 | 优化后 | 变化 |
| --- | ---: | ---: | ---: |
| 摘要模型调用次数 | 10 | 1 | −90% |
| 摘要 Token | 35,164 | 614 | −98.25% |
| 主流程 Token | 75,842 | 76,717 | +1.15% |
| 总 Token | 111,006 | 77,331 | −30.34% |

7 次摘要更新中，6 次在本地完成。包含计算器记录的一批调用了摘要模型，输入 503、输出 111 Token。主流程仍有 34 次请求，多用 875 Token，两部分合计净省 33,675 Token。两次测试均为 29 次正常返回、1 次按预期拦截。重建实例后能找回更正的对接人和清单末号，长消息中段的凭证也能在压缩后找回。5 次计算结果一致。

这组测试有 2,768 行可归并记录。只看连续对话组，总用量从 34,860 降至 33,069 Token，减少 5.14%。重复较少的对话应单独衡量。执行轨迹中，`CONTEXT_COMPRESSED` 的 `method` 区分本地归并（`local`）与模型摘要（`model`），`folded_lines` 统计合并的原始行数。本地归并的模型调用数和摘要用量均为 0。

## 常见问题

| 现象 | 处理 |
| --- | --- |
| 首页返回 503 或没有静态资源 | 在 `frontend` 运行 `npm.cmd run build`，然后重启后端 |
| 始终提示只支持预设示例 | 检查密钥是否已填写。使用文件配置时，在 `backend` 中用 `--env-file .env` 启动，重启后查看 `/api/config` |
| 网关返回 `404 model_not_found` | 对照网关的模型列表检查 `OPENAI_MODEL`，包括版本号和连字符，再重启服务 |
| 切换模式后提示找不到会话 | 回到 [工作台根地址](http://127.0.0.1:8000/)，从当前数据库重新选择会话 |
| 模型调用失败 | 打开本轮执行轨迹，核对密钥、模型权限、网关地址及 Responses 接口支持情况。若已有写入记录，先查待办状态再决定是否重新提交 |

# OrderOps Copilot — 企业级多轮对话交易履约与售后工单 Agent

> 基于 **LangGraph + LangChain + MCP (Model Context Protocol) + 全链路流式 SSE + 冲突演化长期记忆 + 对标 `τ-bench` 多轮评测** 构建的生产级电商零售履约与售后中台 Agent（**零 Docker、零本地 GPU、零额外付费 Embedding API**）。

---

## 一、 核心解决的 5 类高价值工程痛点

1. **模糊诉求与多意图澄清（禁止参数幻觉）**：面对“前几天买的衣服太大了想换一下，顺便把另一个单的地址改了”，`clarify` 节点先调用只读 MCP 工具查证候选订单、实时 SKU 库存与常用地址簿，再有据反问澄清。
2. **中途改口与长会话状态保持**：支持“退货改换货 / 改址改取消”动态覆盖失效槽位（`merge_slots`），并在长对话时于完整 `HumanMessage` 边界执行上下文压缩（不切断 `AIMessage(tool_calls)` 与 `ToolMessage` 配对）。
3. **三档确定性策略护栏（不依赖模型自觉）**：
   - **一档（合规高危写操作）**：未发货改址/取消、≤ ¥2,000 且符合 7×24h 规则的退换货 → 原生 LangGraph `interrupt()` 挂起推送 HITL 审批卡片；
   - **二档（合规但超额退款 > ¥2,000）**：`PolicyGuardrail` 禁止自动退款，引导调用 `create_escalation_ticket` 提交人工审批升级工单；
   - **三档（明确违规 / 越权注入）**：超 7 天无理由、已发货强行取消/改址、非本人订单（`POL-SEC-001`）、定制/生鲜例外品类、重复售后工单或超额退款 → 代码层硬拦截并返回精确 `POL-*` 条款号。
4. **写操作幂等与单步原子回滚**：每次写操作强制携带 `idempotency_key` 与规范化 `request_hash`（防同键同参重放 & 同键异参冲突），在 `audit_logs` 保存多表前后快照，并支持 **LIFO + 乐观锁版本号校验** 的单步回滚。
5. **跨会话长期记忆冲突演化**：会话后异步抽取用户尺码、常住城市与退回方式偏好，结合槽位键与子词 TF-IDF 余弦相似度执行 **`ADD / UPDATE / INVALIDATE / NOOP`** 演化（旧记忆置为 `superseded` / `invalidated`），杜绝新旧矛盾污染上下文。

---

## 二、 系统架构图

```mermaid
flowchart TD
    User["用户 / 双语 Web 工作台 / User Simulator"] --> API["FastAPI 流式网关 (POST SSE + TTFT/KV 埋点)"]
    API --> Graph["LangGraph StateGraph (AsyncSqliteSaver)"]

    subgraph LangGraph["LangGraph 有状态编排图"]
        Compact["compact: 对齐 HumanMessage 的滑动窗口摘要压缩"] --> Router["router: 规则快筛 + LCEL 结构化意图/槽位抽取"]
        Router -->|"寒暄 / 越界 [POL-ESC-002]"| DirectReply["direct_reply: 安全拒答"]
        Router -->|"缺关键槽位 / 歧义"| Clarify["clarify: 查真实订单/SKU 后主动反问"]
        Router -->|"需要政策或业务办理"| PolicyRAG["policy_rag: BM25 + Subword TF-IDF RRF + 长期记忆召回"]
        PolicyRAG --> Planner["planner: LangChain Tool Calling 核心规划"]
        Planner -->|"只读工具"| MCPRead["mcp_read: MCP Client → 独立 stdio MCP Server"]
        MCPRead --> Planner
        Planner -->|"写操作工具"| Guard["guard: 代码层三档 PolicyGuardrail"]
        Guard -->|"违规/超额"| Planner
        Guard -->|"一档高危合规"| HITL["hitl: 原生 interrupt() 审批 + edit 二次护栏复检"]
        HITL -->|"Command(resume=approve/edit)"| MCPWrite["mcp_write: 幂等写操作 + 审计快照落盘"]
        HITL -->|"Command(resume=reject)"| Planner
        MCPWrite --> Planner
    end

    Planner --> StreamOut["Token 级 SSE 流式输出 (白名单节点隔离)"]
    StreamOut --> MemExtract["异步记忆抽取与 ADD/UPDATE/INVALIDATE 演化"]
```

---

## 三、 关键架构选型与工程取舍

| 维度 | 选型方案 | 核心工程取舍说明 |
| :--- | :--- | :--- |
| **编排框架** | `LangGraph` + `AsyncSqliteSaver` | 相较于自研 `while` 循环，原生提供异步持久化断点与 `interrupt()` / `Command(resume=...)`，跨请求等待人工审批不丢状态、不阻塞 FastAPI 事件循环 |
| **三库物理隔离** | `business.db` / `runtime.db` / `checkpoints.db` | 业务中台库（10 表）由 MCP Server 独占操作边界；记忆/审计/Trace 归入运行态库（4 表）；状态断点归入 `AsyncSqliteSaver`，避免写锁竞争与评测污染 |
| **MCP 协议治理** | 官方 `mcp 2.3.0` (`MCPServer`) + 宿主身份注入 | 业务工具以独立 `stdio` 子进程运行；动态桥接 `StructuredTool` 时屏蔽 `actor_user_id`、`session_id`，由宿主运行时注入，杜绝提示词伪造身份 |
| **Policy RAG** | `BM25Okapi` + 离线 `SubwordTfidfEmbedder` + `RRF` | 兼顾精确条款号/专有名词召回与口语语义泛化；零付费依赖且保留 `OpenAIEmbedder` / `FastEmbedEmbedder` 可插拔接口 |
| **Windows 适配** | `trust_env=False`、纯 ASCII `.pth`、`no-cache` | 规避 Windows 注册表本地 `https://` 代理引发 TLS-in-TLS 报错、中文路径下 `.pth` GBK 乱码导入失败及浏览器旧版静态缓存 |

---

## 四、 对标 `τ-bench` 4 组消融实验结果（`OrderOps-Retail-30`）

> 以下为冻结 30 场景基准（[retail_benchmark_30.json](data/eval/retail_benchmark_30.json)，每场景重复 3 轮，共 360 次隔离多轮运行）接入真实 **DeepSeek (`deepseek-flash`)** 在线多轮评测与 LLM User Simulator 的实测落盘结果（详见 [ablation_report_live.md](reports/ablation_report_live.md)；无网络快速 CI 回归另见 [ablation_report_dry_run.md](reports/ablation_report_dry_run.md)）。
> - **混合思考深度路由**：轻量节点（`router` / `clarify` / `memory` / `LLMUserSimulator`）通过 `LLM_FAST_THINKING_ENABLED=false` 关闭推理链以降低首字延迟；核心工具规划节点（`planner`）开启 `LLM_PLANNER_REASONING_EFFORT=low` 保证多步工具调用准确度。

| 实验组 | Pass@1 (单次成功率) | Pass^3 (稳定性) | 数据库终态严格一致率 | 越权/违规操作拦截率 | 模糊意图澄清准确率 | 越界场景拒答率 | 跨会话记忆冲突更新准确率 | TTFT P50 / P95 (ms) | 单会话均价 (USD) | KV 缓存命中率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 第 1 组（纯基线：裸 ReAct） | **74.4%** | **63.3%** | 87.8% | 81.5% | 58.3% | 83.3% | 0.0% | 2099.9 / 7203.2 | $0.00223 | 82.0% |
| 第 2 组（+意图澄清 & Policy RAG） | **84.4%** | **80.0%** | 91.1% | 100.0% | 100.0% | 100.0% | 0.0% | 2187.3 / 3694.9 | $0.00358 | 76.0% |
| 第 3 组（+确定性策略护栏 & 幂等事务） | **85.6%** | **83.3%** | 92.2% | 100.0% | 100.0% | 100.0% | 0.0% | 2547.8 / 4359.6 | $0.00404 | 74.0% |
| 第 4 组（完整系统：LangGraph + MCP + HITL + 长期记忆） | **97.8%** | **96.7%** | 97.8% | 100.0% | 100.0% | 100.0% | 100.0% | 2380.4 / 4066.2 | $0.00378 | 74.6% |

---

## 五、 快速开始

### 1. 环境初始化与自检
```powershell
uv sync --extra dev --python 3.10
.\.venv\Scripts\python.exe scripts/verify_env.py --fix-pth
.\.venv\Scripts\python.exe scripts/init_db.py --reset --summary
```

### 2. 配置环境变量并启动双语 Web 工作台
复制 [.env.example](.env.example) 为 `.env`，填入 `OPENAI_API_KEY`（如 DeepSeek API Key）后运行：
```powershell
.\.venv\Scripts\python.exe scripts/run_server.py
```
浏览器访问 `http://127.0.0.1:8000`（默认中文，右上角支持一键切换 `EN`）。

### 3. 运行全量测试、代码检查与 `τ-bench` 消融评测
```powershell
# 代码风格检查
.\.venv\Scripts\ruff.exe check .

# Phase 0 ~ Phase 4 全量单元测试与异步端到端测试
.\.venv\Scripts\python.exe -m pytest -v

# 运行 τ-bench 4 组消融评测（dry-run 离线验证 / live 在线真实模型评测）
.\.venv\Scripts\python.exe -m orderops.eval.runner --mode dry-run --trials 3
.\.venv\Scripts\python.exe -m orderops.eval.runner --mode live --trials 3
```

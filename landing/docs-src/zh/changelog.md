---
title: 更新日志
nav: 更新日志
description: Noelle 每个版本的完整发布历史、新功能和改进。
section: Reference
order: 32
slug: changelog
---

Noelle Desktop AI Studio、CLI、本地 API 及相关生态的所有重要变更都记录在此。版本号遵循[语义化版本](https://semver.org/)规范。

---

## 版本 1.2.0——2026 年 11 月 26 日

1.2.0 版引入了运行时可运行性预检、受限模型访问流程、更具韧性的界面错误处理、自主代理工作流的基础，以及更多本地服务后端。

### 模型可运行性与兼容性预检
* **共享的纯 Python 可运行性规则**：用统一的评估引擎（`noelle/runtime/runnability.py`）取代了仅基于标签的启发式判断，该引擎同时在桌面界面和进程外的工作进程守护程序中执行。
* **工作进程能力通告**：工作进程的 `HELLO` 握手现在会发布动态的 `RUNTIME_CAPS`，确保界面准确反映已安装的加速器和库。
* **Discover 页面的“可在 Noelle 中运行”筛选器**：在 Discover 页面上新增即时开关，可隐藏无法在当前电脑上运行的模型。
* **可运行性结论徽章**：每张模型卡片和详情页标题都会显示清晰明了的结论（`Runs natively`、`Needs 4-bit build`、`CPU fallback`、`Requires newer runtime` 或 `Unsupported architecture`）。
* **类型化的加载失败代码**：加载失败时现在会报告清晰的代码（`UNSUPPORTED`、`NEEDS_NEWER_RUNTIME`、`GATED`），而不是原始的库堆栈跟踪，并且所有本地文件系统缓存路径都会经过清理和脱敏。

### 受限模型访问与下载流程
* **预检身份验证**：下载请求会在开始传输数 GB 的文件之前，通过 `HfApi.auth_check` 验证访问权限。
* **终止性的 GATED 状态**：用专门的 `GATED` 状态取代了通用的重试循环，并提供即时的**打开模型页面**操作，方便你在 Hugging Face 上接受许可协议或申请仓库权限。

### 界面诊断与错误恢复能力
* **共享的 `ErrorLine` 组件**：模型错误显示在一个可选择、可复制且自动换行的容器中，并集成了**打开日志**按钮。
* **通知提示生命周期保护**：绑定下载槽和状态计时器，防止在快速切换界面标签页时出现竞态条件和崩溃。
* **诊断包导出器**：内置诊断服务（`noelle/app/services/diagnostics.py`），用于收集匿名化的运行时状态、设备遥测数据和日志摘录，以便排查问题。

### 自主代理运行时基础
* **仓库分析器**：新增 `noelle/runtime/agent/repository_analyzer.py`，用于自动代码检查、依赖发现和代理任务规划。
* **环境规划器**：构建了 `noelle/runtime/agent/environment_planner.py`，提供自动化的环境验证和解析循环。
* **运行时适配器工厂**：引入了模块化的适配器接口（`noelle/runtime/adapters/`），实现可扩展的代理执行。

### v1.2 核心服务与多模型路由
* **对话存储**：基于 SQLite 的多轮对话持久化（`noelle/app/services/conversation_store.py`）。
* **后台更新检查器**：为桌面应用和已下载的 Hub 模型提供保护隐私的更新通知（`noelle/app/services/update_checker.py`），严格限制为每 24 小时检查一次，并在启用仅本地模式时停用。
* **外部模型发现**：扫描并登记来自 Ollama 和 LM Studio 的本地模型（`noelle/app/services/external_models.py`）。
* **提供商管理与成本账本**：跟踪本地和远程后端的查询成本与 token 配额（`noelle/app/services/provider_manager.py`、`noelle/app/services/cost_ledger.py`）。
* **智能模型路由器**：根据能力和成本，将传入的任务自动路由到最合适的可用模型（`noelle/app/services/model_router.py`）。

### 验证与测试
* 全面的测试夹具矩阵，覆盖所有受支持的检查点系列：ASR（CTranslate2、NeMo）、扩散模型（单文件、SD）、嵌入（Model2Vec、Sentence-Transformers）、文本（GGUF、ONNX、Transformers）、TTS（Kokoro、OmniVoice、Stable Audio 3）以及视觉/VLM。
* 针对桌面界面生命周期稳定性的端到端和单元回归测试套件。

---

## 版本 1.1.1——2026 年 11 月 25 日

1.1.1 版为 Windows 带来了 PyTorch CUDA 13.2 支持，并为低延迟节点提供高精度遥测。

### 性能与硬件构建
* **Windows 版 CUDA 13.2**：更新了 Windows 独立安装包，为 CPython 3.11–3.14 提供 PyTorch CUDA 13.2 wheel 包（`cu132`）。
* **优化的 Linux 体积**：Linux 版本继续保持轻量的 CPU 优化发行版，使下载大小保持在 2 GB 以内。
* **Windows 高精度遥测**：Windows 上的节点延迟测量从 `time.monotonic()`（约 15.6 ms 分辨率）改为 `time.perf_counter()`，实现微秒级的性能分析精度。

---

## 版本 1.1.0——2026 年 11 月 25 日

1.1.0 版新增了混合云 + 本地 AI 工作流 Studio、全面的财务成本建模，以及对抗性模型评估实验室。

### 混合云 + 本地 AI 工作流 Studio
* **可视化工作流画布**：基于节点的图形化工作区（`noelle/workflow/`），用户可以组合 LLM、嵌入、语音转文字、语音合成、视觉和 RAG 节点，搭建多阶段流水线。
* **环路检测与图验证**：严格的拓扑执行图，可即时检测环路。
* **零出站的仅本地模式强制执行**：内置隐私关卡，保证敏感的本地流水线绝不会跨越外部网络边界传输数据或 token。
* **统一提供商引擎**：在本地模型、OpenAI 和 OpenRouter 后端之间无缝切换或串联节点（`noelle/providers/`）。
* **实时遥测**：按节点和端到端的延迟跟踪、显存分配分析，以及按提供商实时费率计算的 token 价格。

### 财务决策顾问与成本核算
* **成本顾问**：内置财务分析引擎（`noelle/services/cost_advisor.py`），通过比较本地硬件投资与云端 API 费率，计算盈亏平衡的查询量阈值、总拥有成本（TCO）以及资本支出回收期。

### 对抗性评估实验室
* **对抗性测试生成器**：为高难度评估领域构建了生成器（`noelle/evaluation/generators/`），包括印尼货币与技术术语的 TTS 合成、基于 Levenshtein 距离的 STT 词错误率 / 字符错误率（WER/CER）评分，以及稠密嵌入检索基准测试。
* **领域实验室**：新增专门的音频 A/B 实验室（`audio_ab_lab.py`）和嵌入实验室（`embedding_lab.py`）。

### CLI 工作流工具
* 新增用于无界面自动化的命令行接口：
  * `noelle workflow run`：在 CI 或脚本中以无界面方式执行工作流流水线。
  * `noelle workflow test-gen`：合成可复现的对抗性测试数据集。
  * `noelle workflow advisor`：从命令行运行财务盈亏平衡分析。

### 系统加固
* **原子化设置持久化**：实现了经过 fsync 的原子化配置写入，避免意外关机时配置损坏。
* **有界的 IPC 负载**：保护 ZeroMQ IPC 通信，防止超大消息导致缓冲区溢出。
* **优雅终止子进程**：干净地清理下载和解压子进程。
* **Qt 未处理异常日志**：集中记录未捕获的 PySide6 异常。

---

## 版本 1.0.1——2026 年 11 月 23–24 日

1.0.1 版上线了文档门户、官方分发渠道、安全加固以及代理发现元数据。

### 文档与网站门户
* **官方文档**：在 `noelle.nevatal.id` 上发布了 14 篇全面的指南，涵盖设置、量化、评估、RAG、API、MCP 和故障排除。
* **自动化站点生成器**：自定义静态站点生成器（`landing/build.py`），支持自动生成站点地图、主题同步和导航编译。
* **SourceForge 分发**：在 SourceForge 上配置了官方分发镜像，提供 Windows `.exe`、macOS `.pkg`/`.dmg` 和 Linux `.deb` 安装程序。

### AI 代理发现与标准
* **代理卡片与目录**：新增符合 RFC 的发现元数据，包括 `.well-known/agent-card.json`、`ai-catalog.json`、`api-catalog` 以及 OAuth 授权服务器清单。
* **LLM 上下文概览**：通过 `llms.txt` 新增机器可读的架构与使用规范。
* **WebMCP 集成**：为基于浏览器的代理提供可通过 Web 访问的 MCP 工具定义。

### 安全与平台打包
* **本地 API 安全加固**：新增 `HostGuardMiddleware`，将 `Host` 请求头限制为回环地址（`127.0.0.1`、`localhost`、`[::1]`），从而阻止 DNS 重绑定攻击。要求严格使用 `application/json` 内容类型，以阻止跨站的简单 POST 请求。
* **Windows Unicode 修复**：解决了 Windows PyInstaller 启动器中的 UTF-8 命令行编码问题。
* **生态品牌**：在桌面应用和文档中统一采用 Nevatal 黄色主题配色。

---

## 版本 1.0.0——2026 年 11 月 23 日

Noelle Desktop AI Studio 的首个主要版本，将项目转变为一个本地优先的开源 AI 模型工作台。

### Desktop AI Studio 架构
* **PySide6 原生桌面外壳**：现代化的桌面界面，支持浅色、深色和跟随系统的主题。界面进程从不导入重量级的机器学习框架，从而保证响应流畅。
* **隔离的 ZeroMQ 工作进程**：专用的工作进程守护程序，通过回环 IPC 通信并使用会话 token 认证。具备单 GPU 通道排队、显存预检、LRU 缓存淘汰和内存不足隔离等功能。
* **多引擎执行**：在 Hugging Face Transformers（CUDA、MPS、CPU）、llama.cpp（GGUF）、MLX（Apple Silicon Metal）、Diffusers 和 Sentence-Transformers 上提供原生加速。

### 核心工作室与功能
* **Hub Discover**：模型浏览器，提供即时的硬件兼容性评分（0–100 分）、模态筛选和搜索。
* **模型工作区与 Analysis**：细致拆解内存适配、精度权衡（FP16、INT8、NF4、AWQ、GPTQ、GGUF）、上下文窗口限制，并为附带自定义 Python 代码的仓库提供信任控制。
* **交互式 Playground**：内置的测试台，涵盖聊天、视觉问答、物体检测、语音转文字（ASR）、语音合成（TTS）、文字生成图像（扩散模型）和嵌入。
* **RAG 工作室（知识画布）**：本地文档导入（PDF、DOCX、Markdown、代码）、向量嵌入，以及基于 `sqlite-vec` 的语义搜索，并支持检索准确度评估（命中率、MRR、nDCG@k）。
* **Mission 模式**：高层规划器，可将用自然语言描述的项目需求转换为量身定制的本地 AI 硬件和模型推荐。
* **评估实验室**：8 个内置基准数据集、确定性的本地评分、历史实验跟踪，以及通过 `noelle eval` 实现的回归门禁。
* **llama.cpp 集成**：集成 GGUF 量化与推理，并提供二进制文件自动验证和 SHA-256 完整性检查。
* **本地 OpenAI API 服务器**：可直接替换使用的兼容端点 `/v1/chat/completions`、`/v1/embeddings`、`/v1/audio/transcriptions`、`/v1/images/generations` 和 `/v1/models`，监听地址为 `http://127.0.0.1:8765/v1`。
* **Model Context Protocol（MCP）**：原生 stdio MCP 服务器（`noelle mcp`），用于 Claude Code、Cursor 和开发者工具集成。

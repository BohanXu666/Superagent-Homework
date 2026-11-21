# 项目决策与代码变更记录

本文件记录项目决策及其对应的实现改动。每次确认一项影响实现方向的决策，或完成一组代码改动时，立即追加记录。每条记录只包含以下两项：

- 决策：记录团队确认的做法和边界。
- 对应执行：记录落实决策的代码、接口或文档改动。

## 记录

### 2026-11-18

**决策：** 候选运行的超时由单次执行 attempt 自身处理；数据准备和结果处理不保留没有异常分支的外层 `try`。

**对应执行：** 删除执行器中多余的外层 `try` 并调整代码缩进，修复 `runner.py` 无法解析、CLI 无法启动的问题。通过 `python src/superagent/cli.py search --help` 确认入口可启动；未运行实验。

### 2026-11-18

**决策：** 候选代码缺少 Python 库时，控制程序先检查批准清单；若有对应的固定版本，则安装到本次运行的独立包目录，并立即用原候选重试一次。候选代码不能自行安装或联网；未批准、安装失败或重试仍失败时，作为执行失败进入 debug。

**对应执行：** 新增可选依赖清单和运行目录级安装器；执行器从 `ModuleNotFoundError` 识别缺失模块、调用 pip 安装固定版本、在候选总时限内重试一次，并记录各次执行与安装结果；候选进程只读访问已安装包目录且不接收 pip/uv 索引环境变量；在 LLM 上下文中说明基础包、按需安装包及限制；更新接口、README 和执行记录说明。具体文件：configs/optional_dependencies.yaml、src/superagent/execution/dependencies.py、src/superagent/execution/runner.py、src/superagent/contracts.py、src/superagent/controller/orchestrator.py、src/superagent/llm/prompts.py、docs/interfaces.md、README.md、record.md。

### 2026-11-18

**决策：** 参考 AIDE 的任务目录和数据概览方式，让同一 SuperAgent 能处理多种分类输入格式，包括图像；训练和验证数据可供候选代码使用，测试数据仍只留给最终阶段。LLM 只接收数据摘要，不接收图像像素或本机路径。

**对应执行：** 扩展数据加载器以支持 CSV、TSV、JSON/JSONL/NDJSON、NumPy 表格或图像数组、按类别目录组织的图像，以及带图像路径的表格清单；更新图像数据摘要和候选输入提示；搜索阶段任务清单只保存训练/验证路径，并对进入 LLM 上下文的本机路径做脱敏；改进文本/表格模态判别；更新接口说明、依赖和 README，并新增本记录文件。具体文件：src/superagent/contracts.py、src/superagent/data/loader.py、src/superagent/data/inspector.py、src/superagent/cli.py、src/superagent/controller/orchestrator.py、src/superagent/llm/prompts.py、requirements.txt、docs/interfaces.md、README.md、record.md。

### 2026-11-18

**决策：** 将单轮实验扩展为 AIDE 风格的完整自主循环：先产生多样化草拟方案，有限次修复失败方案，再改进当前最佳方案；到达预算、步数或两小时时限后自动锁定最佳验证方案，随后才使用测试集完成最终训练、预测与评估。模型改为学校 API 的 DeepSeek-V4.1-Flash。

**对应执行：** 新增候选树读取和搜索策略，控制器在同一运行目录内执行多轮并累计预算，提示词根据 draft/debug/improve 动作约束生成内容，最终化模块合并训练与验证数据后只执行一次测试预测和评估。新增测试数据加载、最终预测运行、最终评估记录、两小时默认配置及 DeepSeek-V4.1-Flash 的课程日期价格条目。具体文件：configs/default.yaml、configs/aigc_api.yaml、configs/model_prices.yaml、src/superagent/contracts.py、src/superagent/data/loader.py、src/superagent/search/journal.py、src/superagent/controller/search_policy.py、src/superagent/controller/orchestrator.py、src/superagent/execution/runner.py、src/superagent/finalization/predictor.py、src/superagent/evaluation/scorer.py、src/superagent/llm/prompts.py、src/superagent/cli.py、README.md、docs/interfaces.md、record.md。

### 2026-11-18

**决策：** 正式调用与中断恢复必须保留可审计的费用边界；候选代码的普通文件访问范围限于本轮必要输入。总时限从启动开始计时，搜索阶段须为最终重训、预测、检查和日志保留时间。

**对应执行：** 正式请求先写入 `pending` 模型调用记录，取得响应后写入同一调用编号的最终记录；恢复时仅统计每个调用编号的最新状态，任何未完成或无法取得用量的请求均停止后续调用。候选运行改在临时工作目录中执行，并仅复制候选代码、序列化训练/预测输入和 `superagent` 包；图像文件复制为无类别名的临时路径。命令入口将数据读取与最终化也计入总时限，恢复时按首次启动的墙钟时间续算，并核对任务说明、模态、数据规格和时限。更新接口说明和测试。具体文件：src/superagent/controller/orchestrator.py、src/superagent/execution/runner.py、src/superagent/cli.py、docs/interfaces.md、tests/test_single_round.py、tests/test_execution_base.py、record.md。

**补充：** 已开始最终化的运行目录禁止使用 `--resume` 继续搜索，确保测试集访问后不再产生候选或改变方案选择。对应修改：src/superagent/cli.py、tests/test_single_round.py、record.md。

**补充：** 候选子进程增加文件访问守卫，只允许临时工作目录和 Python 运行环境；不允许常规文件 API 读取项目测试目录、启动外部进程或建立网络连接。增加绝对路径读取被拒绝的测试。对应修改：src/superagent/execution/runner.py、tests/test_execution_base.py、docs/interfaces.md、record.md。

### 2026-11-18

**决策：** 将搜索和模型请求的默认重试/token 参数对齐 AIDE：瞬时 API 错误最多 5 次尝试、debug 深度 5、初始草拟 5 个、搜索最多 20 步；生成请求不指定输出 token 上限，采用服务端默认值。

**对应执行：** 更新 `configs/default.yaml` 和 `configs/aigc_api.yaml`；AIGC 客户端增加对暂时性连接错误及 HTTP 429/5xx 的最多五次尝试，并在未配置输出上限时省略 `max_tokens` 参数。预算预检仍用独立的 8192 token 输出预留值估算，不作为请求上限。具体文件：configs/default.yaml、configs/aigc_api.yaml、src/superagent/cli.py、src/superagent/llm/client.py、src/superagent/controller/orchestrator.py、record.md。

### 2026-11-18

**决策：** 候选进程可只读查询 Linux cgroup v1/v2 CPU 配额，供 scikit-learn、Joblib/Loky 识别可用线程数；无效模型提案按失败步骤记账，在既定预算、步数和时间限制内继续搜索。含多个 JSON 对象的回复使用最后一个通过提案字段和代码语法校验的对象。

**对应执行：** 文件守卫仅对白名单中的三个 cgroup CPU 配额文件开放只读访问；提案解析器扫描回复并选择最后一个有效结构化提案；控制器将无效提案记为 `proposal_rejected`，不再因此提前结束搜索；更新接口规则及对应回归测试。具体文件：src/superagent/execution/runner.py、src/superagent/llm/prompts.py、src/superagent/controller/orchestrator.py、docs/interfaces.md、tests/test_execution_base.py、tests/test_single_round.py、record.md。


### 2026-11-20

**决策：** 允许 SuperAgent 在运行时自主检索通用研究资料与公开预训练模型，并在候选实验中使用下载的模型资源。联网由控制程序通用工具执行；不按课程任务名称路由专用方案，不执行候选联网或下载仓库代码。测试集仍只在最终化阶段访问。

**对应执行：** 新增 Crossref 文献检索与 Hugging Face 模型检索/下载工具；为提案增加 resource_requests；将资源请求、检索结果、固定模型版本和下载量写入运行日志；把只读模型资源别名传给候选执行器，并由最终化复用获选候选的资源。设置每轮请求数、搜索结果数、下载模型数、下载总量及网络时限；更新接口说明与 README。具体文件：src/superagent/tools/online_resources.py、src/superagent/contracts.py、src/superagent/llm/prompts.py、src/superagent/llm/client.py、src/superagent/controller/orchestrator.py、src/superagent/execution/runner.py、src/superagent/cli.py、configs/default.yaml、docs/interfaces.md、README.md、tests/test_single_round.py、record.md。

**决策：** 为联网资源失败提供有界恢复和可行动反馈。网络错误、提前结束或无法解析的响应，以及暂时性 HTTP 错误，针对每条 HTTP 请求最多重试一次；其他永久 HTTP 错误不重试。失败原因交给后续搜索轮次；候选在模型资源不可用时运行其提案生成的备选方法。总下载数、字节上限、模型费用、运行时限和每轮 LLM 调用数保持原约束。

**对应执行：** 为检索和模型文件请求加入 HTTP 状态分类、一次瞬时错误重试及尝试/重试/下载字节日志；把分片读取中断的字节计入下载额度；模型文件先写入事件独立的暂存目录，仅完整下载后才发布到别名路径，失败暂存不阻止同别名再次尝试；为 JSON 响应和模型文件读取设置单调总截止时间，并将重试包含在既有的资源请求时限预留中；将成功与失败资源事件摘要传入下一轮上下文；提示词要求候选校验资源并提供备选方法；更新接口文档和 README。具体文件：src/superagent/tools/online_resources.py、src/superagent/llm/prompts.py、docs/interfaces.md、README.md、record.md。


### 2026-11-21

**决策：** Top-3 是有效候选前沿的最大宽度，不强制凑满。只将成功执行且取得验证指标的候选纳入排序；失败节点不占前沿名额，但在每条失败分支最多 5 次修复和总预算内保留为 debug 父节点。前沿少于 3 个时按实际数量扩展；没有有效候选时先尝试尚可执行的 debug，再生成新 draft。搜索结束仍无有效候选则记录为未完成，不读取测试集。初始 draft 数设为 8，其余费用、步数、时限和测试集访问约束保持不变。

**对应执行：** 新增按验证指标、运行时间和生成顺序排序的有效候选列表；搜索策略从前 3 名中优先选择被尝试扩展次数较少的节点（包括无效提案），失败候选按每条分支最多 5 次的既有 debug 上限恢复，避免修复失败时无限沿分支追加 debug；无有效候选且没有待修复节点时继续 draft。将默认 initial_drafts 设为 8、beam_width 设为 3；更新循环说明。CLI 已在无选中方案时跳过最终化，保留该行为。候选结果同步记录 attempted_action 与 attempted_parent_candidate_id，使无效 debug 回复也计入分支上限。具体文件：configs/default.yaml、src/superagent/controller/search_policy.py、src/superagent/search/journal.py、src/superagent/controller/orchestrator.py、README.md、docs/interfaces.md、record.md。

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

### 2026-11-30

**决策：** 在当前分支同时启用五项实验改进：按方向判断停滞并平衡 debug、保持初始方向与 Top-3 多样性、积累结构化实验经验、计算验证错误诊断、允许先读取联网结果再生成候选代码。保留 legacy 策略用于复现，使用两个发布任务各 20 步的 Mock 流程检查后提供每任务 24 小时的服务器运行入口。

**对应执行：** 增加 adaptive 方向调度、从日志重建的方向经验和确定性的验证诊断；扩展提案方向描述与 research 工具请求；同一候选的每次模型请求分别记录并累计费用，控制工具轮数、请求数、时间预留与未知用量停止；增加策略选择和解除步数限制的入口，保存运行配置并限制恢复时改变策略设置。更新接口、README、服务器运行说明和 Mock 回归检查。相关文件：configs/default.yaml；src/superagent/contracts.py；src/superagent/controller/adaptive_policy.py、search_policy.py、orchestrator.py；src/superagent/search/experiment_memory.py；src/superagent/evaluation/diagnostics.py；src/superagent/llm/prompts.py、client.py；src/superagent/cli.py；tests/test_adaptive_search.py；docs/interfaces.md、server-run.md；README.md；record.md。

**运行参数：** 默认采用 adaptive；direction_patience=5、max_consecutive_debug=2、diversification_cooldown=3、max_research_rounds=2、adaptive_max_output_tokens=32768。新增 --search-strategy 选择新旧策略，--max-steps 0 解除步数限制。新增长程记忆采用保守输入费用预检，adaptive 使用明确的 32768 输出上限；legacy 保留服务端默认输出设置。API 测试断言按既有“不显式限制输出、最多 5 次尝试”行为对齐。

**数据约定：** 验证预测的保存、文件校验和父子对比统一保留字符串标签的字面值，包括前导零与合法的 NA 标签。相关文件：src/superagent/tools/prediction_validator.py；tests/test_single_round.py；tests/test_aigc_client.py。

**验证：** 两个发布任务分别通过 CLI 完成 20 步 Mock 搜索，各为 8 次 draft 和 12 次 improve，40 个候选全部执行与评分成功；最终预测分别为 2537 行、3232 行并通过格式检查。工具调用使用受控 stub 检查先读取结果再生成代码、资源次数上限、逐调用计费和用量未知停止；本地未调用真实模型或公网资源，不产生 API 费用。一个审查子 agent 完成复审。Mock 产物位于 runs/local/adaptive_cli_task1_20261130、runs/local/adaptive_cli_task2_20261130；自动检查产物位于 runs/tmp，均已被 .gitignore 忽略。

**检查结果：** 本地回归检查 40 项通过、1 项因平台条件跳过；git diff --check 通过。使用现有 D:/anaconda/python.exe（Python 3.13.9），未安装额外依赖。代码与文档的密钥模式检查未发现真实凭据，API Key 未写入项目。

### 2026-11-30

**决策：** 继续使用当前分支的五项自适应搜索改进，主动联网研究通用方法、文档、公开实现与预训练模型，允许直接复用成熟库。取消默认显式输出上限；对实际用量已知的长度截断采用有限恢复。XGBoost、DeBERTa 等由 Agent 根据开发输入与验证证据自主选择，不建立任务名对应的专用工具。

**对应执行：** 删除 adaptive 的强制输出上限，默认省略 max_tokens/max_completion_tokens；价格元数据补充模型上下文容量，仅用于保守费用预留，价格不变。客户端记录 finish_reason 和截断部分文本；每候选最多恢复 2 次并完整计费，恢复耗尽后可继续下一候选，未知用量仍停止。新增 reference_read，支持公开方法文档/源码文本读取；增加通用预训练运行库、标准 PyTorch .bin 与 SentencePiece 文件支持，优先 safetensors，离线加载并限制为权重；增加资源候选及最终化的 1800 秒执行时限与对应时间预留。服务器路径更新为 ~/ppai/ppai_project。相关文件：configs/default.yaml、model_prices.yaml、optional_dependencies.yaml；requirements-pretrained.txt；src/superagent/contracts.py、llm/client.py、llm/prompts.py、tools/online_resources.py、controller/orchestrator.py、execution/runner.py、cli.py；tests/test_online_methods.py 及既有测试；README.md、docs/interfaces.md、docs/server-run.md、record.md。

**参数：** max_output_tokens=null 使用服务端默认；max_output_recoveries=2 控制每候选长度截断恢复次数；pretrained_candidate_timeout_seconds=1800 控制带模型资源候选及最终化执行时限。context_window_tokens 为学校模型表对应的预算预留元数据，不作为请求输出限制。

**验证：** 本轮模型输出、资料读取和权重格式检查通过；合并回归共 49 项通过、1 项因平台条件跳过，包含两个发布任务各 20 步 Mock 搜索。审查子 agent 复审通过。检查覆盖默认请求不发送输出上限、已知用量截断的费用与恢复上限、未知用量停止、参考文本读取、.bin/SentencePiece 文件选择、safetensors 优先以及首次下载前的最终化预留。未调用真实 LLM，未实际下载、加载或训练大型预训练模型；真实准确率需服务器实验验证。测试产物位于 runs/tmp/online_methods_*，不纳入 Git。

### 2026-12-01

<<<<<<< Updated upstream
**决策：** 当前默认运行配置与 runs/local/run_20261130T122920Z_21ba9155/run_config.json 对齐，使用 24 小时总时限和不限制候选步数的设置。API 请求超时采用保存的失败回复可确认的 360 秒，最多尝试 5 次。

**对应执行：** configs/default.yaml 的 max_runtime_seconds 设为 86400，max_steps 设为 9223372036854775807，与原运行保存值一致。原有普通候选 300 秒、预训练候选 1800 秒、基础最终化预留 900 秒、资源请求 20 秒、模型下载 300 秒、模型费用预算 20 元及无显式输出上限的配置沿用原运行值。configs/aigc_api.yaml 的 timeout_seconds=360、max_attempts=5 已与原运行日志一致。更新 README.md、docs/interfaces.md、docs/server-run.md 的默认配置说明。

**验证：** 当前 default.yaml 的全部字段与原运行配置快照完全一致；API 超时和尝试次数为 360 秒、5 次。一次 Mock 搜索使用显式 1 步检查，确认默认总时限读取为 86400 秒并成功生成最终预测，无 API 费用。检查产物位于 runs/tmp/run_settings_smoke_798c9e337a，已被 Git 忽略。

**决策：** 按课程交付清单在独立 submission_aiaa3102 目录整理英文提交材料，保留原源码和两个 runs/local 结果；不填写姓名学号。团队确认两次运行无人干预。对预测集参与预处理以及运行源码版本证据不完整的情况如实披露。

**对应执行：** 新建英文 README.md、report.md、report.pdf、ai_usage.md、提交说明及来源记录；复制源码、配置、测试、任务数据、全部候选和日志、最终预测方案及结果。已安装依赖二进制以安装日志和版本约束替代。新增独立核对脚本与已选方案重放脚本，不改动原 Agent 算法。

**验证：** 重新核对两个任务的预测、自动选择方案、指标与去重后的调用费用；Task 1 测试准确率 0.7851793456838786，按课程计费规则总费用 5.829645 元；Task 2 测试准确率 0.7054455445544554，总费用 0.111926 元。两个任务免费 Mock 与重放入口检查通过；正式获选模型未在本机重训。PDF 为 8 页并逐页检查排版，验证产物放在 runs/tmp/submission_build，不调用真实 API。

**决策与执行：** 按团队补充的课程计费规则统一提交材料中的总费用表述，更新 README、报告、AI 使用声明、结果汇总与核对脚本；课程计费依据保存在 docs/cost_policy.json，原始运行日志保持原样。
=======
**决策：** 统一 CLI 最终化的资源路径格式，并为已经选定方案的旧运行提供仅最终化入口。保留原搜索结果、选定候选、模型资源和费用日志；只执行既定最终训练和预测，不再发起模型调用或搜索。

**对应执行：** cli.py 直接使用 alias 到路径的映射，同时接受既有带 path 的元数据对象；新增 finalize 子命令，读取原运行的 search_summary.json、task_manifest.json 和 run_config.json。读取测试前检查候选、资源及任务位置并写 final/finalization.json；已选方案和已经最终化的运行不允许恢复搜索。成功最终结果再次调用时直接复用。最终化恢复的时间单独记录。新增包含模型资源的正常 search 与 finalize 检查，以及无 API Key/无 LLM/不重写原记录、重复结果复用、错误输入与搜索恢复限制检查。相关文件：src/superagent/cli.py、tests/test_finalization_cli.py、docs/interfaces.md、docs/server-run.md、README.md、record.md。

**参数：** finalize --run-directory 与 --task-dir 必填；--target-column 默认使用保存的目标列，--prediction-column 默认 prediction；--timeout-seconds 默认使用原配置对应的 300 秒普通候选或 1800 秒预训练候选时限。

**验证：** 31 项相关检查通过，一个审查子 agent 复审通过；覆盖携带模型资源的正常最终化、字符串/对象两种资源格式、旧运行无 API Key 的最终化、原结果文件保持原值、成功结果复用、缺失输入提前报错及测试访问后的搜索恢复限制。未调用真实 API，未新增依赖；检查产物位于 runs/tmp/finalization_cli_* 与 runs/tmp/finalization_regression_*。git diff --check 通过，新增代码与记录未写入凭据。
>>>>>>> Stashed changes

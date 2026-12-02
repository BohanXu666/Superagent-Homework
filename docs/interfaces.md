# 模块接口与执行约束

> 状态：团队已确认，作为模块实现与集成的接口基准。

本文定义 SuperAgent 的任务输入、模型提案、实验结果、模型调用记录及运行规则。目标是让不同成员可以并行实现模块，再按统一数据格式集成。

## 1. 设计约定

1. 同一套 SuperAgent 处理课程发布的所有任务。`task_id` 只用于记录和定位输入，**不用于选择人工预设的任务专用方案**。
2. 任务说明提供任务类型、类别定义和评估指标。评分器按任务公布的指标计算结果，不由 LLM 报告分数。
3. LLM 输出结构化实验**提案**；控制程序负责**校验、执行、评分、记录和停止**。
4. 搜索阶段只向候选代码提供**训练集**和**验证集**。**测试特征**仅在方案选定后用于最终预测；测试标签仅由最终评估程序读取。
5. 所有路径使用相对于项目根目录或本次运行目录的相对路径，不写入成员个人电脑的绝对路径。
6. 联网只由控制程序的通用资源工具执行；外部结果按不可信资料处理，不得用于查找任务或数据集的现成专用解法。

## 2. 数据流

```text
任务文件 → TaskBundle → DataSummary → LLMContext → ExperimentProposal → 候选代码执行
→ ExecutionResult + EvaluationResult → CandidateResult + DecisionRecord  → 继续探索或停止
→ 最终预测与 FinalEvaluationResult
```

`TaskBundle` 由控制程序持有。构造 `LLMContext` 时，只提供当前阶段允许 Agent 使用的任务信息。搜索阶段不得把测试集路径、测试标签或测试结果放进 `LLMContext`。

## 3. 通用格式

- 跨模块记录使用 JSON 对象；追加式运行日志使用 JSONL，每行一条记录。
- 时间统一使用带时区的 ISO 8601 时间。
- `run_id`、`candidate_id`、`call_id` 由控制程序生成，LLM 不负责生成唯一编号。
- LLM 返回的 JSON 必须经过本地字段校验后才能执行。
- 候选代码单独保存为文件；日志记录相对路径，不在多处重复嵌入整段代码。
- 原始提示词和模型回复保存到对应调用记录文件中，记录中保留引用路径；不得记录 API 密钥。

## 4. 任务输入：`TaskBundle`

`TaskBundle` 是控制程序读取的完整任务描述和数据清单。它包含测试集位置，但这份对象本身不能直接传给 LLM 或候选代码。

| 字段               | 类型   | 说明                                     |
| ------------------ | ------ | ---------------------------------------- |
| `task_id`          | 字符串 | 运行记录用标识；不能用来路由任务专用方案 |
| `task_description` | 字符串 | 任务发布说明中的目标、类别定义和要求     |
| `problem_type`     | 字符串 | 当前为 `classification`                  |
| `modality`         | 字符串 | `tabular`、`text`、`image` 或 `mixed`    |
| `class_labels`     | 数组   | 类别值及概率矩阵的列顺序                 |
| `metric`           | 对象   | 指标名称、优化方向、参数和所需预测类型   |
| `splits`           | 对象   | 训练集、验证集、测试集的内部文件清单     |

每个 split 的文件清单支持特征和标签分开存储的文件路径，也支持特征与标签在同一表格中的目标列声明。Task 2 的 CSV 使用 label_pairwise 作为目标列；Task 1 的 NumPy 文件分开保存特征与标签。

按类别目录组织的图像 split 使用 layout: class_subdirectories 和 data_path 描述目录。NumPy 图像数组继续通过 features_path 与 labels_path 描述。

当前加载器支持 CSV、TSV、JSON/JSONL/NDJSON 表格；C_train/y_train 或 X_train/y_train 形式的 NumPy 特征和标签文件；按 train/类别名/图片 与 val/类别名/图片 组织的图像目录（验证目录也可叫 validation）；以及含本地图片路径列的表格清单。目标列可按常见标签名称推断，或由命令行的 --target-column 指定。图像支持 PNG、JPG/JPEG、BMP、GIF、TIFF 和 WebP。

图像清单的路径列可命名为 image_path、image、img、photo、picture 或 file_path；相对路径按任务目录解析。候选代码收到本地图像路径或 NumPy 图像数组。LLM 数据摘要只包含图像数量、格式、尺寸和模式，不包含图像像素或本机路径。

测试 split 的文件位置仅供控制程序内部使用。若标签与特征存放在同一个文件中，数据加载模块必须先将两者分开，再向最终预测阶段提供测试特征。

指标对象示例：

```json
{
  "name": "accuracy",
  "direction": "maximize",
  "prediction_input": "labels",
  "parameters": {}
}
```

`prediction_input` 为 `labels` 或 `probabilities`，由任务规定的指标决定。

## 5. 数据概览：`DataSummary`

数据检查模块返回 `DataSummary`，用于构造 LLM 输入。至少包含：

- 各 split 的样本量、特征数、字段名和数据类型。
- 训练集类别数量与类别分布；可包含验证集概览。
- 缺失值、类别特征基数和明显的数据格式问题。
- 文本长度统计；图像尺寸或图像路径检查结果。
- 少量经过限制的训练样本示例，便于模型识别字段含义。

`DataSummary` 不包含测试标签或测试集评估结果。摘要只保留任务规划所需的信息，避免每轮把完整数据复制进模型提示词。

## 6. 每轮模型输入：`LLMContext`

`LLMContext` 是当前轮传给模型的内容，包含：

| 字段                 | 说明                                             |
| -------------------- | ------------------------------------------------ |
| `task`               | 任务说明、分类问题类型、模态、类别和指标         |
| `data_summary`       | 当前可用训练/验证数据概览                        |
| `workspace_contract` | 候选代码可访问的训练和验证数据接口               |
| `available_tools`    | 可用的数据检查、运行和预测格式检查工具           |
| `history_summary`    | 最近候选的编号、动作、验证结果和错误摘要         |
| `best_candidate`     | 当前最佳有效候选的摘要；没有时为 `null`          |
| `budget`             | 预算上限、已用费用、剩余费用、已用步骤和剩余时间 |

搜索阶段的 `workspace_contract` 不得包含测试集路径。历史信息采用摘要，不重复传入全部模型对话和日志。

## 7. LLM 实验提案：`ExperimentProposal`

模型每轮返回一个 JSON 对象：

```json
{
  "action": "improve",
  "parent_candidate_id": "cand_003",
  "hypothesis": "使用适合类别特征的编码方式可能提升验证集准确率。",
  "change_summary": "替换类别特征编码，并保持其余训练流程不变。",
  "code": "完整的 Python 候选方案代码",
  "resource_requests": []
}
```

| 字段                  | 类型            | 规则                                        |
| --------------------- | --------------- | ------------------------------------------- |
| `action`              | 枚举            | `draft`、`debug` 或 `improve`               |
| `parent_candidate_id` | 字符串或 `null` | 新建方案为 `null`；修复或改进时引用已有候选 |
| `hypothesis`          | 字符串          | 简短说明本次实验想验证什么                  |
| `change_summary`      | 字符串          | 简述相对父候选的改动                        |
| `code`                | 字符串          | 完整、可执行的候选代码                      |
| `resource_requests`   | 对象数组        | 必填；最多两个通用论文检索、模型检索或模型下载请求 |

初版使用完整代码，便于独立执行、保存和复现。`debug` 用于处理父候选的执行错误；`improve` 用于从有效候选继续探索。提案不包含模型自报的分数、费用或是否优于历史方案。

resource_requests 是每轮最多两个对象的必填数组，支持 paper_search、model_search 和 model_download。前两者分别使用 Crossref 和 Hugging Face 公共模型目录检索，搜索结果在后续轮次提供给 LLM。模型下载可在当前候选中使用，并固定到控制程序解析出的提交版本；仅下载模型权重与配置等数据文件，不下载或执行仓库代码。

## 8. 候选代码接口

候选文件 `solution.py` 必须提供：

```python
def fit_predict(
    train_features,
    train_labels,
    predict_features,
    task_spec,
):
    ...
```

- `train_features` 和 `predict_features` 可为表格、含本地图片路径列的图像清单或 NumPy 图像数组；文本作为字符串字段。
- `task_spec` 含模态、类别顺序和任务指标，不含测试标签或测试路径；可选的 resources 字段按别名提供控制程序下载的只读模型目录。
- 函数返回 `PredictionOutput`：至少包含 `labels`；指标需要概率时还需返回 `probabilities`。
- `labels` 必须与输入行数相同、顺序一致，且类别值属于 `class_labels`。
- `probabilities` 的形状为“样本数 × 类别数”，列顺序与 `class_labels` 一致。

验证阶段，执行器用训练集拟合并对验证特征预测。最终阶段，在候选方案锁定后，最终化模块可按任务要求使用允许的训练数据重新拟合，再对测试特征预测。

## 9. 执行与评分结果

执行器返回 `ExecutionResult`：

- `candidate_id`
- `status`：`success`、`error` 或 `timeout`
- `runtime_seconds`
- `dependency_install_seconds`、`dependency_install`：发生缺库安装时记录安装耗时、包版本、状态和安装路径；否则耗时为 0、记录为 `null`。`runtime_seconds` 单独统计候选进程耗时。
- `stdout_path`、`stderr_path`
- `prediction_path`（成功生成预测时）
- `error_summary`（失败时）
- `attempts`：候选首次运行及按需安装后的重试记录，含各次状态、耗时、错误摘要和标准输出/错误路径。

评分器返回 `EvaluationResult`：

- `split`：搜索阶段必须是 `validation`
- `metric_name`
- `metric_value`
- `prediction_type`
- `status`

控制程序汇总两者形成 `CandidateResult`，至少记录候选编号、父候选编号、动作、执行状态、验证指标、运行时间、错误摘要和产物相对路径。评分器只读取验证集标签；候选代码不能自行决定分数。

测试集结果单独记录为 `FinalEvaluationResult`，不写回搜索历史，不提供给 LLM，也不用于重新选择候选。

## 10. 模型调用记录：`ModelCallRecord`

每次 API 调用，包括失败和重试，都记录一条记录：

| 字段                                                  | 说明                               |
| ----------------------------------------------------- | ---------------------------------- |
| `call_id`、`run_id`                                   | 调用和运行编号                     |
| `candidate_id`                                        | 对应候选编号；没有时为 `null`      |
| `purpose`                                             | 例如生成、修复或改进               |
| `provider`、`model`                                   | 提供方和准确型号                   |
| `timestamp`、`status`                                 | 调用时间和结果状态                 |
| `input_tokens`、`output_tokens`                       | API 或平台报告的实际用量；不可得时为 `null` |
| `input_price_per_million`、`output_price_per_million` | 课程要求日期的官方标准单价；不可确定时为 `null` |
| `pricing_date`                                        | 课程指定价格日期                   |
| `cost_rmb`                                            | 本次调用按标准价格计算的人民币费用；不可得时为 `null` |
| `request_path`、`response_path`                       | 脱敏后的请求与回复记录位置         |
| `usage_status`                                        | `reported`、`unavailable` 或 `mock` |

费用按下式计算：

$$
\text{cost}_{RMB} =
\frac{
\text{input tokens}\times\text{input price}
+
\text{output tokens}\times\text{output price}
}{1{,}000{,}000}
$$

正式调用使用课程指定日期的官方标准价格和实际 token 数，不计缓存折扣、平台优惠或免费额度。`usage_status: reported` 时记录实际 token 数、单价和费用；用量无法取得时，token 数、单价（若无法确定档位）和费用记为 `null`，状态记为 `unavailable`，控制器停止后续模型调用，不能用估算值冒充实际用量。Mock 调用记为 `mock`，token 数和费用均为 `null`，不计入预算。

`configs/model_prices.yaml` 按模型分别记录提供方、价格日期和来源。学校 AIGC 客户端默认使用 `DeepSeek-V4.1-Flash`，按课程日期配置输入 ¥0.50 / 百万 token、输出 ¥2.00 / 百万 token；学校当前模型表列出该 API 名称及后端版本 DeepSeek-V4.1-Flash-1017。调用前控制器会校验客户端提供方与价格条目提供方一致，不能把两种网关的价格混用于同一调用。

## 11. 控制器决策与停止条件

`DecisionRecord` 由控制器生成，记录：

- 触发决策的候选编号。
- 下一步动作及候选父节点。
- 决策依据摘要，例如验证结果、错误类型或候选多样性。
- 决策时的已用和剩余预算。
- 是否停止及停止原因。

硬停止条件：

1. 费用预算将达到每个评估任务人民币 20 元上限。
2. 达到配置的最大实验步数。
3. 达到该次运行的时间截止点，并为最终预测和日志保存预留时间。
4. 没有可执行的后续方案，或运行发生无法恢复的错误。

每次调用前，控制器根据剩余预算限制最大输出 token 数；若无法在费用上限内发起调用，则停止探索并选择已有最佳有效候选。无有效候选时，保存失败原因和已完成的部分结果。

“连续若干轮无提升后停止”可作为后续调优项；初版先由硬停止条件保障费用和时间边界。存在多个同分候选时，先选验证运行时间较短者；仍相同时选择较早生成的候选，保证选择规则确定。

### AIDE 风格循环（`--search-strategy legacy`）

完整运行以候选方案树为搜索状态。控制器先产生 8 个 draft 根节点；随后对尚有修复次数的执行或验证失败节点安排 debug；每条失败分支最多修复 max_debug_attempts 次，默认值为 5。Top-3 表示最多保留 3 个验证有效候选作为扩展前沿；有效候选不足 3 个时，前沿按实际数量收缩，失败候选不参与排名但可作为 debug 父节点。每次 improve 从前沿中选择已扩展次数最少的候选；次数相同时按验证指标、运行时间和生成顺序优先。没有有效候选时，先 debug 尚可修复的失败节点；没有待修复节点时，在剩余预算内生成新 draft。控制器只将树的候选编号、动作、验证指标、耗时和错误摘要传入下一轮，并且只附上被选父节点的完整代码。

默认生成 8 个初始 draft，beam_width 默认值为 3。若预算或时限耗尽时仍无有效候选，搜索状态记为 search_incomplete，不进入最终化，也不加载测试集。

循环在预算不足、达到最大步数、达到为最终化预留后的时间界限、用量不可得或模型调用失败时停止。字段或代码格式无效的提案记为一次失败步骤；结果日志保留 attempted_action 和 attempted_parent_candidate_id，使无效 debug 回复也计入对应失败分支的上限；控制器在剩余预算和步数内继续搜索，不执行无效提案。停止后按验证指标、运行时间、生成顺序确定唯一最佳候选；随后才允许加载测试特征与测试标签，执行一次最终重训、预测、格式检查和最终评估。最终测试指标不得写回搜索树或用于发起新候选。

正式模型请求写出前先在 `model_calls.jsonl` 追加 `pending` 记录；收到响应后以相同 `call_id` 追加最终记录。若进程中断而只留下 `pending` 记录，恢复时按用量不可得处理并停止，避免漏记一次已发出的请求。候选程序运行在独立临时工作目录，仅复制候选代码、必要运行包和本轮序列化输入；Python 级文件访问守卫仅允许临时目录、Python 运行环境和本次运行的可选包目录只读访问，并允许只读访问 Linux cgroup v1/v2 的 CPU 配额文件，供 Joblib/Loky 和 scikit-learn 查询可用线程数；仍拒绝项目目录读取、其他外部文件访问、外部进程和网络连接。

候选执行出现 `ModuleNotFoundError` 时，控制程序只从 `configs/optional_dependencies.yaml` 查找允许安装的模块与固定版本，并安装到本次运行目录下的独立包目录。安装成功后用相同候选代码立即重试一次；候选执行总时限包含安装耗时。未知模块、重复安装失败、安装超时或包版本冲突均保留失败记录，由后续 debug 候选改用已知可用的依赖。按需安装通过控制程序调用 pip 完成，候选代码自身不能安装包或访问网络；安装不会修改启动 Agent 的 Conda 环境。安装的 Python 包只能在运行目录中读取，不能由候选代码修改。

若使用同一运行目录恢复中断的搜索，控制器从 model_calls.jsonl 的每个 `call_id` 最新记录恢复已用费用，并按首次启动的墙钟时间继续计算总时限；任何用量不可得记录都会保持停止状态，不将未知费用计为零。已开始最终化的运行不能恢复搜索，防止测试集访问后再改变候选选择。

## 12. 运行产物建议

```text
runs/<run_id>/
├── task_manifest.json
├── data_summary.json
├── resources/
│   └── models/<alias>/          # 控制程序下载的公开模型权重与配置
├── candidates/
│   └── <candidate_id>/
│       ├── solution.py
│       ├── execution.json
│       └── validation_result.json
├── logs/
│   ├── model_calls.jsonl
│   ├── decisions.jsonl
│   ├── candidate_results.jsonl
│   ├── dependency_installs.jsonl
│   └── resource_events.jsonl
├── candidate_dependencies/
│   ├── base_constraints.txt  # 按需安装时捕获的基础环境版本约束
│   └── packages/             # 本次运行按需安装的可选包
└── final/
    ├── solution.py
    ├── predictions.csv
    └── final_evaluation.json
```

所有记录使用相对路径。正式提交所需的模型、预测文件和执行日志应保留在版本库或指定提交目录；临时开发运行可放在 `runs/local/`。

### 运行结果文件说明

| 文件                                    | 内容                                                         |
| --------------------------------------- | ------------------------------------------------------------ |
| `task_manifest.json`                    | 本次任务的说明、分类类型、评估指标和训练/验证文件位置；搜索阶段不保存测试路径或测试标签。 |
| `data_summary.json`                     | 数据检查结果，例如样本量、字段类型、类别分布、缺失值和文本长度统计，供 Agent 了解数据特征。 |
| `candidates/<candidate_id>/solution.py` | LLM 为该轮实验生成的完整候选方案代码。                       |
| `execution.json`                        | 候选代码的运行状态、耗时、输出位置及错误摘要。               |
| `validation_result.json`                | 本地评分器在验证集上计算的指标和评分状态；用于比较候选方案。 |
| `logs/model_calls.jsonl`                | 本次运行的所有模型调用记录，包括模型、调用用途、实际输入输出 token、计费单价、费用，以及请求和回复的记录位置。 |
| `logs/decisions.jsonl`                  | 控制器每轮的决策记录，包括选择的候选或下一步动作、决策依据、剩余预算，以及停止原因。 |
| `logs/candidate_results.jsonl`          | 每个候选方案的索引记录，汇总候选编号、父候选、实验动作、运行状态、验证指标和结果文件位置。 |
| `logs/dependency_installs.jsonl`        | 控制程序按需安装可选依赖时记录模块名、固定包版本、安装状态、耗时和运行目录内的安装路径；不保存 pip 原始输出。 |
| `final/solution.py`                     | 最终选定并可运行的分类方案，包含预测所需的预处理和模型代码。 |
| `final/predictions.csv`                 | 最终测试集预测结果，按测试样本原始顺序保存，并遵守该任务公布的输出格式。 |
| `final/final_evaluation.json`           | 最终测试集评估结果。只在方案锁定后生成，不返回给 Agent，也不用于候选选择。 |

## 13 执行底座实现约定

- 数据加载器支持 CSV、TSV、JSON/JSONL/NDJSON、NumPy 数组、按类别目录组织的图像，以及带本地图像路径的清单；搜索阶段只读取训练和验证数据。图像像素和本机路径不进入 LLM 摘要，任务说明和历史错误中的本机路径在进入上下文前会被替换。
- 开发阶段加载器只返回训练集和验证集；候选代码获得训练特征、训练标签、验证特征和任务规格，不获得验证标签、测试特征或测试标签。
- 候选代码通过四参数 fit_predict 接口返回 PredictionOutput。执行器在子进程的临时工作目录中运行，记录状态、耗时、标准输出/错误和预测产物路径。图像路径会复制为无类别名的临时资产路径，因此按目录组织的测试图像不会通过路径泄露标签。
- CandidateRunner 只向候选代码传递 task_description、problem_type、modality、class_labels、metric 和已下载模型资源别名；模型资源目录在本轮运行内只读。完整任务清单中的 split 路径、测试标签及 task_id 不会进入候选进程。
- 验证评分器只计算 validation 指标，支持 accuracy、balanced_accuracy、F1、precision、recall、ROC-AUC 和 log loss；不支持的指标会明确报错。预测 CSV 的列名和允许类别必须通过 OutputSpec 显式提供，检查器校验列名、行数、空值和类别值。
- ModelCallRecord 按实际 token 数和配置中的官方标准单价计算费用；正式模型调用前，model_prices.yaml 必须填入课程指定日期的官方价格。
- `legacy` 单轮阶段只发起一次模型提案请求；提案无效、调用失败或候选失败时记录原因并结束，不自动修复或重试。CLI 默认使用不计费的 Mock 客户端；`--client aigc` 使用学校 AIGC V2 Chat Completions 接口，读取 `AIGC_API_KEY`，不记录请求头或密钥。
- 学校 AIGC 客户端设置请求超时和最大输出 token；成功响应必须报告 `usage.prompt_tokens` 与 `usage.completion_tokens`（或对应 input/output 字段），否则记录未知用量并停止候选执行。
- 构造 LLMContext 时仅包含任务说明、训练/验证摘要、候选接口、工具说明、历史摘要、可用资源和预算；任务标识及测试集路径、特征、标签不进入上下文。历史非空时只附带控制器选定的一个父候选代码。
- 控制程序可按提案请求检索通用论文与公开模型；每轮最多两个资源请求，每次运行最多下载两个模型且总量不超过 2 GiB。仅访问 Crossref 与 Hugging Face 公共模型仓库，模型固定到解析出的提交版本，且只下载权重和配置数据。候选进程不联网、不执行下载仓库内的代码，模型目录只读。
- 资源请求耗时计入运行时限并为最终化预留时间；资源工具失败会记录事件，候选仍可使用已有资源继续执行。论文检索结果进入后续轮次上下文；获选候选记录的资源映射供最终预测复用。
- 临时 smoke 运行写入 runs/tmp/，该目录由 .gitignore 忽略；正式运行记录另按本文件第 12 节保存。


## 14. 通用联网资源

ExperimentProposal 增加 resource_requests，支持通用 Crossref 文献检索、Hugging Face 公共模型检索和模型下载，以及公开方法文档/实现的 HTTPS 文本读取。请求与结果写入 runs/<run_id>/logs/resource_events.jsonl，模型文件放在 runs/<run_id>/resources/models/<alias>/。检索词用于方法与通用模型，不用于查找课程任务或数据集的现成专用解法；外部摘要作为不可信参考资料处理。

默认每轮最多两个请求、每次搜索最多五条结果、每次运行最多下载两个模型且总量不超过 2 GiB。搜索超时为 20 秒，单个模型下载总时限为 300 秒。网络超时、连接中断、响应体提前结束、无法解析的 JSON 响应及 HTTP 429/5xx 等错误会针对每条 HTTP 请求最多尝试两次；其他永久 HTTP 错误不重试。模型文件先下载到 `resources/models/.staging/<event_id>/`，全部完成后才移动到别名目录，失败的暂存文件不提供给候选，也不会阻止后续事件用同一别名重试。下载仅限公开且非 gated 仓库，固定到解析出的提交版本，优先保存 safetensors；缺少该格式时支持标准 pytorch_model.bin 及其分片，再考虑 ONNX/TFLite，保留 JSON/文本/SentencePiece 分词器配置，不下载或执行仓库代码。候选进程仍禁止联网、启动子进程或自行安装软件，模型资源只读。

`resource_events.jsonl` 每条记录包含状态、网络尝试数、重试数和下载字节数；失败时还包含错误类别、是否属于可重试错误及 HTTP 状态。最近的成功与失败事件会进入后续搜索轮次的 `workspace_contract.resource_history`，`legacy` 控制器不为资源失败额外调用 LLM；`adaptive` 可在本轮受限检索循环内读取失败原因后决定备选方案。请求模型的候选必须检查资源别名和文件是否可用，并提供本候选生成的备选方法。

论文检索与模型检索分别使用 `{"kind":"paper_search","query":"general text embeddings","limit":5}` 和 `{"kind":"model_search","query":"general text embedding model","limit":5}`；下载使用 `{"kind":"model_download","repo_id":"organization/model","alias":"encoder"}`，`revision` 可选。下载只提供权重与配置文件；候选能否加载模型，取决于运行环境中是否已有相应推理库或该库已列入可选依赖清单。

`legacy` 检索结果和失败原因从下一轮开始提供给 LLM；下载资源可由当前候选按 task_spec.resources 中的别名使用。获选候选记录使用的资源映射，最终化沿用同一组资源。公开检索和下载不增加 LLM 调用，但耗时计入总运行时限。

## 15. 自适应方向搜索（默认 `adaptive`）

统一入口通过 `--search-strategy adaptive|legacy` 选择策略。默认 `adaptive`，`legacy` 保留原 init8 节点 Top-3 调度。正式比较使用独立运行目录；不可在同一运行目录恢复时切换策略或方向调度设置。

### 提案与方向

`adaptive` 的最终 `ExperimentProposal` 在原六个字段外必须包含：

```json
{"direction": {"family": "模型方法族", "representation": "特征表示"}}
```

由 LLM 根据当前开发输入自主命名并保持术语一致；同一方法调整超参数不构成新方向。控制器将两项转为小写并规范空格/标点，作为方向标识；相同标识的 draft 会被拒绝并记录一次失败步骤，不执行代码。debug/improve 继承父方案的方向；改换方法或表示应使用 draft。此校验只检查结构化描述，无法证明代码语义完全不同；模型仍须结合已有方向和经验判断实质差异。

### 调度

先收集 8 个通过提案校验的 draft；候选执行失败仍计入这 8 个。有效候选按课程主指标、执行耗时、生成顺序排名；每个方向只取最佳候选，再取最多 3 个不同方向作为扩展前沿，按该方向已尝试的 improve 次数选择扩展较少者。全局历史候选持续保留，最终选优仍在全部有效候选中进行。

同一方向的有效实验若未超过该方向历史最佳，连续无提升计数加一；刷新最佳时清零。默认连续 5 次无提升视为停滞。起草新方向后重开所有方向的观察窗口，历史最佳和实验经验继续保留；至少完成 3 个成功的 improve 后才能再次因停滞触发 draft。其他未停滞的前沿方向优先获得 improve；全部停滞时仍允许 improve，以避免在冷却期间反复 draft。

debug 只处理保存了代码的执行、超时、预测校验或评分失败节点，默认每失败分支最多尝试 5 次。已成功修复的旧失败节点不再重复修复；无效 debug 回复计入次数但不会使原失败代码消失。有有效候选时连续 debug 最多 2 轮，随后让出一次探索机会；没有有效候选时优先在上限内恢复可运行方案。

### 经验与验证反馈

`direction_memory.json` 由候选日志确定性重建，记录方向、尝试次数、最佳结果、无提升计数和近期实验的假设、改动、实际结果及错误。结果区分刷新最佳、没有提升和执行失败；失败不构成整个方向无效的结论。LLM 接收前沿/父方向及最近 16 个方向的详细经验，另附最多 64 个近期方向描述；完整记录保留在文件中。

候选新增 `direction`、`direction_id`、`model_call_ids`、`validation_predictions_path`、`validation_diagnostics_path`、`diagnostics` 字段。`validation_diagnostics.json` 由程序计算验证集混淆矩阵、类别召回率、预测类别数量；有父方案验证预测时，增加改对、改错和预测不同的样本数量。诊断只用于实验分析，不替代课程指标，不包含测试结果或原始错误样本。

### 受限检索循环

需要外部信息时，LLM 可先返回：

```json
{"action":"research","resource_requests":[{"kind":"paper_search","query":"general classification methods","limit":3}]}
```

控制器校验并执行请求，把成功或失败结果送回同一候选的下一次模型调用，允许继续检索/下载或提交完整代码。每候选默认最多 2 个工具轮次、累计最多 2 个资源请求，最终代码请求计入同一候选；无截断恢复时单候选最多 3 次模型调用；全候选另允许最多 2 次已知用量的截断恢复调用。最终提案若带资源请求，也先执行工具并重新请求代码，确保代码可依据本轮结果生成。重复请求、超过轮数或请求数会被拒绝。达到上限时模型须选择已有资源或本地备选方法。

每次模型调用独立保存请求/回复、实际 token 和费用，全部累加至同一任务的人民币 20 元预算；未知用量立即停止。adaptive 以输入 UTF-8 字节数加消息开销和配置预留值两者中的较大值做保守费用预检，实际记账仍只使用返回的 token 数。默认 `max_output_tokens: null`，不发送 `max_tokens` 或 `max_completion_tokens`，采用服务端默认输出额度。未设置显式输出限制时，adaptive 用 model_prices.yaml 中的 `context_window_tokens` 作为输出费用的保守预留上界，不将该值发给 API；每轮实际费用仅使用 API 返回的 token 用量。预留不足时会在实际花满 20 元前停止。工具失败无论是否恢复都保存资源事件。模型调用、检索、下载及候选执行均受总时间和最终化预留约束。`run_config.json` 保存实际运行配置；检索不增加候选步数，但会增加模型调用数和费用。

### 参数

| 参数 | 默认值 | 作用 |
|---|---:|---|
| `search_strategy` / `--search-strategy` | `adaptive` | 自适应方向搜索；`legacy` 为原调度 |
| `direction_patience` | 5 | 同方向连续有效实验无提升的窗口 |
| `max_consecutive_debug` | 2 | 有有效方案时连续 debug 上限 |
| `diversification_cooldown` | 3 | 新 draft 后再次停滞换方向前须完成的成功 improve 数 |
| `max_research_rounds` | 2 | 每候选最多工具轮次，另有一次最终代码调用 |
| `max_output_recoveries` | 2 | 每候选已知用量的输出截断恢复次数 |
| `pretrained_candidate_timeout_seconds` | 1800 | 使用下载模型资源的候选执行与最终化时限，受总剩余时间约束 |
| `--max-steps` | 不限制 | 配置以 9223372036854775807 表示；显式传入 0 也表示只按时间、费用等条件截止 |

初始化 8 个方向、Top-3 宽度、每分支 5 次修复、每轮资源上限、主指标和测试集访问规则继续沿用既定约束。20 步 Mock 检查仅验证控制流程与代码执行；合成方向和重复基线代码不代表真实方法多样性或准确率提升。

## 16. 已有方法、预训练模型与输出恢复

LLM 应在尚无相关参考时主动研究通用方法，在方向停滞时查找更有依据的替代方法；可直接使用成熟库和公开方法实现。XGBoost/LightGBM/CatBoost、DeBERTa 等仅作为通用方法示例，不按任务名触发固定方案，不获取测试标签、数据集专用答案或现成预测。

新增资源请求：

```json
{"kind":"reference_read","url":"https://example.org/general-method","max_chars":8000}
```

读取公开文档、论文 HTML/摘要或原始代码文本；每次最多读取 256 KiB、返回最多 12000 字符，结果和 URL 写入资源日志并进入本轮后续提示。外部文字仅作参考，工具不执行源码。它与论文检索、模型检索/下载共用每候选 2 个请求、每运行 30 个请求的限制。研究和最终提案都继续由同一个 Agent 自主完成。

可选运行库清单增加 Torch 2.6.0、Transformers 4.51.3、SentencePiece 0.2.0、Accelerate 1.6.0、Safetensors 0.5.3、Protobuf 5.29.4；基础环境可通过 requirements-pretrained.txt 提前安装，并同时准备 XGBoost。原有其他库继续按需安装。模型下载支持标准 PyTorch .bin 权重，优先选择同仓库 safetensors，避免同时下载重复格式。候选使用本地资源别名加载模型，启用离线模式，Torch 强制 weights_only，缓存位于候选临时工作目录；不加载远程仓库 Python 代码。LLM 根据实际时间和硬件选择冻结表示或微调，不保证每个模型都可在现有硬件及时限内训练完成。

携带模型资源的 adaptive 候选默认最多运行 1800 秒，普通候选为 300 秒；最终训练采用与获选候选匹配的时限。模型资源进入候选记录后，搜索同步扩大最终化预留；模型下载前也检查执行与最终化所需的时间。legacy 保留普通候选时限。

客户端将 `finish_reason=length` 明确标记为截断，保留已返回的部分文本和实际用量，禁止执行不完整提案。adaptive 每候选默认最多恢复 2 次，并反馈要求精简方案、使用成熟库；各次调用分别记账。超过恢复次数，候选记为 model_output_truncated，控制器可以继续下一候选；这类失败不作为 debug 父节点。用量不可得仍立即停止后续调用，其他模型调用错误沿用原停止规则。服务端自身的输出/上下文限制仍然存在。

## 17. 选定方案的最终化与恢复

search_summary.json 的 selected_resources 采用 alias -> 相对模型目录字符串；最终化沿用同一映射，不把字符串当成带 path 属性的对象。CLI 同时接受早期 alias -> {path: ...} 的元数据形式并转为相同路径映射。

新增统一入口：

```bash
python src/superagent/cli.py finalize --run-directory runs/local/<run_id> --task-dir data/tasks/released/headlines_ctr
```

该入口只读取保存的 search_summary.json、task_manifest.json、run_config.json 及选定候选代码/资源，完成既定最终训练、测试预测、格式检查和评分；不构造模型客户端，不调用 LLM，不重跑搜索，不重新排名候选，不更新原搜索摘要、候选记录、代码或费用日志。当前接口只保存 fit_predict 代码与资源，因此最终训练仍需执行一次；没有可跳过训练的独立已拟合分类器产物。

参数为 --run-directory（必填，原运行目录）、--task-dir（必填，原任务目录）、--target-column（默认读取原清单）、--prediction-column（默认 prediction）、--timeout-seconds（默认沿用保存配置的普通/预训练候选时限）。显式的最终化恢复具有独立开始时间和执行时限，写入 final/finalization.json；原搜索的时间与费用记录保持原值。

CLI 在读测试集前验证原候选代码、模型目录与开发数据位置，并写入 final/finalization.json，记录固定候选、资源、模式、开始时间、状态和耗时。已保存最终候选的运行，或已有最终化记录的运行，均不得恢复搜索。最终化完成后重复调用复用保存的最终结果，不再次训练或评分；任务结果依然位于 final/ 中。

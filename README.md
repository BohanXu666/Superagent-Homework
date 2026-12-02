# AIAA3102 Final Project — General Algorithm SuperAgent

## 项目简介

本项目实现一个通用分类任务 SuperAgent。Agent 接收任务说明和训练数据后，会检查数据、提出实验方案、运行候选模型，并根据验证结果继续探索。达到预算或停止条件后，Agent 选出方案并生成最终预测文件及执行记录。

同一个 Agent 用于课程发布的不同任务。它可以根据任务说明、数据特征和实验结果调整方案；不能根据任务名或数据集名调用人工预设的专用解法。搜索阶段可自主请求通用研究资料检索或公开预训练模型检索与下载。

## 整体流程

```
任务说明与训练数据
        ↓
数据检查与摘要
        ↓
LLM 提出实验方案并生成或修改代码
        ↓
执行候选方案
        ↓
本地程序计算验证指标、记录结果
        ↓
Agent 根据历史实验继续探索或停止
        ↓
锁定最终方案，生成预测和完整执行记录
```

验证集用于开发阶段的实验比较。测试集只在方案选定后用于最终评估。

## 代码库结构

```text
ppai_project/
├── README.md
├── record.md
├── requirements.txt
├── .gitignore
├── configs/
│   ├── default.yaml
│   ├── model_prices.yaml
│   └── optional_dependencies.yaml
├── docs/
│   ├── team-plan.md
│   ├── interfaces.md
│   └── course/
│       └── AIAA3102_Final_Project_Full_Assignment_Requirements.md
├── data/
│   └── tasks/
│       └── released/
│           ├── in_vehicle_coupon_recommendation/
│           │   ├── Readme.md
│           │   ├── info.json
│           │   ├── C_train.npy
│           │   ├── y_train.npy
│           │   ├── C_val.npy
│           │   ├── y_val.npy
│           │   ├── C_test.npy
│           │   └── y_test.npy
│           └── headlines_ctr/
│               ├── README.md
│               ├── train.csv
│               ├── val.csv
│               └── test.csv
├── src/
│   └── superagent/
│       ├── cli.py
│       ├── contracts.py
│       ├── data/
│       │   ├── loader.py
│       │   └── inspector.py
│       ├── controller/
│       │   ├── orchestrator.py
│       │   ├── search_policy.py
│       │   └── budget.py
│       ├── llm/
│       │   ├── client.py
│       │   └── prompts.py
│       ├── tools/
│       │   ├── data_inspector.py
│       │   ├── validation.py
│       │   └── prediction_validator.py
│       ├── execution/
│       │   ├── runner.py
│       │   ├── dependencies.py
│       │   └── workspace.py
│       ├── evaluation/
│       │   └── scorer.py
│       ├── search/
│       │   └── journal.py
│       ├── tracking/
│       │   └── run_logger.py
│       └── finalization/
│           └── predictor.py
├── runs/
└── tests/
```

`controller/` 管理实验循环、探索策略和预算；`llm/` 连接模型并生成提示；`tools/` 提供数据检查和文件校验等通用功能；`execution/` 运行候选代码；`evaluation/` 计算验证指标；`search/` 保存候选方案及其关系；`tracking/` 记录模型调用和实验过程；`finalization/` 使用选定方案生成最终预测。

`contracts.py` 定义各模块之间共享的数据格式。团队分工和接口约定分别记录在 `docs/team-plan.md` 和 `docs/interfaces.md`。每次运行的候选代码、指标、模型用量和结果保存在 `runs/`。

record.md 记录团队确认的设计决策及相应代码改动。

## 课程任务数据

| 任务 | 数据类型与目标 | 数据规模 | 指标 |
|---|---|---:|---|
| In-Vehicle Coupon Recommendation | 根据司机、优惠券和驾驶情境特征，预测司机是否接受优惠券 | 训练 8,117；验证 2,030；测试 2,537 | Accuracy |
| Headlines CTR | 比较两个新闻标题，预测哪个标题的实际点击率更高 | 训练 8,301；验证 940；测试 3,232 | Accuracy |

任务说明文件随各自数据放在 `data/tasks/released/` 下。Task 1 的特征存于 `.npy` 文件；Task 2 的 CSV 包含 `headline_A`、`headline_B` 和 `label_pairwise`。

开发阶段只向 Agent 提供训练集和验证集。Task 1 的 `y_test.npy` 不提供给 Agent；Task 2 的测试集包含标签列，交给 Agent 的测试输入只能包含两个标题，`label_pairwise` 留给最终评估程序。方案锁定后才使用测试数据进行最终评估。

## 支持的数据输入格式

除课程发布的 NumPy 与 CSV 数据外，加载器也支持 TSV、JSON/JSONL/NDJSON 表格、NumPy 图像数组、按类别子目录组织的图像，以及包含本地图像路径的表格清单。图像目录采用 train/类别名/图片 和 val/类别名/图片 布局；验证目录也可命名为 validation。表格目标列可由常见名称自动识别，其他名称通过 --target-column 指定。

候选代码通过数据摘要中列出的图片路径字段读取路径型图像，或直接接收 NumPy 图像数组。传给 LLM 的摘要只包含图像格式、尺寸、数量等概览，不包含图像内容和本机路径。加载器只读取训练集和验证集。

## 联网研究与预训练模型

模型可在结构化提案中请求 Crossref 论文检索、Hugging Face 公共模型检索或模型文件下载。控制程序执行并记录请求和结果；默认 adaptive 策略会先将检索结果返回 LLM，再生成本候选代码；legacy 策略从下一轮起提供检索结果。下载资源会在当前候选中通过 task_spec.resources 按别名读取，并在最终化时随获选方案重用。模型文件放在本次运行目录的 resources/models/ 下。

下载仅允许权重与配置等数据文件，固定到解析出的模型提交版本；不下载或执行仓库中的 Python 代码。候选程序仍禁止联网、安装依赖和启动子进程，模型文件只读。每轮最多两个资源请求、每次最多五条搜索结果；每次运行最多下载两个模型、累计不超过 2 GiB。下载不安装推理框架；候选能否加载模型，取决于运行环境中是否已有相应推理库或该库已列入可选依赖清单。公开检索和下载不计入模型 token 费用，但耗时纳入总运行时间，并受已有模型费用预算和最终化预留约束。

网络超时、连接中断、响应体提前结束、无法解析的 JSON 响应和 HTTP 429/5xx 等错误会针对每条 HTTP 请求最多尝试两次；其他永久 HTTP 错误不重试。资源日志记录失败类型、HTTP 状态、重试次数和已下载字节；未完成文件留在按事件隔离的暂存目录，成功后才发布给候选。搜索循环的下一轮会收到近期失败记录，模型相关候选也必须在资源不可用时走其提案生成的备选方法。

## 环境配置与运行

安装依赖：

```bash
pip install -r requirements.txt
```

候选执行时若因 `ModuleNotFoundError` 缺少 `configs/optional_dependencies.yaml` 中的可选包，控制程序会在本次运行目录下安装固定版本，并立即用原候选重试一次。安装包和基础环境版本约束保存在 `runs/local/<run_id>/candidate_dependencies/`，安装记录保存在 `logs/dependency_installs.jsonl`。候选代码本身仍不能运行 pip、启动外部进程或联网；未列入清单的包或安装失败会作为执行错误交给后续 debug。按需安装需要服务器能够访问配置的软件源，安装时间计入候选的 300 秒总时限。

项目支持单轮 run 和完整 search 两种入口。run 执行一个候选，可先进行受限检索再生成代码、执行和验证评分；search 按候选树自动循环，并在锁定候选后完成最终预测。Mock 是默认客户端，不产生 API 费用。

从项目根目录运行一个 Mock 单轮实验：

```bash
python src/superagent/cli.py run --task-dir data/tasks/released/in_vehicle_coupon_recommendation
```

将任务目录替换为 `data/tasks/released/headlines_ctr` 可运行另一个发布任务。结果写入 `runs/local/<run_id>/`；CLI 只加载训练集和验证集，测试数据不进入本轮。

`--search-strategy legacy` 使用原 AIDE 风格的方案树循环：先生成 8 个 draft 根节点，对执行或验证失败方案进行 debug，每条失败分支最多修复 5 次，再从验证集排名前 3 的有效候选中轮流扩展探索较少的节点。Top-3 是最大宽度；有效候选不足 3 个时按实际数量继续搜索，失败节点不参与排名但可作为 debug 父节点。没有有效候选时，先修复尚有次数的失败节点，再在剩余预算内生成新 draft。搜索停止后，程序选择验证集最佳候选，合并训练与验证数据重训一次，并生成最终测试预测、格式检查和测试指标；若始终没有有效候选，则记录搜索未完成并跳过最终化，不读取测试集。测试集不会进入搜索提示词、候选比较或下一轮决策。

\`\`\`powershell
python src/superagent/cli.py search --client mock --task-dir data/tasks/released/in_vehicle_coupon_recommendation --time-limit-seconds 86400 --max-steps 20
\`\`\`

正式运行默认使用学校 API 模型 DeepSeek-V4.1-Flash。预算为每任务 ¥20；配置按 2026-10-21 标准价记录输入 ¥0.50 / 百万 token、输出 ¥2.00 / 百万 token。完整运行的默认总时限为 24 小时，不按候选步数提前停止；基础最终化预留为十五分钟，使用预训练资源时会按对应执行时限扩大。仅在尚未开始最终化时，才可对同一 --run-directory 使用 --resume；已记录的费用会恢复并继续计入同一预算。

学校 API 完整运行使用 `DeepSeek-V4.1-Flash`，需要完整 API Key 值（Key ID 不够），并会产生实际费用。学校 API 默认配置使用 V2 地址和 `AIGC_API_KEY` 环境变量。请在 PowerShell 中运行以下脚本；Key 在隐藏输入中读取，只对该次进程有效，脚本结束后清除：

```powershell
$secureKey = Read-Host "输入完整 AIGC API Key" -AsSecureString
$keyPointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secureKey)
try {
    $env:AIGC_API_KEY = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($keyPointer)
    python src/superagent/cli.py search --client aigc --task-dir data/tasks/released/in_vehicle_coupon_recommendation --model DeepSeek-V4.1-Flash --time-limit-seconds 86400 --max-steps 0
} finally {
    Remove-Item Env:AIGC_API_KEY -ErrorAction SilentlyContinue
    [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($keyPointer)
    Remove-Variable secureKey, keyPointer -ErrorAction SilentlyContinue
}
```

运行前请确认该 Key 的费用限额和课程允许使用的计价口径。学校价格配置记在 `configs/model_prices.yaml`；学校模型列表没有提供 2026-10-21 的历史价格快照，正式报告应和课程要求的价格凭证核对。

## 预算与执行记录

每个评估任务的模型使用费用上限为人民币 20 元。只使用课程规定范围内的 Qwen 或 DeepSeek 模型，并按课程指定日期的官方标准 token 价格记录费用。执行日志记录候选方案、实验结果、关键决策，以及模型名称、输入输出 token 和费用。

最终报告中的结果须由提交版本的 SuperAgent 生成，并与保存的方案和执行记录一致。


## 自适应方向搜索

默认 `--search-strategy adaptive` 集成五项功能：同方向停滞判断与 debug 轮数调度、不同方向 Top-3、实验经验记忆、验证错误诊断、先检索再生成代码的受限工具循环。初始 draft 数为 8，每失败分支 debug 最多 5 次；默认连续有效实验 5 次无提升触发换方向，新 draft 后至少进行 3 次成功 improve 才可再次因停滞换方向。有有效候选时连续 debug 最多 2 次。

默认不发送输出 token 上限，使用服务端默认值；每候选最多 2 个资源请求和 2 个工具轮次，通常最多 3 次模型调用，另允许最多 2 次已知用量的截断恢复；每次调用独立记账，共用每任务 ¥20 上限。运行目录新增 `run_config.json`、`direction_memory.json`，候选目录新增 `validation_diagnostics.json`。搜索和诊断仅使用训练/验证数据；最终测试只在方案选定后执行。

参数、字段和旧策略复现约定见 [模块接口与执行约束](docs/interfaces.md#15-自适应方向搜索默认-adaptive)。服务器上两个任务各运行 24 小时的命令见 [服务器运行](docs/server-run.md)。

```bash
python src/superagent/cli.py search --client mock --search-strategy adaptive --task-dir data/tasks/released/in_vehicle_coupon_recommendation --max-steps 20
```

Mock 使用合成方向和多数类基线验证流程，不衡量模型能力。`--max-steps 0` 可解除候选步数限制；预算不足、时间预留、模型调用失败或用量未知仍会提前停止。`--search-strategy legacy` 可复现原 init8 节点 Top-3 调度；不同策略使用新的运行目录。

## 复用已有方法与模型

Agent 可主动检索通用论文和公开预训练模型，并通过 reference_read 读取方法文档或公开实现，再自主选择库、改写候选代码并实验。支持 XGBoost 等成熟算法库，以及通过 Transformers/Torch 使用 DeBERTa 等通用编码器；示例不按课程任务名触发专用方案。下载优先使用 safetensors，同时支持标准 PyTorch .bin 和 SentencePiece 分词器文件；候选只从本地资源别名加载，运行期间保持离线。

正式运行前可安装 XGBoost 和通用预训练运行库：

```bash
python -m pip install -r requirements-pretrained.txt
```

有下载模型资源的候选默认执行时限 1800 秒，普通候选 300 秒，最终化采用匹配时限并预留时间。模型能否完成训练仍取决于硬件与数据规模。没有预装的可选包按运行目录内的既定机制安装；提前准备较大的运行库可减少运行期间的安装耗时。

输出截断且实际用量已知时，控制器保存费用后最多恢复 2 次；仍失败则继续下一候选。没有显式输出上限时，费用预检按学校公布的模型上下文容量保守预留，不将预留值作为 API 输出限制；实际 token 费用持续计入每任务 20 元预算。全部模型用量未知或其他模型调用错误仍可能提前停止。

## 已选方案补做最终预测

```bash
python src/superagent/cli.py finalize --task-dir data/tasks/released/headlines_ctr --run-directory runs/local/<run_id>
```

finalize 沿用该目录保存的选定候选、任务规格和模型资源，执行一次最终训练与预测，不调用 LLM，也不重新搜索。无需 API Key。--timeout-seconds 默认采用原运行配置；恢复开始时间和耗时记录在 final/finalization.json 中。成功结果重复调用时直接复用。完整参数和恢复说明见 [服务器运行](docs/server-run.md#从已选方案补做最终预测)。

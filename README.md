# AIAA3102 Final Project — General Algorithm SuperAgent

## 项目简介

本项目实现一个通用分类任务 SuperAgent。Agent 接收任务说明和训练数据后，会检查数据、提出实验方案、运行候选模型，并根据验证结果继续探索。达到预算或停止条件后，Agent 选出方案并生成最终预测文件及执行记录。

同一个 Agent 用于课程发布的不同任务。它可以根据任务说明、数据特征和实验结果调整方案；不能根据任务名或数据集名调用人工预设的专用解法。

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
├── requirements.txt
├── .gitignore
├── configs/
│   ├── default.yaml
│   └── model_prices.yaml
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

## 课程任务数据

| 任务 | 数据类型与目标 | 数据规模 | 指标 |
|---|---|---:|---|
| In-Vehicle Coupon Recommendation | 根据司机、优惠券和驾驶情境特征，预测司机是否接受优惠券 | 训练 8,117；验证 2,030；测试 2,537 | Accuracy |
| Headlines CTR | 比较两个新闻标题，预测哪个标题的实际点击率更高 | 训练 8,301；验证 940；测试 3,232 | Accuracy |

任务说明文件随各自数据放在 `data/tasks/released/` 下。Task 1 的特征存于 `.npy` 文件；Task 2 的 CSV 包含 `headline_A`、`headline_B` 和 `label_pairwise`。

开发阶段只向 Agent 提供训练集和验证集。Task 1 的 `y_test.npy` 不提供给 Agent；Task 2 的测试集包含标签列，交给 Agent 的测试输入只能包含两个标题，`label_pairwise` 留给最终评估程序。方案锁定后才使用测试数据进行最终评估。

## 环境配置与运行

安装依赖：

```bash
pip install -r requirements.txt
```

当前阶段已实现数据加载与摘要、候选子进程执行、验证准确率计算、预测 CSV 检查、预算费用计算和 JSONL 执行日志。LLM 接入、自动实验循环和统一启动入口属于后续步骤。候选代码按 docs/interfaces.md 提供 fit_predict(train_features, train_labels, predict_features, task_spec)，返回包含 labels 的 PredictionOutput。预测文件的列名与允许类别由 OutputSpec 指定。API 密钥通过本地环境配置提供，不提交到代码库。

## 预算与执行记录

每个评估任务的模型使用费用上限为人民币 20 元。只使用课程规定范围内的 Qwen 或 DeepSeek 模型，并按课程指定日期的官方标准 token 价格记录费用。执行日志记录候选方案、实验结果、关键决策，以及模型名称、输入输出 token 和费用。

最终报告中的结果须由提交版本的 SuperAgent 生成，并与保存的方案和执行记录一致。


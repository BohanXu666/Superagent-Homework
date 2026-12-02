# 服务器运行两个发布任务

当前实现位于 `fianl_try` 分支。先在本地提交、推送本次代码；服务器在项目目录同步该分支：

```bash
cd ~/ppai/ppai_project
git switch fianl_try
git pull --ff-only origin fianl_try
```

两个任务分别运行，互相使用独立的日志目录和每任务人民币 20 元预算。每任务默认总时限 86400 秒，包含最终化；时间是上限，预算不足、模型请求失败或用量不可得时会提前结束。默认不按候选步数提前停止，配置以极大整数表示；`--max-steps 0` 同样表示不限制步数。默认不向 API 发送输出 token 上限。输出截断且用量已知时可有限恢复；费用预检按服务端上下文容量保守预留，实际费用仍按 token 计。

## 环境与终端

在服务器分配给项目的运行环境中打开两个独立终端。需要在 SSH 断开后继续运行时，分别先进入 `tmux new -s superagent_task1` 和 `tmux new -s superagent_task2`。每个终端执行环境初始化：

```bash
module load anaconda3
eval "$(conda shell.bash hook)"
conda activate superagent
cd ~/ppai/ppai_project
python -m pip install -r requirements.txt
python -m pip install -r requirements-pretrained.txt
```

## Task 1

在第一个终端完整执行。输入的是 API Key 的完整值；提示时不回显，不写入命令历史。括号建立临时子 shell，退出时清理其中的环境变量。

```bash
( trap 'unset AIGC_API_KEY' EXIT; IFS= read -r -s -p "输入完整 AIGC API Key: " AIGC_API_KEY; printf '\n'; export AIGC_API_KEY; python src/superagent/cli.py search --client aigc --search-strategy adaptive --task-dir data/tasks/released/in_vehicle_coupon_recommendation --model DeepSeek-V4.1-Flash --time-limit-seconds 86400 --max-steps 0 )
```

## Task 2

在第二个终端执行，可与 Task 1 同时运行；同时运行会共享服务器计算资源。

```bash
( trap 'unset AIGC_API_KEY' EXIT; IFS= read -r -s -p "输入完整 AIGC API Key: " AIGC_API_KEY; printf '\n'; export AIGC_API_KEY; python src/superagent/cli.py search --client aigc --search-strategy adaptive --task-dir data/tasks/released/headlines_ctr --model DeepSeek-V4.1-Flash --time-limit-seconds 86400 --max-steps 0 )
```

tmux 中按 Ctrl+B，再按 D 可离开会话；查看时使用 `tmux attach -t superagent_task1` 或 `tmux attach -t superagent_task2`。服务器自动生成各自的 `runs/local/<run_id>/`。终端最终会输出对应目录。

## 结果位置

- `run_config.json`：实际使用的策略、窗口、步数和时间预算。
- `search_summary.json`：完成步数、停止原因、实际模型费用、选定候选和验证指标。
- `direction_memory.json`：按方向组织的实验经验和最佳方案。
- `logs/model_calls.jsonl`：各轮模型调用和 token 费用。每个 `call_id` 取最新一条，不能重复累计 pending 与最终记录。
- `logs/decisions.jsonl`、`logs/candidate_results.jsonl`：调度、候选和资源事件关联。
- `candidates/<candidate_id>/validation_diagnostics.json`：验证错误诊断与父子方案比较。
- `final/final_evaluation.json`、`final/predictions.csv`、`final/solution.py`：最终测试指标、预测与可运行方案。

测试集只在锁定最终候选后使用，不反馈给后续搜索。进入最终化的运行目录不可恢复搜索。比较旧策略时将命令中的 `adaptive` 换为 `legacy`，使用独立的新运行目录。

较大的预训练运行库建议在正式运行前安装完成。若之前运行已经生成 final/ 中的结果，使用新运行目录重跑；不得在已访问测试集后恢复搜索。

## 从已选方案补做最终预测

已有运行保存了 search_summary.json 和选定候选时，使用 finalize，不重新搜索，也不需要 API Key。保留原运行目录中的候选代码、模型资源和按需安装的包目录；更新服务器上的 src/superagent/cli.py 后，在项目根目录执行：

```bash
python src/superagent/cli.py finalize --task-dir data/tasks/released/headlines_ctr --run-directory runs/local/<run_id>
```

将 <run_id> 替换为原运行编号。Task 1 使用 data/tasks/released/in_vehicle_coupon_recommendation。入口沿用原 search_summary.json 中选定的候选与资源，以及 task_manifest.json 的任务规格；使用 run_config.json 的执行时限，普通候选默认 300 秒，预训练资源候选默认 1800 秒。仅最终训练、预测和评分需要执行，不重复 LLM 调用或候选搜索。

若需查找最近一次 Task 2 的已选运行，可先执行下方命令并确认打印的目录，再使用上面的 finalize 命令：

```bash
python -c "import json; from pathlib import Path; runs=[p.parent for p in Path('runs/local').glob('run_*/search_summary.json') if json.loads((p.parent/'task_manifest.json').read_text())['task_id']=='headlines_ctr']; print(max(runs,key=lambda p:(p/'search_summary.json').stat().st_mtime))"
```

`--timeout-seconds` 可指定本次最终化的正整数秒数；默认沿用原运行配置，不重新计算搜索预算或启动搜索。恢复发生在原搜索结束之后，开始时间、耗时和模式写入 final/finalization.json，额外恢复时间须单独如实记录，不计作原时限内完成的搜索。

预测写入原运行目录的 final/predictions.csv，指标写入 final/final_evaluation.json。已完成的最终结果会直接复用，不重新训练和评分；缺失候选代码或模型资源时，在读取测试数据前报错，须恢复原文件。final/finalization.json 会在读取测试数据前写入，禁止恢复搜索；旧运行已经保存最终候选时也必须使用 finalize，不能使用 search --resume。

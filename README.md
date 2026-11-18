# General Algorithm SuperAgent — 第一版稳定 hybrid

这是旧稳定版 **hybrid v1** 的独立发布分支 `codex/hybrid-v1-stable`。
Agent 源码与两项正式运行保存的源码快照逐文件一致。后续 `research/` 探索变体未包含在此分支。

## 设计与流程

同一个通用 Agent 接收任务说明和训练数据，在训练集内划出 20% 搜索集；先执行通用基线，再由 DeepSeek-V4.1-Flash 最多提出 5 轮候选。前两轮使用结构化模型库，随后最多两次开放代码生成/修复，剩余轮次返回结构化提案。每轮从头训练候选，保存父子关系、指标、错误和调用费用。预算或停止条件可能导致提前结束。

搜索结束后冻结 shortlist（最多 3 个候选），分别在完整训练集上重新拟合，用课程公布验证集选择最终方案。测试评价通过独立命令执行，不参与搜索。控制器借鉴 AIDE 思想自行实现，没有导入上游 AIDE 源码；参考范围见 [研究设计](docs/research-design.md)。

## 已保存的第一版结果

| 任务 | 验证准确率 | 测试准确率 | 提案调用数 | 本次运行调用费（元） |
| --- | ---: | ---: | ---: | ---: |
| 优惠券接受分类 | 75.37% | 77.22% | 5 | 0.117595 |
| 标题点击率比较 | 69.15% | 69.37% | 5 | 0.109828 |

两项使用同一 Agent 源码、配置和 seed=42。这是一组历史运行，重新调用 API 不保证逐字或逐分复现。费用按运行时保存的历史定价依据核算，未来运行应核对平台模型和价格。测试已经观察，不可继续用这些测试结果调参或挑选候选。

## 安装与运行（PowerShell）

需要 Python 3.11 或以上，现有分类任务使用 CPU；LLM 通过学校 API 调用。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,boost]"
Copy-Item .env.example .env
```

在本机 `.env` 中填写 `HKUST_API_KEY`，不要提交真实密钥。依赖的历史实测版本见 `requirements-tested.txt`。课程数据已保留在原仓库 `data/tasks/released/`。

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m superagent run --task configs/tasks/coupon.yaml --out runs/experiments/coupon-v1-new --config configs/hybrid.yaml
.\.venv\Scripts\python.exe -m superagent run --task configs/tasks/headlines.yaml --out runs/experiments/headlines-v1-new --config configs/hybrid.yaml
```

真实运行会调用 API 并产生费用；必须使用全新输出目录。当前 v1 不支持恢复已完成的搜索。5 轮是 `max_steps` 配置上限，增加轮数时还需要相应考虑 `max_code_attempts`、`patience` 和预算。

完成模型选择后，可以对新运行进行一次独立测试评价：

```powershell
.\.venv\Scripts\python.exe -m superagent evaluate-test --task configs/tasks/coupon.yaml --run runs/experiments/coupon-v1-new
```

## 目录与复现范围

- `src/superagent/`：第一版 Agent 源码。
- `configs/hybrid.yaml`：产生上述结果的 5 轮配置。
- `artifacts/hybrid-v1/`：两项任务的提案请求/响应、费用和决策日志、候选代码、验证记录、最终代码和测试预测。
- `docs/release-freeze.json`：原始源码冻结记录。
- `docs/final-results.md`：第一版实验分析；其中本机运行路径和额外开发实验索引是历史记录，全部开发产物未打包。
- `artifacts/hybrid-v1/manifest.json`：未上传模型的大小和 SHA-256。

本分支不包含 `.env`、虚拟环境、训练好的二进制模型、序列化输入和原始流式分块。优惠券最终模型约 148 MiB，超过 GitHub 普通文件限制；原件及完整运行目录仍保留在本机。`artifacts/` 用于审计，不能直接作为 `predict --run` 的完整模型目录；运行上面的 `run` 命令可重新生成完整可预测目录。最终候选代码已保存，但重新训练属于新运行，不等于恢复原始冻结模型。

这是第一版的独立归档分支，不合并或覆盖仓库主分支上其他同学的后续实现。源代码 SHA-256：`bd4c9157e133dc8ab2a9f5f5acc9600c183caf4e57cb0fc4ca6fe2bbc2877214`。Python 文件保留原始字节以便核对该哈希。

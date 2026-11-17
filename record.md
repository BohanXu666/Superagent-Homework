# 项目决策与代码变更记录

本文件记录项目决策及其对应的实现改动。每次确认一项影响实现方向的决策，或完成一组代码改动时，立即追加记录。每条记录只包含以下两项：

- 决策：记录团队确认的做法和边界。
- 对应执行：记录落实决策的代码、接口或文档改动。

## 记录

### 2026-11-18

**决策：** 参考 AIDE 的任务目录和数据概览方式，让同一 SuperAgent 能处理多种分类输入格式，包括图像；训练和验证数据可供候选代码使用，测试数据仍只留给最终阶段。LLM 只接收数据摘要，不接收图像像素或本机路径。

**对应执行：** 扩展数据加载器以支持 CSV、TSV、JSON/JSONL/NDJSON、NumPy 表格或图像数组、按类别目录组织的图像，以及带图像路径的表格清单；更新图像数据摘要和候选输入提示；搜索阶段任务清单只保存训练/验证路径，并对进入 LLM 上下文的本机路径做脱敏；改进文本/表格模态判别；更新接口说明、依赖和 README，并新增本记录文件。具体文件：src/superagent/contracts.py、src/superagent/data/loader.py、src/superagent/data/inspector.py、src/superagent/cli.py、src/superagent/controller/orchestrator.py、src/superagent/llm/prompts.py、requirements.txt、docs/interfaces.md、README.md、record.md。

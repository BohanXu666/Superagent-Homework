# 第一版稳定 hybrid 发布记录

- 分支：`codex/hybrid-v1-stable`。
- 基于本机第一版开发所用提交 `4c0af92980c95093805f4e1e23a73c503540daf8`，不混入主分支后续改动。
- Agent Python 源码逐文件复制自原始正式运行的 `runtime/superagent`，与本机当前主代码也一致。
- Git 暂存内容核对冻结哈希：`bd4c9157e133dc8ab2a9f5f5acc9600c183caf4e57cb0fc4ca6fe2bbc2877214`。
- Python 文件保留历史 CRLF 字节，避免跨平台 checkout 改变已记录的源码哈希。
- 在独立发布工作目录运行 `python -m pytest -q`：**19 passed**，耗时 53.45 秒。有一条第三方 anyio pytest 插件弃用提示。
- 此次发布不重新训练、不请求 LLM、不重新评价已见测试集。
- `.env`、虚拟环境、缓存、训练模型及序列化输入不纳入提交；发布前检查已知本机密钥及常见 GitHub token / private-key 模式。

上传的实验记录位于 `artifacts/hybrid-v1/`，是经过选择的审计记录；不能直接替代本机包含模型与 runtime 的完整运行目录。
每个最终模型的原始大小与 SHA-256 保存在 `artifacts/hybrid-v1/manifest.json`。原始完整运行目录和后续 research 工作仍留在原工作区。

课程数据是原仓库已有的版本，本次未修改。README 中给出安装、配置密钥、重新运行和独立测试命令。

# 模型资格与费用依据

只允许 Qwen/DeepSeek，发布日期不晚于 2026-10-21。测试优先强模型。
学校模型与后端对应表：https://docs.hpc.hkust-gz.edu.cn/docs/aigc/api-model-list/

## 当前主实验模型

调用参数 `DeepSeek-V4-Pro`，学校表格对应后端 DeepSeek-V4-Pro。
官方当前 API 文档将该型号对应到 `DeepSeek-V4-Pro-0813`；官方正式发布日为 2026-08-13。
服务端响应使用未带日期的服务名，快照映射依据文档，不能将其表述为服务端返回了固定快照 ID。

发布及原始价格图：
- https://api-docs.deepseek.com/zh-cn/news/news260813/
- https://api-docs.deepseek.com/zh-cn/img/v4_260813_price_cn.png
- 本地证据：`docs/evidence/deepseek-20260813-pricing.png`

已人工查看官方价格图：2026-08-17 起生效，V4 Pro 闲时输入（缓存未命中）4.5 元/百万 token，输出 13.5 元/百万 token。
当前官方表仍列出相同的 Pro 价格：https://api-docs.deepseek.com/zh-cn/quick_start/pricing/
这是有日期的官方历史依据；正式交付时仍应核对课程指定日期前是否另有调价通知。
按用户要求统一采用官方闲时价，不使用学校优惠价 2.25/6.75，也不使用缓存折扣、免费额度或促销。
如果课程另有峰谷核算解释，以正式解释为准；日志保留单价和 price_basis 便于重新核算。

DeepSeek-V4.1-Flash-1017 在截止日期前发布，可作为强模型与速度对照。
已查看官方 2026-09-10 新闻中的价格图（本地 `docs/evidence/deepseek-20260910-pricing.jpeg`）：
闲时输入1元/百万 token、输出4元/百万 token，2026-09-10 12:00 起生效，与当前表一致。
来源 https://api-docs.deepseek.com/zh-cn/news/news260910/ 。因此配置已允许使用该模型。
Qwen 示例不自动作为模型选择；未核实的型号和价格不填写为可正式计费配置。

## 用量与失败请求

实际输入取 `usage.prompt_tokens`，实际输出取 `usage.completion_tokens`；后者已包含 reasoning_tokens，不重复加一次。
保存全部 usage 子字段以便检查。所有输入 token 按缓存未命中价格计。
预留基于 UTF-8 请求字节数和输出上限的保守费用；用量完整时以实际 token 结算。
无可信 usage 时无法声称知道实际费用：停止本次搜索，保留预留上界和未核实状态，不将上界冒充精确 token 消耗。
初始连接探测用量单独保存在 `runs/probes/connectivity/record.json`，不混入课程性能实验。

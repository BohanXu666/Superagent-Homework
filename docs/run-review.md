# 实验与日志索引

所有费用使用已核实的官方闲时、缓存未命中价格；未返回用量的请求不伪造实际费用。

下表含开发失败和离线控制，不能将全部标为自主成功。不同版本和模式的结果属于探索轨迹；只有 paired-plan 组是同配置策略对照。

| 运行 | 模型/模式 | 完整自主运行 | 验证准确率 | 有效 LLM 候选/调用 | 已知费用(元) | 未核实请求 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| breadth-numeric_binary-evidence-42 | DeepSeek-V4.1-Flash/portfolio | True | 98.25% | 3/3 | 0.008832 | 0 |
| breadth-small_multiclass-evidence-42 | DeepSeek-V4.1-Flash/portfolio | True | 100.00% | 3/3 | 0.013484 | 0 |
| final-coupon-hybrid | DeepSeek-V4.1-Flash/hybrid | True | 75.37% | 3/5 | 0.117595 | 0 |
| final-headlines-hybrid | DeepSeek-V4.1-Flash/hybrid | True | 69.15% | 4/5 | 0.109828 | 0 |
| offline-digits_image-evidence-42 | DeepSeek-V4-Pro/code | False | 97.50% | 3/0 | 0.000000 | 0 |
| offline-mixed_missing-evidence-42 | DeepSeek-V4-Pro/code | False | 71.11% | 3/0 | 0.000000 | 0 |
| offline-numeric_binary-evidence-42 | DeepSeek-V4-Pro/code | False | 98.25% | 3/0 | 0.000000 | 0 |
| offline-synthetic_text-evidence-42 | DeepSeek-V4-Pro/code | False | 100.00% | 3/0 | 0.000000 | 0 |
| paired-mixed_missing-aide-42 | DeepSeek-V4-Pro/code | False | — | 0/0 | 0.000000 | 1 |
| paired-plan-digits_image-aide-42 | DeepSeek-V4.1-Flash/portfolio | True | 97.50% | 4/4 | 0.010003 | 0 |
| paired-plan-digits_image-evidence-42 | DeepSeek-V4.1-Flash/portfolio | True | 97.50% | 3/4 | 0.014434 | 0 |
| paired-plan-mixed_missing-aide-42 | DeepSeek-V4.1-Flash/portfolio | True | 75.00% | 4/4 | 0.010933 | 0 |
| paired-plan-mixed_missing-evidence-42 | DeepSeek-V4.1-Flash/portfolio | True | 75.00% | 4/4 | 0.015756 | 0 |
| paired-plan-real_text-aide-42 | DeepSeek-V4.1-Flash/portfolio | True | 91.39% | 4/4 | 0.010397 | 0 |
| paired-plan-real_text-evidence-42 | DeepSeek-V4.1-Flash/portfolio | True | 91.39% | 3/4 | 0.019875 | 0 |
| v1-numeric-evidence | DeepSeek-V4-Pro/code | False | 97.37% | 0/1 | 0.000000 | 1 |
| v1-text-evidence | DeepSeek-V4-Pro/code | False | 100.00% | 0/1 | 0.000000 | 1 |
| v2-mixed-evidence | DeepSeek-V4-Pro/code | False | 62.78% | 0/4 | 0.479889 | 0 |
| v2-realtext-evidence | DeepSeek-V4-Pro/code | False | 91.22% | 0/4 | 0.472914 | 0 |
| v3-digits-portfolio | DeepSeek-V4.1-Flash/portfolio | True | 97.50% | 3/3 | 0.009033 | 0 |
| v3-mixed-code-flash | DeepSeek-V4.1-Flash/code | False | 62.78% | 0/4 | 0.136874 | 0 |
| v3-mixed-portfolio | DeepSeek-V4-Pro/portfolio | True | 72.22% | 1/3 | 0.145170 | 0 |
| v3-realtext-code-flash | DeepSeek-V4.1-Flash/code | True | 92.06% | 1/4 | 0.109738 | 0 |
| v4-realtext-portfolio-flash | DeepSeek-V4.1-Flash/portfolio | True | 91.39% | 3/3 | 0.010337 | 0 |

已知实验费用：1.695092 元；已知独立探测费用：0.205673 元。
未核实请求数：3；对应保守预留合计：0.425097 元。预留不等于实际账单。

完整结构化证据见 `run-evidence.json`；原始日志、请求响应、代码与模型均在本机 `runs/experiments/`。

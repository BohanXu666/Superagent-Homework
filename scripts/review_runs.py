"""Produce a concise evidence index; never open task test files."""
from collections import defaultdict
import json
from pathlib import Path

from superagent.util import dump


ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    rows = []
    call_totals = defaultdict(float)
    for folder in sorted((ROOT / "runs/experiments").iterdir()):
        if not folder.is_dir() or not (folder / "provenance.json").exists():
            continue
        provenance = read(folder / "provenance.json")
        summary = read(folder / "summary.json") if (folder / "summary.json").exists() else {"status": "running"}
        journal = read(folder / "journal.json") if (folder / "journal.json").exists() else []
        call_path = folder / "logs/model_calls.jsonl"
        calls = [json.loads(l) for l in call_path.read_text(encoding="utf-8").splitlines() if l.strip()] if call_path.exists() else []
        cost = sum(c.get("cost_rmb") or 0 for c in calls)
        unknown = sum(c.get("cost_rmb") is None for c in calls)
        reserve_unknown = sum(c.get("conservative_charge_rmb", 0) for c in calls if c.get("cost_rmb") is None)
        if (folder / "interruption.json").exists():
            interrupted = read(folder / "interruption.json")["pending_calls"]
            unknown += len(interrupted)
            reserve_unknown += sum(c["reserved_upper_rmb"] for c in interrupted)
        valid_llm = sum(n["status"] == "success" and n["action"] != "fallback" for n in journal)
        autonomous = summary.get("backend") == "live_llm" and valid_llm > 0 and unknown == 0 and summary.get("status") == "success"
        cfg = provenance["config"]
        row = {"run": folder.name, "status": summary.get("status"), "autonomous_complete": autonomous,
               "model": cfg["model"], "mode": cfg.get("proposal_mode", "code"), "strategy": cfg["strategy"],
               "source_hash": provenance["source_hash"], "training_hash": provenance["training_hash"],
               "validation_accuracy": summary.get("validation_score"), "valid_llm_candidates": valid_llm,
               "calls": len(calls), "known_cost_rmb": cost, "unknown_usage_calls": unknown,
               "unknown_reserved_rmb": reserve_unknown,
               "reasoning_tokens": sum((c.get("usage") or {}).get("completion_tokens_details", {}).get("reasoning_tokens", 0) for c in calls),
               "completion_tokens": sum(c.get("output_tokens") or 0 for c in calls),
               "errors": [{"id": n["id"], "error": n.get("error", "")[:400]} for n in journal if n["status"] != "success"]}
        if (folder / "test_evaluation.json").exists():
            row["final_test"] = read(folder / "test_evaluation.json")
        rows.append(row)
        call_totals["known_experiment_cost_rmb"] += cost
        call_totals["unknown_usage_calls"] += unknown
        call_totals["unknown_reserved_rmb"] += reserve_unknown
    # Probes are accounted separately to avoid mixing connectivity tests with task performance.
    probes = []
    for ledger in (ROOT / "runs/probes").glob("**/model_calls.jsonl"):
        calls = [json.loads(l) for l in ledger.read_text(encoding="utf-8").splitlines() if l.strip()]
        probes.append({"name": str(ledger.parent.parent.relative_to(ROOT)), "known_cost_rmb": sum(c.get("cost_rmb") or 0 for c in calls)})
    for name, in_price, out_price in [("full-request", 4.5, 13.5), ("flash", 1, 4)]:
        p = ROOT / "runs/probes" / name / "response.json"
        if p.exists():
            usage = read(p).get("usage") or {}
            probes.append({"name": name, "known_cost_rmb": (usage.get("prompt_tokens", 0)*in_price + usage.get("completion_tokens", 0)*out_price)/1e6})
    p = ROOT / "runs/probes/streaming/chunks.json"
    if p.exists():
        usage = next((d["usage"] for d in reversed(read(p)) if d.get("usage")), {})
        probes.append({"name": "streaming", "known_cost_rmb": (usage.get("prompt_tokens", 0)*4.5 + usage.get("completion_tokens", 0)*13.5)/1e6})
    probes.append({"name": "initial_connectivity", "known_cost_rmb": .000747})
    call_totals["known_probe_cost_rmb"] = sum(p["known_cost_rmb"] for p in probes)
    result = {"scope": "All development runs, including failures; validated task test metrics shown only if separately frozen/evaluated", "totals": dict(call_totals), "probes": probes, "runs": rows}
    dump(ROOT / "docs/run-evidence.json", result)
    lines = ["# 实验与日志索引", "", "所有费用使用已核实的官方闲时、缓存未命中价格；未返回用量的请求不伪造实际费用。", "",
             "下表含开发失败和离线控制，不能将全部标为自主成功。不同版本和模式的结果属于探索轨迹；只有 paired-plan 组是同配置策略对照。", "",
             "| 运行 | 模型/模式 | 完整自主运行 | 验证准确率 | 有效 LLM 候选/调用 | 已知费用(元) | 未核实请求 |", "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for r in rows:
        score = "—" if r["validation_accuracy"] is None else f'{100*r["validation_accuracy"]:.2f}%'
        lines.append(f'| {r["run"]} | {r["model"]}/{r["mode"]} | {r["autonomous_complete"]} | {score} | {r["valid_llm_candidates"]}/{r["calls"]} | {r["known_cost_rmb"]:.6f} | {r["unknown_usage_calls"]} |')
    lines += ["", f'已知实验费用：{call_totals["known_experiment_cost_rmb"]:.6f} 元；已知独立探测费用：{call_totals["known_probe_cost_rmb"]:.6f} 元。',
              f'未核实请求数：{int(call_totals["unknown_usage_calls"])}；对应保守预留合计：{call_totals["unknown_reserved_rmb"]:.6f} 元。预留不等于实际账单。', "",
              "完整结构化证据见 `run-evidence.json`；原始日志、请求响应、代码与模型均在本机 `runs/experiments/`。"]
    (ROOT / "docs/run-review.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"runs": len(rows), **dict(call_totals)}, indent=2))


if __name__ == "__main__":
    main()

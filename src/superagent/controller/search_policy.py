"""AIDE-style control, with bounded repairs and optional diverse-parent exploration."""
import random


def choose(journal, config, step):
    nodes = [n for n in journal.nodes if n["action"] != "fallback"]
    children = {n.get("parent") for n in nodes}
    repairable = [n for n in nodes if n["status"] == "error" and n["id"] not in children
                  and n.get("debug_depth", 0) < config["max_debug_depth"] and n.get("repairable", False)]
    if repairable:
        return "debug", repairable[-1]
    if sum(n["action"] == "draft" for n in nodes) < config["initial_drafts"]:
        return "draft", None
    good = journal.rank()
    if not good:
        return "draft", None
    if config.get("strategy") == "evidence" and step % 3 == 0:
        # Deterministic diversity: try another successful family when available.
        best_family = good[0]["family"]
        alternative = next((n for n in good[1:] if n["family"] != best_family), None)
        if alternative:
            return "improve", alternative
    return "improve", good[0]


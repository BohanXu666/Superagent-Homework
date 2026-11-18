"""Durable candidate records and bounded, empirical context."""
from pathlib import Path
from superagent.util import dump


class Journal:
    def __init__(self, root, direction):
        self.root, self.direction = Path(root), direction
        self.nodes = []

    def rank(self, nodes=None):
        good = [n for n in (self.nodes if nodes is None else nodes) if n["status"] == "success"]
        return sorted(good, key=lambda n: n["score"], reverse=self.direction == "maximize")

    def append(self, node):
        self.nodes.append(node)
        dump(self.root / "journal.json", self.nodes)

    def memory(self, evidence=True):
        chosen = {n["id"]: n for n in self.rank()[:3] + self.nodes[-5:]}
        records = []
        for node in chosen.values():
            item = {k: node[k] for k in ["id", "parent", "action", "family", "hypothesis", "status", "score", "runtime_seconds", "error"] if k in node}
            if evidence and "diagnostics" in node:
                diagnostic = node["diagnostics"]
                per_class = [(k, v) for k, v in diagnostic["per_class"].items() if isinstance(v, dict) and k not in {"macro avg", "weighted avg"}]
                item["feedback"] = {"errors": diagnostic["error_count"], "slices": diagnostic["slices"],
                                    "lowest_class_recall": sorted(per_class, key=lambda kv: kv[1]["recall"])[:3]}
            if "parameters" in node:
                item["parameters"] = node["parameters"]
            records.append(item)
        return records


"""Ground repair feedback in installed library signatures, without asking another LLM."""
import ast
import importlib
import inspect
import re


def api_hint(code, error):
    match = re.search(r"([A-Za-z_][A-Za-z_0-9]*)\.__init__\(\) got an unexpected keyword argument", error)
    if not match:
        return None
    name = match.group(1)
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] in {"sklearn", "numpy", "pandas", "scipy"}:
            for alias in node.names:
                if alias.name == name:
                    try:
                        target = getattr(importlib.import_module(node.module), alias.name)
                        return {"callable": f"{node.module}.{name}", "installed_signature": str(inspect.signature(target))[:2000],
                                "instruction": "Use this installed signature; preserve the original modeling hypothesis while fixing the API."}
                    except (ImportError, AttributeError, ValueError, TypeError):
                        return None
    return None

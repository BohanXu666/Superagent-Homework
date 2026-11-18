"""Build the single-round planning request and validate its JSON proposal."""
import json
from dataclasses import asdict
from typing import Any

from superagent.contracts import ExperimentProposal, LLMContext


SYSTEM_PROMPT = """You are the experiment proposer for a general classification SuperAgent.
Use the task description and supplied train/validation summary to propose one experiment.
Do not use task IDs or dataset names to choose a hand-written task-specific solution.
Do not request, infer, or use data outside the supplied development inputs. No test split is provided.
Return exactly one JSON object with exactly these fields: action, parent_candidate_id,
hypothesis, change_summary, code. Do not use Markdown fences or add commentary.
The code must define fit_predict(train_features, train_labels, predict_features, task_spec)
and return superagent.contracts.PredictionOutput with labels and, when required by the metric,
probabilities. Match probability columns to task.class_labels order.
Use only the base Python packages or optional packages listed in workspace_contract.python_dependencies.
If an allowlisted package is missing, the controller installs its pinned version and retries this candidate once.
Do not install packages, start subprocesses, or access the network from candidate code.
For image tasks, path-based inputs use the image-path column named in the data summary; load
them with Pillow inside the candidate process. Array-based inputs are NumPy arrays. Image pixels
and local paths are not included in the model context.
The workspace_contract.requested_action field is authoritative: draft must create a distinct
baseline without a parent; debug must repair the supplied failed parent; improve must make one
testable improvement to the supplied successful parent.
If a selected parent is supplied, use action debug for an execution failure or improve for a
successful parent, and set parent_candidate_id to that parent's ID. Without a parent, use draft
and set parent_candidate_id to null. Do not report metrics, token counts, or costs."""


def build_request(context: LLMContext) -> dict[str, str]:
    payload = json.dumps(asdict(context), ensure_ascii=False, indent=2, default=str)
    action = context.workspace_contract.get("requested_action", "draft")
    action_instruction = {
        "draft": "Produce a materially different baseline strategy from earlier drafts where possible.",
        "debug": "Preserve the parent approach and address the recorded execution failure.",
        "improve": "Preserve the parent approach and make one focused improvement justified by validation history.",
    }.get(action, "Follow the requested action.")
    return {"system": f"{SYSTEM_PROMPT}\n\nCurrent action: {action}. {action_instruction}", "user": payload}


def parse_proposal(content: str) -> ExperimentProposal:
    decoder = json.JSONDecoder()
    proposals: list[ExperimentProposal] = []
    errors: list[ValueError] = []
    start = 0
    while start < len(content):
        if content[start] != "{":
            start += 1
            continue
        try:
            raw, end = decoder.raw_decode(content, start)
        except json.JSONDecodeError:
            start += 1
            continue
        try:
            proposals.append(_validate_proposal(raw))
        except ValueError as exc:
            errors.append(exc)
        start = end
    if proposals:
        return proposals[-1]
    if errors:
        raise errors[-1]
    raise ValueError("Model response did not contain a valid JSON proposal.")


def _validate_proposal(raw: Any) -> ExperimentProposal:
    fields = {"action", "parent_candidate_id", "hypothesis", "change_summary", "code"}
    if not isinstance(raw, dict) or set(raw) != fields:
        raise ValueError("Proposal must be a JSON object with exactly the five contract fields.")
    if raw["action"] not in {"draft", "debug", "improve"}:
        raise ValueError("Proposal action must be draft, debug, or improve.")
    parent = raw["parent_candidate_id"]
    if parent is not None and (not isinstance(parent, str) or not parent.strip()):
        raise ValueError("parent_candidate_id must be a non-empty string or null.")
    for key in ("hypothesis", "change_summary", "code"):
        if not isinstance(raw[key], str) or not raw[key].strip():
            raise ValueError(f"Proposal field {key!r} must be a non-empty string.")
    try:
        compile(raw["code"], "solution.py", "exec")
    except SyntaxError as exc:
        raise ValueError(f"Candidate code has a syntax error: {exc.msg}.") from exc
    return ExperimentProposal(**raw)


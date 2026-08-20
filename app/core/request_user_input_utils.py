from __future__ import annotations

from typing import Any


def normalize_request_user_input_questions(tool_input: dict[str, Any]) -> list[dict[str, Any]]:
    questions = tool_input.get("questions")
    if not isinstance(questions, list) or not questions:
        raise ValueError("request_user_input requires a non-empty questions array")
    if len(questions) > 3:
        raise ValueError("request_user_input allows at most 3 questions")

    normalized: list[dict[str, Any]] = []
    for idx, q in enumerate(questions):
        if not isinstance(q, dict):
            raise ValueError(f"question at index {idx} must be an object")
        qid = str(q.get("id", "")).strip()
        header = str(q.get("header", "")).strip()
        question = str(q.get("question", "")).strip()
        options = q.get("options")
        if not qid or not header or not question:
            raise ValueError(f"question at index {idx} is missing id/header/question")
        if not isinstance(options, list) or len(options) < 2:
            raise ValueError(f"question {qid} requires at least 2 options")
        norm_options: list[dict[str, str]] = []
        for opt_idx, opt in enumerate(options):
            if not isinstance(opt, dict):
                raise ValueError(f"question {qid} option {opt_idx} must be an object")
            label = str(opt.get("label", "")).strip()
            description = str(opt.get("description", "")).strip()
            if not label or not description:
                raise ValueError(f"question {qid} option {opt_idx} missing label/description")
            norm_options.append({"label": label, "description": description})
        normalized.append(
            {
                "id": qid,
                "header": header[:12],
                "question": question,
                "options": norm_options,
            }
        )
    return normalized

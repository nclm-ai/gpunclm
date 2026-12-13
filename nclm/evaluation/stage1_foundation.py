"""Independent skill-level evaluation for NCLM Stage 1.

Each task is scored by comparing the unified model's conditional log
probability for short candidate continuations. This is a diagnostic multiple-
choice probe, not a calibrated confidence score or proof of human-like
understanding.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import torch

from nclm.curriculum.stage1_foundation import build_stage1_evaluation_tasks
from nclm.neural.tokenizer import ByteTokenizer
from nclm.neural.transformer import NCLMUnifiedTransformer


ACCEPTANCE_TARGETS = {
    "uppercase_alphabet": 0.98,
    "lowercase_and_case": 0.98,
    "letter_recognition": 0.98,
    "digits_and_numbers": 0.98,
    "math_and_common_symbols": 0.95,
    "punctuation": 0.95,
    "special_characters": 0.95,
    "character_variations_unicode": 0.90,
    "sequences_and_patterns": 0.95,
    "mixed_character_understanding": 0.95,
}


@torch.no_grad()
def _score_options(
    model: NCLMUnifiedTransformer,
    prompt: str,
    options: tuple[str, ...],
    tokenizer: ByteTokenizer,
) -> dict[str, float]:
    device = next(model.parameters()).device
    prompt_ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
    option_ids = [tokenizer.encode(option, add_bos=False, add_eos=False) for option in options]
    if any(not item for item in option_ids):
        raise ValueError("Stage 1 evaluation options must not be empty")
    longest = max(len(item) for item in option_ids)
    if longest >= model.config.context_length:
        raise ValueError("Stage 1 evaluation option is too long for the model context")
    prompt_limit = model.config.context_length - longest + 1
    if len(prompt_ids) > prompt_limit:
        # Preserve BOS and the most recent prompt bytes.
        tail_count = max(0, prompt_limit - 1)
        prompt_ids = [tokenizer.bos_token_id] + (prompt_ids[1:][-tail_count:] if tail_count else [])

    rows = [prompt_ids + candidate[:-1] for candidate in option_ids]
    width = max(len(row) for row in rows)
    input_ids = torch.full(
        (len(rows), width), tokenizer.pad_token_id, dtype=torch.long, device=device
    )
    attention_mask = torch.zeros((len(rows), width), dtype=torch.bool, device=device)
    for index, row in enumerate(rows):
        input_ids[index, :len(row)] = torch.tensor(row, dtype=torch.long, device=device)
        attention_mask[index, :len(row)] = True

    logits = model(input_ids, attention_mask=attention_mask).float()
    log_probs = torch.log_softmax(logits, dim=-1)
    result: dict[str, float] = {}
    for index, (option, candidate) in enumerate(zip(options, option_ids)):
        first_prediction_position = len(prompt_ids) - 1
        positions = torch.arange(
            first_prediction_position,
            first_prediction_position + len(candidate),
            device=device,
        )
        target_ids = torch.tensor(candidate, dtype=torch.long, device=device)
        token_log_probs = log_probs[index, positions, target_ids]
        # Mean byte log probability avoids automatically favoring shorter options.
        result[option] = float(token_log_probs.mean().item())
    return result


@torch.no_grad()
def _score_single_byte_tasks(
    model: NCLMUnifiedTransformer,
    tasks: tuple[Any, ...],
    tokenizer: ByteTokenizer,
    *,
    batch_size: int = 24,
) -> dict[str, dict[str, float]]:
    """Score one-byte choices from batched prompt logits, avoiding duplicate forwards."""
    device = next(model.parameters()).device
    results: dict[str, dict[str, float]] = {}
    for offset in range(0, len(tasks), batch_size):
        batch = tasks[offset:offset + batch_size]
        prompt_rows: list[list[int]] = []
        for task in batch:
            prompt_ids = tokenizer.encode(task.prompt, add_bos=True, add_eos=False)
            if len(prompt_ids) > model.config.context_length:
                keep = model.config.context_length - 1
                prompt_ids = [tokenizer.bos_token_id] + (prompt_ids[1:][-keep:] if keep else [])
            prompt_rows.append(prompt_ids)

        width = max(len(row) for row in prompt_rows)
        input_ids = torch.full(
            (len(batch), width), tokenizer.pad_token_id, dtype=torch.long, device=device
        )
        attention_mask = torch.zeros((len(batch), width), dtype=torch.bool, device=device)
        lengths: list[int] = []
        for index, row in enumerate(prompt_rows):
            lengths.append(len(row))
            input_ids[index, :len(row)] = torch.tensor(row, dtype=torch.long, device=device)
            attention_mask[index, :len(row)] = True

        logits = model(input_ids, attention_mask=attention_mask).float()
        row_indices = torch.arange(len(batch), device=device)
        last_indices = torch.tensor(lengths, dtype=torch.long, device=device) - 1
        next_log_probs = torch.log_softmax(logits[row_indices, last_indices], dim=-1)
        for index, task in enumerate(batch):
            results[task.task_id] = {
                option: float(next_log_probs[index, tokenizer.encode(option, add_bos=False, add_eos=False)[0]].item())
                for option in task.options
            }
    return results


def evaluate_stage1_skills(
    model: NCLMUnifiedTransformer,
    *,
    split: str = "test",
) -> dict[str, Any]:
    """Evaluate held-out Stage 1 tasks with per-unit accuracy and details."""
    tasks = build_stage1_evaluation_tasks(split)
    if not tasks:
        raise ValueError("Stage 1 evaluation produced no tasks")
    tokenizer = ByteTokenizer()
    if model.config.vocab_size != tokenizer.vocab_size:
        raise ValueError("Model vocabulary is incompatible with the UTF-8 byte tokenizer")

    single_byte_tasks = tuple(
        task for task in tasks
        if all(len(tokenizer.encode(option, add_bos=False, add_eos=False)) == 1 for option in task.options)
    )
    multi_byte_tasks = tuple(task for task in tasks if task not in single_byte_tasks)

    was_training = model.training
    model.eval()
    unit_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    task_rows: list[dict[str, Any]] = []
    try:
        scores_by_id = _score_single_byte_tasks(model, single_byte_tasks, tokenizer)
        for task in multi_byte_tasks:
            scores_by_id[task.task_id] = _score_options(model, task.prompt, task.options, tokenizer)
        for task in tasks:
            scores = scores_by_id[task.task_id]
            predicted = max(task.options, key=lambda option: scores[option])
            correct = predicted == task.answer
            row = {
                "task_id": task.task_id,
                "unit_id": task.unit_id,
                "prompt": task.prompt,
                "expected": task.answer,
                "predicted": predicted,
                "correct": correct,
                "candidate_scores": scores,
            }
            unit_rows[task.unit_id].append(row)
            task_rows.append(row)
    finally:
        model.train(was_training)

    per_unit: dict[str, dict[str, float | int]] = {}
    for unit_id, rows in sorted(unit_rows.items()):
        correct_count = sum(bool(row["correct"]) for row in rows)
        accuracy = correct_count / len(rows)
        target = ACCEPTANCE_TARGETS[unit_id]
        per_unit[unit_id] = {
            "task_count": len(rows),
            "correct": correct_count,
            "accuracy": accuracy,
            "acceptance_target": target,
            "passed_target": accuracy >= target,
        }
    correct_total = sum(bool(row["correct"]) for row in task_rows)
    all_units_passed = all(bool(row["passed_target"]) for row in per_unit.values())
    return {
        "status": "evaluated",
        "evaluation_type": "candidate_log_probability_skill_probe",
        "split": split,
        "task_count": len(task_rows),
        "correct": correct_total,
        "accuracy": correct_total / len(task_rows),
        "completion_status": "passed_all_unit_targets" if all_units_passed else "not_yet_passed",
        "all_unit_targets_met": all_units_passed,
        "per_unit": per_unit,
        "tasks": task_rows,
        "interpretation": (
            "Accuracy is the fraction of candidate sets where the expected short continuation "
            "received the highest mean byte log probability. Scores are not calibrated probabilities. "
            "This text-only probe does not evaluate pixel-level glyph recognition."
        ),
    }


__all__ = ["evaluate_stage1_skills"]

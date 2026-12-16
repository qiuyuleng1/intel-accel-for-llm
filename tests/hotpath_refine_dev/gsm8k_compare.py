import glob
import json
import os
import re
import statistics
import sys
from dataclasses import dataclass


@dataclass
class QuestionResult:
    index: int
    correct: bool
    text: str
    prompt_tokens: int
    loaded_tokens: int
    has_garble: bool


def read_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path) as handle:
        for line in handle:
            rows.append(json.loads(line))
    return rows


def only_file(pattern: str) -> str:
    matches = glob.glob(pattern)
    if len(matches) != 1:
        raise RuntimeError(f"expected one file for {pattern}, found {matches}")
    return matches[0]


def has_garbled_chars(text: str) -> bool:
    if "\ufffd" in text:
        return True
    for ch in text:
        code = ord(ch)
        if code < 32 and ch not in ("\n", "\r", "\t"):
            return True
    return False


def loaded_tokens_by_request(connector_log: str) -> dict[str, int]:
    loaded = {}
    with open(connector_log) as handle:
        for line in handle:
            match = re.search(r"req-(\S+), externally-cached tokens: (\d+)", line)
            if match is not None:
                loaded[match.group(1)] = int(match.group(2))
    return loaded


def read_pass(pass_dir: str) -> dict[int, QuestionResult]:
    reviews = read_jsonl(only_file(os.path.join(pass_dir, "*", "reviews", "*", "gsm8k_main.jsonl")))
    predictions = read_jsonl(
        only_file(os.path.join(pass_dir, "*", "predictions", "*", "gsm8k_main.jsonl"))
    )
    loaded = loaded_tokens_by_request(os.path.join(pass_dir, "connector_log.txt"))

    output_by_index = {}
    for prediction in predictions:
        output_by_index[int(prediction["index"])] = prediction["model_output"]

    questions = {}
    for review in reviews:
        index = int(review["index"])
        output = output_by_index[index]
        loaded_tokens = -1
        for request_id, tokens in loaded.items():
            if request_id.startswith(output["id"]):
                loaded_tokens = tokens
        text = output["choices"][0]["message"]["content"] or ""
        questions[index] = QuestionResult(
            index=index,
            correct=review["sample_score"]["score"]["value"]["acc"] == 1.0,
            text=text,
            prompt_tokens=output["usage"]["input_tokens"],
            loaded_tokens=loaded_tokens,
            has_garble=has_garbled_chars(text),
        )
    return questions


def describe_loading(questions: dict[int, QuestionResult], block_size: int) -> dict:
    counts = {"whole_prompt": 0, "partial": 0, "none": 0, "no_log_line": 0}
    loaded_values = []
    for question in questions.values():
        whole = (question.prompt_tokens - 1) // block_size * block_size
        if question.loaded_tokens < 0:
            counts["no_log_line"] += 1
            continue
        loaded_values.append(question.loaded_tokens)
        if question.loaded_tokens == 0:
            counts["none"] += 1
        elif question.loaded_tokens == whole:
            counts["whole_prompt"] += 1
        else:
            counts["partial"] += 1
    summary = {"loaded_breakdown": counts}
    if loaded_values:
        summary["loaded_tokens_min_mean_median_max"] = [
            min(loaded_values),
            round(statistics.mean(loaded_values), 1),
            statistics.median(loaded_values),
            max(loaded_values),
        ]
    return summary


def main() -> int:
    model_dir = sys.argv[1]
    block_size = int(sys.argv[2])
    first = read_pass(os.path.join(model_dir, "pass1"))
    second = read_pass(os.path.join(model_dir, "pass2"))
    if sorted(first) != sorted(second):
        raise RuntimeError("the two passes answered different questions")

    correct_to_wrong = []
    wrong_to_correct = []
    identical_outputs = 0
    for index in sorted(first):
        if first[index].correct and not second[index].correct:
            correct_to_wrong.append(index)
        if not first[index].correct and second[index].correct:
            wrong_to_correct.append(index)
        if first[index].text.encode() == second[index].text.encode():
            identical_outputs += 1

    prompt_tokens = []
    for question in first.values():
        prompt_tokens.append(question.prompt_tokens)
    summary = {
        "questions": len(first),
        "prompt_tokens_min_mean_median_max": [
            min(prompt_tokens),
            round(statistics.mean(prompt_tokens), 1),
            statistics.median(prompt_tokens),
            max(prompt_tokens),
        ],
        "block_size": block_size,
    }
    for name, questions in (("pass1", first), ("pass2", second)):
        correct = 0
        thinking_outputs = 0
        garbled_outputs = 0
        for question in questions.values():
            if question.correct:
                correct += 1
            if "</think>" in question.text:
                thinking_outputs += 1
            if question.has_garble:
                garbled_outputs += 1
        summary[name] = {
            "accuracy": correct / len(questions),
            "correct": correct,
            "garbled_outputs": garbled_outputs,
            "thinking_outputs": thinking_outputs,
            **describe_loading(questions, block_size),
        }
    summary["correct_in_pass1_wrong_in_pass2"] = correct_to_wrong
    summary["wrong_in_pass1_correct_in_pass2"] = wrong_to_correct
    summary["byte_identical_outputs"] = identical_outputs

    out_path = os.path.join(model_dir, "summary.json")
    with open(out_path, "w") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

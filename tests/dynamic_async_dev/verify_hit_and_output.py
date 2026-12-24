#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
import os
import re
import sys
import time
import urllib.request


def build_long_prompt(repeat_blocks: int) -> str:
    paragraph = (
        "Project Orion quarterly architecture review note: "
        "The telemetry gateway runs on port 9443, the primary storage cluster "
        "is codenamed Nebula-7, and the failover region is Zurich-West. "
        "Each shard processes batches in deterministic order and reports "
        "checksums every sixty seconds to the coordinator node. "
    )
    sections = []
    for index in range(repeat_blocks):
        sections.append(f"[Section {index:03d}] {paragraph}")
    sections.append(
        "\nQuestion: Based on the architecture review notes above, state the "
        "telemetry gateway port, the primary storage cluster codename, and "
        "the failover region in one concise sentence.\nAnswer:"
    )
    return "\n".join(sections)


def send_completion(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    seed: int,
) -> dict:
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": seed,
    }
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url}/v1/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    start_time = time.perf_counter()
    with urllib.request.urlopen(request, timeout=300) as response:
        body = json.loads(response.read().decode("utf-8"))
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    text = body["choices"][0]["text"]
    usage = body.get("usage", {})
    return {
        "elapsed_ms": round(elapsed_ms, 2),
        "text": text,
        "usage": usage,
        "request_id": body.get("id", ""),
    }


def find_garbled_chars(text: str) -> list[str]:
    bad = []
    for ch in text:
        code = ord(ch)
        if ch == "\ufffd":
            bad.append("U+FFFD")
        elif code < 32 and ch not in ("\n", "\r", "\t"):
            bad.append(f"U+{code:04X}")
    return bad


def parse_external_hits(serve_log: str, byte_offset: int) -> list[tuple[str, int]]:
    with open(serve_log, "rb") as log_file:
        log_file.seek(byte_offset)
        raw = log_file.read()
    text = raw.decode("utf-8", errors="replace").replace("\r", "\n")
    pattern = re.compile(
        r"get_num_new_matched_tokens, req-([^,]+), externally-cached tokens: (\d+)"
    )
    hits = []
    for match in pattern.finditer(text):
        hits.append((match.group(1), int(match.group(2))))
    return hits


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--serve-log", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--repeat-blocks", type=int, default=80)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.repeat_blocks < 20:
        raise ValueError(f"repeat_blocks must be >= 20, got {args.repeat_blocks}")

    base_url = f"http://127.0.0.1:{args.port}"
    prompt = build_long_prompt(args.repeat_blocks)

    cold_offset = os.path.getsize(args.serve_log)
    cold = send_completion(base_url, args.model, prompt, args.max_tokens, args.seed)
    time.sleep(3.0)
    warm_offset = os.path.getsize(args.serve_log)
    warm = send_completion(base_url, args.model, prompt, args.max_tokens, args.seed)

    cold_hits = parse_external_hits(args.serve_log, cold_offset)
    warm_hits = parse_external_hits(args.serve_log, warm_offset)
    max_warm_external_tokens = 0
    for _, tokens in warm_hits:
        if tokens > max_warm_external_tokens:
            max_warm_external_tokens = tokens

    cold_garbled = find_garbled_chars(cold["text"])
    warm_garbled = find_garbled_chars(warm["text"])

    expected_facts = ("9443", "Nebula-7", "Zurich-West")
    cold_missing_facts = []
    warm_missing_facts = []
    for fact in expected_facts:
        if fact not in cold["text"]:
            cold_missing_facts.append(fact)
        if fact not in warm["text"]:
            warm_missing_facts.append(fact)

    prompt_tokens = warm["usage"].get("prompt_tokens", 0)
    report = {
        "prompt_tokens": prompt_tokens,
        "cold": cold,
        "warm": warm,
        "cold_hits": cold_hits,
        "warm_hits": warm_hits,
        "max_warm_external_tokens": max_warm_external_tokens,
        "cold_garbled": cold_garbled,
        "warm_garbled": warm_garbled,
        "cold_missing_facts": cold_missing_facts,
        "warm_missing_facts": warm_missing_facts,
        "exact_match": cold["text"] == warm["text"],
    }
    with open(args.output_json, "w", encoding="utf-8") as out_file:
        json.dump(report, out_file, indent=2, ensure_ascii=False)

    errors = []
    if prompt_tokens < 2048:
        errors.append(f"prompt_tokens too short: {prompt_tokens}")
    if max_warm_external_tokens <= 0:
        errors.append(
            f"warm request did not hit external KV cache: warm_hits={warm_hits}"
        )
    if cold_garbled or warm_garbled:
        errors.append(
            f"garbled characters detected: cold={cold_garbled}, warm={warm_garbled}"
        )
    if not warm["text"].strip():
        errors.append("warm response text is empty")
    if warm_missing_facts:
        errors.append(f"warm response missing expected facts: {warm_missing_facts}")

    print(
        f"Correctness check: prompt_tokens={prompt_tokens}, "
        f"max_warm_external_tokens={max_warm_external_tokens}, "
        f"cold_ms={cold['elapsed_ms']}, warm_ms={warm['elapsed_ms']}, "
        f"exact_match={report['exact_match']}"
    )
    print(f"Warm output: {warm['text'].strip()!r}")

    if errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        sys.exit(1)
    print("PASS: KVShrink hit and output correctness verified.")


if __name__ == "__main__":
    main()

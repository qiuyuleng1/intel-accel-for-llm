#!/usr/bin/env python3
import argparse
import concurrent.futures
import json
import os
import re
import socket
import sys
import time
import urllib.request
from dataclasses import dataclass


@dataclass
class HitEntry:
    req_id: str
    tokens: int
    is_async: bool


def build_base_sections(repeat_blocks: int) -> list[str]:
    paragraph = (
        "Project Orion quarterly architecture review note: "
        "The telemetry gateway runs on port 9443, the primary storage cluster "
        "is codenamed Nebula-7, and the failover region is Zurich-West. "
        "Each shard processes batches in deterministic order and reports "
        "checksums every sixty seconds to the coordinator node. "
    )
    sections: list[str] = []
    for index in range(repeat_blocks):
        sections.append(f"[Section {index:04d}] {paragraph}")
    return sections


def build_uncached_sections(tag: str, repeat_blocks: int) -> list[str]:
    paragraph = (
        "Supplementary deployment audit addendum: "
        "The canary environment tracks latency histograms, packet counters, "
        "and replica heartbeats across regional availability zones. "
    )
    sections: list[str] = []
    for index in range(repeat_blocks):
        sections.append(f"[Addendum-{tag}-{index:04d}] {paragraph}")
    return sections


def build_question_suffix(tag: str) -> str:
    return (
        f"\nQuestion ({tag}): Based on the Project Orion architecture review "
        "notes above, state the telemetry gateway port, the primary storage "
        "cluster codename, and the failover region in one concise sentence.\n"
        "Answer:"
    )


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
    with urllib.request.urlopen(request, timeout=600) as response:
        body = json.loads(response.read().decode("utf-8"))
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    return {
        "elapsed_ms": round(elapsed_ms, 2),
        "text": body["choices"][0]["text"],
        "usage": body.get("usage", {}),
        "request_id": body.get("id", ""),
    }


def send_and_abort(
    port: int,
    model: str,
    prompt: str,
    max_tokens: int,
    seed: int,
    abort_after_s: float,
) -> str:
    payload = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "seed": seed,
        }
    ).encode("utf-8")
    http_req = (
        "POST /v1/completions HTTP/1.1\r\n"
        f"Host: 127.0.0.1:{port}\r\n"
        "Content-Type: application/json\r\n"
        f"Content-Length: {len(payload)}\r\n"
        "Connection: close\r\n\r\n"
    ).encode("utf-8") + payload
    sock = socket.create_connection(("127.0.0.1", port), timeout=30)
    try:
        sock.sendall(http_req)
        time.sleep(abort_after_s)
    finally:
        sock.close()
    return "aborted"


def find_garbled_chars(text: str) -> list[str]:
    bad: list[str] = []
    for ch in text:
        code = ord(ch)
        if ch == "\ufffd":
            bad.append("U+FFFD")
        elif code < 32 and ch not in ("\n", "\r", "\t"):
            bad.append(f"U+{code:04X}")
    return bad


def check_response_facts(text: str) -> list[str]:
    missing: list[str] = []
    for fact in ("9443", "Nebula-7", "Zurich-West"):
        if fact not in text:
            missing.append(fact)
    return missing


def parse_hits(serve_log: str, byte_offset: int) -> list[HitEntry]:
    with open(serve_log, "rb") as log_file:
        log_file.seek(byte_offset)
        raw = log_file.read()
    text = raw.decode("utf-8", errors="replace").replace("\r", "\n")
    pattern = re.compile(
        r"get_num_new_matched_tokens, req-([^,]+), externally-cached tokens: (\d+), "
        r"locally-cached tokens: \d+, async=(True|False)"
    )
    entries: list[HitEntry] = []
    for match in pattern.finditer(text):
        entries.append(
            HitEntry(
                req_id=match.group(1),
                tokens=int(match.group(2)),
                is_async=match.group(3) == "True",
            )
        )
    return entries


def scan_log_issues(serve_log: str) -> dict:
    with open(serve_log, "rb") as log_file:
        raw = log_file.read()
    text = raw.decode("utf-8", errors="replace").replace("\r", "\n")
    fatal_markers = (
        "AssertionError",
        "Traceback",
        "CRITICAL",
        "check failed",
        "Discarded stale state",
        "Missing state for request",
        "Missing pending decision",
        "Duplicate promoted load tasks",
        "Failed to load",
    )
    fatal_lines: list[str] = []
    error_lines: list[str] = []
    scratch_wait_lines: list[str] = []
    found_budget_warning = False
    for line in text.splitlines():
        if "Ignoring KVSHRINK_VLLM_KV_ASYNC_LOAD_*" in line:
            found_budget_warning = True
        if "StagingPool exhausted" in line or "ScratchPool exhausted" in line:
            scratch_wait_lines.append(line)
        for marker in fatal_markers:
            if marker in line:
                fatal_lines.append(line)
                break
        if " ERROR " in line or line.startswith("ERROR"):
            error_lines.append(line)
    return {
        "found_budget_warning": found_budget_warning,
        "fatal_lines": fatal_lines[:20],
        "error_lines": error_lines[:20],
        "scratch_wait_count": len(scratch_wait_lines),
        "scratch_wait_sample": scratch_wait_lines[:5],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--serve-log", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--base-blocks", type=int, default=380)
    parser.add_argument("--burst-size", type=int, default=10)
    parser.add_argument("--min-burst-hit-tokens", type=int, default=20000)
    parser.add_argument("--gate-prefix-blocks", type=int, default=300)
    parser.add_argument("--gate-uncached-blocks", type=int, default=170)
    parser.add_argument("--gate-concurrency", type=int, default=5)
    parser.add_argument("--min-gate-hit-tokens", type=int, default=15000)
    parser.add_argument("--max-tokens", type=int, default=48)
    args = parser.parse_args()

    base_url = f"http://127.0.0.1:{args.port}"
    base_sections = build_base_sections(args.base_blocks)
    warmup_prompt = "\n".join(base_sections) + build_question_suffix("warmup")

    warmup = send_completion(base_url, args.model, warmup_prompt, args.max_tokens, 100)
    time.sleep(4.0)

    burst_offset = os.path.getsize(args.serve_log)
    burst_prompts: list[str] = []
    for index in range(args.burst_size):
        burst_prompts.append(
            "\n".join(base_sections) + build_question_suffix(f"burst-{index}")
        )
    burst_results: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=args.burst_size
    ) as executor:
        futures: list[concurrent.futures.Future] = []
        for index, prompt in enumerate(burst_prompts):
            futures.append(
                executor.submit(
                    send_completion,
                    base_url,
                    args.model,
                    prompt,
                    args.max_tokens,
                    200 + index,
                )
            )
        for future in futures:
            burst_results.append(future.result())
    burst_hits = parse_hits(args.serve_log, burst_offset)

    prefix_gate = "\n".join(base_sections[: args.gate_prefix_blocks])
    gate_offset = os.path.getsize(args.serve_log)
    gate_prompts: list[str] = []
    for index in range(args.gate_concurrency):
        uncached = "\n".join(
            build_uncached_sections(f"G{index}", args.gate_uncached_blocks)
        )
        gate_prompts.append(
            prefix_gate + "\n" + uncached + build_question_suffix(f"gate-{index}")
        )
    gate_results: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=args.gate_concurrency
    ) as executor:
        futures = []
        for index, prompt in enumerate(gate_prompts):
            futures.append(
                executor.submit(
                    send_completion,
                    base_url,
                    args.model,
                    prompt,
                    args.max_tokens,
                    300 + index,
                )
            )
        for future in futures:
            gate_results.append(future.result())
    gate_hits = parse_hits(args.serve_log, gate_offset)

    abort_results: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
        normal_futures: list[concurrent.futures.Future] = []
        abort_futures: list[concurrent.futures.Future] = []
        for index in range(6):
            prompt = "\n".join(base_sections) + build_question_suffix(
                f"abort-mix-{index}"
            )
            if index in (3, 4):
                abort_futures.append(
                    executor.submit(
                        send_and_abort,
                        args.port,
                        args.model,
                        prompt,
                        args.max_tokens,
                        400 + index,
                        0.15,
                    )
                )
            else:
                normal_futures.append(
                    executor.submit(
                        send_completion,
                        base_url,
                        args.model,
                        prompt,
                        args.max_tokens,
                        400 + index,
                    )
                )
        for future in abort_futures:
            future.result()
        for future in normal_futures:
            abort_results.append(future.result())

    time.sleep(3.0)
    followup_prompt = "\n".join(base_sections) + build_question_suffix("followup")
    followup = send_completion(
        base_url, args.model, followup_prompt, args.max_tokens, 500
    )

    log_issues = scan_log_issues(args.serve_log)

    errors: list[str] = []
    burst_req_counts: dict[str, int] = {}
    burst_async_count = 0
    burst_sync_count = 0
    for entry in burst_hits:
        burst_req_counts[entry.req_id] = burst_req_counts.get(entry.req_id, 0) + 1
        if entry.tokens < args.min_burst_hit_tokens:
            errors.append(
                f"burst req {entry.req_id} hit tokens too low: {entry.tokens}"
            )
        if entry.is_async:
            burst_async_count += 1
        else:
            burst_sync_count += 1

    if len(burst_req_counts) != args.burst_size:
        errors.append(
            f"expected {args.burst_size} unique burst reqs, got {len(burst_req_counts)}"
        )
    for req_id, count in burst_req_counts.items():
        if count != 1:
            errors.append(f"burst req {req_id} logged {count} times (expected 1)")
    if burst_sync_count == 0 or burst_async_count == 0:
        errors.append(
            f"burst did not exercise both sync P0 ({burst_sync_count}) and async P1 ({burst_async_count})"
        )

    gate_async_count = 0
    for entry in gate_hits:
        if entry.tokens < args.min_gate_hit_tokens:
            errors.append(
                f"gate req {entry.req_id} hit tokens too low: {entry.tokens}"
            )
        if entry.is_async:
            gate_async_count += 1
    if gate_async_count == 0:
        errors.append("80% hit compute gate did not send any request to P1 async")

    all_checked = [warmup] + burst_results + gate_results + abort_results + [followup]
    for index, result in enumerate(all_checked):
        garbled = find_garbled_chars(result["text"])
        missing = check_response_facts(result["text"])
        if garbled:
            errors.append(f"response[{index}] garbled chars: {garbled}")
        if not result["text"].strip():
            errors.append(f"response[{index}] empty")
        if missing:
            errors.append(
                f"response[{index}] missing facts {missing}: {result['text'].strip()!r}"
            )

    if not log_issues["found_budget_warning"]:
        errors.append("startup log missing load-budget ignore warning")
    if log_issues["fatal_lines"]:
        errors.append(f"fatal lines in serve.log: {log_issues['fatal_lines']}")

    burst_hits_json: list[dict] = []
    for entry in burst_hits:
        burst_hits_json.append(
            {"req_id": entry.req_id, "tokens": entry.tokens, "is_async": entry.is_async}
        )
    gate_hits_json: list[dict] = []
    for entry in gate_hits:
        gate_hits_json.append(
            {"req_id": entry.req_id, "tokens": entry.tokens, "is_async": entry.is_async}
        )

    report = {
        "warmup_prompt_tokens": warmup["usage"].get("prompt_tokens", 0),
        "burst_size": args.burst_size,
        "burst_sync_count": burst_sync_count,
        "burst_async_count": burst_async_count,
        "burst_hits": burst_hits_json,
        "gate_async_count": gate_async_count,
        "gate_hits": gate_hits_json,
        "abort_survivor_count": len(abort_results),
        "followup_text": followup["text"],
        "log_issues": log_issues,
        "errors": errors,
    }
    with open(args.output_json, "w", encoding="utf-8") as out_file:
        json.dump(report, out_file, indent=2, ensure_ascii=False)

    print(
        f"Phase2 E2E summary: warmup_prompt_tokens={report['warmup_prompt_tokens']}, "
        f"burst_sync={burst_sync_count}, burst_async={burst_async_count}, "
        f"gate_async={gate_async_count}, scratch_wait_count={log_issues['scratch_wait_count']}"
    )
    if errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        sys.exit(1)
    print("PASS: Phase2 E2E burst, compute-gate, and abort verification succeeded.")


if __name__ == "__main__":
    main()

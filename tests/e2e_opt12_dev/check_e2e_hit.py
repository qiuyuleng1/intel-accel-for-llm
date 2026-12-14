#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
import os
import re
import urllib.request


def send_chat(port: int, model: str, prompt: str) -> str:
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "seed": 42,
            "max_tokens": 64,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def read_matched_tokens(serve_log: str, byte_offset: int) -> list[int]:
    with open(serve_log, "rb") as fp:
        fp.seek(byte_offset)
        chunk = fp.read().decode("utf-8", errors="replace")
    matched: list[int] = []
    for match in re.finditer(r"externally-cached tokens:\s*(\d+)", chunk):
        matched.append(int(match.group(1)))
    return matched


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--serve-log", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    paragraphs: list[str] = []
    for idx in range(180):
        paragraphs.append(
            f"Record {idx:03d}: The Intel Xeon 6767P server runs Qwen3-32B with "
            f"KVShrink DDR cache verification paragraph number {idx:03d}."
        )
    paragraphs.append(
        "Key fact: The project codename for this KV cache verification is NEON-DRAGON-7421."
    )
    paragraphs.append(
        "Question: What is the exact project codename mentioned in the Key fact above? "
        "Reply concisely with the codename."
    )
    prompt = "\n".join(paragraphs)

    off0 = os.path.getsize(args.serve_log)
    cold_text = send_chat(args.port, args.model, prompt)
    cold_matched = read_matched_tokens(args.serve_log, off0)

    off1 = os.path.getsize(args.serve_log)
    hit_text = send_chat(args.port, args.model, prompt)
    hit_matched = read_matched_tokens(args.serve_log, off1)

    has_garble = ("\ufffd" in cold_text) or ("\ufffd" in hit_text)
    has_answer = "NEON-DRAGON-7421" in hit_text
    has_external_hit = any(tok > 0 for tok in hit_matched)

    report = {
        "prompt_chars": len(prompt),
        "cold_matched_tokens": cold_matched,
        "hit_matched_tokens": hit_matched,
        "cold_response": cold_text,
        "hit_response": hit_text,
        "has_external_hit": has_external_hit,
        "has_answer": has_answer,
        "has_garble": has_garble,
    }
    with open(args.output, "w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2, ensure_ascii=False)

    print(
        f"    [hit_check] cold_matched={cold_matched} hit_matched={hit_matched} "
        f"has_answer={has_answer} has_garble={has_garble}"
    )
    if not has_external_hit or not has_answer or has_garble:
        raise RuntimeError(f"E2E hit check FAILED: {report}")


if __name__ == "__main__":
    main()

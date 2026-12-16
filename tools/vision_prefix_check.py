#!/usr/bin/env python3
"""Replay the synthetic cases from #195. Report answer quality separately from KV reuse."""
import argparse
import base64
import hashlib
import json
import struct
import time
import urllib.request
import zlib

import checklib

FILL = "Background text for context length testing only.\n"
LAST = "What color is the LAST card? Reply with one English color word."


def card(rgb):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", 384, 384, 8, 2, 0, 0, 0)
    rows = (b"\0" + bytes(rgb) * 384) * 384
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    return dict(type="image_url", image_url={"url": "data:image/png;base64," + base64.b64encode(png).decode()})


CARDS = {"red": card((255, 0, 0)), "blue": card((0, 0, 255))}


def text(value):
    return dict(type="text", text=value)


def tag(name):
    return hashlib.sha256(("tp2-1216-compare-" + name).encode()).hexdigest()[:32] + "\n"


def sequence(label, color, pad=0):
    return [text(tag(label) + "Look at the colors of the cards." + " A" * pad),
            text("Card 1. "), CARDS[color],
            text(FILL * 1024 + "\nWhich color is the image? Answer with RED or BLUE. If no image, say NONE."),
            text("Answer only the color of the LAST card, RED or BLUE.")]


def plain(label, color, count, forced=False):
    question = "What color is this card? Reply " + ("only RED or BLUE." if forced else "with one English color word.")
    return [text(tag(label)), CARDS[color], text(FILL * count + question)]


def cases():
    follow = [text(" Confirm the last color in one word.")]
    edge = sequence("edit", "blue", 3)
    yield "edge", edge, "BLUE"
    yield "exact", edge, "BLUE"
    yield "edit", edge + follow, "BLUE"
    for color in CARDS:
        for count in (0, 1024):
            yield f"plain-{count}-{color}", plain("neutral", color, count), color.upper()
        yield "choices-" + color, plain("neutral", color, 1024, True), color.upper()
    mixed = [("blue", "red"), ("red", "blue")]
    for a, b in mixed:
        yield f"{a}-{b}", [text(tag("order")), CARDS[a], CARDS[b], text(LAST)], b.upper()
    red = sequence("repeated", "red")
    yield "red-start", red, "RED"
    yield "red-edited", red + follow, "RED"
    yield "red-again", red + follow, "RED"
    start = plain("swap", "red", 128)
    yield "swap-red", start, "RED"
    yield "swap-blue", plain("swap", "blue", 128), "BLUE"
    yield "swap-back", start, "RED"
    yield "new-turn", [dict(role="user", content=start), dict(role="assistant", content="RED"),
                       dict(role="user", content="What was the color? One word.")], "RED"
    questions = {
        "last": LAST,
        "named": "What color is card B? Reply with one English color word.",
        "both": "Give the color of A and then B. Reply with exactly two English color words, separated by a space.",
    }
    for mode, question in questions.items():
        for a, b in mixed + [("red", "red"), ("blue", "blue")]:
            parts = [text(tag("label-control"))]
            for label, color in zip("AB", (a, b)):
                if mode != "last":
                    parts.append(text(f"Card {label}:\n"))
                parts.append(CARDS[color])
            want = f"{a} {b}" if mode == "both" else b
            yield f"{mode}-{a}-{b}", parts + [text(question)], want.upper()


def ask(args, parts):
    messages = parts if "role" in parts[0] else [dict(role="user", content=parts)]
    payload = dict(model=args.model, messages=messages, temperature=0, reasoning_effort="none",
                   chat_template_kwargs=dict(enable_thinking=False), stream=True,
                   stream_options=dict(include_usage=True), max_tokens=14)
    req = urllib.request.Request(args.url.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(), headers=checklib.headers())
    start = time.monotonic()
    first, answer, usage = None, "", {}
    with urllib.request.urlopen(req, timeout=120) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                break
            event = json.loads(line[5:])
            if event.get("error"):
                raise RuntimeError("Server returned a streaming error")
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                content = choice.get("delta", {}).get("content") or ""
                if content and first is None:
                    first = round(time.monotonic() - start, 3)
                answer += content
        else:
            raise RuntimeError("Stream ended without [DONE]")
    cached = (usage.get("prompt_tokens_details") or {}).get(
        "cached_tokens", usage.get("prompt_cache_hit_tokens", usage.get("cached_tokens")))
    if first is None or not usage.get("prompt_tokens") or cached is None:
        raise RuntimeError("Missing answer or prompt/cache counters")
    return dict(answer=answer.strip().strip(".").upper(), cached=cached, ttft=first, tokens=usage["prompt_tokens"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", help="Server root URL. Omit for an offline input manifest.")
    parser.add_argument("--model", default="DeepSeek-V4.1-Flash-1214")
    parser.add_argument("--require-reuse", action="store_true", help="Require long hits on both exact and edit")
    checklib.add_api_key_arg(parser)
    args = checklib.use_api_key_args(parser.parse_args())
    if args.require_reuse and not args.url:
        parser.error("--require-reuse needs --url")
    failed = []
    for name, parts, expected in cases():
        digest = hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()
        row = dict(name=name, expected=expected, digest=digest)
        if args.url:
            result = ask(args, parts)
            row.update(result, correct=result["answer"] == expected)
            if args.require_reuse and name in ("exact", "edit") and result["cached"] < 8000:
                failed.append(name)
        print(json.dumps(row), flush=True)
    if failed:
        raise SystemExit("Missing long prefix reuse on " + ", ".join(failed))


if __name__ == "__main__":
    main()

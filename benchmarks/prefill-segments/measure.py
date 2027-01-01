#!/usr/bin/env python3
"""Cold prompt speed by length and kind of text, and how long a short request waits beside a long prompt.

  PORT=8888 python3 benchmarks/prefill-segments/measure.py LABEL >> benchmarks/prefill-segments/samples.csv

Real text matters here: the random words of tools/client.py reach few experts, so they are read faster and gain less.
Columns: label, case, prompt tokens, seconds from sending the request to its one-token reply, prompt tokens a second.
"""
import csv
import json
import sys
import sysconfig
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
from client import MODEL, URL, open_url, prose  # noqa: E402

DOCS = "\n".join((REPO / name).read_text() for name in ("README.md", "CHANGELOG.md", "ENGRAM-INPLACE.md", "CREDITS.md"))
CODE = "\n".join(p.read_text(errors="ignore") for p in sorted(Path(sysconfig.get_path("stdlib")).glob("*.py")))


def ask(text):
    # the time in front keeps the prompt cache out of it
    body = {"model": MODEL, "max_tokens": 1, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": f"Run {time.time_ns()}.\n{text}\n\nReply with the single word OK."}]}
    start = time.time()
    request = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    reply = json.load(open_url(request, 900))
    return reply["usage"]["prompt_tokens"], time.time() - start


def main():
    out = csv.writer(sys.stdout)

    def row(case, result):
        out.writerow([sys.argv[1], case, result[0], round(result[1], 3), round(result[0] / result[1])])
        sys.stdout.flush()

    ask(CODE[:28_000])
    for turn in range(3):
        for case, chars in (("code 2K", 7_000), ("code 8K", 28_000), ("code 32K", 112_000), ("code 128K", 448_000)):
            row(case, ask(CODE[turn * 500_000:][:chars]))
        row("docs 32K", ask(DOCS[turn * 20_000:][:112_000]))
        row("random 32K", ask(prose(38_000, turn)))
    for late in (2.1, 2.9, 3.6, 4.4, 5.3, 6.1):
        with ThreadPoolExecutor() as pool:
            long = pool.submit(ask, CODE[1_500_000:][:160_000])
            time.sleep(late)
            row("wait", ask("What is the capital of France?"))
            long.result()


if __name__ == "__main__":
    main()

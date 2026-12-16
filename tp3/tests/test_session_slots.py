#!/usr/bin/env python3
"""Sessions over several slots: N interleaved conversations (N > slots forces store/restore),
each with its own secret code buried in ~20k tokens. Checks every turn answers ITS code and that
turns >1 reuse the prefix (cached_tokens > 0). Usage: python3 -I test_session_slots.py [base] [N]"""
import json, sys, time, random, threading, urllib.request
BASE = sys.argv[1] if len(sys.argv) > 1 else "http://192.168.10.15:8888/v1"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 3
W = ["sol", "mar", "red", "nodo", "río", "cable", "luz", "dato", "piedra", "nube"]

def call(msgs):
    b = {"model": "DeepSeek-V4.1-Flash-1214", "messages": msgs, "max_tokens": 30, "temperature": 0,
         "chat_template_kwargs": {"enable_thinking": False}}
    r = urllib.request.Request(BASE + "/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    t = time.time(); d = json.load(urllib.request.urlopen(r, timeout=900)); return d, time.time() - t

convs = []
for i in range(N):
    random.seed(100 + i); code = str(random.randint(10000, 99999))
    doc = " ".join(random.choice(W) for _ in range(16000))
    h = len(doc) // 2
    convs.append({"code": code, "msgs": [{"role": "user", "content": doc[:h] + f" EL CÓDIGO SECRETO ES {code}. " + doc[h:] + "\nResume en una frase."}]})

fails = 0
questions = ["¿Cuál es el código secreto? Solo el número.", "Repite el código secreto otra vez, solo el número.", "¿Y el código secreto? Solo el número."]
for turn in range(4):
    out = [None] * N
    def run(i):
        try: out[i] = call(convs[i]["msgs"])
        except Exception as e: out[i] = (e, 0)
    order = list(range(N)) if turn % 2 == 0 else list(reversed(range(N)))
    th = [threading.Thread(target=run, args=(i,)) for i in order]
    [t.start() or time.sleep(0.3) for t in th]; [t.join() for t in th]
    for i in range(N):
        d, dt = out[i]
        if isinstance(d, Exception):
            print(f"FAIL turn{turn} conv{i}: {d}"); fails += 1; continue
        c = d["choices"][0]["message"]["content"] or ""; cached = d["usage"]["prompt_tokens_details"]["cached_tokens"]
        ok = True
        if turn > 0:
            ok = convs[i]["code"] in c and not any(convs[j]["code"] in c for j in range(N) if j != i)
            ok = ok and cached > 0
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'} turn{turn} conv{i} prompt={d['usage']['prompt_tokens']} cached={cached} {dt:5.1f}s '{c.strip()[:40]}' (code {convs[i]['code']})", flush=True)
        convs[i]["msgs"] += [{"role": "assistant", "content": c}, {"role": "user", "content": questions[min(turn, 2)]}]
print("== RESULT:", "PASS" if fails == 0 else f"{fails} FAIL"); sys.exit(1 if fails else 0)

#!/usr/bin/env python3
"""Smoke/functional tests for DeepSeek-V4.1-Flash-1214 TP3 on :8888 (stdlib only).
Usage: python3 test_tp3.py [base_url]"""
import json, sys, time, threading, urllib.request, urllib.error, random

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://192.168.10.15:8888/v1"
MODEL = "DeepSeek-V4.1-Flash-1214"
results = []


def post(path, body, timeout=600, stream=False):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    r = urllib.request.urlopen(req, timeout=timeout)
    return r if stream else json.load(r)


def chat(messages, **kw):
    body = {"model": MODEL, "messages": messages, "max_tokens": kw.pop("max_tokens", 512)}
    body.update(kw)
    t = time.time()
    d = post("/chat/completions", body)
    return d, time.time() - t


def nothink(**kw):
    return dict(chat_template_kwargs={"enable_thinking": False}, **kw)


def test(name):
    def deco(fn):
        def run():
            t = time.time()
            try:
                info = fn() or ""
                results.append((name, True, f"{time.time()-t:6.1f}s  {info}"))
            except Exception as e:
                msg = e.read().decode()[:300] if isinstance(e, urllib.error.HTTPError) else repr(e)[:300]
                results.append((name, False, f"{time.time()-t:6.1f}s  {msg}"))
            print(("PASS " if results[-1][1] else "FAIL ") + name + "  " + results[-1][2], flush=True)
        run.__name__ = name
        return run
    return deco


@test("models")
def t_models():
    d = json.load(urllib.request.urlopen(BASE + "/models", timeout=10))
    ids = [m["id"] for m in d["data"]]
    assert MODEL in ids, ids
    return ids


@test("chat_basico_correcto")
def t_basic():
    d, dt = chat([{"role": "user", "content": "¿Cuánto es 17*23? Responde solo el número."}], **nothink(max_tokens=20))
    c = d["choices"][0]["message"]["content"]
    assert "391" in c, c
    return f"'{c.strip()}'"


@test("thinking_reasoning_content")
def t_think():
    d, dt = chat([{"role": "user", "content": "Un tren sale a las 14:35 y tarda 2h50m. ¿A qué hora llega? Solo la hora."}], max_tokens=2048)
    m = d["choices"][0]["message"]
    r, c = m.get("reasoning_content") or "", m.get("content") or ""
    assert len(r) > 20, "sin reasoning_content"
    assert "17:25" in c or "5:25" in c, c
    return f"reasoning {len(r)} chars, content '{c.strip()[:40]}'"


@test("streaming_tok_s")
def t_stream():
    r = post("/chat/completions", {"model": MODEL, "stream": True, "max_tokens": 400,
             "messages": [{"role": "user", "content": "Escribe un párrafo de unas 250 palabras sobre la historia de Lima."}],
             "chat_template_kwargs": {"enable_thinking": False}}, stream=True)
    t0 = time.time(); first = None; n = 0; text = ""; done = False
    for line in r:
        line = line.decode().strip()
        if not line.startswith("data:"):
            continue
        if line == "data: [DONE]":
            done = True; break
        ch = json.loads(line[5:])["choices"]
        if ch and ch[0]["delta"].get("content"):
            first = first or time.time(); n += 1; text += ch[0]["delta"]["content"]
    assert done and n > 50, (done, n)
    tps = n / (time.time() - first)
    return f"TTFT {first-t0:.2f}s, {n} chunks, ~{tps:.1f} chunks/s"


@test("tool_calling")
def t_tools():
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "Clima actual de una ciudad",
              "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    d, dt = chat([{"role": "user", "content": "¿Qué clima hace en Lima ahora?"}], tools=tools, max_tokens=1024)
    ch = d["choices"][0]
    tc = ch["message"].get("tool_calls") or []
    assert ch["finish_reason"] == "tool_calls" and tc, ch
    args = json.loads(tc[0]["function"]["arguments"])
    assert tc[0]["function"]["name"] == "get_weather" and "lima" in args.get("city", "").lower(), tc
    # segundo turno con el resultado de la tool
    msgs = [{"role": "user", "content": "¿Qué clima hace en Lima ahora?"}, ch["message"],
            {"role": "tool", "tool_call_id": tc[0]["id"], "content": '{"temp_c": 19, "cond": "nublado"}'}]
    d2, _ = chat(msgs, tools=tools, max_tokens=1024)
    c = d2["choices"][0]["message"]["content"] or ""
    assert "19" in c, c
    return f"args {args}, respuesta final menciona 19°C"


@test("json_response_format")
def t_json():
    d, dt = chat([{"role": "user", "content": "Devuelve un JSON con claves nombre (string) y edad (entero) para una persona inventada."}],
                 **nothink(max_tokens=200, response_format={"type": "json_object"}))
    c = d["choices"][0]["message"]["content"]
    o = json.loads(c)
    assert "nombre" in o and isinstance(o.get("edad"), int), o
    return c.strip()[:60]


def needle_prompt(n_words):
    random.seed(7)
    words = ["sol", "mar", "red", "nodo", "río", "cable", "luz", "dato", "piedra", "nube"]
    filler = " ".join(random.choice(words) for _ in range(n_words))
    half = len(filler) // 2
    return filler[:half] + " EL CÓDIGO SECRETO ES 48213. " + filler[half:] + "\n\n¿Cuál es el código secreto? Solo el número."


@test("contexto_largo_~32k_needle")
def t_long32():
    d, dt = chat([{"role": "user", "content": needle_prompt(30000)}], **nothink(max_tokens=20))
    c = d["choices"][0]["message"]["content"]; pt = d["usage"]["prompt_tokens"]
    assert "48213" in c, c
    return f"{pt} tok prompt, prefill+resp {dt:.1f}s ({pt/dt:.0f} tok/s)"


@test("contexto_largo_~128k_needle")
def t_long128():
    d, dt = chat([{"role": "user", "content": needle_prompt(120000)}], **nothink(max_tokens=20))
    c = d["choices"][0]["message"]["content"]; pt = d["usage"]["prompt_tokens"]
    assert "48213" in c, c
    return f"{pt} tok prompt, {dt:.1f}s ({pt/dt:.0f} tok/s)"


def concurrent(n):
    out = [None] * n
    def w(i):
        try:
            d, dt = chat([{"role": "user", "content": f"Cuenta del 1 al 30 separado por comas. (petición {i})"}], **nothink(max_tokens=200))
            c = d["choices"][0]["message"]["content"]
            out[i] = (("30" in c), d["usage"]["completion_tokens"], dt)
        except Exception as e:
            out[i] = (False, 0, repr(e)[:100])
    t = time.time(); th = [threading.Thread(target=w, args=(i,)) for i in range(n)]
    [x.start() for x in th]; [x.join() for x in th]
    wall = time.time() - t
    ok = all(o[0] for o in out); toks = sum(o[1] for o in out)
    assert ok, out
    return f"{n} ok, {toks} tok en {wall:.1f}s = {toks/wall:.1f} tok/s agregado"


@test("concurrencia_2")
def t_c2():
    return concurrent(2)


@test("concurrencia_6_cola")
def t_c6():
    return concurrent(6)


@test("sigue_vivo_al_final")
def t_alive():
    d, dt = chat([{"role": "user", "content": "Di OK."}], **nothink(max_tokens=10))
    assert d["choices"][0]["message"]["content"], d
    return "responde"


if __name__ == "__main__":
    print(f"== tests TP3 contra {BASE}")
    for t in [t_models, t_basic, t_think, t_stream, t_tools, t_long32, t_c2, t_c6, t_long128, t_json, t_alive]:
        t()
    p = sum(1 for r in results if r[1])
    print(f"\n== {p}/{len(results)} PASS")
    sys.exit(0 if p == len(results) else 1)

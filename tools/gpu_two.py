#!/usr/bin/env python3
"""Two replies at once on the real GPU: the staged server with --max-running 2 against itself with 1.

    python tools/gpu_two.py [--build] [--rounds N]

Needs the GPU to itself: stop the server first. Serves Qwen4 from basalt-blood-next.exe on port 8089 and never touches
basalt-blood.exe. --build builds it and runs the CPU gate first. Everything printed also goes to gpu-two.log.
"""
import argparse, http.client, json, os, statistics, sys, threading, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
import gpu_abba as g

g.LOG = os.path.join(g.REPO, "gpu-two.log")
say = g.say


def stream(messages, n, **more):
    """One streamed reply: when its text came, how many tokens it made, and the text."""
    c = http.client.HTTPConnection("127.0.0.1", g.PORT, timeout=900)
    t0 = time.perf_counter()
    c.request("POST", "/v1/chat/completions", json.dumps(dict({"messages": messages, "max_tokens": n, "temperature": 0, "stream": True, "reasoning_effort": "none",
                                                               "stream_options": {"include_usage": True}}, **more)))
    r, at, text, tokens, finish = c.getresponse(), [], "", 0, None
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {r.read()[:300]}")
    for line in r:
        line = line.decode("utf-8", "replace").strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        j = json.loads(line[6:])
        if "error" in j:
            raise RuntimeError(j["error"]["message"])
        tokens = (j.get("usage") or {}).get("completion_tokens", tokens)
        for x in j.get("choices") or []:
            finish = x.get("finish_reason") or finish
            d = x["delta"].get("content") or ""
            if d:
                text += d
                at.append(time.perf_counter())
    c.close()
    return {"t0": t0, "at": at, "tokens": tokens, "text": text, "finish": finish, "end": time.perf_counter()}


def together(*jobs):
    """Runs (delay, function) jobs at once and returns their results; the first failure is raised."""
    out, bad = [None] * len(jobs), []

    def go(i, delay, f):
        time.sleep(delay)
        try:
            out[i] = f()
        except Exception as e:
            bad.append(e)
    ts = [threading.Thread(target=go, args=(i, *j)) for i, j in enumerate(jobs)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    if bad:
        raise bad[0]
    return out


TOPICS = ("how a bicycle stays upright", "why the sky is blue", "how bread rises", "how a suspension bridge carries its load", "how tides work", "how a violin makes sound")
essay = lambda i: g.user(f"Explain {TOPICS[i % len(TOPICS)]} in detail, in at least ten paragraphs.")


def workload():
    out = {}
    put = lambda k, v: out.setdefault(k, []).append(v)
    for i in range(3):
        stream(essay(i), 200)
    for i in range(3):
        r = stream(essay(i), 400)
        put("one reply, tok/s", (r["tokens"] - 1) / (r["at"][-1] - r["at"][0]))
    for i in range(3):
        a, b = together((0, lambda: stream(essay(i), 400)), (0, lambda: stream(essay(i + 3), 400)))
        put("two replies, tok/s in total", (a["tokens"] + b["tokens"]) / (max(a["end"], b["end"]) - min(a["t0"], b["t0"])))
        put("two replies, first text of the later one ms", max((x["at"][0] - x["t0"]) * 1e3 for x in (a, b)))
    for i in range(3):
        a, b = together((0, lambda: stream(essay(i), 700)), (0.8, lambda: stream(g.user(f"Name {i + 3} rivers."), 30)))
        put("short request during a long reply ms", (b["end"] - b["t0"]) * 1e3)
    for i in range(2):
        a, b = together((0, lambda: stream(essay(i), 700)), (0.8, lambda: stream(g.user(g.filler(f"doc{i}", 420) + "\nReply with OK."), 5)))
        put("  its longest pause while a long prompt is read ms", max(y - x for x, y in zip(a["at"], a["at"][1:])) * 1e3)
        put("long prompt during a long reply ms", (b["end"] - b["t0"]) * 1e3)
    schema = {"type": "json_schema", "json_schema": {"name": "plan", "schema": g.SCHEMA}}
    for i, (x, y) in enumerate((("bake bread", "repot a plant"), ("tune a guitar", "pack for a hike"))):
        t = time.perf_counter()
        a, b = together((0, lambda: stream(g.user(f"Write a plan to {x} as JSON."), 500, response_format=schema)), (0, lambda: stream(g.user(f"Write a plan to {y} as JSON."), 500, response_format=schema)))
        put("two JSON replies, tok/s in total", (a["tokens"] + b["tokens"]) / (time.perf_counter() - t))
        for r in (a, b):
            if r["finish"] == "stop":
                try:
                    json.loads(r["text"])
                except ValueError:
                    put("_bad", "invalid JSON: " + r["text"][:200])

    def agent(name):
        chat, ms = [{"role": "system", "content": g.filler(name, 60)}], []
        for k in range(4):
            chat += g.user(f"Step {k}: say something new about {TOPICS[k]} in two sentences.")
            r = stream(chat, 90)
            ms.append((r["at"][0] - r["t0"]) * 1e3)
            chat += [{"role": "assistant", "content": r["text"]}]
        return ms[1:]
    t = time.perf_counter()
    a, b = together((0, lambda: agent("alpha")), (0, lambda: agent("beta")))
    put("two agents, 4 turns each, s", time.perf_counter() - t)
    out["  first text of a follow-up turn ms"] = a + b
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--build", action="store_true")
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--capi-dll", default=os.path.join(g.PARENT, "Basalt-Ada-capi", "bin", "basalt_capi.dll"))
    a = p.parse_args()
    say(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} gpu_two {' '.join(sys.argv[1:])}")
    for port in (8084, g.PORT):
        if g.listening(port):
            raise SystemExit(say(f"Something is serving on port {port}. Stop it first.") or 1)
    if a.build:
        g.run([g.shutil.which("pwsh") or g.shutil.which("powershell"), "-NoProfile", "-File", os.path.join(g.REPO, "tools", "build-next.ps1")])
    args, got, failed = g.models(a)["qwen4"][1], {1: {}, 2: {}}, False
    for n in (1, 2, 2, 1) * a.rounds:
        say(f"-- --max-running {n}")
        s = None
        try:
            s = g.Server(g.NEXT, args + ["--max-running", str(n)], a.capi_dll)
            out = workload()
            out["VRAM MiB"] = [(g.gpu_mib() or [0])[0]]
            for k, v in out.items():
                got[n].setdefault(k, []).extend(v)
            say("   " + "; ".join(f"{k.strip()} {statistics.median(v):.1f}" for k, v in out.items() if k[0] != "_"))
        except Exception as e:
            failed = True
            say(f"   FAILED: {type(e).__name__}: {e}")
            if s:
                say(s.tail())
        finally:
            if s:
                s.stop()
    say(f"\n{'':52s}{'one at a time':>15s}{'two at once':>15s}")
    for k in got[2] or got[1]:
        if k[0] != "_":
            say(f"{k:52s}" + "".join(f"{statistics.median(got[n][k]):15.1f}" if k in got[n] else f"{'-':>15s}" for n in (1, 2)))
    for n in (1, 2):
        for x in got[n].get("_bad", []):
            failed = True
            say(f"--max-running {n}: {x}")
    say("DONE with failures" if failed else "DONE")
    return failed


if __name__ == "__main__":
    sys.exit(main())

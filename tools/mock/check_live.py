#!/usr/bin/env python3
"""CPU-only check of the live engine path, against mock_capi. Uses port 8089 only.

    check_live.py --exe NEW --capi MOCK_LIB [--base OLD]

Streams a reply and reports when its tokens reach the client. With --base, also requires NEW and OLD to produce the
same greedy replies (text, finish reason, tool calls, logprobs) for plain, structured, and multi-turn requests.
"""
import argparse, http.client, json, os, random, re, socket, subprocess, sys, tempfile, threading, time

PORT = 8089
SCHEMA = {"type": "object", "required": ["name", "count"], "properties": {
    "name": {"type": "string"}, "count": {"type": "integer"}, "tags": {"type": "array", "items": {"type": "string"}},
    "nested": {"type": "object", "properties": {"ok": {"type": "boolean"}, "ratio": {"type": "number"}}}, "note": {"type": "string"}}}
JSON_SCHEMA = {"type": "json_schema", "json_schema": {"name": "s", "schema": SCHEMA}}
MODES = {"blocking drafts": {}, "async drafts": {"MOCK_DRAFT_ASYNC": "1"}, "tree drafts": {"MOCK_DRAFT_ASYNC": "1", "MOCK_DRAFT_TREE": "1"},
         "window 1": {"MOCK_WINDOW": "1"}, "dense model, prompts in steps": {"MOCK_EXPERTS": "0"}, "expert model, prompts in steps": {"ARGS": "--prefill-stride 4096"}, "window 16, noisy": {"MOCK_WINDOW": "16", "MOCK_NOISE": "25"}}


def listening():
    try:
        socket.create_connection(("127.0.0.1", PORT), 0.2).close()
        return True
    except OSError:
        return False


class Server:
    def __init__(self, exe, capi, env, args=()):
        self.dir = tempfile.TemporaryDirectory()
        model = os.path.join(self.dir.name, "mock.basalt")
        open(model, "wb").write(bytes(64))
        self.log = open(os.path.join(self.dir.name, "log"), "w+")
        self.p = subprocess.Popen([os.path.abspath(exe), "--model", model, "--capi-dll", os.path.abspath(capi), "--port", str(PORT), *args],
                                  stderr=self.log, env=dict(os.environ, **env))
        for _ in range(200):
            if listening():
                return
            time.sleep(0.05)
        raise SystemExit("the server did not start")

    def close(self):
        self.p.terminate()
        self.p.wait()
        # The next server must not be mistaken for this one while its port is still closing.
        for _ in range(200):
            if not listening():
                break
            time.sleep(0.05)
        self.log.seek(0)
        bad = self.log.read().count("contract violation")
        self.log.close()
        self.dir.cleanup()
        return bad


def ask(body):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=120)
    c.request("POST", "/v1/chat/completions", json.dumps(dict(body, temperature=0)))
    j = json.loads(c.getresponse().read())
    c.close()
    if "choices" not in j:
        return j
    x = j["choices"][0]
    return x["message"], x["finish_reason"], x.get("logprobs")


def replies():
    user = lambda t: [{"role": "user", "content": t}]
    out = [ask({"messages": user("hello"), "max_tokens": n}) for n in (1, 2, 7, 40, 600)]
    for n in (1, 5, 33, 400):
        for rf in ({"type": "json_object"}, JSON_SCHEMA):
            out.append(ask({"messages": user("give json"), "max_tokens": n, "response_format": rf, "reasoning_effort": "none"}))
    out.append(ask({"messages": user("json"), "max_tokens": 50, "response_format": JSON_SCHEMA, "reasoning_effort": "none", "logprobs": True, "top_logprobs": 2}))
    out.append(ask({"messages": user("x" * 20000), "max_tokens": 20}))
    system = [{"role": "system", "content": "You are an agent. " * 60}]
    chats = [list(system) for _ in range(3)]
    for k in (0, 0, 1, 0, 2, 1, 0):
        chats[k] += user("turn %d" % len(chats[k]))
        r = ask({"messages": chats[k], "max_tokens": 80})
        out.append(r)
        chats[k].append({"role": "assistant", "content": r[0]["content"] or "", "reasoning_content": r[0].get("reasoning_content") or ""})
    return out


def first_token_ms(exe, capi):
    s = Server(exe, capi, {"MOCK_DECODE_US": "8000", "MOCK_DRAFT_US": "3000"})
    body = json.dumps({"messages": [{"role": "user", "content": "hi"}], "temperature": 0, "max_tokens": 200, "stream": True}).encode()
    c = socket.create_connection(("127.0.0.1", PORT))
    t0 = time.perf_counter()
    c.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
    first, reads = None, 0
    while True:
        x = c.recv(65536)
        if not x:
            break
        reads += 1
        if first is None and b'content":"' in x.replace(b'"content":""', b""):
            first = (time.perf_counter() - t0) * 1e3
    total = (time.perf_counter() - t0) * 1e3
    c.close()
    s.close()
    return first, total, reads


def raw(body, path="/v1/chat/completions", leave=None):
    """(status, reply text) of one request, streamed or whole; `leave` hangs up after that many seconds."""
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=120)
    c.request("POST", path, json.dumps(dict(body, temperature=0)))
    if leave is not None:
        time.sleep(leave)
        c.sock.shutdown(socket.SHUT_RDWR)
        c.close()
        return None
    r = c.getresponse()
    data = r.read().decode()
    c.close()
    events = [json.loads(x[6:]) for x in data.splitlines() if x.startswith("data: ") and x != "data: [DONE]"] if body.get("stream") else [json.loads(data)]
    text = ""
    for e in events:
        if "error" in e:
            return r.status, "error: " + e["error"]["message"]
        for x in e.get("choices") or []:
            text += (x.get("delta") or x.get("message") or {}).get("content") or ""
        text += (e.get("delta") or {}).get("text") or ""
        text += "".join(x.get("text", "") for x in e.get("content") or [])
    return r.status, text


def queue(exe, capi):
    """Requests that come while another runs wait their turn, whatever becomes of the ones ahead of them."""
    chat, claude = "/v1/chat/completions", "/v1/messages"
    say = lambda i, **more: dict({"messages": [{"role": "user", "content": "request %d" % i}], "max_tokens": 60 + 10 * i}, **more)
    work = [(say(i, stream=i % 3 != 1), claude if i % 4 == 3 else chat) for i in range(8)]
    s, bad = Server(exe, capi, {"MOCK_DECODE_US": "6000"}), 0
    try:
        alone = [raw(*w) for w in work]
        got, order = {}, []

        def run(key, *a):
            got[key] = raw(*a)
            order.append(key)

        def together(jobs):
            got.clear()
            order.clear()
            ts = [threading.Thread(target=run, args=(k, *j)) for k, j in enumerate(jobs)]
            for t in ts:
                t.start()
                time.sleep(0.02)
            for t in ts:
                t.join()
            return [got[k] for k in range(len(jobs))]

        for name, jobs, want in (
            ("all at once", work, alone),
            ("one runs and leaves, two leave while they wait", [work[7] + (0.1,), work[1] + (0.05,), work[2], work[3] + (0.05,), work[4]], [None, None, alone[2], None, alone[4]]),
            ("a prompt that does not fit", [work[7], (say(0, stream=True, messages=[{"role": "user", "content": "x" * 300000}]), chat),
                                            (say(0, messages=[{"role": "user", "content": "x" * 300000}]), chat), work[5]], [alone[7], "error", "error", alone[5]]),
        ):
            have = together(jobs)
            ok = all(h == w or (w == "error" and h[1].startswith("error: prefill exceeds")) for h, w in zip(have, want))
            in_line = order == sorted(order) or want is not alone
            print(f"queue, {name}: {'ok' if ok and in_line else 'FAIL'}")
            if not (ok and in_line):
                print("  ", order, [str(h)[:90] for h in have])
                bad += 1
    finally:
        bad += s.close()
    return bad


def crowd(exe, capi, rounds=4):
    """Replies that run together must read as they do alone, whatever else runs, leaves, or takes the memory."""
    user = lambda t: [{"role": "user", "content": t}]
    tool = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
    kinds = [lambda i: {"messages": user("hello %d" % i), "max_tokens": 150},
             lambda i: {"messages": user("give json %d" % i), "max_tokens": 200, "response_format": JSON_SCHEMA, "reasoning_effort": "none"},
             lambda i: {"messages": user("json %d" % i), "max_tokens": 60, "response_format": {"type": "json_object"}, "reasoning_effort": "none", "logprobs": True, "top_logprobs": 2},
             lambda i: {"messages": user("plain %d" % i), "max_tokens": 90, "logprobs": True, "top_logprobs": 1},
             lambda i: {"messages": user("stop %d" % i), "max_tokens": 300, "stop": ["jumps"]},
             lambda i: {"messages": user("tool %d" % i), "max_tokens": 120, "tools": tool, "tool_choice": "required"},
             lambda i: {"messages": user("%d " % i + "x" * (9000 + 700 * i)), "max_tokens": 40},
             lambda i: {"messages": user("one %d" % (i % 3)) + [{"role": "assistant", "content": "ok"}] + user("two %d" % i), "max_tokens": 80}]
    rng, bad = random.Random(7), 0
    base = {"MOCK_DECODE_US": "1500", "MOCK_DRAFT_US": "300", "MOCK_PREFILL_US": "2", "MOCK_NOISE": "8"}
    for name, seats, env, args in (("two", 2, {}, []), ("three", 3, {}, []), ("two, async drafts", 2, {"MOCK_DRAFT_ASYNC": "1"}, []),
                                   ("two, tree drafts", 2, {"MOCK_DRAFT_ASYNC": "1", "MOCK_DRAFT_TREE": "1"}, []), ("two, short of memory", 2, {"MOCK_KV_CELLS": "17000"}, []),
                                   ("three, short of memory", 3, {"MOCK_KV_CELLS": "16500"}, ["--prefill-stride", "1000"]), ("two, dense", 2, {"MOCK_EXPERTS": "0"}, []),
                                   ("two, no grammar drafts", 2, {}, ["--no-grammar-spec"])):
        work = [dict(k(i), stream=False) for i in range(3) for k in kinds] + [dict(k(i), stream=True) for i in range(2) for k in (kinds[0], kinds[1], kinds[4], kinds[6])]

        def tell(body):
            if body["stream"]:
                return raw(body)
            r = ask(body)
            return json.loads(re.sub(r'"call_[0-9_]+"', '"call"', json.dumps(r)))
        s = Server(exe, capi, dict(base, **env))
        try:
            alone = [tell(w) for w in work]
        finally:
            s.close()
        stats = os.path.join(tempfile.gettempdir(), "mock-stats-%d" % os.getpid())
        s, wrong, ran = Server(exe, capi, dict(base, MOCK_STATS=stats, **env), ["--max-running", str(seats), *args]), [], 0
        try:
            for _ in range(rounds):
                order = rng.sample(range(len(work)), len(work))

                def worker():
                    while True:
                        try:
                            k = order.pop()
                        except IndexError:
                            return
                        time.sleep(delays.pop())
                        if leaves.pop():
                            raw(work[k], leave=0.01)
                        elif tell(work[k]) != alone[k]:
                            wrong.append(k)
                delays, leaves = [rng.random() * 0.01 for _ in order], [rng.random() < 0.15 for _ in order]
                ts = [threading.Thread(target=worker) for _ in range(seats + 2)]
                [t.start() for t in ts]
                [t.join() for t in ts]
                ran += len(work)
        finally:
            broken = s.close()
        counts = json.load(open(stats)) if os.path.exists(stats) else {}
        os.path.exists(stats) and os.remove(stats)
        print(f"together, {name}: {ran} requests, {len(wrong)} differ from alone, {broken} contract violations, {counts.get('batches', '?')} shared windows")
        bad += len(wrong) + broken
        if wrong:
            print("  ", sorted(set(wrong)), json.dumps(work[wrong[0]])[:200])
    return bad


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--exe", required=True)
    a.add_argument("--capi", required=True)
    a.add_argument("--base")
    a.add_argument("--no-crowd", action="store_true", help="for builds without --max-running")
    a = a.parse_args()
    bad = 0
    if listening():
        raise SystemExit(f"port {PORT} is in use")
    first, total, reads = first_token_ms(a.exe, a.capi)
    print(f"stream: first token {first:.1f} ms, end {total:.1f} ms, {reads} socket reads")
    if first > total / 4:
        print("FAIL: tokens are held back, or the reactor wake is slow")
        bad += 1
    s = Server(a.exe, a.capi, {"MOCK_FAIL_READ": "2"}, ["--prefill-stride", "4096"])
    long = {"messages": [{"role": "user", "content": "x" * 20000}], "max_tokens": 20}
    try:
        failed, after = ask(long), ask(long)
    finally:
        s.close()
    if isinstance(failed, tuple) or "injected" not in json.dumps(failed) or not isinstance(after, tuple):
        print(f"FAIL: a failed prompt read: {failed} and the request after it: {after}")
        bad += 1
    bad += queue(a.exe, a.capi)
    if not a.no_crowd:
        bad += crowd(a.exe, a.capi)
    for name, env in MODES.items():
        env = dict(env)
        args = env.pop("ARGS", "").split()
        got = []
        for exe in ([a.base] if a.base else []) + [a.exe]:
            s = Server(exe, a.capi, env, args if exe == a.exe else ())
            try:
                got.append(replies())
            finally:
                v = s.close()
            if v and exe == a.exe:
                print(f"FAIL: {v} engine contract violations ({name})")
                bad += 1
        diff = sum(x != y for x, y in zip(got[0], got[-1]))
        print(f"{name}: {len(got[-1])} replies, {diff} differ from base" if a.base else f"{name}: {len(got[-1])} replies")
        bad += diff
    print("ok" if not bad else f"{bad} problems")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

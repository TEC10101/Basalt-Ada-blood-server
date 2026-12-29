#!/usr/bin/env python3
"""Paired GPU benchmark of the staged server against the commit it started from. Needs the GPU to itself.

    python tools/gpu_abba.py                 build both, run the CPU gate, then Qwen4 and Muse Glimmer
    python tools/gpu_abba.py --only qwen4    one model
    python tools/gpu_abba.py --skip-build    reuse the staged binary from an earlier run

Serves on port 8089 with the installed basalt_capi.dll. Never writes basalt-blood.exe or basalt_capi.dll, and stops only
the servers it starts. Everything printed also goes to gpu-abba.log, and every sample to gpu-abba-results.log (JSON).
"""
import argparse, http.client, json, os, shutil, socket, statistics, subprocess, sys, tempfile, time, zipfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = os.path.dirname(REPO)
BASE_COMMIT = "6c612ef"
PORT = 8089
EXT = ".exe" if os.name == "nt" else ""
NEXT = os.path.join(REPO, "basalt-blood-next" + EXT)
BASE = os.path.join(REPO, "basalt-blood-gpubase" + EXT)
LOG = os.path.join(REPO, "gpu-abba.log")
RESULTS = os.path.join(REPO, "gpu-abba-results.log")

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["title", "summary", "steps", "tags"], "properties": {
    "title": {"type": "string"}, "summary": {"type": "string"}, "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 6},
    "steps": {"type": "array", "minItems": 5, "maxItems": 8, "items": {"type": "object", "additionalProperties": False,
              "required": ["name", "detail", "minutes"], "properties": {
                  "name": {"type": "string"}, "detail": {"type": "string"}, "minutes": {"type": "integer"}}}}}}


sys.stdout.reconfigure(errors="replace")


def say(*a):
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8", errors="replace") as f:
        f.write(line + "\n")


def run(cmd, cwd=REPO):
    say("$", " ".join(cmd))
    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for raw in p.stdout:
        say(raw.decode("utf-8", "replace").rstrip())
    if p.wait() != 0:
        raise SystemExit(say(f"FAILED (exit {p.returncode}): {' '.join(cmd)}") or 1)


def build_base():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        z = os.path.join(d, "base.zip")
        run(["git", "archive", "--format=zip", "-o", z, BASE_COMMIT])
        src = os.path.join(d, "src")
        with zipfile.ZipFile(z) as f:
            f.extractall(src)
        run(["blood", "build", "basalt_blood.main", "--opt", "3", "--lto", "full", "-o", BASE], cwd=src)


def build_next():
    shell = shutil.which("pwsh") or shutil.which("powershell")
    run([shell, "-NoProfile", "-File", os.path.join(REPO, "tools", "build-next.ps1"), "-Baseline", BASE])


def models(a):
    m = os.path.join(PARENT, "Basalt-Ada", "models")
    return {
        "qwen4": (32768, ["--model", os.path.join(m, "Qwen4-35B-A3B-NVFP4.basalt"), "--max-context", "32768", "--kv", "int8", "--ple-io", "direct",
                          "--expert-cache", "0", "--vram-reserve-mib", "700", "--spec", "0", "--resident-experts"]),
        "muse": (262144, ["--model", os.path.join(m, "Muse-Glimmer-1.5-30B-STQ-2.50bpw-Attn3.00.basalt"), "--max-context", "262144", "--kv", "int8",
                          "--vram-reserve-mib", "300", "--spec", "16", "--no-resident-experts", "--ablate",
                          os.path.join(m, "muse-glimmer-1.5-abliteration", "abliteration_edit.safetensors")]),
    }


def listening(port):
    try:
        socket.create_connection(("127.0.0.1", port), 0.3).close()
        return True
    except OSError:
        return False


def gpu_mib():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        return [int(x) for x in o.splitlines()[0].split(",")]
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


class Server:
    def __init__(self, exe, args, capi):
        env = dict(os.environ)
        env["PATH"] = os.pathsep.join([os.path.dirname(capi), os.path.join(PARENT, "Basalt-Ada", "bin"), env.get("PATH", "")])
        self.t0 = time.perf_counter()
        self.err = tempfile.TemporaryFile()
        self.p = subprocess.Popen([exe, "--port", str(PORT), "--host", "127.0.0.1", "--capi-dll", capi, *args], stdout=self.err, stderr=subprocess.STDOUT, env=env)
        while not listening(PORT):
            if self.p.poll() is not None or time.perf_counter() - self.t0 > 900:
                tail = self.tail()
                self.stop()
                raise RuntimeError("the server did not come up:\n" + tail)
            time.sleep(0.25)
        self.load_s = time.perf_counter() - self.t0

    def tail(self):
        self.err.seek(0)
        return self.err.read().decode("utf-8", "replace")[-2500:]

    def stop(self):
        if self.p.poll() is None:
            self.p.terminate()
        self.p.wait()
        for _ in range(120):
            if not listening(PORT):
                break
            time.sleep(0.25)
        time.sleep(2)


def ask(messages, n, **more):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=900)
    t = time.perf_counter()
    c.request("POST", "/v1/chat/completions", json.dumps(dict({"messages": messages, "max_tokens": n, "temperature": 0}, **more)))
    j = json.loads(c.getresponse().read())
    wall = (time.perf_counter() - t) * 1e3
    c.close()
    if "choices" not in j:
        raise RuntimeError(json.dumps(j)[:500])
    x = j["choices"][0]
    return {"wall": wall, "text": x["message"].get("content") or "", "reasoning": x["message"].get("reasoning_content") or "", "finish": x["finish_reason"],
            "tokens": j["usage"]["completion_tokens"], "prompt": j["usage"]["prompt_tokens"], "timings": j.get("timings") or {}}


def stream_first(messages, n, leave_after=None):
    """ms until the first generated text is on the wire, and until the reply ends."""
    body = json.dumps({"messages": messages, "max_tokens": n, "temperature": 0, "stream": True}).encode()
    s = socket.create_connection(("127.0.0.1", PORT), 900)
    t = time.perf_counter()
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
    if leave_after is not None:
        time.sleep(leave_after)
        s.close()
        return None
    first = None
    while True:
        x = s.recv(65536)
        if not x:
            break
        if first is None and b'content":"' in x.replace(b'"content":""', b""):
            first = (time.perf_counter() - t) * 1e3
    s.close()
    end = (time.perf_counter() - t) * 1e3
    return (end if first is None else first), end


def filler(tag, lines):
    return "\n".join(f"{tag} {i}: let value_{i * 7 % 1000} = lookup(table_{i % 13}, key_{i * 31 % 9973}) + {i * i % 8191};" for i in range(lines))


def user(t):
    return [{"role": "user", "content": t}]


def workload(ctx):
    out = {}
    put = lambda k, v: out.setdefault(k, []).append(v)
    ask(user("Say hello."), 48)
    # Lines -> tokens, so prompt sizes hold for either tokenizer.
    a = ask(user(filler("probe", 40)), 1)["prompt"]
    b = ask(user(filler("probe", 120)), 1)["prompt"]
    lines = lambda tokens: int(tokens / ((b - a) / 80))
    cps = lambda r: r["timings"].get("predicted_per_second") or r["tokens"] / (r["wall"] - (r["timings"].get("prompt_ms") or 0)) * 1e3

    for i, topic in enumerate(("how a bicycle stays upright", "why the sky is blue", "how bread rises")):
        r = ask(user(f"Explain {topic} in a few paragraphs."), 400, reasoning_effort="none")
        put("prose tok/s", cps(r)); put("_prose", r["text"])
    for i, topic in enumerate(("bake sourdough bread", "repot a houseplant", "tune a guitar")):
        r = ask(user(f"Write a plan to {topic} as JSON."), 500, reasoning_effort="none", response_format={"type": "json_schema", "json_schema": {"name": "plan", "schema": SCHEMA}})
        put("structured tok/s", cps(r)); put("_json", r["text"])
        if r["finish"] == "stop":
            try:
                json.loads(r["text"])
            except ValueError:
                put("_invalid_json", r["text"])
    for i in range(3):
        put("short prompt, first token on wire ms", stream_first(user(f"Question {i}: name three rivers and describe them."), 200)[0])
    for i in range(2):
        r = ask(user(filler(f"cold{i}", lines(20000)) + "\nReply with OK."), 1)
        put("20K cold prompt tok/s", r["prompt"] / (r["timings"].get("prompt_ms") or r["wall"]) * 1e3)
        put("20K cold prompt, 1 token, total ms", r["wall"])
    chat = user(filler("chat", lines(6000)) + "\nSummarize this in one sentence.")
    r = ask(chat, 60, reasoning_effort="none")
    chat += [{"role": "assistant", "content": r["text"]}] + user("Now in five words.")
    put("follow-up turn on 6K, 1 token, total ms", ask(chat, 1, reasoning_effort="none")["wall"])
    shared = [{"role": "system", "content": filler("rules", lines(6000))}]
    for i in range(4):
        r = ask(shared + user(f"Task {i}: reply with OK."), 1)
        put("new chat on shared 6K, 1 token, total ms", r["wall"]) if i >= 2 else None
        time.sleep(12 if i < 3 else 0)
    stream_first(user(filler("left", lines(26000))), 1, leave_after=0.4)
    put("request behind an aborted 26K prompt ms", stream_first(user("Say hi."), 1)[0])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=["qwen4", "muse"])
    p.add_argument("--skip-build", action="store_true")
    p.add_argument("--rounds", type=int, default=1, help="mirrored rounds (A B C C B A) per model")
    p.add_argument("--capi-dll", default=os.path.join(PARENT, "Basalt-Ada-capi", "bin", "basalt_capi.dll"))
    a = p.parse_args()
    say(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} gpu_abba {' '.join(sys.argv[1:])}")
    for port in (8084, PORT):
        if listening(port):
            raise SystemExit(say(f"port {port} is in use: stop that server first") or 1)
    if not a.skip_build or not os.path.exists(BASE):
        build_base()
    if not a.skip_build:
        build_next()
    say("GPU memory used/total MiB:", gpu_mib())
    failed = False
    for name, (ctx, args) in models(a).items():
        if a.only and a.only != name:
            continue
        # The third arm is the prompt-reading mode this model does not use by default.
        stride = "8192" if name == "qwen4" else "0"
        arms = {"base": (BASE, []), "next": (NEXT, []), f"next, stride {stride}": (NEXT, ["--prefill-stride", stride])}
        got = {k: {} for k in arms}
        for arm in (list(arms) + list(arms)[::-1]) * a.rounds:
            exe, extra = arms[arm]
            say(f"-- {name}: {arm}")
            s = None
            try:
                s = Server(exe, args + extra, a.capi_dll)
                w = workload(ctx)
                w["VRAM MiB"] = [(gpu_mib() or [0])[0]]
                w["load s"] = [s.load_s]
                for k, v in w.items():
                    got[arm].setdefault(k, []).extend(v)
                with open(RESULTS, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"model": name, "arm": arm, "samples": w}) + "\n")
                say("   " + "; ".join(f"{k} {statistics.median(v):.1f}" for k, v in w.items() if k[0] != "_"))
            except Exception as e:  # one arm failing should not cost the others' results
                failed = True
                say(f"   FAILED: {type(e).__name__}: {e}")
                if s:
                    say(s.tail())
            finally:
                if s:
                    s.stop()
        say(f"\n{name:44s}" + "".join(f"{k:>20s}" for k in arms))
        for k in got["base"] or got["next"]:
            if k[0] != "_":
                say(f"{k:44s}" + "".join(f"{statistics.median(got[x][k]):20.1f}" if k in got[x] else f"{'-':>20s}" for x in arms))
        for k in ("_prose", "_json"):
            for arm in list(arms)[1:]:
                x, y = got["base"].get(k, []), got[arm].get(k, [])
                say(f"{k[1:]}: {arm} equals base in {sum(i == j for i, j in zip(x, y))} of {len(x)} (base against its own second run: {sum(i == j for i, j in zip(x[:3], x[3:6]))} of 3)")
        for arm in arms:
            if got[arm].get("_invalid_json"):
                failed = True
                say(f"INVALID JSON from {arm}: {len(got[arm]['_invalid_json'])}")
        say("")
    say("GPU memory used/total MiB:", gpu_mib())
    if not failed:
        os.remove(BASE)
    say("DONE with failures" if failed else "DONE")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

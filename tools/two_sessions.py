#!/usr/bin/env python3
"""Is running two requests at once worth it on this card? Measures basalt_capi.dll directly; changes nothing.

    python tools/two_sessions.py [--only qwen4|muse]

Stop the server first: this loads the model four times (one session, two, two, one). Results also go to two-sessions.log.

    one at a time    what the server does today, with one session loaded
    second slot      the same single reply with room for two sessions: what a lone request pays for that room
    taking turns     two replies, a window each in turn: no faster in total, but neither waits for the other to end
    batched          two replies in one pass over the weights

Muse Glimmer's drafter only hands out trees one session at a time, and a batch reads a tree as a plain line, so its batched
figure is a floor: the DLL would have to export the engine's draft_batch for the real one.
"""
import argparse, ctypes as C, json, os, statistics, subprocess, sys, time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "tools"))
sys.dont_write_bytecode = True

I32, U32, I64, U64, F32, F64, S = C.c_int32, C.c_uint32, C.c_int64, C.c_uint64, C.c_float, C.c_double, C.c_char


class LoadOpts(C.Structure):
    _fields_ = [("struct_size", U32), ("flags", U32), ("max_context", I64), ("kv_resident", I64), ("kv_floor", I64), ("resident_budget_bytes", U64),
                ("max_sessions", I32), ("spec", I32), ("vram_reserve_mib", I32), ("expert_cache", I32), ("pool_workers", I32), ("peer_reserve_mib", I32),
                ("draft_experts", I32), ("reserved0", I32), ("kv_format", S * 32), ("gpu_spec", S * 64), ("gpu_mode", S * 32), ("gpu_share", S * 64),
                ("ple_io", S * 16), ("expert_profile", S * 512), ("profile_dir", S * 512), ("ablate_file", S * 512)]


class Desc(C.Structure):
    _fields_ = [("struct_size", U32), ("capabilities", U32)] + [(k, I64) for k in (
        "n_layers", "n_embd", "n_vocab", "n_expert", "n_expert_used", "n_ff_exp", "n_expert_shared", "context_length", "max_context")] + [
        ("max_sessions", I32), ("max_window", I32), ("batch_rows", I32), ("reserved0", I32), ("arch", S * 64), ("model_name", S * 128), ("quant", S * 64), ("chat_format", S * 64)]


class Vram(C.Structure):
    _fields_ = [("struct_size", U32), ("device_index", I32), ("vram_free_bytes", U64), ("vram_total_bytes", U64), ("kv_mapped_bytes", U64), ("kv_unmapped_bytes", U64),
                ("expert_vram_bytes", U64), ("expert_vram_slots", I64), ("ram_total_bytes", U64), ("ram_available_bytes", U64), ("kv_ceiling_positions", I64)]


class Sampler(C.Structure):
    _fields_ = [("struct_size", U32), ("flags", U32), ("seed", U64), ("counter", U64), ("top_k", I32), ("top_p", F32), ("min_p", F32), ("temperature", F32),
                ("think_temperature", F32), ("think_close_id", I32), ("think_close_seq", I32 * 4), ("think_close_seq_n", I32), ("min_keep", I32)] + [(k, F32) for k in (
                    "tfs_z", "typical_p", "top_a", "xtc_prob", "xtc_thresh", "dyna_low", "dyna_high", "dyna_exp", "smooth_factor", "smooth_curve")] + [
                ("penalty_last_n", I32), ("penalty_repeat", F32), ("penalty_freq", F32), ("penalty_present", F32)]


class DecodeOut(C.Structure):
    _fields_ = [("struct_size", U32), ("n_accepted", I32), ("n_emitted", I32), ("tree_accepted", I32), ("grammar_resampled", I32), ("flags", U32), ("window_ms", F64), ("capture_ms", F64)]


AUTO_SPEC, RESERVE_GIVEN, GREEDY, DRAWN_DRAFTS, PARSE_SPECIAL = 4, 8, 1, 2, 1
TOPICS = ("how a bicycle stays upright", "why the sky is blue", "how bread rises", "how a suspension bridge carries its load")


def prompt(name, topic):
    ask = f"Explain {topic} in detail, in at least ten paragraphs."
    if name == "muse":
        return f"<|begin_of_text|><|start|>user<|message|>{ask}<|eot|><|start|>assistant to=user<|message|>"
    return f"<|im_start|>user\n{ask}<|im_end|>\n<|im_start|>assistant\n<think></think>"


def ram_available():
    if os.name != "nt":
        return next(int(x.split()[1]) * 1024 for x in open("/proc/meminfo") if x.startswith("MemAvailable"))

    class Mem(C.Structure):
        _fields_ = [("n", U32), ("load", U32)] + [(k, U64) for k in ("total", "avail", "a", "b", "c", "d", "e")]
    m = Mem(n=C.sizeof(Mem))
    C.windll.kernel32.GlobalMemoryStatusEx(C.byref(m))
    return m.avail


class Engine:
    def __init__(self, dll, args, sessions):
        self.d = C.CDLL(dll, winmode=0) if os.name == "nt" else C.CDLL(dll)
        self.d.basalt_last_error.restype = C.c_char_p
        opt = dict(zip(args, args[1:] + [""]))
        o = LoadOpts(struct_size=C.sizeof(LoadOpts), max_sessions=sessions, max_context=int(opt["--max-context"]), kv_format=opt["--kv"].encode(),
                     expert_cache=int(opt.get("--expert-cache", 0)), vram_reserve_mib=int(opt["--vram-reserve-mib"]), spec=int(opt["--spec"]),
                     ple_io=opt.get("--ple-io", "").encode(), ablate_file=opt.get("--ablate", "").encode())
        o.flags = RESERVE_GIVEN | (0 if o.spec else AUTO_SPEC)
        if "--resident-experts" in args:
            o.resident_budget_bytes = max(0, ram_available() - (6 << 30))
        self.m, self.s = C.c_void_p(), []
        t = time.perf_counter()
        self.ok(self.d.basalt_open_model(opt["--model"].encode(), C.byref(o), C.byref(self.m)))
        self.load_s = time.perf_counter() - t
        self.desc = Desc(struct_size=C.sizeof(Desc))
        self.ok(self.d.basalt_model_desc(self.m, C.byref(self.desc)))
        for _ in range(sessions):
            h = C.c_void_p()
            self.ok(self.d.basalt_session_create(self.m, C.byref(h)))
            self.s.append(h)
        self.greedy = Sampler()
        self.d.basalt_sampler_params_default.restype = None
        self.d.basalt_sampler_params_default(C.byref(self.greedy))
        self.greedy.flags, self.greedy.temperature = GREEDY, 0.0

    def ok(self, rc):
        if rc:
            raise RuntimeError(self.d.basalt_last_error().decode("utf-8", "replace") or f"error {rc}")

    def vram(self):
        v = Vram(struct_size=C.sizeof(Vram))
        self.ok(self.d.basalt_vram_stats(self.m, C.byref(v)))
        return {"used MiB": (v.vram_total_bytes - v.vram_free_bytes) >> 20, "expert slots": v.expert_vram_slots}

    def close(self):
        self.d.basalt_session_destroy.restype = self.d.basalt_close_model.restype = None
        for h in self.s:
            self.d.basalt_session_destroy(h)
        self.d.basalt_close_model(self.m)


class Reply:
    """One greedy reply on one session. `rows` is the widest window it may ask for."""

    def __init__(self, e, h, text, rows):
        self.e, self.h, self.rows, self.out, self.drafts, self.tree = e, h, max(1, rows), [], [], False
        raw, n = text.encode(), C.c_size_t()
        ids = (I32 * (len(raw) + 16))()
        e.ok(e.d.basalt_tokenize(e.m, raw, C.c_size_t(len(raw)), PARSE_SPECIAL, ids, C.c_size_t(len(ids)), C.byref(n)))
        self.pos, self.next = n.value - 1, ids[n.value - 1]
        e.ok(e.d.basalt_session_reset(h))
        e.ok(e.d.basalt_prefill_chunk(h, ids, I32(self.pos), I64(0), None, None, None, None, None))

    def window(self):
        return [self.next] + self.drafts

    def took(self, picks, n):
        """The window's first `n` picks stand; draft what follows them."""
        self.out += picks[:n]
        self.pos, self.next, self.drafts = self.pos + n, picks[n - 1], []

    def draft(self):
        """The drafter has one result buffer for all sessions, so each block is collected before the next one starts."""
        if self.rows < 2:
            return
        self.e.ok(self.e.d.basalt_session_draft_begin(self.h, I32(self.next), I64(self.pos), I32(self.rows - 1)))
        ids, conf, n = (I32 * 64)(), (F32 * 64)(), I32()
        self.e.ok(self.e.d.basalt_session_draft_end(self.h, ids, conf, 64, C.byref(n)))
        k = min(n.value, self.rows - 1)
        self.tree = k > 0 and conf[0] > 1.5
        if not self.tree:
            sure, reach = 1.0, 0
            while reach < k and sure * conf[reach] > 0.35:
                sure *= conf[reach]
                reach += 1
            k = reach
        self.drafts = list(ids[:k])

    def step(self):
        w, e = self.window(), self.e
        n, out, info = len(w), (I32 * len(w))(), DecodeOut(struct_size=C.sizeof(DecodeOut))
        e.ok(e.d.basalt_decode_window(self.h, (I32 * n)(*w), I32(n), I64(self.pos), C.byref(e.greedy), U32(DRAWN_DRAFTS if n > 1 else 0), out, I32(-1), None, C.byref(info)))
        self.took(list(out), info.n_emitted)
        self.draft()


def batch(e, rs):
    ws = [r.window() for r in rs]
    flat = [t for w in ws for t in w]
    k, out, infos = len(rs), (I32 * len(flat))(), (DecodeOut * len(rs))()
    for x in infos:
        x.struct_size = C.sizeof(DecodeOut)
    e.ok(e.d.basalt_decode_batch(e.m, (C.c_void_p * k)(*[r.h for r in rs]), (I32 * len(flat))(*flat), (I32 * k)(*map(len, ws)), (I64 * k)(*[r.pos for r in rs]),
                                 (Sampler * k)(*[e.greedy] * k), U32(DRAWN_DRAFTS if len(flat) > k else 0), I32(k), out, infos))
    at = 0
    for r, w, x in zip(rs, ws, infos):
        r.took(list(out[at:at + len(w)]), x.n_emitted)
        at += len(w)
    for r in rs:
        r.draft()


def timed(e, texts, tokens, rows, together=None):
    """Total tokens/s while every reply is still going."""
    rs = [Reply(e, h, t, rows) for h, t in zip(e.s, texts)]
    for r in rs:
        r.step()
    t0, start = time.perf_counter(), sum(len(r.out) for r in rs)
    while all(len(r.out) < tokens for r in rs):
        if together:
            together(e, rs)
        else:
            for r in rs:
                r.step()
    return (sum(len(r.out) for r in rs) - start) / (time.perf_counter() - t0)


def child(name, dll, args, sessions, tokens):
    free = ram_available()
    e = Engine(dll, args, sessions)
    window, out = e.desc.max_window, {"free RAM before MiB": free >> 20, "load s": e.load_s, "window": e.desc.max_window, "batch rows": e.desc.batch_rows}
    say = [prompt(name, t) for t in TOPICS]
    for t in say:
        timed(e, [t], 200, window)
    out.update(e.vram())
    share = max(1, min(window, (e.desc.batch_rows or 2 * window) // 2))
    arms = {"single": (1, window, None)}
    if sessions > 1:
        arms.update({"turns": (2, window, None), "batched": (2, share, batch), "batched, no drafts": (2, 1, batch)})
    # Round after round, so that a machine that speeds up or slows down does it to every arm.
    for k in range(4):
        for key, (n, rows, together) in arms.items():
            if isinstance(out.get(key), str):
                continue
            try:
                out.setdefault(key, []).append(timed(e, [say[(k + i) % len(say)] for i in range(n)], tokens, rows, together))
            except RuntimeError as err:
                out[key] = f"failed: {err}"
    out["after"] = e.vram()
    print("RESULT " + json.dumps(out), flush=True)
    e.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=["qwen4", "muse"])
    p.add_argument("--tokens", type=int, default=400)
    p.add_argument("--capi-dll", default=os.path.join(os.path.dirname(REPO), "Basalt-Ada-capi", "bin", "basalt_capi.dll"))
    p.add_argument("--child", nargs=2, help=argparse.SUPPRESS)
    a = p.parse_args()
    from gpu_abba import listening, models
    dll = os.path.abspath(a.capi_dll)
    if a.child:
        args = models(a)[a.child[0]][1]
        if a.child[0] == "muse":   # 256K plus a second session's buffers miss a 16 GiB card by 226 MiB
            args[args.index("--max-context") + 1] = "229376"
        return child(a.child[0], dll, args, int(a.child[1]), a.tokens)
    if listening(8084):
        raise SystemExit("The server is still running on port 8084. Stop it first: both would not fit on the card.")
    log = open(os.path.join(REPO, "two-sessions.log"), "a", encoding="utf-8")

    def say(*x):
        line = " ".join(str(y) for y in x)
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()
    say(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} two_sessions")
    env = dict(os.environ, PATH=os.pathsep.join([os.path.dirname(dll), os.path.join(os.path.dirname(REPO), "Basalt-Ada", "bin"), os.environ.get("PATH", "")]))
    failed = False
    for name in models(a):
        if a.only and a.only != name:
            continue
        got = {1: [], 2: []}
        for n in (1, 2, 2, 1):
            say(f"-- {name}: loading with room for {n} session{'s' * (n > 1)}")
            r = subprocess.run([sys.executable, os.path.abspath(__file__), "--child", name, str(n), "--tokens", str(a.tokens), "--capi-dll", dll],
                               env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            text = r.stdout.decode("utf-8", "replace")
            line = next((x for x in text.splitlines() if x.startswith("RESULT ")), None)
            if line is None:
                say("   FAILED:\n" + text[-2500:])
                failed = True
                continue
            got[n].append(json.loads(line[7:]))
            say("   " + line[7:])
        if not got[1] or not got[2]:
            continue
        mid = lambda n, k: statistics.median([v for x in got[n] if isinstance(x.get(k), list) for v in x[k]] or [0.0])
        one, room, turns, both, plain = mid(1, "single"), mid(2, "single"), mid(2, "turns"), mid(2, "batched"), mid(2, "batched, no drafts")
        say(f"\n{name:34s}{'tok/s in total':>16s}{'each reply':>12s}{'against today':>15s}")
        for label, v, k in (("one at a time (today)", one, 1), ("one, with room for two", room, 1), ("two, taking turns", turns, 2),
                            ("two, batched", both, 2), ("two, batched, no drafts", plain, 2)):
            say(f"{label:34s}" + (f"{v:16.1f}{v / k:12.1f}{100 * (v / one - 1):+14.0f}%" if v else f"{'failed':>16s}"))
        for k in ("used MiB", "expert slots", "window", "batch rows"):
            say(f"{k:34s}{got[1][0][k]:>16} with one slot, {got[2][0][k]} with two")
        failed |= not (turns and both)
        in_load = [statistics.median(x["batched"]) / statistics.median(x["single"]) for x in got[2] if isinstance(x.get("batched"), list)]
        say(f"{'batched against single, by load':34s}" + "  ".join(f"{x:.2f}x" for x in in_load) + "\n")
    say("DONE with failures" if failed else "DONE")
    return failed


if __name__ == "__main__":
    sys.exit(main())

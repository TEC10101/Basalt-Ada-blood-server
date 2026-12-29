/*
 * tools/mock/mock_capi.c - a CPU-only stand-in for basalt_capi.dll (ABI v1).
 *
 * Drives LiveEngine (ffi/basalt_capi.blood) without a GPU: a deterministic byte-level "model" whose pick at a position
 * is a pure function of the exact token history before it, plus a drafter that is right most of the time. A greedy
 * request must therefore produce the same text at every speculation width, and any slip in positions, commits, parking
 * or grammar handling changes the output. Calls the engine contract forbids fail with BASALT_ERR_INTERNAL.
 *
 * Build:  clang -O2 -shared -fPIC -I ../../../Basalt-Ada-capi/include mock_capi.c -o libmock_capi.so   (Linux)
 *         clang -O2 -shared -DBASALT_CAPI_BUILDING -I ..\..\..\Basalt-Ada-capi\include mock_capi.c -o mock_capi.dll
 *
 * Environment (all optional):
 *   MOCK_ARCH         qwen4exp | museglimmer | ...          (default qwen4exp)
 *   MOCK_WINDOW       verify window rows                     (default 8)
 *   MOCK_DECODE_US    GPU time of a one-row window           (default 0; each further row adds 14%)
 *   MOCK_DRAFT_US     GPU time of a draft block              (default 0)
 *   MOCK_DRAFT_ASYNC  1: draft_begin returns at once and draft_end waits (museglimmer); 0: draft_begin waits (qwen4exp)
 *   MOCK_DRAFT_TREE   1: drafts are a two-branch tree flagged by confidence 2.0 (museglimmer solo windows)
 *   MOCK_PREFILL_US   GPU time per prompt token              (default 0)
 *   MOCK_COPY_US      park / restore time per position       (default 0)
 *   MOCK_NOISE        percent of picks that leave the script (default 5)
 *   MOCK_STATS        file that receives the call counters when the model closes
 */
#define _CRT_SECURE_NO_WARNINGS
#include "basalt/capi/basalt_capi.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
static double now_us(void) { LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c); return 1e6 * (double) c.QuadPart / (double) f.QuadPart; }
#else
#include <time.h>
static double now_us(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return 1e6 * (double) t.tv_sec + 1e-3 * (double) t.tv_nsec; }
#endif

enum { MAX_CTX = 262144, N_SPECIAL = 13, N_VOCAB = 256 + N_SPECIAL };
static const char* const SPECIAL[N_SPECIAL] = {
    "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
    "<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|begin_of_text|>", "<|end_of_text|>"};

struct BasaltModel { int in_use; };
struct BasaltParkHandle { int64_t n; int32_t* hist; };
struct BasaltSession {
    BasaltModel* model;
    int32_t* hist;
    int64_t pos;            /* committed positions */
    int pending, n_win;     /* an uncommitted window */
    int64_t win_pos;
    int64_t cap_hist;
    long win_id;            /* the window it was last part of */
    int32_t win_in[64], win_out[64];
    int win_tree;
    int loan;               /* a prompt read is open (BASALT_PREFILL_MORE): its buffers are lent from the expert cache */
    int64_t backed;         /* positions with KV cells */
    int drafting, n_draft, tree;
    double draft_done_us;
    int32_t draft[64];
    float conf[64];
    uint32_t* mask;
};

static struct {
    long tokenize, tokenize_bytes, prefill_calls, prefill_tokens, prefill_cancelled, decode, rows, emitted, resampled, set_mask,
        draft_begin, draft_end, reset, reset_keep, park, restore, parked_positions, violations;
} S;
static char g_err[256];
static int cfg_window = 8, cfg_async, cfg_tree, cfg_noise = 5, cfg_experts, cfg_fail_read, reads;
static double cfg_decode, cfg_draft, cfg_prefill, cfg_copy;
static const char* cfg_arch = "qwen4exp";
static struct BasaltModel g_model;
enum { MOCK_SLOTS = 8 };
static struct BasaltSession g_sess[MOCK_SLOTS];
static int cfg_sessions = 1, n_sess;
static long win_ids; static int win_sessions;   /* the last window, and how many sessions ran in it */
static long cfg_kv_cells, batches;
static const struct BasaltSession* last_draft;   /* the drafter has one result buffer: the last launch owns it */

static int env_int(const char* k, int d) { const char* v = getenv(k); return v && *v ? atoi(v) : d; }
static void busy_until(double t) { while (now_us() < t) {} }
static void busy(double us) { if (us > 0) busy_until(now_us() + us); }
static int32_t fail(int32_t rc, const char* why) { snprintf(g_err, sizeof g_err, "%s", why); if (rc == BASALT_ERR_INTERNAL) { ++S.violations; fprintf(stderr, "mock: contract violation: %s\n", why); } return rc; }

/* ---- the model ---- */
static uint64_t mix(uint64_t x) { x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ull; return x ^ (x >> 33); }
static const char* const THOUGHT = "Let me check.";
static const char* const PROSE = "The quick brown fox jumps over the lazy dog, twice. The quick brown fox jumps over the lazy dog, twice. \xe6\x97\xa5\xe6\x9c\xac ok. ";
static const char* const JSON_REPLY = "{\"name\": \"basalt\", \"count\": 42, \"tags\": [\"fast\", \"small\", \"fast\", \"small\"], \"nested\": {\"ok\": true, \"ratio\": 0.5}, \"note\": \"the quick brown fox jumps over the lazy dog\"}";

/* The reply follows a script from the last <think> or </think> on. It is read against what was actually generated, so a
   token that left the script (noise, a masked draw) costs its place in it and not the rest of the reply. */
static int32_t script_at(const int32_t* h, int64_t n) {
    int64_t from = n;
    while (from > 0 && h[from - 1] != 259 && h[from - 1] != 260 && h[from - 1] != 256) --from;
    const int thinking = from > 0 && h[from - 1] == 259;
    int json = 0;
    for (int64_t i = 0; i + 3 < from && !json; ++i) json = h[i] == 'j' && h[i + 1] == 's' && h[i + 2] == 'o' && h[i + 3] == 'n';
    const char* s = thinking ? THOUGHT : json ? JSON_REPLY : PROSE;
    const int64_t len = (int64_t) strlen(s), end = thinking || json ? len : 4 * len;
    int64_t at = 0;
    for (int64_t i = from; i < n; ++i) at += at + 1 < end && h[i] != (unsigned char) s[at % len] && h[i] == (unsigned char) s[(at + 1) % len] ? 2 : 1;
    return at < end ? (unsigned char) s[at % len] : thinking ? 260 : 257;
}
static uint64_t tail_hash(const int32_t* h, int64_t n) {
    uint64_t x = (uint64_t) n * 0x9E3779B97F4A7C15ull;
    for (int64_t i = n > 6 ? n - 6 : 0; i < n; ++i) x = mix(x ^ (uint32_t) h[i]);
    return x;
}
static int32_t pick(const int32_t* h, int64_t n, const uint32_t* mask) {
    int32_t t = script_at(h, n);
    const uint64_t x = tail_hash(h, n);
    if (t < 256 && t != 257 && (int) (x % 100) < cfg_noise) t = (int32_t) (32 + (x >> 8) % 90);
    if (mask == NULL || (mask[t >> 5] >> (t & 31) & 1u)) return t;
    t = script_at(h, n);   /* the noise was refused: the next best is what the text called for */
    if (mask[t >> 5] >> (t & 31) & 1u) return t;
    int32_t best = -1; uint64_t bs = 0;
    for (int32_t v = 0; v < N_VOCAB; ++v) {
        if (!(mask[v >> 5] >> (v & 31) & 1u)) continue;
        const uint64_t sc = mix(x ^ (uint64_t) v * 0x632BE59BD9B4E019ull) >> 1;
        if (best < 0 || sc > bs) { best = v; bs = sc; }
    }
    return best;
}

/* ---- lifecycle ---- */
BASALT_CAPI_EXPORT uint32_t basalt_capi_abi_version(void) { return BASALT_CAPI_ABI_VERSION; }
BASALT_CAPI_EXPORT const char* basalt_capi_engine_version(void) { return "mock"; }
BASALT_CAPI_EXPORT const char* basalt_last_error(void) { return g_err; }
BASALT_CAPI_EXPORT int32_t basalt_open_model(const char* path, const BasaltLoadOpts* o, BasaltModel** out) {
    (void) path;
    if (o == NULL || o->struct_size != sizeof *o) return fail(BASALT_ERR_INVALID_ARG, "load opts");
    if (getenv("MOCK_ARCH")) cfg_arch = getenv("MOCK_ARCH");
    cfg_window = env_int("MOCK_WINDOW", 8); cfg_decode = env_int("MOCK_DECODE_US", 0); cfg_draft = env_int("MOCK_DRAFT_US", 0);
    cfg_async = env_int("MOCK_DRAFT_ASYNC", 0); cfg_tree = env_int("MOCK_DRAFT_TREE", 0); cfg_prefill = env_int("MOCK_PREFILL_US", 0);
    cfg_copy = env_int("MOCK_COPY_US", 0); cfg_noise = env_int("MOCK_NOISE", 5);
    cfg_experts = env_int("MOCK_EXPERTS", 128); cfg_fail_read = env_int("MOCK_FAIL_READ", 0); cfg_kv_cells = env_int("MOCK_KV_CELLS", 0);
    if (o->spec == 1) cfg_window = 1;
    cfg_sessions = o->max_sessions > 1 ? o->max_sessions : 1;
    if (cfg_sessions > MOCK_SLOTS) return fail(BASALT_ERR_INVALID_ARG, "max_sessions exceeds model limit");
    fprintf(stderr, "mock: kv_resident=%lld kv_floor=%lld pool_workers=%d draft_experts=%d expert_profile=%s\n",
            (long long) o->kv_resident, (long long) o->kv_floor, o->pool_workers, o->draft_experts, o->expert_profile);
    *out = &g_model;
    return BASALT_OK;
}
BASALT_CAPI_EXPORT void basalt_close_model(BasaltModel* m) {
    (void) m;
    FILE* f = getenv("MOCK_STATS") ? fopen(getenv("MOCK_STATS"), "w") : NULL;
    if (f == NULL) return;
    fprintf(f, "{\"tokenize\":%ld,\"tokenize_bytes\":%ld,\"prefill_calls\":%ld,\"prefill_tokens\":%ld,\"prefill_cancelled\":%ld,\"decode\":%ld,"
            "\"rows\":%ld,\"emitted\":%ld,\"resampled\":%ld,\"set_mask\":%ld,\"draft_begin\":%ld,\"draft_end\":%ld,\"reset\":%ld,"
            "\"reset_keep\":%ld,\"park\":%ld,\"restore\":%ld,\"parked_positions\":%ld,\"batches\":%ld,\"violations\":%ld}\n",
            S.tokenize, S.tokenize_bytes, S.prefill_calls, S.prefill_tokens, S.prefill_cancelled, S.decode, S.rows, S.emitted, S.resampled,
            S.set_mask, S.draft_begin, S.draft_end, S.reset, S.reset_keep, S.park, S.restore, S.parked_positions, batches, S.violations);
    fclose(f);
}
BASALT_CAPI_EXPORT int32_t basalt_model_desc(const BasaltModel* m, BasaltModelDesc* d) {
    (void) m; memset(d, 0, sizeof *d); d->struct_size = sizeof *d; d->capabilities = BASALT_CAP_DRAFTER | BASALT_CAP_RESAMPLE | BASALT_CAP_PARK;
    d->n_layers = 2; d->n_expert = cfg_experts; d->n_embd = 8; d->n_vocab = N_VOCAB; d->max_context = MAX_CTX; d->context_length = MAX_CTX; d->max_sessions = cfg_sessions; d->batch_rows = cfg_sessions > 1 ? 2 * cfg_window : 0;
    d->max_window = cfg_window; snprintf(d->arch, sizeof d->arch, "%s", cfg_arch); snprintf(d->model_name, sizeof d->model_name, "mock");
    snprintf(d->chat_format, sizeof d->chat_format, "%s", strcmp(cfg_arch, "qwen4exp") ? cfg_arch : "qwen4"); return BASALT_OK;
}
BASALT_CAPI_EXPORT int32_t basalt_trim_memory(BasaltModel* m, uint32_t f, int64_t* a, int64_t* b) { (void) m; (void) f; if (a) *a = 0; if (b) *b = 0; return BASALT_OK; }
BASALT_CAPI_EXPORT int32_t basalt_vram_stats(const BasaltModel* m, BasaltVramStats* s) { (void) m; memset(s, 0, sizeof *s); s->struct_size = sizeof *s; s->kv_ceiling_positions = -1; return BASALT_OK; }

/* ---- sessions ---- */
static void need(BasaltSession* s, int64_t n) { if (n > s->cap_hist) { s->cap_hist = n * 2 + 4096; s->hist = realloc(s->hist, (size_t) s->cap_hist * sizeof(int32_t)); } }
BASALT_CAPI_EXPORT int32_t basalt_session_create(BasaltModel* m, BasaltSession** out) {
    if (n_sess >= cfg_sessions) return fail(BASALT_ERR_REFUSED, "all model session slots are currently in use");
    BasaltSession* s = &g_sess[n_sess++];
    memset(s, 0, sizeof *s); s->model = m; s->win_tree = -1; need(s, 4096); *out = s; return BASALT_OK;
}
BASALT_CAPI_EXPORT void basalt_session_destroy(BasaltSession* s) { (void) s; }
static int32_t settled(BasaltSession* s, const char* who) {
    static char m[128];
    if (s->pending) { snprintf(m, sizeof m, "%s with an uncommitted window", who); return fail(BASALT_ERR_INTERNAL, m); }
    if (s->drafting) { snprintf(m, sizeof m, "%s with a draft in flight", who); return fail(BASALT_ERR_INTERNAL, m); }
    return BASALT_OK;
}
/* Elastic KV (qwen4exp): cells grow only while no prompt loan is out. */
static int32_t kv_back(BasaltSession* s, int64_t n) {
    if (n <= s->backed) return BASALT_OK;
    if (s->loan) return fail(BASALT_ERR_INTERNAL, "elastic KV: a prompt's loan is still out");
    int64_t all = n - s->backed;
    for (int i = 0; i < n_sess; ++i) all += g_sess[i].backed;
    if (cfg_kv_cells && all > cfg_kv_cells) { snprintf(g_err, sizeof g_err, "KV pool full"); return BASALT_ERR_REFUSED; }
    s->backed = n; return BASALT_OK;
}
static void clear_sess(BasaltSession* s) { s->pos = 0; s->backed = 0; s->pending = 0; s->n_draft = 0; free(s->mask); s->mask = NULL; }
BASALT_CAPI_EXPORT int32_t basalt_session_reset(BasaltSession* s) { int32_t r = settled(s, "session_reset"); if (r) return r; ++S.reset; clear_sess(s); return BASALT_OK; }
#ifndef MOCK_WITHOUT_KEEP
BASALT_CAPI_EXPORT int32_t basalt_session_reset_keep(BasaltSession* s, int64_t keep) {
    int32_t r = settled(s, "session_reset_keep"); if (r) return r;
    if (keep < 1) return fail(BASALT_ERR_INVALID_ARG, "keep_positions must be >= 1");
    ++S.reset_keep; clear_sess(s); return BASALT_OK;
}
#endif
BASALT_CAPI_EXPORT int32_t basalt_session_park(BasaltSession* s, uint32_t f, BasaltParkHandle** out) {
    int32_t r = settled(s, "session_park"); (void) f; if (r) return r;
    if (s->pos <= 0) return fail(BASALT_ERR_INVALID_ARG, "cannot park an empty session");
    ++S.park; S.parked_positions += (long) s->pos; busy(cfg_copy * (double) s->pos);
    BasaltParkHandle* p = malloc(sizeof *p); p->n = s->pos; p->hist = malloc((size_t) p->n * sizeof(int32_t)); memcpy(p->hist, s->hist, (size_t) p->n * sizeof(int32_t)); *out = p; return BASALT_OK;
}
BASALT_CAPI_EXPORT int32_t basalt_session_restore(BasaltSession* s, const BasaltParkHandle* p) {
    int32_t r = settled(s, "session_restore"); if (r) return r;
    if ((r = kv_back(s, p->n))) return r;
    ++S.restore; busy(cfg_copy * (double) p->n); need(s, p->n); memcpy(s->hist, p->hist, (size_t) p->n * sizeof(int32_t)); s->pos = p->n; return BASALT_OK;
}
BASALT_CAPI_EXPORT void basalt_park_release(BasaltParkHandle* p) { if (p) { free(p->hist); free(p); } }
BASALT_CAPI_EXPORT int32_t basalt_session_stats(const BasaltSession* s, BasaltSessionStats* o) { memset(o, 0, sizeof *o); o->struct_size = sizeof *o; o->max_window = cfg_window; o->position = s->pos; o->max_context = MAX_CTX; o->running_state_bytes = 64; return BASALT_OK; }

/* ---- prefill, decode, drafts ---- */
BASALT_CAPI_EXPORT void basalt_sampler_params_default(BasaltSamplerParams* p) { memset(p, 0, sizeof *p); p->struct_size = sizeof *p; p->top_k = 20; p->top_p = .95f; p->temperature = 1; p->think_temperature = -1; p->think_close_id = -1; p->min_keep = 1; p->dyna_exp = 1; p->smooth_curve = 1; p->penalty_repeat = 1; }
BASALT_CAPI_EXPORT int32_t basalt_prefill_chunk(BasaltSession* s, const int32_t* t, int32_t n, int64_t pos, const BasaltPrefillOpts* o, BasaltProgressCb cb, void* ud, volatile int32_t* cancel, int32_t* done) {
    int32_t r = settled(s, "prefill_chunk"); if (r) return r;
    if (done) *done = 0;
    if (n == 0) { if (!o || !(o->flags & BASALT_PREFILL_MORE)) s->loan = 0; return BASALT_OK; }
    if (pos != s->pos) return fail(BASALT_ERR_INTERNAL, "prefill away from the session's position");
    if (pos + n > MAX_CTX) return fail(BASALT_ERR_REFUSED, "prefill exceeds max_context");
    if (o && o->total_tokens < n) return fail(BASALT_ERR_INTERNAL, "total_tokens below this chunk");
    if ((r = kv_back(s, pos + n))) {
        if (n > 512) { need(s, pos + 512); s->pos = pos + 512; }   /* chunks read before the refusal stay in the state */
        return r;
    }
    ++win_ids;
    s->loan = o && (o->flags & BASALT_PREFILL_MORE) && !(o->flags & BASALT_PREFILL_BETWEEN);
    if (cfg_fail_read && ++reads == cfg_fail_read) { s->loan = 1; fprintf(stderr, "mock: read failure injected\n"); snprintf(g_err, sizeof g_err, "injected read failure"); return BASALT_ERR_INTERNAL; }
    ++S.prefill_calls; need(s, pos + n);
    for (int32_t i = 0; i < n;) {
        if (cancel && *cancel) { ++S.prefill_cancelled; return fail(BASALT_ERR_CANCELLED, "prefill cancelled"); }
        int32_t k = n - i < 512 ? n - i : 512;
        busy(cfg_prefill * k); memcpy(s->hist + pos + i, t + i, (size_t) k * sizeof(int32_t)); i += k; s->pos = pos + i; S.prefill_tokens += k;
        if (done) *done = i;
        if (cb) cb(pos + i, pos + (o ? o->total_tokens : n), ud);
    }
    return BASALT_OK;
}
static int32_t commit(BasaltSession* s, int32_t kept) {
    if (!s->pending) return fail(BASALT_ERR_INTERNAL, "commit without a window");
    if (kept < 1 || kept > s->n_win) return fail(BASALT_ERR_INTERNAL, "kept rows outside the window");
    need(s, s->win_pos + kept);
    s->hist[s->win_pos] = s->win_in[0];
    for (int i = 1; i < kept; ++i) {
        /* a kept draft row ran on the pick before it, or the state it leaves is of another sequence */
        if (s->win_tree < 0 && s->win_in[i] != s->win_out[i - 1]) return fail(BASALT_ERR_INTERNAL, "kept a row past a rejected draft");
        s->hist[s->win_pos + i] = s->win_out[i - 1];
    }
    s->pos = s->win_pos + kept; s->pending = 0; S.emitted += kept; return BASALT_OK;
}
static const int32_t* row_hist(BasaltSession* s, int row) {   /* the history row `row` of the pending window ran on */
    need(s, s->win_pos + row + 1);
    s->hist[s->win_pos] = s->win_in[0];
    for (int i = 1; i <= row; ++i) s->hist[s->win_pos + i] = s->win_tree >= 0 ? s->win_out[i - 1] : s->win_in[i];
    return s->hist;
}
BASALT_CAPI_EXPORT int32_t basalt_session_resample_row(BasaltSession* s, int32_t row, const uint32_t* m, size_t w, int32_t* out) {
    if (!s->pending) return fail(BASALT_ERR_INTERNAL, "resample_row after the commit");
    if (row < 0 || row >= s->n_win || (m && w < (N_VOCAB + 31) / 32)) return fail(BASALT_ERR_INVALID_ARG, "resample_row arguments");
    ++S.resampled;
    const int32_t t = pick(row_hist(s, row), s->win_pos + row + 1, m);
    if (t < 0) return fail(BASALT_ERR_REFUSED, "grammar mask allows no valid token");
    *out = t; s->win_out[row] = t; return BASALT_OK;
}
static void fill_lp(BasaltLogprobRow* o, int32_t n, const int32_t* p, int32_t k) {
    memset(o, 0, (size_t) n * sizeof *o);
    for (int i = 0; i < n; ++i) { o[i].token_id = p[i]; o[i].token_logprob = -0.25f; o[i].top_count = k > 0 ? 1 : 0; o[i].top_ids[0] = p[i]; o[i].top_logprobs[0] = -0.25f; }
}
BASALT_CAPI_EXPORT int32_t basalt_session_row_logprobs(BasaltSession* s, int32_t r0, int32_t n, const int32_t* p, int32_t k, BasaltLogprobRow* o) {
    if (!s->pending) return fail(BASALT_ERR_INTERNAL, "row_logprobs after the commit");
    if (r0 + n > s->n_win) return fail(BASALT_ERR_INVALID_ARG, "row_logprobs rows");
    fill_lp(o, n, p, k); return BASALT_OK;
}
BASALT_CAPI_EXPORT int32_t basalt_decode_window(BasaltSession* s, const int32_t* t, int32_t n, int64_t pos, const BasaltSamplerParams* sp, uint32_t f, int32_t* out, int32_t lp, BasaltLogprobRow* lo, BasaltDecodeOut* oi) {
    int32_t r = settled(s, "decode_window"); (void) sp; if (r) return r;
    if (pos != s->pos) return fail(BASALT_ERR_INTERNAL, "decode away from the session's position");
    if (n < 1 || n > cfg_window) return fail(BASALT_ERR_INTERNAL, "window wider than max_window");
    if ((r = kv_back(s, pos + n))) return r;
    const int tree = n > 1 && s->tree && (f & BASALT_DECODE_DRAWN_DRAFTS);
    if (tree && (n > s->n_draft + 1 || memcmp(t + 1, s->draft, (size_t) (n - 1) * 4))) return fail(BASALT_ERR_INTERNAL, "a tree window whose rows are not the drafter's first nodes");
    const double t0 = now_us();
    s->win_id = ++win_ids; win_sessions = 1;
    ++S.decode; S.rows += n; s->pending = 1; s->n_win = n; s->win_pos = pos; s->win_tree = -1; memcpy(s->win_in, t, (size_t) n * 4);
    int a = 0;
    if (tree) {   /* nodes: [wrong sibling of row 1, then the chain] */
        s->win_tree = 0;
        s->win_out[0] = pick(row_hist(s, 0), pos + 1, NULL);
        for (int node = 2; node < n && t[node] == s->win_out[a]; ++node) { ++a; s->win_out[a] = pick(row_hist(s, a), pos + a + 1, NULL); }
        for (int i = a + 1; i < n; ++i) s->win_out[i] = 0;
        s->win_tree = a;
    } else {
        for (int i = 0; i < n; ++i) s->win_out[i] = pick(row_hist(s, i), pos + i + 1, NULL);
        while (a < n - 1 && t[a + 1] == s->win_out[a]) ++a;
    }
    int emitted = a + 1, res = 0; uint32_t of = 0;
    if (s->mask) for (int i = 0; i <= a; ++i) {
        const int32_t y = s->win_out[i];
        if (s->mask[y >> 5] >> (y & 31) & 1u) continue;
        int32_t z; if (basalt_session_resample_row(s, i, s->mask, (N_VOCAB + 31) / 32, &z)) { of |= BASALT_DECODE_OUT_GRAMMAR_DEAD; emitted = i; break; }
        ++res; emitted = i + 1; a = i; break;
    }
    memcpy(out, s->win_out, (size_t) n * 4);
    if (lp >= 0 && emitted > 0) fill_lp(lo, emitted, out, lp);
    busy_until(t0 + cfg_decode * (1.0 + 0.14 * (n - 1)));
    if (oi) { memset(oi, 0, sizeof *oi); oi->struct_size = sizeof *oi; oi->n_accepted = a; oi->n_emitted = emitted; oi->tree_accepted = s->win_tree; oi->grammar_resampled = res; oi->flags = of; oi->window_ms = (now_us() - t0) / 1000.0; }
    if (!(f & BASALT_DECODE_DEFER_COMMIT)) return commit(s, emitted > 0 ? emitted : 1);
    return BASALT_OK;
}
BASALT_CAPI_EXPORT int32_t basalt_commit_kept(BasaltSession* const* ss, const int32_t* k, int32_t n) {
    if (n != win_sessions) return fail(BASALT_ERR_INTERNAL, "the kept rows do not match the last window's sessions");
    for (int i = 0; i < n; ++i) { const int32_t r = commit(ss[i], k[i]); if (r) return r; }
    return BASALT_OK;
}
/* One weight read for every session's window: the first row costs a window, each further one a little. */
BASALT_CAPI_EXPORT int32_t basalt_decode_batch(BasaltModel* m, BasaltSession* const* ss, const int32_t* t, const int32_t* nt, const int64_t* pos, const BasaltSamplerParams* sp, uint32_t f, int32_t n, int32_t* out, BasaltDecodeOut* oi) {
    (void) m;
    const double t0 = now_us(), each = cfg_decode;
    int rows = 0; int32_t r = BASALT_OK;
    cfg_decode = 0;
    for (int i = 0; i < n && !r; rows += nt[i++]) r = basalt_decode_window(ss[i], t + rows, nt[i], pos[i], sp ? sp + i : NULL, f, out + rows, -1, NULL, oi ? oi + i : NULL);
    cfg_decode = each;
    if (r == BASALT_ERR_REFUSED) for (int i = 0; i < n; ++i) ss[i]->pending = 0;   /* the engine backs every item before it runs any */
    for (int i = 0; i < n; ++i) ss[i]->win_id = win_ids;
    win_sessions = n; ++batches;
    if (!r && rows > 2 * cfg_window) return fail(BASALT_ERR_INTERNAL, "batch wider than batch_rows");
    busy_until(t0 + each * (1.0 + 0.14 * (rows - 1)));
    return r;
}
BASALT_CAPI_EXPORT int32_t basalt_session_set_grammar_mask(BasaltSession* s, const uint32_t* m, size_t n) {
    free(s->mask); s->mask = NULL; if (!m || !n) return BASALT_OK;
    ++S.set_mask; const size_t w = (N_VOCAB + 31) / 32; if (n < w) return fail(BASALT_ERR_INVALID_ARG, "mask words");
    s->mask = malloc(w * 4); memcpy(s->mask, m, w * 4); return BASALT_OK;
}
BASALT_CAPI_EXPORT int32_t basalt_session_draft_begin(BasaltSession* s, int32_t anchor, int64_t pos, int32_t most) {
    int32_t r = settled(s, "draft_begin"); if (r) return r;
    if (pos != s->pos) return fail(BASALT_ERR_INTERNAL, "drafts after a window the session did not keep");
    if (s->win_id != win_ids) return fail(BASALT_ERR_INTERNAL, "drafts from rows another session's window or prompt replaced");
    ++S.draft_begin; need(s, pos + most + 2); s->hist[pos] = anchor; s->tree = cfg_tree && most >= 3;
    int n = 0; int64_t at = pos + 1;
    if (s->tree) { s->draft[n] = pick(s->hist, at, NULL) ^ 1; s->conf[n++] = 2.0f; }
    for (; n < most; ++n, ++at) {
        int32_t d = pick(s->hist, at, NULL);
        const uint64_t x = tail_hash(s->hist, at) >> 40;
        if (x % 100 < 12) d = (int32_t) (97 + x % 26);        /* a wrong draft */
        s->draft[n] = d; s->conf[n] = s->tree ? 2.0f : (x % 100 < 20 ? 0.45f : 0.96f); s->hist[at] = d;
    }
    last_draft = s; s->n_draft = n; s->drafting = 1; s->draft_done_us = now_us() + cfg_draft;
    if (!cfg_async) busy_until(s->draft_done_us);
    return BASALT_OK;
}
BASALT_CAPI_EXPORT int32_t basalt_session_draft_end(BasaltSession* s, int32_t* ids, float* conf, int32_t cap, int32_t* n) {
    if (!s->drafting) return fail(BASALT_ERR_INTERNAL, "draft_end without a pending draft_begin");
    if (last_draft != s) return fail(BASALT_ERR_INTERNAL, "draft_end after another session's draft_begin");
    ++S.draft_end; busy_until(s->draft_done_us); s->drafting = 0; *n = s->n_draft < cap ? s->n_draft : cap;
    memcpy(ids, s->draft, (size_t) *n * 4); memcpy(conf, s->conf, (size_t) *n * 4); return BASALT_OK;
}

/* ---- tokenizer: bytes, and whole specials when asked ---- */
BASALT_CAPI_EXPORT int32_t basalt_tokenize(BasaltModel* m, const uint8_t* u, size_t len, uint32_t f, int32_t* out, size_t cap, size_t* cnt) {
    (void) m; ++S.tokenize; S.tokenize_bytes += (long) len; size_t n = 0;
    for (size_t i = 0; i < len;) {
        int32_t id = u[i]; size_t step = 1;
        if ((f & BASALT_TOK_PARSE_SPECIAL) && u[i] == '<')
            for (int k = 0; k < N_SPECIAL; ++k) { const size_t L = strlen(SPECIAL[k]); if (i + L <= len && !memcmp(u + i, SPECIAL[k], L)) { id = 256 + k; step = L; break; } }
        if (out && n < cap) out[n] = id;
        ++n; i += step;
    }
    *cnt = n;
    return out && cap < n ? fail(BASALT_ERR_BUFFER_TOO_SMALL, "token output buffer too small") : BASALT_OK;
}
BASALT_CAPI_EXPORT int32_t basalt_detokenize_token(const BasaltModel* m, int32_t t, uint8_t* o, size_t cap, size_t* n) {
    (void) m; if (t < 0 || t >= N_VOCAB) return fail(BASALT_ERR_INVALID_ARG, "token id");
    const char one = (char) t; const char* p = t < 256 ? &one : SPECIAL[t - 256]; *n = t < 256 ? 1 : strlen(p);
    if (!o) return BASALT_OK;
    if (cap < *n) return BASALT_ERR_BUFFER_TOO_SMALL;
    memcpy(o, p, *n); return BASALT_OK;
}
BASALT_CAPI_EXPORT int32_t basalt_vocab_meta(const BasaltModel* m, BasaltVocabMeta* v) {
    (void) m; memset(v, 0xff, sizeof *v); v->struct_size = sizeof *v; v->vocab_size = N_VOCAB; v->eos_count = 2; v->eos_ids[0] = 257; v->eos_ids[1] = 258;
    v->has_chat_template = 0; v->chat_template_len = 0; memset(v->chat_format, 0, sizeof v->chat_format); memset(v->pretokenizer, 0, sizeof v->pretokenizer); return BASALT_OK;
}

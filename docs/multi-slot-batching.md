# Multi-slot continuous batching: scope and proposal

Status: proposal, nothing implemented. Today `LiveEngine` runs one conversation; a second request gets `503 Busy`.

## What is already there

- `basalt_decode_batch` runs one window for each of several sessions in one weight read, with deferred commit and a
  grammar mask per session. `max_sessions > 1` allocates the slots.
- The host side now yields after every window and every prompt stride, so requests can interleave on one thread.

## What the C ABI lacks

| Gap | Consequence | Change |
|---|---|---|
| `flags` applies to the whole batch | `FIRST_CONT` and `DRAWN_DRAFTS` differ per request | per-item flags array (`basalt_decode_batch2`) |
| No `draft_batch` export | each slot's drafter pass runs alone | export `ModelSession::draft_batch` |
| No logprobs in a batch | logprobs requests | `basalt_session_row_logprobs` before a deferred commit (works today) |

## Host design

1. **Slots.** Split `LiveState` into the model (table, vocab, policy, tokenizer buffers) and `Vec<Slot>` (session handle,
   `live_tokens`, `SuffixDrafter`, active flight, a queue of finished `StepEvent`s). Checkpoints stay shared: a park
   handle restores into any slot.
2. **Placement.** `start` takes the idle slot with the longest live match, else the least recently used one. With none
   idle the request waits in a FIFO instead of failing.
3. **Rounds.** `next_step(h)` returns the flight's queued event if there is one. Otherwise it runs a round: land every
   slot's drafts, choose windows, one `decode_batch`, settle grammars, `commit_kept` once, launch drafts, and queue an
   event for every other slot. The HTTP layer does not change.
4. **Prompts.** At most one stride per round while others decode, flagged `BETWEEN | OTHERS`.
5. **Policy.** One slot running takes today's path unchanged. Several share one `DraftPolicy` keyed by total rows.

## Cost and risk

- About 600 to 800 lines in `ffi/basalt_capi.blood`, 40 in `server/http_server.blood`, 80 in the C bridge.
- **VRAM is the open question.** Each slot holds its own KV, and on a 16 GiB card that comes out of the expert cache, so
  a lone request may slow down just because a second slot exists.

## Recommendation

Measure before building: load Qwen4 with `max_sessions = 2` and run one stream. If single-stream decode drops by more
than about 3%, make slots opt-in (`--max-running 2`). If two streams together do not reach 1.4x one stream, do not build
it. The first step worth taking either way is the request queue in place of `503`.

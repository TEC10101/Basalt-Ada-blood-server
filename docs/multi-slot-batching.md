# Several replies at once

`--max-running N` (1 to 8, default 1) decodes up to N replies at once. Further requests wait in line.

## How it works

- **Seats.** Each running conversation has a seat: its engine session, live tokens, lookup drafter, and flight.
  `LiveState` holds the seat in use in its own fields and `select_seat` swaps them, so the code for one reply is the code
  for all. Parked checkpoints are shared by every seat.
- **Placement.** A prompt goes to the idle seat whose conversation it continues, else an empty one, else the one longest
  unused, whose conversation is parked first.
- **Shared windows.** A reply's step plans its window and those of every other reply that is ready, runs them in one
  `basalt_decode_batch`, and leaves the others their events. Rows are shared out (`batch_rows / replies`).
- **On its own.** Draft trees (Muse Glimmer), replies with a forced tool opening ahead, and grammar masks the engine
  applies itself take a window alone, in turn with the others.
- **Prompts.** Beside a running reply even an expert model reads its prompt in steps of 8,192 tokens, so the reply pauses
  for one step at a time.
- **Memory.** All conversations draw on one KV pool. When it is short, idle conversations are parked first, then a new
  prompt waits, then a running reply waits for another to end. If all of them wait, one gives its memory up and reads its
  conversation again later.

## Rules of the engine the code keeps

- The drafter has one result buffer and drafts from the rows of the last window: `select_seat` collects a seat's drafts
  before leaving it.
- `basalt_commit_kept` takes every session of the last window at once.

`tools/mock/mock_capi.c` enforces both, and `check_live.py` requires replies that run together to read as they do alone.

## Measured

`tools/two_sessions.py` on the RTX 4080, Qwen4, straight from the DLL: two batched replies make 1.39x and 1.47x the tokens
of one (two loads); room for a second session costs a lone reply nothing measurable. `tools/gpu_two.py` measures the server.

## Not done

- One drafter pass for all seats: the C ABI does not export the engine's `draft_batch`. Muse Glimmer needs it to batch at
  all, since a pass for one session always drafts a tree.
- Muse Glimmer at 256K context has no room for a second session on 16 GiB.

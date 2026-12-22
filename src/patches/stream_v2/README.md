# Engine protocol v2: per-step streaming and cancel (wire mode 4) — UNVALIDATED

**The server patch has never been compiled or run. The client patch has been type-checked
(`cargo check`) but never run. Neither has touched a GPU.** Nothing here is part of the measured
`nonint_e2e_v3` results. Do not set `engine.stream: true` in a manifest for the real engine until
the checklist at the end of this file passes on a B200.

## What it is

The released `nisrvv3` returns the whole transcript after the last generated token and exits on any
socket error. Protocol v2 adds wire **mode 4**:

* the engine writes each step's reply as soon as the step finishes (token-by-token streaming, and
  per-step progress during prefill);
* a client hang-up cancels the trial at the next step boundary and the engine keeps serving.

Modes 0 (interactive), 2 (compact) and 3 (audit) take none of the new branches.

| File | Purpose |
|---|---|
| `server_stream_v2.patch` | `src/server/ni_server_opt.rs`, +47 −7 lines, 7 hunks |
| `client_stream_v2.patch` | `src/client/ni_client_opt.rs`, +18 −6 lines, 5 hunks |
| `apply.py` | strict, idempotent applier (`--check`, `--reverse`, `--root`), stdlib only |
| `mini_v2_flow.rs` | standalone copy of the server's v2 control flow with the FHE work replaced by a sleep; used to test the socket logic (see "What was checked") |

```bash
python3 src/patches/stream_v2/apply.py --check     # CLEAN / APPLIED / MISMATCH per file
python3 src/patches/stream_v2/apply.py             # apply, then scripts/build.sh as usual
python3 src/patches/stream_v2/apply.py --reverse   # back to the released sources
# equivalently, from the repo root:  patch -p1 < src/patches/stream_v2/server_stream_v2.patch
```

## Wire delta (see docs/PROTOCOL.md section 2)

Unchanged: the 16-byte cfg, the per-trial `u64 32` ready word, `[prompt_len, gen]`, the prompt
upload, and the final `u64 done_steps` after the last trial.

Mode 4 trial reply, replacing mode 2's `u64 steps` + header block + ciphertext block:

```
for each step j in 0 .. prompt_len + gen - 1, written when that step finishes:
    40 bytes   step header [nf, gpu_ms, vram_bytes, graph_flag, server_ms]
    if j + 1 >= prompt_len:
        17 * lwe_words * 4 bytes   the token's LWE ciphertexts (the same words mode 2 buffers)
```

There is no step count and no trailing block. Total bytes per trial are 8 fewer than mode 2.

Other observable changes:

* `setup.json` gains the key **`"protocol": 2`** (absent in the released engine). This is how a
  gateway detects a v2 engine.
* Client control command: `{"compact": true, "stream": true, ...}` selects mode 4. `"stream"` is
  ignored unless `"compact"` is true. The daemon writes one line per token on the control
  connection as soon as it is decrypted,
  `{"event":"token","trial":t,"g":index,"token":id,"bit_err":f,"gpu_ms":f}`, then the usual summary
  line.
* `client.jsonl` rows are the same as the compact path. `done.json` trials gain `"stream": true|false`
  and are otherwise filled the same way; in stream mode `server_s` is measured to the last token
  (in compact mode it is measured to the step count), `decrypt_ms` includes waiting for tokens, and
  `down_B` keeps the compact formula `8 + steps*40 + gen*17*lw*4` (the 8 now stands for the final
  `done_steps` word instead of the step count).
* If the control connection is closed mid-request, the daemon's next token line fails, the request
  returns an error, the engine socket is dropped, and the engine cancels. Closing the control
  connection is therefore a cancel on the client side.
* Mode 4 sets a 30 s write timeout and a 120 s per-read timeout on the engine socket, so a peer that
  stops reading or stalls an upload is treated as gone.

## Cancel: when it is honoured and why the state stays consistent

Cancel is only acted on **at a step boundary** (the top of the per-step loop, before the step counter
moves) **and only once `num >= 2`**, i.e. after the two CUDA-graph capture steps of the process. A
write failure only sets a flag; the step loop exits at the next boundary. Nothing is ever abandoned
mid-step.

Detection: `recv(fd, 1 byte, MSG_PEEK | MSG_DONTWAIT)` before each step. EOF, stray data, or any
error other than would-block/interrupted means the peer is gone. A failed reply write (`EPIPE`,
timeout) means the same.

| State | Why a cancel at a step boundary leaves it consistent |
|---|---|
| KV/decoder caches (`caches`) | Every trial starts by copying `cold` over `caches` and syncing. The next request does this regardless of how the previous trial ended. |
| `num`, `row_updates == 32*num`, `position_updates == num` | All three advance once per completed step, and the asserts sit at the end of the step. Breaking before a step starts changes none of them. |
| `done_steps` | Incremented after the cancel check, so it counts only steps that ran. |
| Decoder graphs (`creating` at `num == 1`, `edge_begin!/edge_end!` 0, 1, 2) | Cancel is ignored while `num < 2`, so both capture steps always run to completion. A request cancelled in its first two steps simply runs those steps and stops at the first boundary with `num >= 2`. |
| Argmax graph (`arg_cap`, `edges[3]`) | Captured inside a single step (the second argmax of the process). A step is never interrupted, so a capture is never left open. If a cancel arrives before the second argmax, capture happens in a later request, as it already does after a `gen = 1` trial. |
| `em_pos` / `ft_pos` / `em_row` / `ft_row` | Set from `length` at the start of every step, not carried between trials. |
| In-flight GPU work | The previous step ended with `done.sync()`. The cancel path also calls `ex.compute.sync()` before leaving, and the next trial's reset syncs again. |
| `ni_out`, `ni_hdrs`, `ni_arg_ms` | Cleared at the start of each trial. In mode 4 `ni_out` holds one step's ciphertexts and is cleared after each write attempt. |
| `end.json` | Still written once per connection after the trial loop, with the true `num`. `requests` is the number of steps that ran. |
| Remaining trials on the connection | Skipped; the final `done_steps` word is not written to a dead peer. |

Hang-up before a trial starts (while writing the ready word, or reading `[prompt_len, gen]` or the
prompt upload): in mode 4 the three I/O calls go through a small macro that logs, skips the rest of
the connection and returns to `accept`. No decoder step has run, so only the trial reset happened.
In other modes the macro is exactly the old `?`.

Not supported, on purpose:

* **Cancel during the first two steps of an engine process.** The request keeps running until
  `num == 2`. This costs at most two prefill steps (about 1.4 s) once per engine start.
* **Cancel inside a step.** Worst-case latency to free the GPU is one step (about 0.95 s).
* **A hang-up before the 16-byte cfg is complete** still ends the process, as today: the mode is not
  known yet, and changing that line would change modes 2 and 3. A gateway must not open and close
  the engine socket as a liveness probe.
* **Bad shapes** (`trials`, `prompt_len`, `gen` out of range) still hit the existing `assert!` and
  end the process. The gateway validates shapes before connecting.
* Cancel for modes 2 and 3. Their socket errors remain fatal.

## What was checked

* Both patches apply with `patch -p1` from the repo root with zero fuzz and zero offset, and reverse
  cleanly. `apply.py` was exercised on a scratch tree: apply, re-apply (no-op), reverse (byte-identical
  to the release), and refusal on a tampered file.
* **Client:** `cargo check -p pc-client --bin <client>` with Rust 1.99.1 (the workspace toolchain),
  in a scratch copy of the Perseus tree with `pc_tfhe_ser.patch` applied and `pc-tfhe` added to
  `pc-client`'s dependencies. The patched client type-checks with the same single warning as the
  unpatched one. It was not linked into a release binary and not run.
* **Server:** not compiled. `cargo check` stops in the `pc-cublas` / `pc-kernels` build scripts (they
  need CUDA), and the local Perseus tree has no `t1fi` feature.
* **Server control flow in isolation:** `mini_v2_flow.rs` contains the patch's added statements
  verbatim (the `v2io!` macro, the peek, the write-failure path, the trial/connection exits) around
  a fake step. Built with `rustc --edition 2021` (the workspace edition) and driven over a Unix
  socket: a full mode 4 request arrives step by step with the right framing; a cancel mid-decode, a
  hang-up during the prompt upload, then a mode 2 request and a clean shutdown all behave as
  described, with the process surviving throughout. This checks syntax, borrow rules and socket
  semantics of the new code, not its interaction with the real loop body.

## Assumptions that could not be verified here

1. The server patch compiles in the real file. The new identifiers (`stream_v2`, `gone`, `v2io`) do
   not occur elsewhere in the file, but the macro expansions inside the real loop body, and the
   `break` in the `let (plen,gen)=if ni{...}` expression, were only compiled in the miniature.
2. `ts.download_lwe(&ex.compute, 17)` returns exactly the 17 × `lwe_words` words per token that mode 2
   sends, with no other state depending on `ni_mode == 2` (the patch widens that one condition to
   include 4; every other `ni_mode` test in the file was read and none needs changing).
3. Ending a non-interactive trial after a prefill step (no argmax on its last step) is harmless.
   Interactive mode ends every trial that way through the same step code, but the combination with
   the argmax registers left over from an earlier request was not exercised.
4. Nothing asynchronous outlives `done.sync()` at the end of a step (for example work on an auxiliary
   stream). The existing code makes the same assumption between trials.
5. A 57 KB blocking write per token after the step's timing is taken does not disturb the next
   step's `gpu_ms`. The write sits where interactive mode already writes its reply; `reply_ns` in
   the server log will show the cost.
6. `MSG_PEEK = 0x02`, `MSG_DONTWAIT = 0x40` and the `recv` signature are the Linux x86-64 values; the
   call is declared locally with `unsafe extern "C"`, as the file already does for other symbols.
7. Token-for-token equality of mode 4 and mode 2. The FHE computation is untouched, so this should
   hold by construction, but it has not been observed.
8. Client: the release build and runtime behaviour of the stream path (only type-checked).

## B200 validation checklist

Run when the GPU is free. Keep the released `nisrvv3`/`nicliopt` binaries; build v2 under other names.

1. **Build:** `apply.py`, then `SRV_BIN=nisrvv4 CLI_BIN=nicliv4 bash scripts/build.sh all`. No new
   warnings in the changed regions. `setup.json` contains `"protocol": 2`.
2. **Mode 2/3 regression:** `nic32longP128`, `ni32fresh`, `ni32longP128` with the v2 binaries.
   Tokens identical to `nonint_e2e_v3`; steady decode within noise of 945.65 ms/tok; peak VRAM
   unchanged; `client_rounds_during_generation = 0`.
3. **Mode 4 equals mode 2:** same prompts with `"stream": true`. Tokens and `worst_bit_err`
   identical to step 2; `gpu_ms` per step within noise; `reply_ns` stays negligible.
4. **Arrival timing:** timestamp each token line on the control connection. Inter-token gaps track
   `gpu_ms` (about 0.95 s), first token arrives after prefill, not at the end.
5. **Cancel mid-decode:** start 128→128, close the control connection after 10 tokens. Server log
   shows one `cancelled by the peer` line within about one step. Then run `nic32longP128` in mode 2
   and mode 4: both match step 2 token for token.
6. **Cancel during prefill:** hang up at about step 40 of a 128-token prompt, then a full request
   that matches.
7. **Cancel in the first two steps of a fresh process:** hang up immediately after the upload. The
   engine runs two steps, cancels, and the next request (which now starts with `num == 2`) matches.
8. **Cancel before the argmax graph exists:** fresh process, cancel after the first generated token,
   then a full request: `captured argmax CUDA graph edges[3]: 28643 nodes` appears once, tokens match.
9. **Hang-up during upload:** send half the prompt bytes and close; then a full request that matches.
10. **Stalled peer:** stop reading without closing; the engine cancels after the 30 s write timeout.
11. **Soak:** 100 cancel/resume cycles at random steps. Arena VRAM (`vram_B` in step headers) flat,
    every completed request matches, the process never exits.
12. **`end.json` sanity** after cancelled and completed connections: `steps == num`,
    `row_updates == 32 * steps`, `position_updates == steps`.
13. **Multi-trial connection** in mode 4 (2 trials), and a cancel in trial 0 that skips trial 1.

Only after all of this passes: set `stream: true` and `cancel: true` in
`manifests/llama-3.1-8b-instruct.yaml` and point `NI_SERVER`/`NI_CLIENT` at the v2 binaries.

The whole first-run sequence, with this checklist as its last part, is in
[docs/VALIDATION.md](../../../docs/VALIDATION.md).

## Client daemon hardening (not written)

**Nothing in this section is implemented.** No patch exists for it and the released `nicliopt` is
unchanged. It is recorded here because the serving layer has to work around it, and because it
belongs in the same rebuild as protocol v2.

`nicliopt` holds the only copy of a client's secret keys in memory. Several conditions that a remote
party or a local mistake can cause end the process, and the keys with it. The Python client limits
the damage (it reports the failed request once, drains the in-flight reply under `pad`, then starts
a new daemon with new keys and uploads 7.70 GB again), but it cannot prevent the exit. Line numbers
refer to the released `src/client/ni_client_opt.rs`.

| Line | Code | Who can trigger it | Suggested change |
|---:|---|---|---|
| 385 | `assert!(token<128256,"compact LWE decoded pad token {token}")` | The server: any token ciphertext that decrypts to a value of 128256 or more (17 bits hold up to 131071). A faulty or malicious server can end the key holder, and the client's return with new keys tells it the decrypted value was out of range (SECURITY.md section 5.2) | Return an error for the request (`Err`), which the accept loop already reports as `failed ...`; do not panic on a decrypted value |
| 409 | `assert_eq!(ctok,token,...)` (audit path) | The server: a reply whose LWE token and CKKS selector disagree | Same: a request error |
| 353 | `assert_eq!(u64::from_le_bytes(ready),32)` | The peer on `server.sock` | Request error |
| 370 | `assert_eq!(steps,ids.len()+gen-1)` | The peer on `server.sock` | Request error |
| 357 | `assert!(token<128256)` on a prompt token | The local caller | Request error |
| 329, 341 | request name not alphanumeric (and `unwrap` on a missing `name`); `gen == 0` or no cases | The local caller | Request error |
| 539, 541 | `read_line(...)?` and `serde_json::from_str(&line)?` in `main` | Anything that connects to `control` and sends an empty, partial or non-JSON line | Write `failed <reason>` on that connection and continue with the next `accept` |

After such a change the framework's daemon-restart path would remain as the fallback for real
crashes, and the `IND-CPA^D` note about out-of-range tokens in SECURITY.md could be narrowed to
"the request fails locally". The change needs the same B200 regression as protocol v2 (step 2 of the
checklist above), because it rebuilds the client binary.

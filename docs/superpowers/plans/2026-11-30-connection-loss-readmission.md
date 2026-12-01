# Readmission After a Lost Connection Implementation Plan

Mark Castelluccio, 2026-11-30. Written with Claude Code (Claude Opus 5.5).

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A dynamic-phase remote engine whose session died because its ssh connection was lost (ssh exit 255 with ssh's own message that the connection failed) waits for readmission instead of retiring for the phase, even when its machine answers at once.

**Architecture:** `StreamChannel` gains a timed, non-stopping wait so a session that hit end of file can learn ssh's own exit status. `DynamicPhase::session()` then throws a new `ConnectionLost` (a `SliceError`) when that status is 255 and the session's log gained one of ssh's connection-failure messages during the session, and `runRemote`'s two-session loop sends an engine whose last failure was a `ConnectionLost` to today's `awaitMachine` path.

**Tech Stack:** C++17, CMake/CTest, assert-based tests in `tests/`.

**Spec:** `docs/superpowers/specs/2026-11-30-connection-loss-readmission-design.md`

## Global Constraints

- Never commit host names, user names, IP addresses, `/Users/` or `/home/<name>` paths. Before every commit: `git diff --cached | grep -nE '([0-9]{1,3}\.){3}[0-9]{1,3}|/Users/|/home/'` prints nothing.
- Commits are authored by Mark Castelluccio and end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. New source files carry the line "Mark Castelluccio, with assistance from Claude (Anthropic)."
- Build with `nice -n 10` and `-j6` (training runs on this machine): `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && nice -n 10 cmake --build build -j6`.
- Never touch `runs/`, `~/.config/azgo/`, or any running process.
- No change to results, manifest formats, or `config.cfg` keys.
- The 5 s exit grace applies only after end of file or a failed write; every other failure path stops the process at once, as today.
- `readmit_seconds = 0` and forced assignments keep today's behaviour: a lost connection retires the engine for the phase.
- Static phases are untouched.

## Review Focus

1. **ssh closes its output a moment before it exits.** On end of file, `stop()` must not be called before the grace wait, or the 255 becomes a SIGTERM and the loss is missed (Task 1's `ChildProcess` test pins the grace wait; review the order in `session()`).
2. **A session the coordinator stopped** (bad frame, failed verification, no-game timeout, no end after `end`) whose ssh then exits 255 is not a lost connection (Task 2: the existing `test_retired_while_reachable_stays_retired` and `test_failures` must still pass unchanged).
3. **The last failure decides:** a lost connection followed by an engine failure retires the engine (Task 2: `test_lost_then_engine_failure_retires`).
4. **The phase ends while the engine waits after a lost connection:** the generation completes without waiting for a probe (Task 2: `test_lost_connection_phase_end_not_delayed`).
5. **`readmit_seconds = 0`:** a lost connection retires the engine (Task 2: `test_lost_connection_readmit_off`).

---

### Task 1: A timed, non-stopping wait on a stream channel

**Files:**
- Modify: `include/azgo/subprocess.hpp` (class `StreamChannel`, class `ChildProcess`)
- Modify: `src/subprocess.cpp` (`ChildProcess`)
- Modify: `src/coordinator.cpp` (`InProcessChannel`, around line 2442)
- Test: `tests/test_selfplay_stream.cpp` (`test_child_process`)

**Interfaces:**
- Produces: `virtual bool StreamChannel::exited(double timeoutSeconds) = 0;`. It waits at most `timeoutSeconds` for the program to end by itself, never stopping it. It returns true once the program has ended; `wait()` then returns its status without blocking. It does not reap, so `wait()` still reaps once. Implement it on `ChildProcess` by polling `waitid(..., WEXITED | WNOHANG | WNOWAIT)` every `kPollMillis`, as `wait()` already polls. On `InProcessChannel`, it returns true once the runner thread has finished (`status_` set) within the timeout.

- [ ] **Step 1: Write the failing tests.** Add these blocks to `test_child_process`:

```cpp
    {   // ends by itself after closing its output: status known, not cancelled
        ChildProcess lost({"sh", "-c", "exec 1>&-; sleep 0.2; exit 255"}, "");
        char buf[8];
        while (lost.receive(buf, sizeof buf, 5.0) != 0) {
        }
        assert(lost.exited(5.0));
        const ProcessResult r = lost.wait();
        assert(r.exitCode == 255 && !r.cancelled);
    }
    {   // still running: false within the timeout, and not stopped by it
        ChildProcess sleeper({"sleep", "600"}, "");
        const auto start = std::chrono::steady_clock::now();
        assert(!sleeper.exited(0.2));
        assert(std::chrono::steady_clock::now() - start >= std::chrono::milliseconds(150));
        assert(!sleeper.exited(0.0));
        sleeper.stop();
        assert(sleeper.wait().cancelled);
    }
```

- [ ] **Step 2: Check that the tests fail.** Run `nice -n 10 cmake --build build -j6 --target test_selfplay_stream`. Expected: a compile error, because `exited` is not a member of `ChildProcess`.

- [ ] **Step 3: Implement `exited`.** Add it to `StreamChannel` (with the comment above), to `ChildProcess` and to `InProcessChannel`.

- [ ] **Step 4: Run the tests.** Run `nice -n 10 cmake --build build -j6 && (cd build && ctest -R 'test_selfplay_stream|test_distributed' --output-on-failure)`. Expected: both pass.

- [ ] **Step 5: Commit.**

```bash
git add include/azgo/subprocess.hpp src/subprocess.cpp src/coordinator.cpp tests/test_selfplay_stream.cpp
git commit -m "Let a stream channel be waited for without stopping it

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

### Task 2: A lost connection waits for readmission

**Files:**
- Modify: `include/azgo/selfplay_slice.hpp` (next to `struct SliceError`, line 92)
- Modify: `include/azgo/coordinator.hpp` (`distributed_probe::failSession`, line 475)
- Modify: `src/coordinator.cpp` (`probeSessionFailure` ~285; `DynamicPhase::runRemote` ~1283; `DynamicPhase::session` ~1553–1730)
- Modify: `README.md` ("When a remote fails", ~533; Readmission's list, ~705–712)
- Test: `tests/test_dynamic_selfplay.cpp`, `tests/test_distributed_arena.cpp`

**Interfaces:**
- Consumes: `StreamChannel::exited(double)` from Task 1.
- Produces:
  - `struct ConnectionLost : SliceError { using SliceError::SliceError; };`
  - `void distributed_probe::failSession(const std::string& engine, int times, int afterGames, bool connectionLost = false);`. When `connectionLost` is true, each hooked failure is reported as a lost connection, as if ssh had exited with 255. A call for an engine that still has hooked sessions left **appends** its sessions after them (keep a per-engine queue of `{afterGames, connectionLost}` entries). Existing callers are unchanged.

**Rules (from the spec):**
- **What counts as a lost connection.** In `session()`, a failure is a lost connection when both of these hold:
  - the session's first failure was the end of file (`"selfplay ended before the " + scope + " did"`) or a failed write (`"cannot write to selfplay (the connection is gone)"`);
  - after `channel->exited(5.0)`, `channel->wait()` reports `exitCode == 255`;
  - *(revised 2026-11-30, see the spec)* the log gained one of ssh's own messages during the session. The session records the log's size just before `openStream`. After `wait()`, before `cleanupSession` writes to the log, it scans only the bytes after that offset with `sshConnectionLostIn` (declared in `coordinator.hpp`). That function matches lines that start with `Read from remote host `, `client_loop: `, `Timeout, server `, or `Connection to ` … ` closed by remote host`. A remote `selfplay` killed by a signal also gives 255, with no message, so a 255 without a match throws `SliceError`, as today.
  
  In that case, throw `ConnectionLost(e.spec.machine + ": " + failure)` where today's code throws `SliceError`. Other failures keep today's path, with `channel->stop()` at once, and throw `SliceError`. The hooked failure with `connectionLost` set throws `ConnectionLost` with today's test text, "the connection dropped (test)".
- **Retiring or waiting.** In `runRemote`'s `twoSessions`, record whether each failure was a `ConnectionLost`. Catch `ConnectionLost` before `std::exception`. When the two sessions end with the machine answering and the **last** failure was a `ConnectionLost`, set:
  - `gone = true`;
  - `reason = "its connection to " + e.spec.machine + " was lost"`.
  
  Everything after that is today's code: the retirement note, `awaitMachine`, `clearEarlierSessions`, the readmission note, and two sessions again. `readmit_seconds = 0` and `forcedMode` still return after the retirement note.

- [ ] **Step 1: Write the failing tests.** Add them to `tests/test_dynamic_selfplay.cpp`, modelled on `test_retired_while_reachable_stays_retired` (same fixture setup, `delaySlice("local/naive", 1.5)`, `readmitSeconds(0.05)`), and call them from `main`:
  - `test_readmit_after_lost_connection`: `failSession("fake/naive", 2, 1, true)`. Assert:
    - `sameRecords(f.play(c, 1), f.whole(1))` and `checkBookkeeping(c, 12)`;
    - the log contains `"note: generation 1: fake/naive retired for this generation (its connection to fake was lost)"` and `"note: generation 1: fake/naive readmitted (machine answered again); it plays games again"`;
    - `c.reports()[1].note` contains `"2 failed streams"` and `"readmitted 1 time"`;
    - fake/naive's report counts more games than the 2 its failed sessions returned.
  - `test_lost_then_engine_failure_retires`: `failSession("fake/naive", 1, 1, true)` then `failSession("fake/naive", 1, 1)`. Assert:
    - the log contains `"fake/naive retired for this generation (fake: the connection dropped (test))"`;
    - the log does not contain `"readmitted"`;
    - the records equal `f.whole(1)`.
  - `test_lost_connection_readmit_off`: `f.cfg.readmitSeconds = 0` and `failSession("fake/naive", 2, 1, true)`. Assert:
    - the note contains `"retired"`;
    - the log does not contain `"readmitted"`;
    - the records equal `f.whole(1)`.
  - `test_lost_connection_phase_end_not_delayed`: as `test_phase_end_not_delayed`, but with `failSession("fake/naive", 2, 1, true)`, a local `delaySlice` of 1.5 s so the remote fails twice before the games run out, and `slowProbe("fake/naive", 8)`. Assert:
    - the generation completes in < 6 s (not the probe's 8 s), with the engine retired for a lost connection;
    - the log does not contain `"readmitted"`.

  In `tests/test_distributed_arena.cpp`, add `test_arena_readmit_after_lost_connection`, modelled on the arena readmission test near line 880. Use `failSession(..., true)` while the machine stays reachable. Assert:
  - `"note: generation 3 arena wave 1: fake/naive retired for this wave (its connection to fake was lost)"`;
  - `"note: generation 3 arena wave 1: fake/naive readmitted (machine answered again); "`.

- [ ] **Step 2: Check that the tests fail.** Run `nice -n 10 cmake --build build -j6 --target test_dynamic_selfplay test_distributed_arena`. Expected: a compile error, because `failSession` takes no fourth argument.

- [ ] **Step 3: Implement.** Add `ConnectionLost`, the `failSession` queue, the classification in `session()` and the rule in `runRemote`. Keep `channel->stop()` before `wait()` on every path except the end-of-file and failed-write paths, which call `channel->exited(5.0)` first, then `stop()` if it returned false.

- [ ] **Step 4: Update `README.md`.**
  - In "When a remote fails", after "unless its machine was found unreachable", add "or its connection was lost (ssh exited with 255 and said its connection failed: the link stalled or dropped, whatever a probe finds right after)".
  - In Readmission's details list, add a bullet giving the note `pc/cuda16 retired for this generation (its connection to pc was lost)`. The bullet explains that the engine then waits as an unreachable one does, and that a failure of `selfplay` itself still retires it for the phase.
  - Cite the spec.

- [ ] **Step 5: Run the full suite.** Run `nice -n 10 cmake --build build -j6 && (cd build && ctest -j4 --output-on-failure)`. Expected: `100% tests passed`. GPU tests are skipped as usual. `integration_smoke` has a known flake under `-j4`; if it alone fails, rerun it by itself.

- [ ] **Step 6: Commit.** First check that `git diff --cached | grep -nE '([0-9]{1,3}\.){3}[0-9]{1,3}|/Users/|/home/'` prints nothing.

```bash
git add include/azgo/selfplay_slice.hpp include/azgo/coordinator.hpp src/coordinator.cpp README.md tests/test_dynamic_selfplay.cpp tests/test_distributed_arena.cpp
git commit -m "Wait for readmission after a lost connection, not only an unreachable machine

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

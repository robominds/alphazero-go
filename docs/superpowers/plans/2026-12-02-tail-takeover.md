# Tail Takeover Implementation Plan

Mark Castelluccio, 2026-12-02. Written with Claude Code (Claude Opus 5.5).

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** At the tail of a dynamic phase (no unstarted game left), an engine with spare capacity takes over a game that another engine is still playing:
- It replays the game from the start under the same index and seed.
- The holder's copy is dropped.
- The taker's copy is always the one kept.

Arena waves can also borrow tail-only engines.

**Architecture:**
- **`GameQueue`** (pure bookkeeping) gains the takeover rule, shadow probes, progress per copy, and copies that were dropped but not yet acknowledged.
- **A new `PaceBoard`** (pure, shared by both phases through the `Coordinator`) measures each engine's current seconds per evaluation.
- **The play loops** report progress and abandon dropped games through their source.
- **The stream protocol** gains a progress frame `AZSP`, a dropped frame `AZSD` and a `drop <index>` command.
- **`DynamicPhase`** wires these together, and the arena wave adds `arena_tail_engines`.

**Tech Stack:** C++17, CMake/CTest, assert-based tests in `tests/`.

**Spec:** `docs/superpowers/specs/2026-12-02-tail-takeover-design.md`. Read its "Calls made after the builder review" first: progress is in **evaluations**, not plies.

## Global Constraints

- Never commit host names, user names, IP addresses, `/Users/` or `/home/<name>` paths. Before every commit, run `git diff --cached | grep -nE '([0-9]{1,3}\.){3}[0-9]{1,3}|/Users/|/home/'`; it must print nothing (lines that only state this rule excepted).
- Commits are authored by Mark Castelluccio and end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. New source files carry the line "Mark Castelluccio, with assistance from Claude (Anthropic)."
- Build with `nice -n 10` and `-j6`, because training runs on this machine:
  `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && nice -n 10 cmake --build build -j6`.
  Run tests with `ctest --test-dir build -R <name> --output-on-failure`.
- Never touch `runs/`, `~/.config/azgo/`, any `~/azgo-cluster*` tree, or any running process.
- `tail_takeover = false` (the default) keeps today's behaviour exactly. Every existing test passes unchanged.
- The kept record of a taken-over game is always the taker's. A dropped copy's frames are never records.
- A game is taken over at most once, but an abandoned probe does not count. Forced assignments never take over.
- `GameQueue` and `PaceBoard` hold no threads and no clock: every call takes `now`.
- Constants:
  - `kMinReports = 2`;
  - `kMinSample = 5`;
  - `kTakeoverMargin = 1.25`;
  - the progress interval is `10 × simulations` evaluations (self-play `sp.mcts.simulations`, arena `arena_simulations`).

## Review Focus

1. **A late frame of a dropped copy.** A game frame or progress frame for index i arrives after `drop i` but before its `AZSD`. It is discarded, never kept, and the session does not fail. (Task 4: `test_drop_late_frame`; Task 6: `test_takeover_local_slow_engine` checks the records.)
2. **Replay after a drop.** Engine A drops i, then the taker fails and i is requeued. A must not get i again before its `AZSD` or abandonment; after that, A may play it. (Task 1: `test_unacked_copy_blocks_take`; Task 4: `test_drop_then_play_again`.)
3. **A probe that turns out slow** leaves the game with its holder, still eligible for takeover. A slow idle engine never strands a game. (Task 1: `test_probe_abandon_keeps_eligible`.)
4. **One GPU in both tails.** The PC's pace must count its games in both phases. A pending takeover in one phase blocks new takeovers there in the other. (Task 2: `test_pace_two_phases`.)
5. **Default off.** With `tail_takeover = false`, no progress frames change the outcome, no `drop` is ever sent, and records are byte-identical. (Task 6: `test_takeover_off_is_unchanged`.)

---

### Task 1: The takeover rule in `GameQueue`

**Files:**
- Modify: `include/azgo/game_queue.hpp`, `src/game_queue.cpp`
- Test: `tests/test_game_queue.cpp`

**Interfaces:**
- Produces:

```cpp
struct Takeover { int index = GameQueue::kWait; int from = -1; bool probe = false; };
void setTakeover(bool on);                         // off by default; ignored in forced mode
// A copy's progress: evaluations so far, seconds since that copy started.
// `engine` holds the game or shadows it; anything else is ignored (a late report).
void progress(int engine, int index, long long evaluations, double seconds);
void finished(int engine, int index, double now, long long evaluations);  // records the game's length
Takeover takeOver(int engine, double secondsPerEvaluation, double now);
// The shadow (probe) of `index` on `engine` has reported kMinReports times:
// commit (ownership moves; Takeover::from = holder) or abandon (Takeover::index = kWait).
Takeover resolveProbe(int engine, int index, double secondsPerEvaluation, double now);
void dropShadow(int engine, int index);           // the shadow ends without a decision
int shadowOf(int index) const;                     // engine shadowing it, or -1
std::vector<int> shadows(int engine) const;
void dropCopy(int engine, int index);              // a copy on engine was dropped: unacknowledged
void acknowledged(int engine, int index);          // its AZSD came, or the local worker abandoned it
bool unacknowledged(int engine, int index) const;
int takenOverBy(int engine) const;  int givenUpBy(int engine) const;
double emptiedAt() const;                          // when no unstarted game was last left, or -1
```

- **What changes in the existing members:**
  - `inFlight(engine)` and the free-slot test count shadows.
  - `held(engine)` does not.
  - `take()` skips any pending index that is `unacknowledged` for that engine.
  - The existing 3-argument `finished` stays; it records no length.

- [ ] **Step 1: Write the failing tests** in `tests/test_game_queue.cpp`. Use a helper that hands out every game, then reports progress. Each test asserts the following:
  - `test_takeover_needs_empty_queue_and_flag`:
    - `takeOver(...).index == kWait` while a game is queued, or while `setTakeover(false)`, or in forced mode;
    - it is `>= 0` once all three conditions are met.
  - `test_takeover_margin`: engines 0 (holder) and 1 (taker); 6 finished games of 1000 evaluations each (lengths for L); holder's game at 200 evaluations after 2000 s.
    - **Holder's time left:** R = (1000−200)×10 = 8000.
    - With `secondsPerEvaluation = 6`, T = 6000 and 6000×1.25 = 7500 < 8000, so `index` is that game and `from == 0`.
    - With 7, T×1.25 = 8750 ≥ 8000, so it is `kWait`.
  - `test_takeover_picks_largest_remaining`: of two candidates, the one with the larger R.
  - `test_takeover_needs_two_reports`: a game reported once is not a candidate.
  - `test_takeover_once`: after a takeover, no engine may take that game over again.
  - `test_one_at_a_time`: after a takeover, the taker gets `kWait` until its new game has had 2 reports.
  - `test_probe_commit`:
    - `secondsPerEvaluation = -1` gives `probe == true`;
    - `held(holder)` still has the game and `shadows(taker)` has it;
    - after 2 progress reports on the taker, `resolveProbe(taker, i, 6, now)` commits: `from == holder` and `held(taker)` has i.
  - `test_probe_abandon_keeps_eligible`: `resolveProbe(..., 9, ...)` abandons; the shadow is gone and the game can still be taken over by another engine.
  - `test_holder_finishes_during_probe`: `finished(holder, i, ...)` works while `shadowOf(i) == taker`; then `dropShadow(taker, i)` leaves nothing behind.
  - `test_unacked_copy_blocks_take`: `dropCopy(0, i)`, then `requeue` of i from its taker; `take(0, ...)` never returns i until `acknowledged(0, i)`.
  - `test_requeue_after_taker_fails`: the taken-over game, requeued by the taker, finishes once; `finishedGames() == games()`.
  - `test_takeover_counts_and_emptied_at`: `takenOverBy`, `givenUpBy` and `emptiedAt` match.
  - **Simulation `test_tail_takeover_simulation`.** Extend `simulate()` so that, with takeover on, each engine with a free slot calls `takeOver` with its pace. The pace is R(n)/n at its load: seconds per evaluation, from the model `R(n) = rmax·min(1, n/sat)`. Engines, from generation 13:
    - pc rmax 4100, conc 128;
    - studio-gpu 2700, sat 32, conc 64;
    - studio-ane 600, sat 16, conc 16;
    - mini1 300, sat 8, conc 8;
    - mini2 400, sat 8, conc 8.

    There are 1000 games, each costing uniform(300k, 1M) evaluations from a fixed seed. Assert both of these:
    - (a) every game finishes exactly once;
    - (b) the tail is the phase's end minus `emptiedAt()`. With pc sat 8 (a fast light load), takeover cuts the tail by at least 30 %. With pc sat 128 (no light-load gain), the phase ends no later than without takeover, within 1 %.
- [ ] **Step 2:** Build and run `ctest --test-dir build -R test_game_queue`. Expect FAIL, because the members are not defined.
- [ ] **Step 3: Implement.**
  - Per copy, keep: handout time, last (evaluations, seconds), and report count.
  - Keep each finished game's evaluation total, for L.
  - Computing L(w): the mean of finished lengths greater than w; 1.25·w with fewer than `kMinSample`; L0 is the mean of all finished games. With none finished, no takeover.
  - The holder's per-evaluation time is its copy's seconds ÷ evaluations.
- [ ] **Step 4:** Run `ctest --test-dir build -R test_game_queue`. Expect PASS. Record the simulation's tail times in the commit message.
- [ ] **Step 5: Commit:** `git commit -m "Add tail takeover and probes to GameQueue"` (with the trailer).

### Task 2: `PaceBoard`

**Files:**
- Create: `include/azgo/pace_board.hpp`, `src/pace_board.cpp` (add to the library sources in `CMakeLists.txt`)
- Create: `tests/test_pace_board.cpp` (add to `AZGO_TESTS`)

**Interfaces:**
- Produces (namespace `azgo`, every method thread-safe with its own mutex):

```cpp
class PaceBoard {
public:
    // A copy of game `index` in phase `phase` (any id unique per running phase) started on
    // engine `engine` (its name, e.g. "pc/cuda16"); takeover: a takeover or probe copy.
    void started(const std::string& engine, int phase, int index, bool takeover);
    void report(const std::string& engine, int phase, int index, long long evaluations, double seconds);
    void ended(const std::string& engine, int phase, int index);
    // Seconds per evaluation at the engine's current load: the median over its copies of the
    // rate between their last two reports, counting only copies whose last two reports both
    // came after the engine's latest started(); -1 if none.
    double pace(const std::string& engine) const;
    // A takeover or probe copy on the engine has fewer than two reports since it started.
    bool pending(const std::string& engine) const;
};
```

- [ ] **Step 1: Write the failing tests.**
  - `test_pace_median`: three copies with interval rates 1, 2 and 9 give 2.
  - `test_pace_unknown_after_start`: a `started()` makes `pace()` return −1 until a copy reports twice after it.
  - `test_pending`: a takeover copy is pending until its second report; an ordinary copy is never pending.
  - `test_pace_two_phases`: copies of phases 1 and 2 on "pc/cuda16" both count, and a pending takeover in phase 2 makes `pending("pc/cuda16")` true.
- [ ] **Step 2:** Run `ctest --test-dir build -R test_pace_board`. Expect FAIL.
- [ ] **Step 3:** Implement with a per-engine epoch, which `started()` increments. Each report records the epoch.
- [ ] **Step 4:** Run the test. Expect PASS.
- [ ] **Step 5: Commit:** `git commit -m "Add PaceBoard: each engine's current pace across phases"`.

### Task 3: Progress and dropping in the play loops

**Files:**
- Modify: `include/azgo/selfplay_slice.hpp` (`GameSource`, `EngineRun`), `src/selfplay_slice.cpp` (`EngineEvaluator`, `playSelfPlayQueue`)
- Modify: `include/azgo/arena.hpp` (`ArenaGameSource`), `src/arena.cpp` (`QueueEvaluator`, `playArenaQueue`)
- Test: `tests/test_selfplay.cpp`, `tests/test_arena.cpp`

**Interfaces:**
- Produces (on both `GameSource` and `ArenaGameSource`, each with the default given):

```cpp
virtual const std::atomic<bool>* dropFlag(int index) { return nullptr; }  // asked once per game, after next()
virtual void progress(int index, long long evaluations, double seconds) {}
virtual void abandoned(int index) {}   // the copy was dropped: no done() for it
```

- Also produced:
  - `long long EngineRun::progressEvery = 0;` (0 means never);
  - `struct GameDropped {};` in `selfplay_slice.hpp`.
- **How the wrappers behave:** `EngineEvaluator` and `QueueEvaluator` throw `GameDropped` when the game's drop flag is set, checked where they already check `cancel`. They call `progress` each time the game's evaluations cross a multiple of `progressEvery`.
- **How the worker behaves:** it catches `GameDropped` and calls `abandoned(i)`. It also calls `abandoned(i)` instead of `done` when the flag is set at the game's end. Then it takes its next game. A dropped game's positions are not counted.

- [ ] **Step 1: Write the failing tests.**
  - `test_queue_drop_and_progress` (self-play): a source over 4 games of 5×5 (`progressEvery = 8`, 8 simulations) sets game 2's flag after its first progress report. It asserts:
    - games 0, 1 and 3 have `done` called, with records identical to `playSelfPlayGames`;
    - game 2 has `abandoned` called and never `done`;
    - every game's progress evaluations rise by at least 8 between reports;
    - `stats.positions` is the sum of the three games' positions.
  - The arena twin, `test_arena_queue_drop_and_progress`, does the same in `tests/test_arena.cpp`.
- [ ] **Step 2:** Run `ctest --test-dir build -R 'test_selfplay$|test_arena$'`. Expect FAIL.
- [ ] **Step 3:** Implement as described in Interfaces.
- [ ] **Step 4:** Run them, then the whole suite: `ctest --test-dir build`. Expect all to PASS, since the defaults change nothing.
- [ ] **Step 5: Commit:** `git commit -m "Let play loops report progress and abandon a dropped game"`.

### Task 4: Stream protocol: progress, drop, acknowledgement

**Files:**
- Modify: `include/azgo/selfplay_stream.hpp`, `src/selfplay_stream.cpp`
- Test: `tests/test_selfplay_stream.cpp`

**Interfaces:**
- **Consumes:** Task 3's source hooks.
- **Frame and command additions** (also document them in the header's protocol comment):
  - `AZSP` progress: `i32 index, u64 evaluations, f64 seconds`;
  - `AZSD` dropped: `i32 index`;
  - command `drop <index>`.
- Produces:

```cpp
std::string streamProgressFrame(int index, long long evaluations, double seconds);
std::string streamDroppedFrame(int index);
struct StreamProgress { int index = 0; long long evaluations = 0; double seconds = 0; };
// StreamFrames::next kinds gain 'P' and 'D'.
// StreamChecker:
StreamProgress progress(const std::string& payload);  // refused: before hello, index outside the job
int droppedAck(const std::string& payload);           // refused: an index never dropped
void dropped(int index);                              // the coordinator dropped it: forget it was returned
```

- **What the process does:**
  - `CommandSource` sets `run.progressEvery = 10 × simulations` from the job.
  - It writes a progress frame from `progress()`.
  - On `drop i`:
    - if i is ready but not started, it removes it;
    - if i is running, it sets that game's flag;
    - in every case it writes `AZSD i`. For a running game, it writes it once the worker has abandoned the game (`abandoned()`).
  - A later `play i` is accepted once the `AZSD` for i has been written. `given_` forgets i at that point.
  - A dropped game's positions are left out of the end frame's statistics.
- [ ] **Step 1: Write the failing tests**, in-process with `runStreamJob` over pipes, as the existing stream tests do:
  - `test_progress_frames`: a game of 5×5 with 8 simulations yields at least one `AZSP` before its `AZSG`, with rising evaluations.
  - `test_drop_running_game`: after `play 0` and the first `AZSP` for 0, send `drop 0`. Expect an `AZSD 0`, no `AZSG` for 0, and an end frame whose positions the checker accepts.
  - `test_drop_finished_game`: `drop` of an index whose `AZSG` was already written still gives `AZSD`.
  - `test_drop_then_play_again`: `drop 1`, read `AZSD 1`, `play 1`. Expect `AZSG 1`, verified, with a record equal to a fresh game 1.
  - `test_drop_late_frame`: when the checker sees `AZSG i` after `checker.dropped(i)`, the coordinator side discards it. This is a pure `StreamChecker` test: `game()` for a dropped index does not throw and is flagged as late (`StreamGame::late = true`; add that field).
  - `test_checker_refuses_progress`: progress before the hello, or for an index outside the job, throws `SliceError`.
- [ ] **Step 2:** Run `ctest --test-dir build -R test_selfplay_stream`. Expect FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run it, then the whole suite. Expect PASS.
- [ ] **Step 5: Commit:** `git commit -m "Stream protocol: progress frames, drop and its acknowledgement"`.

### Task 5: Config keys

**Files:**
- Modify: `include/azgo/config.hpp`, `src/config.cpp` (key table near `readmit_seconds`, `checkConsistency`)
- Test: `tests/test_config.cpp`

**Interfaces:**
- Produces:
  - `bool Config::tailTakeover = false;` (key `tail_takeover`, true|false);
  - `std::vector<EngineSpec> Config::arenaTailEngines;` (key `arena_tail_engines`, `parseEngineList` syntax, shares ignored).
  - Both are tunable, like `readmit_seconds`.
- [ ] **Step 1: Write the failing tests.**
  - Both keys round-trip through print and parse.
  - `checkConsistency` refuses an `arena_tail_engines` item that is also in `arena_engines` (the message names it), and refuses `arena_tail_engines` with `arena_allocation = static`.
  - The defaults print as `false` and an empty string.
- [ ] **Step 2:** Run `ctest --test-dir build -R test_config`. Expect FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the test. Expect PASS.
- [ ] **Step 5: Commit:** `git commit -m "Add tail_takeover and arena_tail_engines"`.

### Task 6: Takeover in `DynamicPhase`

**Files:**
- Modify: `include/azgo/coordinator.hpp` (a `PaceBoard pace_` member; `distributed_probe::slowEngine`), `src/coordinator.cpp` (`DynamicPhase`, `QueueSource`, `session`, `run`)
- Test: `tests/test_dynamic_selfplay.cpp`

**Interfaces:**
- **Consumes:** Tasks 1–5.
- **Produces:**
  - `void distributed_probe::slowEngine(const std::string& engine, double secondsPerEvaluation);`. It slows each evaluation of that engine. It applies to local engines, and to remote ones run with `useInProcessTransport(true)`. The wiring is the builder's (e.g. `EngineRun::evaluationDelay`, a test-only field). A run's configuration cannot reach it.
  - Each phase takes a unique id for the board (a counter on the Coordinator).
- **The behaviour**, all only when `cfg_.tailTakeover` and not in forced mode:
  - **Progress:**
    - from a local `QueueSource::progress` or a stream `AZSP`, the phase calls `queue->progress` and `pace_.report`;
    - a shadow with `kMinReports` reports is resolved with `resolveProbe`, using `pace_.pace(name)`.
  - **Taking over:**
    - when `take()` gives `kWait` and `queue->queued() == 0`, and `!pace_.pending(name)`, the engine calls `takeOver(k, pace_.pace(name), now())`;
    - this happens in the remote feeder loop and in the local `QueueSource::next`;
    - a takeover or probe calls `pace_.started(name, phase, i, true)` and is played like a handout.
  - **Drops:**
    - a takeover, or a committed probe, drops the holder's copy;
    - an abandoned probe drops the taker's shadow;
    - a drop is `queue->dropCopy` plus, for remote engines, `drop i` in the next batch of commands, or, for local ones, setting that copy's flag;
    - `AZSD` or `abandoned()` calls `queue->acknowledged` and `pace_.ended`.
  - **Frames that are not records:**
    - a game frame whose index the session no longer holds is discarded silently, not counted, and acknowledges the drop: it is late after a drop, or it is a shadow's frame;
    - it is not an error.
    - When it is a shadow's frame, call `dropShadow`.
  - **Failure:** a failed session also calls `dropShadow` for its shadows, and acknowledges its unacknowledged copies.
  - **Notes** (one per event):
    - `took over game I from E (W evaluations in; predicted Xh left there, Yh here)`;
    - `probe of game I on E: committed|abandoned`;
    - at the phase's end, `tail M min (no unstarted game from T s; N games taken over)`, if the queue ever emptied.
  - **Reports:** the report note adds `took over N; gave up M` when either is nonzero.
- [ ] **Step 1: Write the failing tests** in `tests/test_dynamic_selfplay.cpp`. Use 12 games and 2 local engines, local/naive A and local/naive B, both of one arithmetic, so the records equal `whole(g)`. Set `distributed_probe::slowEngine("local/naive@A", ...)`; use the engine names the fixture already uses for two local items.
  - `test_takeover_off_is_unchanged`: `tailTakeover = false` with a slow engine. The records equal `whole(g)`, no note contains "took over", and the reports are as today.
  - `test_takeover_local_slow_engine`: `tailTakeover = true`, engine A slowed 20× and B fast.
    - At least one "took over" note appears.
    - The records equal `whole(g)` (same arithmetic, so the taker's copy is the same game).
    - `checkBookkeeping` passes.
    - Every `assignment()` entry for a taken-over game names B.
  - `test_takeover_remote_victim`: a fake remote (`useInProcessTransport(true)`) slowed, plus a fast local engine. The session gets `drop`, its `AZSD` is consumed, and the session ends cleanly (no failed streams). The records equal `whole(g)`.
  - `test_takeover_forced_assignment_never`: `forceAssignment` with takeover on gives no takeover.
- [ ] **Step 2:** Run `ctest --test-dir build -R test_dynamic_selfplay`. Expect FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run it, then the whole suite. Expect PASS, including every existing dynamic and arena test unchanged.
- [ ] **Step 5: Commit:** `git commit -m "Take over the last games of a dynamic phase"`.

### Task 7: Arena tail engines

**Files:**
- Modify: `include/azgo/coordinator.hpp` (`std::atomic<int> selfplayUnstarted_{-1}`), `src/coordinator.cpp` (`DynamicPhase` constructor and `run()`; `playDynamic` sets and clears the flag; `playArena` passes `cfg_.arenaTailEngines`)
- Modify: `README.md` (the dynamic allocation section): the two keys, what the notes mean, and the default off.
- Test: `tests/test_distributed_arena.cpp`

**Interfaces:**
- **Consumes:** Task 6.
- **The flag:** `selfplayUnstarted_` is −1 when no self-play phase is running. Otherwise it is that phase's `queue->queued()`, updated under the phase's mutex after each take or requeue.
- **Tail engines in a wave:**
  - They are constructed after the fallback engine, inactive, and are not counted in `listed`.
  - `run()`'s loop joins one when all of these hold:
    - `tailTakeover`;
    - `queue->queued() == 0`;
    - `selfplayUnstarted_ <= 0`.
  - Joining means `addEngine(concurrency)`, a note `E joins the wave's tail`, and `runEngine`.
  - A joined tail engine takes requeued games like any engine. When its sessions fail, it retires, with no readmission.
  - Its report note starts with `tail engine`.
- [ ] **Step 1: Write the failing tests.**
  - `test_arena_tail_engine_joins_at_tail`: a dynamic wave with arena engine local/naive A, slowed, and tail engine local/naive B.
    - B's first handout comes after the queue emptied (check through the notes' order: "joins the wave's tail" comes after the last ordinary handout).
    - At least one takeover by B.
    - The match results equal `test_dynamic_arena_equals_static`'s expectation for the same wave.
  - `test_arena_tail_waits_for_selfplay`: with `selfplayUnstarted_` held above 0, through a test hook `distributed_probe::selfplayUnstarted(int)`, B never joins. After it is set to 0, B joins.
  - `test_arena_tail_takes_requeued_games`: arena engine A's session fails once (`failSession`) after B joined; B plays the requeued games, and the results are complete.
- [ ] **Step 2:** Run `ctest --test-dir build -R test_distributed_arena`. Expect FAIL.
- [ ] **Step 3:** Implement. Update the README.
- [ ] **Step 4:** Run it, then the whole suite. Expect all to PASS.
- [ ] **Step 5: Commit:** `git commit -m "Let tail-only engines join an arena wave's tail"`.

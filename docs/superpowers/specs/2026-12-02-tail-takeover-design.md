# Tail takeover: idle engines replay the last games of a phase

Mark Castelluccio, with assistance from Claude (Anthropic). 2026-12-02.

## Why

A dynamic phase (self-play with `selfplay_allocation = dynamic`, an arena
wave with `arena_allocation = dynamic`) ends with a tail. Once the queue has
no unstarted game, each engine plays out the games it holds and then idles.
On the live 19×19 run (20×256, 1,600 simulations) a game takes 4–5 hours on
every engine:

| engine | games in flight | hours per game (gen 13) |
|---|---|---|
| pc/cuda16 | 128 | ~5.3 |
| local/coreml_gpu | 64 | ~4.1 |
| local/ane | 16 | ~4.6 |
| mini1/ane, mini2/ane | 8 | ~3.7–4.2 |

The PC is fast because it plays many games at once, not because one game
is fast. In generation 13 the PC finished its last game at about 09:33
and then idled until generation 14 started at 11:22. The run waited for
two things: mini1's last self-play games (back at 11:21) and generation
12's arena, which the PC does not play (its last game came back at 11:16).
A generation commits only when both its arena and the next generation's
self-play are done. So both tails have to shrink for the run to gain.

The idle capacity at the tails, mostly the PC and the Studio GPU, is about
1–1.5 h of a ~22.5 h generation. That is the most this change can win,
about 5 %.

A GPU engine holding few games plays each of them much faster than at full
load, because its batches shrink and each game's searches stop waiting on
the others'. The PC at full load runs about 32 evaluations/s per game.
How fast it runs one game alone has not been measured: an estimate is
minutes per game, not hours. This design takes that speed into account
from live measurement, not from a constant.

## The idea

At a phase's tail, an engine with free capacity **takes over** a game that
another engine is still playing:

- The slower copy is **dropped**: its engine stops playing it at once.
- The taking engine plays the game **from the start**. It uses the same
  game index, so the same seed (`deriveSeed(..., i)`). The copy is the
  same game up to the engines' arithmetic.
- The kept record is **always** the taker's. It is never "whichever copy
  finishes first".

Mark chose this over two other approaches (2026-12-02):

- **Moving the half-played game** to the faster engine. It saves the moves
  already played, but it needs suspend and resume in the game loop and a
  record split across engines. The PC's otherwise idle capacity pays for
  the replay, so the extra gain is small.
- **Configuration only: adding the PC to `arena_engines`.** It needs no
  code, but it probably does not shorten the arena's tail, since those
  games still take hours each.

## Goals

1. **Takeover in both kinds of dynamic phase:** self-play and arena waves.
   Engines can be local or remote.
2. **Arena tail engines:** a new key names engines that are not arena
   engines (the PC, the Studio GPU). Each joins an arena wave only at its
   tail, and only to take over games.
3. **Decisions from live measurement:** a takeover happens only when the
   taker is predicted to finish its fresh copy well before the current
   holder finishes the game.
4. **Visibility:** the log and the engine manifests say who took over what,
   and how long each phase's tail lasted, so the gain can be judged on the
   first generations.
5. **Rollout:** the live run (`runs/19x19-agz256`) switches at a generation
   boundary with a stop and a resume, like r44 and r45.

## Non-goals

- Moving a game in progress (approach 2 above).
- Racing two copies and keeping the first back.
- Changing the handout rule (`GameQueue::take`'s in-time rule) for
  unstarted games.
- Changing what any game computes. The algorithm, its settings and the
  arena's matches, gating and Elo are unchanged. This is scheduling only.
- Static allocation (`selfplay_allocation = static`, `arena_allocation =
  static`): unchanged.

## Anti-goals (a failure even if it works)

- **Length bias.** The decision to take over a game uses its holder's
  progress, which is how long the game is. So the kept copy must be the
  taker's, whatever happens to the dropped copy. A dropped copy's frame
  that arrives anyway (a race with `drop`) is discarded, never kept. The
  taker's copy is a draw independent of that decision, so the kept games
  stay an unbiased sample.
- **A game index lost or recorded twice.** The merge still refuses a
  missing or doubled index.
- **Thrash.** A game moves at most once by takeover. A taker's failure
  requeues the game normally, as any failure does.
- **The bulk of a phase slowed.** Takeovers happen only when no unstarted
  game is left. An arena tail engine joins only when the concurrent
  self-play phase also has no unstarted game, so it never takes the PC or
  the Studio GPU away from self-play's bulk.
- **Default runs changed.** With `tail_takeover = false` (the default)
  every run is byte-identical to main, and the existing tests pass
  unchanged.

## Constraints

- Stay faithful to AlphaGo Zero: scheduling only.
- The stream protocol changes, so remotes must run the new build. The
  existing hello build check refuses a mismatch.
- Never commit host names, user names, IP addresses or home paths.
- The live run's binaries, its scripts and the remote `~/azgo-cluster-r45`
  trees are not touched. The new build goes into new trees.
- `GameQueue` stays pure bookkeeping: no threads and no clock (every call
  takes `now`). The takeover rule lives there, so `tests/test_game_queue.cpp`
  can simulate it.

## Design

### Configuration

- `tail_takeover = false | true`. Default false. It is tunable on resume
  (`--set`), and it applies to both dynamic phase kinds.
- `arena_tail_engines = <engine list>`. Default empty. These engines join
  an arena wave only for takeover. The list has the same syntax as
  `arena_engines`. Each item needs a share, as in `arena_engines` (e.g. `:1`), and the share is ignored: an engine's capacity
  is its usual `dynamicWorkers` concurrency. An engine already listed in
  `arena_engines` is refused (checkConsistency).
- For the live run: `tail_takeover = true`, and `arena_tail_engines =
  pc/cuda16:1, local/coreml_gpu:1`.

### Progress

A takeover decision needs each in-flight game's progress.

- **Stream:** a new frame, `AZSP` progress: i32 index, i32 plies so far,
  f64 seconds since that game started. The process sends it for a game
  every 10 plies. StreamChecker accepts progress frames only for an index
  that the session holds and has not returned.
- **Local engines:** `GameSource` and `ArenaGameSource` gain a
  `progress(index, plies)` call made after each move. The default does
  nothing. The coordinator's QueueSource records the progress. Local games
  can report every ply, because the call is cheap.
- **The queue:** `GameQueue` keeps, for each game in flight, its handout
  time and its latest (plies, time) report.

### Dropping a copy

- **Stream command:** `drop <index>`. The process abandons that game at its
  next evaluation: the worker throws the game away and takes the next
  game. If the game already ended and was written, the command is
  ignored. An abandoned game's positions and evaluations are left out of
  the end frame's totals.
- **Acknowledgement:** after a `drop <index>` the process writes a new
  frame, `AZSD` dropped: i32 index. It writes this whether it abandoned the
  game or had already written it. Every frame for that index before the
  `AZSD` belongs to the dropped copy.
- **Replaying an index:** `play <index>` may name an index the session
  dropped earlier. This happens when the taker failed and the game was
  requeued. The coordinator sends it only after that index's `AZSD`, so a
  late frame of the dropped copy can never be mistaken for the replay's.
- **Local engines:** QueueSource answers `dropped(index)`. The play loop
  checks it each move and abandons the game the same way. The local
  equivalent of the acknowledgement is the worker's return from that game.
- **Coordinator:** a game frame or progress frame for an index dropped from
  that session, arriving before its `AZSD`, is discarded silently. It is
  not an error, and it is not counted. StreamChecker learns of each drop
  (`checker.dropped(i)`) so its bookkeeping matches, and so do its
  returned-index and positions checks.

### The takeover rule (`GameQueue`)

`int takeOver(int engine, double secondsPerPly, double now)` returns the
index of the game that `engine` should now take over, or `kWait`.
- `secondsPerPly` is the taker's current pace, measured by the coordinator
  (see "One pace per engine, across phases"). It is negative when unknown.
- **On success, ownership moves:** the game leaves its holder's in-flight
  set and enters the taker's, with its handout time set to now.
- **The holder:** the caller learns it from `GameQueue::lastVictim()` (or
  the call's out-parameter, the builder's choice), so it can send the
  drop.

It considers a takeover only when all of these hold:

- takeover is on (a flag set by the coordinator) and the queue is not in
  forced mode;
- no unstarted game is queued;
- the taker has a free slot (in flight < its concurrency);
- the taker has no takeover or probe that has not yet reported progress,
  in either phase. Takeovers go one game at a time, so each new one is
  judged at the taker's measured load.

The candidates are games in flight on another engine that:

- have never been taken over;
- have reported at least 20 plies (`kMinPlies`).

For each candidate, the rule compares the holder's time left with the
taker's time for a fresh copy:

- **Expected length** of a game that has reached p plies: Lp is the mean
  final length of this phase's finished games longer than p. With fewer
  than 5 such games (`kMinSample`), use 1.25 × p.
- **Holder's time left:** `R = (Lp − p) × s_f`, where s_f is that game's
  own seconds per ply so far (its elapsed time ÷ p).
- **Taker's time for a fresh copy:** `T = L0 × s_e`. L0 is the mean length
  of every finished game in the phase. s_e is `secondsPerPly`.
- **Take over** the candidate with the largest R, if `T × 1.25 < R`
  (`kTakeoverMargin`). Otherwise wait.

**Probes, when s_e is unknown.** A taker with no measured pace (it holds
no game in either phase, or none has reported since its load changed)
does not take a game over outright. It plays a **shadow** copy of the
candidate with the largest R:

- **The holder keeps playing** the game. Nothing is dropped yet.
- **Once the shadow has reported progress** (one progress interval), the
  taker's pace is measured at its new load. The coordinator then decides
  with the rule above:
  - **commit** if `T × 1.25 < R`: ownership moves to the taker, and the
    holder's copy is dropped;
  - otherwise **abandon**: the shadow is dropped, and the holder keeps the
    game.
- **The game stays eligible:** a probe that is abandoned does not set the
  once-only flag.
- **If the holder finishes the game before the decision**, its record is
  kept and the shadow is dropped. A takeover never happened.
- **If the shadow finishes before the decision**, its record is discarded.
  Keeping it would be racing. With a 10-ply interval this should not
  happen.

The commit decision rests on the taker's pace and the holder's progress,
never on how the shadow's game turned out. The kept copy is still the
holder's or, once committed, always the taker's. So probes keep the
kept games unbiased.

A probe costs at most one interval's work on an engine that would
otherwise idle. Any engine may probe, including a slow one that went idle
first. A probe that shows it slower than the holder is abandoned, so a
mini cannot strand a game that the PC could take later.

**`GameQueue` calls for probes:**
- `probe(engine, now)` hands out the shadow;
- `commitProbe(engine, index, now)` and `abandonProbe(engine, index)`
  resolve it.

A shadow counts toward the taker's in-flight slots but not as the game's
holder. Its frames are not records.

**One pace per engine, across phases.** The PC and the Studio GPU can
play self-play's tail and an arena wave's tail at once, so one phase's
view of their load is wrong. The coordinator keeps one pace board per
engine (machine and backend), shared by both phases. It holds:

- each game in flight on that engine, in either phase, with its latest
  seconds per ply;
- whether a takeover or probe there awaits its first progress report.

s_e is the median of that engine's most recent per-ply rates, from games
that reported after its last load change. It is unknown (negative) if
there are none. `GameQueue` stays pure: the coordinator reads the board
and passes s_e in.

The constants (`kMinPlies`, `kMinSample`, 1.25, the 10-ply progress
interval) are the builder's to tune with the simulation. Their values and
the reasons go in the plan.

### Arena tail engines

A wave's `DynamicPhase` gets these engines as extra queue engines. They are
inactive until they may join:

- the wave has no unstarted game;
- `tail_takeover` is on;
- the coordinator's self-play phase, if one is running beside the wave,
  has no unstarted game. The coordinator keeps a flag for this; the
  self-play phase sets it when its queue empties.

A joining engine is added (`GameQueue::addEngine`) and runs like any
engine of the wave. A remote one opens a session, so the wave's networks
are uploaded at that point.

- **The games it plays:** it joins when there are no unstarted games, so
  it mostly takes over games. If an arena engine's session fails and its
  games go back to the queue, the tail engine may take them like any
  engine, so the fast idle engine absorbs the failure.
- **If it fails:** it is retired for the wave, with no fallback role and
  no readmission. Its report says "tail engine".

### Notes and records

- **One note per takeover:** `note: generation 13: pc/cuda16 took over game
  812 from mini1/ane (ply 143; predicted 1.9 h left there, 0.3 h here)`.
- **The tail's length**, once per phase: `note: generation 13: tail 41 min
  (last game handed out at …; 7 games taken over)`.
- **selfplay-engines.csv and arena-engines.csv:** the note column adds
  "took over N; gave up M".
- **selfplay-games.csv:** unchanged. It already records who played each
  game: the engine that finished it, which is the taker.

### Failure interplay

- **A taker's session fails:** its held games, taken-over ones included,
  requeue as today. A requeued game is a queued game: any engine may take
  it, including its first holder. The once-only flag stays set on that
  game, so it cannot be taken over again.
- **A holder's session fails after a drop:** the dropped game is no longer
  among its held games, so nothing changes.
- **Readmission, retirement and the fallback engine:** these work as
  today. A readmitted engine may take over games like any other.

## Testing (to be specified fully in the plan)

- **`test_game_queue`:** the takeover rule's conditions one by one; the
  one-at-a-time rule; probes (commit, abandon, holder finishes first,
  shadow finishes first); never twice; ownership and `held`; requeue after
  a taker fails.
- **Pace board:** one engine in two phases' tails; a pace measured after
  a load change; unknown pace leading to a probe.
- **Drop acknowledgement:** a `drop`, a late frame, the `AZSD`, then
  `play` of the same index, which is accepted.
- **Simulation:** a phase like generation 13's engines and per-game times,
  with and without takeover. The tail is shorter, and every game finishes
  exactly once.
- **Stream:** progress frames; `drop` of a game in flight, of a finished
  game, and then `play` of the same index again; end-frame totals; the
  checker rejects progress for an index the session does not hold.
- **`test_dynamic_selfplay` and `test_distributed_arena`:** a slow fake
  engine and a fast one at the tail. The fast one takes over, the slow
  one's late frame is discarded, and the records match the taker's. An
  arena tail engine joins only at the tail, and only once self-play has no
  unstarted game.
- **Default path:** with `tail_takeover = false`, results are byte-identical
  to the existing tests' results.

## Rollout

1. Build, test, merge and push, at Mark's request.
2. Freeze `runs/bin-r46`. Sync the remotes into new `~/azgo-cluster-r46`
   trees through `hosts-r46`, and check the fingerprints.
3. Write `r46-job.sh`, following r45-job.sh: stop the old job script, take
   the leases, wait for the next commit with `stop_after_generation.sh`,
   swap the hosts file (keeping `hosts.r45`), and resume with
   `--set tail_takeover=true --set arena_tail_engines=pc/cuda16:1,local/coreml_gpu:1`.
4. Judge the change on the next 2–3 generations, against generation 13's
   baseline (the PC idle for about 1 h 50 min, the generation done at
   11:22). Use the tail notes and the takeover notes.
5. Rollback: resume with `--set tail_takeover=false` on the same build, or
   restore `hosts.r45` and resume with `bin-r45`. Once the run has resumed
   on the new build, its `config.cfg` has the `tail_takeover` and
   `arena_tail_engines` lines, which `bin-r45` refuses as unknown keys:
   delete both lines from the run's `config.cfg` before resuming with it.

## Calls made after the builder review (Claude's, 2026-12-02)

- **The `AZSD` drop acknowledgement.** Without it, a `play` of an index
  after a `drop` of that index could not be told apart from the dropped
  copy's late frame.
- **Shadow probes.** An engine with no measured pace may not take a game
  outright. A probe is committed only if the measured pace passes the rule.
  The once-only flag is set only on commit. This stops an idle mini from
  stranding a game, and stops a full-load pace from blocking the PC
  forever.
- **One pace board per engine, shared across phases.** The alternative,
  the arena join waiting until the engine holds no self-play games, would
  give up most of the gain, because the PC drains its 128 self-play games
  for hours.
- **Tail engines may play requeued arena games.**
- **Progress is counted in evaluations, not plies (planning call).** A
  game's work is the evaluations it has used so far. The play loops'
  evaluator wrappers already count evaluations, so no game function changes
  signature. A finished game's length is its evaluation total, which the
  stream already sends.
  - **What it replaces:** every "ply" above reads as "evaluation".
  - **The reporting interval:** progress is reported every
    10 × `simulations` evaluations, which is about 10 plies.
  - **`kMinPlies` becomes `kMinReports`:** two reports.
- **No second copy of a game on one engine (planning call).** An engine is
  never handed a game while an earlier copy of it there is dropped but not
  yet acknowledged. The queue tracks those copies. So no copy needs an
  identity beyond its index.
- **Only a remote tail engine retires (final review call).** "If it fails:
  it is retired for the wave" above applies to remote tail engines, whose
  sessions fail and requeue their games as any remote engine's do. A
  local tail engine whose backend fails stops the wave, as any local
  engine's failure does today. Retiring a local engine safely would need
  new requeue handling for local workers, which nothing else needs.

## Left to the builder

- The constants above, tuned with the simulation.
- How `takeOver` reports the holder (`lastVictim()` or an out-parameter).
- How the play loops check for a drop (per move or per evaluation),
  provided abandoning a game takes at most one move's time.
- The exact wording of the notes, within the shapes above.

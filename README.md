# AlphaZero Go

A from-scratch C++17 implementation of AlphaZero — self-play plus PUCT
Monte Carlo tree search guided by a residual neural network — for the game
of Go on boards from 5×5 to 19×19. It is a **teaching example**, the
successor to `alphazero-tictactoe`: every moving part (rules, convolutions,
backpropagation, search, self-play, training, evaluation) is written
directly, with no machine-learning library, and explained in
`docs/algorithm-explained.md`. It is not meant to be a strong Go engine.

Every number below comes from `docs/results/`, measured on one Apple M4
with 10 cores.

## Build

Requires CMake ≥ 3.16 and a C++17 compiler. The default build uses only the
C++ standard library:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Optionally, matrix multiplication can use BLAS (Apple Accelerate on macOS,
OpenBLAS elsewhere):

```bash
cmake -S . -B build-blas -DCMAKE_BUILD_TYPE=Release -DAZ_USE_BLAS=ON
cmake --build build-blas -j
ctest --test-dir build-blas --output-on-failure
```

On Linux both builds work the same way; the BLAS one needs the OpenBLAS
headers (`apt install libopenblas-dev` on Ubuntu). They pass every test on
Ubuntu 24.04 (x86-64, g++ 13, OpenBLAS 0.3.26). OpenBLAS rounds a few last
bits differently from Accelerate, so a `blas` run on Linux is reproducible
on its own machine but not bit for bit equal to one on a Mac. Distributed
self-play's child processes get none of the coordinator's open files
through glibc 2.34's `posix_spawn_file_actions_addclosefrom_np` (CMake warns
when it is missing). On kernels before 5.9 glibc does this by listing
`/proc/self/fd`, so `/proc` must be mounted there.

On an Apple-silicon Mac (M1 or later), the network can also run on the GPU
(`backend = metal`, below). That build turns BLAS on too:

```bash
cmake -S . -B build-metal -DCMAKE_BUILD_TYPE=Release -DAZ_USE_METAL=ON
cmake --build build-metal -j
ctest --test-dir build-metal --output-on-failure
```

It needs only the Command Line Tools, not Xcode. The GPU kernels
(`src/metal/kernels.metal`) are embedded in the library and compiled by
macOS when a program first uses the GPU, so no `metal` shader compiler runs
at build time.

On Linux with an NVIDIA GPU, the network can run on it as a self-play
engine (`pc/cuda`, under **Distributed self-play**). That build needs the
CUDA toolkit (`nvcc`, CMake 3.18 or later) and turns BLAS on too:

```bash
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DAZ_USE_CUDA=ON \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc   # if nvcc is not on the PATH
cmake --build build-cuda -j
ctest --test-dir build-cuda --output-on-failure
```

It builds machine code for one GPU architecture only, `AZ_CUDA_ARCHITECTURES`
(default `89-real`, the RTX 40 series), and no PTX, so a driver never
recompiles the kernels (`src/cuda/kernels.cu`) and changes their bits. A
build for another architecture refuses to run, with the setting to use
(e.g. `-DAZ_CUDA_ARCHITECTURES=86-real` for an RTX 30). The same build has
`cuda16`, the 16-bit engine on the tensor cores (sm_80 or newer; see
**Extending to the GPU**). Neither `cuda` nor `cuda16` is ever a run's own
`backend`: training, the arena and the tools stay on the CPU or Metal.

On a Mac with macOS 15 or later, the network can also be evaluated in
16-bit floating point by Core ML, on the Neural Engine or the GPU, as the
self-play and arena engines `ane` and `coreml_gpu` (**The Core ML
engines**, below). That build turns BLAS on too, and is usually combined
with Metal:

```bash
cmake -S . -B build-metal-coreml -DCMAKE_BUILD_TYPE=Release -DAZ_USE_METAL=ON -DAZ_USE_COREML=ON
cmake --build build-metal-coreml -j
ctest --test-dir build-metal-coreml --output-on-failure
```

It too needs only the Command Line Tools: the program writes the Core ML
model itself and macOS compiles it at run time, with no Python and no
converter.

Each build has 39 component tests plus an integration smoke test and a
check of the build ID script (41 in ctest; `ctest -N | tail -1` prints
`Total Tests: 41`). The GPU tests,
`test_metal`, run only in a build configured with `-DAZ_USE_METAL=ON` on a
Mac with a usable GPU, `test_cuda` and `test_cuda16` only in one
configured with `-DAZ_USE_CUDA=ON` on Linux with an NVIDIA GPU (sm_80 or
newer for `test_cuda16`), and `test_coreml`'s device checks only in one
configured with `-DAZ_USE_COREML=ON` on a Mac whose Neural Engine or GPU
Core ML can use (its model-writer checks run in every build); elsewhere
ctest reports them as Skipped (`test_cuda` fails instead when a GPU is
present but the build's architecture is not its). The smoke test checks `backend = metal`
end to end in a Metal build and its refusal in the others, and a cuda
engine likewise in a CUDA build. It also runs `tools/gtp_match.py`, so it needs `python3` on
the path.

**The presets in `configs/` say `backend = blas`**, because BLAS is 2.9×
faster on 5×5 and 18× faster on 19×19 (`docs/results/bench.txt`). Use them
with the `build-blas` binaries. On the default build, add
`--set backend=naive` to `train` (and pass `--backend naive` to `arena`,
`analyze` and `gtp`, which is their default); otherwise `train` stops with
`error: backend 'blas' not available: rebuild with -DAZ_USE_BLAS=ON`.

## Usage

Seven programs are built next to the tests. Each prints its options with
`--help`. `gtp` plays other Go programs and is described in Playing other
programs via GTP below; `selfplay` plays one slice of a generation's
self-play, or of an arena wave, for distributed self-play and the
distributed arena, or with `--stream` the games a coordinator names one
by one (dynamic allocation), described in Distributed self-play below.

**`train`** runs the generation loop (self-play, training, checkpoint,
arena, commit; with `pipeline = on` a generation's training and arena
beside the next one's self-play, see Pipelined generations below). A new
run copies the config into the run directory:

```
$ ./build-blas/train --config configs/5x5.cfg --run runs/5x5-seed1
starting runs/5x5-seed1 at generation 0; effective config (saved to runs/5x5-seed1/config.cfg):
...
gen 1 | selfplay 200 games avg 43.1 plies 6.5s | train loss p 2.85 v 0.49 lr 0.02 2.3s | arena elo 445.6 vs-prev 0.95 (distinct 19/20) 0.4s
...
gen 60 | selfplay 200 games avg 43.3 plies 7.7s | train loss p 1.73 v 0.09 lr 0.002 2.5s | arena elo 1117.5 vs-prev 0.50 (distinct 13/20) 2.0s
done: generation 60 in runs/5x5-seed1
```

These lines are from the reference runs, made before the arena chose its
opponents by rating. The arena part of the line now lists every opponent
with the new network's score, in the form `vs 149:0.55 120:0.70
ref1:0.40` (fixed players by name: `bot100` for a bot, `ref1` for a
reference network, see below), and adds `promoted` when the generation is
promoted into the reference set. `references.csv` in the run directory
lists the reference set with ratings, fixed players included.

`--set key=value` overrides any config key and `--generations N` trains
until generation N; the reference runs used, for example,
`--set seed=2` and `--generations 2`:

```
$ ./build-blas/train --config configs/5x5.cfg --run runs/5x5-seed2 --set seed=2
$ ./build-blas/train --config configs/19x19.cfg --run runs/19x19-check --generations 2
...
gen 2 | selfplay 20 games avg 364.5 plies 6630.8s | train loss p 5.68 v 0.26 lr 0.02 380.7s | arena elo 206.2 vs-prev 0.50 (distinct 10/10) 771.6s
done: generation 2 in runs/19x19-check
```

`--resume` continues a run from its `state.bin`, the commit point written
at the end of every generation, so a run interrupted at any moment resumes
exactly. Tunable keys may be changed on resume; architecture keys may not:

```
$ ./build-blas/train --run runs/5x5-seed1 --resume
resuming runs/5x5-seed1 at generation 60; effective config (saved to runs/5x5-seed1/config.cfg):
...
done: generation 60 in runs/5x5-seed1
$ ./build-blas/train --run runs/5x5-seed1 --resume --set blocks=4
error: cannot change architecture keys on resume: blocks
```

**Threads.** `workers` (0 = every core) is how many self-play and arena
games run at once, one per thread. `train_threads` (0 = every core, the
default; otherwise 1–256, and a value above the core count uses the core
count) is how many threads share the training phase:
the validation loss and every SGD step, from assembling the batch to the
optimizer update. A run's results do not depend on either. Self-play
seeds each game from its index, and the training step cuts its work into
chunks fixed by the tensors' shapes: a channel, a block of 512 gemm
columns, 32k elements, 16 samples. Every value is computed by one chunk
with the same operations in the same order as on one thread, and batch
sums stay serial. So checkpoints, `state.bin` and the ratings are
byte-identical for every `train_threads`, on any backend. That is the
guarantee a run needs.

Whether they also match the single-threaded code from before the key
existed is a separate question. For the naive backend they do by
construction. For Accelerate it was measured on an M5 Max under macOS
27.0.1: a sweep of ~11,000 convolution shapes, plus byte-identical runs
of the old and new binaries. It was not measured for OpenBLAS or for
other chips and OS versions, where a column block of a gemm could round
differently from the whole call. Both keys are tunable on resume. The presets leave both at 0. On an 18-core M5 Max a 9×9 training
step at batch 256 takes 52 ms (6×64) and 93 ms (6×96) with all cores,
against 266 and 427 ms on one core before
([the design](docs/superpowers/specs/2026-10-08-multithreaded-training-design.md),
`docs/results/bench.txt`).

**Backends.** `backend` is `naive`, `blas` or `metal`. The presets say
`blas`. With `metal` (a build with `-DAZ_USE_METAL=ON`), self-play, the
arena and the validation loss evaluate the network on the GPU. Training
stays on the CPU with BLAS (training on the GPU is the next phase); the
bots need no network, and `grow` uses the naive backend as always. Each worker's search hands its leaves (`mcts_batch`, 8) to a
batching evaluator, and one dispatcher thread packs whatever is waiting,
from every game, into one GPU pass of at most `inference_batch` positions
(default 256; 1–1024 and at least `mcts_batch`). Two passes are in flight,
so one computes while the next fills.

An arena round plays its matches in waves rather than one after another.
The fixed players' calibrations form one wave, every opponent of the new
generation the next, and a promotion's calibration games the last, since
they depend on the round's result. A wave's games share one pool of
workers, with one set of evaluators per network for the whole wave: with
`metal`, one hub per network. The new network plays in every match, so its
hub gathers its searches from all of them into the same passes. Every game
keeps its seed, and results are added in the same order, so the result
files are identical to matches played one at a time
([the design](docs/superpowers/specs/2026-10-10-arena-gpu-design.md)).
`--rerate` plays its rounds the same way. With `metal`, `workers = 0` in
a run's arena rounds means every game of the wave at once (an arena game
has only one search in flight). The `arena` tool keeps the rule below. When a wave has several hubs, each keeps one pass
in flight rather than two, so the passes are fewer and larger.

With `metal`, `workers = 0` means twice the hardware threads: a worker
waiting for the GPU uses no CPU, so two groups of searches take turns. A
run prints which GPU it uses when it starts, resumes or re-rates:

```
gpu: Apple M5 Max, macOS 27.0.1, shaders b7b31a09 (inference: self-play, arena, validation)
```

On one machine and macOS version, a metal run is reproducible and resumes
byte for byte, and its results do not depend on `workers`,
`inference_batch` or timing. Every GPU kernel computes a position's
outputs from that position alone, in a fixed order, so which positions
share a pass cannot change a bit (explainer, chapter 03). Two things are
*not* the same:
- another Mac or macOS version, since macOS compiles the shaders and the
  shader hash in the `gpu:` line identifies them;
- a `blas` run, since the GPU rounds some sums differently, within 1e-5 of
  the CPU on the network's outputs.

`backend` and `inference_batch` are tunable on resume. A switch prints
`note: backend changed from blas to metal; from here on results differ in
the last bits from a run that kept blas`. A build without Metal refuses
`backend = metal` before writing anything: `backend 'metal' not
available: rebuild with -DAZ_USE_METAL=ON (macOS only)`. `arena`,
`analyze` and `gtp` take `--backend metal` too; `arena` also takes
`--inference-batch`.

`bot_simulations` and `reference_networks` cannot change on resume
either: bot k is arena player −k and the reference networks come after
the bots, so both lists are fixed for the life of a run. `state.bin`
records them, so a hand-edited `config.cfg` is refused too, as is a
reference network file whose bytes changed.

`--rerate` trains nothing. It replays only the arena over a run's
existing checkpoints with the current opponent selection, and writes
`DIR/rerate/` (`results.csv`, `elo.csv`, `references.csv` and a `log.csv`
with one row per generation). `state.bin` and `config.cfg` are left
untouched, and `--set` applies to the replay only. A run made before
`arena_opponents` changed meaning should be re-rated with the presets'
new value:

```
$ ./build-blas/train --run runs/9x9-main --rerate --set arena_opponents=2
```

Before the first generation it prints one `rerate calibration` line per
fixed player (its score against generation 0 and its rating), for example
`rerate calibration | ref1 vs 0: 0.26 of 80 games, elo -176.8`. `--set`
may also change the fixed players for the replay, for example measuring a
run against a strong frozen network instead of its bot:

```
$ ./build-blas/train --run runs/9x9-sims200 --rerate --set bot_simulations= \
      --set reference_networks=runs/9x9-main/checkpoints/gen_0200.azn
```

**`arena`** plays two checkpoints against each other (or, with
`--b-bot SIMS` instead of `--b`, a checkpoint against a uniform bot
searching SIMS simulations per move), colors alternating, and prints the
score with a 95% Wilson interval
(`docs/results/9x9/final-arena.txt`). `--a-simulations N` and
`--b-simulations N` give one side its own search budget instead of
`--simulations`, so a frozen checkpoint can be a stronger reference by
searching more (`--b ckpt --b-simulations 3200`). `--random-symmetry`
searches with AlphaGo Zero's random symmetries (see Random symmetry in
search below); `--a-random-symmetry` or `--b-random-symmetry` does so for
one side only (not for a `--b-bot`, which gains nothing from it).
`--c-puct X` (default 1.5) and `--mcts-batch N` (default 8) set both
sides' search, and `--a-c-puct`, `--b-c-puct`, `--a-mcts-batch` and
`--b-mcts-batch` set one side's (see Tuning search settings in the arena
below). A side's label names any setting it does not share, and one
`Search:` line, printed before the match starts, names random symmetry
when either side uses it and both sides' `c_puct` and batch whenever one
differs from the defaults:

```
$ ./build-blas/arena --a runs/9x9-main/checkpoints/gen_0150.azn --b runs/9x9-main/checkpoints/gen_0000.azn --games 100 --simulations 200 --komi 7.5 --backend blas
A runs/9x9-main/checkpoints/gen_0150.azn vs B runs/9x9-main/checkpoints/gen_0000.azn: A scored 100/100 = 1.000 (95% CI 0.963-1.000), distinct games 97
A wins 100, B wins 0, draws 0
```

**`analyze`** plays a move list (GTP coordinates) or an SGF file, then
prints the board, the network's value and policy, and an MCTS search
(`docs/results/9x9/analyze-atari.txt`). With `--backend metal` it prints
the same digits for the example below as `--backend blas`. For a checkpoint with an
ownership head (below) it also prints, after the value line, an
ownership map: who the network expects to own each point at the end, in
Black's terms, from +9 (surely Black's) to −9 (surely White's), with `.`
where it is unsure (|ownership| < 0.1). `--random-symmetry` does the same
for its search (the raw network lines always see the board as it is):

```
$ ./build-blas/analyze --checkpoint runs/9x9-main/checkpoints/gen_0150.azn --moves "D5 E5 F5 C3 E6 G3" --simulations 200 --komi 7.5 --backend blas
runs/9x9-main/checkpoints/gen_0150.azn: 6 moves played, Black to move, komi 7.5
...
Value (side to move): -0.01

Policy prior, % of legal moves ("." below 1%):
     A  B  C  D  E  F  G  H  J
...
 5   .  .  .  X  O  X  .  .  .
 4   .  .  3  3 51  8  5  .  .
 3   .  .  O  .  1  2  O  .  .
...
```

**`bench`** measures network throughput (inference at the search batch of
8 on one thread; a training step at batch 128 on every core, as
`train_threads = 0` runs it) and the raw rules engine
(`docs/results/bench.txt`). `--train-threads 1,2,4,8` adds a table of the
training step's time at each thread count, at batch `--train-batch`
(default 256). `--mixed` (a Metal build) runs the GPU hub and k BLAS
workers at the same time and prints both rates, which is what distributed
self-play's engine weights need. The table below is from the M4 before the
step was multithreaded:

```
$ ./build-blas/bench
size   blocks x filters  backend       evals/s  train-step ms
5x5    3 x 32            naive           10544           28.0
5x5    3 x 32            blas            30488           12.1
...
19x19  10 x 128          blas              229         2393.5

size   random-playout moves/s
5x5                   1306178
...
```

On the M5 Max, with a 6×96 variant of the 9×9 preset
(`--configs DIR`, a directory holding a `9x9.cfg` with `filters = 96`):

```
$ ./build-blas/bench --sizes 9 --backend blas --configs DIR --train-threads 1,2,4,8,18
...
size   blocks x filters  backend   batch  threads  train-step ms  speedup
9x9    6 x 96            blas        256        1          323.1    1.00x
9x9    6 x 96            blas        256        2          200.5    1.61x
9x9    6 x 96            blas        256        4          133.0    2.43x
9x9    6 x 96            blas        256        8          105.6    3.06x
9x9    6 x 96            blas        256       18           92.9    3.48x
```

### Distributed self-play

Self-play can use several machines at once: the coordinator's GPU and
CPU, and the GPUs and CPUs of other Macs, or of Linux machines with an
NVIDIA GPU (a `cuda` engine, built with `-DAZ_USE_CUDA=ON`), reached over ssh
([design](docs/superpowers/specs/2026-10-18-distributed-selfplay-design.md),
[plan](docs/superpowers/plans/2026-10-18-distributed-selfplay.md)). An
*engine* is a machine and a backend, written `machine/backend`; `local` is
the coordinator, other names are aliases. The `selfplay_engines` key lists
the engines with each one's share, a weight (`:w`) or an exact number of
games (`=n`):

```
selfplay_engines = local/metal:50, local/blas=12, mini1/metal:10, mini1/blas=8, mini2/metal:10, mini2/blas=8
```

Each generation, `assignGames` turns the list into contiguous slices of
game indices: the fixed counts first, then the weights share the rest by
the largest-remainder method, in integers. Here that gives 52, 12, 10, 8,
10 and 8 of 100 games. Local engines play their slices in `train`'s own
process, each on its own threads. A remote engine's slice is a job file
copied to the machine, where `selfplay` plays it and writes a result file;
`train` copies that back, checks it (checksum, job, build, a replay of
every game), and merges all slices by game index. Empty (the default), the
key means today's single engine, through today's code: a run without it is
byte-identical to one from before the key existed. It is tunable on
resume, and a change prints a note like a backend switch does.

**The hosts file.** How to reach a machine is not part of a run, so it
lives outside the repository, in `~/.config/azgo/hosts` (or `$AZGO_HOSTS`,
or `train --hosts FILE`). Never commit it:

```
# alias  key=value ...
local  cpu_workers=4 cpu_qos=utility
mini1  ssh=<user>@<address> exe=<repo>/build-metal/selfplay workdir=<repo>/runs/remote
mini2  ssh=<user>@<address> exe=<repo>/build-metal/selfplay workdir=<repo>/runs/remote
pc     ssh=<user>@<address> exe=<repo>/build-cuda/selfplay workdir=<repo-work> cpu_workers=8
```

with, for example, `selfplay_engines = local/metal:74, mini1/metal:13,
mini2/metal:13, pc/cuda:150, pc/blas=4`: `pc` is a Linux machine whose
one binary serves both its GPU (`pc/cuda`) and its CPU (`pc/blas`). Other
keys are `metal_workers`, `cuda_workers`, `ane_workers` and
`coreml_gpu_workers` (0, the default: every game of
the slice at once, which a GPU engine needs to fill its passes;
`cuda_workers` also sets the 16-bit engine `pc/cuda16`'s workers, on the
same GPU),
`inference_batch`, `nice` and `timeout`; they apply to a machine's arena
slices as well as its self-play slices. A CPU engine uses
`min(4, cores / 3)` workers on `local` and 2 on a remote by default,
because BLAS saturates early and more workers only slow the machine's GPU
engine (`bench --mixed`, `docs/results/bench.txt`). Values may hold only
`[A-Za-z0-9_./~@:+-]`, so they go into an ssh command line unquoted.
`tools/cluster_sync.sh` sends `HEAD` to every machine with `ssh=` and builds
`selfplay` there, in `exe`'s directory, with the options its name asks for
(the word `metal` in it, as in `build-metal`: Metal; `cuda`: CUDA, with
nvcc from the remote's PATH or `/usr/local/cuda/bin`; `blas`: BLAS, so
OpenBLAS on Linux); at the start of a run, `train` checks that each
machine's `selfplay --version` reports its own build ID. The repository on
a machine (`exe`'s grandparent) is replaced wholesale at every sync, so
it must be a dedicated copy such as `~/azgo-cluster`, never a checkout:
the script refuses a directory it did not create (it marks its copies with
`.azgo-sync`) and one holding `.git` or `runs/`.

**What stays exact.** A game is a function of its seed, the network, the
settings and the engine that played it:

- two runs with the same config, on machines with the same fingerprints
  (chip, OS, shaders) and the same build, write identical files;
- a resume continues byte for byte;
- worker counts, timing and the order slices finish in change nothing;
- engines with equal fingerprints can split a share freely;
- `selfplay-engines.csv` records each slice's planned and actual engine and
  its fingerprint, so the run can be replayed exactly.

**When a remote fails** (its run fails, times out or returns a result that
does not verify), the slice is retried once. Then, with
`selfplay_fallback = local` (the default), `train` plays it itself on the
first local engine and notes it in the manifest and the log; with `stop`,
the generation ends uncommitted and `--resume` replays it as planned.

**Switching a running run on.** Build and sync, stop the run just after a
commit with `tools/stop_after_generation.sh RUN_DIR PID`, then
`train --run RUN_DIR --resume --set selfplay_engines=...`. If `train` runs
inside a wrapper script that would resume it or go on when it stops, stop
the wrapper first; the tool warns when `train`'s parent looks like one.
`tools/engine_weights.py RUN_DIR` suggests weights from a run's manifest.
On the Studio with two M4 minis, the measured rates (19×19, 10×128) add up
to about 1.5 times the Studio GPU alone, before tails and transfers.

**The arena on the same engines**
([design](docs/superpowers/specs/2026-10-20-distributed-arena-design.md),
[plan](docs/superpowers/plans/2026-10-20-distributed-arena.md)). The
`arena_engines` key spreads each arena wave (the calibrations when a run
starts, a generation's opponents, a promotion's games) over engines the same
way, with the same hosts file, transports, `selfplay` binary, retries and
fallback (`selfplay_fallback` covers it too):

```
arena_engines = local/metal:16, mini1/metal:3, mini2/metal:3, pc/cuda:46
```

It takes weights only: a wave holds 40, 80 or 160 games, so a fixed count
would mean a different share in each. A wave's games are numbered match by
match, and each engine plays a contiguous slice of them (with the default
`arena_allocation = static`; see Dynamic arena waves below). Game j of a
match keeps its seed and its colours whoever plays it, and the coordinator
replays every remote game to check its moves and score before it counts.
The gating decision, promotions and ratings are taken on the coordinator
from the merged results, so they do not depend on which slice finished
first. `arena-engines.csv` records each slice (generation, wave, games,
planned and actual engine, fingerprint), and each wave prints an `arena
engines: ...` line. Empty (the default), the arena runs as before. Like
`selfplay_engines` it is tunable on resume (`--set arena_engines=...`, with
a note), and `tools/engine_weights.py RUN_DIR --arena` suggests weights from
the measured arena rates. `train --rerate` ignores it and plays every game
locally, so a re-rated run can differ from the live one in the last bits.

#### Dynamic allocation

With fixed slices, a generation lasts as long as its slowest slice. In
the 19×19 run on the Studio, two minis and the PC, 9–12% of each
self-play phase was spent waiting for it: a mini's 20 games vary in total
length from one generation to the next, the weights are an estimate, and
a failed slice moves whole to one machine. The `selfplay_allocation` key
offers a second way to share a generation
([design](docs/superpowers/specs/2026-10-23-dynamic-selfplay-design.md),
[plan](docs/superpowers/plans/2026-10-23-dynamic-selfplay.md)):

```
selfplay_allocation = dynamic
```

`static` (the default) is the slicing above, unchanged: a run with it is
byte-identical to one from before the key existed, except that its
`config.cfg` gains the line `selfplay_allocation = static`. With
`dynamic`, a generation's games wait in one queue. Each engine keeps up
to its *concurrency* of games in flight and takes another whenever one
ends, so a fast engine simply takes more. Local engines take games from
the queue on their worker threads. A remote engine runs one `selfplay
--stream` session per generation: the coordinator writes `play <index>`
lines to its stdin, and it writes each game back on its stdout, as a
checksummed frame, as soon as the game ends; the coordinator replays and
verifies every game as it does a result file's. Near the end of a
generation, a handout rule keeps the last games off engines that would
finish them late: an engine is given a game only if it is predicted to
finish it before the games already in flight end, or if the other
engines could not take every queued game in time. The key applies only
with `selfplay_engines` set. It is tunable on resume, and a change prints
`note: self-play allocation changed from static to dynamic; ...`.

**What the weights mean.** The list's weights and counts still go through
`assignGames`, but in dynamic mode an engine's share no longer fixes which
games it plays; it sets only its default concurrency. For a GPU engine
(`metal`, `cuda`, `ane`, `coreml_gpu`) that is a quarter of its share, rounded up, at most
256: enough games to keep its passes full, few enough that it plays
several rolling waves, so the queue can still move games between engines.
A positive `metal_workers`, `cuda_workers`, `ane_workers`,
`coreml_gpu_workers` or `cpu_workers` in the hosts
file overrides it for that machine. A CPU engine keeps the worker rule
above (`min(4, cores / 3)` on `local`, 2 on a remote). Since the queue
balances the engines, wrong weights cost little; `tools/engine_weights.py`
reads a dynamic run's manifest the same way, and its suggested weights
then set only the default concurrency.

**When a remote fails** (ssh or `selfplay` exits early, a frame does not
parse or verify, or the stream is silent too long), its games in flight
go back to the queue and are played by every engine still running; the
games it already returned are kept. The stream is retried once. Then,
with `selfplay_fallback = local`, the engine retires for the rest of the
generation (the next generation tries the machine again), unless its
machine was found unreachable or its connection was lost (ssh exited with
255 and said its connection failed: the link stalled or dropped, whatever
a probe finds right after):
then it waits to be readmitted when the machine answers again (see
Readmission below). With `stop` the
generation ends uncommitted. The fallback engine (the first `local/...`
item, or `local/<backend>` when the list has none) joins the queue only
when every listed engine has retired. The hosts file's `timeout` means,
in dynamic mode, the longest silence of a stream that has games in
flight, not a slice's total time.

**The manifests.** `selfplay-engines.csv` keeps its header and has one
row per engine and generation, with an empty `first` column, the games
the engine played as `count`, its busy time as `seconds`, and a `note`
such as `1 failed stream, 13 games requeued; retired: ...` when something
went wrong. A new file, `selfplay-games.csv`, records which engine played
each game, one row per game:

```
generation,game,engine
12,0,local/metal
12,1,local/metal
12,2,pc/cuda
...
```

**What stays exact.** Game i is still seeded by its index, played by one
engine from start to end, and merged by index; only *who* plays it is
decided while the generation runs, and that depends on timing.

- Given the recorded assignment, a run is byte-identical: a test replays
  a dynamic run's `selfplay-games.csv` on engines of two arithmetics and
  compares the bytes.
- With engines of one arithmetic (equal fingerprints and build), the
  assignment cannot change a bit, so the run is identical to a static one
  and to the default path.
- A generation redone after an interruption, or resumed, or one in which
  a machine was readmitted, may assign its games differently, so with
  engines of different arithmetics its last bits may differ from an
  uninterrupted run's. Committed generations are never touched.
- `static` remains for experiments that must be reproducible from the
  config alone.

A simulation of the live 19×19 run (`tests/test_game_queue.cpp`) measures
the gain. With the live weights, static allocation ran 10.0% over the
ideal, close to the run's measured 9–12%; dynamic allocation with
concurrency 36 on the Studio, 4 on each mini and 128 on the PC ran 4.6%
over. Wrong weights cost static allocation 18–119%; dynamic allocation
stayed at 4.6% with that concurrency set in the hosts file, and at 8–10%
with the default concurrency, which follows the weights.

**Switching a running run.** Rebuild and sync the remotes with
`tools/cluster_sync.sh` (the build ID changes, and `train` refuses a
remote with another). Optionally set the concurrency in the hosts file;
for the machines of the example above (`...` stands for each line's other
keys):

```
local  metal_workers=36 cpu_workers=4 cpu_qos=utility
mini1  ssh=<user>@<address> ... metal_workers=4
mini2  ssh=<user>@<address> ... metal_workers=4
pc     ssh=<user>@<address> ... cuda_workers=128 cpu_workers=8
```

These keys also cap the same machines' arena slices, which already hold
fewer games than that, and their static self-play slices: before switching
back to `static`, remove them (with `metal_workers=4`, a mini's 20-game
slice would play 4 games at a time), and likewise a `timeout` chosen for
dynamic mode, which static mode takes as a slice's total time. Then stop
the run after a commit and resume it:

```
$ tools/stop_after_generation.sh RUN_DIR PID
$ ./build-metal/train --run RUN_DIR --resume --set selfplay_allocation=dynamic
```

Generations before the switch are untouched; the next one is the first
dynamic one, and `--set selfplay_allocation=static` switches back the same
way. The arena stays static unless `arena_allocation = dynamic`:
`arena_engines` keeps its fixed slices by default.

Two keys, both tunable on resume, shape the arena's use of
`arena_engines`. `arena_allocation` (`static`, the default, or `dynamic`)
chooses how a wave's games are shared: `static` is the fixed slices, byte
identical to a run from before the key existed except that its `config.cfg`
gains the line `arena_allocation = static`; `dynamic` streams them from one
queue as `selfplay_allocation = dynamic` does. `readmit_seconds` (default
`300`, `0` turns it off) is how often, in seconds, a retired engine whose
machine was seen unreachable is tried again; it likewise adds
`readmit_seconds = 300` to a new run's `config.cfg`. Once a run has been
resumed with this build, its `config.cfg` holds both keys, which an older
binary refuses as unknown: rolling back means deleting those two lines
from the run's `config.cfg` first.

**Dynamic arena waves**
([design](docs/superpowers/specs/2026-11-19-streamed-arena-and-readmission-design.md)).
With `arena_allocation = dynamic`, each wave (the calibrations, a
generation's opponents, a promotion's games) is one queue of its games,
numbered match by match as before. Local engines take games from it on
their worker threads, with one evaluator set (one hub on a GPU) per network
of the wave. Each remote engine runs one `selfplay --stream` session per
wave. Its job holds every match of the wave and every network the wave
uses, so a gating wave sends two networks once per machine. The session
answers each game as an arena frame, which the coordinator replays and
verifies as it does a result file's games. The weights set only each
engine's default concurrency, as for dynamic self-play. Failures follow
self-play's rules: a failed session's games in flight go back to the
queue, and the session is retried once. After that the engine retires for
the rest of the wave (`note: generation 12 arena wave 1: pc/cuda retired
for this wave (...)`), and the next wave tries it again; if its machine
was found unreachable or its connection was lost, it is readmitted within
the wave once the machine answers (see Readmission below). With every listed engine retired the
fallback engine joins; with `selfplay_fallback = stop` the wave throws.
Waves stay sequential, since the promotion wave depends on the first. The
merge, `matchResult` and the gating decision are as for static waves.

A dynamic wave's rows in `arena-engines.csv` are one per engine, with an
empty `first`, the games it played as `count`, and a `note` for failed
sessions, readmissions and retirement. A new file, `arena-games.csv`,
records which engine played each game, one row per game:

```
generation,wave,game,engine
12,1,0,local/metal
12,1,1,pc/cuda
...
```

A resume drops its rows of uncommitted generations, as it does the other
manifests'. The progress line names the generation and wave: `arena engines
(gen 12, wave 1): local/metal 40 610s 3.1k ev/s | pc/cuda 120 605s 9.8k`.

**What stays exact in the arena.** Dynamic waves take dynamic self-play's
determinism contract. Mark accepted this on 2026-11-19: exact
reproducibility of the gating match does not matter to him.

- With engines of one arithmetic (equal fingerprints and build) a dynamic
  wave gives exactly a static wave's results.
- With mixed arithmetic, a wave's games are exact given the assignment in
  `arena-games.csv`.
- A rerun, a resume or a readmission may assign the games differently, so
  with mixed arithmetic a wave's last bits, and rarely a gating decision
  near the threshold, can differ from an uninterrupted run's.
- Static waves (the default) keep their contract unchanged.

**Readmission**
([design](docs/superpowers/specs/2026-11-19-streamed-arena-and-readmission-design.md)).
Machines drop out in the middle of a phase (a Thunderbolt link, a WSL
restart) and come back an hour later. In a dynamic phase (dynamic
self-play or a dynamic arena wave), a remote engine whose machine was
found unreachable waits instead of sitting out the phase. That is an
engine retired after a failed session and a probe that found its machine
gone, one whose last session lost its connection (below), or one not
tried because its machine was down when the phase started. Every `readmit_seconds` (default 300) its machine is probed, on a
thread of its own. When it answers, `selfplay --version` there must report
this build and `selfplay --fingerprint` must accept the engine's backend.
Then the engine is readmitted:

```
note: generation 12: pc/cuda readmitted (machine answered again); it plays games again
```

It gets a new session with the next attempt number in its file names (for
example `_a2` after one failed session) and the same two attempts as at a
phase's start, and it waits again if its machine goes away again. Before
that session starts, any process or job file the engine's earlier sessions
of the phase left on the machine (a link that went and came back) is
removed. The details:

- A machine back with another build is not readmitted. One note says so
  (`... not readmitted: its machine runs build B, this run C`) until a
  probe finds otherwise; rebuild it with `tools/cluster_sync.sh`.
- A changed fingerprint (an OS update across a reboot) is accepted, with a
  note of the old and new fingerprints and the games the engine had played
  (`pc/cuda's fingerprint changed: F1 -> F2 after 14 games`). The
  manifest row keeps the last session's fingerprint.
- An engine retired after two failed sessions while its machine still
  answered (a crash loop, a silent stream, a refused network) stays retired
  for the phase: probing would readmit it at once and repeat the failure.
- An engine whose last failed session lost its connection waits as an
  unreachable one does, even when a probe right after finds the machine
  answering. A lost connection means the link stalled or dropped. After
  the stream ended or a write to it failed, its ssh exited with 255, and
  the engine's log gained ssh's own message during the session
  (`Read from remote host ...`, `client_loop: ...`, `Timeout, server ...`
  or `Connection to ... closed by remote host`)
  ([design](docs/superpowers/specs/2026-11-30-connection-loss-readmission-design.md)):

  ```
  note: generation 12: pc/cuda retired for this generation (its connection to pc was lost); ...
  ```

  A failure of `selfplay` itself (a crash, a bad frame, a silent stream)
  still retires it for the phase, even after a lost connection: the last
  failure decides. A remote `selfplay` killed by a signal also makes ssh
  exit with 255, but without a message, so it counts as such a failure.
- Probes stop as soon as every game of the phase is back or the run stops,
  and a slow probe never holds up the phase's end.
- The fallback engine, if every listed engine had retired and it joined,
  stays; it only competes for games.
- With `pipeline = on`, self-play and an arena wave that share a machine
  each readmit it on their own probes: one phase's readmission clears
  nothing of the other's.
- The engine's manifest note adds `readmitted N time(s)`.

`readmit_seconds = 0` turns readmission off. Static phases are unchanged:
a machine that drops out of one falls back for the rest of the phase.

**Tail takeover**
([design](docs/superpowers/specs/2026-12-02-tail-takeover-design.md)).
Once a dynamic phase has no unstarted game left, its last games can sit on
a slow engine while a fast one idles. Two keys, both off by default and
tunable on resume, let the fast engine take them:

```
tail_takeover = true
arena_tail_engines = pc/cuda16:1, local/coreml_gpu:1
```

With `tail_takeover = false` (the default) nothing changes: a run is
byte-identical to one from before the key existed, except that its
`config.cfg` gains the lines `tail_takeover = false` and
`arena_tail_engines = ` (an older binary refuses them as unknown, so
rolling back means deleting them first). With `true`, in dynamic
self-play and dynamic arena waves, an engine with a free slot and no
unstarted game left may take over a game another engine is still playing.
It replays the game from its start, with the same seed. The holder's copy
is dropped, and the taker's copy is the one kept. A game is taken over
only when the taker is predicted to finish its fresh copy well before the
holder finishes (its time for a game, times 1.25, below the holder's time
left), measured from each engine's reported progress. An engine whose
pace is not known yet first plays a probe: a shadow copy while the holder
keeps the game, committed or abandoned once the shadow has reported its
pace. A game moves at most once, and a recorded (forced) assignment never
takes over. The log says what happened:

```
note: generation 13: pc/cuda16 took over game 812 from mini1/ane (5230 evaluations in; predicted 1.9h left there, 0.3h here)
note: generation 13: probe of game 790 on local/coreml_gpu: abandoned
note: generation 13: tail 41 min (no unstarted game from 9620 s; 7 games taken over)
```

The first is one takeover, with what the rule saw. The second is a probe
that did not pass the rule (`committed` when it did). The third comes once
per phase: the tail's length, from the moment no unstarted game was left
to the last game back, and the games taken over in it. Each engine's note
in `selfplay-engines.csv` and `arena-engines.csv` adds `took over N; gave
up M`. `selfplay-games.csv` and `arena-games.csv` already name the engine
that finished each game, which for a taken-over game is the taker. In
`selfplay-engines.csv` and `arena-engines.csv`, `positions` counts only
the games an engine kept. `evaluations` differs by where the engine runs: a local engine's
include those its dropped copies made (they come from its evaluators), a
remote engine's do not (each game's evaluations arrive with its record,
and a dropped copy's are discarded with it).

`arena_tail_engines` (needs `arena_allocation = dynamic`) names engines
that are not arena engines (an item also in `arena_engines`, or listed
twice, is refused, and so is the key with an empty `arena_engines`, which
never starts a streamed wave).
Its items carry shares, as `arena_engines`' do, but the share is ignored.
A tail engine joins an arena wave only at its tail. It joins once the wave
has no unstarted game left, and only if the self-play phase running beside
the wave (with `pipeline = on`) has none either, so it never takes the PC
or the Studio GPU away from self-play's bulk. From then on it is an engine
of the wave: it takes over games, and it plays games a failed session
sends back to the queue. A remote tail engine whose sessions fail retires
for the wave (whatever `selfplay_fallback` says) and is not readmitted.
A local tail engine whose backend fails stops the wave, as any local
engine's failure does. A tail engine is never the fallback engine. With `tail_takeover = false` tail engines never
join.

Tail engines are meant for runs with `selfplay_allocation = dynamic`. Only
dynamic self-play tells the arena how many of its games are unstarted.
Beside static self-play, a tail engine joins as soon as the wave has none.
At the start, a tail engine's machine is checked as an arena engine's is,
so an alias the hosts file lacks is refused. If the machine does not
answer, its tail engines sit out, even with `selfplay_fallback = stop`.

```
note: generation 13 arena wave 1: pc/cuda16 joins the wave's tail
```

Its row in `arena-engines.csv` has a note that starts with `tail engine`,
for example `tail engine; took over 3; gave up 0`.

**What stays exact with tail takeover.** The kept record of a game is the
taker's copy, which replays the game from its start with the same seed,
whatever happened to the dropped copy. So with engines of one arithmetic a
run's records and results do not change by a bit, and with mixed
arithmetic they are exact given the recorded assignment, as for any
dynamic phase. This is scheduling only: the search, training and gating
are unchanged.

### The Core ML engines (16-bit, Neural Engine and GPU)

A Mac has two more processors that can evaluate the network: the Apple
Neural Engine and, through Core ML's float16 path, its GPU. The engines
`ane` and `coreml_gpu` use them
([design](docs/superpowers/specs/2026-10-24-coreml-engines-design.md)).
They are engines only, like `cuda`: they appear in `selfplay_engines` and
`arena_engines`, statically or dynamically allocated, locally or on a
remote Mac, never as a run's `backend`. Training, the validation loss and
the outside ratings stay 32-bit, and the Macs' CPUs keep `blas`: Core ML's
CPU path was slower and less accurate.

```
selfplay_engines = local/ane:21, local/coreml_gpu:32, mini1/ane:13, mini2/ane:13, pc/cuda:20
```

**How it works.** The program writes the Core ML model itself: the
network becomes an ML Program (Core ML's typed operation graph), every
batch norm folded into the convolution before it and the weights rounded
to float16. It writes the protobuf by hand, so the project needs no Python,
coremltools or protobuf library (`src/coreml/model_writer.cpp`). Each Mac
compiles and loads the models of the network it receives, once per process,
for a few fixed batch sizes: flexible shapes would run on the CPU.

- `ane` compiles batches 8, 32 and 128 and splits a pass into chunks of
  them.
- `coreml_gpu` compiles 64 only, for the contract below.

The first load of each shape asks Core ML's compute plan where every
operation runs and refuses the network unless all are on the engine's
device. Core ML keeps very small networks (a 5×5 test net, say) on the
CPU; every preset from 9×9 6×64 up runs entirely on the device.

**What stays exact.** The outputs are reproducible given the engine
fingerprint, which names the backend, the chip, the OS build, Core ML's
version, the compute units, the batch sizes and a hash of the model format:

```
ane; Apple M5 Max; macOS 27.0.1 (26A434); Core ML 3600.25.2, Neural Engine 16 cores, cpuAndNeuralEngine, float16, batches 8/32/128, model ecc217a1
```

A position's outputs do not depend on the positions it shares a pass
with, its row, the chunking, the workers or the hub's timing. This is
Core ML's observed behaviour, not this program's construction, so
`test_coreml` checks it on every device it runs on: alone, among random
companions, at every row, permuted, through each compiled size, and
through the hub under chaos. It held on the M5 Max and on an M4. Every
process also checks it when a network shape first loads (fixed positions
alone and together, spread to the last row, through every compiled size) and refuses the engine
on a mismatch, so a Mac where it fails cannot play. Core ML's
GPU gives different bits at different batch sizes, which is why
`coreml_gpu` uses one: a pass of 8 then costs a pass of 64, and batch 64
runs at about 90% of batch 256's speed. So the determinism contract holds
as for `metal`: the same files for any workers, `inference_batch` or
chaos, and a byte-identical resume (`test_coreml` runs whole runs both
ways). Results differ across chips and OS builds, as the fingerprint says,
and the manifests record it per slice.

**Tolerance.** Against the network in double precision the Core ML
engines are a second, float16 tier: the logits within 5e-3 of the largest
logit's magnitude, the value within 3e-2, the softmax within 1e-2 in
total variation, and the same best move wherever the reference's two best
moves differ by 0.05 or more. Measured worst on real 13×13 and 19×19
checkpoints: `ane` 2.5e-3 on the logits and 1.6e-2 on the value,
`coreml_gpu` 1.8e-3 and 3.3e-3; the 32-bit engines stay within 1e-5. The
Neural Engine's values are also biased slightly upward, by 1.6e-3 on
average, where the GPU's are not; the bias is already in the value
convolution's float16 output.

**Speed.** Real self-play on 19×19 10×128 at 800 simulations, evaluations
per second:

| machine | metal | ane | coreml_gpu | ane + coreml_gpu |
|---|---|---|---|---|
| Studio (M5 Max) | 1,450 | 7,130 (16 workers) | 11,700 (64) / 13,100 (128) | 7,135 + 10,750 |
| mini (M4) | 260 | 4,430 (8) | ≈1,060 (alone, study) | 4,490 + 520 (beside metal) |

The CPU is not the limit: search costs about 70 µs of one core per
evaluation, the Neural Engine is full with 4 workers, and the Studio's
pair of engines uses about one core. Core ML's GPU path must replace
`metal` on a Mac rather than join it: with both on one GPU, Metal's long
command buffers starve Core ML's (250 evals/s instead of 11,700), and
`train` prints a note when a machine's engines include both. The Neural
Engine works beside either. The hosts file's `ane_workers` and
`coreml_gpu_workers` set the games in flight (0: every game of a slice,
or a quarter of the share in dynamic mode), as `metal_workers` does.

**Strength.** The 13×13 generation-100 network (6×96) played itself at
800 simulations, one side's evaluations on a Core ML engine and the
other's on the 32-bit Metal engine, colours alternating, games seeded
by index, eight opening plies sampled, random symmetry on both sides
(the scratch harness of the design's evidence):

| side A | games | A's score | 95% interval | Elo |
|---|---|---|---|---|
| ane vs metal | 636 | 49.4% | 45.5–53.3% | −4 (−31 to +23) |
| coreml_gpu vs metal | 300 | 55.0% | 49.3–60.5% | +35 (−5 to +74) |
| ane vs ane (control) | 249 | 53.0% | 46.8–59.1% | +21 (−22 to +64) |

No loss of strength shows at this resolution: both intervals contain
50%, and the 16-bit side scored at least 45.5% in each.

**Building the remotes.** `tools/cluster_sync.sh` adds Core ML when the
build directory's name has the word `coreml` (`build-metal-coreml`:
Metal and Core ML; `build-coreml`: Core ML alone). `build-metal` stays
Metal only, so a Mac switches to Core ML when its `exe` points at a
`build-metal-coreml` directory.

**Switching a running run to the Core ML engines** (the live 19×19 run's
steps, with the Studio, two minis and the PC; `...` stands for each
line's other keys):

1. Build the coordinator from the merged commit with Metal and Core ML,
   e.g. `build-metal-coreml`, run its `ctest`, and copy `train` and
   `selfplay` where the run's binary lives.
2. Stop the run after a commit: `tools/stop_after_generation.sh RUN_DIR PID`.
   Only now change the minis' builds: a sync replaces their trees, and a
   running slice would lose its binary.
3. In the hosts file, point the minis at the Core ML build and set the
   games in flight:

   ```
   local  ane_workers=16 coreml_gpu_workers=64
   mini1  ssh=<user>@<address> exe=~/azgo-cluster/build-metal-coreml/selfplay ... ane_workers=8
   mini2  ssh=<user>@<address> exe=~/azgo-cluster/build-metal-coreml/selfplay ... ane_workers=8
   pc     ssh=<user>@<address> ... cuda_workers=128
   ```

4. `tools/cluster_sync.sh` (the PC's `build-cuda` is rebuilt with Core ML
   off, as before), then `selfplay --fingerprint --backend ane` on a mini
   to see its Neural Engine come up.
5. Resume with the new binary, Metal replaced on every Mac:

   ```
   train --run RUN_DIR --resume \
     --set "selfplay_engines=local/ane:21, local/coreml_gpu:32, mini1/ane:13, mini2/ane:13, pc/cuda:20" \
     --set "arena_engines=local/ane:21, local/coreml_gpu:32, mini1/ane:13, mini2/ane:13, pc/cuda:20"
   ```

   The run's `backend = metal` stays: the validation loss keeps the
   32-bit Metal pass, which runs between phases, never beside self-play.
   The preflight prints each engine's line (`engine local/ane: ...`);
   the engines are new names, so no fingerprint-changed note appears, and
   the manifests record them from their first slice on.

The weights follow the rates measured above. In dynamic mode they only
set the default concurrency, which the hosts file's keys override. Expect
about 33,000 evaluations per second across the cluster instead of 8,700:
a 19×19 generation's self-play in a little over an hour instead of about
four and a half. With the PC on `pc/cuda16` as well (its hub reaches
27,500 per second, **Extending to the GPU**), up to about 54,000: replace
`pc/cuda:20` by `pc/cuda16:80` in both lists, the weight in proportion to
its rate.

### Pipelined generations

`train` runs a generation as a sequence: self-play on every engine, then
training on the Studio's CPU while every GPU idles, then the arena's
waves, then the commit. In the 19×19 run that is about 1,000 s of
training and 3,800 s of arena per ~15,000 s of self-play. AlphaGo Zero
ran its three parts at once: self-play with the best network so far,
training on the latest games, and an evaluator whose promotions reached
self-play once they were decided. The `pipeline` key does the same,
reproducibly
([design](docs/superpowers/specs/2026-10-23-pipelined-generations-design.md),
[plan](docs/superpowers/plans/2026-10-23-pipelined-generations.md)):

```
pipeline = on
```

`off` (the default) is the sequential loop, unchanged: a run with it is
byte-identical to one from before the key existed, except that its
`config.cfg` gains the line `pipeline = off`. With `on`, generation g's
validation loss, training, checkpoint and arena run beside generation
g+1's self-play, on the same engines (self-play's queue or slices and the
arena's slices share the machines; the GPUs hold both networks), and one
commit closes both. It works with or without `selfplay_engines` and
`arena_engines`, with gating or not.

**Which network plays.** Self-play plays the best network of the *last
commit before it starts*, a rule on generation numbers rather than on
which part finishes first. Self-play of g+1 starts right after commit
g−1, so it plays the best after the arena of g−1 (without gating,
network g−1): a promotion reaches self-play one generation later than in
the sequential loop. That is the price, and it is AlphaGo Zero's own
evaluator lag, fixed to a generation boundary. Nothing else changes:
candidate g trains from candidate g−1 on the buffer with generation g's
games, at generation g's learning rate; v_resign for g+1 is calibrated
from generation g's games before g+1's self-play starts; the arena's
opponents and the gate are the same. A generation's arena must finish,
and its promotion be committed, before the self-play after next starts:
the barrier is the commit.

**What a commit holds.** Commit g holds what a sequential commit of g
holds plus generation g+1's games, not yet processed: `state.bin` is then
version 6 (version 5 plus that block; a run without pending games keeps
writing version 5, and `tools/buf.py`, `pass.py` and `side.py` read
both); on 19×19 the block adds about 160 MB. A crash or kill anywhere in an iteration loses that iteration's
work, both halves, and the redo starts from exactly the committed state,
so a pipelined run resumes byte for byte like a sequential one (one
arithmetic, or the recorded dynamic assignment). When the state has no
pending games (a new run, or the pipeline switched on), the first
iteration is preceded by a *prologue*: that generation's self-play alone,
with the committed best network, committed with the previous generation.
A run stopped by `--generations N` commits N with N+1's games, so that
continuing it later is the run that never stopped.

**The logs.** The manifests' self-play rows of g+1 are written with commit
g (they describe its pending games), the arena rows of g with commit g; a
resume keeps both. `log.csv` keeps one row per generation, appended after
its commit: row g holds generation g's self-play statistics and time,
and its training and arena. The three timing columns now overlap (g's
self-play ran beside g−1's training and arena), so the progress output
adds a line per iteration with its wall time, in this form:

```
gen 12 | selfplay 400 games avg 474.9 plies 15361.4s | train loss p 5.83 v 0.52 lr 0.02 ... 1052.3s | arena ... 5013.7s | best 11
pipeline: gen 13 self-play by network 11, 400 games 15402.6s, beside gen 12's training and arena 6066.0s; generation 12 took 15403.1s
```

A pending generation's self-play time is kept beside `state.bin` in
`pending-selfplay.txt`, one `generation seconds` line each (`state.bin`
holds no timings).

**Switching.** The key is tunable at any commit. On: the resume notes
`note: pipeline changed from off to on; ...` and plays the prologue.
Off: the pending games are committed data, so the sequential loop trains
on them, then goes on as before. Because a pipelined commit already
holds the next generation's games, a self-play key changed on resume
(`simulations`, `resignation`, `selfplay_engines`, ...) reaches self-play
one generation later (what else the key drives, such as training's
backend or the arena's search, changes at once), and the resume says so:
`note: generation 11's self-play games were committed before this resume
(pipeline), played with the earlier values of the changed self-play keys
(resignation); their new values apply to self-play from generation 12`.
To change one at a precise generation, change it at a commit without
pending games (for instance together with switching the pipeline on). An
older binary refuses a version-6 `state.bin`; switch the pipeline off and
let one generation commit to go back.

**Failures.** If either half fails (a non-finite loss, a slice failing
twice with `selfplay_fallback = stop`), the other is cancelled (the
coordinator stops the arena's or self-play's slices; training stops at
its next step; the validation loss and an arena without `arena_engines`
run to their end) and nothing of the iteration is committed; the process
then refuses to train on, and a resume redoes the iteration. Fallbacks to
the local engine work as before.

**Training beside self-play.** On the Studio the GPU engine's workers
mostly wait for the GPU, and training (BLAS on the CPU, saturating at
about 6 threads) loses under 1% of its speed beside a 36-thread hub,
whose rate does not measurably change (`docs/results/bench.txt`). So
`train_threads` and the scheduling class stay as they are.

**What it gains.** The overlap recovers the time the engines spent idle
during training and the arena's under-filled waves. On one machine with
idle cores (two CPU engines, 9×9) a generation took 23.9–30.4 s instead
of 35.7–44.2 s. On the 19×19 cluster the arena is GPU work on the same
engines, which the overlap moves but cannot remove: the expected gain is
about 6–7% of a generation (the design's "Expected gain").

**Switching the live run.** Build, sync the remotes with
`tools/cluster_sync.sh` (the build ID changes), stop the run after a
commit with `tools/stop_after_generation.sh` (and first any job script
that would resume it), then resume with `--set pipeline=on`.

### The gating-only arena

With `gating = true`, a generation's arena round is AlphaGo Zero's
evaluator, the match against the best network that decides promotion,
plus this project's Elo ladder: g−1, the strongest reference,
`arena_opponents` more, the fixed players' calibrations and, after a
promotion into the reference set, `calibration_games` more. Only the
first decides anything for training. AlphaGo Zero's evaluator played
only that match. `arena_ladder` does the same
([design](docs/superpowers/specs/2026-10-24-gating-only-arena-design.md)):

```
gating = true
arena_ladder = off
```

`on` (the default) is today's round: a run with it is byte-identical to
one from before the key existed, except that its `config.cfg` gains the
line `arena_ladder = on`. With `off`, each arena generation plays one
match: g against the best network, `arena_games` games, with the seed
and colours the full round gives that match, so every game is the one
the ladder would have played and the gate (`gating_threshold`) decides
the same (with `arena_engines` of mixed fingerprints, see below, up to
the last bits). Nothing else is played: no calibrations at the start, no other
opponent, no promotion into the reference set. `off` needs gating; without
it there is no gating match, and a run that wants no arena sets
`arena_every = 0`.

Self-play and training read nothing from the arena but the best network,
so a run's checkpoints and self-play games are identical with the ladder
on, off, or switched in between, on one machine or with arena engines of
one fingerprint. With engines of different fingerprints (for example
Metal on an M5 Max and on an M4, or CUDA) they are not guaranteed: a wave's games are
split by their index in the wave, so when the wave shrinks to the gating
match alone, a gating game can move to another engine and differ in the
last bits, as after any change of `arena_engines`. What changes is what the arena writes:

- `results.csv` and `state.bin` get the gating games, as the pair (best, g);
- `elo.csv` and `references.csv` are not rewritten: they keep the last
  ladder round's fit. A fit of gating games alone would chain every
  generation to the best network through 40 games each, a curve not worth
  printing;
- `log.csv`'s `elo` is empty; `winrate_vs_prev` and `distinct_vs_prev`
  are filled when the best network is g−1 (after a promotion), as their
  names say;
- the progress line reads `arena gating vs 3:0.55 (distinct 40/40)
  1850.2s | best 5`, and a generation without an arena `no arena | best 3`;
- with `arena_engines`, each generation has one wave, split by weight as
  any wave, and a wave holds two networks (the GPU memory check counts two);
- switched off at a resume, `elo.csv` and `references.csv` are rewritten
  once from the commit, so a round that crashed before its commit does
  not linger in them.

The key is tunable at any commit, either way, with a note
(`note: arena_ladder changed from on to off; ...`), with the pipeline on
or off and with static or dynamic self-play. Switched back on, the round
runs as before on a results table that also holds the gating games;
fixed players not yet calibrated (a run started with the ladder off) are
calibrated first, with the same games a run that kept the ladder played.
`train --rerate` rebuilds the full ladder from the checkpoints whatever
the key says, so a run trained with the ladder off can be rated
afterwards; its `rerate/` files are those of the same run with the
ladder on, since the checkpoints are the same.

On the live 19×19 run (`arena_games = 40`, `arena_opponents = 0`) the
ladder doubled the arena: on the sequential loop, generations 2–4 played
80 games in 3,630–3,830 s, against 1,856 s for generation 1's 40 (where
g−1 was the best network). A generation plays 120 when g−1, the
strongest reference and the best network are three players, and 80 more
when it is promoted into the reference set. With the ladder off every
generation plays 40: about 30 minutes saved a sequential generation. With
the pipeline on, the arena runs beside self-play, so the saving is GPU
time given back to self-play rather than wall time directly.

**Switching the live run.** Build, sync the remotes with
`tools/cluster_sync.sh` (the build ID changes), stop the run after a
commit with `tools/stop_after_generation.sh` (and first any job script
that would resume it), then resume with `--set arena_ladder=off` (with any
other key it switches at the same commit, e.g. `--set pipeline=off`).

### Batch norm calibration of generation 0

A new run's generation 0 is a randomly initialized network, and
self-play, the arena and the validation loss evaluate it with batch norm
in inference mode, which normalizes with the running statistics. A
network that has never trained has the initial ones (mean 0, variance
1), so its batch norms do not normalize at all, and through a deep trunk
the activations grow block after block. A 10×128 network on 9×9
saturated: value +1.00 at the empty board and everywhere else, a policy
with 0.009 nats of entropy, a validation policy loss of 19 at generation
1, games of about 18 plies ending in early passes, value loss 0.00, and
no recovery, with or without resignation. The 6×64 and 6×96 runs escaped
by luck of scale.

`bn_calibrate = true` (the default) fixes this when the run starts.
Before saving `gen_0000.azn`, the trainer runs one training-mode
forward pass over 256 fixed positions and sets every batch norm layer's
running mean and variance to the statistics of its own input in that
pass (the unbiased variance, as training's update uses; a running
average with momentum 1). The positions come from random games of
uniformly random legal moves, one per position, stopped at lengths
spread from the empty board to n² moves and encoded with their history
planes. They are seeded by `deriveSeed(seed, 0, kPhaseBatchNorm)`, and
the pass runs on the CPU with the naive backend on `train_threads`
threads, so `gen_0000.azn` is the same bytes for any `workers`,
`train_threads` and `backend` on one machine type (another architecture
may contract multiply-adds differently). Generation 0 then plays like the
normalized random network training starts from: the same 10×128
network has a value of 0.47 at the empty board, a median |value| of
about 0.65 on other random positions, and 3.86 nats of policy entropy
(uniform: 4.41). The pass takes about 2 s for 10×128 on 9×9.

What it changes and what it does not:
- A new run from a preset gets a calibrated generation 0, so its
  generation 0, and with it every later generation, differs from those of a
  run made before the key existed with the same seed.
  `--set bn_calibrate=false` gives the old generation 0 back, byte for
  byte, and the rest of the run with it.
- `--init-from` uses the given network as it is: a grown or trained
  network has running statistics of its own.
- `--resume` and `--rerate` never calibrate. A `config.cfg` written
  before the key existed is read as `bn_calibrate = false` (what that
  run did), and `--resume` writes it so. The key is read only when a run
  starts; changing it on resume changes nothing.
- So `config.cfg`'s `bn_calibrate` records the setting, not necessarily
  what generation 0 got: an `--init-from` run records true for a network
  it did not calibrate, and a value changed on resume is recorded too.
- A new run started with `--config` pointing at an old run's
  `config.cfg` (which has no `bn_calibrate` line) gets a calibrated
  generation 0, unlike the old run; add `--set bn_calibrate=false` to
  repeat it.

It is not part of AlphaGo Zero's description, which does not say how its
first network's batch norm statistics were set; it changes only how a
network that has never trained is evaluated
([the design](docs/superpowers/specs/2026-10-10-bn-calibration-design.md),
explainer chapter 01).

### Growing a network

A trained network can be made deeper or wider without losing what it
learned. `grow` appends residual blocks that start as exact identities (a
zero-initialized second batch norm in each, see
`include/azgo/grow.hpp`), checks on 8 random positions that the grown
network's outputs match the original's within 1e-4, and saves it. Then a
new run starts from it, optionally seeded with the old run's replay
buffer. Growing 6 blocks to 10 on 9x9:

```
$ ./build-blas/grow --from runs/9x9-main/checkpoints/gen_0150.azn --blocks 10 --out runs/9x9-ten/start.azn
$ ./build-blas/train --config configs/9x9.cfg --run runs/9x9-ten --set blocks=10 \
      --set lr_schedule=0:0.002 --init-from runs/9x9-ten/start.azn --buffer-from runs/9x9-main
```

`grow --filters 96` widens instead (given `--blocks` too, it widens
first). Each new channel starts as a copy of an old one and every weight
that reads the old channel is split among the copies in random shares
that sum to it, so the outputs are unchanged while the copies receive
different gradients and grow apart. Width costs more than depth: compute
grows linearly with blocks but quadratically with filters, so 96 filters
cost about (96/64)² ≈ 2.25× as much as 64. Widening changes how many terms
each convolution adds up, so in float32 its outputs agree to about 1e-5
rather than bit for bit, hence the 1e-4 limit.

```
$ ./build-blas/grow --from runs/9x9-main/checkpoints/gen_0250.azn --filters 96 --out runs/9x9-wide/start.azn
```

`--init-from` makes the checkpoint generation 0 of the new run (its shape
must equal the config's, so pass `--set blocks=10` or `--set filters=96`);
`--buffer-from` loads the donor run's replay buffer, which must have the
same board size and history, and trims it to `buffer_positions`. The
optimizer's momentum starts at zero. `DIR/init.txt` records where the start came from and how
many positions and games the buffer held. Both options are for new runs
only: `--resume` refuses architecture changes, so growth always starts a
new run rather than continuing the old one. The new run's Elo is anchored
at its own generation 0 (the grown network), so its `elo.csv` is not on
the donor run's scale; compare the two runs with `arena` or by rating
them together.

The presets' learning-rate schedule restarts at 0.02, which is the rate
for a network that knows nothing; for a trained one it would wreck what
the network learned. Override it, for example `--set lr_schedule=0:0.002`
(the 9x9 preset's late-training rate).

### The ownership head

An optional third head predicts, for every point, who owns it when the
game ends: KataGo's auxiliary ownership target, explained in chapter 06
of the explainer. It is off in every preset. Two config keys control it:

- `ownership = true` adds the head. It is an architecture key, so it
  cannot change on resume.
- `ownership_weight` (0–10, default 1.5) weights the head's loss; 0 keeps
  the head but does not train it.

A run with the head shows its loss in the progress line
(`train loss p 2.42 v 0.36 o 0.590 lr 0.002`) and in the `log.csv`
column `ownership_loss`, which stays empty for a run without the
head. A run started before that column existed gets it, empty, on resume.

`grow --ownership` adds a randomly initialized head to a trained
checkpoint. The head changes neither the policy nor the value, so the
usual check of 8 random positions still applies, and it combines with
`--blocks` and `--filters`. A new run starts from the result like from
any grown network. Its donor buffer may come from a run made before
ownership existed: each game's final ownership is then recomputed by
replaying its moves.

```
$ ./build-blas/grow --from runs/9x9-wide96/checkpoints/gen_0050.azn --ownership --out runs/grown/wide96-g50-own.azn
old: 9x9, history 8, 6 blocks, 96 filters, value_hidden 64, 1032349 parameters
new: 9x9, history 8, 6 blocks, 96 filters, value_hidden 64, ownership head, 1032447 parameters
verified on 8 random positions (max difference 0); wrote runs/grown/wide96-g50-own.azn
$ ./build-blas/train --config configs/9x9.cfg --run runs/9x9-ownership --set filters=96 \
      --set ownership=true --set resignation=false --set lr_schedule=0:0.002 \
      --init-from runs/grown/wide96-g50-own.azn --buffer-from runs/9x9-wide96
```

The head cannot be combined with resignation, which the 9×9 preset turns
on (see [Resignation](#resignation)), hence `--set resignation=false`;
the `9x9-ownership` run predates that and needed no such override.

`--init-from` refuses a checkpoint whose head does not match the config,
and says how to fix it (`grow --ownership`, or `--set ownership=true`).

### Reference networks

The arena's fixed players are the ones a run never promotes or drops:
uniform bots (`bot_simulations`) and **reference networks**
(`reference_networks`), frozen checkpoints such as the best network of an
earlier run. A bot stops measuring anything early: in the 9×9 re-rate the
100-simulation bot scored at most 1 of 20 against every generation from 30
on and was never chosen after 43 (`docs/results/9x9/rerate/results.csv`),
so the presets set `bot_simulations =` (none) and carry a commented-out
`reference_networks` line instead. Leaving the key out of a config keeps
one 100-simulation bot, so a `config.cfg` written before the key existed
resumes as it did. For a 9×9 run with 96 filters, for example:

```
reference_networks = runs/9x9-main/checkpoints/gen_0200.azn, runs/9x9-sims400/checkpoints/gen_0050.azn
```

The first is a 6×64 network, widened to 96 filters to play in this run;
the second already has the run's shape.

- Paths are comma-separated and resolved from the directory `train` runs
  in (absolute paths are safest). Each file is read once per run.
- A reference network smaller than the run's shape is fitted to it with
  `grow`'s operations: widened, deepened, and given an ownership head (or
  its head dropped), so its policy and value are unchanged (widening up to
  float rounding, about 1e-5). Board size, history and `value_hidden` must
  match, and a network with more blocks or filters than the run is
  refused; so is a missing or corrupt file, and a file with the same bytes
  as an earlier entry. Each error names the file.
- Fixed players come bots first: with B bots, reference network j is
  player −(B + j), named `ref1`, `ref2`, … in the progress lines. Like a
  bot it plays `calibration_games` against generation 0 when the run
  starts, and is then chosen by the same expected-score rule. It searches
  with `arena_simulations`.
- `references.csv` lists it with kind `network` (no simulation count), and
  `reference-networks.csv` maps each player ID to its file
  (`player,name,path`).
- `state.bin` (version 4 and later) records each path with a 64-bit hash of the
  file's bytes. `--resume` refuses a changed list or a changed file, and
  `--rerate` refuses a changed file when it keeps the run's list.

### Random symmetry in search

AlphaGo Zero evaluated each position in its search under a dihedral
transform chosen uniformly at random from the board's 8 rotations and
reflections, and mapped the policy back (Silver et al., "Mastering the
game of Go without human knowledge", Nature 2017, Methods, "Expand and
evaluate"). AlphaZero dropped this, since chess and shogi are not
symmetric. By default this project searches like AlphaZero, always on the
untransformed board; two config keys switch on AlphaGo Zero's version:

- `mcts_random_symmetry` (default `false`): self-play's search.
- `arena_random_symmetry` (default `false`): the arena's search, in the
  trainer's arena rounds and in `--rerate`, for network players only (a
  bot's equal priors are the same under every transform). The `arena`
  and `analyze` tools take `--random-symmetry` instead; `arena` also
  takes `--a-random-symmetry` and `--b-random-symmetry` for one side.

Each evaluated position draws one symmetry from the game's own `Rng`
(the root included), so a run stays reproducible from its seed and
independent of the worker count. Both keys are tunable: `--resume` and
`--rerate` may change them, but a re-rate with a different
`arena_random_symmetry` from the live run plays other games and no longer
reproduces its `results.csv`. Every preset leaves both off; `configs/9x9.cfg`
lists them commented out.

In the 9×9 measurements, the symmetries made the search stronger at
play time (about +40 Elo at 200 simulations, +60 at 800), but a
training arm with `mcts_random_symmetry = true` trained no measurably
stronger network than its control over 50 generations; see
[Random symmetry in self-play](docs/results/README.md#random-symmetry-in-self-play).

To measure what the symmetries are worth before turning a key on, play a
checkpoint against itself with them on one side only. Both sides have the
same network and the same budget, so A's score away from 0.5 is the
effect of the search change alone:

```
$ ./build-blas/arena --a runs/9x9-main/checkpoints/gen_0150.azn --b runs/9x9-main/checkpoints/gen_0150.azn --a-random-symmetry --games 200 --simulations 200 --backend blas
```

That example keeps the default `--temperature-moves 4`. Random symmetry
changes the evaluations, not PUCT's exploration rule, so it should change
how widely each side's opening plies are sampled far less than the
settings below do.

### Tuning search settings in the arena

The same one-sided match tunes the search's other settings without a
training run: `c_puct`, the weight of the prior in PUCT, and `mcts_batch`,
the descents gathered into one network call. AlphaGo Zero evaluated
leaves in mini-batches of 8 (Silver et al. 2017, Methods, "Expand and
evaluate"), and here the batch changes the search, not just its speed:
each descent in a batch counts as a loss on its path (virtual loss)
until its leaf is evaluated, so the others spread out instead of
following it. A batch of 1 is plain sequential PUCT. Change one setting
on one side and play the checkpoint against itself; A's score away from
0.5 is that setting's effect at this checkpoint and budget.

Turn the opening temperature off for these matches. With
`--temperature-moves` above 0 the first plies are sampled from each
side's own visit counts, and the settings under test change how spread
out those counts are: a higher `c_puct`, or a batch of 8 whose virtual
loss pushes descents apart, samples more random opening moves, and is
penalised for that rather than for how it searches. With
`--temperature-moves 0` both sides play their most-visited move, and
`--random-symmetry` (on both sides, so it cancels out) keeps the games
apart instead; check the distinct games count in the score line. A batch
of 1 makes 8 times as many network calls per move, so its games are
slower.

```
$ ./build-blas/arena --a runs/9x9-main/checkpoints/gen_0250.azn --b runs/9x9-main/checkpoints/gen_0250.azn --a-c-puct 3 --temperature-moves 0 --random-symmetry --games 400 --simulations 200 --backend blas
Search: random symmetry per network evaluation; c_puct A 3, B 1.5; mcts batch 8
$ ./build-blas/arena --a runs/9x9-main/checkpoints/gen_0250.azn --b runs/9x9-main/checkpoints/gen_0250.azn --a-mcts-batch 1 --temperature-moves 0 --random-symmetry --games 400 --simulations 200 --backend blas
Search: random symmetry per network evaluation; c_puct 1.5; mcts batch A 1, B 8
```

The options take the train config's ranges, `c_puct` in (0, 100] and
`mcts_batch` in 1..256. A `--b-bot` searches with both too, so `--b-c-puct`
and `--b-mcts-batch` apply to it. A setting found this way makes the
arena's search stronger; whether self-play with it (the config keys
`c_puct` and `mcts_batch`) trains a stronger network takes a run.

### Resignation

AlphaGo Zero resigned clearly lost self-play games to save computation
(Silver et al. 2017, Methods, "Self-play"): the side to move resigns when
both its root value and its best child's value are below a threshold
v_resign, chosen automatically so that at most 5% of the games played
out with resignation disabled would have been resigned by their eventual
winner. It is on in the 9×9 preset, as part of its recipe (see
[Presets](#presets)), with the other keys at their defaults, and off in
the 5×5 and 19×19 presets. Six tunable config keys control it:

- `resignation` (default `false`): self-play only; arena rounds,
  `--rerate` and the tools never resign.
- `resign_disabled_fraction` (0–1, default 0.1): the share of games
  played to the end with resignation disabled, to measure false positives.
  It must be above 0 when `resignation` is on.
- `resign_false_positive` (0–0.5, default 0.05): the largest
  false-positive rate v_resign may cause.
- `resign_threshold_initial` (−1–0, default −0.9): v_resign until
  enough disabled games exist.
- `resign_window` (default 500): how many of the most recent disabled
  games the calibration uses.
- `resign_min_games` (default 20, at most `resign_window`): disabled games
  needed before v_resign is calibrated.

How it works:

- After each search the side to move compares max(root value, Q of the
  most visited root child), from its own view (`Mcts::rootValue`,
  `Mcts::bestChildValue`), with v_resign. Black is never offered
  resignation at the empty board. A side that resigns loses; z follows
  from that as from any result, and the SGF says `RE[B+R]` or `RE[W+R]`.
- A disabled game records each side's record lows: the ply and value
  each time its value reached a new minimum. At threshold v it is a false
  positive exactly when the winner's value first drops below v before the
  loser's does (or the loser's never does). In that case resigning at v
  would have lost a won game. Nothing in the check draws from the `Rng`,
  so the game is the same up to that ply. A draw is never a false
  positive.
- After each generation's self-play, v_resign becomes the largest
  threshold on the grid −1.00, −0.99, …, 0.00 whose false-positive rate
  over the last `resign_window` disabled games is within
  `resign_false_positive`.
- Generation g resigns at the threshold computed after generation g − 1,
  and each game draws "disabled?" once from its own `Rng`, so a run stays
  reproducible and independent of the worker count. With
  `resignation = false` nothing is drawn: runs play exactly the games
  they did before the feature existed.
- `state.bin` (version 5) keeps the window of disabled games and which
  buffered games resigned, so `--resume` continues exactly. Since the
  keys are tunable, resume recalibrates v_resign from the window with the
  current values; unchanged keys give the same threshold. A run with an
  older `state.bin` starts with an empty window.
- `log.csv` gains `resign_threshold` (the v_resign used), `resign_rate`
  (resigned games / games with resignation enabled) and
  `resign_false_positive` (the false-positive rate at that threshold over
  the window, this generation's disabled games included). They are empty
  without resignation, and an older run's `log.csv` gets them, empty, on
  resume. The progress line adds, for example, `resign -0.87 rate 0.62 fp 0.031`.
- `ownership = true` with `resignation = true` is refused: a resigned game
  has no final position to take the ownership target from, so a 9×9 run
  with the head needs `--set resignation=false`. For the same
  reason, `--buffer-from` refuses to seed a run with the ownership head
  from a buffer that holds resigned games.

One 9×9 training arm used it: at the defaults, 98% of the games with
resignation enabled were resigned, at a false-positive rate of about
4%, and the games were 53% shorter (41.4 plies against 88.3). See
[Resignation in self-play](docs/results/README.md#resignation-in-self-play)
for what that did to strength, and why the result is confounded.

### The validation loss

The training loss (`policy_loss`, `value_loss` in `log.csv`) is measured
on batches from the replay buffer, the data SGD is fitting, and each
position there is drawn several times (the replay ratio). A lower
training loss can mean better judgment or a closer fit to the buffer;
the training loss alone cannot tell them apart. Each generation's new
self-play games are a held-out set for free: the network has never
trained on them. With `validation_loss = true` (the default; tunable on
resume) each generation also measures:

- `val_policy_loss`, `val_value_loss`, `val_ownership_loss`: the loss of
  the network about to train (generation g − 1's, the one that played
  the games unless gating is on) on every position of generation g's
  self-play games, measured before those games join the buffer.
- `seen_policy_loss`, `seen_value_loss`, `seen_ownership_loss`: the same
  network on as many positions drawn uniformly from its training
  distribution, the buffer as it stood after generation g − 1. Training
  drew from that window at random symmetries, so some of these
  positions it saw several times and some rarely or never. Empty
  whenever the buffer is empty, as at generation 1 of a run started
  without `--buffer-from`.

Both use the training loss's terms: the policy cross-entropy against the
visit distribution π, (z − v)², and, with the ownership head, the
unweighted per-point squared error (like `ownership_loss`). Each position
is shown once, at the identity symmetry, with batch norm in inference
mode (running statistics, as search uses it). The ownership columns are
empty without the head; a measurement that is not a number is logged as
`nan`, not left empty. The progress line adds, for example,
`val p 2.41 v 0.37 seen p 2.36 v 0.31`. An older run's `log.csv` gets the
six columns, empty, on resume.

How to read them:

- Compare `val_*` with `seen_*` of the same row, not with the training
  loss. They measure one network the same way; the training loss uses
  batch statistics and random symmetries, and averages over a network
  that changes during the generation's steps.
- `seen` below `val` is how much better the network does on its
  training distribution than on new games. It mixes fitting with how
  much the fresh games differ from the older games in the window, so
  read it as a trend. A gap that keeps widening while `val` stops
  falling is overfitting the buffer. Both falling together is learning.
- `val` below `seen` is possible and not a fault. Without gating, the π
  targets of the fresh games come from this network's own search, which
  its policy agrees with more than with the searches of the older
  networks that made most of the buffer's targets.
- The policy loss cannot fall below the entropy of the targets (about
  1.99 nats on 9×9, `tools/buf.py`), so compare changes, not levels.
- In a run started from scratch, generation 1's `val` row measures the
  random generation-0 network, so its numbers are not comparable with
  later rows. In a run made before batch norm calibration (above), or
  with `bn_calibrate = false`, that network's running statistics are
  still their initial values and its `val` row is far higher still
  (policy 19.0 for a 10×128 network on 9×9). With `--init-from` generation 0 is the given network
  instead. With `--buffer-from`, generation 1's `seen` row is measured
  on the donor's games, which generation 0 never trained on, so it is a
  held-out number too.

Nothing feeds back into the run. The pass draws from no generator of
self-play, training or the arena (the buffer sample has its own,
`deriveSeed(seed, g, kPhaseValidation)`), changes neither the network nor
the buffer, and does not depend on the worker count. Checkpoints,
`state.bin` and the ratings are byte-identical with it on or off. It is a
forward pass over about twice a generation's new positions: on 9×9
(6×96 network, BLAS), 69 inference batches of 256 took 8% of the time
of 200 training steps. Its time is counted in `train_s`.

### Playing other programs via GTP

Every rating above is measured against the run's own networks and the
uniform bot. `gtp` lets a checkpoint play an outside program instead: it
speaks the Go Text Protocol (GTP version 2), the plain-text protocol Go
programs, match controllers and board programs such as Sabaki use. It is
for evaluation only. Each `genmove` is an MCTS search at temperature 0
with no root noise, reusing the subtree from the previous move, as in the
arena after its opening moves; nothing is trained, and it never resigns.

```
$ ./build-blas/gtp --checkpoint runs/9x9-main/checkpoints/gen_0250.azn --backend blas
```

It reads commands on stdin and answers on stdout, which carries nothing
but GTP; a startup line, one line per `genmove` (the move, its visits and
the root value) and errors go to stderr. `--simulations` (default 200),
`--mcts-batch`, `--c-puct`, `--backend`, `--random-symmetry` and
`--seed` work as in `arena`; `--komi` (7.5) holds until the controller
sends `komi`. It knows `protocol_version`, `name`, `version`,
`known_command`, `list_commands`, `quit`, `boardsize`, `clear_board`,
`komi`, `play`, `genmove`, `undo`, `showboard` and `final_score`. Vertices
are GTP's (columns skip I) in either case, and command names are
case-sensitive, as the protocol says. The rules are the project's: a
network plays only the board size it was trained for (`boardsize 19` to
a 9×9 checkpoint answers `? unacceptable size`), suicide is illegal,
positional superko is enforced (`? illegal move`), and `final_score` is
the Tromp-Taylor area score minus komi, every stone on the board
counting, in the form `B+3.5`. A well-formed vertex off the board
(`K5` on 9×9) is `? illegal move`; text that is no vertex (`I5`, `A0`) is
`? syntax error`. The engine sets no move cap of its own: the controller
decides when a game ends. It does not continue play after two passes in
a row: the game is over, `play` answers `? illegal move` and `genmove`
`? game is over`, and nothing is recorded, so a controller should stop
there (and ask for `final_score`) or send `clear_board`. In Sabaki this
means a game cannot be played on after both sides pass. GTP allows two
moves of one color in a row; the engine records the side to move as
passing in between. Right after a pass that inserted pass would be the
second one and end the game, so such a move is refused the same way
(`? illegal move` for `play`, `? game is over` for `genmove`).

`tools/gtp_match.py` (standard-library Python) plays a match between any
two GTP engine command lines, `--a` and `--b`, colors alternating (A is
Black in odd-numbered games). For GNU Go:

```
$ python3 tools/gtp_match.py \
      --a "./build-blas/gtp --checkpoint runs/9x9-main/checkpoints/gen_0250.azn --backend blas --random-symmetry" \
      --b "gnugo --mode gtp --level 10 --chinese-rules --capture-all-dead --positional-superko" \
      --games 40 --size 9 --komi 7.5 --out runs/gnugo-gen250
```

A game ends after two passes in a row, after `--max-moves` moves
(default 2 × size², the project's cap) or on a resignation. It is scored
by `--scorer`'s `final_score`, A's by default, so put our engine in A: GNU
Go counts Japanese-style territory by default and, even with
`--chinese-rules`, removes the stones it judges dead, while our engine
and its training count Tromp-Taylor. The other engine's `final_score` is
recorded too, and the summary counts games where it names a different
winner. A move the other engine refuses (a ko retake that one program's
ko rule allows and the other's forbids) loses the game for the side that
played it, recorded as a forfeit. An engine that takes longer than
`--timeout` seconds (default 600; 0 for no limit) to answer one command is
taken to be hung: the match stops with an error naming it and the
command, keeping the games already finished. `--out` gets an SGF per game
(with `RU[Tromp-Taylor]` only when our engine is the scorer), a
`results.csv` row per game and each engine's stderr. The summary prints
A's score with a 95% Wilson interval, the Elo difference A − B it implies
(400 · log10(p / (1 − p)), the interval's ends converted the same way)
and the number of distinct games: two engines that both play
deterministically repeat the same two games, so give our engine
`--random-symmetry` (and GNU Go a different seed per run, if needed) to
make games differ.

These GNU Go flags were used for the matches in `docs/results/9x9-gnugo/`
(GNU Go 3.8; check them with `gnugo --help` on another version; the board
size and komi are sent over GTP). `--mode gtp` selects the
protocol; `--chinese-rules` selects area scoring; `--capture-all-dead`
makes it capture dead stones before passing, so a Tromp-Taylor count
agrees with its own judgment; `--positional-superko` selects our ko rule
(its default is simple ko); `--level` (0 to 10, default 10) sets its
strength. To play the network yourself, add `gtp` as an engine in a GTP
board program such as Sabaki, with arguments like
`--checkpoint runs/9x9-main/checkpoints/gen_0250.azn --backend blas`, and
start a game on the checkpoint's board size.

Fifteen 9×9 networks have played GNU Go 3.8 at level 10 this way; see
[Results](#results). On macOS the Homebrew bottle of GNU Go 3.8 fails an
assertion (`board.c:2540`), as Apple clang miscompiles it when
optimizing; build it from the official tarball with GCC (`-O2 -fcommon
-fno-strict-aliasing -std=gnu89`) or at `-O0`, as described in
`docs/results/README.md`.

Pachi 12.90, a Monte Carlo tree search program, is a second and
stronger opponent (`docs/results/9x9-pachi/`). Built without its
neural network (`make MAC=1 DCNN=0 JOSEKIFIX=0`), it ran as

```
pachi --nojoseki -r chinese -t =4000 threads=1 pass_all_alive resign_threshold=0 allow_losing_pass
```

`-t =N` fixes the playouts per move (Pachi checks the count every 50
ms, so it searches somewhat more, and more on a faster machine),
`threads=1` uses one thread, `pass_all_alive` makes it capture dead
stones before passing (like GNU Go's `--capture-all-dead`),
`resign_threshold=0 allow_losing_pass` has it play lost games out and
pass instead of resigning (at low playouts it resigns games it would
win), and `--nojoseki` skips its joseki file, which only 13×13 and
larger boards use. Its pattern files `patterns_mm.gamma` and `patterns_mm.spat` (in
the source tree) go next to the binary. On macOS, release 12.90 needs a
one-character fix in `random.h` to compile (fixed upstream after the
release).

## Presets

`configs/5x5.cfg`, `configs/9x9.cfg` and `configs/19x19.cfg`; the comments
in each file give the measurements behind the values. Time per generation
is self-play + training + arena from the runs' `log.csv`
(`docs/results/README.md` has the full table of keys).

| board | komi | blocks × filters | simulations | games per generation | measured time per generation |
|---|---|---|---|---|---|
| 5×5 | 24.5 | 3 × 32 | 200 | 200 | 11.3 s on average; 60 generations in 11.4 min wall time |
| 9×9 | 7.5 | 6 × 64 | 200 | 200 | 5.6 min on average (4.5 to 7.2); 150 generations in 13 h 55 min on a 16 GB M4 Mac mini (with the earlier 100 games and 200 steps: 4.1 min, 10 h 10 min); continued to 250, 4.8 min over generations 151–250 as games shortened |
| 19×19 | 7.5 | 10 × 128 | 400 | 20 | 58.2 min for generation 1, 129.7 min for generation 2 |

The 9×9 preset is the experiments' "recipe": the `sims200` control's
settings with four AlphaGo Zero-style changes adopted together,
`games_per_generation` 100 → 200, `train_steps` 200 → 400,
`temperature_moves` 20 → 7 (AlphaGo Zero's 30 of 361 points scaled to
81) and `resignation = true`. Continued from the 6×96 generation-50
network, the `9x9-recipe` arm beat the control 0.787 at generation 50
over 400 games (315/400, about +228 Elo) and the 200-games/400-steps arm 0.725,
and scored 0.848 against its start at generation 100 (see
`docs/results/README.md`). Its games average about 51 plies (most are
resigned) against 88, so its 200 games cost about the self-play of 115 played-out
games (1.23 times the control's self-play time); the 400 steps double
the training time. It was validated first by continuing from a
trained network and then from scratch: a 150-generation run with the
preset beat `9x9-main`, the earlier preset's run with the same 6×64
network, seed and generation 0, about 0.9 at equal generations (400
games each), 318/400 (0.795, about +235 Elo) at equal SGD steps
(generation 125 against 250) with about 70% of the self-play
positions, and 341/400 (0.853) with its generation 150 against the
earlier run's generation 250; continued to 250, it beat the earlier
run's generation 250 366/400 (0.915) at equal generations (see
[The 9×9 preset from scratch](docs/results/README.md#the-99-preset-from-scratch-250-generations)).
Two more seeds replicated it (seed 2's generation 250: 372/400, 0.930),
and seed 1 turned out the weakest of the three by 37 and 53 Elo (see
[three seeds](docs/results/README.md#the-preset-from-scratch-three-seeds)).
The preset keeps the 6×64 network: from scratch with the same settings
a 6×96 network was no clearly stronger, and a 10×128 one ended weaker,
its value head overfitting the replay buffer (see
[6×96](docs/results/README.md#the-preset-from-scratch-with-a-696-network)
and [10×128](docs/results/README.md#the-preset-from-scratch-with-a-10128-network)).
A 10×128 network with `games_per_generation = 400` (still 400 steps,
so half the replay ratio) is much stronger, the strongest 9×9 network
measured, but it costs more: twice the games per generation, every
position evaluated by a network with 6.3 times the 6×64 network's
parameters; on the Mac Studio's GPU 8.8 minutes per generation
(self-play 346 s) against 6.3 (197 s) for the 10×128 network with 200
games (see
[10×128 with 400 games](docs/results/README.md#the-10128-network-with-400-games-per-generation)).
The preset does not use it.
The preset's `lr_schedule` (`0:0.02,90:0.002`) holds 0.002 from
generation 90 on; for that 10×128 run a further step, to 0.0002 at
generation 300, helped after it had levelled off (see
[the learning-rate step](docs/results/README.md#continued-to-generation-300-and-a-learning-rate-step)),
but `configs/9x9.cfg` is unchanged: its runs are 150 generations long.
From scratch its games are longer early on, about 100 plies over the
first ten generations, and about 64 on average over the preset's 150
generations.
Earlier 9×9 runs, the reference runs in `docs/results/` among them,
used 100 games, 200 steps, 20 opening moves at temperature and no
resignation (each experiment arm changed only the settings it tested). Each
run's `config.cfg` records the values it used, and `--resume` keeps the
run's own `config.cfg`, so resuming an older run does not pick up the
new preset.

Every preset leaves `workers` and `train_threads` at 0 (all cores);
neither changes a run's results (see Threads above).

Every preset also leaves `bn_calibrate` at its default, true: a new run
starts from a generation 0 whose batch norm is calibrated (see Batch
norm calibration of generation 0 above). The reference runs in
`docs/results/` predate it, so a new run with a preset and the same seed
starts from a different generation 0 than they did. Resuming or
re-rating them is unaffected.

No preset has a bot or a reference network (see Reference networks
above); the reference runs in `docs/results/` were made with one
100-simulation bot or none.

5×5 uses komi 24.5 because 5×5 Go is solved as a Black win by the whole
board; at komi 7.5 Black wins almost every game and the arena stops
telling generations apart (`docs/results/pilots/`). Checkpoints do not store
komi, and `arena` and `analyze` default to 7.5, so evaluating 5×5 checkpoints
needs `--komi 24.5` (and `--backend blas` with the BLAS build).

## Results

From `docs/results/README.md`, which has the details and the sources.

- **9×9: the preset now trains a much stronger network.** The 9×9
  preset's four changes (200 games and 400 SGD steps per generation,
  `temperature_moves = 7` and resignation) were first tested from a
  trained network, where they beat every other setting measured, and
  then from scratch for 250 generations against `9x9-main`, the earlier
  preset's run with the same 6×64 network and seed: 358/400, 358/400,
  363/400 and 366/400 at equal generations 50, 100, 150 and 250 (about
  +370 to +415 Elo), 238/400 (+67) and 318/400 (+235) at equal SGD
  steps (generation 75 against 150, 125 against 250) with about 70% of
  the self-play positions, and 341/400 (0.853, +305) for its generation
  150 against the earlier run's generation 250. At generation 250 the
  recipe run (continued from a trained 6×96 network, twice the size,
  with 300 earlier generations behind it) beat the from-scratch 6×64
  network 244/400 (0.610, +78): two training paths compared, not a
  controlled test. One board size (see
  [the headline](docs/results/README.md#headline-the-99-preset-now-trains-a-much-stronger-network),
  [the section](docs/results/README.md#the-99-preset-from-scratch-250-generations)
  and [the head-to-head](docs/results/README.md#the-recipe-against-the-preset-from-scratch-generation-250)).
- **9×9: the preset from scratch replicates across seeds.** Seeds 2
  and 3 of the 6×64 run, to generation 250, scored 0.748, 0.580, 0.575
  and 0.552 and 0.590, 0.547, 0.500 and 0.575 against seed 1 at
  generations 50, 100, 150 and 250 (400 games each): seed 1 was a
  slightly weak draw, and from generation 100 on the three agree within
  about 0 to 60 Elo. Seed 2's generation 250 beat the earlier preset's
  372/400 (0.930; seed 1's 0.915), so the preset's lead replicates (see
  [three seeds](docs/results/README.md#the-preset-from-scratch-three-seeds)).
- **9×9: the 6×64 network levels off by generation 400.** Seed 1
  continued past 250 scored 0.640, 0.660 and 0.685 against its
  generation 250 at generations 300, 350 and 400: +100 Elo for the
  first 50 generations, then about +15 and +20 (see
  [400 generations](docs/results/README.md#the-preset-from-scratch-continued-to-generation-400)).
- **9×9: larger networks from scratch did not help at the preset's
  settings.** With the same preset, a 6×96 network scored 0.505 to
  0.595 against 6×64 seed 1 at equal generations 100 to 250, within
  the 6×64 seeds' spread. A 10×128 network, which first collapsed from
  an uncalibrated generation 0 (hence `bn_calibrate`), led at
  generation 50 (0.578) and then fell behind, 0.403 at generation 250
  and 0.263 against 6×64's generation 400. Its validation loss shows
  the value head overfitting: at generation 250 a value loss of 0.81 on
  fresh self-play games against 0.42 on its replay buffer (6×64: 0.71
  against 0.64; see
  [6×96](docs/results/README.md#the-preset-from-scratch-with-a-696-network)
  and [10×128](docs/results/README.md#the-preset-from-scratch-with-a-10128-network)).
- **9×9: with 400 games per generation the 10×128 network is the
  strongest.** The same 10×128 run with `games_per_generation = 400`
  and still 400 steps, half the replay ratio, no longer overfits (fresh
  minus buffer value loss 0.07 to 0.11 after the learning-rate drop, as
  for 6×64, against 0.26 to 0.36). It beat 6×64 seed 1 0.925, 0.882,
  0.882 and 0.818 at equal generations 50, 100, 150 and 250, 0.685
  (+135) against 6×64's generation 400 with only 1.14 times its
  self-play positions, and the 10×128 run with 200 games 0.897 to 0.930
  at equal generations (400 games each). With enough fresh games per
  parameter the larger network turns its capacity into strength, at
  8.8 minutes per generation on the Mac Studio against 6.3 with 200
  games (see
  [10×128 with 400 games](docs/results/README.md#the-10128-network-with-400-games-per-generation)).
- **9×9: a learning-rate step lifts the 10×128 network past a
  plateau.** Continued at the learning rate of 0.002, the 400-game run
  levelled off: its generation 300 scored 0.472 against its generation
  250. A copy of it with the learning rate stepped down to 0.0002 at
  generation 300, as AlphaGo Zero lowered its learning rate in steps,
  gained again: generation 350 scored 0.660 (+115 Elo) against
  generation 300, 0.640 against 250 and 0.870 (+330) against 6×64's
  generation 400 (400 games each), with the lowest fresh-game policy
  loss of any 9×9 run (1.908 at generation 350). It is the strongest
  9×9 network measured, against GNU Go and Pachi too (below). The
  arena's running Elo, 20 games per opponent, does not show the gain
  (see
  [the learning-rate step](docs/results/README.md#continued-to-generation-300-and-a-learning-rate-step)).
- **9×9: a second learning-rate step does not clearly help.** Stepped
  again, to 0.00002 from generation 350 to 400, the run's generation
  400 beat its generation 350 0.642 (+102) but scored 0.797 against
  6×64's generation 400 to generation 350's 0.870, a chain of −92: the
  two internal results disagree by about five standard errors. Against
  GNU Go and Pachi the two are level (+494 and +512 on the joint scale,
  a difference of −18 ± 49), and the fresh-game losses are flat
  (policy about 1.96, value gap about 0.01). The first step did the
  work (see
  [the second step](docs/results/README.md#a-second-step-to-000002-at-generation-350)).
- **9×9: the 10×128 network has levelled off.** Continued at 0.00002
  from generation 400 to 450, the run gained nothing more: generation
  450 scored 0.475 against generation 400 and 0.542 against the
  stepped run's generation 350 (400 games each, both intervals
  including 0.5), and its fresh-game losses stayed flat (policy about
  1.98, value gap about 0). Whether or not its learning rate is stepped
  again, the 10×128 network with 400 games per generation sits at
  about +500 on the joint scale with GNU Go at 0; more training on this
  data does not help. A copy of the stepped run continued from
  generation 350 with 800 games per generation is running (see
  [to 450](docs/results/README.md#continued-to-generation-450)).
- **9×9: fewer resignation false positives do not add endgame data.**
  The stepped network's losses to Pachi are long, close games, while
  most of its training positions come from games resigned at about 33
  plies. A copy of the stepped run continued from generation 350 to 400
  with `resign_false_positive = 0.02` instead of AlphaGo Zero's 5%
  (v_resign −0.93 instead of −0.88) lengthened the self-play games from
  36 to 45 plies, but the added plies are middle-game ones: the
  buffer's share of positions at ply 60 or later went from 11.5% to
  10.9%. Its generation 400 beat generation 350 0.632 (+94) but scored
  0.833 against 6×64's generation 400 to generation 350's 0.870; against
  GNU Go and Pachi it is level with generation 350 (+509 and +512 on
  the joint scale, −4 ± 49), and its losses to Pachi are as long and
  as close (median 94 moves against 92; 82 of 204 by 3.5 points or less
  against 87 of 200). Its continuation to 450 is running (see
  [resignation false positives at 0.02](docs/results/README.md#resignation-false-positives-at-002-from-generation-350)).
- **9×9 against GNU Go 3.8 (level 10).** 100 games per network at 200
  simulations, komi 7.5, Tromp-Taylor: the earlier preset's generation
  250 scored 0.16 (−288 Elo against GNU Go), the new preset from
  scratch 0.45 at generation 150 and 0.75 to 0.79 at 250 (both seeds,
  6×64 and 6×96; about +190 to +230), and the recipe's 6×96 network
  0.91 (+402, interval +285 to +519), and 0.61 with its raw policy (1
  simulation). The preset's 10×128 network, whose value head overfits,
  scored only 0.57 (+49) at generation 250, its rerun with 400 games
  per generation 0.91, like the recipe's (0.67 with its raw policy),
  that rerun's generation 350 after its learning-rate step 0.94
  (+478; 0.69 with its raw policy), its generation 400 after a
  second step 0.97 (+604, at GNU Go's ceiling; 0.71 with its raw
  policy), and the generation 400 of its copy with fewer resignation
  false positives 0.96 (+552; 0.79 with its raw policy).
  Seed 1's generation 250
  is level with GNU Go at about 8
  simulations. The ranking agrees with the internal matches (except
  between networks within noise of each other) and so do most gaps,
  so the internal scale shows no sign of inflation. The Elo is
  relative to GNU Go only: CGOS anchors its 9×9 list on an older GNU
  Go, not on 3.8 at level 10, and 9×9 strength does not translate into
  19×19 kyu or dan grades (see
  [the section](docs/results/README.md#against-gnu-go-38-an-outside-anchor)).
- **9×9 against Pachi 12.90 (no neural network, fixed playouts).** 100
  games per pairing, 200 simulations, Pachi single-threaded with its
  resignation off: Pachi at about 2,000 playouts a move (`-t =1000`)
  beats the five networks first rated, which score 0.28 to 0.44 against
  it (0.15 to 0.29 at 4k playouts, 0.08 to 0.13 at 16k). A joint fit
  with GNU Go 3.8 level 10 at 0 puts them at +210 to +301 Elo
  and Pachi at +344 (1k), +480 (4k) and +590 (16k); the 10×128
  network, added later, scored 0.23 against Pachi 1k and fits at +83,
  below every 6×64 network of the same preset, and its rerun with 400
  games per generation scored 0.60, 0.46 and 0.31 against Pachi 1k, 4k
  and 16k and fits at +436, about +135 above the recipe's. That
  rerun's generation 350 after its learning-rate step scored 0.66,
  0.52, 0.52 and 0.30 against Pachi 1k, 4k, 16k and 64k and fits at
  +512, between Pachi 4k and 16k: the strongest network so far, +76
  above its generation 250 (+100 in their direct match). Its generation
  400 after a second step scored 0.61, 0.55, 0.42 and 0.29 and fits at
  +494, and the generation 400 of its copy with fewer resignation false
  positives 0.70, 0.54, 0.35 and 0.37 and fits at +509, both level with
  generation 350. Against Pachi the
  recipe's 6×96 network is level with the scratch run's generation 400
  and about +90 above the generation-250 networks (against GNU Go,
  +190). The scale fits every pairing but Pachi against itself, whose
  1k-to-4k gap is overstated. Relative Elo only: no published rating
  fits this configuration (see
  [the section](docs/results/README.md#against-pachi-1290-a-stronger-outside-anchor)).
- **5×5: criterion met in 2 of 2 runs.** Both final networks (seeds 1 and
  2) beat generation 0 in **100 of 100** games (95% interval
  0.963–1.000), and Elo rises clearly: the mean `log.csv` rating of the
  last 10 generations is +469.5 above the first 10 for seed 1 (+361.3 for
  seed 2). Both curves rise until generation 31–34 and then go flat, once
  the network plays 5×5's known perfect line (96.8% of the empty-board
  prior on the center point) and Black wins nearly every self-play game.
- **9×9: criterion not met — the eye check fails.** The final network
  beats generation 0 100/100 (0.963–1.000), and the atari check passes
  (the capture is the top-visited move, 63 of 200 visits). But in the eye
  check the one move that gives a Black group two eyes has a prior below
  1% and is not among the ten most visited moves, and the network rates
  the group's death as no worse than its life (later evidence from a fair
  comparison qualifies this; see the ownership-head bullet below). The `elo.csv` curve rises
  to 784.8 at generation 54 and then goes flat (674.5 at generation 150; a
  slope of only +0.41 Elo per generation over the last third), but that
  is an artifact of anchoring on generation 0: 100-game head-to-heads show
  steady improvement — generation 150 beats generation 50 **98/100**,
  generation 90 86/100, generation 100 76/100 and generation 120 67/100,
  and generation 90 beats generation 50 89/100. Refit without the games
  against generation 0, the curve rises to the end (+449 Elo from
  generation 50 to 150). Re-rated with rating-aware opponents (with
  `arena_opponents = 2`; `docs/results/9x9/rerate/elo.csv`), it rises
  with a slope of +2.83 Elo per generation over the last third, and
  generation 150 is +634 above generation 50, against the head-to-head's
  +676.
- **9×9 continued to 250 and grown to 10 blocks.** The 6-block run was
  continued to generation 250 (re-rated Elo 1728.3 at 150, 1799.5 at 250),
  then grown to 10 blocks and trained 50 more generations. The grown
  network beats the old generation 250 59/100 (0.492–0.681) and 61/100
  at generation 25, about +60 to +80 Elo, and still fails the eye check:
  capacity alone is not the bottleneck at this budget. See
  [the section](docs/results/README.md#99-continued-to-250-and-grown-to-10-blocks).
  A 6×96 widening of the same network scored 70/100 against the old 250
  (+147 Elo) but only 52/100 against the 10-block net, so width and depth
  are not separated (see
  [the section](docs/results/README.md#grown-to-696-wider-and-width-vs-depth)).
- **9×9, more simulations.** Doubling self-play simulations (400 vs 200)
  gave no measurable gain at generation 50 (52/100) for 1.66× the time, and
  the eye check still fails (see
  [the section](docs/results/README.md#more-simulations-in-self-play-400-vs-200)).
- **9×9, ownership head.** Training an ownership head alongside the 200-simulation
  run made no measurable difference against the same run without it (48/100 at
  generation 25, 55/100 at 50, interval 0.452–0.644) and the eye check still fails,
  but the head's maps show the network reads the group's life and death correctly,
  and a fair comparison suggests it skips B1 because it judges another move bigger
  (see [the section](docs/results/README.md#an-ownership-head-auxiliary-target)).
- **All post-250 runs against one reference (gen 200).** Re-rated against the
  same frozen gen-200 network, wide96, grow10, sims200, sims400 and ownership
  all gained a similar, modest amount in 50 generations, within about ±40 Elo
  noise. All of them took the same 10,000 SGD steps at learning rate 0.002,
  which fits that pattern (see [the section](docs/results/README.md#all-post-250-runs-against-one-reference-gen-200)).
- **9×9, more self-play games.** Doubling games per generation (200 vs 100)
  gave at best a small edge at equal generations (61/100 at generation 25,
  56/100 at 50, interval 0.462–0.653), not clearly real, for 1.59× the time.
  The run kept 200 training steps per generation, so its replay ratio fell
  from 5.8 to 2.9: it tested fresher data, not more learning, and does not
  show that data quantity is not the bottleneck (see
  [the section](docs/results/README.md#more-self-play-games-per-generation-200-vs-100)).
  A run with 200 games and 400 steps, which keeps the ratio, did gain;
  see the learning-budget bullet below.
- **9×9, learning-rate restart.** Restarting the learning rate at 0.02 and
  stepping it down to 0.006 and 0.002, instead of a flat 0.002, put the run
  behind the control at generation 25 (36/100, interval 0.273–0.458) and
  level with it at 50 (49/100): no measurable gain at 100-game resolution
  (see [the section](docs/results/README.md#a-learning-rate-restart-002-to-0002)).
- **9×9, arena screens of AlphaGo Zero search settings.** Generation 250
  against itself, 400 games, one setting changed on one side. Random
  symmetry in search scored 0.557 at 200 simulations (interval
  0.509–0.605, about +40 Elo) and 0.585 at 800 (+60): stronger play,
  but not a better-trained network (see the symmetry arm below).
  `c_puct` 0.75 to 1.25 was within noise of the preset 1.5, while 2.0
  and 3.0 were clearly worse; a batch of 1 against 8 was +30 Elo, not
  significant, so the presets' `c_puct` and batch stay (see
  [the section](docs/results/README.md#arena-screens-of-alphago-zero-search-settings)).
- **9×9, resignation (AlphaGo Zero's).** The `sims200` control's
  settings plus `resignation = true` beat the control 238/400 at generation 50
  (0.595, interval 0.546–0.642, about +67 Elo) and 227/400 at 25, with
  self-play games 53% shorter (41.4 plies against 88.3) and a
  false-positive rate of 0.041. The gain cannot be put down to
  resignation alone: with the same 200 training steps per generation on
  half the positions, the replay ratio rose from 5.8 to 12.5 and the
  buffer spanned about 48 generations instead of 23, and most
  after-pass positions were gone (see
  [the section](docs/results/README.md#resignation-in-self-play)).
- **9×9, `temperature_moves = 7`.** Sampling the first 7 self-play moves
  instead of 20 (AlphaGo Zero's 30 of 361 points scaled to 81) beat the
  control 242/400 at generation 50 (0.605, interval 0.556–0.652, about
  +74 Elo) and 220/400 at 25, with nothing else changed, the same data
  volume and the same replay ratio: the cleanest single-change result of
  the post-250 runs, and since adopted in the 9×9 preset as part of
  its recipe (see [Presets](#presets)). A 400-game match puts the control's own gain over the start
  at 232/400 (+56 Elo), against +100 and +94 for the two arms; the
  re-rate against gen 200 agrees in direction, within its ±40 noise (see
  [the section](docs/results/README.md#seven-opening-moves-at-temperature-temperature_moves--7)).
- **9×9, random symmetry in self-play.** The `sims200` control's settings
  plus `mcts_random_symmetry = true` trained no measurably stronger
  network: 198/400 against the control at generation 50 (0.495,
  interval 0.446–0.544) and level with it on the re-rate against gen
  200, with almost the same data (target entropy 1.969 nats against
  1.948). Its other single-checkpoint matches, 222/400 at generation 25
  and 258/400 against the start (+104, against the control's +56),
  show how much one checkpoint can vary. The setting costs nothing, but
  its play-time gain did not become a training gain; for play strength,
  use the symmetries at evaluation (see
  [the section](docs/results/README.md#random-symmetry-in-self-play)).
- **9×9, the learning budget.** The `sims200` control's settings with
  twice the games and twice the SGD steps per generation (200 games and
  400 steps, so the replay ratio stays at the control's 5.8) beat the
  control 256/400 at generation 25 (0.640, interval 0.592–0.686, about
  +100 Elo) and 237/400 at 50 (0.593, interval 0.544–0.640, +65), and
  gained the most over the start of the post-250 arms (264/400, +115,
  against the control's +56). The games run, which differs from it only
  in taking 200 steps, showed no clear gain, and a steps-only arm (below)
  showed none either, so it is the steps together with fresh data that
  helped. It is not a free win: it costs twice the compute per
  generation, and at equal compute the re-rate against gen 200 puts it
  level with the control (see [the section](docs/results/README.md#the-learning-budget-200-games-and-400-steps-per-generation)).
- **9×9, steps only.** The `sims200` control's settings with 400 SGD
  steps per generation instead of 200, on the same 100 games (a replay
  ratio of 11.7 against 5.8), trained no stronger network: +5 Elo over
  the control pooled over generations 46–50, although its generation 50
  alone beat the control's 229/400 (0.573), the clearest case here of
  one checkpoint misleading (see
  [the section](docs/results/README.md#steps-only-100-games-and-400-steps-per-generation)).
- **9×9, the recipe.** The `sims200` control's settings with
  `temperature_moves = 7`, resignation, 200 games and 400 steps per
  generation, for 100 generations, gained by far the most of any 9×9
  experiment: 315/400 against the control at generation 50 (0.787,
  interval 0.745–0.825, about +228 Elo), 290/400 against the
  learning-budget arm, +170 over the control pooled over generations
  46–50, and still improving at generation 100 (268/400 against its own
  generation 50; 339/400 against the start). Its games average about 51
  plies (most are resigned) against 88, so the 200 games cost about 1.2 times the
  control's self-play and the 400 steps twice its training; it is ahead
  at equal compute too. Its parts alone gained +22 to +44 on the same pooled
  measure. Continued to generations 200 and 250, it was still
  improving: generation 200 beat generation 100 299/400 (0.748) and
  generation 250 beat 200 253/400 (0.632), about +19 Elo per 10
  generations, and generation 250 beat the start 370/400, while the
  value head's fresh-game loss stayed flat and its buffer loss fell, a
  gap that widened to 0.16 by generation 200 and held there (see
  [the section](docs/results/README.md#the-recipe-four-changes-together-250-generations)).
  It is now the 9×9 preset (see [Presets](#presets)), and from scratch
  it beats the earlier preset; at generation 250 this run's 6×96
  network beat the 6×64 one from scratch 244/400 (see the first 9×9
  bullet above).
- **9×9, final strength of the post-250 runs, pooled.** Each run's
  generations 46–50 against the shared start, 200 games each (1,000 per
  run, about ±31 to ±35 Elo for a difference between runs), because
  single checkpoints varied by about 50 Elo. Against the control: the
  recipe +170; the learning budget +44 and `temperature_moves = 7` +37,
  both confirmed; resignation and random symmetry +22 each, inside the
  noise; more games +13, the learning-rate restart +13, steps only +5,
  and 400 simulations −18, no gain (see
  [the section](docs/results/README.md#final-strength-of-the-post-250-runs-pooled-generations-46-to-50)).
- **19×19: criterion met (it runs).** Two generations complete with finite
  losses in 58.2 and 129.7 minutes, and both checkpoints load in
  `analyze`. Two generations say nothing about strength, and none is
  claimed.
- **The pass bug.** The first set of reference runs exposed a search
  blind spot: a game-ending pass reply with a tiny prior was never
  visited, so trained 9×9 networks passed into Tromp-Taylor losses and
  generation 0 won 938 of 3,000 arena games against them. After the fix
  it won 72 of 3,000. `docs/results/passbug/README.md` is the case study.

<img src="docs/results/elo.svg" width="640" alt="Elo by generation, elo.csv refits: 5x5 seed 1 rises to about 1100 by generation 34 and stays there; 9x9 rises to 785 at generation 54 and then stays flat, between 601 and 735 from generation 80 on">

<img src="docs/results/elo-9x9.svg" width="640" alt="Three fits of the 9x9 run: the ladder elo.csv refit, anchored on generation 0, goes flat after generation 50 and ends at 674.5; the ladder refit without generation-0 pairs, anchored at generation 50, keeps rising to +449 at generation 150; the dashed re-rated curve, the same checkpoints replayed against rating-aware opponents and anchored on generation 0, rises to the end at 1766.6, 634 above generation 50">

The first chart is the `elo.csv` refit of the 5×5 seed-1 and 9×9 runs,
both anchored on generation 0 = 0. The second shows why the 9×9 curve
flattens: refit without the pairs against generation 0 (anchored so
generation 50 = 0), the same table rises to the end; so does the dashed
curve, the run re-rated with rating-aware opponents. The charts are drawn
by `tools/plot_elo.py` (standard-library Python):

```bash
python3 tools/plot_elo.py docs/results/5x5/elo.csv docs/results/9x9/elo.csv > docs/results/elo.svg
python3 tools/plot_elo.py "9×9 elo.csv, ladder (gen 0 = 0)=docs/results/9x9/elo.csv" \
    "9×9 ladder without gen-0 pairs (gen 50 = 0)=docs/results/9x9/elo-without-gen0.csv" \
    "9×9 re-rated (gen 0 = 0)=docs/results/9x9/rerate/elo.csv" > docs/results/elo-9x9.svg
python3 tools/plot_elo.py "5×5 seed 1=docs/results/5x5/elo.csv" "5×5 seed 2=docs/results/5x5-seed2/elo.csv" > docs/results/elo-5x5.svg
python3 tools/plot_elo.py "9×9 before the pass fix=docs/results/passbug/9x9-main/elo.csv" \
    "9×9 after the fix=docs/results/9x9/elo.csv" > docs/results/elo-passbug.svg
```

## Learn how it works

- [`docs/algorithm-explained.md`](docs/algorithm-explained.md) — the
  explainer: every idea, chapter by chapter in the order the code runs,
  quoted against the real source, with the measured results.
- [`docs/algorithm-explained.html`](docs/algorithm-explained.html) — the
  same text, illustrated: board, ko, im2col, network, search and
  training-loop diagrams, and the Elo charts. Open it in a browser; it
  follows the system's light or dark theme.
- [`docs/results/README.md`](docs/results/README.md) — every measured
  number and the verdict for each board size.
- [`docs/results/passbug/README.md`](docs/results/passbug/README.md) — the
  pass blind spot: symptom, diagnosis, fix, before and after.
- [`docs/superpowers/specs/2026-09-29-alphazero-go-design.md`](docs/superpowers/specs/2026-09-29-alphazero-go-design.md)
  — the design spec.
- [`docs/superpowers/plans/2026-09-29-alphazero-go.md`](docs/superpowers/plans/2026-09-29-alphazero-go.md)
  — the implementation plan.
- [`docs/superpowers/specs/2026-10-01-rating-aware-arena-design.md`](docs/superpowers/specs/2026-10-01-rating-aware-arena-design.md)
  and [`docs/superpowers/plans/2026-10-01-rating-aware-arena.md`](docs/superpowers/plans/2026-10-01-rating-aware-arena.md)
  — the rating-aware arena: opponents chosen by rating, the uniform bot and `--rerate`.
- [`docs/superpowers/specs/2026-10-03-ownership-head-design.md`](docs/superpowers/specs/2026-10-03-ownership-head-design.md)
  and [`docs/superpowers/plans/2026-10-03-ownership-head.md`](docs/superpowers/plans/2026-10-03-ownership-head.md)
  — the ownership head: an auxiliary per-point target, `grow --ownership` and the analyze map.
- [`docs/superpowers/specs/2026-10-04-resignation-design.md`](docs/superpowers/specs/2026-10-04-resignation-design.md)
  — resignation in self-play, with AlphaGo Zero's false-positive calibration.
- [`docs/superpowers/specs/2026-10-05-validation-loss-design.md`](docs/superpowers/specs/2026-10-05-validation-loss-design.md)
  — the validation loss: the network scored on each generation's fresh games before it trains on them.
- [`docs/superpowers/specs/2026-10-08-multithreaded-training-design.md`](docs/superpowers/specs/2026-10-08-multithreaded-training-design.md)
  — the training step on every core (`train_threads`), bit for bit the single-threaded result.
- [`docs/superpowers/specs/2026-10-09-metal-gpu-backend-design.md`](docs/superpowers/specs/2026-10-09-metal-gpu-backend-design.md)
  and [`docs/superpowers/plans/2026-10-09-metal-gpu-backend.md`](docs/superpowers/plans/2026-10-09-metal-gpu-backend.md)
  — the Metal GPU backend: hand-written kernels, the batching evaluator and why timing cannot change a game.
- [`docs/superpowers/specs/2026-10-10-arena-gpu-design.md`](docs/superpowers/specs/2026-10-10-arena-gpu-design.md)
  — an arena round's independent matches played at once, one hub per network.
- [`docs/superpowers/specs/2026-10-10-bn-calibration-design.md`](docs/superpowers/specs/2026-10-10-bn-calibration-design.md)
  — batch norm calibration of a new run's generation 0, so a deep random network does not saturate in inference mode.
- [`docs/superpowers/specs/2026-10-18-distributed-selfplay-design.md`](docs/superpowers/specs/2026-10-18-distributed-selfplay-design.md)
  and [`docs/superpowers/plans/2026-10-18-distributed-selfplay.md`](docs/superpowers/plans/2026-10-18-distributed-selfplay.md)
  — distributed self-play: games assigned to engines by index, remote slices, and what stays exact.
- [`docs/superpowers/specs/2026-10-20-distributed-arena-design.md`](docs/superpowers/specs/2026-10-20-distributed-arena-design.md)
  and [`docs/superpowers/plans/2026-10-20-distributed-arena.md`](docs/superpowers/plans/2026-10-20-distributed-arena.md)
  — the distributed arena: each arena wave's games split across the same engines, verified by replay.
- [`docs/superpowers/specs/2026-10-23-dynamic-selfplay-design.md`](docs/superpowers/specs/2026-10-23-dynamic-selfplay-design.md)
  and [`docs/superpowers/plans/2026-10-23-dynamic-selfplay.md`](docs/superpowers/plans/2026-10-23-dynamic-selfplay.md)
  — dynamic allocation: one queue per generation, the handout rule, self-play streams and the recorded assignment.
- [`docs/superpowers/specs/2026-11-19-streamed-arena-and-readmission-design.md`](docs/superpowers/specs/2026-11-19-streamed-arena-and-readmission-design.md)
  and [`docs/superpowers/plans/2026-11-19-streamed-arena-and-readmission.md`](docs/superpowers/plans/2026-11-19-streamed-arena-and-readmission.md)
  — dynamic arena waves from one streamed queue, and readmission of machines that come back mid-phase.
- [`docs/superpowers/specs/2026-11-30-connection-loss-readmission-design.md`](docs/superpowers/specs/2026-11-30-connection-loss-readmission-design.md)
  and [`docs/superpowers/plans/2026-11-30-connection-loss-readmission.md`](docs/superpowers/plans/2026-11-30-connection-loss-readmission.md)
  — readmission after a lost connection (ssh's exit 255 with its own message), whatever a probe finds right after.

`python3 tools/check_citations.py` checks that every `file:line` citation
in both explainers still points at the quoted definition.

## Extending to the GPU

The first step is in place: `backend = metal` (see **Backends**). The
Metal spike (`docs/results/metal-bench.txt`) decided its shape:
- A `Backend` that sends each gemm to the GPU gains nothing. The copies
  and the per-call wake-up eat the gain, and most of a pass is not gemm.
- Apple's MPS library is fast, but a position's output depends on the
  other positions in its batch.

So the whole forward pass runs as hand-written Metal kernels, one per
CPU layer. A batching evaluator gathers the leaves of every worker's
search into large GPU passes, and MCTS is unchanged. The kernels are
batch-independent by construction and by test, so results stay
independent of timing.

Measured on the M5 Max with the machine otherwise idle
(`docs/results/bench.txt`):

- **Throughput.** 36 threads sending batch-8 requests through the hub
  evaluate 27,200 positions per second on 9×9 6×96 (passes of about 93
  positions). 18 CPU workers manage 15,000, so the hub is 1.8× faster. On
  the 6×64 preset it reaches 46,900 against 32,400 (1.45×). The 19×19
  10×128 network gains most: 2,740 against 860 (3.2×).
- **A real generation**, 9×9 6×96, 200 games:
  - self-play takes 89 s instead of 143 s (1.60×);
  - the arena, a single 20-game match at generation 1, 12 s either way;
  - the generation, training included, 138 s instead of 194 s (1.40×).

  Every move, loss and the new checkpoint came out the same with both
  backends in that generation.
- **The arena, once its matches were played at once**
  ([design](docs/superpowers/specs/2026-10-10-arena-gpu-design.md)): a
  9×9 6×96 generation whose arena plays four opponents, 80 games.
  - The arena takes 31.2 s with `metal`. With `blas` it takes 44.5–47.0 s
    with the same code (1.43–1.51×) and 51.5 s with the code before
    (1.65×).
  - Before the change, `metal` took 50.0 s, matches one after another.
  - The old and new binaries wrote byte-identical files.

All of the design's Phase A targets are now met: self-play, throughput,
the whole generation, and the arena's 1.3×. A single 20-game match, as at
generation 1, still gains little: too few searches run at once to fill
the GPU's passes.

Next is training on the GPU (phase B of the
[plan](docs/superpowers/plans/2026-10-09-metal-gpu-backend.md)): the
backward pass, the losses and SGD as kernels, opt-in with
`gpu_training = true`. The CPU's other cores came first. The training
step runs on all of them (`train_threads`), 4.6× faster for 6×96 on 9×9.

An NVIDIA GPU is the second GPU backend, `cuda`, for self-play engines
only ([design](docs/superpowers/specs/2026-10-20-cuda-inference-backend-design.md),
[plan](docs/superpowers/plans/2026-10-20-cuda-inference-backend.md)). It
is the Metal design on another vendor's GPU: a `BatchRunner` behind the
same hub, one hand-written fp32 kernel per CPU layer, and the same
contract, each position's outputs independent of its batch. A spike
(`tools/cuda_bench`) decided two things. cuBLAS is out: a position's
results change with the batch (75–95% of its elements). Each 3×3
convolution is one fused kernel, an implicit GEMM that reads the input
where im2col would have and applies batch norm, the skip and ReLU at the
end. That saves writing and re-reading a 150 MB column matrix per 13×13
layer, and gives the same bits as the separate kernels. Each gemm output
is one `fmaf` chain in k order, which the tests hold bitwise against the
same chain on the CPU.

On an RTX 4070 Ti SUPER (`docs/results/cuda-bench.txt`), the hub runs
at 31,000 positions per second on 13×13 6×96, 60,600 on 9×9 6×96 and
6,900 on 19×19 10×128. That is 2.1–2.5× the M5 Max's Metal hub. A real
13×13 slice of 256 games ran at 30,000 per second with the whole process
under one CPU core.

**16-bit CUDA.** `cuda16` is a second CUDA engine (`pc/cuda16`) whose
residual trunk runs on the GPU's tensor cores
([design](docs/superpowers/specs/2026-10-24-cuda-fp16-design.md),
[plan](docs/superpowers/plans/2026-10-24-cuda-fp16.md)). Each 3×3
convolution is still one implicit GEMM, but with the pixels as its rows,
so the activations (stored as fp16, channels last) and the weights
(converted once per upload) both arrive with k contiguous, ready for
`mma.sync` with fp32 accumulation. Batch norm, the skip and ReLU stay
fp32, and so do the heads, on `cuda`'s kernels. Every output is still one
chain of steps in k order that sees only its own row and column, so a
position's outputs remain independent of its batch, which the tests check
bitwise. What changes is the distance from the exact network: on real
positions of the 13×13 and 19×19 runs' checkpoints, fp16 logits are within
2.6e-3 of the largest logit and values within 3.0e-3, with the same best
move in every position (bf16 was 7–10× further, so the engine is fp16).
On the RTX 4070 Ti SUPER (`docs/results/cuda16.txt`) the hub runs at
27,500 positions per second on 19×19 10×128 and 124,700 on 13×13 6×96,
4.3× and 4.2× `cuda`; a trunk convolution reaches 65 TFLOP/s, about three
quarters of the tensor cores' fp32-accumulate peak. The same network
playing itself with one side on each engine scored 54.5% ± 5.8% for
`cuda16` over 288 games at 800 simulations. It is the same contract with a
looser tolerance, so it gets its own fingerprint (`fp16 kernels …`), and
`cuda` stays as it was.

A Mac's Neural Engine and Core ML's float16 GPU path are the engines `ane`
and `coreml_gpu` (**The Core ML engines**, above). Unlike the hand-written
kernels, they trade the 32-bit contract for a second, float16 tier of
tolerance, and in exchange run the 19×19 network 5–9× faster than `metal`
on the Studio and 17× faster on a mini.

## Authorship

Written by Mark Castelluccio. Designed and implemented with the assistance of
Claude (Anthropic), an AI assistant; commits carry a Co-Authored-By trailer.

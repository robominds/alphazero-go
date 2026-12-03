// The coordinator: plays one generation's self-play games on the engines
// that selfplay_engines lists, and its arena waves on the engines that
// arena_engines lists, and records who played what.
//
// assignGames cuts the games (a generation's self-play games, or one arena
// wave's games, numbered match-major) into one contiguous slice per engine.
// Each local engine (local/metal, local/blas, ...) plays its slice on its
// own thread, with its own pool of workers and evaluators, at the same time
// as the others: a GPU engine's hubs and a CPU engine's per-worker BLAS
// backends share nothing but the read-only networks. The slices are then
// merged by game index, never by the order they finished in, so the results
// depend only on the assignment and on what each engine computes. A remote
// engine's slice (a machine of the hosts file) is a job file sent through a
// Transport to that machine's selfplay binary, whose verified result file
// comes back.
//
// Every slice is written to the run's manifests, selfplay-engines.csv and
// arena-engines.csv: the engine planned for it, the engine that played it,
// that engine's fingerprint and build, and what it cost. With the seed, the
// manifests are the exact recipe for every game of the run.
//
// With pipeline = on, a generation's self-play (play) and the previous
// generation's arena (playArena) run at once, on two threads, against one
// coordinator. Each kind runs one phase at a time; what the two share (the
// machines' states, the networks kept on each machine, the fingerprints) is
// guarded, each phase keeps its own failure flag, and cancel() stops both.
//
// Mark Castelluccio, with assistance from Claude (Anthropic).
#pragma once
#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <ostream>
#include <string>
#include <thread>
#include <vector>
#include "azgo/arena.hpp"
#include "azgo/config.hpp"
#include "azgo/engines.hpp"
#include "azgo/network.hpp"
#include "azgo/pace_board.hpp"
#include "azgo/selfplay.hpp"
#include "azgo/selfplay_slice.hpp"
#include "azgo/subprocess.hpp"

namespace azgo {

// One slice of one generation: the games, the engine the assignment
// planned and the one that played it (equal unless a slice fell back),
// that engine's fingerprint and build (shortBuildId), the statistics, and
// a note ("" or why another engine played it). An arena slice also has its
// wave (1, 2, ... in the generation); its games are wave indices.
struct SliceReport {
    Slice slice;
    std::string planned, engine, fingerprint, build, note;
    SliceStats stats;
    int wave = 0;   // arena slices only
    // Dynamic allocation: one report per engine, slice.count the games it
    // played (which ones: Coordinator::assignment(), or arena-games.csv for
    // an arena wave), slice.first unused.
    bool dynamic = false;
};

// ---- transports ----------------------------------------------------------------
//
// How the coordinator reaches a machine's work directory and its selfplay
// binary. Remote paths are the coordinator's own (workdir/run-id/...);
// errors are SliceErrors, which the failure policy handles like a failed
// slice.
class Transport {
public:
    virtual ~Transport() = default;
    // Copies a local file to `remote`, creating its directory, atomically
    // (to a unique remote + ".part-..." name, then renamed).
    virtual void upload(const std::string& local, const std::string& remote) = 0;
    virtual bool exists(const std::string& remote) = 0;
    // The names of the files in a remote directory (none if it is missing).
    virtual std::vector<std::string> list(const std::string& remoteDir) = 0;
    // Runs the machine's selfplay binary with `args` (niced), its stdout
    // and stderr appended to the local file `log`; timeout and cancel as
    // runProcess. The process gets a held stdin (ProcessOptions::holdStdin):
    // with --exit-on-stdin-eof it stops when the coordinator is gone or the
    // connection drops.
    virtual ProcessResult run(const std::vector<std::string>& args, const std::string& log,
                              double timeout, const std::atomic<bool>* cancel) = 0;
    ProcessResult run(const std::vector<std::string>& args, const std::string& log,
                      double timeout) {
        return run(args, log, timeout, nullptr);
    }
    virtual void download(const std::string& remote, const std::string& local) = 0;
    // Starts the machine's selfplay with `args` (niced, as run()) as a
    // stream (azgo/selfplay_stream.hpp): the channel is its stdin and
    // stdout; its stderr is appended to the local file `log`.
    virtual std::unique_ptr<StreamChannel> openStream(const std::vector<std::string>& args,
                                                      const std::string& log) = 0;
    // Removes the files that exist; missing ones are no error.
    virtual void remove(const std::vector<std::string>& remote) = 0;
    // Best effort: stops the processes whose command line holds `pattern`,
    // a job file's run-id/name (unique to one slice attempt), after a
    // timeout or a cancel and before a retry, in case the remote outlived
    // its connection.
    virtual void killJob(const std::string& pattern) = 0;
    // Whether the machine answers at all, quickly (ssh with a 3 s connect
    // timeout running `true`; for this machine, whether exe exists).
    virtual bool reachable() = 0;
    // Removes a remote directory if it is empty (best effort).
    virtual void removeDirIfEmpty(const std::string& remoteDir) = 0;
    // The timeout of the small commands (mkdir, test, ls, rm, pkill); short
    // for the cleanup after a cancel, so a dead machine cannot hold it up.
    void setCommandTimeout(double seconds) { commandTimeout_ = seconds; }
protected:
    double commandTimeout_ = 60;
};

// A machine with ssh: scp for files and ssh for commands, each a child
// process (runProcess), never a local shell. The one string the remote
// shell parses is built from hosts-file values and coordinator paths, each
// checked against [A-Za-z0-9_./~@:+-] again here.
class SshTransport : public Transport {
public:
    explicit SshTransport(MachineSettings machine, std::string log = "");
    void upload(const std::string& local, const std::string& remote) override;
    bool exists(const std::string& remote) override;
    std::vector<std::string> list(const std::string& remoteDir) override;
    using Transport::run;
    ProcessResult run(const std::vector<std::string>& args, const std::string& log, double timeout,
                      const std::atomic<bool>* cancel) override;
    void download(const std::string& remote, const std::string& local) override;
    std::unique_ptr<StreamChannel> openStream(const std::vector<std::string>& args,
                                              const std::string& log) override;
    void remove(const std::vector<std::string>& remote) override;
    void killJob(const std::string& pattern) override;
    bool reachable() override;
    void removeDirIfEmpty(const std::string& remoteDir) override;
private:
    ProcessResult command(const std::vector<std::string>& words, double timeout);
    std::string why(const ProcessResult& r) const;
    MachineSettings m_;
    std::string log_;   // where scp's and ssh's own messages go ("" = /dev/null)
};

// A machine without ssh: this machine, the selfplay binary as a separate
// process, files copied with std::filesystem ("~/" is $HOME). Tests use it
// as a fake remote; it can also run a niced CPU engine here.
class SubprocessTransport : public Transport {
public:
    explicit SubprocessTransport(MachineSettings machine);
    void upload(const std::string& local, const std::string& remote) override;
    bool exists(const std::string& remote) override;
    std::vector<std::string> list(const std::string& remoteDir) override;
    using Transport::run;
    ProcessResult run(const std::vector<std::string>& args, const std::string& log, double timeout,
                      const std::atomic<bool>* cancel) override;
    void download(const std::string& remote, const std::string& local) override;
    std::unique_ptr<StreamChannel> openStream(const std::vector<std::string>& args,
                                              const std::string& log) override;
    void remove(const std::vector<std::string>& remote) override;
    void killJob(const std::string& pattern) override;
    bool reachable() override;
    void removeDirIfEmpty(const std::string& remoteDir) override;
protected:
    MachineSettings m_;
};

// For tests: SubprocessTransport's files, but run() calls runJob on
// the calling thread (the selfplay app's arguments, parsed here), and
// answers --version and --fingerprint as the app does; openStream runs
// runStreamJob on a thread of its own, over two pipes.
class InProcessTransport : public SubprocessTransport {
public:
    using SubprocessTransport::SubprocessTransport;
    using Transport::run;
    ProcessResult run(const std::vector<std::string>& args, const std::string& log, double timeout,
                      const std::atomic<bool>* cancel) override;
    std::unique_ptr<StreamChannel> openStream(const std::vector<std::string>& args,
                                              const std::string& log) override;
};

// SshTransport when the machine has ssh, else SubprocessTransport. `log`:
// where the ssh transport's own messages go.
std::unique_ptr<Transport> makeTransport(const MachineSettings& machine,
                                         const std::string& log = "");

// The argument vectors SshTransport runs, for tests. sshArgv runs the
// machine's selfplay with `args`:
//   ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=15
//       -o ServerAliveCountMax=4 <ssh> 'exec nice -n <nice> <exe> <args...>'
// scpArgv copies local to remote (upload) or back. Both throw
// std::logic_error if any piece holds a character outside
// [A-Za-z0-9_./~@:+-] or the target or a path starts with '-': the
// hosts file refuses such values, so it means a bug, not bad input. The
// local path of scpArgv is not checked (it reaches no shell) but made
// absolute.
std::vector<std::string> sshArgv(const MachineSettings& machine,
                                 const std::vector<std::string>& args);
std::vector<std::string> scpArgv(const MachineSettings& machine, const std::string& local,
                                 const std::string& remote, bool upload);

// ---- the coordinator ---------------------------------------------------------------

class Coordinator {
public:
    // cfg.selfplayEngines and cfg.arenaEngines must not both be empty.
    // `hosts` gives each machine's settings (local's defaults when it has no
    // line). Progress and notes go to `log` (null: silent). runDir names the
    // run on remotes (runIdOf).
    Coordinator(const Config& cfg, const std::string& runDir, HostsFile hosts, std::ostream* log);
    // Removes the networks it uploaded (best effort): a remote keeps no
    // file of a run between two coordinators.
    ~Coordinator();

    // Before a run writes anything (and writing nothing), for the engines of
    // both lists:
    //  - local engines: checkBackendAvailable; for metal (cuda)
    //    checkMetalInferenceMemory (checkCudaInferenceMemory) for one
    //    two-slot hub per self-play item, and for arenaWaveNetworks(cfg)
    //    one-slot hubs per arena item; with pipeline = on, self-play's hubs
    //    together with the arena's, and together with the validation loss's
    //    runner (the trainer's own hubs included when a list is empty and
    //    the run's backend is that GPU's);
    //  - remote machines: every alias must be in the hosts file (else
    //    ConfigError); `selfplay --version` there must report this binary's
    //    build ID (else ConfigError naming the alias and both IDs), and
    //    `selfplay --fingerprint --backend B` must succeed for each of its
    //    engines (a backend it cannot run: ConfigError). A machine that
    //    cannot be reached at all is a ConfigError with selfplay_fallback =
    //    stop, and a warning with local. Messages name the key (selfplay_engines
    //    or arena_engines) that lists the machine;
    //  - one line per engine, its fingerprint and build:
    //      engine mini1/metal: Apple M4; macOS 26.1 (25B78); Apple M4, ... [09e008b]
    //    and a note for an engine whose fingerprint differs from either
    //    manifest's last row for it (its games' last bits change from here).
    void preflight();

    // Generation g's `games` self-play games from `net` (the checkpoint at
    // networkPath), merged in index order. cfg.selfplayEngines must not be
    // empty. With selfplay_allocation = dynamic, see playDynamic; otherwise
    // (static) the following. Local slices run in this process, each on its own thread; each
    // remote slice on a thread that uploads the network (unless that
    // machine has it) and the job, runs selfplay there, downloads the
    // result and verifies it (readSliceResult). Work files go to
    // runDir/selfplay-work/gen_NNNN and workdir/<run-id>/ on the machine,
    // and are removed after the merge (the network stays until a later
    // phase no longer needs it). Throws the first failure of any slice, by
    // list order, after every slice has stopped.
    std::vector<GameRecord> play(int g, const std::string& networkPath, const Network& net,
                                 const SelfPlayConfig& sp, int games);
    // Stops every phase in flight (play, playArena) as a failed slice does:
    // they throw SliceCancelled once their slices have stopped; a phase that
    // starts while the flag is set throws at once. resetCancel() clears it.
    // For a pipelined trainer whose other half failed.
    void cancel() { cancel_ = true; }
    void resetCancel() { cancel_ = false; }

    // The last play()'s slices, in list order. With selfplay_allocation =
    // dynamic, one report per engine item that had a share (list order),
    // then the fallback engine's if it played.
    const std::vector<SliceReport>& reports() const { return reports_; }
    // With selfplay_allocation = dynamic, the engine (its name) that played
    // each game of the last play(); empty with static.
    const std::vector<std::string>& assignment() const { return assignment_; }

    // Starts generation g's arena: its waves are numbered from 1 and its
    // reports start empty.
    void beginArena(int g);
    // One wave of the arena begun last (cfg.arenaEngines must not be empty):
    // assignGames(arena_engines, the wave's games) over its games numbered
    // match-major (waveSlice), every slice at once as play()'s are, local
    // ones with playArenaGames, remote ones as arena jobs (the wave's
    // networks are saved from memory, each slice's uploaded, readArenaResult
    // verifies the answer). Work files go to runDir/arena-work/gen_NNNN_wW.
    // Returns each match's result (matchResult of its games in index
    // order), which is exactly what playMatches gives when every engine
    // computes the same bits. Failures as play()'s; the fallback engine is
    // the first local/... item of arena_engines, else local/<backend>.
    // With arena_allocation = dynamic the wave is one dynamic phase, as
    // playDynamic's generation is: the same engines on one queue of its
    // games, each remote a selfplay --stream session of an arena job holding
    // the whole wave and every network of it; notes read "generation g arena
    // wave w", an engine retires for the wave (and is readmitted as in
    // playDynamic), the reports are dynamic, and writeArenaGamesManifest
    // records who played each game. With tail_takeover = true, each engine
    // of arena_tail_engines joins the wave once it has no unstarted game
    // left and the self-play phase beside it (if any) has none either: it
    // takes over games (and takes requeued ones) as any engine of the wave,
    // retires for the wave when its sessions fail (never readmitted), and
    // its report's note starts with "tail engine".
    std::vector<MatchResult> playArena(const std::vector<ArenaMatchSpec>& wave, const ArenaConfig& cfg);
    // The slices of every wave since beginArena, wave by wave, in list order.
    const std::vector<SliceReport>& arenaReports() const { return arenaReports_; }
    // The last wave's games, by wave index, as merged.
    const std::vector<ArenaGameResult>& arenaGames() const { return arenaGames_; }

    void setLog(std::ostream* log) { log_ = log; }

private:
    // What a remote attempt at a slice needs, whatever its kind: its file
    // base name (base + "_a<attempt>.job"), the job file's bytes, the local
    // files of the networks it names (each uploaded as net_<hash>.azn), and
    // how to read and keep a downloaded result (it fills the report's
    // fingerprint, build and stats, and throws SliceError if the result does
    // not verify).
    struct RemoteWork {
        std::string base, jobBytes;
        std::vector<std::pair<std::string, uint64_t>> networks;   // local path, fileHash
        std::function<void(const std::string& localResult, SliceReport& report)> accept;
    };
    // One slice of a phase (self-play, or an arena wave): its engine, its
    // games, the remote work when the engine is remote, and how to play it
    // here (a local engine, or the fallback), keeping the results.
    struct PhaseSlice {
        EngineSpec engine;
        Slice slice;
        RemoteWork remote;
        std::function<void(const EngineRun& run, SliceStats* stats)> playLocal;
    };
    std::unique_ptr<Transport> transportFor(const MachineSettings& m, const std::string& log) const;
    std::string remoteDir(const MachineSettings& m) const;
    // The key that lists a remote machine, for messages.
    std::string keyFor(const std::string& alias) const;
    void unreachable(const std::string& alias, const std::string& why);
    // What checkMachine found: ok, or why not. A machine that answered has
    // its build (another build than buildId(): why is "<alias> runs build
    // <id>"); refused: it runs this build but refused an engine's backend
    // (why is "<engine>: <alias> cannot run backend B (<its message>)").
    // Anything else means the machine did not answer as it should.
    struct MachineCheck {
        bool ok = false;
        std::string why, build, fingerprint;
        bool refused = false;
    };
    // The remote part of preflight, for one machine: `selfplay --version`
    // there must report buildId(), then `selfplay --fingerprint --backend B`
    // must succeed for e's backend. It never throws ConfigError; the build
    // and the fingerprint (MachineCheck::fingerprint: the last engine's) go
    // to remoteBuilds_ and fingerprints_ under fingerprintsMutex_.
    // Preflight checks a machine's engines in one go (one --version, then
    // each engine's fingerprint, the first failure ending it), and a
    // readmission probe (DynamicPhase) one engine, its commands cancelled
    // once `cancel` is set.
    MachineCheck checkMachine(const std::string& alias, const EngineSpec& e);
    MachineCheck checkMachine(const std::string& alias, const std::vector<EngineSpec>& engines,
                              const std::atomic<bool>* cancel);
    // The two kinds of phase, which may run at once (pipeline = on).
    enum PhaseKind { kSelfPlayPhase = 0, kArenaPhase = 1 };
    // Runs a phase's slices at once, one thread each, and returns their
    // reports in list order. `list` is the engine list they come from (its
    // first local item is the fallback engine); workDir must exist when a
    // slice is remote; `what` names the games in notes ("games", "arena wave
    // 1 games"). `failed` is set when an attempt failed (the phase keeps its
    // logs). Throws the first failure by list order after every slice
    // stopped; SliceCancelled when cancel() was called.
    std::vector<SliceReport> runSlices(int g, PhaseKind kind, std::vector<PhaseSlice>& slices,
                                       const std::vector<EngineSpec>& list, const std::string& workDir,
                                       const std::string& what, std::atomic<bool>& failed);
    // A machine ready for a phase's work: at the first contact, what an
    // earlier coordinator of this run left in its directory goes; then each
    // network not there yet is uploaded, and those no phase needs any more
    // (MachineState::keep of either kind) are removed. Returns the networks'
    // remote paths.
    std::vector<std::string> prepareMachine(const std::string& alias, Transport& t,
                                            const std::vector<std::pair<std::string, uint64_t>>& networks);
    // One attempt at a remote slice, start to verified result; fills
    // report. Throws SliceError on a failure, after removing the attempt's
    // files and process, and SliceCancelled once `stop` is set.
    void attemptRemote(int attempt, const EngineSpec& e, const RemoteWork& work,
                       const std::string& workDir, const std::atomic<bool>& stop, SliceReport& report);
    // A remote slice with the failure policy: two attempts, then with
    // selfplay_fallback = local the fallback engine plays it (report.engine,
    // fingerprint and note say so, and a note goes to the log), with stop a
    // SliceError.
    void playRemote(int g, PhaseKind kind, PhaseSlice& slice, const std::string& fallback,
                    const std::string& workDir,
                    const std::atomic<bool>& stop, const std::string& what, SliceReport& report,
                    std::atomic<bool>& failed);
    // A remote machine's state for a phase about to start: made at the first
    // phase that meets the machine, its `down` cleared (tried afresh every
    // phase) and the networks this kind of phase needs there recorded.
    void startPhaseOn(const std::string& alias, PhaseKind kind, const std::set<std::string>& networks);
    // A machine's networks that a selfplay refused (damaged there): no
    // longer counted as uploaded, so the next phase that needs them uploads
    // them again; removed when the coordinator goes.
    void forgetNetworks(const std::string& alias, const std::vector<std::string>& remoteNets);
    // The engine's fingerprint, measured here once for a local engine.
    std::string fingerprintOf(const EngineSpec& e);
    Config cfg_;
    std::string runDir_, runId_;
    HostsFile hosts_;
    std::ostream* log_;
    std::mutex fingerprintsMutex_;
    std::map<std::string, std::string> fingerprints_;   // engine name -> fingerprint (under its mutex)
    std::map<std::string, std::string> remoteBuilds_;   // alias -> its full build ID (under the same mutex)
    std::set<std::string> unreachable_;                 // aliases preflight could not reach
    // What the coordinator knows of a remote machine. An entry is made by
    // the first phase that meets the machine (startPhaseOn) and lives as long
    // as the coordinator; the map is read and extended under machinesMutex_
    // (a self-play and an arena phase may run at once), and each entry's
    // fields are touched only under its own mutex.
    struct MachineState {
        std::mutex mutex;              // its uploads and cleanup, one slice at a time
        bool contacted = false;        // stale files of an earlier coordinator cleared
        std::set<std::string> uploaded;   // network paths uploaded there
        std::set<std::string> keep[2];    // those each kind's current phase needs (PhaseKind)
        std::set<std::string> forgotten;  // refused there (forgetNetworks), removed at the end
        bool suspect = false;          // unreachable at preflight or in an earlier phase
        // Found unreachable in the current phase of each kind (PhaseKind):
        // that phase's later slices fall back. Per kind, so a phase starting
        // does not clear what the other, still running, found.
        bool down[2] = {false, false};
    };
    MachineState& machine(const std::string& alias);   // must exist (startPhaseOn made it)
    std::mutex machinesMutex_;
    std::map<std::string, std::unique_ptr<MachineState>> machines_;   // by alias
    std::mutex logMutex_;                               // slices' notes, from their threads
    // Readmission probes (DynamicPhase) left running when their phase
    // ended, each cancelled, with the flag it sets once done: those done are
    // joined when another is left, the rest by the destructor.
    std::mutex probesMutex_;
    std::vector<std::pair<std::thread, std::shared_ptr<const std::atomic<bool>>>> probes_;
    std::atomic<bool> cancel_{false};                   // cancel(): every phase stops
    std::vector<SliceReport> reports_;
    std::vector<std::string> assignment_;
    // selfplay_allocation = dynamic: the generation's games in one GameQueue
    // (azgo/game_queue.hpp). Each engine item with a share keeps
    // dynamicWorkers() games in flight: a local engine as a pool of workers
    // (playSelfPlayQueue), a remote one as one selfplay --stream session
    // (azgo/selfplay_stream.hpp) fed with games as its games come back, each
    // verified. A failed session's games in flight go back to the queue; it
    // is retried once, then (selfplay_fallback = local) the engine retires
    // for the generation, or (stop) the generation throws. When every
    // listed engine has retired, the fallback engine joins (and stays).
    // An engine retired because its machine was found unreachable (or not
    // tried, its machine down at the start), or because its last failed
    // session lost its connection (ssh exited with 255 and printed its own
    // message that the connection failed), waits: every readmit_seconds
    // (0: never) its machine is probed, and once it answers with this build
    // (checkMachine) the engine is readmitted (GameQueue::readmit) and gets
    // two sessions again, the next attempt numbers; an engine retired while
    // its machine answers, for any other failure, stays retired. Records are merged by index;
    // reports and assignment() say who played what.
    // With tail_takeover = true (never in a forced assignment), an engine
    // with a free slot and no unstarted game left may take over a game
    // another engine is playing (GameQueue::takeOver, at its pace on pace_):
    // it replays the game from the start, the holder's copy is dropped, and
    // the taker's record is the one kept. A note goes to the log for each
    // takeover and probe, and one for the tail's length; the reports' notes
    // add "took over N; gave up M".
    std::vector<GameRecord> playDynamic(int g, const std::string& networkPath, const Network& net,
                                        const SelfPlayConfig& sp, int games);
    struct DynamicPhase;   // its state and machinery, any kind of phase, in coordinator.cpp
    // tail_takeover: each engine's pace (azgo/pace_board.hpp), one board for
    // the self-play and arena phases that may run at once, each phase under
    // an id of its own.
    PaceBoard pace_;
    std::atomic<int> phaseIds_{0};
    // The running self-play phase's unstarted games (playDynamic's queue,
    // updated under its mutex after each take or requeue), or -1 when none
    // runs: an arena wave's tail engines (arena_tail_engines) join only
    // while it is at most 0, so they never take the bulk of self-play's
    // machines.
    std::atomic<int> selfplayUnstarted_{-1};
    int arenaGeneration_ = 0, arenaWave_ = 0;
    std::vector<SliceReport> arenaReports_;
    std::vector<ArenaGameResult> arenaGames_;
};

// The most networks an arena wave can hold, so the most hubs it runs at once
// on a GPU engine (bots need none): the calibrations when a run starts
// (generation 0 and every reference network), or a round (the new network,
// g-1, the strongest reference, arena_opponents more and, with gating, the
// best network); with arena_ladder = off, 2 (the new network and the best).
int arenaWaveNetworks(const Config& cfg);

// How a run is named on remotes: its directory's name (characters outside
// [A-Za-z0-9_.-] become '_'), '-', and the 16 hex digits of the FNV-1a hash
// of its absolute path, so two runs of one name never share files.
std::string runIdOf(const std::string& runDir);

// Whether `text` (what a stream's log gained during one session) holds a
// message of ssh's own client that its connection failed, at a line's
// start: "Read from remote host ", "client_loop: ", "Timeout, server ", or
// "Connection to ... closed by remote host". ssh exits with 255 both when
// its connection fails and when the remote program dies of a signal; only
// the first writes such a line, so this tells them apart.
bool sshConnectionLostIn(const std::string& text);

// Test hooks; a run's configuration can never reach them.
namespace distributed_probe {
// The next `times` attempts at the engine's remote slices fail: Exit as a
// failed run (ssh's exit 255), Timeout as a run that hangs past the
// machine's timeout, Corrupt as a result damaged after the download.
enum class Fail { Exit, Timeout, Corrupt };
void failSlice(const std::string& engine, int times, Fail mode);
// Preflight sees this as every remote's build ID ("" = the real one).
void setRemoteBuildId(const std::string& id);
// The engine's remote slices wait this long before running selfplay (with
// dynamic allocation: its streams before they start, a local engine before
// it takes its first game).
void delaySlice(const std::string& engine, double seconds);
// Machines without ssh run slices with InProcessTransport, not as processes.
void useInProcessTransport(bool on);
// Dynamic allocation: the engine's next `times` sessions fail (the
// coordinator stops them) once they have returned `afterGames` games. With
// connectionLost, each such failure is a lost connection, as if ssh had
// exited with 255 after its own message that the connection failed; without it, a failure of the engine itself. A call for
// an engine that still has hooked sessions left adds its sessions after
// them.
void failSession(const std::string& engine, int times, int afterGames, bool connectionLost = false);
// Dynamic allocation: generation g's games are played as the list says
// (engine names, one per game; a name stands for the first engine item of
// that name), to replay a recorded assignment.
void forceAssignment(int g, const std::vector<std::string>& engineOfGame);
// Dynamic allocation: how long a session may take to end after `end`
// (120 s outside tests).
void endTimeout(double seconds);
// Dynamic allocation: the spacing of readmission probes, in place of the
// config's readmit_seconds (which still turns readmission off with 0).
void readmitSeconds(double seconds);
// Dynamic allocation: each readmission probe of the engine's machine (its
// reachability, while the engine waits to be readmitted) takes this long.
void slowProbe(const std::string& engine, double seconds);
// Dynamic allocation: each network evaluation of the engine is slowed by
// this many seconds per position (EngineRun::evaluationDelay): a local
// engine's workers (a name stands for the first engine item of that name),
// and a remote engine's stream when it runs in process
// (useInProcessTransport). 0: not slowed.
void slowEngine(const std::string& engine, double secondsPerEvaluation);
// Tail takeover: arena waves see this many unstarted self-play games, in
// place of the coordinator's own count, until reset().
void selfplayUnstarted(int games);
void reset();
} // namespace distributed_probe

// runDir/selfplay-engines.csv
std::string manifestPath(const std::string& runDir);

// Rewrites the manifest atomically: its rows of generations before g, then
// one row per report for generation g:
//   generation,first,count,planned,engine,fingerprint,build,seconds,positions,evaluations,note
// The fingerprint is always quoted (a metal one holds commas); a note is
// quoted when it holds a comma or a quote. Rows of g and later are dropped
// first, so a redone generation leaves one set of rows. seconds is, like
// log.csv's timings, not part of a run's byte-identity. With tail takeover,
// positions counts the engine's kept games only; a local engine's
// evaluations include its dropped copies' (they come from its evaluators),
// a remote engine's do not (they come with each kept record).
void writeManifest(const std::string& runDir, int g, const std::vector<SliceReport>& reports);

// runDir/selfplay-games.csv: which engine played each game, written with
// selfplay_allocation = dynamic.
std::string gamesManifestPath(const std::string& runDir);

// Rewrites it atomically: its rows of generations before g, then one row
// per game of generation g, in index order:
//   generation,game,engine
void writeGamesManifest(const std::string& runDir, int g, const std::vector<std::string>& assignment);

// Drops its rows of generations g and later, as pruneManifest.
void pruneGamesManifest(const std::string& runDir, int g);

// Drops the manifest's rows of generations g and later, if it has any (a
// crash between the manifest and state.bin leaves rows of an uncommitted
// generation). No manifest: nothing. A resume calls it with
// g = the committed generation + 1, with engines on or off.
void pruneManifest(const std::string& runDir, int g);

// runDir/arena-engines.csv
std::string arenaManifestPath(const std::string& runDir);

// Rewrites the arena manifest atomically, as writeManifest the self-play
// one: its rows of generations before g, then one row per report:
//   generation,wave,first,count,planned,engine,fingerprint,build,seconds,positions,evaluations,note
// first and count are wave indices (a wave's games numbered match-major);
// a dynamic wave's rows leave first empty, as writeManifest's do.
void writeArenaManifest(const std::string& runDir, int g, const std::vector<SliceReport>& reports);

// Drops the arena manifest's rows of generations g and later, as pruneManifest.
void pruneArenaManifest(const std::string& runDir, int g);

// runDir/arena-games.csv: which engine played each game of a wave, written
// with arena_allocation = dynamic.
std::string arenaGamesManifestPath(const std::string& runDir);

// Rewrites it atomically: its rows before generation g's wave `wave`, then
// one row per game of that wave, in index order:
//   generation,wave,game,engine
// A wave written again replaces its rows (and any of later waves).
void writeArenaGamesManifest(const std::string& runDir, int g, int wave,
                             const std::vector<std::string>& engineOfGame);

// Drops its rows of generations g and later, as pruneManifest.
void pruneArenaGamesManifest(const std::string& runDir, int g);

// "selfplay engines: local/metal 52 1512s 3.5k ev/s | local/blas 12 1490s 0.9k": each
// slice's engine, games, wall time and network evaluations per second, after
// `label` ("arena engines" for an arena wave's slices).
std::string enginesLine(const std::vector<SliceReport>& reports,
                        const std::string& label = "selfplay engines");

} // namespace azgo

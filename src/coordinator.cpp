#include "azgo/coordinator.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <poll.h>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unistd.h>
#include <utility>
#include "azgo/arena_slice.hpp"
#include "azgo/backend.hpp"
#include "azgo/build_info.hpp"
#include "azgo/checkpoint.hpp"
#include "azgo/coreml.hpp"
#include "azgo/cuda.hpp"
#include "azgo/cuda16.hpp"
#include "azgo/game_queue.hpp"
#include "azgo/game.hpp"
#include "azgo/inference_hub.hpp"
#include "azgo/metal.hpp"
#include "azgo/parallel.hpp"
#include "azgo/run_state.hpp"
#include "azgo/selfplay_stream.hpp"
#include "azgo/serialize.hpp"

namespace azgo {

namespace {

const char* const kManifestHeader =
    "generation,first,count,planned,engine,fingerprint,build,seconds,positions,evaluations,note\n";
const char* const kGamesManifestHeader = "generation,game,engine\n";
const char* const kArenaManifestHeader =
    "generation,wave,first,count,planned,engine,fingerprint,build,seconds,positions,evaluations,note\n";
const char* const kArenaGamesManifestHeader = "generation,wave,game,engine\n";

// A CSV field: quoted (with quotes doubled) when `always` or when it holds
// a comma, a quote or a line break.
std::string csvField(const std::string& v, bool always = false) {
    if (!always && v.find_first_of(",\"\n\r") == std::string::npos) return v;
    std::string out = "\"";
    for (char c : v) out += c == '"' ? std::string("\"\"") : std::string(1, c);
    return out + "\"";
}


constexpr double kCleanupTimeout = 10;    // cleanup after a cancel or a failure
constexpr double kTransferTimeout = 900;  // one scp of a network or a result

// [A-Za-z0-9_./~@:+-], not starting with '-': safe as one word of a remote
// shell command and never taken for an option.
bool safeWord(const std::string& w) {
    if (w.empty() || w[0] == '-') return false;
    for (char c : w)
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
              c == '_' || c == '.' || c == '/' || c == '~' || c == '@' || c == ':' || c == '+' ||
              c == '-'))
            return false;
    return true;
}

// The same, but an option such as --job may start with '-'.
bool safeArg(const std::string& w) { return !w.empty() && safeWord(w[0] == '-' ? "x" + w : w); }

void requireSafe(bool ok, const std::string& what, const std::string& value) {
    if (!ok) throw std::logic_error("unsafe " + what + " for a remote command: '" + value + "'");
}

std::vector<std::string> sshBase(const MachineSettings& m) {
    requireSafe(safeWord(m.ssh), "ssh target", m.ssh);
    return {"ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=4", m.ssh};
}

// ssh <target> 'exec <words...>', every word checked.
std::vector<std::string> sshCommand(const MachineSettings& m,
                                    const std::vector<std::string>& words) {
    std::vector<std::string> argv = sshBase(m);
    std::string command = "exec";
    for (const std::string& w : words) {
        requireSafe(safeArg(w), "word", w);
        command += " " + w;
    }
    argv.push_back(command);
    return argv;
}

std::string parentOf(const std::string& path) {
    const size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? "." : path.substr(0, slash);
}

// The last line a failed child wrote to its log, for the error message.
std::string lastLine(const std::string& log) {
    std::ifstream in(log, std::ios::binary);
    std::string line, last;
    while (std::getline(in, line))
        if (!line.empty()) last = line;
    return last;
}

// How long a log is now (0 if it does not exist yet).
std::uintmax_t logSize(const std::string& log) {
    std::error_code ec;
    const std::uintmax_t size = std::filesystem::file_size(log, ec);
    return ec ? 0 : size;
}

// What a log gained since it was `offset` bytes long (nothing, should it
// be shorter now: it was replaced, and none of it is this session's).
std::string logSince(const std::string& log, std::uintmax_t offset) {
    if (offset > logSize(log)) return "";
    std::ifstream in(log, std::ios::binary);
    in.seekg(static_cast<std::streamoff>(offset));
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

// What happened to a process, without paths or hosts: what a fallback's
// note in the manifest may say (the details stay in the slice's log).
std::string brief(const ProcessResult& r) {
    if (r.timedOut) return "timed out";
    if (r.cancelled) return "cancelled";
    if (!r.error.empty()) return "could not run";
    if (r.signal != 0) return "killed by signal " + std::to_string(r.signal);
    return "exit " + std::to_string(r.exitCode);
}

// A remote path's last part, for messages: a work directory can hold a
// user's home path.
std::string fileName(const std::string& path) {
    const size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

std::string describe(const ProcessResult& r) {
    if (!r.error.empty()) return r.error;
    if (r.timedOut) return "timed out";
    if (r.signal != 0) return "killed by signal " + std::to_string(r.signal);
    return "exit " + std::to_string(r.exitCode);
}

// A temporary name beside `path` for an upload in progress, unique to
// this upload: concurrent uploads never share one, even of the same file.
std::string partName(const std::string& path) {
    static std::atomic<unsigned long> counter{0};
    return path + ".part-" + std::to_string(getpid()) + "-" + std::to_string(++counter);
}

// "~/x" on this machine.
std::string expandHome(const std::string& path) {
    if (path.rfind("~/", 0) != 0) return path;
    const char* home = std::getenv("HOME");
    return (home ? std::string(home) : std::string()) + path.substr(1);
}


constexpr double kPreflightTimeout = 120;   // --version and --fingerprint on a machine

// The full build ID a `selfplay --version` wrote ("build <id>"), or "".
std::string buildLine(const std::string& log) {
    std::ifstream in(log, std::ios::binary);
    for (std::string line; std::getline(in, line);)
        if (line.rfind("build ", 0) == 0) return line.substr(6);
    return "";
}

// "09e008b" or "09e008b+1a2b3c4d" of a full build ID.
std::string shortOf(const std::string& id) {
    if (id.size() < 40) return id;
    return id.substr(0, 7) + id.substr(40);
}

// The engine a failed remote slice falls back to: the first local engine
// of its list, or the run's own backend.
std::string fallbackEngine(const std::vector<EngineSpec>& list, const std::string& backend) {
    for (const EngineSpec& e : list)
        if (e.machine == "local") return e.name();
    return "local/" + backend;
}

// A CSV row's fields; quoted fields may hold commas and doubled quotes.
std::vector<std::string> csvFields(const std::string& row) {
    std::vector<std::string> fields(1);
    bool quoted = false;
    for (size_t i = 0; i < row.size(); ++i) {
        const char c = row[i];
        if (quoted && c == '"' && i + 1 < row.size() && row[i + 1] == '"') {
            fields.back() += '"';
            ++i;
        } else if (c == '"') {
            quoted = !quoted;
        } else if (c == ',' && !quoted) {
            fields.emplace_back();
        } else {
            fields.back() += c;
        }
    }
    return fields;
}

// Each engine's fingerprint in a manifest's last row where it played: the
// self-play manifest's (11 fields, count, engine and fingerprint at 2, 4
// and 5) or the arena's (12 fields, at 3, 5 and 6). A row of no games (an
// engine not tried, or retired before its hello) has no fingerprint and is
// skipped.
std::map<std::string, std::string> lastFingerprints(const std::string& path, size_t fields,
                                                    size_t engine) {
    std::map<std::string, std::string> out;
    std::ifstream in(path, std::ios::binary);
    std::string line;
    std::getline(in, line);   // the header
    while (std::getline(in, line)) {
        const std::vector<std::string> f = csvFields(line);
        if (f.size() != fields || f[engine + 1].empty() || f[engine - 2] == "0") continue;
        out[f[engine]] = f[engine + 1];
    }
    return out;
}

// A network's file name in a remote work directory: by its hash, so a
// machine that has the bytes already is not sent them again.
std::string netFileName(uint64_t hash) {
    char name[48];
    std::snprintf(name, sizeof name, "net_%016llx.azn", static_cast<unsigned long long>(hash));
    return name;
}

// A phase's local work directory once its slices are merged: gone, or with
// failed attempts the logs they left (empty logs go).
void finishWorkDir(const std::string& workDir, bool failed) {
    std::error_code ec;
    if (!failed) {
        std::filesystem::remove_all(workDir, ec);
        return;
    }
    for (const auto& entry : std::filesystem::directory_iterator(workDir, ec))
        if (entry.is_regular_file() && entry.file_size() == 0) std::filesystem::remove(entry.path(), ec);
    if (std::filesystem::is_empty(workDir, ec)) std::filesystem::remove(workDir, ec);
}

// ---- probes (tests only) ----
std::mutex gProbeMutex;
std::string gRemoteBuild;
std::map<std::string, double> gDelays;
bool gInProcess = false;
struct ProbeFail {
    int times = 0;
    distributed_probe::Fail mode = distributed_probe::Fail::Exit;
};
std::map<std::string, ProbeFail> gFailures;
struct ProbeSession {
    int afterGames = 0;
    bool connectionLost = false;
};
std::map<std::string, std::deque<ProbeSession>> gSessionFailures;   // each engine's hooked sessions, in order
std::map<int, std::vector<std::string>> gForced;   // generation -> engine of each game
constexpr double kEndTimeout = 120;   // a session's longest wait after `end`
double gEndTimeout = kEndTimeout;
double gReadmitSeconds = -1;              // < 0: the config's readmit_seconds
std::map<std::string, double> gSlowProbes;
std::map<std::string, double> gSlowEngines;   // engine -> seconds per evaluation
bool gSelfplayUnstartedSet = false;
int gSelfplayUnstarted = -1;

enum class ProbeFailure { None, Exit, Timeout, Corrupt };

// Takes one of the engine's injected failures, if any are left.
ProbeFailure probeFailure(const std::string& engine) {
    std::lock_guard<std::mutex> lock(gProbeMutex);
    auto it = gFailures.find(engine);
    if (it == gFailures.end() || it->second.times <= 0) return ProbeFailure::None;
    --it->second.times;
    switch (it->second.mode) {
    case distributed_probe::Fail::Exit: return ProbeFailure::Exit;
    case distributed_probe::Fail::Timeout: return ProbeFailure::Timeout;
    case distributed_probe::Fail::Corrupt: return ProbeFailure::Corrupt;
    }
    return ProbeFailure::None;
}

std::string probeRemoteBuild() {
    std::lock_guard<std::mutex> lock(gProbeMutex);
    return gRemoteBuild;
}
double probeDelay(const std::string& engine) {
    std::lock_guard<std::mutex> lock(gProbeMutex);
    auto it = gDelays.find(engine);
    return it == gDelays.end() ? 0.0 : it->second;
}
bool probeInProcess() {
    std::lock_guard<std::mutex> lock(gProbeMutex);
    return gInProcess;
}
// Whether this session of the engine is to fail once it has returned
// afterGames games (each session asks once, when it starts: -1 = no), and
// whether as a lost connection.
ProbeSession probeSessionFailure(const std::string& engine) {
    std::lock_guard<std::mutex> lock(gProbeMutex);
    auto it = gSessionFailures.find(engine);
    if (it == gSessionFailures.end() || it->second.empty()) return {-1, false};
    const ProbeSession next = it->second.front();
    it->second.pop_front();
    return next;
}
double probeEndTimeout() {
    std::lock_guard<std::mutex> lock(gProbeMutex);
    return gEndTimeout;
}
// The spacing of readmission probes when readmission is on (readmit_seconds > 0).
double probeReadmitSeconds(double configured) {
    std::lock_guard<std::mutex> lock(gProbeMutex);
    return gReadmitSeconds >= 0 ? gReadmitSeconds : configured;
}
double probeSlowProbe(const std::string& engine) {
    std::lock_guard<std::mutex> lock(gProbeMutex);
    auto it = gSlowProbes.find(engine);
    return it == gSlowProbes.end() ? 0.0 : it->second;
}
double probeSlowEngine(const std::string& engine) {
    std::lock_guard<std::mutex> lock(gProbeMutex);
    auto it = gSlowEngines.find(engine);
    return it == gSlowEngines.end() ? 0.0 : it->second;
}
std::vector<std::string> probeForced(int g) {
    std::lock_guard<std::mutex> lock(gProbeMutex);
    auto it = gForced.find(g);
    return it == gForced.end() ? std::vector<std::string>() : it->second;
}
// The self-play phase's unstarted games as arena waves see them: `real`,
// unless the test hook holds another count.
int probeSelfplayUnstarted(int real) {
    std::lock_guard<std::mutex> lock(gProbeMutex);
    return gSelfplayUnstartedSet ? gSelfplayUnstarted : real;
}

} // namespace

Coordinator::Coordinator(const Config& cfg, const std::string& runDir, HostsFile hosts,
                         std::ostream* log)
    : cfg_(cfg), runDir_(runDir), runId_(runIdOf(runDir)), hosts_(std::move(hosts)), log_(log) {
    if (cfg_.selfplayEngines.empty() && cfg_.arenaEngines.empty())
        throw std::logic_error("Coordinator: selfplay_engines and arena_engines are empty (the default path)");
}

Coordinator::~Coordinator() {
    {
        std::lock_guard<std::mutex> lock(probesMutex_);
        for (auto& probe : probes_)
            if (probe.first.joinable()) probe.first.join();
    }
    for (const auto& [alias, state] : machines_) {
        std::set<std::string> files = state->uploaded;
        files.insert(state->forgotten.begin(), state->forgotten.end());
        if (files.empty()) continue;
        try {
            const MachineSettings m = hosts_.settings(alias);
            const std::unique_ptr<Transport> t = transportFor(m, "");
            t->setCommandTimeout(kCleanupTimeout);
            t->remove(std::vector<std::string>(files.begin(), files.end()));
            t->removeDirIfEmpty(remoteDir(m));   // the run's directory, now empty
        } catch (const std::exception&) {
        }
    }
}

std::unique_ptr<Transport> Coordinator::transportFor(const MachineSettings& m,
                                                     const std::string& log) const {
    if (m.ssh.empty() && probeInProcess()) return std::make_unique<InProcessTransport>(m);
    return makeTransport(m, log);
}

Coordinator::MachineState& Coordinator::machine(const std::string& alias) {
    // The entry itself never moves (a unique_ptr), so the reference stays
    // good after the lock; the map may be extended by another phase.
    std::lock_guard<std::mutex> lock(machinesMutex_);
    return *machines_.at(alias);
}

void Coordinator::startPhaseOn(const std::string& alias, PhaseKind kind, const std::set<std::string>& networks) {
    MachineState* state;
    {
        std::lock_guard<std::mutex> lock(machinesMutex_);
        std::unique_ptr<MachineState>& entry = machines_[alias];
        if (!entry) {
            entry = std::make_unique<MachineState>();
            entry->suspect = unreachable_.count(alias) > 0;
        }
        state = entry.get();
    }
    std::lock_guard<std::mutex> lock(state->mutex);
    state->down[kind] = false;   // tried afresh every phase of this kind
    state->keep[kind] = networks;
}

void Coordinator::forgetNetworks(const std::string& alias, const std::vector<std::string>& remoteNets) {
    MachineState& state = machine(alias);
    std::lock_guard<std::mutex> lock(state.mutex);
    for (const std::string& net : remoteNets) {
        state.uploaded.erase(net);
        state.forgotten.insert(net);
    }
}

std::string Coordinator::fingerprintOf(const EngineSpec& e) {
    std::lock_guard<std::mutex> lock(fingerprintsMutex_);
    auto it = fingerprints_.find(e.name());
    if (it == fingerprints_.end()) it = fingerprints_.emplace(e.name(), engineFingerprint(e.backend)).first;
    return it->second;
}

std::string Coordinator::remoteDir(const MachineSettings& m) const {
    return m.workdir + "/" + runId_;
}

std::string Coordinator::keyFor(const std::string& alias) const {
    for (const EngineSpec& e : cfg_.selfplayEngines)
        if (e.machine == alias) return "selfplay_engines";
    for (const EngineSpec& e : cfg_.arenaEngines)
        if (e.machine == alias) return "arena_engines";
    for (const EngineSpec& e : cfg_.arenaTailEngines)
        if (e.machine == alias) return "arena_tail_engines";
    return "arena_engines";
}

void Coordinator::unreachable(const std::string& alias, const std::string& why) {
    // A machine only of arena_tail_engines only helps: its tail engines
    // sit out (they retire as they would after failed sessions).
    const bool tailOnly = keyFor(alias) == "arena_tail_engines";
    if (cfg_.selfplayFallback == "stop" && !tailOnly)
        throw ConfigError(keyFor(alias) + ": " + alias + " is unreachable (" + why +
                          "); with selfplay_fallback = stop the run cannot start");
    unreachable_.insert(alias);
    if (log_ && tailOnly) {
        *log_ << "warning: " << alias << " unreachable (" << why << "); its tail engines sit out\n";
    } else if (log_) {
        *log_ << "warning: " << alias << " unreachable (" << why << "); its slices fall back to ";
        // The engine of each list that lists the machine.
        std::string engines;
        for (const std::vector<EngineSpec>* list : {&cfg_.selfplayEngines, &cfg_.arenaEngines}) {
            bool listed = false;
            for (const EngineSpec& e : *list) listed = listed || e.machine == alias;
            const std::string fallback = fallbackEngine(*list, cfg_.backend);
            if (listed && engines.find(fallback) == std::string::npos)
                engines += (engines.empty() ? "" : " and ") + fallback;
        }
        *log_ << engines << "\n";
    }
}

void Coordinator::preflight() {
    // The arena's engines: arena_engines, and arena_tail_engines, which
    // play in the same waves and are checked as they are.
    std::vector<EngineSpec> arenaList = cfg_.arenaEngines;
    arenaList.insert(arenaList.end(), cfg_.arenaTailEngines.begin(), cfg_.arenaTailEngines.end());
    // Every engine of both phases, self-play's first.
    std::vector<EngineSpec> all = cfg_.selfplayEngines;
    all.insert(all.end(), arenaList.begin(), arenaList.end());
    // metal and coreml_gpu on one Mac share its GPU, where Metal's passes
    // starve Core ML's (spec 2026-10-24, "Measured"): say so once per machine.
    if (log_) {
        std::vector<std::string> warned;
        for (const EngineSpec& e : all) {
            if (e.backend != "metal" || std::find(warned.begin(), warned.end(), e.machine) != warned.end()) continue;
            for (const EngineSpec& f : all)
                if (f.machine == e.machine && f.backend == "coreml_gpu") {
                    *log_ << "note: " << e.machine << "/metal and " << e.machine
                          << "/coreml_gpu share one GPU, where Metal's passes starve Core ML's; "
                             "use coreml_gpu in place of metal\n";
                    warned.push_back(e.machine);
                    break;
                }
        }
    }
    // Local engines: the backend runs here, and the GPU hubs fit.
    std::vector<std::string> remotes;   // aliases, in list order
    for (const EngineSpec& e : all) {
        if (e.machine != "local") {
            hosts_.settings(e.machine);   // ConfigError for an alias the hosts file lacks
            if (std::find(remotes.begin(), remotes.end(), e.machine) == remotes.end())
                remotes.push_back(e.machine);
            continue;
        }
        checkBackendAvailable(e.backend);
        if (!fingerprints_.count(e.name())) fingerprints_[e.name()] = engineFingerprint(e.backend);
    }
    // Self-play's engines run at once, each one hub with two slots; an
    // arena wave's engines too, each one one-slot hub per network of the
    // wave. Sequentially the two phases never overlap; with pipeline = on
    // they do, so their hubs are checked together, with the trainer's own
    // (local/<backend>) when a list is empty and that phase runs on it.
    auto hubs = [](const std::vector<EngineSpec>& list, const std::string& backend) {
        int n = 0;
        for (const EngineSpec& e : list) n += e.machine == "local" && e.backend == backend ? 1 : 0;
        return n;
    };
    const int metalHubs = hubs(cfg_.selfplayEngines, "metal"), cudaHubs = hubs(cfg_.selfplayEngines, "cuda");
    const int metalArena = hubs(arenaList, "metal") * arenaWaveNetworks(cfg_);
    const int cudaArena = hubs(arenaList, "cuda") * arenaWaveNetworks(cfg_);
    // cuda16 hubs are checked on their own (a local/cuda beside a
    // local/cuda16 on one GPU is not a case this checks together).
    const int cuda16Hubs = hubs(cfg_.selfplayEngines, "cuda16");
    const int cuda16Arena = hubs(arenaList, "cuda16") * arenaWaveNetworks(cfg_);
    const MachineSettings local = hosts_.settings("local");
    const int batch = local.inferenceBatch > 0 ? local.inferenceBatch : cfg_.inferenceBatch;
    if (batch < cfg_.mctsBatch)
        throw ConfigError("hosts file: local inference_batch (" + std::to_string(batch) +
                          ") is below mcts_batch (" + std::to_string(cfg_.mctsBatch) + ")");
    // What a pipelined run holds at once on this machine's GPU of
    // `backend`: self-play's hubs (the engines', or the trainer's own when
    // selfplay_engines is empty and the run's backend is this one) beside
    // the arena's (likewise), and beside the validation loss's runner, which
    // the trainer runs before the arena on its thread. Each pair must fit.
    auto checkTogether = [&](const std::string& backend, int selfplay, int arena,
                             const std::function<void(const std::vector<GpuHubs>&)>& check) {
        const bool own = cfg_.backend == backend;
        std::vector<GpuHubs> sp, rest[2];
        if (selfplay > 0) sp.push_back({selfplay, kInferenceSlots, batch});
        if (own && cfg_.selfplayEngines.empty()) sp.push_back({1, kInferenceSlots, cfg_.inferenceBatch});
        if (arena > 0) rest[0].push_back({arena, 1, batch});
        if (own && cfg_.arenaEngines.empty()) rest[0].push_back({arenaWaveNetworks(cfg_), 1, cfg_.inferenceBatch});
        if (own && cfg_.validationLoss) rest[1].push_back({1, 1, cfg_.batchSize});
        if (selfplay + arena == 0) return;   // the trainer checks its own hubs (checkBackend)
        for (const std::vector<GpuHubs>& other : rest) {
            std::vector<GpuHubs> groups = sp;
            groups.insert(groups.end(), other.begin(), other.end());
            if (!groups.empty()) check(groups);
        }
    };
#ifdef AZ_USE_METAL
    if (cfg_.pipeline) {
        checkTogether("metal", metalHubs, metalArena,
                      [&](const std::vector<GpuHubs>& g) { checkMetalInferenceMemory(cfg_.netConfig(), g); });
    } else {
        if (metalHubs > 0) checkMetalInferenceMemory(cfg_.netConfig(), batch, metalHubs, kInferenceSlots);
        if (metalArena > 0) checkMetalInferenceMemory(cfg_.netConfig(), batch, metalArena, 1);
    }
#else
    (void)metalHubs;
    (void)metalArena;
#endif
#ifdef AZ_USE_CUDA
    if (cfg_.pipeline) {
        checkTogether("cuda", cudaHubs, cudaArena,
                      [&](const std::vector<GpuHubs>& g) { checkCudaInferenceMemory(cfg_.netConfig(), g); });
    } else {
        if (cudaHubs > 0) checkCudaInferenceMemory(cfg_.netConfig(), batch, cudaHubs, kInferenceSlots);
        if (cudaArena > 0) checkCudaInferenceMemory(cfg_.netConfig(), batch, cudaArena, 1);
    }
    if (cfg_.pipeline) {
        checkTogether("cuda16", cuda16Hubs, cuda16Arena,
                      [&](const std::vector<GpuHubs>& g) { checkCuda16InferenceMemory(cfg_.netConfig(), g); });
    } else {
        if (cuda16Hubs > 0) checkCuda16InferenceMemory(cfg_.netConfig(), batch, cuda16Hubs, kInferenceSlots);
        if (cuda16Arena > 0) checkCuda16InferenceMemory(cfg_.netConfig(), batch, cuda16Arena, 1);
    }
#else
    (void)cudaHubs;
    (void)cudaArena;
    (void)cuda16Hubs;
    (void)cuda16Arena;
#endif
    // The Core ML engines: each backend's hubs on its own device (the
    // Neural Engine, or the GPU through Core ML). The run's own backend is
    // never one of them, so only the engines' hubs count.
#ifdef AZ_USE_COREML
    for (const char* backend : {"ane", "coreml_gpu"}) {
        const int sp = hubs(cfg_.selfplayEngines, backend), arena = hubs(arenaList, backend) * arenaWaveNetworks(cfg_);
        std::vector<GpuHubs> together;
        if (sp > 0) together.push_back({sp, kInferenceSlots, batch});
        if (arena > 0) together.push_back({arena, 1, batch});
        if (cfg_.pipeline) {
            if (!together.empty()) checkCoreMLInferenceMemory(cfg_.netConfig(), backend, together);
        } else {
            for (const GpuHubs& g : together) checkCoreMLInferenceMemory(cfg_.netConfig(), backend, {g});
        }
    }
#endif
    (void)checkTogether;

    // Remote machines: reachable, this build, and every engine's backend usable.
    if (!remotes.empty() && buildId() == "unknown")
        throw ConfigError("this binary has no build ID (built without git and without "
                          "AZGO_BUILD_ID), so remote engines cannot be checked; rebuild it");
    // Two aliases of one directory on one machine would clean each other's
    // files away (each clears the run's directory at its first contact).
    for (size_t a = 0; a < remotes.size(); ++a)
        for (size_t b = a + 1; b < remotes.size(); ++b) {
            const MachineSettings x = hosts_.settings(remotes[a]), y = hosts_.settings(remotes[b]);
            if (x.ssh == y.ssh && x.workdir == y.workdir)
                throw ConfigError(keyFor(remotes[a]) + ": " + remotes[a] + " and " + remotes[b] +
                                  " are the same machine and work directory in the hosts file; "
                                  "give each alias its own workdir");
        }
    for (const std::string& alias : remotes) {
        // Its engines not measured yet, each once (an engine may be in both lists).
        std::vector<EngineSpec> unmeasured;
        for (const EngineSpec& e : all) {
            if (e.machine != alias || fingerprints_.count(e.name())) continue;
            bool seen = false;
            for (const EngineSpec& u : unmeasured) seen = seen || u.name() == e.name();
            if (!seen) unmeasured.push_back(e);
        }
        const MachineCheck check = checkMachine(alias, unmeasured, nullptr);
        if (check.ok) continue;
        if (check.refused) throw ConfigError(keyFor(alias) + ": " + check.why);
        if (!check.build.empty() && check.build != buildId())
            throw ConfigError(keyFor(alias) + ": " + alias + " runs build " + check.build +
                              " but this coordinator is build " + buildId() +
                              "; bring it to this commit with tools/cluster_sync.sh");
        unreachable(alias, check.why);
    }

    // The engine lines, and a note for an engine whose arithmetic changed
    // since a manifest last recorded it.
    const std::map<std::string, std::string> recorded[2] = {
        lastFingerprints(manifestPath(runDir_), 11, 4),
        lastFingerprints(arenaManifestPath(runDir_), 12, 5)};
    std::vector<std::string> printed;
    for (const EngineSpec& e : all) {
        auto f = fingerprints_.find(e.name());
        if (f == fingerprints_.end()) continue;   // unreachable
        if (std::find(printed.begin(), printed.end(), e.name()) != printed.end()) continue;
        printed.push_back(e.name());
        const std::string build =
            e.machine == "local" ? shortBuildId() : shortOf(remoteBuilds_[e.machine]);
        // The fingerprint without its leading "<backend>; ", which the name says.
        const bool prefixed = f->second.rfind(e.backend + "; ", 0) == 0;
        const std::string shown = prefixed ? f->second.substr(e.backend.size() + 2) : f->second;
        if (log_) *log_ << "engine " << e.name() << ": " << shown << " [" << build << "]\n";
        for (const std::map<std::string, std::string>& manifest : recorded) {
            auto was = manifest.find(e.name());
            if (log_ && was != manifest.end() && was->second != f->second) {
                *log_ << "note: the fingerprint of " << e.name() << " changed from \"" << was->second
                      << "\"; from here on its games differ in the last bits from before\n";
                break;
            }
        }
    }
}

Coordinator::MachineCheck Coordinator::checkMachine(const std::string& alias, const EngineSpec& e) {
    return checkMachine(alias, {e}, nullptr);
}

Coordinator::MachineCheck Coordinator::checkMachine(const std::string& alias, const std::vector<EngineSpec>& engines,
                                                    const std::atomic<bool>* cancel) {
    MachineCheck check;
    const MachineSettings m = hosts_.settings(alias);
    // Outside the run directory: a check writes nothing there. Unique to
    // this check, as two engines of one machine may be checked at once.
    static std::atomic<unsigned long> counter{0};
    const std::string logName = "azgo_preflight_" + std::to_string(getpid()) + "_" + std::to_string(++counter) +
                                "_" + alias + ".log";
    const std::string log = (std::filesystem::temp_directory_path() / logName).string();
    std::filesystem::remove(log);
    const std::unique_ptr<Transport> t = transportFor(m, log);
    const ProcessResult version = t->run({"--version"}, log, kPreflightTimeout, cancel);
    std::string id = buildLine(log);
    std::filesystem::remove(log);
    if (version.exitCode != 0 || id.empty()) {
        check.why = version.exitCode != 0 ? describe(version) : "no build ID in its --version";
        return check;
    }
    if (!probeRemoteBuild().empty()) id = probeRemoteBuild();
    check.build = id;
    if (id != buildId()) {
        check.why = alias + " runs build " + id;
        return check;
    }
    {
        std::lock_guard<std::mutex> lock(fingerprintsMutex_);
        remoteBuilds_[alias] = id;
    }
    for (const EngineSpec& e : engines) {
        const ProcessResult r = t->run({"--fingerprint", "--backend", e.backend}, log, kPreflightTimeout, cancel);
        const std::string line = lastLine(log);
        std::filesystem::remove(log);
        if (r.exitCode == 1) {   // selfplay ran and refused: the backend cannot run there
            check.refused = true;
            check.why = e.name() + ": " + alias + " cannot run backend " + e.backend + " (" + line + ")";
            return check;
        }
        if (r.exitCode != 0 || line.empty()) {
            check.why = describe(r);
            return check;
        }
        bool printable = line.size() <= 1024;
        for (char c : line) printable = printable && static_cast<unsigned char>(c) >= 0x20;
        if (!printable) {
            check.why = "an unprintable fingerprint";
            return check;
        }
        std::lock_guard<std::mutex> lock(fingerprintsMutex_);
        fingerprints_[e.name()] = line;
        check.fingerprint = line;
    }
    check.ok = true;
    return check;
}

std::vector<std::string> Coordinator::prepareMachine(
    const std::string& alias, Transport& t, const std::vector<std::pair<std::string, uint64_t>>& networks) {
    // The networks, uploaded by this coordinator once per machine and hash
    // (a file already there may be a stranger's or cut short: it is
    // replaced, atomically); those the phase no longer needs go. At the
    // first contact with a machine, what an earlier coordinator of this run
    // left there (a crash: networks, jobs, results, parts of uploads) goes
    // first.
    const std::string dir = remoteDir(hosts_.settings(alias));
    std::vector<std::string> remoteNets;
    MachineState& state = machine(alias);
    std::lock_guard<std::mutex> lock(state.mutex);
    if (!state.contacted) {
        std::vector<std::string> stale;
        for (const std::string& name : t.list(dir)) stale.push_back(dir + "/" + name);
        t.remove(stale);
        state.contacted = true;
    }
    for (const auto& [localPath, hash] : networks) {
        const std::string remoteNet = dir + "/" + netFileName(hash);
        remoteNets.push_back(remoteNet);
        if (!state.uploaded.count(remoteNet)) {
            t.upload(localPath, remoteNet);
            state.uploaded.insert(remoteNet);
        }
    }
    // A network goes once neither kind of phase needs it: with pipeline =
    // on, the arena's waves come and go while self-play's network must stay.
    std::vector<std::string> unused;
    for (const std::string& net : state.uploaded)
        if (!state.keep[kSelfPlayPhase].count(net) && !state.keep[kArenaPhase].count(net)) unused.push_back(net);
    if (!unused.empty()) {
        t.remove(unused);
        for (const std::string& net : unused) state.uploaded.erase(net);
    }
    return remoteNets;
}

void Coordinator::attemptRemote(int attempt, const EngineSpec& e, const RemoteWork& work,
                                const std::string& workDir, const std::atomic<bool>& stop,
                                SliceReport& report) {
    auto checkStop = [&] {
        if (stop) throw SliceCancelled();
    };
    const MachineSettings m = hosts_.settings(e.machine);
    std::string engineFile = e.name();
    std::replace(engineFile.begin(), engineFile.end(), '/', '_');
    const std::string log = workDir + "/" + engineFile + ".log";
    const std::unique_ptr<Transport> t = transportFor(m, log);
    const std::string dir = remoteDir(m);

    checkStop();
    const std::vector<std::string> remoteNets = prepareMachine(e.machine, *t, work.networks);

    // The job: exactly what determines the slice's games. The file names
    // carry the attempt, so a straggler of attempt 1 cannot be taken for
    // attempt 2.
    const std::string base = work.base + "_a" + std::to_string(attempt);
    const std::string localJob = workDir + "/" + base + ".job";
    const std::string localResult = workDir + "/" + base + ".result";
    const std::string remoteJob = dir + "/" + base + ".job";
    const std::string remoteResult = dir + "/" + base + ".result";
    const std::string pattern = runId_ + "/" + base + ".job";
    try {
        writeFileAtomically(localJob, work.jobBytes);
        checkStop();
        t->upload(localJob, remoteJob);

        // --exit-on-stdin-eof: the remote stops if this process or the
        // connection goes away (the transport holds its stdin).
        std::vector<std::string> args = {"--job",     remoteJob, "--out",
                                         remoteResult, "--backend", e.backend,
                                         "--exit-on-stdin-eof"};
        // Worker counts the hosts file sets; otherwise the remote's own rule.
        const int workers = hostsWorkers(m, e.backend);
        if (workers > 0) args.insert(args.end(), {"--workers", std::to_string(workers)});
        if (m.inferenceBatch > 0)
            args.insert(args.end(), {"--inference-batch", std::to_string(m.inferenceBatch)});
        const double delay = probeDelay(e.name());
        if (delay > 0) std::this_thread::sleep_for(std::chrono::duration<double>(delay));
        checkStop();
        ProcessResult r;
        const ProbeFailure failure = probeFailure(e.name());
        switch (failure) {
        case ProbeFailure::Exit:   // the run fails as a dead connection would (ssh's 255)
            r.exitCode = 255;
            break;
        case ProbeFailure::Timeout:   // a remote that hangs, in place of the real run
            r = runProcess({"sleep", "600"}, log, m.timeout > 0 ? m.timeout : 1.0);
            break;
        default:
            r = t->run(args, log, m.timeout, &stop);
        }
        if (r.cancelled) throw SliceCancelled();
        if (r.exitCode != 0) {
            const std::string line = lastLine(log);
            // A network the binary refused (damaged on the machine since the
            // upload): forget the slice's networks, so the next attempt
            // uploads them again (replacing the file atomically). They are
            // not removed: the other kind of phase may be starting a process
            // on the same file (pipeline = on); the coordinator removes them
            // when it goes.
            if (line.find("network") != std::string::npos) forgetNetworks(e.machine, remoteNets);
            // No log line in the message: selfplay's own words can hold the
            // machine's paths; the log keeps them.
            throw SliceError(e.machine + ": selfplay " + brief(r));
        }
        t->download(remoteResult, localResult);
        if (failure == ProbeFailure::Corrupt) {   // damage the copy as a bad transfer would
            std::fstream f(localResult, std::ios::in | std::ios::out | std::ios::binary);
            f.seekp(40);
            f.put('\x7f');
        }
        work.accept(localResult, report);
        t->remove({remoteJob, remoteResult});
        std::filesystem::remove(localJob);
        std::filesystem::remove(localResult);
    } catch (...) {
        // This attempt is over: its process (if it outlived its connection)
        // and its files go, best effort; the log stays.
        try {
            t->setCommandTimeout(kCleanupTimeout);   // a dead machine must not hold this up
            t->killJob(pattern);
            t->remove({remoteJob, remoteResult});
        } catch (const std::exception&) {
        }
        std::error_code ec;
        std::filesystem::remove(localJob, ec);
        std::filesystem::remove(localResult, ec);
        throw;
    }
}

void Coordinator::playRemote(int g, PhaseKind kind, PhaseSlice& slice, const std::string& fallback,
                             const std::string& workDir, const std::atomic<bool>& stop,
                             const std::string& what, SliceReport& report, std::atomic<bool>& failed) {
    // Two attempts on the planned engine: a transient failure costs time,
    // not reproducibility. A machine that does not answer at all costs
    // only a quick probe: one known to be down this phase (a generation's
    // self-play, or an arena wave), or found down after a failure, goes
    // straight to the fallback, and one that was down earlier is probed
    // before it is tried.
    const EngineSpec& e = slice.engine;
    std::string engineFile = e.name();
    std::replace(engineFile.begin(), engineFile.end(), '/', '_');
    const std::string log = workDir + "/" + engineFile + ".log";
    const MachineSettings m = hosts_.settings(e.machine);
    const std::unique_ptr<Transport> probe = transportFor(m, log);
    MachineState& state = machine(e.machine);
    auto isDown = [&] {
        std::lock_guard<std::mutex> lock(state.mutex);
        return state.down[kind];
    };
    auto checkReachable = [&] {
        const bool up = probe->reachable();
        std::lock_guard<std::mutex> lock(state.mutex);
        state.suspect = !up;
        if (!up) state.down[kind] = true;
        return up;
    };
    auto logLine = [&](const std::string& text) {
        std::ofstream out(log, std::ios::app | std::ios::binary);
        out << "azgo: " << text << "\n";
    };
    std::string reason;
    bool suspect;
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        suspect = state.suspect;
    }
    if (isDown() || (suspect && !checkReachable())) {
        reason = e.machine + " unreachable";
        logLine("slice " + std::to_string(slice.slice.first) + ": " + reason + "; not tried");
        failed = true;
    } else {
        for (int attempt = 1; attempt <= 2; ++attempt) {
            try {
                attemptRemote(attempt, e, slice.remote, workDir, stop, report);
                return;
            } catch (const SliceCancelled&) {
                throw;
            } catch (const std::exception& ex) {
                reason = ex.what();
                failed = true;
                logLine("slice " + std::to_string(slice.slice.first) + ", attempt " +
                        std::to_string(attempt) + " failed: " + reason);
                if (stop) throw SliceCancelled();
                if (!checkReachable()) {
                    reason = e.machine + " unreachable";
                    break;
                }
            }
        }
    }
    if (cfg_.selfplayFallback == "stop")
        throw SliceError(e.name() + " failed twice (" + reason + "); selfplay_fallback = stop");

    // selfplay_fallback = local: the coordinator plays the slice itself, on
    // the fallback engine, and says so in the manifest and the log.
    const std::string backend = fallback.substr(fallback.find('/') + 1);
    const MachineSettings local = hosts_.settings("local");
    EngineRun run;
    run.backend = backend;
    run.workers = engineWorkers(local, backend, slice.slice.count, resolveWorkers(0));
    run.inferenceBatch = local.inferenceBatch > 0 ? local.inferenceBatch : cfg_.inferenceBatch;
    run.qos = hubBackend(backend) ? CpuQos::Default : local.cpuQos;
    run.cancel = &stop;
    report.engine = fallback;
    report.fingerprint = engineFingerprint(backend);
    report.build = shortBuildId();
    report.note = "fallback: " + reason;
    if (log_) {
        std::lock_guard<std::mutex> lock(logMutex_);
        *log_ << "note: generation " << g << ": " << what << " " << slice.slice.first << "-"
              << slice.slice.first + slice.slice.count - 1 << " (" << e.name() << ") played by "
              << fallback << ": " << reason
              << "; from here on results differ in the last bits from a run without the failure\n";
    }
    slice.playLocal(run, &report.stats);
}

std::vector<SliceReport> Coordinator::runSlices(int g, PhaseKind kind, std::vector<PhaseSlice>& slices,
                                                const std::vector<EngineSpec>& list,
                                                const std::string& workDir, const std::string& what,
                                                std::atomic<bool>& failed) {
    if (cancel_) throw SliceCancelled();
    const int cores = resolveWorkers(0);
    const size_t n = slices.size();
    std::vector<SliceReport> reports(n);
    std::vector<EngineRun> runs(n);
    std::map<std::string, std::set<std::string>> keep;   // alias -> the networks its slices need
    for (size_t k = 0; k < n; ++k) {
        const EngineSpec& e = slices[k].engine;
        const MachineSettings m = hosts_.settings(e.machine);
        reports[k].slice = slices[k].slice;
        reports[k].planned = reports[k].engine = e.name();
        if (!m.local()) {
            std::set<std::string>& nets = keep[e.machine];
            for (const auto& net : slices[k].remote.networks)
                nets.insert(remoteDir(m) + "/" + netFileName(net.second));
            continue;
        }
        runs[k].backend = e.backend;
        runs[k].workers = engineWorkers(m, e.backend, slices[k].slice.count, cores);
        runs[k].inferenceBatch = m.inferenceBatch > 0 ? m.inferenceBatch : cfg_.inferenceBatch;
        // The GPU, which sets the pace, waits on a GPU engine's workers
        // (metal, cuda; the Neural Engine likewise): they keep the default
        // class. CPU engines take the machine's.
        runs[k].qos = hubBackend(e.backend) ? CpuQos::Default : m.cpuQos;
        reports[k].fingerprint = fingerprintOf(e);
        reports[k].build = shortBuildId();
    }
    // Every remote machine's entry exists before the threads start.
    for (auto& [alias, nets] : keep) startPhaseOn(alias, kind, nets);

    // The BLAS backend sets its environment once, with setenv, which is not
    // thread-safe: do that here, before any engine thread runs.
    const std::string fallback = fallbackEngine(list, cfg_.backend);
    for (const EngineRun& run : runs)
        if (run.backend == "blas" || (!keep.empty() && fallback == "local/blas")) {
            makeBackend("blas", 1);
            break;
        }
    failed = false;

    // One thread per slice, all at once. Each local engine has its own
    // evaluators, so a slice's games are what it would give alone. The
    // first slice to fail sets `stop`, and the local ones stop at their
    // next network evaluation: the generation will not be committed anyway.
    // cancel() sets it too, through a watcher.
    std::atomic<bool> stop{false}, done{false};
    for (EngineRun& run : runs) run.cancel = &stop;
    std::vector<std::exception_ptr> errors(n);
    std::vector<std::thread> threads;
    std::exception_ptr launchError;
    std::thread watcher;
    try {
        watcher = std::thread([&] {
            while (!done) {
                if (cancel_) stop = true;
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        });
        for (size_t k = 0; k < n; ++k)
            threads.emplace_back([&, k] {
                try {
                    if (slices[k].engine.machine == "local")
                        slices[k].playLocal(runs[k], &reports[k].stats);
                    else
                        playRemote(g, kind, slices[k], fallback, workDir, stop, what, reports[k], failed);
                } catch (...) {
                    errors[k] = std::current_exception();
                    stop = true;
                }
            });
    } catch (...) {
        launchError = std::current_exception();   // a thread could not start: join the others first
        stop = true;
    }
    for (std::thread& t : threads) t.join();
    done = true;
    if (watcher.joinable()) watcher.join();
    if (launchError) std::rethrow_exception(launchError);
    // The failure itself, by list order, rather than the cancellations it caused.
    std::exception_ptr first;
    for (const std::exception_ptr& e : errors) {
        if (!e) continue;
        try {
            std::rethrow_exception(e);
        } catch (const SliceCancelled&) {
            if (!first) first = e;
            continue;
        } catch (...) {
        }
        std::rethrow_exception(e);
    }
    if (first) std::rethrow_exception(first);
    return reports;
}

std::vector<GameRecord> Coordinator::play(int g, const std::string& networkPath, const Network& net,
                                          const SelfPlayConfig& sp, int games) {
    if (cfg_.selfplayEngines.empty())
        throw std::logic_error("Coordinator::play: selfplay_engines is empty (the default path)");
    if (cfg_.selfplayAllocation == "dynamic") return playDynamic(g, networkPath, net, sp, games);
    assignment_.clear();
    const std::vector<Slice> assigned = assignGames(cfg_.selfplayEngines, games);
    const size_t n = assigned.size();
    // Remote slices' work files: this generation's directory, made afresh.
    char genDir[32];
    std::snprintf(genDir, sizeof genDir, "gen_%04d", g);
    const std::string workDir =
        (std::filesystem::path(runDir_) / "selfplay-work" / genDir).string();
    bool anyRemote = false;
    for (const Slice& s : assigned)
        anyRemote = anyRemote ||
                    !hosts_.settings(cfg_.selfplayEngines[static_cast<size_t>(s.engine)].machine).local();
    uint64_t networkHash = 0;
    if (anyRemote) {
        std::filesystem::remove_all(workDir);
        std::filesystem::create_directories(workDir);
        networkHash = fileHash(networkPath);
    }

    std::vector<std::vector<GameRecord>> results(n);
    std::vector<PhaseSlice> slices(n);
    for (size_t k = 0; k < n; ++k) {
        PhaseSlice& ps = slices[k];
        ps.engine = cfg_.selfplayEngines[static_cast<size_t>(assigned[k].engine)];
        ps.slice = assigned[k];
        const int first = assigned[k].first, count = assigned[k].count;
        ps.playLocal = [&, k, first, count](const EngineRun& run, SliceStats* stats) {
            results[k] = playSelfPlayGames(net, sp, cfg_.seed, g, first, count, run, stats);
        };
        if (hosts_.settings(ps.engine.machine).local()) continue;
        // The job: exactly what determines the slice's games.
        SelfPlayJob job;
        job.seed = cfg_.seed;
        job.generation = g;
        job.first = first;
        job.count = count;
        job.boardSize = cfg_.boardSize;
        job.sp = sp;
        job.networkFile = netFileName(networkHash);
        job.networkHash = networkHash;
        job.buildId = buildId();
        job.inferenceBatch = cfg_.inferenceBatch;
        char base[48];
        std::snprintf(base, sizeof base, "g%04d_%d", g, first);
        ps.remote.base = base;
        ps.remote.jobBytes = serializeJob(job);
        ps.remote.networks = {{networkPath, networkHash}};
        const std::string jobBytes = ps.remote.jobBytes;
        ps.remote.accept = [&results, k, jobBytes](const std::string& path, SliceReport& report) {
            SliceResult result = readSliceResult(path, jobBytes, buildId());
            report.fingerprint = result.fingerprint;
            report.build = shortOf(result.buildId);
            report.stats = result.stats;
            results[k] = std::move(result.records);
        };
    }
    std::atomic<bool> failed{false};
    std::vector<SliceReport> reports =
        runSlices(g, kSelfPlayPhase, slices, cfg_.selfplayEngines, workDir, "games", failed);

    // Merge by game index: records[first + k] = slice's k-th, each index
    // filled exactly once, whatever order the slices finished in.
    std::vector<GameRecord> records(static_cast<size_t>(games));
    std::vector<char> filled(static_cast<size_t>(games), 0);
    for (size_t k = 0; k < n; ++k) {
        if (results[k].size() != static_cast<size_t>(assigned[k].count))
            throw std::logic_error("slice of " + reports[k].engine +
                                   " returned the wrong number of games");
        for (int j = 0; j < assigned[k].count; ++j) {
            const size_t i = static_cast<size_t>(assigned[k].first + j);
            if (i >= records.size() || filled[i])
                throw std::logic_error("game " + std::to_string(i) +
                                       " assigned twice or out of range");
            filled[i] = 1;
            records[i] = std::move(results[k][static_cast<size_t>(j)]);
        }
    }
    for (size_t i = 0; i < filled.size(); ++i)
        if (!filled[i]) throw std::logic_error("game " + std::to_string(i) + " was not played");
    if (anyRemote) finishWorkDir(workDir, failed);
    reports_ = std::move(reports);
    return records;
}

// ---- dynamic allocation -----------------------------------------------------------

// One dynamic phase: a generation's self-play (playDynamic) or an arena
// wave (playArena with arena_allocation = dynamic). The queue, the
// engines and their threads, and the sessions are the same for every kind
// of phase; what a kind plays, and how its games are kept, are its parts
// below, set before run(). Everything shared is guarded by `mutex`; waiting
// threads sleep on `wake`, which every change to the queue notifies, and
// wake up at least every kDynamicPoll seconds, since the handout rule
// depends on time.
//
// Tail takeover (tail_takeover = true, never in a forced assignment): an
// engine with a free slot and no unstarted game left asks the queue for a
// game to take over (GameQueue::takeOver, at its pace on the coordinator's
// pace board) and plays it like a handout. Every copy of a game reports its
// progress (a local worker's GameSource::progress, a stream's AZSP) to the
// queue and the board; a probe is resolved once its shadow has reported
// kMinReports times. A copy that loses its game (the holder's, after a
// takeover or a committed probe; the taker's shadow, after an abandoned
// probe or once the holder finished) is dropped: the queue marks it
// unacknowledged, a local worker sees its flag, a session gets `drop i`
// (before any later command, `end` included), and its checker learns of it
// before the reader takes its next frame, so its AZSD is expected. The AZSD,
// a local worker's abandon or late finish, or the session's end
// acknowledges it. A finished copy that is not the game's holder is never a
// record: discarded, not counted, not an error.
//
// Tail engines (an arena wave's arena_tail_engines, with tail takeover on):
// inactive until the phase has no unstarted game left and the self-play
// phase beside it (selfplayUnstarted_) has none either; then each joins as
// an engine of the phase, so it takes over games and takes requeued ones.
// One whose sessions fail retires for the phase and is never readmitted.
struct Coordinator::DynamicPhase {
    static constexpr double kDynamicPoll = 0.5;
    static constexpr double kProbePoll = 0.05;   // a waiting engine looking for its probe's answer

    struct Engine {
        EngineSpec spec;
        MachineSettings machine;
        bool active = false;      // the fallback and tail engines are inactive until they join
        int concurrency = 1;
        SliceReport report;
        double first = -1, last = 0;   // first handout, last game back (phase seconds)
        int failedSessions = 0, requeued = 0;
        int attempts = 0, readmissions = 0;   // sessions started (their attempt numbers), times readmitted
        std::string why;               // the last failure
        bool retired = false;
        std::exception_ptr error;
        // Tail takeover. Its name on the pace board: its own, with "#n" for
        // the n-th engine of a name that an earlier engine of the phase has.
        std::string board;
        // A remote engine's dropped copies: `drop i` still to be sent (the
        // feeder), and still to be told to the session's checker (the
        // reader, before its next frame).
        std::vector<int> toSend, toCheck;
        // A local engine's drop flags, by game: made at each handout (and
        // replaced at the next handout of that game here, once its copy let go).
        std::map<int, std::shared_ptr<std::atomic<bool>>> flags;
    };

    Coordinator& c;
    const PhaseKind kind;
    const int games;

    // ---- the kind's parts ----
    std::string label;         // notes read "note: <label>: ...": "generation 3", "generation 3 arena wave 1"
    std::string scope;         // what a retired engine sits out: "generation", "wave"
    std::string sessionBase;   // a session's files: <sessionBase>_s<engine>_a<attempt>.job: "g0003", "arena_g0003_w1"
    char gameFrame = 'G';      // the stream's game frame (StreamFrames): 'G', 'A'
    std::string workDir, jobBytes;   // jobBytes: every session's job, when an engine is remote
    std::vector<std::pair<std::string, uint64_t>> networks;   // every remote engine needs them: path, fileHash
    // Local engine k's workers, run.workers of them, playing the games a
    // QueueSource hands out.
    std::function<void(size_t k, const EngineRun& run, SliceStats* stats)> playLocal;
    // A game frame of remote engine k's session: checked with `check`
    // (outside the mutex), then given to streamedBack; true if it was kept.
    std::function<bool(size_t k, StreamChecker& check, const std::string& payload)> streamGame;

    // The queue's engines, in order: the listed ones, the fallback, then the
    // tail engines. Each engine's number in the queue is its index here.
    std::vector<Engine> engines;
    size_t listed = 0;             // the engines before the fallback
    size_t nextTail = 0;           // the next tail engine to join (engines.size(): none left)
    std::mutex mutex;
    std::condition_variable wake;
    std::unique_ptr<GameQueue> queue;
    std::atomic<bool> stop{false};
    std::atomic<bool> failed{false};   // a session failed: the phase keeps its logs
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    bool fallbackJoined = false;
    bool forcedMode = false;   // a forced assignment: no engine retires, none is readmitted
    // Tail takeover: on (tail_takeover, not forced), this phase's id on the
    // pace board, the progress interval of local engines (the kind's: 10 x
    // simulations), each shadow's reports (engine, game), and when the last
    // game came back.
    bool takeover = false;
    int phaseId = 0;
    long long progressEvery = 0;
    std::map<std::pair<size_t, int>, int> shadowReports;
    double lastBack = 0;

    // The engines: every item of `list` with a share, in list order; their
    // default concurrency follows the share. Then the fallback engine,
    // inactive, and with tail takeover on (tail_takeover, not forced) every
    // item of `tailList`, inactive, its share ignored. `forced` (a test hook):
    // the engine of each game, by name.
    DynamicPhase(Coordinator& coordinator, PhaseKind phaseKind, int count, const std::vector<EngineSpec>& list,
                 const std::vector<std::string>& forced, const std::vector<EngineSpec>& tailList = {})
        : c(coordinator), kind(phaseKind), games(count) {
        const int cores = resolveWorkers(0);
        for (const Slice& s : assignGames(list, games)) {
            Engine e;
            e.spec = list[static_cast<size_t>(s.engine)];
            e.machine = c.hosts_.settings(e.spec.machine);
            e.active = true;
            e.concurrency = dynamicWorkers(e.machine, e.spec.backend, s.count, games, cores);
            engines.push_back(e);
        }
        listed = engines.size();
        {
            Engine f;
            f.spec = parseEngineList(fallbackEngine(list, c.cfg_.backend) + ":1")[0];
            f.machine = c.hosts_.settings("local");
            f.concurrency = dynamicWorkers(f.machine, f.spec.backend, games, games, cores);
            engines.push_back(f);
        }
        nextTail = engines.size();
        if (c.cfg_.tailTakeover && forced.empty())
            for (const EngineSpec& spec : tailList) {
                Engine t;
                t.spec = spec;
                t.machine = c.hosts_.settings(spec.machine);
                t.concurrency = dynamicWorkers(t.machine, spec.backend, games, games, cores);
                engines.push_back(t);
            }
        std::vector<int> concurrency;
        for (size_t k = 0; k < listed; ++k) concurrency.push_back(engines[k].concurrency);
        if (!forced.empty()) {
            if (forced.size() != static_cast<size_t>(games))
                throw std::logic_error("forceAssignment: " + std::to_string(forced.size()) + " engines for " +
                                       std::to_string(games) + " games");
            std::vector<int> engineOf;
            for (const std::string& name : forced) {
                size_t k = 0;
                while (k < listed && engines[k].spec.name() != name) ++k;
                if (k == listed) throw std::logic_error("forceAssignment: no engine " + name);
                engineOf.push_back(static_cast<int>(k));
            }
            queue = std::make_unique<GameQueue>(engineOf, concurrency);
            forcedMode = true;
        } else {
            queue = std::make_unique<GameQueue>(games, concurrency);
        }
        takeover = c.cfg_.tailTakeover && !forcedMode;
        queue->setTakeover(takeover);
        phaseId = c.phaseIds_++;
        for (size_t k = 0; k < engines.size(); ++k) {
            int earlier = 0;
            for (size_t j = 0; j < k; ++j) earlier += engines[j].spec.name() == engines[k].spec.name() ? 1 : 0;
            engines[k].board = engines[k].spec.name() + (earlier ? "#" + std::to_string(earlier + 1) : "");
        }
    }

    bool anyRemote() const {
        for (const Engine& e : engines)
            if (!e.machine.local()) return true;
        return false;
    }

    bool tail(size_t k) const { return k > listed; }

    // Under the mutex: engine k (the fallback, or a tail engine) joins the
    // queue as its number k. The fallback, until it joins, holds its number
    // there retired, so that the tail engines' numbers are theirs.
    void joinQueue(size_t k) {
        if (static_cast<size_t>(queue->engines()) == listed && k > listed)
            queue->retire(queue->addEngine(engines[listed].concurrency));
        if (static_cast<size_t>(queue->engines()) > k) queue->readmit(static_cast<int>(k));
        else if (queue->addEngine(engines[k].concurrency) != static_cast<int>(k))
            throw std::logic_error("DynamicPhase: engine " + std::to_string(k) + "'s number in the queue");
    }

    // Under the mutex, after a take or a requeue: a self-play phase's
    // unstarted games, for the arena waves' tail engines.
    void unstartedChanged() {
        if (kind == kSelfPlayPhase) c.selfplayUnstarted_ = queue->queued();
    }

    // Whether a tail engine may join now (under the mutex): tail takeover
    // on, no unstarted game here, and none in a self-play phase beside this.
    bool tailMayJoin() const {
        return takeover && nextTail < engines.size() && queue->queued() == 0 &&
               probeSelfplayUnstarted(c.selfplayUnstarted_) <= 0;
    }

    double now() const {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }

    // Whether engine k is the first of the phase's engines with its name.
    bool firstOfName(size_t k) const {
        for (size_t j = 0; j < k; ++j)
            if (engines[j].spec.name() == engines[k].spec.name()) return false;
        return true;
    }

    // Under the mutex: engine k was handed game i. Its copy starts on the
    // pace board, unless it is a takeover's or a probe's (claimed: PaceBoard::claim
    // started it).
    void handedOut(size_t k, int i, bool claimed = false) {
        Engine& e = engines[k];
        if (e.first < 0) e.first = now();
        unstartedChanged();
        if (!takeover) return;
        if (!claimed) c.pace_.started(e.board, phaseId, i, false);
        if (e.machine.local()) e.flags[i] = std::make_shared<std::atomic<bool>>(false);
    }

    // Under the mutex: whether engine k holds game i (not a shadow of it).
    bool holds(size_t k, int i) const {
        const std::vector<int> held = queue->held(static_cast<int>(k));
        return std::binary_search(held.begin(), held.end(), i);
    }

    // Under the mutex: game i of engine k came back, verified, with its
    // evaluations; its record goes to records[i]. A shadow of it elsewhere
    // is dropped: the holder's copy is kept.
    template <class Record>
    void gameBack(size_t k, int i, Record record, long long evaluations, std::vector<Record>& records) {
        records[static_cast<size_t>(i)] = std::move(record);
        queue->finished(static_cast<int>(k), i, now(), evaluations);
        engines[k].last = lastBack = now();
        if (takeover) {
            c.pace_.ended(engines[k].board, phaseId, i);
            const int s = queue->shadowOf(i);
            if (s >= 0) {
                queue->dropShadow(s, i);
                shadowReports.erase({static_cast<size_t>(s), i});
                dropCopy(static_cast<size_t>(s), i);
                probeNote(static_cast<size_t>(s), i, false);
            }
        }
        wake.notify_all();
    }

    // What engine k's finished copy of game i is (under the mutex):
    // a record (k holds the game); not one (late: a frame of a copy whose
    // drop its session's checker knows; a copy dropped, not yet
    // acknowledged; k's shadow of it, its probe unresolved, which ends
    // here); or not asked of k at all.
    enum class Back { Record, NotRecord, NotAsked };
    Back finishedCopy(size_t k, int i, bool late) {
        if (late) return Back::NotRecord;
        if (holds(k, i)) return Back::Record;
        Engine& e = engines[k];
        if (takeover && queue->shadowOf(i) == static_cast<int>(k)) {
            // The probe ends unresolved; its copy is no record (keeping it
            // would be racing). A local worker has let it go; a session is
            // told to drop it, so it may be asked for the game again.
            queue->dropShadow(static_cast<int>(k), i);
            shadowReports.erase({k, i});
            c.pace_.ended(e.board, phaseId, i);
            if (!e.machine.local()) dropCopy(k, i);
            probeNote(k, i, false);
            wake.notify_all();
            return Back::NotRecord;
        }
        if (queue->unacknowledged(static_cast<int>(k), i)) {
            // A local worker that finished the game as its flag was set: it
            // let it go. A session's AZSD for it is still to come.
            if (e.machine.local()) letGo(k, i);
            return Back::NotRecord;
        }
        return Back::NotAsked;
    }

    // Game i of remote engine k's session, as its checker read it (takes the
    // mutex): counted and back if the session holds it; discarded if it is
    // no record (finishedCopy); refused if it was not asked of the session.
    template <class Record>
    bool streamedBack(size_t k, int i, bool late, Record record, long long positions, long long evaluations,
                      std::vector<Record>& records) {
        std::lock_guard<std::mutex> lock(mutex);
        switch (finishedCopy(k, i, late)) {
        case Back::NotRecord: return false;
        case Back::NotAsked:
            throw SliceError("stream: game " + std::to_string(i) + " was not asked of this session");
        case Back::Record: break;
        }
        engines[k].report.stats.positions += positions;
        engines[k].report.stats.evaluations += evaluations;
        gameBack(k, i, std::move(record), evaluations, records);
        return true;
    }

    // ---- tail takeover (each under the mutex) ----

    // Engine k's copy of game i is dropped: unacknowledged until k lets it
    // go; a local worker's flag is set, a session gets `drop i`.
    void dropCopy(size_t k, int i) {
        queue->dropCopy(static_cast<int>(k), i);
        Engine& e = engines[k];
        if (e.machine.local()) {
            auto it = e.flags.find(i);
            if (it != e.flags.end()) it->second->store(true);
            else letGo(k, i);   // no copy running there
        } else {
            e.toSend.push_back(i);
            e.toCheck.push_back(i);
        }
        wake.notify_all();
    }

    // Engine k let its dropped copy of game i go (an AZSD, a local worker's
    // abandon or late finish, or its session's end).
    void letGo(size_t k, int i) {
        queue->acknowledged(static_cast<int>(k), i);
        c.pace_.ended(engines[k].board, phaseId, i);
        wake.notify_all();
    }

    // Engine k's copy of game i has made `evaluations` evaluations in
    // `seconds`: to the queue and the pace board, unless the copy is no
    // longer k's (a dropped copy's late report). A shadow that has reported
    // kMinReports times is resolved at k's pace now.
    void progressed(size_t k, int i, long long evaluations, double seconds) {
        if (!takeover) return;
        const bool shadow = queue->shadowOf(i) == static_cast<int>(k);
        if (!shadow && !holds(k, i)) return;
        const std::string& name = engines[k].board;
        queue->progress(static_cast<int>(k), i, evaluations, seconds);
        c.pace_.report(name, phaseId, i, evaluations, seconds);
        wake.notify_all();   // a game may have become one to take over, a pace known
        if (!shadow || ++shadowReports[{k, i}] < GameQueue::kMinReports) return;
        shadowReports.erase({k, i});
        const GameQueue::Takeover t = queue->resolveProbe(static_cast<int>(k), i, c.pace_.pace(name), now());
        if (t.index < 0) {
            dropCopy(k, i);   // the taker's shadow
            probeNote(k, i, false);
            return;
        }
        dropCopy(static_cast<size_t>(t.from), i);   // the holder's copy
        probeNote(k, i, true);
        tookOverNote(k, t);
    }

    // A game for engine k to take over, or -1: only with no unstarted game
    // left, and while no takeover or probe of k's (in either phase) awaits
    // its reports. The holder's copy is dropped; a probe's shadow is
    // played while the holder keeps the game.
    int tryTakeover(size_t k) {
        if (!takeover || queue->queued() > 0) return -1;
        // The board's pending check, the queue's choice and the copy's start
        // as one step: the other phase cannot start one on this engine between.
        GameQueue::Takeover t;
        const double at = now();
        const int i = c.pace_.claim(engines[k].board, phaseId, [&](double pace) {
            t = queue->takeOver(static_cast<int>(k), pace, at);
            return t.index;
        });
        if (i < 0) return -1;
        handedOut(k, i, true);
        if (t.probe) {
            shadowReports[{k, t.index}] = 0;
        } else {
            dropCopy(static_cast<size_t>(t.from), t.index);
            tookOverNote(k, t);
        }
        return t.index;
    }

    // Engine k's session ended (failed, or after `end`: clean): its shadows
    // end, and its dropped copies are let go, since the process is gone. A
    // clean end has had every AZSD (each comes before the end frame): one
    // missing is noted, not passed over.
    void sessionGone(size_t k, bool clean) {
        Engine& e = engines[k];
        if (!takeover) return;
        for (int i : queue->shadows(static_cast<int>(k))) {
            queue->dropShadow(static_cast<int>(k), i);
            shadowReports.erase({k, i});
            c.pace_.ended(e.board, phaseId, i);
            probeNote(k, i, false);
        }
        for (int i = 0; i < games; ++i) {
            if (!queue->unacknowledged(static_cast<int>(k), i)) continue;
            if (clean)
                note(e.spec.name() + ": session ended with game " + std::to_string(i) + "'s drop unacknowledged");
            letGo(k, i);
        }
        e.toSend.clear();
        e.toCheck.clear();
    }

    void tookOverNote(size_t k, const GameQueue::Takeover& t) {
        char text[256];
        std::snprintf(text, sizeof text,
                      "%s took over game %d from %s (%lld evaluations in; predicted %.1fh left there, %.1fh here)",
                      engines[k].spec.name().c_str(), t.index, engines[static_cast<size_t>(t.from)].spec.name().c_str(),
                      t.evaluations, t.left / 3600, t.fresh / 3600);
        note(text);
    }

    void probeNote(size_t k, int i, bool committed) {
        note("probe of game " + std::to_string(i) + " on " + engines[k].spec.name() + ": " +
             (committed ? "committed" : "abandoned"));
    }

    void note(const std::string& text) {
        if (!c.log_) return;
        std::lock_guard<std::mutex> lock(c.logMutex_);
        *c.log_ << "note: " << label << ": " << text << "\n";
    }

    std::string logPath(const Engine& e) const {
        std::string engineFile = e.spec.name();
        std::replace(engineFile.begin(), engineFile.end(), '/', '_');
        return workDir + "/" + engineFile + ".log";
    }

    static long long recordPositions(const GameRecord& r) { return r.positions(); }
    static long long recordPositions(const ArenaGameResult& r) { return static_cast<long long>(r.moves.size()); }

    // ---- a local engine: a pool of workers taking games from the queue ----
    // Source is the play loop's source interface and Record its games'
    // record (GameSource and GameRecord for self-play); records go to
    // `records`.
    template <class Source, class Record>
    class QueueSource : public Source {
    public:
        QueueSource(DynamicPhase& phase, size_t k, std::vector<Record>& records)
            : p_(phase), k_(k), records_(records) {}
        int next() override {
            std::unique_lock<std::mutex> lock(p_.mutex);
            for (;;) {
                if (p_.stop) return -1;
                const int i = p_.queue->take(static_cast<int>(k_), p_.now());
                if (i >= 0) {
                    p_.handedOut(k_, i);
                    return i;
                }
                if (i == GameQueue::kNone) return -1;
                const int taken = p_.tryTakeover(k_);
                if (taken >= 0) return taken;
                p_.wake.wait_for(lock, std::chrono::duration<double>(kDynamicPoll));
            }
        }
        // Null with takeover off: no game is ever dropped.
        const std::atomic<bool>* dropFlag(int index) override {
            std::lock_guard<std::mutex> lock(p_.mutex);
            const auto& flags = p_.engines[k_].flags;
            const auto it = flags.find(index);
            return it == flags.end() ? nullptr : it->second.get();
        }
        void progress(int index, long long evaluations, double seconds) override {
            std::lock_guard<std::mutex> lock(p_.mutex);
            p_.progressed(k_, index, evaluations, seconds);
        }
        void abandoned(int index) override {
            std::lock_guard<std::mutex> lock(p_.mutex);
            p_.letGo(k_, index);
        }
        void done(int index, Record record, long long evaluations) override {
            std::lock_guard<std::mutex> lock(p_.mutex);
            // Not held but asked: no record. Not asked at all: gameBack refuses it.
            if (p_.finishedCopy(k_, index, false) == Back::NotRecord) return;
            // Only a kept record's positions count, as a remote engine's do
            // (the play loop's own count includes copies discarded here).
            const long long positions = recordPositions(record);
            p_.gameBack(k_, index, std::move(record), evaluations, records_);
            p_.engines[k_].report.stats.positions += positions;
        }
        void stop() override {
            // A worker failed: the phase fails with it.
            std::lock_guard<std::mutex> lock(p_.mutex);
            p_.stop = true;
            p_.wake.notify_all();
        }
    private:
        DynamicPhase& p_;
        size_t k_;
        std::vector<Record>& records_;
    };

    void runLocal(size_t k) {
        Engine& e = engines[k];
        EngineRun run;
        run.backend = e.spec.backend;
        run.workers = e.concurrency;
        run.inferenceBatch = e.machine.inferenceBatch > 0 ? e.machine.inferenceBatch : c.cfg_.inferenceBatch;
        // The GPU, which sets the pace, waits on a GPU engine's workers: they
        // keep the default class. CPU engines take the machine's.
        run.qos = hubBackend(run.backend) ? CpuQos::Default : e.machine.cpuQos;
        run.cancel = &stop;
        if (takeover) run.progressEvery = progressEvery;
        if (firstOfName(k)) run.evaluationDelay = probeSlowEngine(e.spec.name());
        const double delay = probeDelay(e.spec.name());
        if (delay > 0) std::this_thread::sleep_for(std::chrono::duration<double>(delay));
        SliceStats stats;
        playLocal(k, run, &stats);
        std::lock_guard<std::mutex> lock(mutex);
        // positions: counted by the source, kept records only.
        e.report.stats.evaluations = stats.evaluations;
    }

    // ---- a remote engine: sessions, retried once, then retired; readmitted
    // once its machine, found unreachable or its connection lost, answers
    // again ----
    void runRemote(size_t k) {
        Engine& e = engines[k];
        const std::string log = logPath(e);
        const std::unique_ptr<Transport> probe = c.transportFor(e.machine, log);
        MachineState& state = c.machine(e.spec.machine);
        auto checkReachable = [&] {
            const bool up = probe->reachable();
            std::lock_guard<std::mutex> lock(state.mutex);
            state.suspect = !up;
            if (!up) state.down[kind] = true;
            return up;
        };
        auto logLine = [&](const std::string& text) {
            std::ofstream out(log, std::ios::app | std::ios::binary);
            out << "azgo: " << text << "\n";
        };
        std::string reason;
        // Whether the machine was found unreachable, or the last session's
        // connection was lost: only then does a retired engine wait to be
        // readmitted.
        bool gone = false;
        // Two sessions, the next attempt numbers: true once one ended well
        // (or every game is back), false after two failures or a failure
        // after which the machine did not answer. After two failures the
        // last decides: a lost connection counts as the machine gone,
        // whatever the probe found.
        auto twoSessions = [&] {
            bool lost = false;   // the last failure was a lost connection
            for (int tries = 0; tries < 2; ++tries) {
                const int attempt = ++e.attempts;
                try {
                    session(k, attempt);
                    return true;
                } catch (const SliceCancelled&) {
                    throw;
                } catch (const ConnectionLost& ex) {
                    reason = ex.what();
                    lost = true;
                } catch (const std::exception& ex) {
                    reason = ex.what();
                    lost = false;
                }
                failed = true;
                logLine("stream, attempt " + std::to_string(attempt) + " failed: " + reason);
                int requeued;
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    // Every game is back and verified: what failed was
                    // only the stream's ending, which changes nothing.
                    if (queue->done()) return true;
                    ++e.failedSessions;
                    e.why = reason;
                    requeued = e.requeued;
                }
                note(e.spec.name() + "'s stream failed (" + reason + "); its games in flight return to "
                     "the queue (" + std::to_string(requeued) + " so far)");
                if (stop) throw SliceCancelled();
                if (!checkReachable()) {
                    reason = e.spec.machine + " unreachable";
                    gone = true;
                    return false;
                }
            }
            if (lost) {
                reason = "its connection to " + e.spec.machine + " was lost";
                gone = true;
            }
            return false;
        };
        bool down, suspect;
        {
            std::lock_guard<std::mutex> lock(state.mutex);
            down = state.down[kind];
            suspect = state.suspect;
        }
        if (down || (suspect && !checkReachable())) {
            reason = e.spec.machine + " unreachable";
            logLine("stream: " + reason + "; not tried");
            failed = true;
            gone = true;
        } else if (twoSessions()) {
            return;
        }
        for (;;) {
            // A tail engine only helps: it retires whatever selfplay_fallback says.
            if (c.cfg_.selfplayFallback == "stop" && !tail(k))
                throw SliceError(e.spec.name() + " failed twice (" + reason + "); selfplay_fallback = stop");
            // selfplay_fallback = local: the engine sits out the rest of the
            // phase, or until its machine is back; the other engines play
            // its games.
            {
                std::lock_guard<std::mutex> lock(mutex);
                queue->retire(static_cast<int>(k));
                e.retired = true;
                e.why = reason;
                wake.notify_all();
            }
            note(e.spec.name() + " retired for this " + scope + " (" + reason +
                 "); the other engines play its games; from here on results differ in the last bits from a "
                 "run without the failure");
            if (!gone || c.cfg_.readmitSeconds <= 0 || forcedMode || tail(k)) return;
            std::string recorded, fingerprint;   // the engine's fingerprint before, and its machine's now
            {
                std::lock_guard<std::mutex> lock(c.fingerprintsMutex_);
                auto it = c.fingerprints_.find(e.spec.name());
                if (it != c.fingerprints_.end()) recorded = it->second;
            }
            if (recorded.empty()) recorded = manifestFingerprint(e.spec.name());
            if (!awaitMachine(k, fingerprint)) return;
            {
                std::lock_guard<std::mutex> lock(state.mutex);
                state.down[kind] = false;
                state.suspect = false;
            }
            clearEarlierSessions(k, log);
            std::string previous;
            int played;
            {
                std::lock_guard<std::mutex> lock(mutex);
                // The phase may have ended while the probe ran: no session
                // starts once every game is back.
                if (queue->done() || stop || c.cancel_) return;
                if (queue->retired(static_cast<int>(k))) queue->readmit(static_cast<int>(k));
                e.retired = false;
                e.why.clear();   // the report keeps a retirement's reason only while it lasts
                ++e.readmissions;
                previous = e.report.fingerprint.empty() ? recorded : e.report.fingerprint;
                played = queue->finishedBy(static_cast<int>(k));
                wake.notify_all();
            }
            logLine("stream: " + e.spec.machine + " answered again; readmitted");
            note(e.spec.name() + " readmitted (machine answered again); it plays games again");
            if (!previous.empty() && previous != fingerprint)
                note(e.spec.name() + "'s fingerprint changed: " + previous + " -> " + fingerprint + " after " +
                     std::to_string(played) + " game" + (played == 1 ? "" : "s"));
            gone = false;
            if (twoSessions()) return;
        }
    }

    // The engine's fingerprint in the last manifest row where it played (this
    // phase's manifest first, then the other's), as preflight compares it:
    // the fingerprint to compare with on readmission for an engine
    // preflight never measured (its machine down then). "" if none.
    std::string manifestFingerprint(const std::string& engine) const {
        const std::map<std::string, std::string> recorded[2] = {
            lastFingerprints(manifestPath(c.runDir_), 11, 4),
            lastFingerprints(arenaManifestPath(c.runDir_), 12, 5)};
        const size_t own = kind == kSelfPlayPhase ? 0 : 1;
        for (size_t m : {own, 1 - own}) {
            auto it = recorded[m].find(engine);
            if (it != recorded[m].end()) return it->second;
        }
        return "";
    }

    // Before a readmitted engine k's first session: its earlier sessions'
    // processes stopped and their job files removed on its machine. A
    // session that failed with its machine unreachable could not do so
    // itself, so its selfplay may still run there (a link that went and
    // came back) and compete with the new one. The pattern holds the
    // engine's own number and this phase's session base, so it reaches no
    // other engine's or phase's session, and no session of this engine is
    // running yet. Best effort: a failure goes to the engine's log.
    void clearEarlierSessions(size_t k, const std::string& log) {
        const Engine& e = engines[k];
        try {
            const std::unique_ptr<Transport> t = c.transportFor(e.machine, log);
            t->setCommandTimeout(kCleanupTimeout);
            const std::string dir = c.remoteDir(e.machine);
            char prefix[64];
            std::snprintf(prefix, sizeof prefix, "%s_s%zu_a", sessionBase.c_str(), k);
            t->killJob(c.runId_ + "/" + prefix);
            std::vector<std::string> jobs;
            for (int attempt = 1; attempt <= e.attempts; ++attempt)
                jobs.push_back(dir + "/" + prefix + std::to_string(attempt) + ".job");
            t->remove(jobs);
        } catch (const std::exception& ex) {
            std::ofstream out(log, std::ios::app | std::ios::binary);
            out << "azgo: stream: cannot clear the earlier sessions: " << ex.what() << "\n";
        }
    }

    // A readmission probe of a waiting engine's machine, on a thread of its
    // own so that the phase never waits for one: reachable(), then
    // checkMachine. The thread shares this with the engine. When the phase
    // ends first, the engine sets `abandoned` (the probe's commands are
    // cancelled, its answer goes nowhere) and hands the thread to the
    // coordinator, which joins it once done (or in its destructor); the
    // thread touches only the coordinator, never the phase.
    struct Probe {
        std::atomic<bool> finished{false}, abandoned{false};
        bool up = false;
        MachineCheck check;
    };

    // Engine k, retired with its machine found unreachable or its connection
    // lost, waits for the machine: a probe every readmit_seconds. True once
    // the machine answers with this build and runs the engine's backend (its
    // fingerprint now in `fingerprint`); false as soon as the phase is over
    // (every game back, a failure, or cancel()), even with a probe
    // outstanding. A machine that answers but cannot have the engine back
    // (another build, or its backend refused) is noted once, until a probe
    // finds otherwise.
    bool awaitMachine(size_t k, std::string& fingerprint) {
        const Engine& e = engines[k];
        const double spacing = probeReadmitSeconds(c.cfg_.readmitSeconds);
        const double slow = probeSlowProbe(e.spec.name());
        std::shared_ptr<Probe> probe;
        std::thread prober;
        std::string noted;   // the refusal noted last
        double next = now() + spacing;
        std::unique_lock<std::mutex> lock(mutex);
        while (!queue->done() && !stop && !c.cancel_) {
            if (probe && probe->finished) {
                lock.unlock();
                prober.join();
                const bool up = probe->up;
                const MachineCheck check = probe->check;
                probe.reset();
                if (up && check.ok) {
                    fingerprint = check.fingerprint;
                    return true;
                }
                std::string refusal;
                if (up && check.refused) {
                    const std::string own = e.spec.name() + ": ";
                    refusal = check.why.rfind(own, 0) == 0 ? check.why.substr(own.size()) : check.why;
                } else if (up && !check.build.empty() && check.build != buildId()) {
                    refusal = "its machine runs build " + check.build + ", this run " + buildId();
                }
                if (!refusal.empty() && refusal != noted) note(e.spec.name() + " not readmitted: " + refusal);
                noted = refusal;
                next = now() + spacing;
                lock.lock();
                continue;
            }
            if (!probe && now() >= next) {
                auto p = std::make_shared<Probe>();
                Coordinator* coordinator = &c;
                prober = std::thread([p, coordinator, slow, spec = e.spec, machine = e.machine] {
                    try {
                        if (slow > 0) std::this_thread::sleep_for(std::chrono::duration<double>(slow));
                        if (!p->abandoned) p->up = coordinator->transportFor(machine, "")->reachable();
                        if (p->up && !p->abandoned)
                            p->check = coordinator->checkMachine(spec.machine, {spec}, &p->abandoned);
                    } catch (const std::exception& ex) {
                        p->check = MachineCheck();
                        p->check.why = ex.what();
                    } catch (...) {   // nothing may leave a thread: it would end the run
                        p->check = MachineCheck();
                        p->check.why = "the probe failed";
                    }
                    p->finished = true;
                });
                probe = p;
            }
            const double wait = probe ? kProbePoll : std::min(kDynamicPoll, std::max(0.0, next - now()));
            wake.wait_for(lock, std::chrono::duration<double>(wait));
        }
        lock.unlock();
        if (probe) {
            probe->abandoned = true;
            std::lock_guard<std::mutex> probes(c.probesMutex_);
            // Those left earlier and done since are joined, so a long run
            // does not gather them.
            auto& left = c.probes_;
            for (auto it = left.begin(); it != left.end();) {
                if (!*it->second) {
                    ++it;
                    continue;
                }
                it->first.join();
                it = left.erase(it);
            }
            left.emplace_back(std::move(prober),
                              std::shared_ptr<const std::atomic<bool>>(probe, &probe->finished));
        }
        return false;
    }

    // One session of remote engine k: start to `end`, or a SliceError after
    // its games in flight went back to the queue and its files and process
    // are gone (a ConnectionLost when ssh, after the stream's end of file
    // or a failed write, exited with 255 and said its connection failed).
    void session(size_t k, int attempt) {
        Engine& e = engines[k];
        // After a readmission every game may be back by the time the session
        // would start (the readmission's notes, the clearing of the earlier
        // sessions and the machine's preparation take time): then it does
        // not start. Likewise a tail engine's, which joins near the end and
        // has nothing to record if the wave ends first. A phase's first
        // sessions and their retries start as they always have, their hello
        // recording the engine's fingerprint and build even when every game
        // is back.
        auto nothingLeft = [&] {
            if (e.readmissions == 0 && !tail(k)) return false;
            std::lock_guard<std::mutex> lock(mutex);
            return queue->done();
        };
        if (nothingLeft()) return;
        const MachineSettings& m = e.machine;
        const std::string log = logPath(e);
        const std::unique_ptr<Transport> t = c.transportFor(m, log);
        const std::string dir = c.remoteDir(m);
        char base[64];
        std::snprintf(base, sizeof base, "%s_s%zu_a%d", sessionBase.c_str(), k, attempt);
        const std::string localJob = workDir + "/" + base + ".job";
        const std::string remoteJob = dir + "/" + base + ".job";
        const std::string pattern = c.runId_ + "/" + base + ".job";
        const ProbeSession hook = probeSessionFailure(e.spec.name());
        const int failAfter = hook.afterGames;
        {
            std::lock_guard<std::mutex> lock(mutex);
            e.toSend.clear();
            e.toCheck.clear();
        }

        // What the session's first failure was: the stream's end of file or
        // a failed write (the link may be what failed: the process is given
        // a moment to exit by itself, so its status tells), the test hook's
        // lost connection, or anything else.
        enum class FailKind { Other, Link, HookLost };
        std::mutex failMutex;
        std::string failure;   // the first failure of this session
        FailKind failKind = FailKind::Other;
        std::atomic<bool> failed{false};
        auto fail = [&](const std::string& why, FailKind kind = FailKind::Other) {
            std::lock_guard<std::mutex> lock(failMutex);
            if (!failed) {
                failure = why;
                failKind = kind;
            }
            failed = true;
            std::lock_guard<std::mutex> wakeLock(mutex);
            wake.notify_all();
        };
        std::unique_ptr<StreamChannel> channel;
        std::vector<std::string> remoteNets;
        std::uintmax_t logStart = 0;   // the log's length as the stream starts
        try {
            if (stop || c.cancel_) throw SliceCancelled();
            remoteNets = c.prepareMachine(e.spec.machine, *t, networks);
            if (nothingLeft()) return;   // no job written yet: nothing to remove
            writeFileAtomically(localJob, jobBytes);
            if (stop || c.cancel_) throw SliceCancelled();
            t->upload(localJob, remoteJob);
            std::vector<std::string> args = {"--stream", "--job", remoteJob, "--backend", e.spec.backend,
                                             "--workers", std::to_string(e.concurrency)};
            if (m.inferenceBatch > 0) args.insert(args.end(), {"--inference-batch", std::to_string(m.inferenceBatch)});
            const double delay = probeDelay(e.spec.name());
            if (delay > 0) std::this_thread::sleep_for(std::chrono::duration<double>(delay));
            logStart = logSize(log);
            channel = t->openStream(args, log);
        } catch (const SliceCancelled&) {
            cleanupSession(*t, pattern, remoteJob, localJob);
            throw;
        } catch (const std::exception& ex) {
            cleanupSession(*t, pattern, remoteJob, localJob);
            throw SliceError(ex.what());
        }

        // The reader: frames in, each game verified and kept.
        std::atomic<bool> helloSeen{false}, endSeen{false}, ended{false};
        std::thread reader([&] {
            StreamFrames frames;
            StreamChecker check(jobBytes, buildId());
            // How long the session may take to end after `end` (all its
            // games are back by then: only the end frame and the exit are left).
            const double endTimeout = probeEndTimeout();
            double lastFrame = now(), endAt = 0;
            int returned = 0;
            char buf[1 << 16];
            while (!failed && !stop) {
                const long n = channel->receive(buf, sizeof buf, kDynamicPoll);
                if (n < 0) {
                    const double t0 = now();
                    if (ended) {
                        if (endAt == 0) endAt = t0;
                        if (t0 - endAt > endTimeout) fail("selfplay did not end after `end`");
                        continue;
                    }
                    if (m.timeout > 0 && t0 - lastFrame > m.timeout) {
                        bool busy;
                        {
                            std::lock_guard<std::mutex> lock(mutex);
                            busy = queue->inFlight(static_cast<int>(k)) > 0;
                        }
                        if (busy) fail("no frame for " + std::to_string(static_cast<int>(m.timeout)) + " s");
                    }
                    continue;
                }
                if (n == 0) {
                    if (!endSeen) fail("selfplay ended before the " + scope + " did", FailKind::Link);
                    return;
                }
                lastFrame = now();
                frames.feed(buf, static_cast<size_t>(n));
                try {
                    char frame;
                    std::string payload;
                    while (frames.next(frame, payload)) {
                        // The drops decided so far, before this frame: an
                        // AZSD comes only after its `drop`, sent after this.
                        std::vector<int> drops;
                        {
                            std::lock_guard<std::mutex> lock(mutex);
                            drops.swap(e.toCheck);
                        }
                        for (int i : drops) check.dropped(i);
                        if (frame == 'H') {
                            const StreamHello h = check.hello(payload);
                            std::lock_guard<std::mutex> lock(mutex);
                            e.report.fingerprint = h.fingerprint;
                            e.report.build = shortOf(h.buildId);
                            helloSeen = true;
                            wake.notify_all();
                        } else if (frame == gameFrame) {
                            if (streamGame(k, check, payload)) ++returned;   // a kept record
                        } else if (frame == 'P') {
                            // Checked always (it also shows the session is alive); used with takeover on.
                            const StreamProgress pr = check.progress(payload);
                            if (!pr.late) {
                                std::lock_guard<std::mutex> lock(mutex);
                                progressed(k, pr.index, pr.evaluations, pr.seconds);
                            }
                        } else if (frame == 'D') {
                            const int i = check.droppedAck(payload);
                            std::lock_guard<std::mutex> lock(mutex);
                            letGo(k, i);
                        } else if (frame == 'E') {
                            check.end(payload);
                            endSeen = true;
                        } else {
                            throw SliceError(std::string("stream: an unexpected '") + frame + "' frame");
                        }
                        if (failAfter >= 0 && returned >= failAfter && helloSeen) {
                            if (hook.connectionLost) throw ConnectionLost("the connection dropped (test)");
                            throw SliceError("the connection dropped (test)");
                        }
                    }
                } catch (const ConnectionLost& ex) {
                    fail(ex.what(), FailKind::HookLost);
                    return;
                } catch (const std::exception& ex) {
                    fail(ex.what());
                    return;
                }
            }
        });

        // The feeder (this thread): keeps the session's games in flight at
        // its concurrency, and says `end` once every game is back.
        {
            const std::string cannotWrite = "cannot write to selfplay (the connection is gone)";
            std::unique_lock<std::mutex> lock(mutex);
            while (!stop && !failed) {
                // Drops first: each before any later command, `end` included
                // (the process reads nothing after `end`).
                if (!e.toSend.empty()) {
                    std::string drops;
                    for (int i : e.toSend) drops += "drop " + std::to_string(i) + "\n";
                    e.toSend.clear();
                    lock.unlock();
                    if (!channel->send(drops)) fail(cannotWrite, FailKind::Link);
                    lock.lock();
                    continue;
                }
                if (queue->done()) {
                    lock.unlock();
                    if (!channel->send("end\n")) fail(cannotWrite, FailKind::Link);
                    ended = true;
                    lock.lock();
                    break;
                }
                std::string commands;
                if (helloSeen) {
                    for (int i; (i = queue->take(static_cast<int>(k), now())) >= 0;) {
                        handedOut(k, i);
                        commands += "play " + std::to_string(i) + "\n";
                    }
                    if (commands.empty()) {
                        const int i = tryTakeover(k);
                        if (i >= 0) commands += "play " + std::to_string(i) + "\n";
                    }
                }
                if (!commands.empty()) {
                    lock.unlock();
                    if (!channel->send(commands)) fail(cannotWrite, FailKind::Link);
                    lock.lock();
                    continue;
                }
                wake.wait_for(lock, std::chrono::duration<double>(kDynamicPoll));
            }
        }
        auto kindOfFailure = [&] {
            std::lock_guard<std::mutex> lock(failMutex);
            return failKind;
        };
        // A link's failure leaves the process to end by itself (below);
        // any other failure, or the phase's stop, stops it at once.
        if (stop || (failed && kindOfFailure() != FailKind::Link)) channel->stop();
        reader.join();
        // The reader can fail after the look above (a session silent after
        // `end`, or one whose output ends first), and the phase can stop.
        // After end of file or a failed write the process has 5 s to exit
        // by itself, so that its status (ssh's 255, with its message: the
        // connection was lost) is known; otherwise, or after that, it is
        // stopped, not waited for, as it may never end by itself.
        if (stop || (failed && kindOfFailure() != FailKind::Link)) channel->stop();
        else if (failed && !channel->exited(5.0)) channel->stop();
        const ProcessResult r = channel->wait();
        // A lost connection: end of file or a failed write first, then ssh's
        // exit 255 with its own message in what the log gained during this
        // session (read now, before the cleanup's commands write there too).
        // A remote selfplay that died of a signal also makes ssh exit with
        // 255, but without such a message: selfplay's own failure.
        const FailKind kind = kindOfFailure();
        const bool lost = failed && (kind == FailKind::HookLost ||
                                     (kind == FailKind::Link && r.exitCode == 255 &&
                                      sshConnectionLostIn(logSince(log, logStart))));
        if (!failed && !stop && (!endSeen || r.exitCode != 0)) fail("selfplay " + brief(r));
        if (stop && !failed) {
            cleanupSession(*t, pattern, remoteJob, localJob);
            throw SliceCancelled();
        }
        if (failed) {
            // A network the binary refused (damaged on the machine since the
            // upload): forget it, so the next attempt uploads it again.
            if (lastLine(log).find("network") != std::string::npos) c.forgetNetworks(e.spec.machine, remoteNets);
            {
                std::lock_guard<std::mutex> lock(mutex);
                for (int i : queue->held(static_cast<int>(k))) {
                    queue->requeue(static_cast<int>(k), i);
                    if (takeover) c.pace_.ended(e.board, phaseId, i);
                    ++e.requeued;
                }
                unstartedChanged();
                sessionGone(k, false);
                wake.notify_all();
            }
            cleanupSession(*t, pattern, remoteJob, localJob);
            if (lost) throw ConnectionLost(e.spec.machine + ": " + failure);
            throw SliceError(e.spec.machine + ": " + failure);
        }
        {
            // Its AZSDs came before its end frame: nothing is left but in a bug.
            std::lock_guard<std::mutex> lock(mutex);
            sessionGone(k, true);
        }
        t->remove({remoteJob});
        std::filesystem::remove(localJob);
    }

    void cleanupSession(Transport& t, const std::string& pattern, const std::string& remoteJob,
                        const std::string& localJob) {
        try {
            t.setCommandTimeout(kCleanupTimeout);   // a dead machine must not hold this up
            t.killJob(pattern);
            t.remove({remoteJob});
        } catch (const std::exception&) {
        }
        std::error_code ec;
        std::filesystem::remove(localJob, ec);
    }

    void runEngine(size_t k) {
        try {
            if (engines[k].machine.local()) runLocal(k);
            else runRemote(k);
        } catch (...) {
            std::lock_guard<std::mutex> lock(mutex);
            engines[k].error = std::current_exception();
            stop = true;
            wake.notify_all();
        }
    }

    // The phase, its parts set (and workDir made, when an engine is
    // remote): every engine on its thread until every game is back, the
    // fallback engine joining once every listed engine has retired, and each
    // tail engine once tailMayJoin(). Returns
    // the reports of the engines that played, in queue order; throws the
    // first failure by engine order, SliceCancelled once cancel() was called.
    std::vector<SliceReport> run() {
        if (!playLocal || !streamGame) throw std::logic_error("DynamicPhase: a kind without playLocal or streamGame");
        if (anyRemote() && (jobBytes.empty() || networks.empty()))
            throw std::logic_error("DynamicPhase: a remote engine but no job or networks");
        std::map<std::string, std::set<std::string>> keep;
        for (size_t k = 0; k < engines.size(); ++k) {
            if (k == listed) continue;   // the fallback: set up if it joins
            Engine& e = engines[k];
            e.report.planned = e.report.engine = e.spec.name();
            e.report.dynamic = true;
            if (e.machine.local()) {
                e.report.fingerprint = c.fingerprintOf(e.spec);
                e.report.build = shortBuildId();
                continue;
            }
            for (const auto& network : networks)
                keep[e.spec.machine].insert(c.remoteDir(e.machine) + "/" + netFileName(network.second));
        }
        // Every remote machine's entry exists before any thread starts.
        for (auto& [alias, nets] : keep) c.startPhaseOn(alias, kind, nets);
        // The BLAS backend sets its environment once, with setenv, which is not
        // thread-safe: do that here, before any engine thread runs.
        for (const Engine& e : engines)
            if (e.machine.local() && e.spec.backend == "blas") {
                makeBackend("blas", 1);
                break;
            }
        std::vector<std::thread> threads;
        {
            std::unique_lock<std::mutex> lock(mutex);
            try {
                for (size_t k = 0; k < listed; ++k) threads.emplace_back([this, k] { runEngine(k); });
                // Until every game is back or the phase failed; the
                // fallback engine joins once every listed engine has retired,
                // a tail engine once it may (tailMayJoin). cancel() stops it
                // as a failure would (within a poll).
                while (!queue->done() && !stop) {
                    if (c.cancel_) {
                        stop = true;
                        break;
                    }
                    bool allRetired = !fallbackJoined;
                    for (size_t k = 0; k < listed && allRetired; ++k) allRetired = engines[k].retired;
                    if (allRetired) {
                        Engine& f = engines[listed];
                        f.active = true;
                        f.report.planned = f.report.engine = f.spec.name();
                        f.report.dynamic = true;
                        f.report.fingerprint = engineFingerprint(f.spec.backend);
                        f.report.build = shortBuildId();
                        joinQueue(listed);
                        fallbackJoined = true;
                        lock.unlock();
                        note("every engine retired; " + f.spec.name() + " plays the remaining games");
                        threads.emplace_back([this] { runEngine(listed); });
                        lock.lock();
                        continue;
                    }
                    if (tailMayJoin()) {
                        const size_t k = nextTail++;
                        joinQueue(k);
                        engines[k].active = true;
                        lock.unlock();
                        note(engines[k].spec.name() + " joins the " + scope + "'s tail");
                        threads.emplace_back([this, k] { runEngine(k); });
                        lock.lock();
                        continue;
                    }
                    wake.wait_for(lock, std::chrono::duration<double>(kDynamicPoll));
                }
            } catch (...) {
                stop = true;   // a thread could not start: stop the others, join them first
                engines[listed].error = std::current_exception();
            }
            wake.notify_all();
        }
        for (std::thread& t : threads) t.join();
        // The board outlives the phase: whatever copy of it is left there (a
        // failed or cancelled phase's) goes, so that none counts as pending.
        if (takeover)
            for (const Engine& e : engines)
                for (int i = 0; i < games; ++i) c.pace_.ended(e.board, phaseId, i);

        // The failure itself, by engine order, rather than the cancellations it caused.
        std::exception_ptr firstCancel;
        for (const Engine& e : engines) {
            if (!e.error) continue;
            try {
                std::rethrow_exception(e.error);
            } catch (const SliceCancelled&) {
                if (!firstCancel) firstCancel = e.error;
                continue;
            } catch (...) {
            }
            std::rethrow_exception(e.error);
        }
        if (firstCancel) std::rethrow_exception(firstCancel);
        if (!queue->done()) {
            if (c.cancel_) throw SliceCancelled();   // stopped before any engine noticed
            throw std::logic_error("playDynamic: games left unplayed");
        }

        if (takeover && queue->emptiedAt() >= 0) {
            int taken = 0;
            for (size_t k = 0; k < engines.size(); ++k)
                if (engines[k].active) taken += queue->takenOverBy(static_cast<int>(k));
            char text[160];
            std::snprintf(text, sizeof text, "tail %.0f min (no unstarted game from %.0f s; %d games taken over)",
                          std::max(0.0, lastBack - queue->emptiedAt()) / 60, queue->emptiedAt(), taken);
            note(text);
        }

        // Who played what.
        std::vector<SliceReport> reports;
        for (size_t k = 0; k < engines.size(); ++k) {
            Engine& e = engines[k];
            if (!e.active) continue;
            e.report.slice.engine = static_cast<int>(k);
            e.report.slice.count = queue->finishedBy(static_cast<int>(k));
            e.report.stats.seconds = e.first < 0 ? 0 : e.last - e.first;
            std::string note;
            if (e.failedSessions > 0)
                note = std::to_string(e.failedSessions) + " failed stream" + (e.failedSessions > 1 ? "s" : "") +
                       ", " + std::to_string(e.requeued) + " games requeued";
            if (e.readmissions > 0)
                note += std::string(note.empty() ? "" : "; ") + "readmitted " + std::to_string(e.readmissions) +
                        " time" + (e.readmissions > 1 ? "s" : "");
            if (e.retired) note += std::string(note.empty() ? "" : "; ") + "retired";
            if (!note.empty() && !e.why.empty()) note += ": " + e.why;
            if (k == listed) note = "fallback: every engine retired";
            if (tail(k)) note = "tail engine" + (note.empty() ? "" : "; " + note);
            const int took = queue->takenOverBy(static_cast<int>(k)), gave = queue->givenUpBy(static_cast<int>(k));
            if (took > 0 || gave > 0)
                note += std::string(note.empty() ? "" : "; ") + "took over " + std::to_string(took) + "; gave up " +
                        std::to_string(gave);
            e.report.note = note;
            reports.push_back(e.report);
        }
        return reports;
    }
};

std::vector<GameRecord> Coordinator::playDynamic(int g, const std::string& networkPath, const Network& net,
                                                 const SelfPlayConfig& sp, int games) {
    if (cancel_) throw SliceCancelled();
    DynamicPhase p(*this, kSelfPlayPhase, games, cfg_.selfplayEngines, probeForced(g));
    // The arena waves beside this phase see its unstarted games (the phase
    // updates the count) until it ends, however it ends.
    struct Unstarted {
        std::atomic<int>& count;
        ~Unstarted() { count = -1; }
    } unstarted{selfplayUnstarted_};
    selfplayUnstarted_ = p.queue->queued();
    p.label = "generation " + std::to_string(g);
    p.scope = "generation";
    char base[32];
    std::snprintf(base, sizeof base, "g%04d", g);
    p.sessionBase = base;
    p.gameFrame = 'G';
    p.progressEvery = 10LL * sp.mcts.simulations;

    // Remote machines: their work goes through this generation's work
    // directory, with one job for every session.
    char genDir[32];
    std::snprintf(genDir, sizeof genDir, "gen_%04d", g);
    p.workDir = (std::filesystem::path(runDir_) / "selfplay-work" / genDir).string();
    const bool anyRemote = p.anyRemote();
    if (anyRemote) {
        std::filesystem::remove_all(p.workDir);
        std::filesystem::create_directories(p.workDir);
        const uint64_t networkHash = fileHash(networkPath);
        p.networks = {{networkPath, networkHash}};
        SelfPlayJob job;
        job.seed = cfg_.seed;
        job.generation = g;
        job.first = 0;
        job.count = games;
        job.boardSize = cfg_.boardSize;
        job.sp = sp;
        job.networkFile = netFileName(networkHash);
        job.networkHash = networkHash;
        job.buildId = buildId();
        job.inferenceBatch = cfg_.inferenceBatch;
        p.jobBytes = serializeJob(job);
    }
    std::vector<GameRecord> records(static_cast<size_t>(games));
    p.playLocal = [&](size_t k, const EngineRun& run, SliceStats* stats) {
        DynamicPhase::QueueSource<GameSource, GameRecord> source(p, k, records);
        playSelfPlayQueue(net, sp, cfg_.seed, g, run, source, stats);
    };
    p.streamGame = [&](size_t k, StreamChecker& check, const std::string& payload) {
        StreamGame game = check.game(payload);
        const long long positions = game.late ? 0 : game.record.positions();
        return p.streamedBack(k, game.index, game.late, std::move(game.record), positions, game.evaluations,
                              records);
    };
    std::vector<SliceReport> reports = p.run();
    assignment_.assign(static_cast<size_t>(games), "");
    for (int i = 0; i < games; ++i)
        assignment_[static_cast<size_t>(i)] = p.engines[static_cast<size_t>(p.queue->playedBy(i))].spec.name();
    if (anyRemote) finishWorkDir(p.workDir, p.failed);
    reports_ = std::move(reports);
    return records;
}

void Coordinator::beginArena(int g) {
    arenaGeneration_ = g;
    arenaWave_ = 0;
    arenaReports_.clear();
}

std::vector<MatchResult> Coordinator::playArena(const std::vector<ArenaMatchSpec>& wave,
                                                const ArenaConfig& cfg) {
    if (cfg_.arenaEngines.empty())
        throw std::logic_error("Coordinator::playArena: arena_engines is empty (the default path)");
    if (cancel_) throw SliceCancelled();
    const int g = arenaGeneration_, w = ++arenaWave_;
    int total = 0;
    for (const ArenaMatchSpec& m : wave) {
        if (m.games < 2 || m.games % 2 != 0)
            throw std::invalid_argument("playMatch: games must be even and >= 2, got " +
                                        std::to_string(m.games));
        total += m.games;
    }
    if (wave.empty()) return {};
    // Every match checked as playMatches checks it, before any slice starts
    // (ranges of no games play nothing but are checked).
    {
        std::vector<ArenaGameRange> unplayed;
        for (const ArenaMatchSpec& m : wave) unplayed.push_back({m.a, m.b, m.seed, 0, 0});
        EngineRun check;
        check.backend = cfg_.backend;
        check.inferenceBatch = cfg_.inferenceBatch;
        playArenaGames(unplayed, cfg, check);
    }
    // Static: a slice per engine with a share. Dynamic: the same engines on
    // one queue of the wave's games.
    const bool dynamic = cfg_.arenaAllocation == "dynamic";
    std::vector<Slice> assigned;
    std::unique_ptr<DynamicPhase> phase;
    bool anyRemote = false;
    if (dynamic) {
        phase = std::make_unique<DynamicPhase>(*this, kArenaPhase, total, cfg_.arenaEngines,
                                               std::vector<std::string>{}, cfg_.arenaTailEngines);
        anyRemote = phase->anyRemote();
    } else {
        assigned = assignGames(cfg_.arenaEngines, total);
        for (const Slice& s : assigned)
            anyRemote = anyRemote ||
                        !hosts_.settings(cfg_.arenaEngines[static_cast<size_t>(s.engine)].machine).local();
    }
    char waveDir[48];
    std::snprintf(waveDir, sizeof waveDir, "gen_%04d_w%d", g, w);
    const std::string workDir = (std::filesystem::path(runDir_) / "arena-work" / waveDir).string();
    const std::string netDir = workDir + "/networks";
    // The wave's networks, in order of first appearance, each saved from
    // memory (a reference network in play is fitted to the run's shape, so
    // it is not its file) when a remote engine plays: path and fileHash.
    std::vector<const Network*> nets;
    for (const ArenaMatchSpec& m : wave)
        for (const ArenaPlayer* p : {&m.a, &m.b})
            if (p->net && std::find(nets.begin(), nets.end(), p->net) == nets.end()) nets.push_back(p->net);
    // The saved networks go whatever happens, a failed save included; the
    // logs stay as play()'s do.
    struct RemoveNetworks {
        std::string dir;
        ~RemoveNetworks() {
            std::error_code ec;
            if (!dir.empty()) std::filesystem::remove_all(dir, ec);
        }
    } removeNetworks{anyRemote ? netDir : ""};
    std::vector<std::pair<std::string, uint64_t>> files;
    if (anyRemote) {
        std::filesystem::remove_all(workDir);
        std::filesystem::create_directories(netDir);
        for (size_t i = 0; i < nets.size(); ++i) {
            const std::string path = netDir + "/wave_net_" + std::to_string(i) + ".azn";
            Network copy = *nets[i];
            saveNetwork(copy, path);
            files.push_back({path, fileHash(path)});
        }
    }

    ArenaConfig resolved = cfg;
    resolved.maxMoves = cfg.maxMoves > 0 ? cfg.maxMoves : defaultMaxMoves(cfg_.boardSize);
    // A remote job of `ranges`, naming only the networks they use: `used`
    // gets their indices into nets, in the job's order.
    auto arenaJob = [&](const std::vector<ArenaGameRange>& ranges, std::vector<size_t>& used) {
        ArenaJob job;
        job.boardSize = cfg_.boardSize;
        job.cfg = resolved;
        job.buildId = buildId();
        job.inferenceBatch = cfg_.inferenceBatch;
        auto seat = [&](const ArenaPlayer& p) {
            ArenaJobPlayer out;
            out.simulations = p.simulations;
            out.randomSymmetry = p.randomSymmetry;
            out.cPuct = p.cPuct;
            out.mctsBatch = p.mctsBatch;
            if (p.net) {
                const size_t i = static_cast<size_t>(std::find(nets.begin(), nets.end(), p.net) - nets.begin());
                auto at = std::find(used.begin(), used.end(), i);
                if (at == used.end()) {
                    used.push_back(i);
                    at = used.end() - 1;
                }
                out.network = static_cast<int>(at - used.begin());
            }
            return out;
        };
        for (const ArenaGameRange& r : ranges) job.ranges.push_back({seat(r.a), seat(r.b), r.seed, r.first, r.count});
        for (size_t i : used) job.networks.push_back({netFileName(files[i].second), files[i].second});
        return job;
    };
    std::vector<ArenaGameResult> games(static_cast<size_t>(total));
    std::vector<SliceReport> reports;
    bool failedAttempts = false;   // the wave keeps its logs
    if (dynamic) {
        // The wave as a dynamic phase: every session's job is the whole
        // wave (each match a full range) with every network of the wave.
        DynamicPhase& p = *phase;
        p.label = "generation " + std::to_string(g) + " arena wave " + std::to_string(w);
        p.scope = "wave";
        char base[48];
        std::snprintf(base, sizeof base, "arena_g%04d_w%d", g, w);
        p.sessionBase = base;
        p.gameFrame = 'A';
        p.progressEvery = 10LL * cfg.simulations;
        p.workDir = workDir;
        const std::vector<ArenaGameRange> ranges = waveSlice(wave, 0, total);
        if (anyRemote) {
            std::vector<size_t> used;
            p.jobBytes = serializeArenaJob(arenaJob(ranges, used));
            for (size_t i : used) p.networks.push_back(files[i]);
        }
        p.playLocal = [&](size_t k, const EngineRun& run, SliceStats* stats) {
            DynamicPhase::QueueSource<ArenaGameSource, ArenaGameResult> source(p, k, games);
            playArenaQueue(ranges, cfg, run, source, stats);
        };
        p.streamGame = [&](size_t k, StreamChecker& check, const std::string& payload) {
            StreamArenaGame game = check.arenaGame(payload);
            const long long positions = static_cast<long long>(game.result.moves.size());
            return p.streamedBack(k, game.index, game.late, std::move(game.result), positions, game.evaluations,
                                  games);
        };
        reports = p.run();
        // Each game was kept by wave index once (the queue and each
        // session's checker refuse it twice); who played it goes to
        // arena-games.csv.
        std::vector<std::string> engineOfGame(static_cast<size_t>(total));
        for (int i = 0; i < total; ++i) {
            const int k = p.queue->playedBy(i);
            if (k < 0) throw std::logic_error("arena game " + std::to_string(i) + " was not played");
            engineOfGame[static_cast<size_t>(i)] = p.engines[static_cast<size_t>(k)].spec.name();
        }
        std::filesystem::create_directories(runDir_);
        writeArenaGamesManifest(runDir_, g, w, engineOfGame);
        failedAttempts = p.failed;
    } else {
        const size_t n = assigned.size();
        std::vector<std::vector<ArenaGameResult>> results(n);
        std::vector<PhaseSlice> slices(n);
        for (size_t k = 0; k < n; ++k) {
            PhaseSlice& ps = slices[k];
            ps.engine = cfg_.arenaEngines[static_cast<size_t>(assigned[k].engine)];
            ps.slice = assigned[k];
            const std::vector<ArenaGameRange> ranges = waveSlice(wave, assigned[k].first, assigned[k].count);
            ps.playLocal = [&results, k, ranges, cfg](const EngineRun& run, SliceStats* stats) {
                results[k] = playArenaGames(ranges, cfg, run, stats);
            };
            if (hosts_.settings(ps.engine.machine).local()) continue;
            // The job: the slice's ranges, naming only the networks they use.
            std::vector<size_t> used;
            const ArenaJob job = arenaJob(ranges, used);
            for (size_t i : used) ps.remote.networks.push_back(files[i]);
            char base[64];
            std::snprintf(base, sizeof base, "arena_g%04d_w%d_%d", g, w, assigned[k].first);
            ps.remote.base = base;
            ps.remote.jobBytes = serializeArenaJob(job);
            const std::string jobBytes = ps.remote.jobBytes;
            ps.remote.accept = [&results, k, jobBytes](const std::string& path, SliceReport& report) {
                ArenaSliceResult result = readArenaResult(path, jobBytes, buildId());
                report.fingerprint = result.fingerprint;
                report.build = shortOf(result.buildId);
                report.stats = result.stats;
                results[k] = std::move(result.games);
            };
        }
        std::atomic<bool> failed{false};
        reports = runSlices(g, kArenaPhase, slices, cfg_.arenaEngines, workDir,
                            "arena wave " + std::to_string(w) + " games", failed);
        failedAttempts = failed;

        // Merge by wave index, each filled exactly once.
        std::vector<char> filled(static_cast<size_t>(total), 0);
        for (size_t k = 0; k < n; ++k) {
            if (results[k].size() != static_cast<size_t>(assigned[k].count))
                throw std::logic_error("arena slice of " + reports[k].engine +
                                       " returned the wrong number of games");
            for (int j = 0; j < assigned[k].count; ++j) {
                const size_t i = static_cast<size_t>(assigned[k].first + j);
                if (i >= games.size() || filled[i])
                    throw std::logic_error("arena game " + std::to_string(i) + " assigned twice or out of range");
                filled[i] = 1;
                games[i] = std::move(results[k][static_cast<size_t>(j)]);
            }
        }
        for (size_t i = 0; i < filled.size(); ++i)
            if (!filled[i]) throw std::logic_error("arena game " + std::to_string(i) + " was not played");
    }
    // Each match's result from its games in index order.
    std::vector<MatchResult> out;
    size_t at = 0;
    for (const ArenaMatchSpec& m : wave) {
        const auto from = games.begin() + static_cast<std::ptrdiff_t>(at);
        out.push_back(matchResult(std::vector<ArenaGameResult>(from, from + m.games)));
        at += static_cast<size_t>(m.games);
    }
    arenaGames_ = std::move(games);
    if (anyRemote) {
        std::error_code ec;
        std::filesystem::remove_all(netDir, ec);
        finishWorkDir(workDir, failedAttempts);
        // arena-work itself, once its last wave directory is gone.
        if (std::filesystem::is_empty(std::filesystem::path(workDir).parent_path(), ec))
            std::filesystem::remove(std::filesystem::path(workDir).parent_path(), ec);
    }
    for (SliceReport& r : reports) {
        r.wave = w;
        arenaReports_.push_back(r);
    }
    return out;
}

int arenaWaveNetworks(const Config& cfg) {
    if (!cfg.arenaLadder) return 2;   // the gating match only: the new network and the best
    const int calibration = 1 + static_cast<int>(cfg.referenceNetworks.size());
    const int round = 3 + cfg.arenaOpponents + (cfg.gating ? 1 : 0);
    return std::max(calibration, round);
}

bool sshConnectionLostIn(const std::string& text) {
    static const char* const prefixes[] = {"Read from remote host ", "client_loop: ", "Timeout, server "};
    std::istringstream in(text);
    for (std::string line; std::getline(in, line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        for (const char* prefix : prefixes)
            if (line.rfind(prefix, 0) == 0) return true;
        if (line.rfind("Connection to ", 0) == 0 && line.find(" closed by remote host") != std::string::npos)
            return true;
    }
    return false;
}

std::string runIdOf(const std::string& runDir) {
    namespace fs = std::filesystem;
    const fs::path absolute = fs::absolute(runDir).lexically_normal();
    std::string name = absolute.filename().string();
    if (name.empty()) name = absolute.parent_path().filename().string();   // a trailing '/'
    for (char& c : name)
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
              c == '_' || c == '.' || c == '-'))
            c = '_';
    if (name.empty() || name[0] == '-' || name[0] == '.') name = "run" + name;
    char hash[24];
    std::snprintf(hash, sizeof hash, "%016llx",
                  static_cast<unsigned long long>(fnv1a64(absolute.string())));
    return name + "-" + hash;
}

// ---- transports ----------------------------------------------------------------


std::vector<std::string> sshArgv(const MachineSettings& machine,
                                 const std::vector<std::string>& args) {
    requireSafe(safeWord(machine.exe), "exe", machine.exe);
    std::vector<std::string> words = {"nice", "-n", std::to_string(machine.nice), machine.exe};
    words.insert(words.end(), args.begin(), args.end());
    return sshCommand(machine, words);
}

std::vector<std::string> scpArgv(const MachineSettings& machine, const std::string& local,
                                 const std::string& remote, bool upload) {
    requireSafe(safeWord(machine.ssh), "ssh target", machine.ssh);
    requireSafe(safeWord(remote), "remote path", remote);
    // The local path never reaches a shell, so any characters are fine;
    // absolute, so neither a ':' (read as host:path) nor a '-' can mislead scp.
    const std::string here = std::filesystem::absolute(local).string();
    const std::string far = machine.ssh + ":" + remote;
    std::vector<std::string> argv = {"scp", "-q", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"};
    argv.push_back(upload ? here : far);
    argv.push_back(upload ? far : here);
    return argv;
}

SshTransport::SshTransport(MachineSettings machine, std::string log)
    : m_(std::move(machine)), log_(std::move(log)) {}

// The failure and the last line scp or ssh wrote about it.
// The failure as messages give it: no ssh or scp output, which can name
// hosts and addresses; that stays in the log.
std::string SshTransport::why(const ProcessResult& r) const { return brief(r); }

ProcessResult SshTransport::command(const std::vector<std::string>& words, double timeout) {
    return runProcess(sshCommand(m_, words), log_, timeout);
}

void SshTransport::upload(const std::string& local, const std::string& remote) {
    const ProcessResult dir = command({"mkdir", "-p", parentOf(remote)}, commandTimeout_);
    if (dir.exitCode != 0)
        throw SliceError(m_.alias + ": cannot create the work directory (ssh " + why(dir) + ")");
    // To a temporary name, then renamed: a cut upload never leaves a
    // partial file under the final name (only, at worst, a .part file).
    const std::string part = partName(remote);
    const ProcessResult copy = runProcess(scpArgv(m_, local, part, true), log_, kTransferTimeout);
    if (copy.exitCode != 0)
        throw SliceError(m_.alias + ": upload of " + fileName(remote) + " failed (scp " +
                         why(copy) + ")");
    const ProcessResult move = command({"mv", "-f", part, remote}, commandTimeout_);
    if (move.exitCode != 0)
        throw SliceError(m_.alias + ": cannot rename " + fileName(part) + " (ssh " + why(move) +
                         ")");
}

bool SshTransport::exists(const std::string& remote) {
    const ProcessResult r = command({"test", "-f", remote}, commandTimeout_);
    if (r.exitCode == 0) return true;
    if (r.exitCode == 1) return false;
    throw SliceError(m_.alias + ": cannot reach the machine (ssh " + why(r) + ")");
}

std::vector<std::string> SshTransport::list(const std::string& remoteDir) {
    static std::atomic<unsigned long> counter{0};
    const std::string name = "azgo_ls_" + std::to_string(getpid()) + "_" + std::to_string(++counter);
    const std::string out = (std::filesystem::temp_directory_path() / name).string();
    std::vector<std::string> names;
    const ProcessResult r =
        runProcess(sshCommand(m_, {"ls", "-1A", remoteDir}), out, commandTimeout_);
    if (r.exitCode == 0) {
        std::ifstream in(out, std::ios::binary);
        for (std::string line; std::getline(in, line);)
            if (!line.empty()) names.push_back(line);
    }
    std::filesystem::remove(out);
    if (r.exitCode == 255 || !r.error.empty())
        throw SliceError(m_.alias + ": cannot reach the machine (ssh " + brief(r) + ")");
    return names;   // another exit: no such directory yet, nothing in it
}

ProcessResult SshTransport::run(const std::vector<std::string>& args, const std::string& log,
                                double timeout, const std::atomic<bool>* cancel) {
    ProcessOptions options;
    options.log = log;
    options.timeout = timeout;
    options.cancel = cancel;
    options.holdStdin = true;   // ssh forwards its end of file to the remote selfplay
    return runProcess(sshArgv(m_, args), options);
}

void SshTransport::download(const std::string& remote, const std::string& local) {
    const ProcessResult copy =
        runProcess(scpArgv(m_, local, remote, false), log_, kTransferTimeout);
    if (copy.exitCode != 0)
        throw SliceError(m_.alias + ": download of " + fileName(remote) + " failed (scp " +
                         why(copy) + ")");
}

std::unique_ptr<StreamChannel> SshTransport::openStream(const std::vector<std::string>& args,
                                                      const std::string& log) {
    // ssh forwards stdin and stdout byte for byte, and its end of file;
    // its own messages and the remote's stderr go to the log.
    return std::make_unique<ChildProcess>(sshArgv(m_, args), log);
}

void SshTransport::remove(const std::vector<std::string>& remote) {
    if (remote.empty()) return;
    std::vector<std::string> words = {"rm", "-f"};
    words.insert(words.end(), remote.begin(), remote.end());
    const ProcessResult r = command(words, commandTimeout_);
    if (r.exitCode != 0)
        throw SliceError(m_.alias + ": cannot remove work files (ssh " + why(r) + ")");
}

bool SshTransport::reachable() {
    std::vector<std::string> argv = sshCommand(m_, {"true"});
    // Before the usual ConnectTimeout=10: ssh takes an option's first value.
    argv.insert(argv.begin() + 1, {"-o", "ConnectTimeout=3"});
    return runProcess(argv, log_, 15).exitCode == 0;
}

void SshTransport::removeDirIfEmpty(const std::string& remoteDir) {
    command({"rmdir", remoteDir}, commandTimeout_);   // fails, harmlessly, unless empty
}

void SshTransport::killJob(const std::string& pattern) {
    command({"pkill", "-f", pattern}, commandTimeout_);   // best effort; 1 = nothing matched
}

SubprocessTransport::SubprocessTransport(MachineSettings machine) : m_(std::move(machine)) {}

void SubprocessTransport::upload(const std::string& local, const std::string& remote) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path to = expandHome(remote);
    const fs::path part = partName(to.string());
    fs::create_directories(to.parent_path(), ec);
    if (!ec) fs::copy_file(local, part, fs::copy_options::overwrite_existing, ec);
    if (!ec) fs::rename(part, to, ec);   // atomic: never a partial file under the final name
    if (ec)
        throw SliceError(m_.alias + ": upload of " + fileName(remote) + " failed: " + ec.message());
}

bool SubprocessTransport::exists(const std::string& remote) {
    return std::filesystem::is_regular_file(expandHome(remote));
}

std::vector<std::string> SubprocessTransport::list(const std::string& remoteDir) {
    std::vector<std::string> names;
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(expandHome(remoteDir), ec))
        if (entry.is_regular_file()) names.push_back(entry.path().filename().string());
    return names;
}

ProcessResult SubprocessTransport::run(const std::vector<std::string>& args, const std::string& log,
                                       double timeout, const std::atomic<bool>* cancel) {
    std::vector<std::string> argv;
    if (m_.nice > 0) argv = {"nice", "-n", std::to_string(m_.nice)};
    argv.push_back(expandHome(m_.exe));
    for (const std::string& a : args) argv.push_back(a[0] == '~' ? expandHome(a) : a);
    ProcessOptions options;
    options.log = log;
    options.timeout = timeout;
    options.cancel = cancel;
    options.holdStdin = true;
    return runProcess(argv, options);
}

void SubprocessTransport::download(const std::string& remote, const std::string& local) {
    std::error_code ec;
    std::filesystem::copy_file(expandHome(remote), local,
                               std::filesystem::copy_options::overwrite_existing, ec);
    if (ec)
        throw SliceError(m_.alias + ": download of " + fileName(remote) + " failed: " +
                         ec.message());
}

std::unique_ptr<StreamChannel> SubprocessTransport::openStream(const std::vector<std::string>& args,
                                                             const std::string& log) {
    std::vector<std::string> argv;
    if (m_.nice > 0) argv = {"nice", "-n", std::to_string(m_.nice)};
    argv.push_back(expandHome(m_.exe));
    for (const std::string& a : args) argv.push_back(a[0] == '~' ? expandHome(a) : a);
    return std::make_unique<ChildProcess>(argv, log);
}

void SubprocessTransport::remove(const std::vector<std::string>& remote) {
    for (const std::string& r : remote) {
        std::error_code ec;
        std::filesystem::remove(expandHome(r), ec);
    }
}

bool SubprocessTransport::reachable() {
    return access(expandHome(m_.exe).c_str(), X_OK) == 0;
}

void SubprocessTransport::removeDirIfEmpty(const std::string& remoteDir) {
    std::error_code ec;
    if (std::filesystem::is_empty(expandHome(remoteDir), ec) && !ec)
        std::filesystem::remove(expandHome(remoteDir), ec);
}

void SubprocessTransport::killJob(const std::string& pattern) {
    runProcess({"pkill", "-f", pattern}, "", commandTimeout_);   // best effort
}

ProcessResult InProcessTransport::run(const std::vector<std::string>& given, const std::string& log,
                                      double timeout, const std::atomic<bool>* cancel) {
    (void)timeout;
    (void)cancel;
    // The app's flag for a held stdin; a call has no stdin to watch.
    std::vector<std::string> args;
    for (const std::string& a : given)
        if (a != "--exit-on-stdin-eof") args.push_back(a);
    // What the binary answers to --version and --fingerprint, for preflight.
    auto append = [&](const std::string& text) {
        if (log.empty()) return;
        std::ofstream out(log, std::ios::app | std::ios::binary);
        out << text;
    };
    ProcessResult answer;
    if (args == std::vector<std::string>{"--version"}) {
        append("selfplay " + shortBuildId() + " (" + buildOptions() + ")\nbuild " + buildId() +
               "\n");
        answer.exitCode = 0;
        return answer;
    }
    if (args.size() == 3 && args[0] == "--fingerprint" && args[1] == "--backend") {
        try {
            append(engineFingerprint(args[2]) + "\n");
            answer.exitCode = 0;
        } catch (const std::exception& e) {
            append(std::string("selfplay: ") + e.what() + "\n");
            answer.exitCode = 1;
        }
        return answer;
    }
    std::map<std::string, std::string> options;
    for (size_t i = 0; i + 1 < args.size(); i += 2) options[args[i]] = expandHome(args[i + 1]);
    ProcessResult result;
    if (args.size() % 2 != 0 || !options.count("--job") || !options.count("--out") ||
        !options.count("--backend")) {
        result.exitCode = 2;
        return result;
    }
    std::ostringstream err;
    auto number = [&](const char* key) {
        return options.count(key) ? std::atoi(options[key].c_str()) : 0;
    };
    result.exitCode = runJob(options["--job"], options["--out"], options["--backend"],
                             number("--workers"), number("--inference-batch"), err);
    if (!log.empty()) {
        std::ofstream out(log, std::ios::app | std::ios::binary);
        out << err.str();
    }
    return result;
}

namespace {

// InProcessTransport's stream: runStreamJob on a thread, its stdin and
// stdout two pipes, its stderr appended to the log when it ends.
class InProcessChannel : public StreamChannel {
public:
    InProcessChannel(std::map<std::string, std::string> options, std::string log, double evaluationDelay)
        : log_(std::move(log)) {
        if (pipe(toChild_) != 0 || pipe(fromChild_) != 0)
            throw std::runtime_error("InProcessChannel: pipe failed");
        auto number = [&](const char* key) {
            return options.count(key) ? std::atoi(options[key].c_str()) : 0;
        };
        const std::string job = options["--job"], backend = options["--backend"];
        const int workers = number("--workers"), batch = number("--inference-batch");
        thread_ = std::thread([this, job, backend, workers, batch, evaluationDelay] {
            std::ostringstream err;
            status_ = runStreamJob(job, backend, workers, batch, toChild_[0], fromChild_[1], err, evaluationDelay);
            if (!log_.empty()) {
                std::ofstream out(log_, std::ios::app | std::ios::binary);
                out << err.str();
            }
            close(fromChild_[1]);   // our reader's end of file
            finished_ = true;       // after everything wait() joins on
        });
    }
    ~InProcessChannel() override {
        stop();
        wait();
        close(fromChild_[0]);
        close(toChild_[0]);
    }
    bool send(const std::string& text) override {
        std::lock_guard<std::mutex> lock(mutex_);
        return toChild_[1] >= 0 && writeAll(toChild_[1], text);
    }
    long receive(char* buf, size_t size, double timeoutSeconds) override {
        pollfd p{fromChild_[0], POLLIN, 0};
        const int ready = poll(&p, 1, static_cast<int>(std::max(0.0, timeoutSeconds) * 1000));
        if (ready <= 0) return -1;
        const ssize_t got = read(fromChild_[0], buf, size);
        return got < 0 ? 0 : static_cast<long>(got);
    }
    void stop() override {
        std::lock_guard<std::mutex> lock(mutex_);
        if (toChild_[1] >= 0) close(toChild_[1]);   // end of file: it stops at once
        toChild_[1] = -1;
        stopped_ = true;
    }
    ProcessResult wait() override {
        if (thread_.joinable()) {
            // Whatever it still writes is read and dropped, so it can end.
            char buf[4096];
            while (read(fromChild_[0], buf, sizeof buf) > 0) {
            }
            thread_.join();
        }
        ProcessResult r;
        r.exitCode = stopped_ ? -1 : status_.load();
        r.cancelled = stopped_;
        return r;
    }
    bool exited(double timeoutSeconds) override {
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::milliseconds(static_cast<long>(std::max(0.0, timeoutSeconds) * 1000));
        while (!finished_) {
            if (std::chrono::steady_clock::now() >= deadline) return false;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        return true;
    }
private:
    int toChild_[2] = {-1, -1}, fromChild_[2] = {-1, -1};
    std::string log_;
    std::thread thread_;
    std::mutex mutex_;
    std::atomic<int> status_{-1};
    std::atomic<bool> finished_{false};   // status_ is set
    std::atomic<bool> stopped_{false};
};

} // namespace

std::unique_ptr<StreamChannel> InProcessTransport::openStream(const std::vector<std::string>& args,
                                                            const std::string& log) {
    std::map<std::string, std::string> options;
    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--stream") continue;
        if (i + 1 < args.size()) {
            options[args[i]] = expandHome(args[i + 1]);
            ++i;
        }
    }
    // distributed_probe::slowEngine: this machine's engine of that backend.
    const double delay = probeSlowEngine(m_.alias + "/" + options["--backend"]);
    return std::make_unique<InProcessChannel>(options, log, delay);
}

std::unique_ptr<Transport> makeTransport(const MachineSettings& machine, const std::string& log) {
    if (machine.ssh.empty()) return std::make_unique<SubprocessTransport>(machine);
    return std::make_unique<SshTransport>(machine, log);
}

std::string manifestPath(const std::string& runDir) {
    return (std::filesystem::path(runDir) / "selfplay-engines.csv").string();
}

std::string arenaManifestPath(const std::string& runDir) {
    return (std::filesystem::path(runDir) / "arena-engines.csv").string();
}

namespace {

// A manifest's header and its rows of generations before g; *dropped
// counts the others. With wave > 0 (a manifest whose second column is the
// wave), generation g's rows of earlier waves stay too.
std::string manifestBefore(const std::string& path, const char* header, int g, int* dropped = nullptr,
                           int wave = 0) {
    std::string out = header;
    std::ifstream in(path, std::ios::binary);
    if (in) {
        std::string line;
        std::getline(in, line);   // the header
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            // Earlier generations stay; g and later (a redone or abandoned
            // generation) go.
            const int generation = std::atoi(line.c_str());
            const size_t comma = line.find(',');
            const bool earlierWave = wave > 0 && generation == g && comma != std::string::npos &&
                                     std::atoi(line.c_str() + comma + 1) < wave;
            if (generation < g || earlierWave) out += line + "\n";
            else if (dropped) ++*dropped;
        }
    }
    return out;
}

void pruneManifestFile(const std::string& path, const char* header, int g) {
    if (!std::filesystem::exists(path)) return;
    int dropped = 0;
    const std::string kept = manifestBefore(path, header, g, &dropped);
    if (dropped > 0) writeFileAtomically(path, kept);
}

// A report's columns from planned on: planned, engine, fingerprint, build,
// seconds, positions, evaluations, note.
std::string reportColumns(const SliceReport& r) {
    char numbers[96];
    std::snprintf(numbers, sizeof numbers, "%.1f,%lld,%lld", r.stats.seconds, r.stats.positions,
                  r.stats.evaluations);
    return csvField(r.planned) + "," + csvField(r.engine) + "," + csvField(r.fingerprint, true) + "," +
           csvField(r.build) + "," + numbers + "," + csvField(r.note);
}

} // namespace

void pruneManifest(const std::string& runDir, int g) {
    pruneManifestFile(manifestPath(runDir), kManifestHeader, g);
}

void pruneArenaManifest(const std::string& runDir, int g) {
    pruneManifestFile(arenaManifestPath(runDir), kArenaManifestHeader, g);
}

void writeManifest(const std::string& runDir, int g, const std::vector<SliceReport>& reports) {
    std::string out = manifestBefore(manifestPath(runDir), kManifestHeader, g);
    for (const SliceReport& r : reports)
        out += std::to_string(g) + "," + (r.dynamic ? std::string() : std::to_string(r.slice.first)) + "," +
               std::to_string(r.slice.count) + "," + reportColumns(r) + "\n";
    writeFileAtomically(manifestPath(runDir), out);
}

std::string gamesManifestPath(const std::string& runDir) {
    return (std::filesystem::path(runDir) / "selfplay-games.csv").string();
}

void writeGamesManifest(const std::string& runDir, int g, const std::vector<std::string>& assignment) {
    std::string out = manifestBefore(gamesManifestPath(runDir), kGamesManifestHeader, g);
    for (size_t i = 0; i < assignment.size(); ++i)
        out += std::to_string(g) + "," + std::to_string(i) + "," + csvField(assignment[i]) + "\n";
    writeFileAtomically(gamesManifestPath(runDir), out);
}

void pruneGamesManifest(const std::string& runDir, int g) {
    pruneManifestFile(gamesManifestPath(runDir), kGamesManifestHeader, g);
}

std::string arenaGamesManifestPath(const std::string& runDir) {
    return (std::filesystem::path(runDir) / "arena-games.csv").string();
}

void writeArenaGamesManifest(const std::string& runDir, int g, int wave,
                             const std::vector<std::string>& engineOfGame) {
    std::string out = manifestBefore(arenaGamesManifestPath(runDir), kArenaGamesManifestHeader, g, nullptr, wave);
    for (size_t i = 0; i < engineOfGame.size(); ++i)
        out += std::to_string(g) + "," + std::to_string(wave) + "," + std::to_string(i) + "," +
               csvField(engineOfGame[i]) + "\n";
    writeFileAtomically(arenaGamesManifestPath(runDir), out);
}

void pruneArenaGamesManifest(const std::string& runDir, int g) {
    pruneManifestFile(arenaGamesManifestPath(runDir), kArenaGamesManifestHeader, g);
}

void writeArenaManifest(const std::string& runDir, int g, const std::vector<SliceReport>& reports) {
    std::string out = manifestBefore(arenaManifestPath(runDir), kArenaManifestHeader, g);
    for (const SliceReport& r : reports)
        out += std::to_string(g) + "," + std::to_string(r.wave) + "," +
               (r.dynamic ? std::string() : std::to_string(r.slice.first)) + "," + std::to_string(r.slice.count) +
               "," + reportColumns(r) + "\n";
    writeFileAtomically(arenaManifestPath(runDir), out);
}

std::string enginesLine(const std::vector<SliceReport>& reports, const std::string& label) {
    std::string out = label + ":";
    for (size_t k = 0; k < reports.size(); ++k) {
        const SliceReport& r = reports[k];
        const double rate =
            r.stats.seconds > 0 ? r.stats.evaluations / r.stats.seconds / 1000.0 : 0.0;
        char item[64];
        std::snprintf(item, sizeof item, " %d %.0fs %.1fk%s", r.slice.count, r.stats.seconds, rate,
                      k == 0 ? " ev/s" : "");
        out += (k == 0 ? " " : " | ") + r.engine + item;
    }
    return out;
}

namespace distributed_probe {
void setRemoteBuildId(const std::string& id) {
    std::lock_guard<std::mutex> lock(gProbeMutex);
    gRemoteBuild = id;
}
void delaySlice(const std::string& engine, double seconds) {
    std::lock_guard<std::mutex> lock(gProbeMutex);
    gDelays[engine] = seconds;
}
void useInProcessTransport(bool on) {
    std::lock_guard<std::mutex> lock(gProbeMutex);
    gInProcess = on;
}
void failSlice(const std::string& engine, int times, Fail mode) {
    std::lock_guard<std::mutex> lock(gProbeMutex);
    gFailures[engine] = {times, mode};
}
void failSession(const std::string& engine, int times, int afterGames, bool connectionLost) {
    std::lock_guard<std::mutex> lock(gProbeMutex);
    std::deque<ProbeSession>& hooked = gSessionFailures[engine];
    for (int i = 0; i < times; ++i) hooked.push_back({afterGames, connectionLost});
}
void forceAssignment(int g, const std::vector<std::string>& engineOfGame) {
    std::lock_guard<std::mutex> lock(gProbeMutex);
    gForced[g] = engineOfGame;
}
void endTimeout(double seconds) {
    std::lock_guard<std::mutex> lock(gProbeMutex);
    gEndTimeout = seconds;
}
void readmitSeconds(double seconds) {
    std::lock_guard<std::mutex> lock(gProbeMutex);
    gReadmitSeconds = seconds;
}
void slowProbe(const std::string& engine, double seconds) {
    std::lock_guard<std::mutex> lock(gProbeMutex);
    gSlowProbes[engine] = seconds;
}
void slowEngine(const std::string& engine, double secondsPerEvaluation) {
    std::lock_guard<std::mutex> lock(gProbeMutex);
    gSlowEngines[engine] = secondsPerEvaluation;
}
void selfplayUnstarted(int games) {
    std::lock_guard<std::mutex> lock(gProbeMutex);
    gSelfplayUnstartedSet = true;
    gSelfplayUnstarted = games;
}
void reset() {
    std::lock_guard<std::mutex> lock(gProbeMutex);
    gFailures.clear();
    gSlowEngines.clear();
    gSelfplayUnstartedSet = false;
    gSelfplayUnstarted = -1;
    gReadmitSeconds = -1;
    gSlowProbes.clear();
    gSessionFailures.clear();
    gForced.clear();
    gEndTimeout = kEndTimeout;
    gRemoteBuild.clear();
    gDelays.clear();
    gInProcess = false;
}
} // namespace distributed_probe

} // namespace azgo

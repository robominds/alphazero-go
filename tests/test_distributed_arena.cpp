// The distributed arena, tested on one machine: the arena job and result
// files and how a result is verified by replaying its games, the selfplay
// app playing an arena job (in process and as the real binary), and the
// coordinator playing an arena wave's slices on several engines, merged
// back by game index into exactly the results playMatches gives; and the
// same with arena_allocation = dynamic, a wave's games streamed from one
// queue, with its failures, fallback, readmission and manifests, and the
// tail engines that join such a wave at its tail (tail_takeover).
//
// Mark Castelluccio, with assistance from Claude (Anthropic).
#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>
#include "azgo/arena.hpp"
#include "azgo/arena_slice.hpp"
#include "azgo/backend.hpp"
#include "azgo/build_info.hpp"
#include "azgo/checkpoint.hpp"
#include "azgo/config.hpp"
#include "azgo/coordinator.hpp"
#include "azgo/engines.hpp"
#include "azgo/game.hpp"
#include "azgo/network.hpp"
#include "azgo/run_state.hpp"
#include "azgo/selfplay_slice.hpp"
#include "azgo/subprocess.hpp"

using namespace azgo;
namespace fs = std::filesystem;

static bool contains(const std::string& s, const std::string& part) {
    return s.find(part) != std::string::npos;
}

static std::string readText(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

static void writeText(const std::string& path, const std::string& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << bytes;
    assert(out);
}

static NetConfig tinyNet() {
    NetConfig c;
    c.boardSize = 5;
    c.history = 2;
    c.blocks = 1;
    c.filters = 4;
    c.valueHidden = 8;
    return c;
}

static ArenaConfig tinyArena() {
    ArenaConfig c;
    c.simulations = 8;
    c.mctsBatch = 4;
    c.cPuct = 1.25f;
    c.temperatureMoves = 2;
    c.komi = 7.5f;
    c.maxMoves = 50;
    return c;
}

static bool sameGames(const std::vector<ArenaGameResult>& x, const std::vector<ArenaGameResult>& y) {
    if (x.size() != y.size()) return false;
    for (size_t k = 0; k < x.size(); ++k)
        if (std::memcmp(&x[k].scoreA, &y[k].scoreA, sizeof(double)) != 0 || x[k].moves != y[k].moves)
            return false;
    return true;
}

static bool sameResult(const MatchResult& x, const MatchResult& y) {
    return x.games == y.games && x.scoreA == y.scoreA && x.winsA == y.winsA && x.winsB == y.winsB &&
           x.draws == y.draws && x.distinctGames == y.distinctGames;
}

// A directory with two networks saved as a remote would hold them, and an
// arena job over them: games 3-5 of a match a vs b, a vs a bot (a with
// overrides), and b vs a with random symmetry on one side.
struct ArenaWork {
    fs::path dir;
    std::string jobPath, outPath, jobBytes;
    ArenaJob job;
    std::unique_ptr<Network> a, b;
    explicit ArenaWork(const std::string& name)
        : dir(fs::temp_directory_path() / ("azgo_test_arena_work_" + std::to_string(getpid()) + "_" + name)) {
        fs::remove_all(dir);
        fs::create_directories(dir);
        a = std::make_unique<Network>(tinyNet(), 41);
        b = std::make_unique<Network>(tinyNet(), 42);
        saveNetwork(*a, (dir / "net_a.azn").string());
        saveNetwork(*b, (dir / "net_b.azn").string());
        job.boardSize = 5;
        job.cfg = tinyArena();
        job.networks = {{"net_a.azn", fileHash((dir / "net_a.azn").string())},
                        {"net_b.azn", fileHash((dir / "net_b.azn").string())}};
        ArenaJobPlayer pa{0}, pb{1}, bot{-1, 6}, special{0, 12, false, 2.0f, 2}, symmetric{1, 0, true};
        job.ranges = {{pa, pb, 501, 3, 3}, {special, bot, 502, 0, 2}, {symmetric, pa, 503, 1, 1}};
        job.buildId = buildId();
        job.inferenceBatch = 64;
        writeJob();
        outPath = (dir / "arena.result").string();
    }
    void writeJob() {
        jobBytes = serializeArenaJob(job);
        jobPath = (dir / "arena_g0002_w1_0_a1.job").string();
        writeText(jobPath, jobBytes);
    }
    // The job's ranges with the in-memory networks.
    std::vector<ArenaGameRange> ranges() const {
        auto player = [&](const ArenaJobPlayer& p) {
            ArenaPlayer out;
            out.net = p.network == 0 ? a.get() : p.network == 1 ? b.get() : nullptr;
            out.simulations = p.simulations;
            out.randomSymmetry = p.randomSymmetry;
            out.cPuct = p.cPuct;
            out.mctsBatch = p.mctsBatch;
            return out;
        };
        std::vector<ArenaGameRange> out;
        for (const ArenaJobRange& r : job.ranges) out.push_back({player(r.a), player(r.b), r.seed, r.first, r.count});
        return out;
    }
    ~ArenaWork() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

// ---- job and result files --------------------------------------------------------

static std::string jobError(const std::string& bytes) {
    try {
        parseArenaJob(bytes);
    } catch (const SliceError& e) {
        return e.what();
    }
    return "accepted";
}

static void test_arena_job_round_trip() {
    ArenaWork work("job");
    ArenaJob job = work.job;
    job.cfg.randomSymmetry = true;
    job.cfg.komi = -0.5f;
    const std::string bytes = serializeArenaJob(job);
    assert(bytes.compare(0, 4, "AZAJ") == 0 && isArenaJob(bytes) && !isArenaJob("AZSJ" + bytes.substr(4)));
    const ArenaJob back = parseArenaJob(bytes);
    assert(back.boardSize == job.boardSize && back.cfg.simulations == job.cfg.simulations &&
           back.cfg.mctsBatch == job.cfg.mctsBatch && back.cfg.temperatureMoves == job.cfg.temperatureMoves &&
           back.cfg.maxMoves == job.cfg.maxMoves && back.cfg.randomSymmetry);
    assert(std::memcmp(&back.cfg.cPuct, &job.cfg.cPuct, 4) == 0 && std::memcmp(&back.cfg.komi, &job.cfg.komi, 4) == 0);
    assert(back.networks.size() == 2 && back.networks[1].file == "net_b.azn" &&
           back.networks[1].hash == job.networks[1].hash);
    assert(back.ranges.size() == 3 && back.games() == 6);
    const ArenaJobRange& r = back.ranges[1];
    assert(r.a.network == 0 && r.a.simulations == 12 && r.a.mctsBatch == 2 && r.a.cPuct == 2.0f);
    assert(r.b.network == -1 && r.b.simulations == 6 && r.seed == 502 && r.first == 0 && r.count == 2);
    assert(back.ranges[2].a.randomSymmetry && !back.ranges[2].b.randomSymmetry);
    assert(back.buildId == job.buildId && back.inferenceBatch == 64);
    assert(serializeArenaJob(back) == bytes);

    // A damaged or impossible job is refused, naming the defect.
    assert(contains(jobError("AZSJ" + bytes.substr(4)), "magic"));
    assert(contains(jobError(bytes.substr(0, 10)), "truncated"));
    std::string flipped = bytes;
    flipped[30] ^= 1;
    assert(contains(jobError(flipped), "checksum"));
    auto variant = [&](const std::function<void(ArenaJob&)>& change) {
        ArenaJob j = work.job;
        change(j);
        return jobError(serializeArenaJob(j));
    };
    assert(contains(variant([](ArenaJob& j) { j.cfg.maxMoves = 0; }), "max_moves"));
    assert(contains(variant([](ArenaJob& j) { j.cfg.simulations = 0; }), "search settings"));
    assert(contains(variant([](ArenaJob& j) { j.cfg.cPuct = 0; }), "search settings"));
    assert(contains(variant([](ArenaJob& j) { j.boardSize = 1; }), "board size"));
    assert(contains(variant([](ArenaJob& j) { j.networks[0].file = "../net.azn"; }), "file name"));
    assert(contains(variant([](ArenaJob& j) { j.ranges[0].b.network = 2; }), "not one of the job's 2"));
    assert(contains(variant([](ArenaJob& j) { j.ranges[1].a.network = -1; }), "two bots"));
    assert(contains(variant([](ArenaJob& j) { j.ranges[0].first = -1; }), "game range"));
    assert(contains(variant([](ArenaJob& j) { j.ranges[0].count = 2147483647; }), "game range"));
    assert(contains(variant([](ArenaJob& j) { j.buildId.clear(); }), "build"));
    assert(contains(variant([](ArenaJob& j) { j.inferenceBatch = 0; }), "inference_batch"));
}

// The games of the work's job, played here.
static ArenaSliceResult playedResult(const ArenaWork& work) {
    ArenaSliceResult r;
    r.jobHash = fnv1a64(work.jobBytes);
    r.buildId = work.job.buildId;
    r.fingerprint = "naive; test cpu; test os";
    r.games = playArenaGames(work.ranges(), work.job.cfg, EngineRun{"naive", 2, 64}, &r.stats);
    return r;
}

static void test_arena_result_round_trip() {
    ArenaWork work("result");
    const ArenaSliceResult result = playedResult(work);
    const std::string bytes = serializeArenaResult(result);
    assert(bytes.compare(0, 4, "AZAR") == 0);
    writeText(work.outPath, bytes);
    const ArenaSliceResult back = readArenaResult(work.outPath, work.jobBytes, work.job.buildId);
    assert(back.jobHash == result.jobHash && back.buildId == result.buildId &&
           back.fingerprint == result.fingerprint);
    assert(sameGames(back.games, result.games) && back.games.size() == 6);
    assert(back.stats.positions == result.stats.positions && back.stats.evaluations == result.stats.evaluations &&
           std::memcmp(&back.stats.seconds, &result.stats.seconds, 8) == 0);
}

// Every way an arena result can be wrong, stale, truncated or foreign is
// refused with a SliceError naming the defect; the games are replayed.
static void test_arena_result_refusals() {
    ArenaWork work("refusals");
    const ArenaSliceResult good = playedResult(work);
    const std::string goodBytes = serializeArenaResult(good);
    auto errorOf = [&](const std::string& bytes, const std::string& jobBytes = "", const std::string& build = "") {
        writeText(work.outPath, bytes);
        try {
            readArenaResult(work.outPath, jobBytes.empty() ? work.jobBytes : jobBytes,
                            build.empty() ? work.job.buildId : build);
        } catch (const SliceError& e) {
            const std::string what = e.what();
            assert(contains(what, "arena result arena.result: ") || contains(what, "cannot read"));
            return what;
        }
        return std::string("accepted");
    };
    auto changed = [&](const std::function<void(ArenaSliceResult&)>& change) {
        ArenaSliceResult r = good;
        change(r);
        return errorOf(serializeArenaResult(r));
    };
    assert(errorOf(goodBytes) == "accepted");
    fs::remove(work.outPath);
    try {
        readArenaResult(work.outPath, work.jobBytes, work.job.buildId);
        assert(false);
    } catch (const SliceError& e) {
        assert(contains(e.what(), "cannot read"));
    }
    assert(contains(errorOf("AZSR" + goodBytes.substr(4)), "magic"));
    assert(contains(errorOf(goodBytes.substr(0, 10)), "truncated"));
    assert(contains(errorOf(goodBytes.substr(0, goodBytes.size() - 1)), "truncated"));
    assert(contains(errorOf(goodBytes + "x"), "length"));
    std::string version = goodBytes;
    version[4] = 2;
    assert(contains(errorOf(version), "version 2"));
    // One flipped byte anywhere past the header is caught by the checksum.
    for (size_t at = 16; at < goodBytes.size(); at += 7) {
        std::string flipped = goodBytes;
        flipped[at] ^= 0x20;
        assert(contains(errorOf(flipped), "checksum"));
    }
    ArenaJob other = work.job;
    other.ranges[0].seed = 999;
    assert(contains(errorOf(goodBytes, serializeArenaJob(other)), "another job"));
    assert(contains(errorOf(goodBytes, "", "0000000000000000000000000000000000000000"), "another commit"));
    assert(contains(changed([](ArenaSliceResult& r) { r.fingerprint = "bad\nfingerprint"; }), "fingerprint"));
    assert(contains(changed([](ArenaSliceResult& r) { r.games.pop_back(); }), "holds 5 games"));
    // Games that do not replay.
    assert(contains(changed([](ArenaSliceResult& r) { r.games[0].moves[0] = 26; }), "off the board"));
    assert(contains(changed([](ArenaSliceResult& r) { r.games[0].moves[0] = -1; }), "off the board"));
    assert(contains(changed([](ArenaSliceResult& r) {
                        r.games[0].moves[1] = r.games[0].moves[0] == 25 ? 0 : r.games[0].moves[0];
                        if (r.games[0].moves[0] == 25) r.games[0].moves[0] = 0;
                    }),
                    "illegal"));
    // A game that ended by two passes, not at the move cap: one more move
    // comes after its end.
    size_t ended = 0;
    while (good.games[ended].moves.size() >= static_cast<size_t>(work.job.cfg.maxMoves)) ++ended;
    assert(contains(changed([&](ArenaSliceResult& r) {
                        r.games[ended].moves.push_back(25);
                        ++r.stats.positions;
                    }),
                    "had ended before move"));
    assert(contains(changed([](ArenaSliceResult& r) {
                        r.games[2].moves.pop_back();
                        --r.stats.positions;
                    }),
                    "does not end"));
    assert(contains(changed([](ArenaSliceResult& r) { r.games[3].scoreA = 1.0 - r.games[3].scoreA; }), "score"));
    assert(contains(changed([](ArenaSliceResult& r) { r.games[4].scoreA = 0.5; }), "score"));
    assert(contains(changed([](ArenaSliceResult& r) { ++r.stats.positions; }), "positions"));
}

// ---- the selfplay app's arena jobs ------------------------------------------------------

static void test_run_arena_job_in_process() {
    ArenaWork work("inproc");
    std::ostringstream err;
    assert(runJob(work.jobPath, work.outPath, "naive", 2, 0, err) == 0);
    const ArenaSliceResult result = readArenaResult(work.outPath, work.jobBytes, buildId());
    assert(result.fingerprint == engineFingerprint("naive") && result.stats.evaluations > 0);
    const std::vector<ArenaGameResult> direct = playArenaGames(work.ranges(), work.job.cfg, EngineRun{"naive", 1, 8});
    assert(sameGames(result.games, direct));
    assert(runArenaJob(work.jobPath, work.outPath, "naive", 1, 8, err) == 0);
    assert(sameGames(readArenaResult(work.outPath, work.jobBytes, buildId()).games, direct));
}

static void test_run_arena_job_refusals() {
    auto refusal = [](ArenaWork& work, const std::string& backend) {
        std::ostringstream err;
        fs::remove(work.outPath);
        const int status = runJob(work.jobPath, work.outPath, backend, 1, 0, err);
        assert(status == 1 && !fs::exists(work.outPath));
        return err.str();
    };
    {
        ArenaWork work("hash");
        work.job.networks[1].hash ^= 1;
        work.writeJob();
        assert(contains(refusal(work, "naive"), "hash"));
    }
    {
        ArenaWork work("build");
        work.job.buildId = "0000000000000000000000000000000000000000";
        work.writeJob();
        const std::string msg = refusal(work, "naive");
        assert(contains(msg, "build") && contains(msg, buildId()));
    }
    {
        ArenaWork work("missing");
        fs::remove(work.dir / "net_b.azn");
        assert(contains(refusal(work, "naive"), "net_b.azn"));
    }
    {
        ArenaWork work("badjob");
        writeText(work.jobPath, work.jobBytes.substr(0, 20));
        assert(contains(refusal(work, "naive"), "arena job"));
    }
    {
        // A player playMatch would refuse: an mcts batch above the inference batch.
        ArenaWork work("batch");
        work.job.ranges[1].a.mctsBatch = 128;
        work.writeJob();
        assert(contains(refusal(work, "naive"), "inference batch"));
    }
    for (const char* backend : {"blas", "metal", "cuda"}) {
        try {
            checkBackendAvailable(backend);
            continue;   // available here: nothing to refuse
        } catch (const std::invalid_argument&) {
        }
        ArenaWork work(std::string("unavailable_") + backend);
        assert(contains(refusal(work, backend), "not available"));
    }
}

// The real binary answers an arena job as the in-process call does,
// bitwise; it tells the kinds of job apart by their magic.
static void test_selfplay_exe_plays_arena_jobs() {
    ArenaWork work("exe");
    const std::string log = (work.dir / "selfplay.log").string();
    assert(runProcess({AZGO_SELFPLAY_EXE, "--job", work.jobPath, "--out", work.outPath, "--backend", "naive",
                       "--workers", "3", "--inference-batch", "16"},
                      log, 300)
               .exitCode == 0);
    const ArenaSliceResult viaExe = readArenaResult(work.outPath, work.jobBytes, buildId());
    const std::string inProcessOut = (work.dir / "inproc.result").string();
    std::ostringstream err;
    assert(runJob(work.jobPath, inProcessOut, "naive", 1, 0, err) == 0);
    const ArenaSliceResult inProcess = readArenaResult(inProcessOut, work.jobBytes, buildId());
    assert(sameGames(viaExe.games, inProcess.games) && viaExe.fingerprint == inProcess.fingerprint);
    assert(viaExe.stats.positions == inProcess.stats.positions &&
           viaExe.stats.evaluations == inProcess.stats.evaluations);
}

// ---- the coordinator plays arena waves ----------------------------------------------

static Config arenaRunConfig(const std::string& engines) {
    Config c;
    c.boardSize = 5;
    c.history = 2;
    c.blocks = 1;
    c.filters = 4;
    c.valueHidden = 8;
    c.mctsBatch = 4;
    c.inferenceBatch = 64;
    applyOverride(c, "arena_engines=" + engines);
    return c;
}

// A wave as a round plays one: the new network a against b, a bot, and c
// with a simulations override and one-sided random symmetry.
static std::vector<ArenaMatchSpec> roundWave(const Network& a, const Network& b, const Network& c) {
    return {
        {ArenaPlayer::network(a), ArenaPlayer::network(b), 6, 701},
        {ArenaPlayer::network(a), ArenaPlayer::bot(6), 4, 702},
        {ArenaPlayer::network(a, 0, true), ArenaPlayer::network(c, 12), 4, 703},
    };
}

struct Dir {
    fs::path path;
    explicit Dir(const std::string& name)
        : path(fs::temp_directory_path() / ("azgo_test_arena_coord_" + std::to_string(getpid()) + "_" + name)) {
        fs::remove_all(path);
        fs::create_directories(path);
    }
    ~Dir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    std::string file(const std::string& rel) const { return (path / rel).string(); }
};

// "fake" has no ssh: its slices run the selfplay binary here (subprocess
// transport), or on the calling thread with the in-process probe. Its exe
// is a link in the directory: without it the machine is unreachable.
static std::string fakeExe(const Dir& dir) { return dir.file("selfplay_fake"); }
static void restoreFake(const Dir& dir) {
    if (!fs::is_symlink(fakeExe(dir))) fs::create_symlink(AZGO_SELFPLAY_EXE, fakeExe(dir));
}
static HostsFile fakeHosts(const Dir& dir) {
    restoreFake(dir);
    return parseHostsText("fake exe=" + fakeExe(dir) + " workdir=" + dir.file("remote") + "\n", "hosts");
}

static std::vector<std::string> filesIn(const std::string& dir) {
    std::vector<std::string> names;
    std::error_code ec;
    for (const auto& entry : fs::recursive_directory_iterator(dir, ec))
        if (entry.is_regular_file()) names.push_back(entry.path().filename().string());
    std::sort(names.begin(), names.end());
    return names;
}

// Every engine here is naive on this machine, the same arithmetic: a wave
// split between local engines, or between this process and a fake remote,
// gives exactly playMatches' results. The reports name the slices and the
// wave; a remote's work files are gone after the wave, and only the
// networks its slices needed were sent to it.
static void test_play_arena_equals_play_matches() {
    const Network a(tinyNet(), 61), b(tinyNet(), 62), c(tinyNet(), 63);
    ArenaConfig cfg = tinyArena();
    cfg.maxMoves = 0;   // as a run's: resolved by each engine
    const std::vector<ArenaMatchSpec> wave = roundWave(a, b, c);
    const std::vector<MatchResult> expected = playMatches(wave, cfg, 3, "naive", 64);
    for (bool inProcess : {false, true})
        for (const std::string& engines : {std::string("local/naive:1"), std::string("local/naive:2, local/naive:1"),
                                           std::string("local/naive:1, fake/naive:1"),
                                           std::string("fake/naive:3, local/naive:1, fake/naive:1")}) {
            if (inProcess && engines.find("fake") == std::string::npos) continue;
            distributed_probe::useInProcessTransport(inProcess);
            Dir dir("equal");
            Coordinator coordinator(arenaRunConfig(engines), dir.file("run"), fakeHosts(dir), nullptr);
            coordinator.preflight();
            coordinator.beginArena(7);
            const std::vector<MatchResult> got = coordinator.playArena(wave, cfg);
            assert(got.size() == wave.size());
            for (size_t i = 0; i < wave.size(); ++i) assert(sameResult(got[i], expected[i]));
            // One report per slice, wave 1, covering the wave's 14 games in order.
            const std::vector<SliceReport>& reports = coordinator.arenaReports();
            const std::vector<EngineSpec> list = parseEngineList(engines);
            assert(reports.size() == list.size());
            int next = 0;
            for (size_t k = 0; k < reports.size(); ++k) {
                assert(reports[k].wave == 1 && reports[k].slice.first == next);
                assert(reports[k].planned == list[k].name() && reports[k].engine == list[k].name());
                assert(reports[k].fingerprint == engineFingerprint("naive") && reports[k].build == shortBuildId());
                assert(reports[k].note.empty() && reports[k].stats.positions > 0 && reports[k].stats.evaluations > 0);
                next += reports[k].slice.count;
            }
            assert(next == 14);
            assert(!fs::exists(dir.file("run/arena-work")));
            if (engines.find("fake") != std::string::npos) {
                // Left on the remote: the networks of its slices, until the
                // coordinator goes. In "local/naive:1, fake/naive:1" the fake
                // plays wave games 7-13: the end of match 1 (a against a bot)
                // and match 2 (a, c), so two networks. In "fake/naive:3,
                // local/naive:1, fake/naive:1" its slices are 0-7 (a, b)
                // and 11-13 (a, c): all three.
                const std::vector<std::string> left = filesIn(dir.file("remote"));
                for (const std::string& f : left) assert(f.rfind("net_", 0) == 0);
                assert(left.size() == (list.size() == 2 ? 2u : 3u));
            }
            // A second wave of the generation is wave 2; a new generation starts over.
            coordinator.playArena({wave[1]}, cfg);
            assert(coordinator.arenaReports().size() == 2 * list.size() &&
                   coordinator.arenaReports().back().wave == 2);
            coordinator.beginArena(8);
            assert(coordinator.arenaReports().empty());
        }
    distributed_probe::reset();
}

// A remote slice that fails twice is played here by the fallback engine,
// with the same bits (the same arithmetic here), and the report and the
// log say so; with selfplay_fallback = stop the wave throws.
static void test_play_arena_failures() {
    const Network a(tinyNet(), 61), b(tinyNet(), 62), c(tinyNet(), 63);
    const ArenaConfig cfg = tinyArena();
    const std::vector<ArenaMatchSpec> wave = roundWave(a, b, c);
    const std::vector<MatchResult> expected = playMatches(wave, cfg, 3, "naive", 64);
    distributed_probe::useInProcessTransport(true);
    {
        Dir dir("fallback");
        std::ostringstream log;
        Coordinator coordinator(arenaRunConfig("local/naive:1, fake/naive:1"), dir.file("run"), fakeHosts(dir), &log);
        coordinator.preflight();
        coordinator.beginArena(3);
        distributed_probe::failSlice("fake/naive", 2, distributed_probe::Fail::Exit);
        const std::vector<MatchResult> got = coordinator.playArena(wave, cfg);
        for (size_t i = 0; i < wave.size(); ++i) assert(sameResult(got[i], expected[i]));
        const SliceReport& r = coordinator.arenaReports()[1];
        assert(r.planned == "fake/naive" && r.engine == "local/naive" && r.note == "fallback: fake: selfplay exit 255");
        assert(contains(log.str(), "note: generation 3: arena wave 1 games 7-13 (fake/naive) played by local/naive: "
                                   "fake: selfplay exit 255; from here on results differ"));
        // The failed attempts' log stays.
        assert(fs::exists(dir.file("run/arena-work/gen_0003_w1/fake_naive.log")));
        assert(!fs::exists(dir.file("run/arena-work/gen_0003_w1/networks")));
    }
    {
        // One failure is retried on the same engine: nothing to note.
        Dir dir("retry");
        Coordinator coordinator(arenaRunConfig("fake/naive:1"), dir.file("run"), fakeHosts(dir), nullptr);
        coordinator.preflight();
        coordinator.beginArena(3);
        distributed_probe::failSlice("fake/naive", 1, distributed_probe::Fail::Corrupt);
        const std::vector<MatchResult> got = coordinator.playArena(wave, cfg);
        for (size_t i = 0; i < wave.size(); ++i) assert(sameResult(got[i], expected[i]));
        assert(coordinator.arenaReports()[0].engine == "fake/naive" && coordinator.arenaReports()[0].note.empty());
    }
    {
        Dir dir("stop");
        Config stop = arenaRunConfig("local/naive:1, fake/naive:1");
        stop.selfplayFallback = "stop";
        Coordinator coordinator(stop, dir.file("run"), fakeHosts(dir), nullptr);
        coordinator.preflight();
        coordinator.beginArena(3);
        distributed_probe::failSlice("fake/naive", 2, distributed_probe::Fail::Exit);
        bool threw = false;
        try {
            coordinator.playArena(wave, cfg);
        } catch (const SliceError& e) {
            threw = contains(e.what(), "fake/naive failed twice") && contains(e.what(), "stop");
        }
        assert(threw && coordinator.arenaReports().empty());
    }
    distributed_probe::reset();
}

// The arena manifest: one row per slice, its wave and wave indices; rows of
// generations g and later go when g is written again or pruned. The summary
// line is self-play's with its own label.
static void test_arena_manifest() {
    Dir dir("manifest");
    SliceReport r;
    r.slice = {0, 0, 22};
    r.planned = "pc/cuda";
    r.engine = "local/metal";
    r.fingerprint = "metal; chip, os";
    r.build = "1a2b3c4";
    r.note = "fallback: pc: selfplay exit 255";
    r.stats = {301.25, 3652, 2913024};
    r.wave = 2;
    writeArenaManifest(dir.path.string(), 4, {r});
    r.wave = 1;
    writeArenaManifest(dir.path.string(), 5, {r, r});
    const std::string header =
        "generation,wave,first,count,planned,engine,fingerprint,build,seconds,positions,evaluations,note\n";
    const std::string row4 = "4,2,0,22,pc/cuda,local/metal,\"metal; chip, os\",1a2b3c4,301.2,3652,2913024,"
                             "fallback: pc: selfplay exit 255\n";
    const std::string row5 = "5,1,0,22,pc/cuda,local/metal,\"metal; chip, os\",1a2b3c4,301.2,3652,2913024,"
                             "fallback: pc: selfplay exit 255\n";
    assert(readText(arenaManifestPath(dir.path.string())) == header + row4 + row5 + row5);
    writeArenaManifest(dir.path.string(), 5, {});
    assert(readText(arenaManifestPath(dir.path.string())) == header + row4);
    pruneArenaManifest(dir.path.string(), 4);
    assert(readText(arenaManifestPath(dir.path.string())) == header);
    assert(contains(arenaManifestPath("x"), "arena-engines.csv"));
    r.stats = {10.0, 100, 20000};
    assert(enginesLine({r}, "arena engines") == "arena engines: local/metal 22 10s 2.0k ev/s");
    assert(enginesLine({r}) == "selfplay engines: local/metal 22 10s 2.0k ev/s");
}

// ---- dynamic waves (arena_allocation = dynamic) -------------------------------------

static Config dynamicConfig(const std::string& engines) {
    Config c = arenaRunConfig(engines);
    c.arenaAllocation = "dynamic";
    return c;
}

// A hosts file of fake remotes, one per alias, each with its own work directory.
static HostsFile fakeHostsFor(const Dir& dir, const std::vector<std::string>& aliases) {
    std::string text;
    for (const std::string& alias : aliases)
        text += alias + " exe=" + std::string(AZGO_SELFPLAY_EXE) + " workdir=" + dir.file("remote_" + alias) + "\n";
    return parseHostsText(text, "hosts");
}

static int gamesOf(const std::vector<ArenaMatchSpec>& wave) {
    int total = 0;
    for (const ArenaMatchSpec& m : wave) total += m.games;
    return total;
}

// A whole wave's games as one engine plays them, by wave index.
static std::vector<ArenaGameResult> waveGames(const std::vector<ArenaMatchSpec>& wave, const ArenaConfig& cfg) {
    EngineRun run;
    run.backend = "naive";
    run.workers = 2;
    return playArenaGames(waveSlice(wave, 0, gamesOf(wave)), cfg, run);
}

// The wave just played, checked against one engine's play: each match's
// result is playMatches', and each game the same moves and score.
static void checkWave(const Coordinator& c, const std::vector<MatchResult>& got,
                      const std::vector<ArenaMatchSpec>& wave, const ArenaConfig& cfg) {
    const std::vector<MatchResult> expected = playMatches(wave, cfg, 3, "naive", 64);
    assert(got.size() == expected.size());
    for (size_t i = 0; i < got.size(); ++i) assert(sameResult(got[i], expected[i]));
    assert(sameGames(c.arenaGames(), waveGames(wave, cfg)));
}

// A dynamic wave's reports, from `from` on: each of that wave, dynamic,
// counting every game once; an engine that played says who it is.
static void checkDynamicReports(const Coordinator& c, size_t from, int wave, int games) {
    const std::vector<SliceReport>& reports = c.arenaReports();
    assert(reports.size() > from);
    int counted = 0;
    for (size_t k = from; k < reports.size(); ++k) {
        const SliceReport& r = reports[k];
        assert(r.dynamic && r.wave == wave);
        if (r.slice.count > 0)
            assert(r.fingerprint == engineFingerprint("naive") && r.build == shortBuildId() &&
                   r.stats.positions > 0 && r.stats.evaluations > 0);
        counted += r.slice.count;
    }
    assert(counted == games);
}

// Every file name seen under some directories while it runs, as
// "<parent directory>/<file>": a session's files live only while it does.
struct FileWatcher {
    std::set<std::string> seen;
    std::atomic<bool> done{false};
    std::thread thread;
    explicit FileWatcher(std::vector<std::string> dirs) {
        thread = std::thread([this, dirs] {
            while (!done) {
                for (const std::string& dir : dirs) {
                    std::error_code ec;
                    for (fs::recursive_directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec))
                        seen.insert(it->path().parent_path().filename().string() + "/" +
                                    it->path().filename().string());
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        });
    }
    void stop() {
        done = true;
        thread.join();
    }
};

// One fingerprint everywhere (naive here and on a fake remote, as a
// process and in process): a dynamic gating wave and a ladder wave with a
// bot give exactly playMatches' results and games, and the reports are
// dynamic and count each game once. The remote keeps only the networks.
// Each engine in turn starts late, so the other takes most games (a wave
// this small is often all one engine's); the failure tests below merge
// games of both.
static void test_dynamic_arena_equals_static() {
    const Network a(tinyNet(), 61), b(tinyNet(), 62), c(tinyNet(), 63);
    ArenaConfig cfg = tinyArena();
    cfg.maxMoves = 0;   // as a run's: resolved by each engine
    const std::vector<std::vector<ArenaMatchSpec>> waves = {
        {{ArenaPlayer::network(a), ArenaPlayer::network(b), 8, 801}},   // gating
        roundWave(a, b, c),                                            // a ladder round
    };
    for (bool inProcess : {false, true})
        for (const char* late : {"local/naive", "fake/naive"}) {
            distributed_probe::reset();
            distributed_probe::useInProcessTransport(inProcess);
            distributed_probe::delaySlice(late, 0.3);
            Dir dir("dynamic_equal");
            Coordinator coordinator(dynamicConfig("local/naive:1, fake/naive:1"), dir.file("run"), fakeHosts(dir),
                                    nullptr);
            coordinator.preflight();
            coordinator.beginArena(7);
            for (size_t w = 0; w < waves.size(); ++w) {
                const size_t from = coordinator.arenaReports().size();
                checkWave(coordinator, coordinator.playArena(waves[w], cfg), waves[w], cfg);
                checkDynamicReports(coordinator, from, static_cast<int>(w) + 1, gamesOf(waves[w]));
                assert(coordinator.arenaReports().size() == from + 2);
                assert(coordinator.arenaReports()[from].engine == "local/naive" &&
                       coordinator.arenaReports()[from + 1].engine == "fake/naive");
                for (size_t k = from; k < from + 2; ++k) assert(coordinator.arenaReports()[k].note.empty());
            }
            assert(!fs::exists(dir.file("run/arena-work")));
            // Left on the remote: the networks of both waves (a, b, c), until the coordinator goes.
            const std::vector<std::string> left = filesIn(dir.file("remote"));
            for (const std::string& f : left) assert(f.rfind("net_", 0) == 0);
            assert(left.size() == 3);
        }
    distributed_probe::reset();
}

// A first wave and then a promotion wave of one generation: each wave's
// sessions have files of their own, named by generation and wave, here
// and on the remote, and both waves play out with their own reports.
static void test_dynamic_arena_two_waves() {
    const Network a(tinyNet(), 61), b(tinyNet(), 62);
    const ArenaConfig cfg = tinyArena();
    const std::vector<ArenaMatchSpec> first = {{ArenaPlayer::network(a), ArenaPlayer::network(b), 6, 901},
                                               {ArenaPlayer::network(a), ArenaPlayer::bot(6), 4, 902}};
    const std::vector<ArenaMatchSpec> promotion = {{ArenaPlayer::network(a), ArenaPlayer::network(b), 8, 903}};
    distributed_probe::useInProcessTransport(true);
    distributed_probe::delaySlice("fake/naive", 0.3);   // its files stay a while before the stream starts
    Dir dir("two_waves");
    Coordinator coordinator(dynamicConfig("local/naive:1, fake/naive:1"), dir.file("run"), fakeHosts(dir), nullptr);
    coordinator.preflight();
    coordinator.beginArena(5);
    FileWatcher watch({dir.file("run"), dir.file("remote")});
    checkWave(coordinator, coordinator.playArena(first, cfg), first, cfg);
    const size_t firstReports = coordinator.arenaReports().size();
    checkWave(coordinator, coordinator.playArena(promotion, cfg), promotion, cfg);
    watch.stop();
    checkDynamicReports(coordinator, firstReports, 2, gamesOf(promotion));
    for (size_t k = 0; k < firstReports; ++k) assert(coordinator.arenaReports()[k].wave == 1);
    const std::string runId = runIdOf(dir.file("run"));
    for (const std::string& name : {"gen_0005_w1/arena_g0005_w1_s1_a1.job", "gen_0005_w2/arena_g0005_w2_s1_a1.job",
                                    "/arena_g0005_w1_s1_a1.job", "/arena_g0005_w2_s1_a1.job"})
        assert(watch.seen.count(name[0] == '/' ? runId + name : name));
    for (const std::string& name : watch.seen) assert(!contains(name, "/g0005_"));   // no self-play names
    assert(!fs::exists(dir.file("run/arena-work")));
    distributed_probe::reset();
}

// A session that fails gives its games in flight back and is retried;
// two failures retire the engine for the wave (the next wave tries it
// again); with every listed engine retired the fallback engine joins; with
// selfplay_fallback = stop the wave throws. The results never change. The
// local engine starts late, so the remote has games when it fails.
static void test_dynamic_arena_failures() {
    const Network a(tinyNet(), 61), b(tinyNet(), 62), c(tinyNet(), 63);
    const ArenaConfig cfg = tinyArena();
    const std::vector<ArenaMatchSpec> wave = roundWave(a, b, c);
    auto failing = [](const std::string& engine, int times, int afterGames) {
        distributed_probe::reset();
        distributed_probe::useInProcessTransport(true);
        distributed_probe::delaySlice("local/naive", 0.5);
        if (times > 0) distributed_probe::failSession(engine, times, afterGames);
    };
    {
        Dir dir("dynamic_retry");
        std::ostringstream log;
        Coordinator coordinator(dynamicConfig("local/naive:1, fake/naive:1"), dir.file("run"), fakeHosts(dir), &log);
        coordinator.preflight();
        coordinator.beginArena(3);
        failing("fake/naive", 1, 1);
        checkWave(coordinator, coordinator.playArena(wave, cfg), wave, cfg);
        checkDynamicReports(coordinator, 0, 1, 14);
        const SliceReport& r = coordinator.arenaReports()[1];
        assert(r.engine == "fake/naive" && contains(r.note, "1 failed stream") && !contains(r.note, "retired"));
        assert(contains(log.str(), "note: generation 3 arena wave 1: fake/naive's stream failed"));
        // The failed session's log stays; the saved networks do not.
        assert(fs::exists(dir.file("run/arena-work/gen_0003_w1/fake_naive.log")));
        assert(!fs::exists(dir.file("run/arena-work/gen_0003_w1/networks")));
    }
    {
        Dir dir("dynamic_retire");
        std::ostringstream log;
        Coordinator coordinator(dynamicConfig("local/naive:1, fake/naive:1"), dir.file("run"), fakeHosts(dir), &log);
        coordinator.preflight();
        coordinator.beginArena(3);
        failing("fake/naive", 2, 1);
        checkWave(coordinator, coordinator.playArena(wave, cfg), wave, cfg);
        checkDynamicReports(coordinator, 0, 1, 14);
        const SliceReport& r = coordinator.arenaReports()[1];
        assert(contains(r.note, "2 failed streams") && contains(r.note, "retired"));
        assert(contains(log.str(), "note: generation 3 arena wave 1: fake/naive retired for this wave ("));
        // The machine answers: the next wave tries it again.
        failing("", 0, 0);
        checkWave(coordinator, coordinator.playArena({wave[0]}, cfg), {wave[0]}, cfg);
        checkDynamicReports(coordinator, 2, 2, 6);
        assert(coordinator.arenaReports()[3].engine == "fake/naive" && coordinator.arenaReports()[3].note.empty());
    }
    {
        Dir dir("dynamic_fallback");
        std::ostringstream log;
        Coordinator coordinator(dynamicConfig("fa/naive:1, fb/naive:1"), dir.file("run"),
                                fakeHostsFor(dir, {"fa", "fb"}), &log);
        coordinator.preflight();
        coordinator.beginArena(3);
        failing("fa/naive", 2, 1);
        distributed_probe::failSession("fb/naive", 2, 0);
        checkWave(coordinator, coordinator.playArena(wave, cfg), wave, cfg);
        checkDynamicReports(coordinator, 0, 1, 14);
        const std::vector<SliceReport>& reports = coordinator.arenaReports();
        assert(reports.size() == 3 && reports[2].engine == "local/naive" &&
               reports[2].note == "fallback: every engine retired");
        assert(contains(log.str(), "note: generation 3 arena wave 1: every engine retired; "
                                   "local/naive plays the remaining games"));
    }
    {
        Dir dir("dynamic_stop");
        Config stop = dynamicConfig("local/naive:1, fake/naive:1");
        stop.selfplayFallback = "stop";
        Coordinator coordinator(stop, dir.file("run"), fakeHosts(dir), nullptr);
        coordinator.preflight();
        coordinator.beginArena(3);
        failing("fake/naive", 2, 1);
        std::string error;
        try {
            coordinator.playArena(wave, cfg);
        } catch (const SliceError& e) {
            error = e.what();
        }
        assert(contains(error, "fake/naive failed twice") && contains(error, "selfplay_fallback = stop"));
        assert(coordinator.arenaReports().empty());
    }
    distributed_probe::reset();
}

// A log the test may read while the coordinator writes to it.
class SharedLog : public std::streambuf {
public:
    std::string str() {
        std::lock_guard<std::mutex> lock(mutex_);
        return text_;
    }
    // Waits (at most a minute) until the log holds `part`.
    void await(const std::string& part) {
        for (int i = 0; i < 6000 && !contains(str(), part); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        assert(contains(str(), part));
    }
protected:
    int overflow(int c) override {
        std::lock_guard<std::mutex> lock(mutex_);
        if (c != EOF) text_ += static_cast<char>(c);
        return c;
    }
    std::streamsize xsputn(const char* s, std::streamsize n) override {
        std::lock_guard<std::mutex> lock(mutex_);
        text_.append(s, static_cast<size_t>(n));
        return n;
    }
private:
    std::mutex mutex_;
    std::string text_;
};

// A session that drops mid-wave, its machine gone: the engine retires for
// the wave and waits; once the machine is back it is readmitted and plays
// games again in a session of the next attempt. The results never change.
static void test_readmit_arena() {
    const Network a(tinyNet(), 61), b(tinyNet(), 62), c(tinyNet(), 63);
    const ArenaConfig cfg = tinyArena();
    const std::vector<ArenaMatchSpec> wave = roundWave(a, b, c);
    Dir dir("dynamic_readmit");
    SharedLog buf;
    std::ostream log(&buf);
    distributed_probe::useInProcessTransport(true);   // the session needs no binary; the probe finds none
    Coordinator coordinator(dynamicConfig("local/naive:1, fake/naive:1"), dir.file("run"), fakeHosts(dir), &log);
    coordinator.preflight();
    coordinator.beginArena(3);
    distributed_probe::failSession("fake/naive", 1, 1);
    distributed_probe::delaySlice("local/naive", 3);
    distributed_probe::readmitSeconds(0.05);
    fs::remove(fakeExe(dir));
    FileWatcher watch({dir.file("run"), dir.file("remote")});
    std::thread back([&] {
        buf.await("note: generation 3 arena wave 1: fake/naive retired for this wave (fake unreachable)");
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        restoreFake(dir);
    });
    const std::vector<MatchResult> results = coordinator.playArena(wave, cfg);
    back.join();
    watch.stop();
    checkWave(coordinator, results, wave, cfg);
    checkDynamicReports(coordinator, 0, 1, 14);
    const SliceReport& r = coordinator.arenaReports()[1];
    assert(r.engine == "fake/naive" && r.slice.count > 1);
    assert(contains(r.note, "1 failed stream") && contains(r.note, "readmitted 1 time") &&
           !contains(r.note, "retired") && !contains(r.note, "unreachable"));
    assert(contains(buf.str(), "note: generation 3 arena wave 1: fake/naive readmitted (machine answered again); "
                               "it plays games again"));
    bool later = false;
    for (const std::string& name : watch.seen) later = later || contains(name, "arena_g0003_w1_s1_a2.job");
    assert(later);
    distributed_probe::reset();
}

// A session whose connection was lost (ssh exited with 255 and wrote its own message that
// the connection failed) while its
// machine still answers: after the second such session the engine retires
// for the wave and waits, is readmitted, and plays games again. The
// results never change.
static void test_arena_readmit_after_lost_connection() {
    const Network a(tinyNet(), 61), b(tinyNet(), 62), c(tinyNet(), 63);
    const ArenaConfig cfg = tinyArena();
    const std::vector<ArenaMatchSpec> wave = roundWave(a, b, c);
    Dir dir("dynamic_readmit_lost");
    SharedLog buf;
    std::ostream log(&buf);
    distributed_probe::useInProcessTransport(true);
    Coordinator coordinator(dynamicConfig("local/naive:1, fake/naive:1"), dir.file("run"), fakeHosts(dir), &log);
    coordinator.preflight();
    coordinator.beginArena(3);
    distributed_probe::failSession("fake/naive", 2, 1, true);
    distributed_probe::delaySlice("local/naive", 3);
    distributed_probe::readmitSeconds(0.05);
    const std::vector<MatchResult> results = coordinator.playArena(wave, cfg);
    checkWave(coordinator, results, wave, cfg);
    checkDynamicReports(coordinator, 0, 1, 14);
    assert(contains(buf.str(), "note: generation 3 arena wave 1: fake/naive retired for this wave "
                               "(its connection to fake was lost)"));
    assert(contains(buf.str(), "note: generation 3 arena wave 1: fake/naive readmitted (machine answered again); "));
    assert(contains(coordinator.arenaReports()[1].note, "readmitted 1 time"));
    distributed_probe::reset();
}

static std::vector<std::string> lines(const std::string& text) {
    std::vector<std::string> out;
    std::istringstream in(text);
    for (std::string line; std::getline(in, line);) out.push_back(line);
    return out;
}

// arena-games.csv: one row per game of a dynamic wave, a wave written
// again replaces its rows, and a prune drops generations g and later.
// arena-engines.csv's dynamic rows leave `first` empty.
static void test_dynamic_arena_manifests() {
    {
        Dir dir("games_manifest");
        const std::string run = dir.path.string();
        writeArenaGamesManifest(run, 4, 1, {"local/metal", "pc/cuda"});
        writeArenaGamesManifest(run, 4, 2, {"pc/cuda"});
        writeArenaGamesManifest(run, 4, 2, {"local/metal", "local/metal", "pc/cuda"});   // redone
        writeArenaGamesManifest(run, 5, 1, {"pc/cuda"});
        const std::string four = "generation,wave,game,engine\n4,1,0,local/metal\n4,1,1,pc/cuda\n"
                                 "4,2,0,local/metal\n4,2,1,local/metal\n4,2,2,pc/cuda\n";
        assert(readText(arenaGamesManifestPath(run)) == four + "5,1,0,pc/cuda\n");
        pruneArenaGamesManifest(run, 5);
        assert(readText(arenaGamesManifestPath(run)) == four);
        pruneArenaGamesManifest(run, 4);
        assert(readText(arenaGamesManifestPath(run)) == "generation,wave,game,engine\n");
        assert(contains(arenaGamesManifestPath("x"), "arena-games.csv"));
        SliceReport r;
        r.dynamic = true;
        r.wave = 2;
        r.slice.count = 7;
        r.planned = r.engine = "pc/cuda";
        r.fingerprint = "cuda; x";
        writeArenaManifest(run, 4, {r});
        assert(contains(readText(arenaManifestPath(run)), "\n4,2,,7,pc/cuda,pc/cuda,\"cuda; x\","));
    }
    const Network a(tinyNet(), 61), b(tinyNet(), 62), c(tinyNet(), 63);
    const ArenaConfig cfg = tinyArena();
    const std::vector<ArenaMatchSpec> wave = roundWave(a, b, c);
    distributed_probe::useInProcessTransport(true);
    distributed_probe::delaySlice("local/naive", 0.3);
    Dir dir("dynamic_manifests");
    const std::string run = dir.file("run");
    Coordinator coordinator(dynamicConfig("local/naive:1, fake/naive:1"), run, fakeHosts(dir), nullptr);
    coordinator.preflight();
    coordinator.beginArena(6);
    coordinator.playArena(wave, cfg);
    coordinator.playArena({wave[0]}, cfg);
    writeArenaManifest(run, 6, coordinator.arenaReports());
    // One row per engine and wave, `first` empty, the count its games.
    const std::vector<std::string> rows = lines(readText(arenaManifestPath(run)));
    const std::vector<SliceReport>& reports = coordinator.arenaReports();
    assert(rows.size() == 1 + reports.size());
    for (size_t k = 0; k < reports.size(); ++k) {
        const SliceReport& r = reports[k];
        const std::string start = "6," + std::to_string(r.wave) + ",," + std::to_string(r.slice.count) + "," +
                                  r.engine + "," + r.engine + ",";
        assert(rows[k + 1].rfind(start, 0) == 0);
    }
    // One row per game, in index order, each engine's as many as it played.
    std::vector<std::string> games = lines(readText(arenaGamesManifestPath(run)));
    assert(games.size() == 1 + 14 + 6 && games[0] == "generation,wave,game,engine");
    std::map<std::string, int> byEngine;
    for (size_t i = 0; i < 20; ++i) {
        const bool second = i >= 14;
        const std::string prefix = "6," + std::string(second ? "2," : "1,") + std::to_string(second ? i - 14 : i) + ",";
        assert(games[i + 1].rfind(prefix, 0) == 0);
        ++byEngine[(second ? "2 " : "1 ") + games[i + 1].substr(prefix.size())];
    }
    for (const SliceReport& r : reports) assert(byEngine[std::to_string(r.wave) + " " + r.engine] == r.slice.count);
    // A later generation's rows, then the prune of a resume to generation 6.
    const std::string sixth = readText(arenaGamesManifestPath(run));
    coordinator.beginArena(7);
    coordinator.playArena({wave[1]}, cfg);
    games = lines(readText(arenaGamesManifestPath(run)));
    assert(games.size() == 1 + 20 + 4 && games.back().rfind("7,1,3,", 0) == 0);
    pruneArenaGamesManifest(run, 7);
    assert(readText(arenaGamesManifestPath(run)) == sixth);
    distributed_probe::reset();
}

// Generation 0's calibration wave: the first network and a reference
// network against bots and each other, played dynamically, merges as one
// engine's play.
static void test_calibration_wave_dynamic() {
    const Network first(tinyNet(), 70), reference(tinyNet(), 71);
    const ArenaConfig cfg = tinyArena();
    const std::vector<ArenaMatchSpec> wave = {
        {ArenaPlayer::network(first), ArenaPlayer::bot(4), 4, 1001},
        {ArenaPlayer::network(first), ArenaPlayer::bot(8), 4, 1002},
        {ArenaPlayer::network(reference), ArenaPlayer::bot(4), 4, 1003},
        {ArenaPlayer::network(reference), ArenaPlayer::network(first), 6, 1004},
    };
    distributed_probe::useInProcessTransport(true);
    distributed_probe::delaySlice("local/naive", 0.3);
    Dir dir("calibration");
    Coordinator coordinator(dynamicConfig("local/naive:1, fake/naive:2"), dir.file("run"), fakeHosts(dir), nullptr);
    coordinator.preflight();
    coordinator.beginArena(0);
    checkWave(coordinator, coordinator.playArena(wave, cfg), wave, cfg);
    checkDynamicReports(coordinator, 0, 1, 18);
    assert(lines(readText(arenaGamesManifestPath(dir.file("run")))).size() == 1 + 18);
    distributed_probe::reset();
}

// ---- tail engines (tail_takeover = true, arena_tail_engines) ----------------------
// The arena engine A is slowed, the tail engine B is not. Where both are
// local/naive, slowEngine slows the first item of the name (A), and the
// reports (A's, then B's) tell them apart. Every engine here is naive, so
// the results are one engine's whoever plays or takes over a game.

static constexpr double kSlow = 0.001;   // seconds slept per evaluation: many times a plain one

// The gating wave of test_dynamic_arena_equals_static.
static std::vector<ArenaMatchSpec> gatingWave(const Network& a, const Network& b) {
    return {{ArenaPlayer::network(a), ArenaPlayer::network(b), 8, 801}};
}

static Config tailConfig(const std::string& engines) {
    Config c = dynamicConfig(engines);
    applyOverride(c, "tail_takeover=true");
    applyOverride(c, "arena_tail_engines=local/naive:1");
    return c;
}

// The games of a log's "took over game I from E" notes.
static std::vector<int> takenOver(const std::string& log) {
    std::vector<int> out;
    const std::string mark = "took over game ";
    for (size_t at = log.find(mark); at != std::string::npos; at = log.find(mark, at + 1))
        out.push_back(std::atoi(log.c_str() + at + mark.size()));
    return out;
}

// The last wave's reports, from `from` on, count each kept game's plies
// once: a copy dropped after it ended, or a probe's shadow discarded, adds
// none, on a local engine as on a remote one.
static void checkKeptPositions(const Coordinator& c, size_t from) {
    long long plies = 0, counted = 0;
    for (const ArenaGameResult& g : c.arenaGames()) plies += static_cast<long long>(g.moves.size());
    for (size_t k = from; k < c.arenaReports().size(); ++k) counted += c.arenaReports()[k].stats.positions;
    assert(counted == plies);
}

// The local machine and the fake remote, each with a slot for every game.
static HostsFile localAndFakeHosts(const Dir& dir) {
    restoreFake(dir);
    return parseHostsText("local cpu_workers=8\nfake exe=" + fakeExe(dir) + " workdir=" + dir.file("remote") +
                              " cpu_workers=8\n",
                          "h");
}

// B joins only once the wave has no unstarted game (A, with a slot for
// every game, starts them all at once), and then only takes over: every
// game it plays is one it took over, so its first handout came after the
// queue emptied. The results are one engine's.
static void test_arena_tail_engine_joins_at_tail() {
    const Network a(tinyNet(), 61), b(tinyNet(), 62);
    ArenaConfig cfg = tinyArena();
    cfg.maxMoves = 0;
    const std::vector<ArenaMatchSpec> wave = gatingWave(a, b);
    distributed_probe::reset();
    distributed_probe::slowEngine("local/naive", 5 * kSlow);   // A
    Dir dir("tail_joins");
    std::ostringstream log;
    Coordinator coordinator(tailConfig("local/naive:1"), dir.file("run"),
                            parseHostsText("local cpu_workers=8\n", "h"), &log);
    coordinator.preflight();
    coordinator.beginArena(7);
    checkWave(coordinator, coordinator.playArena(wave, cfg), wave, cfg);
    checkDynamicReports(coordinator, 0, 1, 8);
    const std::string text = log.str();
    const size_t joined = text.find("note: generation 7 arena wave 1: local/naive joins the wave's tail\n");
    assert(joined != std::string::npos);
    assert(joined < text.find("took over game ") && joined < text.find("probe of game "));
    const std::vector<int> games = takenOver(text);
    assert(!games.empty());
    const std::string count = std::to_string(games.size());
    const std::vector<SliceReport>& reports = coordinator.arenaReports();
    assert(reports.size() == 2);
    assert(reports[0].note == "took over 0; gave up " + count);
    assert(reports[1].engine == "local/naive" && reports[1].note == "tail engine; took over " + count + "; gave up 0");
    assert(reports[1].slice.count == static_cast<int>(games.size()));
    checkKeptPositions(coordinator, 0);
    distributed_probe::reset();
}

// While the self-play phase beside the wave has unstarted games (held above
// 0 by the hook), B does not join, though the wave has none left; once it
// has none, B joins.
static void test_arena_tail_waits_for_selfplay() {
    const Network a(tinyNet(), 61), b(tinyNet(), 62);
    ArenaConfig cfg = tinyArena();
    cfg.maxMoves = 0;
    const std::vector<ArenaMatchSpec> wave = gatingWave(a, b);
    distributed_probe::reset();
    distributed_probe::slowEngine("local/naive", 20 * kSlow);   // A: the wave lasts well past the release
    distributed_probe::selfplayUnstarted(1);
    Dir dir("tail_waits");
    SharedLog buf;
    std::ostream log(&buf);
    Coordinator coordinator(tailConfig("local/naive:1"), dir.file("run"),
                            parseHostsText("local cpu_workers=8\n", "h"), &log);
    coordinator.preflight();
    coordinator.beginArena(7);
    const std::string join = "note: generation 7 arena wave 1: local/naive joins the wave's tail\n";
    bool early = true;
    std::thread release([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(1500));   // three of the wave's polls
        early = contains(buf.str(), join);
        distributed_probe::selfplayUnstarted(0);
    });
    const std::vector<MatchResult> results = coordinator.playArena(wave, cfg);
    release.join();
    assert(!early && contains(buf.str(), join));
    checkWave(coordinator, results, wave, cfg);
    checkDynamicReports(coordinator, 0, 1, 8);
    assert(coordinator.arenaReports().size() == 2 && contains(coordinator.arenaReports()[1].note, "tail engine"));
    distributed_probe::reset();
}

// A's session fails once it has returned a game, after B joined (A, with a
// slot for every game, starts them all at once, so B joins at the start):
// its games in flight go back to the queue, and B, idle, may play them as
// any engine would. B joined with no unstarted game left, so every game it
// played and did not take over is a requeued one. The results are complete
// and one engine's. (B may have every game back before A's failure is
// counted, which then counts as only the stream's ending: the failure shows
// in A's log, which the wave keeps. Then B played no requeued game, and A's
// retry may play them too, so B's count is only at least its takeovers.)
static void test_arena_tail_takes_requeued_games() {
    const Network a(tinyNet(), 61), b(tinyNet(), 62);
    ArenaConfig cfg = tinyArena();
    cfg.maxMoves = 0;
    const std::vector<ArenaMatchSpec> wave = gatingWave(a, b);
    distributed_probe::reset();
    distributed_probe::useInProcessTransport(true);
    distributed_probe::slowEngine("fake/naive", 5 * kSlow);   // A
    Dir dir("tail_requeued");
    std::ostringstream log;
    Coordinator coordinator(tailConfig("fake/naive:1"), dir.file("run"), localAndFakeHosts(dir), &log);
    coordinator.preflight();
    coordinator.beginArena(7);
    distributed_probe::failSession("fake/naive", 1, 1);
    checkWave(coordinator, coordinator.playArena(wave, cfg), wave, cfg);
    checkDynamicReports(coordinator, 0, 1, 8);
    const std::string text = log.str();
    assert(contains(text, "note: generation 7 arena wave 1: local/naive joins the wave's tail\n"));
    assert(contains(readText(dir.file("run/arena-work/gen_0007_w1/fake_naive.log")),
                    "azgo: stream, attempt 1 failed: fake: the connection dropped (test)"));
    const std::vector<SliceReport>& reports = coordinator.arenaReports();
    assert(reports.size() == 2 && reports[0].engine == "fake/naive");
    const SliceReport& tail = reports[1];
    assert(tail.engine == "local/naive" && tail.note.rfind("tail engine", 0) == 0);
    assert(tail.slice.count >= static_cast<int>(takenOver(text).size()));
    checkKeptPositions(coordinator, 0);
    distributed_probe::reset();
}

// The production shape: a remote tail engine B (the fake, in process)
// beside a slowed local arena engine A, with selfplay_fallback = stop,
// which a tail engine ignores.
static Config remoteTailConfig() {
    Config c = dynamicConfig("local/naive:1");
    c.selfplayFallback = "stop";
    applyOverride(c, "tail_takeover=true");
    applyOverride(c, "arena_tail_engines=fake/naive:1");
    return c;
}

// B joins at the tail and opens a session, which takes games over (probe,
// commit, takeover) and ends cleanly; the results are one engine's. A
// second wave opens B's session again and ends the same way.
static void test_arena_remote_tail_engine_joins() {
    const Network a(tinyNet(), 61), b(tinyNet(), 62);
    ArenaConfig cfg = tinyArena();
    cfg.maxMoves = 0;
    const std::vector<ArenaMatchSpec> wave = gatingWave(a, b);
    distributed_probe::reset();
    distributed_probe::useInProcessTransport(true);
    distributed_probe::slowEngine("local/naive", 5 * kSlow);   // A
    Dir dir("tail_remote_joins");
    std::ostringstream log;
    Coordinator coordinator(remoteTailConfig(), dir.file("run"), localAndFakeHosts(dir), &log);
    coordinator.preflight();
    coordinator.beginArena(7);
    checkWave(coordinator, coordinator.playArena(wave, cfg), wave, cfg);
    checkDynamicReports(coordinator, 0, 1, 8);
    checkKeptPositions(coordinator, 0);
    std::string text = log.str();
    assert(contains(text, "note: generation 7 arena wave 1: fake/naive joins the wave's tail\n"));
    assert(contains(text, "note: generation 7 arena wave 1: probe of game "));   // its pace is not known yet
    const std::vector<SliceReport>& reports = coordinator.arenaReports();
    assert(reports.size() == 2 && reports[0].engine == "local/naive");
    assert(reports[1].engine == "fake/naive" && reports[1].note.rfind("tail engine", 0) == 0);
    assert(reports[1].slice.count == static_cast<int>(takenOver(text).size()));
    const size_t first = reports.size();
    checkWave(coordinator, coordinator.playArena(wave, cfg), wave, cfg);
    checkDynamicReports(coordinator, first, 2, 8);
    checkKeptPositions(coordinator, first);
    text = log.str();
    assert(contains(text, "note: generation 7 arena wave 2: fake/naive joins the wave's tail\n"));
    assert(!contains(text, "stream failed") && !contains(text, "retired") && !contains(text, "drop unacknowledged"));
    distributed_probe::reset();
}

// B's sessions both fail (each at its hello, long before the slowed wave
// ends): it retires for the wave, though selfplay_fallback = stop, and is
// not readmitted; A plays every game, and the results are complete and
// one engine's.
static void test_arena_remote_tail_engine_fails_and_retires() {
    const Network a(tinyNet(), 61), b(tinyNet(), 62);
    ArenaConfig cfg = tinyArena();
    cfg.maxMoves = 0;
    const std::vector<ArenaMatchSpec> wave = gatingWave(a, b);
    distributed_probe::reset();
    distributed_probe::useInProcessTransport(true);
    distributed_probe::slowEngine("local/naive", 5 * kSlow);   // A
    distributed_probe::failSession("fake/naive", 2, 0);
    Dir dir("tail_remote_fails");
    std::ostringstream log;
    Coordinator coordinator(remoteTailConfig(), dir.file("run"), localAndFakeHosts(dir), &log);
    coordinator.preflight();
    coordinator.beginArena(7);
    checkWave(coordinator, coordinator.playArena(wave, cfg), wave, cfg);
    checkDynamicReports(coordinator, 0, 1, 8);
    checkKeptPositions(coordinator, 0);
    const std::string text = log.str();
    assert(contains(text, "note: generation 7 arena wave 1: fake/naive joins the wave's tail\n"));
    assert(contains(text, "fake/naive retired for this wave (") && !contains(text, "readmitted"));
    assert(contains(readText(dir.file("run/arena-work/gen_0007_w1/fake_naive.log")),
                    "azgo: stream, attempt 2 failed: fake: the connection dropped (test)"));
    const std::vector<SliceReport>& reports = coordinator.arenaReports();
    assert(reports.size() == 2 && reports[0].engine == "local/naive" && reports[0].slice.count == 8);
    assert(reports[1].engine == "fake/naive" && reports[1].slice.count == 0);
    assert(reports[1].note.rfind("tail engine", 0) == 0 && contains(reports[1].note, "retired"));
    distributed_probe::reset();
}

// B's first session fails once it has returned a game (B finishes its
// first takeover long before slowed A finishes its others), and the
// failure, with selfplay_fallback = stop, is only retried: the wave
// completes with each game kept once, B's kept game counted, and the
// results one engine's. (B takes over one game at a time, and the hook
// fails it just as that game is back, so it holds none then.) Whether B's
// retry takes any more over is timing, so it is not checked.
static void test_arena_remote_tail_engine_fails_after_a_game() {
    const Network a(tinyNet(), 61), b(tinyNet(), 62);
    ArenaConfig cfg = tinyArena();
    cfg.maxMoves = 0;
    const std::vector<ArenaMatchSpec> wave = gatingWave(a, b);
    distributed_probe::reset();
    distributed_probe::useInProcessTransport(true);
    distributed_probe::slowEngine("local/naive", 5 * kSlow);   // A
    distributed_probe::failSession("fake/naive", 1, 1);
    Dir dir("tail_remote_fails_after_one");
    std::ostringstream log;
    Coordinator coordinator(remoteTailConfig(), dir.file("run"), localAndFakeHosts(dir), &log);
    coordinator.preflight();
    coordinator.beginArena(7);
    checkWave(coordinator, coordinator.playArena(wave, cfg), wave, cfg);
    checkDynamicReports(coordinator, 0, 1, 8);
    checkKeptPositions(coordinator, 0);
    assert(contains(log.str(), "note: generation 7 arena wave 1: fake/naive joins the wave's tail\n"));
    assert(contains(readText(dir.file("run/arena-work/gen_0007_w1/fake_naive.log")),
                    "azgo: stream, attempt 1 failed: fake: the connection dropped (test)"));
    const std::vector<SliceReport>& reports = coordinator.arenaReports();
    assert(reports.size() == 2 && reports[1].engine == "fake/naive" && reports[1].slice.count >= 1);
    assert(reports[1].note.rfind("tail engine", 0) == 0 && contains(reports[1].note, "1 failed stream"));
    assert(!contains(log.str(), "retired"));
    distributed_probe::reset();
}

// Preflight checks arena_tail_engines as it does arena_engines: an alias
// the hosts file lacks is refused at the start, not at the first wave. A
// machine only of arena_tail_engines that does not answer only warns, even
// with selfplay_fallback = stop: its tail engines sit out.
static void test_preflight_checks_tail_engines() {
    {
        Dir dir("tail_preflight_alias");
        Config c = dynamicConfig("local/naive:1");
        applyOverride(c, "tail_takeover=true");
        applyOverride(c, "arena_tail_engines=mini9/naive:1");
        Coordinator coordinator(c, dir.file("run"), fakeHosts(dir), nullptr);
        std::string error = "accepted";
        try {
            coordinator.preflight();
        } catch (const ConfigError& e) {
            error = e.what();
        }
        assert(contains(error, "mini9") && contains(error, "hosts file"));
    }
    {
        Dir dir("tail_preflight_down");
        Config c = dynamicConfig("local/naive:1");
        c.selfplayFallback = "stop";
        applyOverride(c, "tail_takeover=true");
        applyOverride(c, "arena_tail_engines=fake/naive:1");
        const HostsFile hosts = fakeHosts(dir);
        fs::remove(fakeExe(dir));
        std::ostringstream log;
        Coordinator coordinator(c, dir.file("run"), hosts, &log);
        coordinator.preflight();
        assert(contains(log.str(), "warning: fake unreachable (") && contains(log.str(), "); its tail engines sit out\n"));
    }
}

int main() {
    test_arena_job_round_trip();
    test_arena_result_round_trip();
    test_arena_result_refusals();
    test_run_arena_job_in_process();
    test_run_arena_job_refusals();
    test_selfplay_exe_plays_arena_jobs();
    test_play_arena_equals_play_matches();
    test_play_arena_failures();
    test_arena_manifest();
    test_dynamic_arena_equals_static();
    test_dynamic_arena_two_waves();
    test_dynamic_arena_failures();
    test_readmit_arena();
    test_arena_readmit_after_lost_connection();
    test_dynamic_arena_manifests();
    test_calibration_wave_dynamic();
    test_arena_tail_engine_joins_at_tail();
    test_arena_tail_waits_for_selfplay();
    test_arena_tail_takes_requeued_games();
    test_arena_remote_tail_engine_joins();
    test_arena_remote_tail_engine_fails_and_retires();
    test_arena_remote_tail_engine_fails_after_a_game();
    test_preflight_checks_tail_engines();
    std::printf("test_distributed_arena: OK\n");
    return 0;
}

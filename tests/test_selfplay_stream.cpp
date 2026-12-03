// Self-play and arena streams (azgo/selfplay_stream.hpp): the frames a `selfplay
// --stream` process answers with, the checks the coordinator makes of
// them, and the process's side played in this process on pipes: commands
// in, a game per frame out, each game the one playSelfPlayGames (or, for an
// arena job, playArenaGames) gives; end of file or a bad command stops it.
// Progress frames, and `drop` with its acknowledgement, the same way.
//
// Mark Castelluccio, with assistance from Claude (Anthropic).
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>
#include "azgo/arena_slice.hpp"
#include "azgo/build_info.hpp"
#include "azgo/checkpoint.hpp"
#include "azgo/coordinator.hpp"
#include "azgo/engines.hpp"
#include "azgo/network.hpp"
#include "azgo/run_state.hpp"
#include "azgo/selfplay_slice.hpp"
#include "azgo/selfplay_stream.hpp"
#include "azgo/serialize.hpp"
#include "azgo/subprocess.hpp"

using namespace azgo;

static bool sameRecord(const GameRecord& x, const GameRecord& y) {
    return x.boardSize == y.boardSize && std::memcmp(&x.komi, &y.komi, 4) == 0 && x.moves == y.moves &&
           x.stones == y.stones && x.visits == y.visits &&
           std::memcmp(&x.resultForBlack, &y.resultForBlack, 4) == 0 && x.finalOwnership == y.finalOwnership &&
           x.resigned == y.resigned && x.resignDisabled == y.resignDisabled &&
           x.resignLows[0] == y.resignLows[0] && x.resignLows[1] == y.resignLows[1];
}

static NetConfig streamNet() {
    NetConfig c;
    c.boardSize = 5;
    c.history = 2;
    c.blocks = 1;
    c.filters = 4;
    c.valueHidden = 8;
    return c;
}

// A larger network whose evaluations take long enough (a game of 100
// simulations about 1 s on naive) that a command answered at a game's
// first progress report lands while the game still runs.
static NetConfig slowStreamNet() {
    NetConfig c = streamNet();
    c.blocks = 3;
    c.filters = 64;
    return c;
}

// A stream job for games [0, 8) of generation 2, resignation on with a
// threshold the tiny network crosses, in its own directory with its network.
struct StreamWork {
    std::filesystem::path dir;
    std::string jobPath, jobBytes;
    SelfPlayJob job;
    explicit StreamWork(const std::string& name, int simulations = 8, const NetConfig& netConfig = streamNet())
        : dir(std::filesystem::temp_directory_path() /
              ("azgo_test_stream_" + std::to_string(getpid()) + "_" + name)) {
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        const std::string netPath = (dir / "net_test.azn").string();
        Network net(netConfig, 33);
        saveNetwork(net, netPath);
        job.seed = 11;
        job.generation = 2;
        job.first = 0;
        job.count = 8;
        job.boardSize = 5;
        job.sp.mcts.simulations = simulations;
        job.sp.mcts.batchSize = 4;
        job.sp.temperatureMoves = 4;
        job.sp.komi = 7.5f;
        job.sp.maxMoves = 50;
        job.sp.resignation = true;
        job.sp.resignThreshold = -0.0f;
        job.sp.resignDisabledFraction = 0.5f;
        job.networkFile = "net_test.azn";
        job.networkHash = fileHash(netPath);
        job.buildId = buildId();
        job.inferenceBatch = 64;
        jobBytes = serializeJob(job);
        jobPath = (dir / "g0002_stream_a1.job").string();
        std::ofstream(jobPath, std::ios::binary) << jobBytes;
    }
    Network net() const { return loadNetwork((dir / "net_test.azn").string()); }
    // Writes the job again after a change to it.
    void rewrite() {
        jobBytes = serializeJob(job);
        std::ofstream(jobPath, std::ios::binary | std::ios::trunc) << jobBytes;
    }
    // Games to the end (no resignation): long enough for progress reports.
    void noResignation() {
        job.sp.resignation = false;
        rewrite();
    }
    ~StreamWork() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

template <typename F>
static std::string sliceError(F f) {
    try {
        f();
    } catch (const SliceError& e) {
        return e.what();
    }
    return "";
}

static bool contains(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

// Frames round trip, fed whole or a byte at a time.
static void test_frames_round_trip() {
    StreamWork work("frames");
    const std::vector<GameRecord> games =
        playSelfPlayGames(work.net(), work.job.sp, work.job.seed, work.job.generation, 0, 3, EngineRun{"naive", 1});
    StreamHello hello{fnv1a64(work.jobBytes), buildId(), "naive; test cpu"};
    SliceStats stats;
    stats.seconds = 1.5;
    for (const GameRecord& g : games) stats.positions += g.positions();
    stats.evaluations = 1234;
    std::string bytes = streamHelloFrame(hello);
    for (int i = 0; i < 3; ++i) bytes += streamGameFrame(i, games[static_cast<size_t>(i)], 0.25 * i, 100 + i);
    bytes += streamEndFrame(stats);
    assert(bytes.compare(0, 4, "AZSH") == 0);
    for (bool byteByByte : {false, true}) {
        StreamFrames frames;
        StreamChecker check(work.jobBytes, buildId());
        std::string kinds;
        auto drain = [&] {
            char kind;
            std::string payload;
            while (frames.next(kind, payload)) {
                kinds += kind;
                if (kind == 'H') {
                    const StreamHello h = check.hello(payload);
                    assert(h.jobHash == hello.jobHash && h.buildId == hello.buildId &&
                           h.fingerprint == hello.fingerprint);
                } else if (kind == 'G') {
                    const StreamGame g = check.game(payload);
                    assert(sameRecord(g.record, games[static_cast<size_t>(g.index)]));
                    assert(g.seconds == 0.25 * g.index && g.evaluations == 100 + g.index);
                } else {
                    const SliceStats s = check.end(payload);
                    assert(s.seconds == 1.5 && s.positions == stats.positions && s.evaluations == 1234);
                }
            }
        };
        if (byteByByte) {
            for (char c : bytes) {
                frames.feed(&c, 1);
                drain();
            }
        } else {
            frames.feed(bytes.data(), bytes.size());
            drain();
        }
        assert(kinds == "HGGGE" && frames.buffered() == 0);
    }
}

// Damage anywhere in a frame is caught: it throws or never completes.
static void test_frame_refusals() {
    StreamWork work("frame_refusals");
    const std::vector<GameRecord> games =
        playSelfPlayGames(work.net(), work.job.sp, work.job.seed, work.job.generation, 0, 1, EngineRun{"naive", 1});
    const std::string frame = streamGameFrame(0, games[0], 0.5, 10);
    int caught = 0;
    for (size_t at = 0; at < frame.size(); ++at) {
        std::string bad = frame;
        bad[at] = static_cast<char>(bad[at] ^ 0x5a);
        StreamFrames frames;
        frames.feed(bad.data(), bad.size());
        char kind;
        std::string payload;
        try {
            assert(!frames.next(kind, payload));   // a longer length: still incomplete
        } catch (const SliceError&) {
            ++caught;
        }
    }
    assert(caught > static_cast<int>(frame.size()) - 8);
    // An oversized length and an unknown magic.
    std::string big = frame;
    big[7] = static_cast<char>(0x7f);
    StreamFrames f1;
    f1.feed(big.data(), big.size());
    char kind;
    std::string payload;
    assert(contains(sliceError([&] { f1.next(kind, payload); }), "bytes (at most"));
    StreamFrames f2;
    f2.feed("AZXX\0\0\0\0", 8);
    assert(contains(sliceError([&] { f2.next(kind, payload); }), "wrong magic"));
}

// The coordinator's checks of a session's frames.
static void test_checker_refusals() {
    StreamWork work("checker");
    const std::vector<GameRecord> games =
        playSelfPlayGames(work.net(), work.job.sp, work.job.seed, work.job.generation, 0, 2, EngineRun{"naive", 1});
    auto payloadOf = [](const std::string& frame) { return frame.substr(8, frame.size() - 16); };
    const StreamHello good{fnv1a64(work.jobBytes), buildId(), "naive; test cpu"};
    const std::string hello = payloadOf(streamHelloFrame(good));
    const std::string game0 = payloadOf(streamGameFrame(0, games[0], 0, 1));
    {
        StreamChecker c(work.jobBytes, buildId());
        assert(contains(sliceError([&] { c.game(game0); }), "before the hello"));
        assert(contains(sliceError([&] { c.end(payloadOf(streamEndFrame(SliceStats{}))); }), "before the hello"));
        StreamHello other = good;
        other.jobHash ^= 1;
        assert(contains(sliceError([&] { c.hello(payloadOf(streamHelloFrame(other))); }), "another job"));
        other = good;
        other.buildId = "0000000000000000000000000000000000000000";
        assert(contains(sliceError([&] { c.hello(payloadOf(streamHelloFrame(other))); }), "another commit"));
        other = good;
        other.fingerprint = "";
        assert(contains(sliceError([&] { c.hello(payloadOf(streamHelloFrame(other))); }), "fingerprint"));
        assert(contains(sliceError([&] { c.hello(hello + "x"); }), "trailing bytes"));
        c.hello(hello);
        assert(contains(sliceError([&] { c.hello(hello); }), "second hello"));
        // Outside the job's range, twice, damaged, trailing bytes.
        assert(contains(sliceError([&] { c.game(payloadOf(streamGameFrame(8, games[0], 0, 1))); }), "outside"));
        assert(contains(sliceError([&] { c.game(payloadOf(streamGameFrame(-1, games[0], 0, 1))); }), "outside"));
        // A record that does not replay.
        GameRecord bad = games[1];
        bad.moves[0] = (bad.moves[0] + 1) % 25;
        assert(contains(sliceError([&] { c.game(payloadOf(streamGameFrame(1, bad, 0, 1))); }), "stream game: game 1"));
        assert(contains(sliceError([&] { c.game(game0 + "x"); }), "trailing bytes"));
        c.game(game0);
        assert(contains(sliceError([&] { c.game(game0); }), "returned twice"));
        SliceStats wrong;
        wrong.positions = games[0].positions() + 1;
        assert(contains(sliceError([&] { c.end(payloadOf(streamEndFrame(wrong))); }), "positions"));
        wrong.positions = games[0].positions();
        c.end(payloadOf(streamEndFrame(wrong)));
    }
}

// The process's side, on pipes in this process: commands go in, frames
// come out; each game is the one playSelfPlayGames gives.
struct InProcessStream {
    int toChild[2] = {-1, -1}, fromChild[2] = {-1, -1};
    std::thread thread;
    std::atomic<int> status{-100};
    std::ostringstream err;
    StreamFrames frames;
    // frame() passes progress frames over unless this is false.
    bool skipProgress = true;
    InProcessStream(const std::string& jobPath, int workers) {
        assert(pipe(toChild) == 0 && pipe(fromChild) == 0);
        thread = std::thread([this, jobPath, workers] {
            status = runStreamJob(jobPath, "naive", workers, 0, toChild[0], fromChild[1], err);
            close(fromChild[1]);
            fromChild[1] = -1;
        });
    }
    bool send(const std::string& text) { return writeAll(toChild[1], text); }
    void closeInput() {
        close(toChild[1]);
        toChild[1] = -1;
    }
    // The next frame, or false at end of file.
    bool frame(char& kind, std::string& payload) {
        for (;;) {
            if (frames.next(kind, payload)) {
                if (kind == 'P' && skipProgress) continue;
                return true;
            }
            char buf[4096];
            const ssize_t got = read(fromChild[0], buf, sizeof buf);
            if (got <= 0) return false;
            frames.feed(buf, static_cast<size_t>(got));
        }
    }
    int join() {
        thread.join();
        return status;
    }
    ~InProcessStream() {
        if (thread.joinable()) {
            closeInput();
            thread.join();
        }
        for (int fd : {toChild[0], toChild[1], fromChild[0], fromChild[1]})
            if (fd >= 0) close(fd);
    }
};

static void test_run_stream_in_process() {
    StreamWork work("inproc");
    const std::vector<GameRecord> whole = playSelfPlayGames(work.net(), work.job.sp, work.job.seed,
                                                            work.job.generation, 0, 8, EngineRun{"naive", 1});
    for (int workers : {1, 3}) {
        InProcessStream s(work.jobPath, workers);
        StreamChecker check(work.jobBytes, buildId());
        char kind;
        std::string payload;
        assert(s.frame(kind, payload) && kind == 'H');
        assert(check.hello(payload).fingerprint == engineFingerprint("naive"));
        // Ask for a few, out of order; then more as games come back.
        std::vector<int> ask = {6, 1, 3, 0, 7};
        for (int i : {6, 1}) assert(s.send("play " + std::to_string(i) + "\n"));
        size_t asked = 2;
        std::map<int, GameRecord> got;
        while (got.size() < ask.size()) {
            assert(s.frame(kind, payload) && kind == 'G');
            StreamGame g = check.game(payload);
            assert(g.evaluations > 0 && g.seconds >= 0);
            got[g.index] = std::move(g.record);
            if (asked < ask.size()) assert(s.send("play " + std::to_string(ask[asked++]) + "\n"));
        }
        assert(s.send("end\n"));
        assert(s.frame(kind, payload) && kind == 'E');
        const SliceStats stats = check.end(payload);
        assert(stats.evaluations > 0);
        assert(!s.frame(kind, payload));   // the process's end of file
        assert(s.join() == 0);
        for (const auto& [i, r] : got) assert(sameRecord(r, whole[static_cast<size_t>(i)]));
    }
    // `end` at once: no game, an end frame.
    InProcessStream s(work.jobPath, 2);
    assert(s.send("end\n"));
    char kind;
    std::string payload;
    assert(s.frame(kind, payload) && kind == 'H' && s.frame(kind, payload) && kind == 'E');
    assert(s.join() == 0);
}

// End of file before `end` (the coordinator is gone) stops games in flight
// at once; a bad command, an index asked twice or outside the job stop it
// too; a bad job never says hello.
static void test_run_stream_refusals() {
    StreamWork work("refusals", 400);
    {
        InProcessStream s(work.jobPath, 2);
        assert(s.send("play 0\nplay 1\n"));
        const auto start = std::chrono::steady_clock::now();
        s.closeInput();
        assert(s.join() == 1);
        assert(std::chrono::steady_clock::now() - start < std::chrono::seconds(5));
        assert(contains(s.err.str(), "stdin closed before `end`"));
    }
    for (const std::string& bad : {std::string("play 8\n"), std::string("play 2\nplay 2\n"),
                                   std::string("stop\n"), std::string("play 1x\n"), std::string(80, 'p')}) {
        InProcessStream s(work.jobPath, 2);
        assert(s.send(bad));
        assert(s.join() == 1);
        assert(contains(s.err.str(), "selfplay: "));
    }
    {
        StreamWork wrong("wrong_build");
        wrong.job.buildId = "0000000000000000000000000000000000000000";
        std::ofstream(wrong.jobPath, std::ios::binary | std::ios::trunc) << serializeJob(wrong.job);
        InProcessStream s(wrong.jobPath, 1);
        char kind;
        std::string payload;
        assert(!s.frame(kind, payload));   // no hello
        assert(s.join() == 1 && contains(s.err.str(), "build ID mismatch"));
    }
}

// A child process with pipes: what it writes comes back, its stdin's end
// ends it, stop() ends one that would not, a write to one that is gone
// fails quietly, and a program that cannot start reads as end of file.
static void test_child_process() {
    {
        ChildProcess cat({"cat"}, "");
        assert(cat.pid() > 0 && cat.send("hello\n"));
        std::string got;
        char buf[64];
        while (got.size() < 6) {
            const long n = cat.receive(buf, sizeof buf, 5.0);
            assert(n > 0);
            got.append(buf, static_cast<size_t>(n));
        }
        assert(got == "hello\n");
        assert(cat.receive(buf, sizeof buf, 0.05) == -1);   // nothing more for now
        cat.stop();
        const ProcessResult r = cat.wait();
        assert(r.cancelled);
    }
    {
        ChildProcess sleeper({"sleep", "600"}, "");
        const auto start = std::chrono::steady_clock::now();
        sleeper.stop();
        sleeper.wait();
        assert(std::chrono::steady_clock::now() - start < std::chrono::seconds(10));
    }
    {
        ChildProcess quick({"true"}, "");
        char buf[8];
        while (quick.receive(buf, sizeof buf, 5.0) != 0) {
        }
        assert(quick.wait().exitCode == 0);
        assert(!quick.send(std::string(1 << 20, 'x')));   // gone: false, no SIGPIPE
    }
    {
        ChildProcess missing({"/nonexistent/azgo-program"}, "");
        char buf[8];
        assert(missing.receive(buf, sizeof buf, 1.0) == 0);
        const ProcessResult r = missing.wait();
        assert(r.exitCode != 0);
    }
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
}

// The real selfplay binary through the subprocess transport, and
// runStreamJob through the in-process transport, answer a stream exactly
// as playSelfPlayGames plays its games.
static void test_transports_stream() {
    StreamWork work("transport");
    const std::vector<GameRecord> whole = playSelfPlayGames(work.net(), work.job.sp, work.job.seed,
                                                            work.job.generation, 0, 8, EngineRun{"naive", 1});
    MachineSettings m;
    m.alias = "fake";
    m.exe = AZGO_SELFPLAY_EXE;
    m.workdir = work.dir.string();
    for (bool inProcess : {false, true}) {
        std::unique_ptr<Transport> t;
        if (inProcess) t = std::make_unique<InProcessTransport>(m);
        else t = makeTransport(m);
        const std::string log = (work.dir / "stream.log").string();
        std::unique_ptr<StreamChannel> c =
            t->openStream({"--stream", "--job", work.jobPath, "--backend", "naive", "--workers", "2"}, log);
        StreamFrames frames;
        StreamChecker check(work.jobBytes, buildId());
        auto frame = [&](char& kind, std::string& payload) {
            for (;;) {
                if (frames.next(kind, payload)) {
                    if (kind == 'P') {
                        check.progress(payload);
                        continue;
                    }
                    return true;
                }
                char buf[4096];
                const long n = c->receive(buf, sizeof buf, 30.0);
                assert(n != -1);
                if (n == 0) return false;
                frames.feed(buf, static_cast<size_t>(n));
            }
        };
        char kind;
        std::string payload;
        assert(frame(kind, payload) && kind == 'H');
        check.hello(payload);
        assert(c->send("play 4\nplay 2\nplay 7\n"));
        std::map<int, GameRecord> got;
        while (got.size() < 3) {
            assert(frame(kind, payload) && kind == 'G');
            StreamGame g = check.game(payload);
            got[g.index] = std::move(g.record);
        }
        assert(c->send("end\n"));
        assert(frame(kind, payload) && kind == 'E');
        check.end(payload);
        assert(!frame(kind, payload));
        assert(c->wait().exitCode == 0);
        for (const auto& [i, r] : got) assert(sameRecord(r, whole[static_cast<size_t>(i)]));
        // Stopped in the middle: it ends promptly, not with 0.
        StreamWork slow("transport_slow", 400);
        std::unique_ptr<StreamChannel> d =
            t->openStream({"--stream", "--job", slow.jobPath, "--backend", "naive", "--workers", "1"}, log);
        assert(d->send("play 0\n"));
        const auto start = std::chrono::steady_clock::now();
        d->stop();
        assert(d->wait().exitCode != 0);
        assert(std::chrono::steady_clock::now() - start < std::chrono::seconds(10));
    }
}

// writeAll to a pipe nobody reads fails without killing the process.
static void test_write_all_without_sigpipe() {
    int fds[2];
    assert(pipe(fds) == 0);
    close(fds[0]);
    assert(!writeAll(fds[1], "hello"));
    close(fds[1]);
}

// ---- arena streams ------------------------------------------------------------------

static bool sameArenaGame(const ArenaGameResult& x, const ArenaGameResult& y) {
    return std::memcmp(&x.scoreA, &y.scoreA, sizeof(double)) == 0 && x.moves == y.moves;
}

// An arena stream job: three full matches (first = 0) of 3, 2 and 3 games,
// a vs b, a vs a bot with overrides, and b vs a with random symmetry, in
// its own directory with its two networks.
struct ArenaStreamWork {
    std::filesystem::path dir;
    std::string jobPath, jobBytes;
    ArenaJob job;
    std::unique_ptr<Network> a, b;
    explicit ArenaStreamWork(const std::string& name, int simulations = 8)
        : dir(std::filesystem::temp_directory_path() /
              ("azgo_test_stream_arena_" + std::to_string(getpid()) + "_" + name)) {
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        a = std::make_unique<Network>(streamNet(), 41);
        b = std::make_unique<Network>(streamNet(), 42);
        saveNetwork(*a, (dir / "net_a.azn").string());
        saveNetwork(*b, (dir / "net_b.azn").string());
        job.boardSize = 5;
        job.cfg.simulations = simulations;
        job.cfg.mctsBatch = 4;
        job.cfg.cPuct = 1.25f;
        job.cfg.temperatureMoves = 2;
        job.cfg.komi = 7.5f;
        job.cfg.maxMoves = 50;
        job.networks = {{"net_a.azn", fileHash((dir / "net_a.azn").string())},
                        {"net_b.azn", fileHash((dir / "net_b.azn").string())}};
        ArenaJobPlayer pa{0}, pb{1}, bot{-1, 6}, special{0, 12, false, 2.0f, 2}, symmetric{1, 0, true};
        job.ranges = {{pa, pb, 501, 0, 3}, {special, bot, 502, 0, 2}, {symmetric, pa, 503, 0, 3}};
        job.buildId = buildId();
        job.inferenceBatch = 64;
        write();
    }
    void write() {
        jobBytes = serializeArenaJob(job);
        jobPath = (dir / "arena_g0002_w1_s_a1.job").string();
        std::ofstream(jobPath, std::ios::binary | std::ios::trunc) << jobBytes;
    }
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
    ~ArenaStreamWork() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

static void test_arena_frames_round_trip() {
    ArenaStreamWork work("frames");
    const std::vector<ArenaGameResult> games =
        playArenaGames(work.ranges(), work.job.cfg, EngineRun{"naive", 1, 64});
    assert(games.size() == 8);
    StreamHello hello{fnv1a64(work.jobBytes), buildId(), "naive; test cpu"};
    SliceStats stats;
    stats.seconds = 1.5;
    stats.evaluations = 1234;
    std::string bytes = streamHelloFrame(hello);
    for (int i : {5, 0, 7}) {
        bytes += streamArenaGameFrame(i, games[static_cast<size_t>(i)], 0.25 * i, 100 + i);
        stats.positions += static_cast<long long>(games[static_cast<size_t>(i)].moves.size());
    }
    bytes += streamEndFrame(stats);
    assert(bytes.compare(0, 4, "AZSH") == 0);
    for (bool byteByByte : {false, true}) {
        StreamFrames frames;
        StreamChecker check(work.jobBytes, buildId());
        assert(check.arena() && check.arenaJob().games() == 8);
        std::string kinds;
        auto drain = [&] {
            char kind;
            std::string payload;
            while (frames.next(kind, payload)) {
                kinds += kind;
                if (kind == 'H') check.hello(payload);
                else if (kind == 'A') {
                    const StreamArenaGame g = check.arenaGame(payload);
                    assert(sameArenaGame(g.result, games[static_cast<size_t>(g.index)]));
                    assert(g.seconds == 0.25 * g.index && g.evaluations == 100 + g.index);
                } else {
                    const SliceStats s = check.end(payload);
                    assert(s.positions == stats.positions && s.evaluations == 1234);
                }
            }
        };
        if (byteByByte) {
            for (char c : bytes) {
                frames.feed(&c, 1);
                drain();
            }
        } else {
            frames.feed(bytes.data(), bytes.size());
            drain();
        }
        assert(kinds == "HAAAE" && frames.buffered() == 0);
    }
    // The frame's magic.
    const std::string one = streamArenaGameFrame(0, games[0], 0, 1);
    assert(one.compare(0, 4, "AZSA") == 0);
    // A self-play job's checker is not an arena checker.
    StreamWork sp("arena_frames_sp");
    StreamChecker spCheck(sp.jobBytes, buildId());
    assert(!spCheck.arena());
}

static void test_arena_checker_refusals() {
    ArenaStreamWork work("checker");
    const std::vector<ArenaGameResult> games =
        playArenaGames(work.ranges(), work.job.cfg, EngineRun{"naive", 1, 64});
    auto payloadOf = [](const std::string& frame) { return frame.substr(8, frame.size() - 16); };
    const StreamHello good{fnv1a64(work.jobBytes), buildId(), "naive; test cpu"};
    const std::string hello = payloadOf(streamHelloFrame(good));
    const std::string game0 = payloadOf(streamArenaGameFrame(0, games[0], 0, 1));
    {
        StreamChecker c(work.jobBytes, buildId());
        assert(contains(sliceError([&] { c.arenaGame(game0); }), "before the hello"));
        c.hello(hello);
        assert(contains(sliceError([&] { c.arenaGame(payloadOf(streamArenaGameFrame(8, games[0], 0, 1))); }),
                        "outside"));
        assert(contains(sliceError([&] { c.arenaGame(payloadOf(streamArenaGameFrame(-1, games[0], 0, 1))); }),
                        "outside"));
        // A game that does not replay: a move changed, then a score flipped.
        ArenaGameResult bad = games[1];
        bad.moves[0] = (bad.moves[0] + 1) % 25;
        assert(contains(sliceError([&] { c.arenaGame(payloadOf(streamArenaGameFrame(1, bad, 0, 1))); }),
                        "stream arena game"));
        bad = games[1];
        bad.scoreA = 1 - bad.scoreA;
        assert(contains(sliceError([&] { c.arenaGame(payloadOf(streamArenaGameFrame(1, bad, 0, 1))); }), "score"));
        assert(contains(sliceError([&] { c.arenaGame(game0 + "x"); }), "trailing bytes"));
        c.arenaGame(game0);
        assert(contains(sliceError([&] { c.arenaGame(game0); }), "returned twice"));
        // A self-play frame kind is refused on an arena job.
        assert(contains(sliceError([&] { c.game(game0); }), "arena"));
        SliceStats wrong;
        wrong.positions = static_cast<long long>(games[0].moves.size()) + 1;
        assert(contains(sliceError([&] { c.end(payloadOf(streamEndFrame(wrong))); }), "positions"));
        wrong.positions = static_cast<long long>(games[0].moves.size());
        c.end(payloadOf(streamEndFrame(wrong)));
    }
    {
        // A self-play checker refuses an arena game; an arena checker, a self-play one.
        StreamWork sp("arena_checker_sp");
        StreamChecker c(sp.jobBytes, buildId());
        c.hello(payloadOf(streamHelloFrame({fnv1a64(sp.jobBytes), buildId(), "naive; test cpu"})));
        assert(contains(sliceError([&] { c.arenaGame(game0); }), "self-play"));
        const GameRecord rec = playSelfPlayGames(sp.net(), sp.job.sp, sp.job.seed, sp.job.generation, 0, 1,
                                                 EngineRun{"naive", 1})[0];
        StreamChecker a(work.jobBytes, buildId());
        a.hello(hello);
        assert(contains(sliceError([&] { a.game(payloadOf(streamGameFrame(0, rec, 0, 1))); }), "arena"));
    }
    {
        // A stream job's ranges are full matches.
        ArenaStreamWork late("checker_late");
        late.job.ranges[0].first = 1;
        late.write();
        assert(contains(sliceError([&] { StreamChecker c(late.jobBytes, buildId()); }), "full match"));
    }
}

// An arena job over the in-process pipes: out-of-order play lines, then end.
// The games are the ones playArenaGames plays.
static void test_run_arena_stream_in_process() {
    ArenaStreamWork work("inproc");
    const std::vector<ArenaGameResult> whole =
        playArenaGames(work.ranges(), work.job.cfg, EngineRun{"naive", 1, 64});
    for (int workers : {1, 3}) {
        InProcessStream s(work.jobPath, workers);
        StreamChecker check(work.jobBytes, buildId());
        char kind;
        std::string payload;
        assert(s.frame(kind, payload) && kind == 'H');
        assert(check.hello(payload).fingerprint == engineFingerprint("naive"));
        const std::vector<int> ask = {6, 1, 3, 0, 7, 4};
        for (int i : {6, 1}) assert(s.send("play " + std::to_string(i) + "\n"));
        size_t asked = 2;
        std::map<int, ArenaGameResult> got;
        while (got.size() < ask.size()) {
            assert(s.frame(kind, payload) && kind == 'A');
            StreamArenaGame g = check.arenaGame(payload);
            assert(g.evaluations > 0 && g.seconds >= 0);
            got[g.index] = std::move(g.result);
            if (asked < ask.size()) assert(s.send("play " + std::to_string(ask[asked++]) + "\n"));
        }
        assert(s.send("end\n"));
        assert(s.frame(kind, payload) && kind == 'E');
        assert(check.end(payload).evaluations > 0);
        assert(!s.frame(kind, payload));
        assert(s.join() == 0);
        for (const auto& [i, r] : got) assert(sameArenaGame(r, whole[static_cast<size_t>(i)]));
    }
    {
        // An index outside the job's games, and one asked twice, stop it.
        for (const std::string& bad : {std::string("play 8\n"), std::string("play 2\nplay 2\n")}) {
            InProcessStream s(work.jobPath, 2);
            assert(s.send(bad));
            assert(s.join() == 1);
            assert(contains(s.err.str(), "selfplay: "));
        }
        // A stream job whose ranges do not start at 0 is refused.
        ArenaStreamWork late("inproc_late");
        late.job.ranges[1].first = 2;
        late.write();
        InProcessStream s(late.jobPath, 1);
        char kind;
        std::string payload;
        assert(!s.frame(kind, payload));
        assert(s.join() == 1 && contains(s.err.str(), "full match"));
    }
}

// The real selfplay binary streams an arena job.
static void test_run_arena_stream_child() {
    ArenaStreamWork work("child");
    const std::vector<ArenaGameResult> whole =
        playArenaGames(work.ranges(), work.job.cfg, EngineRun{"naive", 1, 64});
    MachineSettings m;
    m.alias = "fake";
    m.exe = AZGO_SELFPLAY_EXE;
    m.workdir = work.dir.string();
    std::unique_ptr<Transport> t = makeTransport(m);
    std::unique_ptr<StreamChannel> c = t->openStream(
        {"--stream", "--job", work.jobPath, "--backend", "naive", "--workers", "2"}, (work.dir / "stream.log").string());
    StreamFrames frames;
    StreamChecker check(work.jobBytes, buildId());
    auto frame = [&](char& kind, std::string& payload) {
        for (;;) {
            if (frames.next(kind, payload)) {
                if (kind == 'P') {
                    check.progress(payload);
                    continue;
                }
                return true;
            }
            char buf[4096];
            const long n = c->receive(buf, sizeof buf, 30.0);
            assert(n != -1);
            if (n == 0) return false;
            frames.feed(buf, static_cast<size_t>(n));
        }
    };
    char kind;
    std::string payload;
    assert(frame(kind, payload) && kind == 'H');
    check.hello(payload);
    assert(c->send("play 7\nplay 0\nplay 4\nplay 2\n"));
    std::map<int, ArenaGameResult> got;
    while (got.size() < 4) {
        assert(frame(kind, payload) && kind == 'A');
        StreamArenaGame g = check.arenaGame(payload);
        got[g.index] = std::move(g.result);
    }
    assert(c->send("end\n"));
    assert(frame(kind, payload) && kind == 'E');
    check.end(payload);
    assert(!frame(kind, payload));
    assert(c->wait().exitCode == 0);
    for (const auto& [i, r] : got) assert(sameArenaGame(r, whole[static_cast<size_t>(i)]));
}

// ---- progress and drops ------------------------------------------------------------

static std::string payloadOfFrame(const std::string& frame) { return frame.substr(8, frame.size() - 16); }

// A running game reports its progress (each report a new multiple of 10 x
// simulations evaluations) before its game frame; the frames round trip.
static void test_progress_frames() {
    {
        const std::string p = streamProgressFrame(3, 160, 1.25), d = streamDroppedFrame(5);
        assert(p.compare(0, 4, "AZSP") == 0 && d.compare(0, 4, "AZSD") == 0);
        StreamFrames frames;
        const std::string both = p + d;
        for (char c : both) frames.feed(&c, 1);
        char kind;
        std::string payload;
        assert(frames.next(kind, payload) && kind == 'P');
        assert(frames.next(kind, payload) && kind == 'D' && !frames.next(kind, payload));
    }
    StreamWork work("progress");
    work.noResignation();
    const long long every = 10 * work.job.sp.mcts.simulations;
    const GameRecord whole = playSelfPlayGames(work.net(), work.job.sp, work.job.seed, work.job.generation, 6, 1,
                                               EngineRun{"naive", 1})[0];
    InProcessStream s(work.jobPath, 1);
    s.skipProgress = false;
    StreamChecker check(work.jobBytes, buildId());
    char kind;
    std::string payload;
    assert(s.frame(kind, payload) && kind == 'H');
    check.hello(payload);
    assert(s.send("play 6\n"));
    long long last = 0;
    int reports = 0;
    for (;;) {
        assert(s.frame(kind, payload));
        if (kind == 'P') {
            const StreamProgress p = check.progress(payload);
            assert(p.index == 6 && !p.late && p.seconds >= 0);
            assert(p.evaluations > last && p.evaluations / every > last / every);
            last = p.evaluations;
            ++reports;
            continue;
        }
        assert(kind == 'G');
        const StreamGame g = check.game(payload);
        assert(g.index == 6 && !g.late && g.evaluations >= last && sameRecord(g.record, whole));
        break;
    }
    assert(reports >= 2);   // game 6 is 31 plies to the end
    assert(s.send("end\n"));
    assert(s.frame(kind, payload) && kind == 'E');
    check.end(payload);
    assert(s.join() == 0);
}

// An arena stream reports progress too, each game's before its frame.
static void test_arena_progress_frames() {
    ArenaStreamWork work("progress");
    InProcessStream s(work.jobPath, 1);
    s.skipProgress = false;
    StreamChecker check(work.jobBytes, buildId());
    char kind;
    std::string payload;
    assert(s.frame(kind, payload) && kind == 'H');
    check.hello(payload);
    assert(s.send("play 0\nplay 5\n"));
    std::set<int> done;
    int reports = 0;
    while (done.size() < 2) {
        assert(s.frame(kind, payload));
        if (kind == 'P') {
            const StreamProgress p = check.progress(payload);
            assert((p.index == 0 || p.index == 5) && !done.count(p.index));
            ++reports;
            continue;
        }
        assert(kind == 'A');
        done.insert(check.arenaGame(payload).index);
    }
    assert(reports >= 1);
    assert(s.send("end\n"));
    assert(s.frame(kind, payload) && kind == 'E');
    check.end(payload);
    assert(s.join() == 0);
}

// `drop` of a running game: it is abandoned (no game frame), the process
// answers AZSD, and the end frame leaves the game out. The drop is sent at
// game 0's first progress report; on the slow network the game is nearly
// always still running when it lands, but if it ended first, its game
// frame comes back late before the AZSD, which is also correct: the
// checker classifies the frames, so either way passes.
static void test_drop_running_game() {
    StreamWork work("drop_running", 100, slowStreamNet());
    work.noResignation();
    const GameRecord one = playSelfPlayGames(work.net(), work.job.sp, work.job.seed, work.job.generation, 1, 1,
                                             EngineRun{"naive", 1})[0];
    InProcessStream s(work.jobPath, 2);
    s.skipProgress = false;
    StreamChecker check(work.jobBytes, buildId());
    char kind;
    std::string payload;
    assert(s.frame(kind, payload) && kind == 'H');
    check.hello(payload);
    assert(s.send("play 0\nplay 1\n"));
    bool dropSent = false, acknowledged = false, oneBack = false, lateGame = false;
    while (!acknowledged || !oneBack) {
        assert(s.frame(kind, payload));
        if (kind == 'P') {
            const StreamProgress p = check.progress(payload);
            if (p.index == 0 && !dropSent) {
                assert(!p.late);
                assert(s.send("drop 0\n"));
                check.dropped(0);
                dropSent = true;
            } else if (p.index == 0) {
                assert(p.late && !acknowledged);
            }
        } else if (kind == 'D') {
            assert(dropSent && check.droppedAck(payload) == 0);
            acknowledged = true;
        } else {
            assert(kind == 'G');
            const StreamGame g = check.game(payload);
            if (g.index == 0) {   // ended before the drop landed: the dropped copy's
                assert(dropSent && g.late && !acknowledged);
                lateGame = true;
            } else {
                assert(g.index == 1 && !g.late && sameRecord(g.record, one));
                oneBack = true;
            }
        }
    }
    assert(s.send("end\n"));
    assert(s.frame(kind, payload) && kind == 'E');
    const SliceStats stats = check.end(payload);
    assert(stats.positions == one.positions());
    assert(!s.frame(kind, payload));
    assert(s.join() == 0);
    std::printf("test_drop_running_game: %s\n",
                lateGame ? "game 0 ended before the drop (late frame, then AZSD)" : "game 0 abandoned while running");
}

// `drop` of a game whose frame was already written still answers AZSD; the
// game's positions leave the end frame and the checker's count alike, and
// the index may be played again.
static void test_drop_finished_game() {
    StreamWork work("drop_finished");
    const GameRecord two = playSelfPlayGames(work.net(), work.job.sp, work.job.seed, work.job.generation, 2, 1,
                                             EngineRun{"naive", 1})[0];
    InProcessStream s(work.jobPath, 1);
    StreamChecker check(work.jobBytes, buildId());
    char kind;
    std::string payload;
    assert(s.frame(kind, payload) && kind == 'H');
    check.hello(payload);
    assert(s.send("play 2\n"));
    assert(s.frame(kind, payload) && kind == 'G');
    assert(!check.game(payload).late);
    assert(s.send("drop 2\n"));
    check.dropped(2);
    assert(s.frame(kind, payload) && kind == 'D' && check.droppedAck(payload) == 2);
    assert(s.send("play 2\n"));
    assert(s.frame(kind, payload) && kind == 'G');
    const StreamGame again = check.game(payload);
    assert(again.index == 2 && !again.late && sameRecord(again.record, two));
    assert(s.send("drop 2\n"));
    check.dropped(2);
    assert(s.frame(kind, payload) && kind == 'D' && check.droppedAck(payload) == 2);
    assert(s.send("end\n"));
    assert(s.frame(kind, payload) && kind == 'E');
    assert(check.end(payload).positions == 0);
    assert(s.join() == 0);
}

// An arena stream answers `drop` of a game already written the same way:
// AZSD, and its plies leave the end frame.
static void test_arena_drop_finished_game() {
    ArenaStreamWork work("drop_finished");
    InProcessStream s(work.jobPath, 1);
    StreamChecker check(work.jobBytes, buildId());
    char kind;
    std::string payload;
    assert(s.frame(kind, payload) && kind == 'H');
    check.hello(payload);
    assert(s.send("play 0\nplay 3\n"));
    std::map<int, size_t> plies;
    while (plies.size() < 2) {
        assert(s.frame(kind, payload) && kind == 'A');
        const StreamArenaGame g = check.arenaGame(payload);
        plies[g.index] = g.result.moves.size();
    }
    assert(s.send("drop 0\n"));
    check.dropped(0);
    assert(s.frame(kind, payload) && kind == 'D' && check.droppedAck(payload) == 0);
    assert(s.send("end\n"));
    assert(s.frame(kind, payload) && kind == 'E');
    assert(check.end(payload).positions == static_cast<long long>(plies[3]));
    assert(s.join() == 0);
}

// `drop` of a game not yet started removes it at once; `play` of it again
// after its AZSD plays it as a fresh game. One worker and one write: the
// worker starts game 0 and game 1 waits in the queue (first in, first out)
// when `drop 1` is read. Frames for 1 before its AZSD would be the dropped
// copy's, flagged late, should the worker ever reach it first.
static void test_drop_then_play_again() {
    StreamWork work("drop_replay");
    const std::vector<GameRecord> whole =
        playSelfPlayGames(work.net(), work.job.sp, work.job.seed, work.job.generation, 0, 2, EngineRun{"naive", 1});
    InProcessStream s(work.jobPath, 1);
    s.skipProgress = false;
    StreamChecker check(work.jobBytes, buildId());
    char kind;
    std::string payload;
    assert(s.frame(kind, payload) && kind == 'H');
    check.hello(payload);
    assert(s.send("play 0\nplay 1\ndrop 1\n"));
    check.dropped(1);
    bool zeroBack = false, acknowledged = false;
    while (!acknowledged) {
        assert(s.frame(kind, payload));
        if (kind == 'D') {
            assert(check.droppedAck(payload) == 1);
            acknowledged = true;
        } else if (kind == 'P') {
            const StreamProgress p = check.progress(payload);
            assert(p.index == 0 ? !p.late : (p.index == 1 && p.late));
        } else {
            assert(kind == 'G');
            const StreamGame g = check.game(payload);
            if (g.index == 1) {
                assert(g.late);
            } else {
                assert(g.index == 0 && !g.late && sameRecord(g.record, whole[0]));
                zeroBack = true;
            }
        }
    }
    assert(s.send("play 1\n"));
    bool oneBack = false;
    while (!zeroBack || !oneBack) {
        assert(s.frame(kind, payload));
        if (kind == 'P') {
            assert(!check.progress(payload).late);
            continue;
        }
        assert(kind == 'G');
        const StreamGame g = check.game(payload);
        assert(!g.late && sameRecord(g.record, whole[static_cast<size_t>(g.index)]));
        (g.index == 0 ? zeroBack : oneBack) = true;
    }
    assert(s.send("end\n"));
    assert(s.frame(kind, payload) && kind == 'E');
    assert(check.end(payload).positions == whole[0].positions() + whole[1].positions());
    assert(s.join() == 0);
}

// A drop of an index never asked for, a second drop before its AZSD, or a
// malformed drop stops the process as a bad command does.
static void test_drop_refusals() {
    StreamWork work("drop_refusals", 400);
    for (const std::string& bad : {std::string("drop 3\n"), std::string("play 2\ndrop 2\ndrop 2\n"),
                                   std::string("drop 1x\n"), std::string("drop\n")}) {
        InProcessStream s(work.jobPath, 2);
        assert(s.send(bad));
        assert(s.join() == 1);
        assert(contains(s.err.str(), "selfplay: "));
    }
}

// The checker's side of a drop: frames for a dropped index before its
// AZSD come back late (unchecked, uncounted, never refused); the AZSD
// clears the mark; a game returned and then dropped stops counting.
static void test_drop_late_frame() {
    StreamWork work("late");
    const std::vector<GameRecord> games =
        playSelfPlayGames(work.net(), work.job.sp, work.job.seed, work.job.generation, 0, 2, EngineRun{"naive", 1});
    const std::string hello = payloadOfFrame(streamHelloFrame({fnv1a64(work.jobBytes), buildId(), "naive; test cpu"}));
    const std::string game0 = payloadOfFrame(streamGameFrame(0, games[0], 0, 1));
    const std::string game1 = payloadOfFrame(streamGameFrame(1, games[1], 0, 1));
    StreamChecker c(work.jobBytes, buildId());
    assert(contains(sliceError([&] { c.droppedAck(payloadOfFrame(streamDroppedFrame(0))); }), "before the hello"));
    c.hello(hello);
    c.dropped(0);
    assert(contains(sliceError([&] { c.dropped(0); }), "dropped twice"));
    assert(contains(sliceError([&] { c.dropped(8); }), "outside"));
    StreamGame g = c.game(game0);
    assert(g.index == 0 && g.late);
    // A late frame is not checked: even a record that does not replay.
    GameRecord bad = games[0];
    bad.moves[0] = (bad.moves[0] + 1) % 25;
    assert(c.game(payloadOfFrame(streamGameFrame(0, bad, 0, 1))).late);
    assert(c.progress(payloadOfFrame(streamProgressFrame(0, 80, 0.5))).late);
    assert(c.droppedAck(payloadOfFrame(streamDroppedFrame(0))) == 0);
    assert(contains(sliceError([&] { c.droppedAck(payloadOfFrame(streamDroppedFrame(0))); }), "not dropped"));
    assert(contains(sliceError([&] { c.droppedAck(payloadOfFrame(streamDroppedFrame(1))); }), "not dropped"));
    // After the AZSD, game 0 is an ordinary game again.
    g = c.game(game0);
    assert(g.index == 0 && !g.late);
    // Game 1 returned, then dropped: forgotten, positions and all.
    assert(!c.game(game1).late);
    c.dropped(1);
    assert(contains(sliceError([&] { c.droppedAck(payloadOfFrame(streamDroppedFrame(1)) + "x"); }),
                    "trailing bytes"));
    assert(c.droppedAck(payloadOfFrame(streamDroppedFrame(1))) == 1);
    SliceStats stats;
    stats.positions = games[0].positions() + games[1].positions();
    assert(contains(sliceError([&] { c.end(payloadOfFrame(streamEndFrame(stats))); }), "positions"));
    stats.positions = games[0].positions();
    c.end(payloadOfFrame(streamEndFrame(stats)));

    // An arena checker the same way.
    ArenaStreamWork arena("late");
    const std::vector<ArenaGameResult> results =
        playArenaGames(arena.ranges(), arena.job.cfg, EngineRun{"naive", 1, 64});
    StreamChecker a(arena.jobBytes, buildId());
    a.hello(payloadOfFrame(streamHelloFrame({fnv1a64(arena.jobBytes), buildId(), "naive; test cpu"})));
    const std::string arena2 = payloadOfFrame(streamArenaGameFrame(2, results[2], 0, 1));
    assert(!a.arenaGame(arena2).late);
    a.dropped(2);
    assert(a.arenaGame(arena2).late);
    assert(a.droppedAck(payloadOfFrame(streamDroppedFrame(2))) == 2);
    stats.positions = 0;
    a.end(payloadOfFrame(streamEndFrame(stats)));
}

// Progress before the hello, for an index outside the job, for a game
// already returned, or with trailing bytes is refused.
static void test_checker_refuses_progress() {
    StreamWork work("progress_refusals");
    const GameRecord game0 = playSelfPlayGames(work.net(), work.job.sp, work.job.seed, work.job.generation, 0, 1,
                                               EngineRun{"naive", 1})[0];
    const std::string hello = payloadOfFrame(streamHelloFrame({fnv1a64(work.jobBytes), buildId(), "naive; test cpu"}));
    auto progress = [](int i) { return payloadOfFrame(streamProgressFrame(i, 80, 1.5)); };
    StreamChecker c(work.jobBytes, buildId());
    assert(contains(sliceError([&] { c.progress(progress(0)); }), "before the hello"));
    c.hello(hello);
    assert(contains(sliceError([&] { c.progress(progress(8)); }), "outside"));
    assert(contains(sliceError([&] { c.progress(progress(-1)); }), "outside"));
    assert(contains(sliceError([&] { c.progress(progress(3) + "x"); }), "trailing bytes"));
    const StreamProgress p = c.progress(progress(3));
    assert(p.index == 3 && p.evaluations == 80 && p.seconds == 1.5 && !p.late);
    c.game(payloadOfFrame(streamGameFrame(0, game0, 0, 1)));
    assert(contains(sliceError([&] { c.progress(progress(0)); }), "returned"));

    ArenaStreamWork arena("progress_refusals");
    StreamChecker a(arena.jobBytes, buildId());
    assert(contains(sliceError([&] { a.progress(progress(0)); }), "before the hello"));
    a.hello(payloadOfFrame(streamHelloFrame({fnv1a64(arena.jobBytes), buildId(), "naive; test cpu"})));
    assert(contains(sliceError([&] { a.progress(progress(8)); }), "outside"));
    assert(a.progress(progress(7)).index == 7);
}

int main() {
    test_frames_round_trip();
    test_frame_refusals();
    test_checker_refusals();
    test_run_stream_in_process();
    test_run_stream_refusals();
    test_write_all_without_sigpipe();
    test_child_process();
    test_transports_stream();
    test_arena_frames_round_trip();
    test_arena_checker_refusals();
    test_run_arena_stream_in_process();
    test_run_arena_stream_child();
    test_progress_frames();
    test_arena_progress_frames();
    test_drop_running_game();
    test_drop_finished_game();
    test_drop_then_play_again();
    test_arena_drop_finished_game();
    test_drop_refusals();
    test_drop_late_frame();
    test_checker_refuses_progress();
    std::printf("test_selfplay_stream: OK\n");
    return 0;
}

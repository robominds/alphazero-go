#include "azgo/selfplay_stream.hpp"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <functional>
#include <set>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <poll.h>
#include <sstream>
#include <thread>
#include <unistd.h>
#include "azgo/backend.hpp"
#include "azgo/build_info.hpp"
#include "azgo/engines.hpp"
#include "azgo/parallel.hpp"
#include "azgo/serialize.hpp"
#include "azgo/subprocess.hpp"
#include "slice_files.hpp"

namespace azgo {

namespace {

const char kHello[4] = {'A', 'Z', 'S', 'H'};
const char kGame[4] = {'A', 'Z', 'S', 'G'};
const char kArenaGame[4] = {'A', 'Z', 'S', 'A'};
const char kEnd[4] = {'A', 'Z', 'S', 'E'};
const char kProgress[4] = {'A', 'Z', 'S', 'P'};
const char kDropped[4] = {'A', 'Z', 'S', 'D'};

// magic, u32 length, payload, u64 FNV-1a of all of it.
std::string frame(const char magic[4], const std::string& payload) {
    std::ostringstream os(std::ios::binary);
    BinaryWriter w(os);
    w.bytes(magic, 4);
    w.u32(static_cast<uint32_t>(payload.size()));
    std::string bytes = os.str() + payload;
    slice_files::putChecksum(bytes);
    return bytes;
}

std::string payloadOf(const std::function<void(BinaryWriter&)>& write) {
    std::ostringstream os(std::ios::binary);
    BinaryWriter w(os);
    write(w);
    return os.str();
}

} // namespace

std::string streamHelloFrame(const StreamHello& hello) {
    return frame(kHello, payloadOf([&](BinaryWriter& w) {
                     w.u64(hello.jobHash);
                     w.str(hello.buildId);
                     w.str(hello.fingerprint);
                 }));
}

std::string streamGameFrame(int index, const GameRecord& record, double seconds, long long evaluations) {
    return frame(kGame, payloadOf([&](BinaryWriter& w) {
                     w.i32(index);
                     slice_files::writeSliceRecord(w, record);
                     w.f64(seconds);
                     w.u64(static_cast<uint64_t>(evaluations));
                 }));
}

std::string streamArenaGameFrame(int index, const ArenaGameResult& result, double seconds, long long evaluations) {
    return frame(kArenaGame, payloadOf([&](BinaryWriter& w) {
                     w.i32(index);
                     w.u32(static_cast<uint32_t>(result.moves.size()));
                     for (int m : result.moves) w.i32(m);
                     w.f64(result.scoreA);
                     w.f64(seconds);
                     w.u64(static_cast<uint64_t>(evaluations));
                 }));
}

std::string streamEndFrame(const SliceStats& stats) {
    return frame(kEnd, payloadOf([&](BinaryWriter& w) {
                     w.f64(stats.seconds);
                     w.u64(static_cast<uint64_t>(stats.positions));
                     w.u64(static_cast<uint64_t>(stats.evaluations));
                 }));
}

std::string streamProgressFrame(int index, long long evaluations, double seconds) {
    return frame(kProgress, payloadOf([&](BinaryWriter& w) {
                     w.i32(index);
                     w.u64(static_cast<uint64_t>(evaluations));
                     w.f64(seconds);
                 }));
}

std::string streamDroppedFrame(int index) {
    return frame(kDropped, payloadOf([&](BinaryWriter& w) { w.i32(index); }));
}

bool StreamFrames::next(char& kind, std::string& payload) {
    if (buffer_.size() < 8) return false;
    if (buffer_.compare(0, 4, kHello, 4) == 0) kind = 'H';
    else if (buffer_.compare(0, 4, kGame, 4) == 0) kind = 'G';
    else if (buffer_.compare(0, 4, kArenaGame, 4) == 0) kind = 'A';
    else if (buffer_.compare(0, 4, kEnd, 4) == 0) kind = 'E';
    else if (buffer_.compare(0, 4, kProgress, 4) == 0) kind = 'P';
    else if (buffer_.compare(0, 4, kDropped, 4) == 0) kind = 'D';
    else throw SliceError("stream: not a frame (wrong magic)");
    const uint64_t length = slice_files::storedUint(buffer_, 4, 4);
    if (length > kMaxStreamFrame)
        throw SliceError("stream: a frame of " + std::to_string(length) + " bytes (at most " +
                         std::to_string(kMaxStreamFrame) + ")");
    const size_t whole = 8 + static_cast<size_t>(length) + 8;
    if (buffer_.size() < whole) return false;
    const std::string bytes = buffer_.substr(0, whole);
    if (slice_files::storedChecksum(bytes) != fnv1a64(bytes.substr(0, whole - 8)))
        throw SliceError("stream: checksum mismatch (damaged in transit)");
    payload = bytes.substr(8, static_cast<size_t>(length));
    buffer_.erase(0, whole);
    return true;
}

namespace {

// A stream job's ranges are full matches: the wave's indices are the
// matches' games from game 0 (playArenaQueue's numbering).
void requireFullMatches(const ArenaJob& job) {
    for (size_t k = 0; k < job.ranges.size(); ++k)
        if (job.ranges[k].first != 0)
            throw SliceError("arena stream job: range " + std::to_string(k) + " starts at game " +
                             std::to_string(job.ranges[k].first) + " (a stream plays full matches)");
}

} // namespace

StreamChecker::StreamChecker(const std::string& jobBytes, const std::string& expectedBuild)
    : jobBytes_(jobBytes), expectedBuild_(expectedBuild), arena_(isArenaJob(jobBytes)) {
    if (arena_) {
        arenaJob_ = parseArenaJob(jobBytes);
        requireFullMatches(arenaJob_);
    } else {
        job_ = parseJob(jobBytes);
    }
}

namespace {

// Reads a payload, turning truncation into a SliceError and refusing
// trailing bytes.
template <typename F>
auto readPayload(const std::string& payload, const std::string& what, F read) {
    std::istringstream is(payload, std::ios::binary);
    BinaryReader r(is);
    try {
        auto value = read(r);
        if (is.peek() != std::char_traits<char>::eof()) throw SliceError("trailing bytes");
        return value;
    } catch (const std::runtime_error& e) {   // SliceError included
        throw SliceError("stream " + what + ": " + e.what());
    }
}

} // namespace

StreamHello StreamChecker::hello(const std::string& payload) {
    if (helloSeen_) throw SliceError("stream: a second hello");
    StreamHello h = readPayload(payload, "hello", [](BinaryReader& r) {
        StreamHello out;
        out.jobHash = r.u64();
        out.buildId = r.str();
        out.fingerprint = r.str();
        return out;
    });
    if (h.jobHash != fnv1a64(jobBytes_))
        throw SliceError("stream hello: answers another job (job hash differs)");
    if (h.buildId != expectedBuild_)
        throw SliceError("stream hello: built from another commit (build ID " + h.buildId + ", expected " +
                         expectedBuild_ + ")");
    if (!slice_files::printableFingerprint(h.fingerprint))
        throw SliceError("stream hello: bad engine fingerprint (empty, too long or not printable)");
    helloSeen_ = true;
    return h;
}

StreamGame StreamChecker::game(const std::string& payload) {
    if (arena_) throw SliceError("stream: a self-play game on an arena job");
    if (!helloSeen_) throw SliceError("stream: a game before the hello");
    StreamGame g = readPayload(payload, "game", [&](BinaryReader& r) {
        StreamGame out;
        out.index = r.i32();
        requireInJob(out.index);
        out.late = dropped_.count(out.index) > 0;
        if (!out.late && returned_.count(out.index))
            throw SliceError("game " + std::to_string(out.index) + " returned twice");
        out.record = slice_files::readSliceRecord(r, "game " + std::to_string(out.index));
        out.seconds = r.f64();
        out.evaluations = static_cast<long long>(r.u64());
        return out;
    });
    if (g.late) return g;
    try {
        verifySelfPlayRecord(job_, g.record, g.index);
    } catch (const SliceError& e) {
        throw SliceError(std::string("stream game: ") + e.what());
    }
    returned_[g.index] = g.record.positions();
    positions_ += g.record.positions();
    return g;
}

StreamArenaGame StreamChecker::arenaGame(const std::string& payload) {
    if (!arena_) throw SliceError("stream: an arena game on a self-play job");
    if (!helloSeen_) throw SliceError("stream: a game before the hello");
    StreamArenaGame g = readPayload(payload, "arena game", [&](BinaryReader& r) {
        StreamArenaGame out;
        out.index = r.i32();
        requireInJob(out.index);
        out.late = dropped_.count(out.index) > 0;
        if (!out.late && returned_.count(out.index))
            throw SliceError("game " + std::to_string(out.index) + " returned twice");
        const uint32_t n = r.u32();
        if (n > static_cast<uint32_t>(arenaJob_.cfg.maxMoves))
            throw SliceError("game " + std::to_string(out.index) + ": " + std::to_string(n) +
                             " moves, more than max_moves");
        out.result.moves.resize(n);
        for (int& m : out.result.moves) m = r.i32();
        out.result.scoreA = r.f64();
        out.seconds = r.f64();
        out.evaluations = static_cast<long long>(r.u64());
        return out;
    });
    if (g.late) return g;
    // The index falls in a range by cumulative counts; its game there is the
    // match's game j (A is Black when j is even).
    int j = g.index, k = 0;
    while (j >= arenaJob_.ranges[static_cast<size_t>(k)].count) j -= arenaJob_.ranges[static_cast<size_t>(k++)].count;
    try {
        verifyArenaGame(arenaJob_, j, g.result,
                        "game " + std::to_string(g.index) + " (range " + std::to_string(k) + " game " +
                            std::to_string(j) + "): ");
    } catch (const SliceError& e) {
        throw SliceError(std::string("stream arena game: ") + e.what());
    }
    returned_[g.index] = static_cast<long long>(g.result.moves.size());
    positions_ += static_cast<long long>(g.result.moves.size());
    return g;
}

SliceStats StreamChecker::end(const std::string& payload) {
    if (!helloSeen_) throw SliceError("stream: the end before the hello");
    SliceStats stats = readPayload(payload, "end", [](BinaryReader& r) {
        SliceStats out;
        out.seconds = r.f64();
        out.positions = static_cast<long long>(r.u64());
        out.evaluations = static_cast<long long>(r.u64());
        return out;
    });
    if (stats.positions != positions_)
        throw SliceError("stream end: the statistics count " + std::to_string(stats.positions) +
                         " positions, the games held " + std::to_string(positions_));
    return stats;
}

void StreamChecker::requireInJob(int index) const {
    const int first = arena_ ? 0 : job_.first;
    const int end = arena_ ? arenaJob_.games() : job_.first + job_.count;
    if (index < first || index >= end)
        throw SliceError("index " + std::to_string(index) + " is outside the job's games [" +
                         std::to_string(first) + ", " + std::to_string(end) + ")");
}

StreamProgress StreamChecker::progress(const std::string& payload) {
    if (!helloSeen_) throw SliceError("stream: progress before the hello");
    StreamProgress p = readPayload(payload, "progress", [&](BinaryReader& r) {
        StreamProgress out;
        out.index = r.i32();
        requireInJob(out.index);
        out.late = dropped_.count(out.index) > 0;
        if (!out.late && returned_.count(out.index))
            throw SliceError("game " + std::to_string(out.index) + " was already returned");
        out.evaluations = static_cast<long long>(r.u64());
        out.seconds = r.f64();
        return out;
    });
    return p;
}

int StreamChecker::droppedAck(const std::string& payload) {
    if (!helloSeen_) throw SliceError("stream: a dropped game before the hello");
    const int index = readPayload(payload, "dropped", [&](BinaryReader& r) {
        const int i = r.i32();
        if (!dropped_.count(i))
            throw SliceError("game " + std::to_string(i) + " was not dropped (or was acknowledged already)");
        return i;
    });
    dropped_.erase(index);
    return index;
}

void StreamChecker::dropped(int index) {
    requireInJob(index);
    if (dropped_.count(index))
        throw SliceError("stream: game " + std::to_string(index) + " dropped twice before its acknowledgement");
    const auto it = returned_.find(index);
    if (it != returned_.end()) {
        positions_ -= it->second;
        returned_.erase(it);
    }
    dropped_.insert(index);
}

// ---- the selfplay app's side --------------------------------------------------

namespace {

// The games the commands on inFd ask for, as a GameSource or an
// ArenaGameSource (`Source`) hands them to the queue: indices [first, first
// + count), each asked for once (again only after a drop's AZSD). A
// finished game is written to outFd as a frame by the subclass's done(),
// through finish(); progress() writes a progress frame. Each frame is
// written whole under writeMutex_. Lock order: writeMutex_, then mutex_;
// mutex_ is never held across a write.
//
// `drop i`: a game still queued leaves the queue and a finished one is
// forgotten (its positions leave the end frame), both answered with AZSD
// at once; a running game's flag is set, and its AZSD is written when its
// worker lets it go (abandoned(), or finish() if it ended meanwhile). The
// index leaves given_ just before its AZSD is written.
template <class Source>
class CommandSource : public Source {
public:
    CommandSource(int first, int count, int inFd, int outFd) : first_(first), count_(count), in_(inFd), out_(outFd) {}
    // The reader thread: commands until `end`, end of file or a bad line.
    void readCommands() {
        std::string line;
        char buf[4096];
        while (!quit_) {
            pollfd p{in_, POLLIN, 0};
            const int ready = poll(&p, 1, 100);
            if (ready < 0 && errno == EINTR) continue;
            if (ready == 0) continue;
            const ssize_t got = ready < 0 ? -1 : read(in_, buf, sizeof buf);
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0) {
                fail("stdin closed before `end` (the coordinator is gone); stopping");
                return;
            }
            for (ssize_t k = 0; k < got; ++k) {
                if (buf[k] != '\n') {
                    line += buf[k];
                    if (line.size() > 64) return fail("a command line longer than 64 characters");
                    continue;
                }
                if (!command(line)) return;
                line.clear();
            }
        }
    }

    int next() override {
        std::unique_lock<std::mutex> lock(mutex_);
        wake_.wait(lock, [&] { return !ready_.empty() || ended_ || broken_ || stopped_; });
        if (broken_ || stopped_ || ready_.empty()) return -1;
        const int index = ready_.front();
        ready_.pop_front();
        Running& r = running_[index];
        r.start = std::chrono::steady_clock::now();
        r.drop = std::make_unique<std::atomic<bool>>(false);
        return index;
    }

    // The flag lives in running_ until finish() or abandoned() for the game.
    const std::atomic<bool>* dropFlag(int index) override {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = running_.find(index);
        return it == running_.end() ? nullptr : it->second.drop.get();
    }

    void progress(int index, long long evaluations, double seconds) override {
        std::lock_guard<std::mutex> lock(writeMutex_);
        writeLocked(streamProgressFrame(index, evaluations, seconds));
    }

    // The worker let a dropped game go: its AZSD.
    void abandoned(int index) override {
        std::lock_guard<std::mutex> write(writeMutex_);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            running_.erase(index);
            dropping_.erase(index);
            given_.erase(index);
        }
        writeLocked(streamDroppedFrame(index));
    }

    void stop() override {
        std::lock_guard<std::mutex> lock(mutex_);
        stopped_ = true;
        wake_.notify_all();
    }

    void quit() { quit_ = true; }
    const std::atomic<bool>& abort() const { return abort_; }
    bool broken(std::string& why) {
        std::lock_guard<std::mutex> lock(mutex_);
        why = why_;
        return broken_;
    }
    // The positions of games played to the end and then dropped: the
    // engine's statistics count them, the end frame must not.
    long long droppedPositions() {
        std::lock_guard<std::mutex> lock(mutex_);
        return droppedPositions_;
    }

protected:
    // Game `index` ended with `positions` positions: its frame, which
    // makeFrame builds from the seconds since next() gave it out; or, if
    // it was dropped while it ran, its AZSD instead.
    template <class MakeFrame>
    void finish(int index, long long positions, MakeFrame makeFrame) {
        std::lock_guard<std::mutex> write(writeMutex_);
        double seconds = 0;
        bool dropped = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            const auto it = running_.find(index);
            if (it != running_.end()) {
                seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - it->second.start).count();
                running_.erase(it);
            }
            dropped = dropping_.erase(index) > 0;
            if (dropped) {
                given_.erase(index);
                droppedPositions_ += positions;
            } else {
                written_[index] = positions;
            }
        }
        writeLocked(dropped ? streamDroppedFrame(index) : makeFrame(seconds));
    }

private:
    struct Running {
        std::chrono::steady_clock::time_point start;
        std::unique_ptr<std::atomic<bool>> drop;
    };

    // Writes a whole frame; the caller holds writeMutex_.
    void writeLocked(const std::string& bytes) {
        if (!writeAll(out_, bytes)) throw SliceError("cannot write a frame to stdout (the coordinator is gone)");
    }

    // One command line; false when reading should end.
    bool command(const std::string& line) {
        if (line == "end") {
            std::lock_guard<std::mutex> lock(mutex_);
            ended_ = true;
            wake_.notify_all();
            return false;
        }
        int index = -1;
        char extra = 0;
        const bool play = line.rfind("play ", 0) == 0, drop = line.rfind("drop ", 0) == 0;
        if ((!play && !drop) ||
            std::sscanf(line.c_str(), play ? "play %d%c" : "drop %d%c", &index, &extra) != 1) {
            fail("a bad command: '" + line + "'");
            return false;
        }
        if (drop) return dropGame(index);
        std::lock_guard<std::mutex> lock(mutex_);
        if (index < first_ || index >= first_ + count_ || given_.count(index)) {
            failLocked("game " + std::to_string(index) + " is outside the job or was asked for twice");
            return false;
        }
        given_.insert(index);
        ready_.push_back(index);
        wake_.notify_all();
        return true;
    }

    // `drop <index>`; false (failed) for an index not asked for or already
    // being dropped, or when the AZSD cannot be written.
    bool dropGame(int index) {
        std::lock_guard<std::mutex> write(writeMutex_);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!given_.count(index)) {
                failLocked("drop of game " + std::to_string(index) + ", which was not asked for");
                return false;
            }
            if (dropping_.count(index)) {
                failLocked("game " + std::to_string(index) + " dropped twice");
                return false;
            }
            const auto queued = std::find(ready_.begin(), ready_.end(), index);
            const auto running = running_.find(index);
            if (queued != ready_.end()) {
                ready_.erase(queued);
            } else if (running != running_.end()) {
                running->second.drop->store(true);
                dropping_.insert(index);
                return true;   // its AZSD comes from its worker
            } else {
                const auto w = written_.find(index);
                if (w != written_.end()) {
                    droppedPositions_ += w->second;
                    written_.erase(w);
                }
            }
            given_.erase(index);
        }
        try {
            writeLocked(streamDroppedFrame(index));
        } catch (const SliceError& e) {
            fail(e.what());
            return false;
        }
        return true;
    }
    void fail(const std::string& why) {
        std::lock_guard<std::mutex> lock(mutex_);
        failLocked(why);
    }
    void failLocked(const std::string& why) {
        if (!broken_) why_ = why;
        broken_ = true;
        abort_ = true;   // games in flight stop at their next evaluation
        wake_.notify_all();
    }

    const int first_, count_, in_, out_;
    std::mutex mutex_, writeMutex_;
    std::condition_variable wake_;
    std::deque<int> ready_;
    std::set<int> given_;                      // asked for, not dropped since
    std::map<int, Running> running_;           // given out by next(), not finished
    std::set<int> dropping_;                   // running, dropped, no AZSD yet
    std::map<int, long long> written_;         // finished: its positions
    long long droppedPositions_ = 0;
    bool ended_ = false, broken_ = false, stopped_ = false;
    std::string why_;
    std::atomic<bool> quit_{false}, abort_{false};
};

class SelfPlayCommands : public CommandSource<GameSource> {
public:
    SelfPlayCommands(const SelfPlayJob& job, int inFd, int outFd)
        : CommandSource(job.first, job.count, inFd, outFd) {}
    void done(int index, GameRecord record, long long evaluations) override {
        finish(index, record.positions(),
               [&](double seconds) { return streamGameFrame(index, record, seconds, evaluations); });
    }
};

class ArenaCommands : public CommandSource<ArenaGameSource> {
public:
    ArenaCommands(const ArenaJob& job, int inFd, int outFd) : CommandSource(0, job.games(), inFd, outFd) {}
    void done(int index, ArenaGameResult result, long long evaluations) override {
        finish(index, static_cast<long long>(result.moves.size()),
               [&](double seconds) { return streamArenaGameFrame(index, result, seconds, evaluations); });
    }
};

// The part of a stream both kinds share: the hello, the command reader
// beside `play` (the queue over the source on `run`), the end frame
// (without the positions of games dropped after they ended). A broken
// command stream wins over the engine's own error, as the queue stops for
// it.
template <class Commands, class Play>
void serveStream(const StreamHello& hello, Commands& source, EngineRun run, int outFd, Play play) {
    if (!writeAll(outFd, streamHelloFrame(hello)))
        throw SliceError("cannot write to stdout (the coordinator is gone)");
    std::thread reader([&] { source.readCommands(); });
    run.cancel = &source.abort();
    SliceStats stats;
    std::exception_ptr error;
    try {
        play(run, stats);
    } catch (...) {
        error = std::current_exception();
    }
    source.quit();
    reader.join();
    std::string why;
    if (source.broken(why)) throw SliceError(why);
    if (error) std::rethrow_exception(error);
    stats.positions -= source.droppedPositions();
    if (!writeAll(outFd, streamEndFrame(stats)))
        throw SliceError("cannot write to stdout (the coordinator is gone)");
}

bool arenaJobFile(const std::string& jobPath) {
    char magic[4] = {0, 0, 0, 0};
    std::ifstream in(jobPath, std::ios::binary);
    in.read(magic, 4);
    return isArenaJob(std::string(magic, 4));
}

} // namespace

int runStreamJob(const std::string& jobPath, const std::string& backend, int workers, int inferenceBatch,
                 int inFd, int outFd, std::ostream& err) {
    return runStreamJob(jobPath, backend, workers, inferenceBatch, inFd, outFd, err, 0);
}

int runStreamJob(const std::string& jobPath, const std::string& backend, int workers, int inferenceBatch,
                 int inFd, int outFd, std::ostream& err, double evaluationDelay) {
    try {
        EngineRun run;
        run.backend = backend;
        run.evaluationDelay = evaluationDelay;
        if (arenaJobFile(jobPath)) {
            const slice_files::LoadedArenaJob loaded = slice_files::loadArenaJob(jobPath);
            checkBackendAvailable(backend);
            const ArenaJob& job = loaded.job;
            requireFullMatches(job);
            const std::vector<ArenaGameRange> wave = loaded.ranges();
            StreamHello hello{fnv1a64(loaded.bytes), buildId(), engineFingerprint(backend)};
            ArenaCommands source(job, inFd, outFd);
            run.workers = sliceWorkers(backend, workers, std::max(1, job.games()), resolveWorkers(0));
            run.inferenceBatch = inferenceBatch > 0 ? inferenceBatch : job.inferenceBatch;
            run.progressEvery = 10LL * job.cfg.simulations;
            serveStream(hello, source, run, outFd, [&](const EngineRun& r, SliceStats& stats) {
                // playArenaQueue refuses what playMatch refuses, as runArenaJob reports it.
                try {
                    playArenaQueue(wave, job.cfg, r, source, &stats);
                } catch (const std::invalid_argument& e) {
                    throw SliceError(std::string("arena job: ") + e.what());
                }
            });
            return 0;
        }
        const slice_files::LoadedSliceJob loaded = slice_files::loadSliceJob(jobPath);
        checkBackendAvailable(backend);
        const SelfPlayJob& job = loaded.job;
        StreamHello hello{fnv1a64(loaded.bytes), buildId(), engineFingerprint(backend)};
        SelfPlayCommands source(job, inFd, outFd);
        run.workers = sliceWorkers(backend, workers, std::max(1, job.count), resolveWorkers(0));
        run.inferenceBatch = inferenceBatch > 0 ? inferenceBatch : job.inferenceBatch;
        run.progressEvery = 10LL * job.sp.mcts.simulations;
        serveStream(hello, source, run, outFd, [&](const EngineRun& r, SliceStats& stats) {
            playSelfPlayQueue(*loaded.net, job.sp, job.seed, job.generation, r, source, &stats);
        });
        return 0;
    } catch (const std::exception& e) {
        err << "selfplay: " << e.what() << "\n";
        return 1;
    }
}

} // namespace azgo

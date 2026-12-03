// A self-play stream: how a remote engine plays its part of a generation
// under dynamic allocation (selfplay_allocation = dynamic). Instead of one
// process per fixed slice, the coordinator starts one `selfplay --stream`
// process per engine and generation and keeps it busy: it writes the index
// of each game to start on the process's stdin, and the process writes
// each finished game back on its stdout as soon as it ends. One hub keeps
// its games in flight, refilled as they end, so a GPU's batches stay full
// until the generation's queue is empty; a broken connection loses only
// the games in flight.
//
// The job is a self-play job file (azgo/selfplay_slice.hpp) whose range
// [first, first + count) is the set of indices the process may be asked for,
// or an arena job file (azgo/arena_slice.hpp) for a streamed arena wave: its
// ranges are full matches (first = 0), numbered match-major as the wave is,
// and the indices are [0, games). The process plays them with
// playArenaQueue, the same way, and answers with arena frames.
//
// Commands (coordinator -> stdin), one per line:
//   play <index>   start game <index> (in the job's range; never twice,
//                  except once its AZSD is written: see drop)
//   drop <index>   another engine took game <index> over: forget it. A game
//                  not yet started is removed, a running one is abandoned
//                  at its next evaluation, a finished one stays written.
//                  In every case the process answers AZSD <index> (for a
//                  running game once its worker has let it go), and from
//                  then on <index> may be asked for again. A drop of an
//                  index not asked for, or a second drop before its AZSD,
//                  is a bad command. A dropped game's positions are left
//                  out of the end frame (its evaluations stay in).
//   end            no more games: finish the ones in flight, then exit 0
// End of file before `end` means the coordinator or the connection is gone:
// the process stops at once and exits 1.
//
// Answers (stdout -> coordinator), frames:
//   magic[4] u32 length payload[length] u64 FNV-1a of every byte before it
//   AZSH hello (first): u64 job hash, str build ID, str engine fingerprint
//   AZSG game: i32 index, the result file's record layout, f64 seconds,
//        u64 evaluations (the game's own)
//   AZSA arena game (an arena job's, in place of AZSG): i32 wave index,
//        u32 n, n x i32 moves, f64 scoreA, f64 seconds, u64 evaluations
//   AZSP progress of a game in flight: i32 index, u64 evaluations, f64
//        seconds since it started; each time its evaluations cross a
//        multiple of 10 x the job's simulations (self-play: sp.mcts.
//        simulations; arena: the arena config's), before its game frame
//   AZSD dropped: i32 index, the answer to `drop <index>`; every frame for
//        that index written before it belongs to the dropped copy
//   AZSE end (after `end`): f64 seconds, u64 positions, u64 evaluations
// The coordinator verifies every game as a result file's (the same replay).
// An end frame's positions are the plies played for an arena job.
//
// Mark Castelluccio, with assistance from Claude (Anthropic).
#pragma once
#include <cstdint>
#include <map>
#include <ostream>
#include <set>
#include <string>
#include "azgo/arena_slice.hpp"
#include "azgo/selfplay.hpp"
#include "azgo/selfplay_slice.hpp"

namespace azgo {

// The longest frame payload a reader accepts (a 19x19 game is under 1 MB).
constexpr uint32_t kMaxStreamFrame = 64u << 20;

struct StreamHello {
    uint64_t jobHash = 0;
    std::string buildId, fingerprint;
};

// late: a frame of a copy the coordinator dropped (StreamChecker::dropped),
// written before its AZSD: not checked, not counted, not a record.
struct StreamGame {
    int index = 0;
    GameRecord record;
    double seconds = 0;
    long long evaluations = 0;
    bool late = false;
};

struct StreamArenaGame {
    int index = 0;
    ArenaGameResult result;
    double seconds = 0;
    long long evaluations = 0;
    bool late = false;
};

struct StreamProgress {
    int index = 0;
    long long evaluations = 0;
    double seconds = 0;
    bool late = false;   // as StreamGame::late
};

// Whole frames, checksum included.
std::string streamHelloFrame(const StreamHello& hello);
std::string streamGameFrame(int index, const GameRecord& record, double seconds, long long evaluations);
std::string streamArenaGameFrame(int index, const ArenaGameResult& result, double seconds, long long evaluations);
std::string streamEndFrame(const SliceStats& stats);
std::string streamProgressFrame(int index, long long evaluations, double seconds);
std::string streamDroppedFrame(int index);

// Cuts a byte stream into frames. feed() appends bytes; next() returns the
// next whole frame's kind ('H', 'G', 'A', 'P', 'D' or 'E') and payload, or false when the
// bytes so far end inside a frame. SliceError for an unknown magic, a
// length above kMaxStreamFrame or a checksum that does not match.
class StreamFrames {
public:
    void feed(const char* data, size_t size) { buffer_.append(data, size); }
    bool next(char& kind, std::string& payload);
    size_t buffered() const { return buffer_.size(); }
private:
    std::string buffer_;
};

// The coordinator's side of one session: checks each frame against the
// job, in order. SliceError naming the defect:
//   hello: not first, or twice; another job (hash) or build; a fingerprint
//          that is empty, too long or not printable;
//   game:  before the hello; an index outside the job's range or already
//          returned; a record that does not verify (verifySelfPlayRecord);
//          trailing bytes;
//   progress: before the hello; an index outside the job's games or
//          already returned (and not dropped since); trailing bytes;
//   dropped ack (droppedAck): before the hello; an index not dropped
//          (dropped()) or already acknowledged; trailing bytes;
//   end:   before the hello; positions other than the games' total.
// Drops: the coordinator calls dropped(i) when it sends `drop i`. A game
// already returned for i is forgotten (its positions no longer count, as
// the process leaves them out of the end frame). Until the AZSD for i
// (droppedAck), a game or progress frame for i is the dropped copy's: it
// comes back flagged late, unchecked and uncounted, never refused. The AZSD
// clears the mark: a later frame for i (after a new `play i`) is an
// ordinary one. dropped(i) refuses an index outside the job's games or one
// already dropped and not yet acknowledged.
// An arena job (isArenaJob) is checked the same way with arenaGame() for
// game(): an index outside [0, job.games()) or already returned, a game that
// fails verifyArenaGame (game j of the match its index falls in), trailing
// bytes; positions are the games' plies. game() on an arena job and
// arenaGame() on a self-play job are refused, and so is an arena job whose
// ranges do not start at game 0.
class StreamChecker {
public:
    StreamChecker(const std::string& jobBytes, const std::string& expectedBuild);
    StreamHello hello(const std::string& payload);
    StreamGame game(const std::string& payload);
    StreamArenaGame arenaGame(const std::string& payload);
    SliceStats end(const std::string& payload);
    StreamProgress progress(const std::string& payload);
    int droppedAck(const std::string& payload);
    void dropped(int index);
    bool arena() const { return arena_; }
    const SelfPlayJob& job() const { return job_; }   // a self-play job's
    const ArenaJob& arenaJob() const { return arenaJob_; }
private:
    std::string jobBytes_, expectedBuild_;
    bool arena_ = false;
    SelfPlayJob job_;
    ArenaJob arenaJob_;
    bool helloSeen_ = false;
    std::map<int, long long> returned_;   // index -> its positions
    std::set<int> dropped_;               // dropped, AZSD not yet seen
    long long positions_ = 0;
    // SliceError for an index outside the job's games.
    void requireInJob(int index) const;
};

// What `selfplay --stream` does: loads and checks the job and its network
// (networks, for an arena job) as runSliceJob or runArenaJob does, writes
// the hello to outFd, then plays the games the commands on inFd ask for on `workers` threads (at least 1) of `backend`
// (inferenceBatch <= 0: the job's), writing each game's frame as it ends,
// progress frames while it runs, and an AZSD for each `drop` (see above).
// After `end` and the last game, the end frame; returns 0. Returns 1 with
// the reason on `err`, promptly, on a bad job, a bad command, end of file
// before `end`, or a failed write (the coordinator is gone). Never raises
// SIGPIPE.
int runStreamJob(const std::string& jobPath, const std::string& backend, int workers, int inferenceBatch,
                 int inFd, int outFd, std::ostream& err);
// Tests only (InProcessTransport, for distributed_probe::slowEngine): the
// same, each network evaluation slowed by `evaluationDelay` seconds per
// position (EngineRun::evaluationDelay). The selfplay app never calls it.
int runStreamJob(const std::string& jobPath, const std::string& backend, int workers, int inferenceBatch,
                 int inFd, int outFd, std::ostream& err, double evaluationDelay);

} // namespace azgo

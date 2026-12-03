// The queue of a generation's self-play games, for dynamic allocation
// (selfplay_allocation = dynamic). Static allocation fixes before a
// generation starts which engine plays which game; the generation then
// lasts as long as its slowest engine. Here the games wait in one queue,
// each engine keeps up to its concurrency of them in flight and asks for
// another whenever one ends, so a fast engine simply takes more.
//
// A plain "whoever asks first" queue balances the middle of a generation
// but not its end: a game handed out late to an engine whose games take
// long ends long after everything else. So take() hands engine e a game
// only when e will finish it in time, or when the other engines cannot:
//
//   λ_f    each engine's mean latency so far (handout to finished game);
//   bound  the latest predicted end of a game in flight anywhere,
//          max(start + λ_f), and at least now: the generation lasts that
//          long whatever e does;
//   give   if λ_e is not known yet, or now + λ_e <= bound;
//   else   count C, the games the other engines can still start and finish
//          by bound (an in-flight game whose slot frees in time, a free
//          slot), and give only if more than C games are queued.
//
// It never stalls: a slot whose game runs late stops counting as time
// passes, and with nothing in flight bound = now and C = 0.
//
// The queue decides only which engine plays a game, never what the game
// is: game i is seeded by i wherever it is played, and the records are
// merged by index. It is pure bookkeeping, with no threads and no clock
// (every call takes `now`, seconds since the generation began), so a
// simulation can drive the very code the coordinator runs, and the
// coordinator guards it with its own mutex.
//
// Tail takeover (setTakeover, off by default; never in forced mode). Once
// no unstarted game is queued, an engine with a free slot may take over a
// game another engine is still playing: it replays the game from the
// start, the holder's copy is dropped, and the taker's copy is the one
// kept. Progress and lengths are counted in evaluations. A candidate is a
// game held by another engine, never taken over, not shadowed, with at
// least kMinReports progress reports. For each:
//
//   L(w)   the mean length of the finished games longer than w, or
//          1.25 w with fewer than kMinSample of them;
//   R      the holder's time left, (L(p) - p) x s_f, where p is its
//          copy's evaluations so far and s_f that copy's seconds per
//          evaluation (its latest seconds / evaluations);
//   T      the taker's time for a fresh copy, L0 x s_e, where L0 is the
//          mean length of every finished game and s_e the taker's pace.
//
// The candidate with the largest R is taken over if T x kTakeoverMargin < R.
// A taker whose pace is unknown (negative) plays a shadow copy of it
// instead (a probe): the holder keeps the game, and once the shadow has
// reported kMinReports times, resolveProbe commits (ownership moves) or
// abandons (the game stays with its holder, still eligible). A game is
// taken over at most once; an abandoned probe does not count. A taker
// waits until each takeover or shadow of its own has reported
// kMinReports times, so takeovers go one at a time.
//
// A pace an engine passed to takeOver or resolveProbe stays known for
// kPaceFreshSeconds: an unknown pace passed meanwhile stands for it, so an
// engine whose probe was just abandoned does not probe again at once. A
// taker defers (kWait) to another engine with a free slot and a known pace
// that could take the game too and is clearly faster (pace x
// kTakeoverMargin below the taker's); a taker of unknown pace defers to
// any such engine that could take it. So a slower engine does not strand
// a game a faster idle one would play. A probe is resolved against the
// holder it began with; if the game changed hands meanwhile, it abandons.
//
// A copy the caller drops (dropCopy) stays unacknowledged until its
// engine confirms it, and that engine is not handed the game again before
// then.
//
// Mark Castelluccio, with assistance from Claude (Anthropic).
#pragma once
#include <deque>
#include <map>
#include <set>
#include <utility>
#include <vector>

namespace azgo {

class GameQueue {
public:
    static constexpr int kWait = -1;   // ask again later
    static constexpr int kNone = -2;   // every game is finished: the engine's work is over
    static constexpr int kMinReports = 2;            // a candidate's reports, a probe's before its decision
    static constexpr int kMinSample = 5;             // finished games longer than p, for L(p)
    static constexpr double kTakeoverMargin = 1.25;  // T x margin < R
    static constexpr double kPaceFreshSeconds = 300; // a pace passed this recently is known

    // A takeover: the game, its holder, and whether it is only a probe
    // (a shadow; the holder keeps the game). index == kWait: none. What the
    // rule saw, for notes: the holder's copy's evaluations, R (its time
    // left) and T (a fresh copy's time here; negative when the pace is
    // unknown, as for a probe).
    struct Takeover {
        int index = GameQueue::kWait;
        int from = -1;
        bool probe = false;
        long long evaluations = 0;
        double left = -1, fresh = -1;
    };

    // Games [0, games), every one queued; engine e (0, 1, ...) keeps at
    // most concurrency[e] in flight (each at least 1).
    GameQueue(int games, std::vector<int> concurrency);
    // Forced assignment, to replay a recorded run: engine engineOfGame[i]
    // plays game i, each engine its games in index order, and the handout
    // rule does not apply. Engines may not retire.
    GameQueue(const std::vector<int>& engineOfGame, std::vector<int> concurrency);

    // A game for `engine` to start at `now`: the lowest queued index (so a
    // requeued game, lower than any never handed out, comes next), kWait,
    // or kNone. A retired engine gets kNone.
    int take(int engine, double now);
    // The engine finished `index` (verified) at `now`. std::logic_error if
    // it does not hold that game. A shadow of it stays until dropShadow.
    void finished(int engine, int index, double now);
    // The same, recording the game's length (its evaluations) for L.
    void finished(int engine, int index, double now, long long evaluations);
    // The engine's game goes back to the queue (its engine failed).
    // std::logic_error if it does not hold that game.
    void requeue(int engine, int index);
    // The engine takes no more games. The games it holds stay with it until
    // the caller requeues them.
    void retire(int engine);
    // The inverse of retire: the engine may take games again (its machine
    // came back). std::logic_error in forced mode, or if it is not retired.
    void readmit(int engine);
    // A new engine (the fallback engine, when every other engine retired);
    // returns its number. Not in forced mode.
    int addEngine(int concurrency);
    // Off: a plain first-come queue (an engine with a free slot always gets
    // the next game). For comparison only: the simulation and the tests.
    void setHandoutRule(bool on) { rule_ = on; }

    // ---- tail takeover ----
    void setTakeover(bool on) { takeover_ = on; }   // off by default; ignored in forced mode
    // A copy's progress: evaluations so far, seconds since that copy started.
    // `engine` holds the game or shadows it; anything else is ignored (a late report).
    void progress(int engine, int index, long long evaluations, double seconds);
    // A game for `engine` to take over at `now`, given its pace (seconds per
    // evaluation of one game; negative if unknown: then the engine's last
    // known pace if fresh, else a probe).
    // On a takeover, ownership moves at once; the caller drops the holder's
    // copy. index == kWait: nothing to take over.
    Takeover takeOver(int engine, double secondsPerEvaluation, double now);
    // The shadow (probe) of `index` on `engine` has reported kMinReports times:
    // commit (ownership moves; Takeover::from = holder) or abandon (Takeover::index = kWait).
    // Either way the shadow is gone. It abandons when the pace is unknown,
    // the game's holder is not the one the probe began with (finished,
    // requeued, or another engine's now), or the holder's copy has fewer
    // than kMinReports reports.
    // std::logic_error if `engine` does not shadow `index`.
    Takeover resolveProbe(int engine, int index, double secondsPerEvaluation, double now);
    void dropShadow(int engine, int index);           // the shadow ends without a decision (none: no-op)
    int shadowOf(int index) const;                     // engine shadowing it, or -1
    std::vector<int> shadows(int engine) const;        // ascending
    void dropCopy(int engine, int index);              // a copy on engine was dropped: unacknowledged
    void acknowledged(int engine, int index);          // its AZSD came, or the local worker abandoned it
    bool unacknowledged(int engine, int index) const;
    int takenOverBy(int engine) const;                 // games the engine took over (probes committed included)
    int givenUpBy(int engine) const;                   // games taken over from the engine
    double emptiedAt() const { return emptiedAt_; }    // when no unstarted game was last left, or -1

    int games() const { return static_cast<int>(owner_.size()); }
    int engines() const { return static_cast<int>(engines_.size()); }
    int queued() const { return static_cast<int>(pending_.size()) + forcedQueued_; }
    int finishedGames() const { return finished_; }
    bool done() const { return finished_ == games(); }
    bool retired(int engine) const;
    // The games the engine holds plus its shadows: its occupied slots.
    int inFlight(int engine) const;
    // The indices the engine holds, ascending (not its shadows).
    std::vector<int> held(int engine) const;
    // Games the engine finished.
    int finishedBy(int engine) const;
    // The engine that finished game i, or -1.
    int playedBy(int index) const;
    // The engine's mean latency so far, or a negative number before its
    // first finished game.
    double latency(int engine) const;

private:
    // One engine's playing of a game: its holder's, or a shadow.
    struct Copy {
        double start = 0;              // handout time
        long long evaluations = 0;     // latest report
        double seconds = 0;
        int reports = 0;
        bool takeover = false;         // a takeover's copy or a shadow: one at a time
        int holder = -1;               // a shadow: the game's holder when the probe began
    };
    struct Engine {
        int concurrency = 1;
        bool retired = false;
        std::map<int, Copy> inFlight;   // the games it holds
        std::map<int, Copy> shadows;    // its probes
        double latencySum = 0;
        int latencyCount = 0, finished = 0;
        int tookOver = 0, gaveUp = 0;
        double pace = -1, paceAt = 0;   // the last pace passed to takeOver/resolveProbe, and when
        std::deque<int> forced;           // forced mode: its queued games, in order
    };
    Engine& at(int engine);
    const Engine& at(int engine) const;
    bool inTime(int engine, double now) const;   // the handout rule
    int occupied(const Engine& e) const {
        return static_cast<int>(e.inFlight.size() + e.shadows.size());
    }
    // L(w): the expected length of a game that has reached w evaluations.
    double expectedLength(double w) const;
    // The holder's time left on its copy, or a negative number if unknown.
    double timeLeft(const Copy& c) const;
    // T: a fresh copy's time at this pace, L0 x secondsPerEvaluation.
    double freshTime(double secondsPerEvaluation) const;
    // Whether `engine`, at this pace (negative: unknown), leaves the game
    // `index` of `holder`, with `left` seconds left there, to a faster idle engine.
    bool defers(int engine, double secondsPerEvaluation, int index, int holder, double left, double now) const;

    std::vector<Engine> engines_;
    std::set<int> pending_;     // queued, lowest first
    std::vector<int> owner_;    // -1 queued, engine holding it, or kFinished
    std::vector<int> player_;   // engine that finished it, or -1
    int finished_ = 0;
    bool forcedMode_ = false;
    bool rule_ = true;
    int forcedQueued_ = 0;
    // Tail takeover.
    bool takeover_ = false;
    std::vector<char> takenOver_;            // per game: once only
    std::vector<int> shadow_;                // per game: the engine shadowing it, or -1
    std::set<std::pair<int, int>> unacked_;  // (engine, index): dropped, not yet acknowledged
    std::vector<long long> lengths_;         // finished games' evaluations
    double lengthSum_ = 0;
    double emptiedAt_ = -1;
};

} // namespace azgo

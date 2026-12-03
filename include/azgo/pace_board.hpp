// Each engine's current pace, for tail takeover (azgo/game_queue.hpp).
// An engine's seconds per evaluation depends on its load, and one GPU may
// carry games of the self-play phase and of an arena wave at once, so the
// pace is kept per engine (its name, e.g. "pc/cuda16") across phases.
//
// Every copy of a game on an engine reports (evaluations so far, seconds
// since that copy started). A copy's rate is the seconds over evaluations
// between its last two reports; the engine's pace is the median of those
// rates over its copies. A started() changes the load, so it begins a new
// epoch of the engine and only copies whose last two reports both came in
// the current epoch count: until some copy has reported twice since, the
// pace is unknown (-1). pending() says a takeover or probe copy has fewer
// than two reports since it started, so its engine's pace is still
// settling and the coordinator waits before another takeover.
//
// Pure bookkeeping: no clock, no threads. Every method takes the board's
// own mutex, so the self-play and arena paths may share one board.
//
// Mark Castelluccio, with assistance from Claude (Anthropic).
#pragma once
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <utility>

namespace azgo {

class PaceBoard {
public:
    // A copy of game `index` in phase `phase` (any id unique per running phase) started on
    // engine `engine` (its name, e.g. "pc/cuda16"); takeover: a takeover or probe copy.
    // A copy already present is replaced (a replay after a drop).
    void started(const std::string& engine, int phase, int index, bool takeover);
    // Ignored for a copy never started or already ended (late reports happen).
    void report(const std::string& engine, int phase, int index, long long evaluations, double seconds);
    // Ignored for an unknown copy.
    void ended(const std::string& engine, int phase, int index);
    // Seconds per evaluation at the engine's current load: the median over its copies of the
    // rate between their last two reports, counting only copies whose last two reports both
    // came after the engine's latest started(); -1 if none.
    double pace(const std::string& engine) const;
    // A takeover or probe copy on the engine has fewer than two reports since it started.
    bool pending(const std::string& engine) const;
    // pending(), the choice and started() as one step, so that two phases
    // never start a takeover on one engine at once: unless the engine has a
    // pending copy, take(pace(engine)) picks a game (an index, or a negative
    // number for none), which then starts as a takeover copy of `phase`.
    // Returns that index, or -1 (pending, or nothing taken). take runs under
    // the board's mutex, so it must not call the board.
    int claim(const std::string& engine, int phase, const std::function<int(double)>& take);

private:
    struct Copy {
        bool takeover = false;
        int reports = 0;               // reports since the copy started
        int epoch1 = -1, epoch2 = -1;  // engine epochs of the last report and the one before
        long long evals1 = 0, evals2 = 0;
        double secs1 = 0, secs2 = 0;   // 1: latest, 2: the one before
    };
    struct Engine {
        int epoch = 0;
        std::map<std::pair<int, int>, Copy> copies;  // (phase, index)
    };
    // The public calls' bodies, the mutex held.
    void startedLocked(const std::string& engine, int phase, int index, bool takeover);
    double paceLocked(const std::string& engine) const;
    bool pendingLocked(const std::string& engine) const;
    mutable std::mutex mutex_;
    std::map<std::string, Engine> engines_;
};

}  // namespace azgo

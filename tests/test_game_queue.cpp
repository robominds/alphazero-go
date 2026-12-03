// The queue of dynamic self-play allocation (azgo/game_queue.hpp): its
// bookkeeping (every index handed out once, lowest first, requeued games
// first, concurrency, retiring engines, forced assignment), the handout
// rule that keeps late games off slow engines, and a simulation of the
// 19x19 run's engines that measures what the rule is worth against static
// slices and against a plain first-come queue. Tail takeover: its
// conditions, probes, dropped copies, and a simulation of generation 13's
// engines with and without it.
//
// Mark Castelluccio, with assistance from Claude (Anthropic).
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#include "azgo/config.hpp"
#include "azgo/engines.hpp"
#include "azgo/game_queue.hpp"
#include "azgo/rng.hpp"

using namespace azgo;

template <typename F>
static bool throwsLogic(F f) {
    try {
        f();
    } catch (const std::logic_error&) {
        return true;
    }
    return false;
}

// Lowest index first, at most the concurrency in flight, kNone only once
// every game is finished.
static void test_handout_order_and_concurrency() {
    GameQueue q(5, {2, 1});
    assert(q.games() == 5 && q.engines() == 2 && q.queued() == 5);
    assert(q.take(0, 0) == 0 && q.take(0, 0) == 1);
    assert(q.take(0, 0) == GameQueue::kWait);   // full
    assert(q.take(1, 0) == 2 && q.take(1, 0) == GameQueue::kWait);
    assert(q.inFlight(0) == 2 && q.held(0) == std::vector<int>({0, 1}) && q.queued() == 2);
    q.finished(0, 1, 1.0);
    assert(q.finishedBy(0) == 1 && q.playedBy(1) == 0 && q.playedBy(0) == -1);
    assert(q.take(0, 1.0) == 3);
    q.finished(1, 2, 1.0);
    assert(q.take(1, 1.0) == 4);
    assert(q.take(1, 1.0) == GameQueue::kWait);   // nothing queued, games in flight
    q.finished(0, 0, 2.0);
    q.finished(0, 3, 2.0);
    q.finished(1, 4, 2.0);
    assert(q.done() && q.finishedGames() == 5);
    assert(q.take(0, 3.0) == GameQueue::kNone && q.take(1, 3.0) == GameQueue::kNone);
    // A finished game cannot be finished or requeued again, nor a foreign one.
    assert(throwsLogic([&] { q.finished(0, 0, 3.0); }));
    assert(throwsLogic([&] { q.requeue(1, 0); }));
    assert(throwsLogic([&] { GameQueue bad(3, {0}); }));
    assert(throwsLogic([&] { GameQueue bad(3, {}); }));
    // No games: done at once.
    GameQueue empty(0, {1});
    assert(empty.done() && empty.take(0, 0) == GameQueue::kNone);
}

// A failed engine's games go back to the queue (lowest first); a retired
// engine gets no more; the fallback engine joins later.
static void test_requeue_and_retire() {
    GameQueue q(6, {3, 1});
    assert(q.take(0, 0) == 0 && q.take(0, 0) == 1 && q.take(0, 0) == 2);
    assert(q.take(1, 0) == 3);
    assert(throwsLogic([&] { q.requeue(1, 0); }));   // engine 1 does not hold game 0
    q.retire(0);
    assert(q.retired(0) && !q.retired(1));
    assert(q.take(0, 0) == GameQueue::kNone);
    assert(q.held(0) == std::vector<int>({0, 1, 2}));   // still held until requeued
    q.requeue(0, 2);
    q.requeue(0, 0);
    q.requeue(0, 1);
    assert(q.inFlight(0) == 0 && q.queued() == 5);
    q.finished(1, 3, 1.0);
    // Lowest first: the requeued games, then the rest.
    assert(q.take(1, 1.0) == 0);
    q.finished(1, 0, 2.0);
    const int fallback = q.addEngine(4);
    assert(fallback == 2 && q.engines() == 3);
    std::vector<int> got;
    for (int i; (i = q.take(fallback, 2.0)) >= 0;) got.push_back(i);
    assert(got == std::vector<int>({1, 2, 4, 5}));
    for (int i : got) q.finished(fallback, i, 3.0);
    assert(q.done() && q.playedBy(4) == fallback && q.playedBy(3) == 1);
}

// A retired engine whose machine came back takes games again; its
// finished games and the queue's progress are untouched.
static void test_readmit() {
    GameQueue q(6, {2, 2});
    assert(q.take(0, 0) == 0 && q.take(1, 0) == 1);
    assert(throwsLogic([&] { q.readmit(1); }));   // not retired
    q.finished(1, 1, 1.0);
    q.retire(1);
    assert(q.take(1, 1.0) == GameQueue::kNone);
    assert(q.take(0, 1.0) == 2);
    q.requeue(0, 0);
    q.readmit(1);
    assert(!q.retired(1));
    assert(q.finishedBy(1) == 1 && q.finishedGames() == 1 && !q.done());
    // Lowest queued index first: the requeued game 0.
    assert(q.take(1, 2.0) == 0);
    assert(throwsLogic([&] { q.readmit(1); }));   // no longer retired
    q.finished(1, 0, 3.0);
    assert(q.finishedBy(1) == 2 && q.finishedGames() == 2);
    // Forced mode has no retirement, so none to undo.
    GameQueue f({0, 1}, {1, 1});
    assert(throwsLogic([&] { f.readmit(0); }));
}

// Forced assignment: each engine gets its own games, in index order, no
// matter who asks first or when.
static void test_forced_assignment() {
    const std::vector<int> engineOf = {1, 0, 0, 1, 1, 0};
    GameQueue q(engineOf, {2, 1});
    assert(q.take(1, 0) == 0 && q.take(1, 0) == GameQueue::kWait);
    assert(q.take(0, 0) == 1 && q.take(0, 0) == 2 && q.take(0, 0) == GameQueue::kWait);
    q.finished(1, 0, 5.0);
    q.finished(0, 1, 100.0);
    q.finished(0, 2, 100.0);
    // The rule would hold a slow engine back here; forced mode does not.
    assert(q.take(1, 100.0) == 3);
    assert(q.take(0, 100.0) == 5);
    q.finished(1, 3, 101.0);
    assert(q.take(1, 101.0) == 4);
    q.finished(1, 4, 102.0);
    q.finished(0, 5, 102.0);
    assert(q.done());
    for (int i = 0; i < 6; ++i) assert(q.playedBy(i) == engineOf[static_cast<size_t>(i)]);
    assert(throwsLogic([&] { GameQueue bad(std::vector<int>{0, 2}, {1, 1}); }));
    GameQueue r(engineOf, {2, 1});
    assert(throwsLogic([&] { r.retire(0); }));
    assert(throwsLogic([&] { r.addEngine(1); }));
}

// The handout rule. Engine 0 is fast (games of 10 s), engine 1 slow
// (100 s); both have finished a game, so their latencies are known.
static void test_handout_rule() {
    // Warm up: each engine finishes one game, so λ = 10 and 100.
    auto warm = [](GameQueue& q) {
        assert(q.take(0, 0) == 0);
        q.finished(0, 0, 10.0);
        assert(q.take(1, 0) == 1);
        q.finished(1, 1, 100.0);
        assert(std::abs(q.latency(0) - 10.0) < 1e-12 && std::abs(q.latency(1) - 100.0) < 1e-12);
    };
    {
        // Nothing in flight: bound = now, so nobody finishes "in time" and
        // nobody else can absorb the queue (C = 0): give.
        GameQueue q(4, {1, 1});
        warm(q);
        assert(q.take(0, 100.0) == 2);
        // Engine 0's game ends at 110 = bound; engine 1 would end at 200.
        // Engine 0's slot frees at 110 and could end one more at 120 > 110:
        // it does not count, C = 0 < 1 queued: give.
        assert(q.take(1, 100.0) == 3);
    }
    {
        // A slow game in flight sets the bound; a fast engine finishes in
        // time and is given games.
        GameQueue q(5, {2, 1});
        warm(q);
        assert(q.take(1, 100.0) == 2);   // C = 0 (engine 0's free slots end at 110 > bound 100)
        assert(q.take(0, 100.0) == 3);   // bound 200: 110 <= 200
        q.finished(1, 2, 150.0);         // λ_1 = (100 + 50) / 2 = 75
        // bound = max(now 150, game 3's 110) = 150; engine 1 would end at
        // 225. Engine 0: game 3's slot frees at 150 and ends one more at
        // 160 > 150; its free slot also ends at 160: C = 0. Give.
        assert(q.take(1, 150.0) == 4);
    }
    {
        // Predictions that are overdue stop counting.
        GameQueue q(8, {3, 1});
        warm(q);
        assert(q.take(1, 100.0) == 2);   // slow game: bound 200
        assert(q.take(0, 100.0) == 3 && q.take(0, 100.0) == 4 && q.take(0, 100.0) == 5);
        q.finished(1, 2, 199.0);         // λ_1 = 99.5
        // Engine 0's games were due at 110: bound = now = 199. Engine 1
        // would end at 298.5; engine 0's slots, if they freed now, would end
        // at 209 > 199: C = 0 < 2 queued. Give.
        assert(q.take(1, 199.0) == 6);
    }
    {
        // Holding: the fast engine's free slots end games before the slow
        // game in flight does, so the slow engine leaves the queue to it.
        GameQueue q(6, {2, 2});
        warm(q);
        assert(q.take(1, 100.0) == 2);   // C = 0: give
        assert(q.take(1, 100.0) == 3);   // bound 200 = now + 100: in time
        q.finished(1, 3, 101.0);         // a very short game: λ_1 = (100 + 1) / 2 = 50.5
        // bound = game 2's 100 + 50.5 = 150.5; engine 1 would end at 151.5.
        // Engine 0's two free slots end games at 111 <= 150.5: C = 2, and 2
        // games are queued: wait.
        assert(q.take(1, 101.0) == GameQueue::kWait);
        assert(q.take(0, 101.0) == 4);   // in time
        assert(q.take(0, 101.0) == 5);
        assert(q.take(1, 101.0) == GameQueue::kWait);   // nothing queued
        // Without the rule, the slow engine would have taken one.
        GameQueue plain(6, {2, 2});
        plain.setHandoutRule(false);
        warm(plain);
        assert(plain.take(1, 100.0) == 2 && plain.take(1, 100.0) == 3);
        plain.finished(1, 3, 101.0);
        assert(plain.take(1, 101.0) == 4);
    }
    {
        // Unknown latency: an engine that has not finished a game yet gets
        // games freely, and its games do not set the bound.
        GameQueue q(4, {1, 1});
        assert(q.take(0, 0) == 0);
        q.finished(0, 0, 10.0);
        assert(q.take(1, 10.0) == 1);    // engine 1: unknown, give
        assert(q.take(0, 10.0) == 2);    // bound 10, C = 0: give
        q.finished(0, 2, 1000.0);        // λ_0 = 505
        assert(q.take(0, 1000.0) == 3);  // bound 1000, C = 0: give
    }
}

// The rule never stalls: whatever the times, an engine that keeps asking
// with a free slot eventually gets every queued game.
static void test_rule_never_stalls() {
    Rng rng(7);
    for (int trial = 0; trial < 200; ++trial) {
        const int engines = 1 + rng.below(4), games = 1 + rng.below(30);
        std::vector<int> conc;
        for (int e = 0; e < engines; ++e) conc.push_back(1 + rng.below(4));
        GameQueue q(games, conc);
        double now = 0;
        std::vector<std::vector<std::pair<int, double>>> running(static_cast<size_t>(engines));
        int steps = 0;
        while (!q.done()) {
            assert(++steps < 100000);
            now += rng.uniform() * 5;
            const int e = rng.below(engines);
            auto& mine = running[static_cast<size_t>(e)];
            // Finish games whose (random) time has come.
            for (size_t k = 0; k < mine.size();) {
                if (mine[k].second <= now) {
                    q.finished(e, mine[k].first, now);
                    mine.erase(mine.begin() + static_cast<long>(k));
                } else {
                    ++k;
                }
            }
            for (int i; (i = q.take(e, now)) >= 0;) mine.push_back({i, now + 1 + rng.uniform() * 50 * (e + 1)});
        }
        for (int e = 0; e < engines; ++e) assert(q.take(e, now) == GameQueue::kNone);
    }
}

// Dynamic concurrency: the hosts file's worker keys when set, else a
// quarter of the share for a GPU engine and the CPU rule for naive and blas.
static void test_dynamic_workers() {
    MachineSettings local, remote;
    local.alias = "local";
    remote.alias = "mini1";
    assert(dynamicWorkers(local, "metal", 104, 400, 18) == 26);
    assert(dynamicWorkers(remote, "metal", 20, 400, 18) == 5);
    assert(dynamicWorkers(remote, "cuda", 256, 400, 18) == 64);
    assert(dynamicWorkers(remote, "cuda", 1023, 2000, 18) == 256);   // at most 256
    assert(dynamicWorkers(remote, "cuda16", 256, 400, 18) == 64);    // the 16-bit engine as cuda
    assert(dynamicWorkers(local, "metal", 1, 400, 18) == 1 && dynamicWorkers(local, "metal", 0, 400, 18) == 1);
    assert(dynamicWorkers(local, "metal", 400, 3, 18) == 3);         // at most the games
    // CPU engines: the rule, capped by the games, not the share.
    assert(dynamicWorkers(local, "blas", 2, 400, 18) == 4 && dynamicWorkers(remote, "naive", 1, 400, 18) == 2);
    local.metalWorkers = 36;
    remote.cudaWorkers = 128;
    remote.cpuWorkers = 6;
    assert(dynamicWorkers(local, "metal", 104, 400, 18) == 36);
    assert(dynamicWorkers(remote, "cuda", 256, 400, 18) == 128);
    assert(dynamicWorkers(remote, "cuda16", 256, 400, 18) == 128);   // cuda_workers sets both
    assert(dynamicWorkers(remote, "blas", 1, 400, 18) == 6);
    assert(dynamicWorkers(local, "metal", 104, 20, 18) == 20);
    // The Core ML engines as the GPU ones: a quarter of the share, or their keys.
    assert(dynamicWorkers(local, "ane", 104, 400, 18) == 26 && dynamicWorkers(remote, "coreml_gpu", 20, 400, 18) == 5);
    local.aneWorkers = 12;
    remote.coremlGpuWorkers = 40;
    assert(dynamicWorkers(local, "ane", 104, 400, 18) == 12 && dynamicWorkers(remote, "coreml_gpu", 20, 400, 18) == 40);
    assert(dynamicWorkers(local, "coreml_gpu", 104, 400, 18) == 26);   // ane_workers is not its key
}

// ---- tail takeover ----------------------------------------------------------
//
// The scenes below: takeover on and the handout rule off (so every take()
// gives a game while one is queued), engine 0 finishing six games of 1000
// evaluations each (the lengths L is computed from), then every game left
// handed out.

// Engine `engine` takes and finishes `count` games of `evaluations` each.
static void finishGames(GameQueue& q, int engine, int count, long long evaluations, double now) {
    for (int k = 0; k < count; ++k) {
        const int i = q.take(engine, now);
        assert(i >= 0);
        q.finished(engine, i, now, evaluations);
    }
}

// Every queued game to the engines in order, each up to its concurrency.
static void handOutAll(GameQueue& q, double now) {
    for (int e = 0; e < q.engines(); ++e)
        while (q.take(e, now) >= 0) {
        }
    assert(q.queued() == 0);
}

// Two progress reports, the last at (evaluations, seconds).
static void report(GameQueue& q, int engine, int index, long long evaluations, double seconds) {
    q.progress(engine, index, evaluations / 2, seconds / 2);
    q.progress(engine, index, evaluations, seconds);
}

// `games` games; engine 0 finishes six of them, the rest are handed out.
static GameQueue tailScene(int games, std::vector<int> concurrency) {
    GameQueue q(games, std::move(concurrency));
    q.setHandoutRule(false);
    q.setTakeover(true);
    finishGames(q, 0, 6, 1000, 50.0);
    handOutAll(q, 50.0);
    return q;
}

// Takeover only with the flag on, nothing queued, not forced, and some game
// finished with its length known.
static void test_takeover_needs_empty_queue_and_flag() {
    GameQueue q(8, {8, 2});
    q.setHandoutRule(false);
    finishGames(q, 0, 6, 1000, 50.0);
    assert(q.take(0, 50.0) == 6);
    report(q, 0, 6, 200, 2000);
    q.setTakeover(true);
    assert(q.takeOver(1, 6, 2050).index == GameQueue::kWait);   // game 7 is queued
    assert(q.take(1, 50.0) == 7 && q.queued() == 0);
    q.setTakeover(false);
    assert(q.takeOver(1, 6, 2050).index == GameQueue::kWait);   // the flag is off
    q.setTakeover(true);
    const GameQueue::Takeover t = q.takeOver(1, 6, 2050);
    assert(t.index == 6 && t.from == 0 && !t.probe);
    {
        // Off by default.
        GameQueue d(7, {1, 1});
        d.setHandoutRule(false);
        finishGames(d, 0, 6, 1000, 50.0);
        handOutAll(d, 50.0);
        report(d, 0, 6, 200, 2000);
        assert(d.takeOver(1, 6, 2050).index == GameQueue::kWait);
        d.setTakeover(true);
        assert(d.takeOver(1, 6, 2050).index == 6);
    }
    {
        // No length known (the 3-argument finished records none): no takeover.
        GameQueue n(7, {1, 1});
        n.setHandoutRule(false);
        n.setTakeover(true);
        for (int k = 0; k < 6; ++k) n.finished(0, n.take(0, 50.0), 50.0);
        handOutAll(n, 50.0);
        report(n, 0, 6, 200, 2000);
        assert(n.takeOver(1, 6, 2050).index == GameQueue::kWait);
        assert(n.takeOver(1, -1, 2050).index == GameQueue::kWait);   // nor a probe
    }
    {
        // Forced mode never takes over.
        GameQueue f(std::vector<int>{0, 0, 0, 0, 0, 0, 0}, {1, 1});
        f.setTakeover(true);
        finishGames(f, 0, 6, 1000, 50.0);
        assert(f.take(0, 50.0) == 6 && f.queued() == 0);
        report(f, 0, 6, 200, 2000);
        assert(f.takeOver(1, 6, 2050).index == GameQueue::kWait);
        assert(f.takeOver(1, -1, 2050).index == GameQueue::kWait);
    }
}

// The holder's game at 200 of an expected 1000 evaluations after 2000 s:
// R = 800 x 10 = 8000 s left there. A fresh copy here takes T = 1000 x s_e.
static void test_takeover_margin() {
    GameQueue q = tailScene(7, {1, 1});
    report(q, 0, 6, 200, 2000);
    // s_e = 7: 7000 x 1.25 = 8750 >= 8000. Wait, and nothing changes.
    assert(q.takeOver(1, 7, 2050).index == GameQueue::kWait);
    assert(q.held(0) == std::vector<int>({6}) && q.inFlight(1) == 0);
    // s_e = 6: 6000 x 1.25 = 7500 < 8000. Ownership moves.
    const GameQueue::Takeover t = q.takeOver(1, 6, 2050);
    assert(t.index == 6 && t.from == 0 && !t.probe);
    assert(q.held(0).empty() && q.inFlight(0) == 0);
    assert(q.held(1) == std::vector<int>({6}) && q.inFlight(1) == 1);
    assert(q.shadowOf(6) == -1 && q.shadows(1).empty());
    // The taker finishes it.
    q.finished(1, 6, 3000, 1000);
    assert(q.done() && q.playedBy(6) == 1);
}

// Of two candidates, the one with the larger time left, not the lower index.
static void test_takeover_picks_largest_remaining() {
    GameQueue q = tailScene(8, {2, 1});
    report(q, 0, 6, 100, 500);    // R = 900 x 5 = 4500
    report(q, 0, 7, 200, 2000);   // R = 800 x 10 = 8000
    const GameQueue::Takeover t = q.takeOver(1, 1, 2050);
    assert(t.index == 7 && t.from == 0);
    assert(q.held(0) == std::vector<int>({6}));
}

// A game that reported once is not a candidate yet.
static void test_takeover_needs_two_reports() {
    GameQueue q = tailScene(7, {1, 1});
    q.progress(0, 6, 200, 2000);
    assert(q.takeOver(1, 1, 2050).index == GameQueue::kWait);
    assert(q.takeOver(1, -1, 2050).index == GameQueue::kWait);   // nor a probe
    q.progress(0, 6, 300, 3000);
    assert(q.takeOver(1, 1, 3050).index == 6);
}

// A game moves by takeover at most once.
static void test_takeover_once() {
    GameQueue q = tailScene(7, {1, 1, 1});
    report(q, 0, 6, 200, 2000);
    assert(q.takeOver(1, 6, 2050).index == 6);
    report(q, 1, 6, 100, 1000);   // the taker's slow copy, reported twice
    assert(q.takeOver(2, 0.001, 3050).index == GameQueue::kWait);
    assert(q.takeOver(2, -1, 3050).index == GameQueue::kWait);   // nor a probe
    assert(q.takeOver(0, 0.001, 3050).index == GameQueue::kWait);
    assert(q.takenOverBy(1) == 1 && q.takenOverBy(2) == 0);
}

// After a takeover, the taker waits until its new copy has reported twice.
static void test_one_at_a_time() {
    GameQueue q = tailScene(8, {2, 2});
    report(q, 0, 6, 200, 2000);   // R = 8000
    report(q, 0, 7, 100, 500);    // R = 4500
    assert(q.takeOver(1, 1, 2050).index == 6);
    assert(q.inFlight(1) == 1);   // a free slot, but the new copy has not reported
    assert(q.takeOver(1, 1, 2050).index == GameQueue::kWait);
    q.progress(1, 6, 100, 10);
    assert(q.takeOver(1, 1, 2060).index == GameQueue::kWait);
    q.progress(1, 6, 200, 20);
    const GameQueue::Takeover t = q.takeOver(1, 1, 2070);
    assert(t.index == 7 && t.from == 0);
    assert(q.held(1) == std::vector<int>({6, 7}) && q.held(0).empty());
}

// A taker with no measured pace plays a shadow; with its pace measured, the
// probe commits and ownership moves.
static void test_probe_commit() {
    GameQueue q = tailScene(7, {1, 1, 1});
    report(q, 0, 6, 200, 2000);
    const GameQueue::Takeover t = q.takeOver(1, -1, 2050);
    assert(t.index == 6 && t.from == 0 && t.probe);
    assert(q.held(0) == std::vector<int>({6}) && q.held(1).empty());
    assert(q.shadows(1) == std::vector<int>({6}) && q.shadowOf(6) == 1);
    assert(q.inFlight(1) == 1 && q.inFlight(0) == 1);
    // A shadowed game is no candidate for anyone else.
    assert(q.takeOver(2, -1, 2050).index == GameQueue::kWait);
    assert(q.takeOver(2, 0.001, 2050).index == GameQueue::kWait);
    // The shadow reports twice; the pace it measured passes the rule.
    q.progress(1, 6, 50, 300);
    q.progress(1, 6, 100, 600);
    const GameQueue::Takeover c = q.resolveProbe(1, 6, 6, 2650);
    assert(c.index == 6 && c.from == 0 && !c.probe);
    assert(q.held(1) == std::vector<int>({6}) && q.held(0).empty());
    assert(q.shadows(1).empty() && q.shadowOf(6) == -1);
    assert(q.inFlight(1) == 1 && q.inFlight(0) == 0);
    assert(q.takenOverBy(1) == 1 && q.givenUpBy(0) == 1);
    // Committed: once only.
    assert(q.takeOver(2, 0.001, 2700).index == GameQueue::kWait);
    q.finished(1, 6, 3000, 1000);
    assert(q.done() && q.playedBy(6) == 1);
}

// A probe that turns out slow leaves the game with its holder, still
// eligible; the dropped shadow blocks only its own engine until acknowledged.
static void test_probe_abandon_keeps_eligible() {
    GameQueue q = tailScene(7, {1, 1, 1});
    report(q, 0, 6, 200, 2000);
    assert(q.takeOver(1, -1, 2050).probe);
    q.progress(1, 6, 50, 450);
    q.progress(1, 6, 100, 900);
    // s_e = 9: 9000 x 1.25 >= 8000.
    const GameQueue::Takeover a = q.resolveProbe(1, 6, 9, 2950);
    assert(a.index == GameQueue::kWait);
    assert(q.shadows(1).empty() && q.shadowOf(6) == -1 && q.inFlight(1) == 0);
    assert(q.held(0) == std::vector<int>({6}));
    assert(q.takenOverBy(1) == 0 && q.givenUpBy(0) == 0);
    q.dropCopy(1, 6);
    assert(q.unacknowledged(1, 6));
    assert(q.takeOver(1, -1, 2950).index == GameQueue::kWait);   // its dropped shadow is unacknowledged
    q.acknowledged(1, 6);
    assert(!q.unacknowledged(1, 6));
    // Another engine may take it over.
    const GameQueue::Takeover t = q.takeOver(2, 6, 2950);
    assert(t.index == 6 && t.from == 0 && !t.probe);
    assert(q.held(2) == std::vector<int>({6}));
}

// The holder finishes, or fails, while a probe is undecided.
static void test_holder_finishes_during_probe() {
    {
        GameQueue q = tailScene(7, {1, 1});
        report(q, 0, 6, 200, 2000);
        assert(q.takeOver(1, -1, 2050).probe && q.shadowOf(6) == 1);
        q.finished(0, 6, 2500, 1000);
        assert(q.done() && q.playedBy(6) == 0);
        q.dropShadow(1, 6);
        assert(q.shadowOf(6) == -1 && q.shadows(1).empty() && q.inFlight(1) == 0 && q.held(1).empty());
        assert(q.takenOverBy(1) == 0 && q.givenUpBy(0) == 0);
        q.dropShadow(1, 6);   // again: nothing left to drop
    }
    {
        // A probe resolved after its holder finished is abandoned, whatever the pace.
        GameQueue q = tailScene(7, {1, 1});
        report(q, 0, 6, 200, 2000);
        assert(q.takeOver(1, -1, 2050).probe);
        q.finished(0, 6, 2500, 1000);
        report(q, 1, 6, 100, 10);
        assert(q.resolveProbe(1, 6, 0.001, 2600).index == GameQueue::kWait);
        assert(q.shadowOf(6) == -1 && q.inFlight(1) == 0 && q.playedBy(6) == 0);
    }
    {
        // The holder fails: its game is queued again, the probe is abandoned,
        // and the shadowing engine is not handed the game it shadows.
        GameQueue q = tailScene(7, {1, 1, 1});
        report(q, 0, 6, 200, 2000);
        assert(q.takeOver(1, -1, 2050).probe);
        q.requeue(0, 6);
        assert(q.queued() == 1 && q.held(0).empty());
        report(q, 1, 6, 100, 10);
        assert(q.resolveProbe(1, 6, 0.001, 2600).index == GameQueue::kWait);
        assert(q.shadowOf(6) == -1 && q.inFlight(1) == 0);
        assert(q.take(2, 2600) == 6);
    }
    {
        // A negative pace at resolution abandons.
        GameQueue q = tailScene(7, {1, 1});
        report(q, 0, 6, 200, 2000);
        assert(q.takeOver(1, -1, 2050).probe);
        report(q, 1, 6, 100, 10);
        assert(q.resolveProbe(1, 6, -1, 2600).index == GameQueue::kWait);
        assert(q.shadowOf(6) == -1 && q.held(0) == std::vector<int>({6}));
    }
    {
        // A shadowing engine is not handed the game it shadows.
        GameQueue q = tailScene(7, {1, 2, 1});
        report(q, 0, 6, 200, 2000);
        assert(q.takeOver(1, -1, 2050).probe);
        q.requeue(0, 6);
        assert(q.take(1, 2100) == GameQueue::kWait && q.take(2, 2100) == 6);
    }
}

// An engine whose copy of a game was dropped is not handed that game again
// until the drop is acknowledged.
static void test_unacked_copy_blocks_take() {
    GameQueue q = tailScene(7, {1, 1});
    report(q, 0, 6, 200, 2000);
    assert(q.takeOver(1, 6, 2050).index == 6);
    q.dropCopy(0, 6);
    assert(q.unacknowledged(0, 6) && !q.unacknowledged(1, 6));
    q.requeue(1, 6);   // the taker failed
    q.retire(1);
    assert(q.queued() == 1);
    for (int k = 0; k < 3; ++k) assert(q.take(0, 2100 + k) == GameQueue::kWait);
    q.acknowledged(0, 6);
    assert(!q.unacknowledged(0, 6));
    assert(q.take(0, 2200) == 6);
}

// The taker fails; its taken-over game is requeued and finishes once.
static void test_requeue_after_taker_fails() {
    GameQueue q = tailScene(7, {1, 1, 1});
    report(q, 0, 6, 200, 2000);
    assert(q.takeOver(1, 6, 2050).index == 6);
    q.dropCopy(0, 6);
    q.acknowledged(0, 6);
    q.retire(1);
    for (int i : q.held(1)) q.requeue(1, i);
    assert(q.queued() == 1 && q.held(1).empty());
    assert(q.take(0, 2100) == 6);
    report(q, 0, 6, 100, 100);
    // Still taken over once: not again.
    assert(q.takeOver(2, 0.001, 2300).index == GameQueue::kWait);
    q.finished(0, 6, 3000, 1000);
    assert(q.done() && q.finishedGames() == q.games() && q.playedBy(6) == 0);
    assert(q.takenOverBy(1) == 1 && q.givenUpBy(0) == 1);
}

// A slower taker leaves the game to a faster engine with a free slot whose
// pace is known (passed within kPaceFreshSeconds) and could take it.
static void test_defers_to_faster_idle_engine() {
    // Engine 2 asks (pace 1) before game 6 is a candidate; then engine 1
    // (pace 6) would take it over, but engine 2 is idle and faster.
    auto scene = [](double pace2) {
        GameQueue q = tailScene(7, {1, 1, 1});
        q.progress(0, 6, 100, 1000);
        assert(q.takeOver(2, pace2, 2000).index == GameQueue::kWait);   // no candidate yet
        q.progress(0, 6, 200, 2000);                                     // R = 8000
        return q;
    };
    {
        GameQueue q = scene(1);
        assert(q.takeOver(1, 6, 2050).index == GameQueue::kWait);   // 1 x 1.25 < 6: defer
        assert(q.takeOver(1, -1, 2050).index == GameQueue::kWait);  // nor probe: engine 2 could take it
        assert(q.held(0) == std::vector<int>({6}) && q.shadowOf(6) == -1);
        const GameQueue::Takeover t = q.takeOver(2, 1, 2060);
        assert(t.index == 6 && t.from == 0 && !t.probe);
    }
    {
        // A pace passed exactly kPaceFreshSeconds ago is still known.
        GameQueue q = scene(1);
        assert(q.takeOver(1, 6, 2000 + GameQueue::kPaceFreshSeconds).index == GameQueue::kWait);
    }
    {
        // A pace passed more than kPaceFreshSeconds ago is not known.
        GameQueue q = scene(1);
        assert(q.takeOver(1, 6, 2000 + GameQueue::kPaceFreshSeconds + 1).index == 6);
    }
    {
        // Not clearly faster (5 x 1.25 >= 6): no deferral.
        GameQueue q = scene(5);
        assert(q.takeOver(1, 6, 2050).index == 6);
    }
    {
        // A known engine that could not take it (9000 x 1.25 >= 8000) does
        // not stop a probe.
        GameQueue q = scene(9);
        const GameQueue::Takeover t = q.takeOver(1, -1, 2050);
        assert(t.index == 6 && t.probe);
    }
    {
        // An unknown pace is no reason to defer.
        GameQueue q = scene(-1);
        assert(q.takeOver(1, 6, 2050).index == 6);
    }
    {
        // A pace passed to resolveProbe counts too. Engine 0 holds games 6
        // and 7 (R = 8000 each); engine 2 probes 6 and commits at pace 1,
        // which leaves it a free slot; engine 1 then defers on game 7.
        GameQueue q = tailScene(8, {2, 1, 2});
        report(q, 0, 6, 200, 2000);
        report(q, 0, 7, 200, 2000);
        assert(q.takeOver(2, -1, 2050).index == 6);
        report(q, 2, 6, 100, 900);
        assert(q.resolveProbe(2, 6, 1, 2950).index == 6);
        assert(q.takeOver(1, 6, 2960).index == GameQueue::kWait);
        assert(q.takeOver(2, 1, 2970).index == 7);
    }
}

// A probe is resolved against the holder it began with: if the holder
// failed and the game went to another engine, or back to the same engine
// as a new copy that has not reported enough, it abandons.
static void test_probe_abandons_when_holder_changed() {
    {
        GameQueue q = tailScene(7, {1, 1, 1});
        report(q, 0, 6, 200, 2000);
        assert(q.takeOver(1, -1, 2050).probe);
        q.requeue(0, 6);
        q.retire(0);
        assert(q.take(2, 2100) == 6);
        report(q, 2, 6, 200, 2000);   // the new holder's copy, reported enough
        report(q, 1, 6, 100, 10);
        assert(q.resolveProbe(1, 6, 0.001, 2700).index == GameQueue::kWait);
        assert(q.shadowOf(6) == -1 && q.held(2) == std::vector<int>({6}) && q.inFlight(1) == 0);
        assert(q.takenOverBy(1) == 0 && q.givenUpBy(2) == 0);
    }
    {
        // The same holder, but a new copy with fewer than kMinReports reports.
        GameQueue q = tailScene(7, {1, 1});
        report(q, 0, 6, 200, 2000);
        assert(q.takeOver(1, -1, 2050).probe);
        q.requeue(0, 6);
        assert(q.take(0, 2100) == 6);
        q.progress(0, 6, 200, 2000);
        report(q, 1, 6, 100, 10);
        assert(q.resolveProbe(1, 6, 0.001, 2700).index == GameQueue::kWait);
        assert(q.shadowOf(6) == -1 && q.held(0) == std::vector<int>({6}));
    }
}

// A slow engine whose probe was just abandoned does not probe again while
// the pace it measured is fresh: an unknown pace passed to takeOver stands
// for the engine's last known one.
static void test_no_reprobe_after_abandon() {
    GameQueue q = tailScene(7, {1, 1});
    report(q, 0, 6, 200, 2000);   // R = 8000
    assert(q.takeOver(1, -1, 2050).probe);
    report(q, 1, 6, 100, 900);
    assert(q.resolveProbe(1, 6, 9, 2950).index == GameQueue::kWait);   // 9000 x 1.25 >= 8000
    q.dropCopy(1, 6);
    q.acknowledged(1, 6);
    // Within kPaceFreshSeconds: judged at pace 9, so neither probe nor takeover.
    assert(q.takeOver(1, -1, 2960).index == GameQueue::kWait);
    assert(q.takeOver(1, -1, 2950 + GameQueue::kPaceFreshSeconds).index == GameQueue::kWait);
    assert(q.shadowOf(6) == -1 && q.inFlight(1) == 0);
    // Once that pace is stale, it may probe again.
    const GameQueue::Takeover t = q.takeOver(1, -1, 2950 + GameQueue::kPaceFreshSeconds + 1);
    assert(t.index == 6 && t.probe);
    // A fresh known pace fast enough to pass the rule: an unknown pace passed
    // later stands for it and takes over outright.
    GameQueue u = tailScene(8, {2, 2});
    report(u, 0, 6, 200, 2000);
    report(u, 0, 7, 200, 2000);
    assert(u.takeOver(1, 6, 2050).index == 6);
    report(u, 1, 6, 100, 600);
    const GameQueue::Takeover v = u.takeOver(1, -1, 2100);   // stands for pace 6: a takeover, not a probe
    assert(v.index == 7 && !v.probe);
}

// The faster engine has no free slot (or is retired): no deferral.
static void test_no_deferral_when_faster_engine_busy() {
    GameQueue q = tailScene(8, {1, 1, 1});   // engine 0 holds 6, engine 1 holds 7
    q.progress(0, 6, 100, 1000);
    assert(q.takeOver(1, 0.001, 2000).index == GameQueue::kWait);   // full, but its pace is recorded
    q.progress(0, 6, 200, 2000);
    const GameQueue::Takeover t = q.takeOver(2, 6, 2050);
    assert(t.index == 6 && t.from == 0);
    // A retired engine is not deferred to.
    GameQueue s = tailScene(7, {1, 1, 1, 1});
    s.progress(0, 6, 100, 1000);
    assert(s.takeOver(1, 0.001, 2000).index == GameQueue::kWait);
    s.retire(1);
    s.progress(0, 6, 200, 2000);
    assert(s.takeOver(2, 6, 2050).index == 6);
}

static void test_takeover_counts_and_emptied_at() {
    GameQueue q(8, {2, 1, 1});
    q.setHandoutRule(false);
    q.setTakeover(true);
    assert(q.emptiedAt() < 0);
    finishGames(q, 0, 6, 1000, 50.0);
    assert(q.emptiedAt() < 0);
    assert(q.take(0, 60.0) == 6 && q.emptiedAt() < 0);
    assert(q.take(0, 70.0) == 7 && q.emptiedAt() == 70.0);
    report(q, 0, 6, 200, 2000);
    report(q, 0, 7, 100, 500);
    assert(q.takeOver(1, 1, 2100).index == 6);
    assert(q.takeOver(2, 1, 2100).index == 7);
    assert(q.takenOverBy(0) == 0 && q.takenOverBy(1) == 1 && q.takenOverBy(2) == 1);
    assert(q.givenUpBy(0) == 2 && q.givenUpBy(1) == 0 && q.givenUpBy(2) == 0);
    // Emptied again after a requeue: the latest time counts.
    q.requeue(2, 7);
    assert(q.take(0, 2200) == 7 && q.emptiedAt() == 2200);
}

// ---- the simulation ---------------------------------------------------------
//
// Engines evaluate R(n) = rmax * min(1, n / sat) positions per second with n
// games in flight, shared equally among them; a game costs a random number
// of evaluations. Static: assignGames' slices, every game of a slice at
// once. Dynamic: each engine keeps its concurrency in flight from the queue,
// asking whenever a game ends and every `tick` seconds while it waits.

struct SimEngine {
    std::string name;
    double rmax, sat;
    int concurrency;   // dynamic only
    bool tailOnly = false;   // takes no game from the queue, only takes over (an arena tail engine)
};

struct SimResult {
    double phase = 0;                  // seconds until the last game ends
    std::vector<double> engineEnd;     // when each engine's last game ended
};

// Tail takeover in the simulation (off when absent). Each running copy
// reports its progress every `reportEvery` evaluations; with `takeover`,
// an engine with a free slot and nothing queued calls takeOver with its
// pace: seconds per evaluation of one game at its load n, n / R(n), or
// unknown (a probe) with nothing in flight. A shadow plays at its engine's
// load like any game (n counts it), and is resolved at its kMinReports-th
// report with the engine's pace at its load then. Drops are acknowledged
// at once. A tail-only engine takes no game from the queue, only takes over.
struct SimTail {
    double reportEvery = 0;
    bool takeover = false;
    std::vector<int> takeovers, commits, abandons;   // per engine
    std::vector<int> finishes;                       // per game: times it finished
};

// The phase with each engine e playing the games `given(e, now)` hands it.
static SimResult simulate(const std::vector<SimEngine>& engines, const std::vector<double>& cost,
                          const std::vector<std::vector<int>>* slices, GameQueue* queue,
                          SimTail* tail = nullptr) {
    const size_t E = engines.size();
    struct Running {
        int game;
        double left;
        double done = 0, start = 0, nextReport = 0;
        int reports = 0;
        bool shadow = false;
    };
    std::vector<std::vector<Running>> running(E);
    SimResult out;
    out.engineEnd.assign(E, 0);
    const bool reports = queue && tail && tail->reportEvery > 0;
    const bool takeover = reports && tail->takeover;
    if (tail) {
        tail->takeovers.assign(E, 0);
        tail->commits.assign(E, 0);
        tail->abandons.assign(E, 0);
        tail->finishes.assign(cost.size(), 0);
    }
    if (slices)
        for (size_t e = 0; e < E; ++e)
            for (int i : (*slices)[e]) running[e].push_back({i, cost[static_cast<size_t>(i)]});
    double now = 0;
    const double tick = 30;
    auto perGame = [&](size_t e) {
        const double n = static_cast<double>(running[e].size());
        return engines[e].rmax * std::min(1.0, n / engines[e].sat) / n;
    };
    auto pace = [&](size_t e) { return running[e].empty() ? -1.0 : 1.0 / perGame(e); };
    auto start = [&](size_t e, int i, bool shadow) {
        Running r{i, cost[static_cast<size_t>(i)]};
        r.start = now;
        r.nextReport = reports ? tail->reportEvery : 0;
        r.shadow = shadow;
        running[e].push_back(r);
    };
    auto find = [&](size_t e, int i) {
        auto it = std::find_if(running[e].begin(), running[e].end(), [&](const Running& r) { return r.game == i; });
        assert(it != running[e].end());
        return it;
    };
    // The queue dropped engine e's copy of game i: it stops, acknowledged at once.
    auto drop = [&](size_t e, int i) {
        running[e].erase(find(e, i));
        queue->dropCopy(static_cast<int>(e), i);
        queue->acknowledged(static_cast<int>(e), i);
    };
    auto ask = [&] {
        if (!queue) return;
        for (size_t e = 0; e < E; ++e)
            if (!engines[e].tailOnly)
                for (int i; (i = queue->take(static_cast<int>(e), now)) >= 0;) start(e, i, false);
        if (!takeover) return;
        for (size_t e = 0; e < E; ++e) {
            if (queue->queued() > 0 || queue->inFlight(static_cast<int>(e)) >= engines[e].concurrency) continue;
            const GameQueue::Takeover t = queue->takeOver(static_cast<int>(e), pace(e), now);
            if (t.index < 0) continue;
            if (!t.probe) {
                drop(static_cast<size_t>(t.from), t.index);
                ++tail->takeovers[e];
            }
            start(e, t.index, t.probe);
        }
    };
    ask();
    for (long long step = 0;; ++step) {
        assert(step < 10000000);
        // The next game to end (or copy to report), at the current rates.
        double dt = 1e300;
        bool any = false;
        for (size_t e = 0; e < E; ++e) {
            if (running[e].empty()) continue;
            any = true;
            const double v = perGame(e);
            for (const Running& r : running[e]) {
                dt = std::min(dt, r.left / v);
                if (reports) dt = std::min(dt, (r.nextReport - r.done) / v);
            }
        }
        if (!any && (!queue || queue->done())) break;
        if (queue && queue->queued() > 0) dt = std::min(dt, tick);
        for (size_t e = 0; e < E; ++e) {
            if (running[e].empty()) continue;
            const double v = perGame(e);
            for (Running& r : running[e]) {
                r.left -= v * dt;
                r.done += v * dt;
            }
        }
        now += dt;
        if (reports) {
            std::vector<std::pair<size_t, int>> due;   // shadows to resolve
            for (size_t e = 0; e < E; ++e)
                for (Running& r : running[e]) {
                    if (r.done < r.nextReport - 1e-6) continue;
                    while (r.done >= r.nextReport - 1e-6) r.nextReport += tail->reportEvery;
                    ++r.reports;
                    queue->progress(static_cast<int>(e), r.game, std::llround(r.done), now - r.start);
                    if (r.shadow && r.reports == GameQueue::kMinReports) due.push_back({e, r.game});
                }
            for (const auto& [e, i] : due) {
                const GameQueue::Takeover t = queue->resolveProbe(static_cast<int>(e), i, pace(e), now);
                if (t.index >= 0) {
                    drop(static_cast<size_t>(t.from), i);
                    find(e, i)->shadow = false;
                    ++tail->commits[e];
                } else {
                    drop(e, i);
                    ++tail->abandons[e];
                }
            }
        }
        std::vector<std::pair<size_t, int>> ended;
        for (size_t e = 0; e < E; ++e)
            for (const Running& r : running[e])
                if (r.left <= 1e-6) ended.push_back({e, r.game});
        for (const auto& end : ended) {
            const size_t e = end.first;
            const int i = end.second;
            auto it = std::find_if(running[e].begin(), running[e].end(), [&](const Running& r) { return r.game == i; });
            if (it == running[e].end()) continue;   // a shadow its holder's end already dropped
            if (it->shadow) {
                // A shadow that ends before its decision: not a record.
                running[e].erase(it);
                queue->dropShadow(static_cast<int>(e), i);
                continue;
            }
            running[e].erase(it);
            if (queue) {
                if (tail) {
                    queue->finished(static_cast<int>(e), i, now, std::llround(cost[static_cast<size_t>(i)]));
                    ++tail->finishes[static_cast<size_t>(i)];
                } else {
                    queue->finished(static_cast<int>(e), i, now);
                }
                const int s = queue->shadowOf(i);
                if (s >= 0) {
                    // The holder finished first: its record is kept, the shadow dropped.
                    queue->dropShadow(s, i);
                    drop(static_cast<size_t>(s), i);
                }
            }
            out.engineEnd[e] = now;
        }
        ask();
    }
    out.phase = now;
    return out;
}

// 19x19 10x128 games: 760 evaluations per ply, plies ~ N(490, 60) in
// [300, 722] (the live run's averages and range).
static std::vector<double> gameCosts(int games, uint64_t seed) {
    Rng rng(seed);
    std::vector<double> cost;
    for (int i = 0; i < games; ++i) cost.push_back(std::clamp(490 + 60 * rng.normal(), 300.0, 722.0) * 760);
    return cost;
}

struct Summary {
    double mean = 0, worst = 0, spread = 0;   // loss against the ideal; mean spread of engine ends
};

static void test_simulation() {
    const int G = 400;
    // Fitted to the evidence (spec, "What the weights mean"): Studio GPU,
    // two minis, the PC's GPU.
    std::vector<SimEngine> engines = {
        {"local/metal", 2780, 4, 0}, {"mini1/metal", 490, 2, 0}, {"mini2/metal", 490, 2, 0}, {"pc/cuda", 6770, 40, 0}};
    struct Weighting {
        const char* name;
        std::vector<int> weights;
    };
    const std::vector<Weighting> weightings = {
        {"live weights 26/5/5/64", {26, 5, 5, 64}},
        {"minis weighted x2", {20, 10, 10, 60}},
        {"PC weighted short", {31, 5, 5, 59}},
    };
    std::printf("simulation: 19x19 10x128, %d games, 30 generations each; loss = phase / ideal - 1 "
                "(mean, worst), spread = last engine end - first (mean)\n", G);
    std::printf("  %-26s %-34s %8s %8s %9s\n", "weights", "allocation", "mean", "worst", "spread");
    for (const Weighting& w : weightings) {
        std::vector<EngineSpec> list;
        for (size_t e = 0; e < engines.size(); ++e) {
            EngineSpec s = parseEngineList(engines[e].name + ":1")[0];
            s.weight = w.weights[e];
            list.push_back(s);
        }
        const std::vector<Slice> slices = assignGames(list, G);
        std::vector<int> share(engines.size(), 0);
        for (const Slice& s : slices) share[static_cast<size_t>(s.engine)] = s.count;
        // The default concurrency (a quarter of the share for a GPU engine)
        // and the spec's recommendation for the live run.
        std::vector<int> quarter, tuned = {36, 4, 4, 128};
        for (size_t e = 0; e < engines.size(); ++e) {
            MachineSettings m;
            m.alias = engines[e].name.substr(0, engines[e].name.find('/'));
            quarter.push_back(dynamicWorkers(m, list[e].backend, share[e], G, 18));
        }
        struct Allocation {
            std::string name;
            std::vector<int> concurrency;   // empty: static
            bool rule;
        };
        auto label = [](const char* kind, const std::vector<int>& c) {
            return std::string(kind) + " " + std::to_string(c[0]) + "/" + std::to_string(c[1]) + "/" +
                   std::to_string(c[3]);
        };
        const std::vector<Allocation> allocations = {
            {"static", {}, false},
            {label("plain queue", quarter), quarter, false},
            {label("handout rule", quarter), quarter, true},
            {label("plain queue", tuned), tuned, false},
            {label("handout rule", tuned), tuned, true},
        };
        std::vector<Summary> summary(allocations.size());
        const int seeds = 30;
        for (int seed = 0; seed < seeds; ++seed) {
            const std::vector<double> cost = gameCosts(G, 1000 + static_cast<uint64_t>(seed));
            double rmax = 0;
            for (const SimEngine& e : engines) rmax += e.rmax;
            const double ideal = std::accumulate(cost.begin(), cost.end(), 0.0) / rmax;
            for (size_t a = 0; a < allocations.size(); ++a) {
                SimResult r;
                if (allocations[a].concurrency.empty()) {
                    std::vector<std::vector<int>> given(engines.size());
                    for (const Slice& s : slices)
                        for (int k = 0; k < s.count; ++k) given[static_cast<size_t>(s.engine)].push_back(s.first + k);
                    r = simulate(engines, cost, &given, nullptr);
                } else {
                    // The plain queue: an engine never waits while games are
                    // queued (as if every latency were unknown).
                    GameQueue q(G, allocations[a].concurrency);
                    if (!allocations[a].rule) q.setHandoutRule(false);
                    r = simulate(engines, cost, nullptr, &q);
                    assert(q.done());
                }
                const double loss = r.phase / ideal - 1;
                summary[a].mean += loss / seeds;
                summary[a].worst = std::max(summary[a].worst, loss);
                const auto [lo, hi] = std::minmax_element(r.engineEnd.begin(), r.engineEnd.end());
                summary[a].spread += (*hi - *lo) / seeds;
            }
        }
        for (size_t a = 0; a < allocations.size(); ++a)
            std::printf("  %-26s %-34s %7.1f%% %7.1f%% %8.0fs\n", a == 0 ? w.name : "",
                        allocations[a].name.c_str(), 100 * summary[a].mean, 100 * summary[a].worst,
                        summary[a].spread);
        // Acceptance: with the rule, dynamic beats static on average under
        // every weighting, with the default concurrency and the tuned one.
        assert(summary[2].mean < summary[0].mean && summary[4].mean < summary[0].mean);
    }
}

// Generation 13's engines at the tail of a 1000-game phase, with and
// without takeover, over a fixed list of seeds. The tail is the phase's end
// minus emptiedAt(). The PC either plays a game much faster at light load
// (sat 8) or not at all faster (sat 128).

struct TailRun {
    double emptied = 0, phase = 0, tail = 0;
    int commits = 0, abandons = 0;
};

// One phase: every game finishes exactly once; takeover changes nothing
// before the queue empties (checked by the caller).
static TailRun runTail(const std::vector<SimEngine>& engines, const std::vector<double>& cost, bool takeover,
                       bool print) {
    std::vector<int> concurrency;
    for (const SimEngine& e : engines) concurrency.push_back(e.concurrency);
    GameQueue q(static_cast<int>(cost.size()), concurrency);
    q.setTakeover(takeover);
    SimTail t;
    t.reportEvery = 10 * 1600;
    t.takeover = takeover;
    const SimResult r = simulate(engines, cost, nullptr, &q, &t);
    assert(q.done() && q.finishedGames() == static_cast<int>(cost.size()));
    for (int n : t.finishes) assert(n == 1);
    TailRun out;
    out.emptied = q.emptiedAt();
    assert(out.emptied > 0);
    out.phase = r.phase;
    out.tail = r.phase - out.emptied;
    for (size_t e = 0; e < engines.size(); ++e) {
        out.commits += t.commits[e];
        out.abandons += t.abandons[e];
    }
    if (print && takeover)
        for (size_t e = 0; e < engines.size(); ++e)
            std::printf("      %-17s took over %3d (probes committed %3d, abandoned %3d), gave up %3d\n",
                        engines[e].name.c_str(), q.takenOverBy(static_cast<int>(e)), t.commits[e],
                        t.abandons[e], q.givenUpBy(static_cast<int>(e)));
    return out;
}

static std::vector<double> tailCosts(int games, uint64_t seed) {
    Rng rng(seed);
    std::vector<double> cost;
    for (int i = 0; i < games; ++i) cost.push_back(std::round(300000 + 700000 * rng.uniform()));
    return cost;
}

static std::vector<SimEngine> generation13(double pcSat, bool pcTailOnly) {
    return {{"pc/cuda16", 4100, pcSat, 128, pcTailOnly},
            {"local/coreml_gpu", 2700, 32, 64},
            {"local/ane", 600, 16, 16},
            {"mini1/ane", 300, 8, 8},
            {"mini2/ane", 400, 8, 8}};
}

static void test_tail_takeover_simulation() {
    const int G = 1000;
    std::printf("tail takeover: %d games of 300k-1M evaluations, progress every 16000, seeds 1-8\n", G);
    for (const double pcSat : {8.0, 128.0}) {
        const std::vector<SimEngine> engines = generation13(pcSat, false);
        double cutSum = 0, cutMin = 1;
        int seeds = 0;
        for (uint64_t seed = 1; seed <= 8; ++seed) {
            const std::vector<double> cost = tailCosts(G, seed);
            const TailRun off = runTail(engines, cost, false, false);
            const TailRun on = runTail(engines, cost, true, seed == 1);
            assert(off.emptied == on.emptied);
            const double cut = 1 - on.tail / off.tail;
            std::printf("    pc sat %3.0f seed %d: tail %6.0f s -> %6.0f s (%5.1f%% shorter), phase %6.0f s -> %6.0f s "
                        "(%+.2f%%), probes committed %d, abandoned %d\n",
                        pcSat, static_cast<int>(seed), off.tail, on.tail, 100 * cut, off.phase, on.phase,
                        100 * (on.phase / off.phase - 1), on.commits, on.abandons);
            cutSum += cut;
            cutMin = std::min(cutMin, cut);
            ++seeds;
            // No light-load gain: the phase no longer than without takeover, within 1 %.
            if (pcSat == 128.0) assert(on.phase <= 1.01 * off.phase);
        }
        std::printf("  pc sat %3.0f: tail cut mean %.1f%%, worst %.1f%%\n", pcSat, 100 * cutSum / seeds, 100 * cutMin);
        // A fast light load: the tail at least 30 % shorter on average, and
        // at least 15 % shorter on every seed.
        if (pcSat == 8.0) assert(cutSum / seeds >= 0.30 && cutMin >= 0.15);
    }
    // The PC as a tail-only engine (as with arena_tail_engines): it plays no
    // game until the queue empties, so its pace is unknown at first and it
    // can only probe. A probe at its light load must commit.
    {
        const std::vector<SimEngine> engines = generation13(8.0, true);
        const std::vector<double> cost = tailCosts(G, 1);
        const TailRun off = runTail(engines, cost, false, false);
        const TailRun on = runTail(engines, cost, true, true);
        assert(off.emptied == on.emptied);
        std::printf("    pc tail-only, sat 8, seed 1: tail %6.0f s -> %6.0f s (%5.1f%% shorter), probes committed %d, "
                    "abandoned %d\n",
                    off.tail, on.tail, 100 * (1 - on.tail / off.tail), on.commits, on.abandons);
        assert(on.commits >= 1);
        assert(on.phase <= off.phase);
    }
}

int main() {
    test_handout_order_and_concurrency();
    test_requeue_and_retire();
    test_readmit();
    test_forced_assignment();
    test_handout_rule();
    test_rule_never_stalls();
    test_dynamic_workers();
    test_takeover_needs_empty_queue_and_flag();
    test_takeover_margin();
    test_takeover_picks_largest_remaining();
    test_takeover_needs_two_reports();
    test_takeover_once();
    test_one_at_a_time();
    test_probe_commit();
    test_probe_abandon_keeps_eligible();
    test_holder_finishes_during_probe();
    test_unacked_copy_blocks_take();
    test_requeue_after_taker_fails();
    test_takeover_counts_and_emptied_at();
    test_probe_abandons_when_holder_changed();
    test_no_reprobe_after_abandon();
    test_defers_to_faster_idle_engine();
    test_no_deferral_when_faster_engine_busy();
    test_simulation();
    test_tail_takeover_simulation();
    std::printf("test_game_queue: OK\n");
    return 0;
}

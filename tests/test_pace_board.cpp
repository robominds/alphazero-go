// PaceBoard (azgo/pace_board.hpp): an engine's pace is the median interval
// rate of its copies, across phases, and counts only copies that have
// reported twice since the engine's latest start; pending() flags takeover
// and probe copies that have not yet.
//
// Mark Castelluccio, with assistance from Claude (Anthropic).
#include <cassert>
#include <cmath>
#include <cstdio>
#include "azgo/pace_board.hpp"

using namespace azgo;

static bool near(double a, double b) { return std::fabs(a - b) < 1e-9; }

// Two reports giving interval rate `r` seconds per evaluation.
static void rate(PaceBoard& b, const std::string& e, int phase, int i, double r) {
    b.report(e, phase, i, 100, 10.0);
    b.report(e, phase, i, 200, 10.0 + 100 * r);
}

static void test_pace_median() {
    PaceBoard b;
    for (int i = 0; i < 3; ++i) b.started("e", 1, i, false);
    rate(b, "e", 1, 0, 1.0);
    rate(b, "e", 1, 1, 2.0);
    rate(b, "e", 1, 2, 9.0);
    assert(near(b.pace("e"), 2.0));
    b.ended("e", 1, 2);
    assert(near(b.pace("e"), 1.5));  // median of 1 and 2
    assert(b.pace("other") == -1);
}

static void test_pace_unknown_after_start() {
    PaceBoard b;
    b.started("e", 1, 0, false);
    rate(b, "e", 1, 0, 2.0);
    assert(near(b.pace("e"), 2.0));
    b.started("e", 1, 1, false);
    assert(b.pace("e") == -1);       // copy 0's reports predate the start
    b.report("e", 1, 0, 300, 40.0);  // one report since: still unknown
    assert(b.pace("e") == -1);
    b.report("e", 1, 0, 400, 50.0);  // 0.1 s per evaluation
    assert(near(b.pace("e"), 0.1));
    // Late reports for unknown copies are ignored; so is ending one.
    b.report("e", 1, 9, 1, 1.0);
    b.ended("e", 1, 9);
    assert(near(b.pace("e"), 0.1));
}

static void test_pending() {
    PaceBoard b;
    b.started("e", 1, 0, false);
    assert(!b.pending("e"));
    b.started("e", 1, 1, true);
    assert(b.pending("e"));
    b.report("e", 1, 1, 100, 5.0);
    assert(b.pending("e"));
    b.report("e", 1, 1, 200, 10.0);
    assert(!b.pending("e"));
    b.started("e", 1, 2, true);
    assert(b.pending("e"));
    b.ended("e", 1, 2);
    assert(!b.pending("e"));
    assert(!b.pending("other"));
}

static void test_pace_two_phases() {
    PaceBoard b;
    b.started("pc/cuda16", 1, 0, false);
    b.started("pc/cuda16", 2, 0, false);
    rate(b, "pc/cuda16", 1, 0, 1.0);
    rate(b, "pc/cuda16", 2, 0, 3.0);
    assert(near(b.pace("pc/cuda16"), 2.0));  // both phases count
    b.started("pc/cuda16", 2, 5, true);
    assert(b.pending("pc/cuda16"));
    b.ended("pc/cuda16", 2, 5);
    assert(!b.pending("pc/cuda16"));
}

static void test_replace_on_restart() {
    PaceBoard b;
    b.started("e", 1, 0, true);
    b.report("e", 1, 0, 100, 5.0);
    b.started("e", 1, 0, true);  // a replay after a drop replaces it
    assert(b.pending("e"));
    assert(b.pace("e") == -1);
}

// claim: the choice sees the engine's pace, its game starts as a pending
// takeover copy, and while it is pending no phase's claim chooses at all;
// a choice of none starts nothing.
static void test_claim() {
    PaceBoard b;
    b.started("pc", 1, 0, false);
    rate(b, "pc", 1, 0, 2.0);
    double seen = 0;
    int calls = 0;
    assert(b.claim("pc", 1, [&](double pace) { ++calls; seen = pace; return 7; }) == 7);
    assert(calls == 1 && near(seen, 2.0) && b.pending("pc"));
    // The other phase (and this one) may not start another meanwhile.
    assert(b.claim("pc", 2, [&](double) { ++calls; return 3; }) == -1);
    assert(b.claim("pc", 1, [&](double) { ++calls; return 4; }) == -1);
    assert(calls == 1);
    // Once the takeover copy has reported twice, the next claim chooses.
    rate(b, "pc", 1, 7, 0.5);
    assert(!b.pending("pc"));
    assert(b.claim("pc", 2, [&](double) { ++calls; return -1; }) == -1);   // nothing to take
    assert(calls == 2 && !b.pending("pc"));
    assert(b.claim("pc", 2, [&](double) { ++calls; return 3; }) == 3 && b.pending("pc"));
    b.ended("pc", 2, 3);
    assert(!b.pending("pc"));
}

int main() {
    test_claim();
    test_pace_median();
    test_pace_unknown_after_start();
    test_pending();
    test_pace_two_phases();
    test_replace_on_restart();
    std::printf("test_pace_board: OK\n");
    return 0;
}

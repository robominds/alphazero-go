#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <map>
#include <mutex>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#include "azgo/arena.hpp"
#include "azgo/backend.hpp"
#include "azgo/evaluator.hpp"
#include "azgo/game.hpp"
#include "azgo/metal.hpp"
#include "azgo/parallel.hpp"
#include "azgo/rng.hpp"
#include "azgo/selfplay_slice.hpp"

using namespace azgo;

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
    c.games = 8;
    c.simulations = 8;
    c.mctsBatch = 4;
    c.temperatureMoves = 0;
    c.komi = 7.5f;
    return c;
}

static bool sameResult(const MatchResult& x, const MatchResult& y) {
    return x.games == y.games && x.scoreA == y.scoreA && x.winsA == y.winsA &&
           x.winsB == y.winsB && x.draws == y.draws && x.distinctGames == y.distinctGames;
}

// Every game is counted once and scoreA agrees with the win/draw counts.
static void checkBookkeeping(const MatchResult& r, int games) {
    assert(r.games == games);
    assert(r.winsA + r.winsB + r.draws == games);
    assert(r.scoreA == r.winsA + 0.5 * r.draws);
    double scoreB = r.winsB + 0.5 * r.draws;
    assert(r.scoreA + scoreB == games);
    assert(r.distinctGames >= 1 && r.distinctGames <= games);
}

static void test_gate() {
    assert(passesGate(11, 20, 0.55));
    assert(!passesGate(10.9, 20, 0.55));
    assert(passesGate(20, 20, 0.55));
    assert(!passesGate(0, 0, 0.55));
    // The trainer passes a float key: 0.55f is 0.5500000119, 0.85f is 0.8500000238.
    assert(passesGate(11, 20, 0.55f));
    assert(!passesGate(10.9, 20, 0.55f));
    assert(!passesGate(16.9, 20, 0.85f));
    assert(passesGate(17, 20, 0.85f));
}

// Review Focus 2: an exact tie scores half a point for each side.
static void test_match_score() {
    assert(matchScore(0.0f, true) == 0.5 && matchScore(0.0f, false) == 0.5);
    assert(matchScore(+1.0f, true) == 1.0 && matchScore(-1.0f, true) == 0.0);
    assert(matchScore(+1.0f, false) == 0.0 && matchScore(-1.0f, false) == 1.0);
}

static void test_deterministic_across_workers_and_runs() {
    Network a(tinyNet(), 11), b(tinyNet(), 22);
    ArenaConfig cfg = tinyArena();
    MatchResult one = playMatch(a, b, cfg, 42, 1, "naive");
    MatchResult three = playMatch(a, b, cfg, 42, 3, "naive");
    MatchResult again = playMatch(a, b, cfg, 42, 1, "naive");
    checkBookkeeping(one, 8);
    assert(sameResult(one, three));
    assert(sameResult(one, again));
}

// Random symmetry draws from each game's own Rng, so a match stays
// deterministic for its seed and independent of the worker count. An
// untrained network is not equivariant, so the draws change its games.
// A bot's uniform priors look the same under every transform; it gives
// nothing to average and draws nothing.
static void test_random_symmetry_matches() {
    Network a(tinyNet(), 11), b(tinyNet(), 22);
    ArenaConfig cfg = tinyArena();
    cfg.temperatureMoves = 2;
    const MatchResult plain = playMatch(a, b, cfg, 42, 1, "naive");
    cfg.randomSymmetry = true;
    const MatchResult one = playMatch(a, b, cfg, 42, 1, "naive");
    checkBookkeeping(one, 8);
    assert(sameResult(one, playMatch(a, b, cfg, 42, 3, "naive")));
    assert(sameResult(one, playMatch(a, b, cfg, 42, 1, "naive")));
    assert(!sameResult(one, plain));
    assert(sameResult(playMatch(ArenaPlayer::network(a), ArenaPlayer::bot(16), cfg, 5, 1, "naive"),
                      playMatch(ArenaPlayer::network(a), ArenaPlayer::bot(16), cfg, 5, 3, "naive")));
}

// Random symmetry for one side only (ArenaPlayer::randomSymmetry), so a
// network can be screened against itself with the search change on one side.
// A seat searches with it if either the config or its player asks.
static void test_one_sided_random_symmetry() {
    Network a(tinyNet(), 11), b(tinyNet(), 22);
    // Matches are deterministic, so these are fixed comparisons, not
    // statistical ones. 8 games give only a coarse summary, so the seed is one
    // whose summaries tell off, on and each one-sided match apart.
    ArenaConfig cfg = tinyArena();
    ArenaConfig cfgOn = cfg;
    cfgOn.randomSymmetry = true;
    const ArenaPlayer plainA = ArenaPlayer::network(a), symA = ArenaPlayer::network(a, 0, true);
    const ArenaPlayer plainB = ArenaPlayer::network(b), symB = ArenaPlayer::network(b, 0, true);
    assert(!plainA.randomSymmetry && symA.randomSymmetry);

    const MatchResult off = playMatch(plainA, plainB, cfg, 5, 1, "naive");
    const MatchResult on = playMatch(plainA, plainB, cfgOn, 5, 1, "naive");
    // Both players asking is the same as the config asking, and the config
    // still turns it on for a player that does not ask.
    assert(sameResult(on, playMatch(symA, symB, cfg, 5, 1, "naive")));
    assert(sameResult(on, playMatch(symA, plainB, cfgOn, 5, 1, "naive")));

    for (const MatchResult& oneSided : {playMatch(symA, plainB, cfg, 5, 1, "naive"),
                                        playMatch(plainA, symB, cfg, 5, 1, "naive")}) {
        checkBookkeeping(oneSided, 8);
        assert(!sameResult(oneSided, off));
        assert(!sameResult(oneSided, on));
    }
    // Deterministic for the seed and independent of the worker count.
    assert(sameResult(playMatch(symA, plainB, cfg, 5, 1, "naive"),
                      playMatch(symA, plainB, cfg, 5, 3, "naive")));
    assert(sameResult(playMatch(plainA, symB, cfg, 5, 1, "naive"),
                      playMatch(plainA, symB, cfg, 5, 3, "naive")));

    // The network against itself, symmetry on one side: the screening match.
    const MatchResult self = playMatch(symA, plainA, cfg, 5, 1, "naive");
    checkBookkeeping(self, 8);
    assert(sameResult(self, playMatch(symA, plainA, cfg, 5, 3, "naive")));
    assert(!sameResult(self, playMatch(plainA, plainA, cfg, 5, 1, "naive")));

    // Against a bot the flag reaches its own seat: a's flag alone equals the
    // config asking (a bot never searches with symmetry), from either side.
    const ArenaPlayer bot = ArenaPlayer::bot(16);
    assert(sameResult(playMatch(symA, bot, cfg, 5, 1, "naive"),
                      playMatch(plainA, bot, cfgOn, 5, 1, "naive")));
    assert(sameResult(playMatch(bot, symA, cfg, 5, 1, "naive"),
                      playMatch(bot, plainA, cfgOn, 5, 1, "naive")));
    // A bot ignores the flag: asking for it changes nothing.
    ArenaPlayer symBot = bot;
    symBot.randomSymmetry = true;
    assert(sameResult(playMatch(plainA, symBot, cfg, 5, 1, "naive"),
                      playMatch(plainA, bot, cfg, 5, 1, "naive")));
}

static ArenaPlayer withSearch(ArenaPlayer p, float cPuct, int mctsBatch) {
    p.cPuct = cPuct;
    p.mctsBatch = mctsBatch;
    return p;
}

// The search each seat runs, player by player. A match's results cannot
// tell which seat got which settings (swapping every setting between the
// seats only relabels the players), so the mapping is checked here, on the
// function the seats are built from.
static void test_arena_search_config() {
    Network a(tinyNet(), 11), b(tinyNet(), 22);
    ArenaConfig cfg = tinyArena();   // 8 simulations, c_puct 1.5, batch 4
    cfg.cPuct = 2.5f;

    // Nothing overridden: everything comes from the config, never noise.
    const MctsConfig plain = arenaSearchConfig(ArenaPlayer::network(a), cfg);
    assert(plain.simulations == 8 && plain.cPuct == 2.5f && plain.batchSize == 4);
    assert(!plain.randomSymmetry && !plain.addNoise);

    // Two players with different overrides, as A and B of one match: each
    // gets its own, and an unset field still comes from the config.
    ArenaPlayer playerA = withSearch(ArenaPlayer::network(a, 64, true), 3.0f, 0);
    ArenaPlayer playerB = withSearch(ArenaPlayer::network(b), 0, 1);
    const MctsConfig sa = arenaSearchConfig(playerA, cfg), sb = arenaSearchConfig(playerB, cfg);
    assert(sa.simulations == 64 && sa.cPuct == 3.0f && sa.batchSize == 4 && sa.randomSymmetry);
    assert(sb.simulations == 8 && sb.cPuct == 2.5f && sb.batchSize == 1 && !sb.randomSymmetry);
    assert(!sa.addNoise && !sb.addNoise);
    playerB.cPuct = 0.5f;
    playerB.mctsBatch = 16;
    assert(arenaSearchConfig(playerB, cfg).cPuct == 0.5f && arenaSearchConfig(playerB, cfg).batchSize == 16);
    assert(arenaSearchConfig(playerA, cfg).cPuct == 3.0f && arenaSearchConfig(playerA, cfg).batchSize == 4);

    // The config's random symmetry reaches every network player.
    ArenaConfig sym = cfg;
    sym.randomSymmetry = true;
    assert(arenaSearchConfig(ArenaPlayer::network(b), sym).randomSymmetry);

    // A bot: its own count, the overrides, and never random symmetry.
    ArenaPlayer bot = withSearch(ArenaPlayer::bot(16), 4.0f, 2);
    bot.randomSymmetry = true;
    const MctsConfig sbot = arenaSearchConfig(bot, sym);
    assert(sbot.simulations == 16 && sbot.cPuct == 4.0f && sbot.batchSize == 2);
    assert(!sbot.randomSymmetry && !sbot.addNoise);
    const MctsConfig plainBot = arenaSearchConfig(ArenaPlayer::bot(16), cfg);
    assert(plainBot.cPuct == 2.5f && plainBot.batchSize == 4);
}

// Per-player c_puct and MCTS batch size (ArenaPlayer::cPuct and ::mctsBatch,
// 0 = ArenaConfig's), so a network can play itself with one search setting
// changed on one side. As with the other one-sided tests, these are fixed
// comparisons of deterministic matches, on a seed (29) whose 8-game
// summaries tell the matches apart.
static void test_search_overrides() {
    Network a(tinyNet(), 11), b(tinyNet(), 22);
    ArenaConfig cfg = tinyArena();   // c_puct 1.5, batch 4
    const ArenaPlayer plainA = ArenaPlayer::network(a), plainB = ArenaPlayer::network(b);
    assert(plainA.cPuct == 0 && plainA.mctsBatch == 0);   // inherit by default
    const MatchResult base = playMatch(plainA, plainB, cfg, 29, 1, "naive");

    // Overrides equal to the config's values are the default match exactly.
    assert(sameResult(base, playMatch(withSearch(plainA, 1.5f, 4), withSearch(plainB, 1.5f, 4),
                                      cfg, 29, 1, "naive")));
    assert(sameResult(base, playMatch(withSearch(plainA, 1.5f, 0), withSearch(plainB, 0, 4),
                                      cfg, 29, 1, "naive")));

    // Both sides overriding is the same as the config changing.
    ArenaConfig wide = cfg;
    wide.cPuct = 4.0f;
    wide.mctsBatch = 1;
    const MatchResult both = playMatch(withSearch(plainA, 4.0f, 1), withSearch(plainB, 4.0f, 1),
                                       cfg, 29, 1, "naive");
    assert(sameResult(both, playMatch(plainA, plainB, wide, 29, 1, "naive")));
    assert(!sameResult(both, base));
    // The override replaces the config for its own side only: A at c_puct 4
    // under the 1.5 config equals the 4 config with B overridden back to 1.5.
    ArenaConfig cfg4 = cfg;
    cfg4.cPuct = 4.0f;
    assert(sameResult(playMatch(withSearch(plainA, 4.0f, 0), plainB, cfg, 29, 1, "naive"),
                      playMatch(plainA, withSearch(plainB, 1.5f, 0), cfg4, 29, 1, "naive")));

    // The network against itself with one setting changed on one side: the
    // tuning match. It differs from the unchanged self-play match, it is
    // deterministic, and it does not depend on the worker count.
    const MatchResult self = playMatch(plainA, plainA, cfg, 29, 1, "naive");
    for (const ArenaPlayer& changed : {withSearch(plainA, 4.0f, 0), withSearch(plainA, 0.5f, 0),
                                       withSearch(plainA, 0, 1)}) {
        const MatchResult oneSided = playMatch(changed, plainA, cfg, 29, 1, "naive");
        checkBookkeeping(oneSided, 8);
        assert(!sameResult(oneSided, self));
        assert(sameResult(oneSided, playMatch(changed, plainA, cfg, 29, 1, "naive")));
        assert(sameResult(oneSided, playMatch(changed, plainA, cfg, 29, 3, "naive")));
        const MatchResult flipped = playMatch(plainA, changed, cfg, 29, 1, "naive");
        assert(!sameResult(flipped, self));
        assert(sameResult(flipped, playMatch(plainA, changed, cfg, 29, 3, "naive")));
    }

    // A bot searches with c_puct and a batch too, so its overrides apply:
    // a bot at c_puct 4 next to a network pinned to 1.5 is the 4 config with
    // the network pinned to 1.5.
    const ArenaPlayer bot = ArenaPlayer::bot(16);
    assert(sameResult(playMatch(withSearch(plainA, 1.5f, 0), withSearch(bot, 4.0f, 0), cfg, 29, 1, "naive"),
                      playMatch(withSearch(plainA, 1.5f, 0), bot, cfg4, 29, 1, "naive")));
    ArenaConfig cfg1 = cfg;
    cfg1.mctsBatch = 1;
    assert(sameResult(playMatch(withSearch(plainA, 0, 4), withSearch(bot, 0, 1), cfg, 29, 1, "naive"),
                      playMatch(withSearch(plainA, 0, 4), bot, cfg1, 29, 1, "naive")));
    assert(sameResult(playMatch(plainA, withSearch(bot, 4.0f, 1), cfg, 29, 1, "naive"),
                      playMatch(plainA, withSearch(bot, 4.0f, 1), cfg, 29, 3, "naive")));
}

static void test_colors_balanced() {
    // With komi 100 on 5x5 (area score at most 25) White wins every game, so
    // A's score counts exactly the games in which A played White.
    Network a(tinyNet(), 11), b(tinyNet(), 22);
    ArenaConfig cfg = tinyArena();
    cfg.komi = 100.0f;
    MatchResult r = playMatch(a, b, cfg, 7, 2, "naive");
    checkBookkeeping(r, 8);
    assert(r.scoreA == 4.0 && r.winsA == 4 && r.winsB == 4 && r.draws == 0);
    cfg.komi = -100.0f;   // Black always wins: again 4 of 8 for A
    r = playMatch(a, b, cfg, 7, 2, "naive");
    assert(r.scoreA == 4.0 && r.winsA == 4 && r.winsB == 4);

    // A network against itself: the bookkeeping still adds up.
    cfg.komi = 7.5f;
    r = playMatch(a, a, cfg, 3, 2, "naive");
    checkBookkeeping(r, 8);
}

static void test_opening_temperature_diversifies() {
    Network a(tinyNet(), 11), b(tinyNet(), 22);
    ArenaConfig cfg = tinyArena();
    cfg.temperatureMoves = 4;
    MatchResult r = playMatch(a, b, cfg, 5, 2, "naive");
    checkBookkeeping(r, 8);
    assert(r.distinctGames > 1);
}

// A bot is a full arena player: deterministic for a seed, independent of the
// worker count, and playable from either side.
static void test_bot_matches() {
    Network a(tinyNet(), 11);
    ArenaConfig cfg = tinyArena();
    cfg.temperatureMoves = 2;
    const ArenaPlayer net = ArenaPlayer::network(a), bot = ArenaPlayer::bot(16);
    MatchResult one = playMatch(net, bot, cfg, 42, 1, "naive");
    MatchResult three = playMatch(net, bot, cfg, 42, 3, "naive");
    MatchResult again = playMatch(net, bot, cfg, 42, 1, "naive");
    checkBookkeeping(one, 8);
    assert(sameResult(one, three));
    assert(sameResult(one, again));
    checkBookkeeping(playMatch(bot, net, cfg, 42, 2, "naive"), 8);

    // With komi 100 White wins every game, so each side scores 4 of 8
    // whichever player is the bot.
    cfg.komi = 100.0f;
    MatchResult r = playMatch(bot, net, cfg, 7, 2, "naive");
    assert(r.scoreA == 4.0 && r.winsA == 4 && r.winsB == 4);
}

// The two-network signature is a thin wrapper: same result as two ArenaPlayers.
static void test_network_wrapper() {
    Network a(tinyNet(), 11), b(tinyNet(), 22);
    ArenaConfig cfg = tinyArena();
    assert(sameResult(playMatch(a, b, cfg, 9, 2, "naive"),
                      playMatch(ArenaPlayer::network(a), ArenaPlayer::network(b), cfg, 9, 2, "naive")));
}

// A network player's simulations override. 0 means ArenaConfig::simulations,
// so an explicit override equal to it must reproduce the default match
// exactly; that also proves the plumbing is byte-neutral for existing callers.
static void test_simulations_override() {
    Network a(tinyNet(), 11), b(tinyNet(), 22);
    ArenaConfig cfg = tinyArena();   // 8 simulations per move
    const MatchResult base = playMatch(a, b, cfg, 42, 1, "naive");
    assert(sameResult(base, playMatch(ArenaPlayer::network(a, 0), ArenaPlayer::network(b, 0),
                                      cfg, 42, 1, "naive")));
    assert(sameResult(base, playMatch(ArenaPlayer::network(a, 8), ArenaPlayer::network(b),
                                      cfg, 42, 1, "naive")));

    // The override replaces ArenaConfig::simulations for exactly its own side.
    ArenaConfig cfg64 = cfg;
    cfg64.simulations = 64;
    assert(sameResult(playMatch(ArenaPlayer::network(a, 64), ArenaPlayer::network(b, 64), cfg, 42, 1, "naive"),
                      playMatch(a, b, cfg64, 42, 1, "naive")));
    // A at 64, B at the config's 8, equals the config at 64 with B overridden to 8.
    assert(sameResult(playMatch(ArenaPlayer::network(a, 64), ArenaPlayer::network(b), cfg, 42, 1, "naive"),
                      playMatch(ArenaPlayer::network(a), ArenaPlayer::network(b, 8), cfg64, 42, 1, "naive")));

    // The override reaches the search: the same network at 1 simulation
    // against itself at 64 cannot repeat the 8-versus-8 games. The match is
    // deterministic for the seed, so this is a fixed comparison, not a
    // statistical one; an ignored override would give the symmetric result.
    const MatchResult sym = playMatch(a, a, cfg, 42, 1, "naive");
    const ArenaPlayer weak = ArenaPlayer::network(a, 1), strong = ArenaPlayer::network(a, 64);
    const MatchResult asym = playMatch(weak, strong, cfg, 42, 1, "naive");
    checkBookkeeping(asym, 8);
    assert(!sameResult(asym, sym));
    // Either side's override counts, and it is deterministic across workers.
    assert(sameResult(asym, playMatch(weak, strong, cfg, 42, 3, "naive")));
    assert(sameResult(asym, playMatch(weak, strong, cfg, 42, 1, "naive")));
    const MatchResult flipped = playMatch(strong, weak, cfg, 42, 1, "naive");
    checkBookkeeping(flipped, 8);
    assert(!sameResult(flipped, sym));
    // A bot keeps its own count whatever ArenaConfig says.
    assert(sameResult(playMatch(ArenaPlayer::network(a, 64), ArenaPlayer::bot(16), cfg, 5, 2, "naive"),
                      playMatch(ArenaPlayer::network(a, 64), ArenaPlayer::bot(16), cfg, 5, 1, "naive")));
}

static bool playersThrow(const ArenaPlayer& a, const ArenaPlayer& b) {
    try {
        playMatch(a, b, tinyArena(), 1, 1, "naive");
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

static void test_rejects_bad_players() {
    Network a(tinyNet(), 1);
    assert(playersThrow(ArenaPlayer::bot(8), ArenaPlayer::bot(8)));            // nobody has a network
    assert(playersThrow(ArenaPlayer::network(a), ArenaPlayer::bot(0)));        // a bot must search
    assert(playersThrow(ArenaPlayer::bot(-3), ArenaPlayer::network(a)));
    assert(playersThrow(ArenaPlayer::network(a, -1), ArenaPlayer::network(a)));   // override < 0
    assert(playersThrow(ArenaPlayer::network(a), ArenaPlayer::network(a, 100001)));
    assert(playersThrow(ArenaPlayer::network(a), ArenaPlayer::bot(100001)));
    // c_puct and batch overrides: 0 inherits, otherwise the train config's
    // ranges, c_puct in (0, 100] and mcts_batch in [1, 256].
    const ArenaPlayer net = ArenaPlayer::network(a);
    assert(!playersThrow(withSearch(net, 100.0f, 256), withSearch(ArenaPlayer::bot(8), 0.01f, 1)));
    assert(playersThrow(withSearch(net, -1.0f, 0), net));
    assert(playersThrow(net, withSearch(net, 100.5f, 0)));
    assert(playersThrow(withSearch(net, std::nanf(""), 0), net));
    assert(playersThrow(withSearch(net, 0, -1), net));
    assert(playersThrow(net, withSearch(net, 0, 257)));
    assert(playersThrow(net, withSearch(ArenaPlayer::bot(8), 0, 257)));
}

static void test_strongest_reference() {
    const std::map<int, double> ratings{{-1, 120.0}, {0, 0.0}, {5, 300.0}, {7, 300.0}};
    assert(strongestReference(ratings, {-1, 0, 5, 7}) == 7);   // tie: larger ID
    assert(strongestReference(ratings, {-1, 0}) == -1);       // a bot can be strongest
    assert(strongestReference(ratings, {0, 9}) == 0);          // 9 is unrated: skipped
    bool threw = false;
    try {
        strongestReference(ratings, {3, 4});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
}

// Expected scores for g, rated at R = ratings[g-1], against a reference rated r:
// E = 1 / (1 + 10^((r - R) / 400)). The comments give |E - 0.7|.
static void test_select_opponents() {
    using V = std::vector<int>;
    // Generation 1: g-1 is generation 0; the strongest reference is the bot.
    assert((selectOpponents(1, {{-1, 120.0}, {0, 0.0}}, {-1, 0}, 2) == V{0, -1}));

    // R = 800 (generation 9). Strongest: 6. Extras: 4 (E 0.882, 0.18),
    // then bot -1 (E 0.983, 0.28), then 0 (E 0.990, 0.29).
    const std::map<int, double> r{{-1, 100.0}, {0, 0.0}, {4, 450.0}, {6, 700.0}, {9, 800.0}};
    const V refs{-1, 0, 4, 6};
    assert((selectOpponents(10, r, refs, 0) == V{9, 6}));
    assert((selectOpponents(10, r, refs, 1) == V{9, 6, 4}));
    assert((selectOpponents(10, r, refs, 2) == V{9, 6, 4, -1}));
    assert((selectOpponents(10, r, refs, 5) == V{9, 6, 4, -1, 0}));

    // Gating appends the best network, once.
    assert((selectOpponents(10, r, refs, 1, 8) == V{9, 6, 4, 8}));
    assert((selectOpponents(10, r, refs, 1, 4) == V{9, 6, 4}));
    assert((selectOpponents(10, r, refs, 1, 9) == V{9, 6, 4}));

    // The saturated anchor: generation 0 is 900 below R. 4 (E 0.909, 0.21)
    // beats 0 (E 0.994, 0.29) for the one extra place.
    const std::map<int, double> far{{0, 0.0}, {4, 500.0}, {6, 950.0}, {9, 900.0}};
    assert((selectOpponents(10, far, {0, 4, 6}, 1) == V{9, 6, 4}));

    // Ties in |E - 0.7| go to the smaller ID: bots -2 and -1 are both rated 100.
    const std::map<int, double> tie{{-2, 100.0}, {-1, 100.0}, {0, 0.0}, {5, 400.0}, {6, 300.0}};
    assert((selectOpponents(7, tie, {-2, -1, 0, 5}, 1) == V{6, 5, -2}));
    assert((selectOpponents(7, tie, {-2, -1, 0, 5}, 2) == V{6, 5, -2, -1}));

    // Unrated references are never chosen; an unrated g-1 counts as R = 0, so
    // bot -1 at -150 (E 0.703) is the best extra.
    const std::map<int, double> u{{-1, -150.0}, {0, 0.0}, {4, 500.0}};
    assert((selectOpponents(12, u, {-1, 0, 3, 4}, 1) == V{11, 4, -1}));
    assert((selectOpponents(12, u, {-1, 0, 3, 4}, 3) == V{11, 4, -1, 0}));

    // g-1 can itself be the strongest reference: no duplicate.
    assert((selectOpponents(6, {{0, 0.0}, {5, 300.0}}, {0, 5}, 2) == V{5, 0}));

    bool threw = false;
    try {
        selectOpponents(0, r, refs, 2);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
}

static bool throwsInvalid(const Network& a, const Network& b, const ArenaConfig& cfg) {
    try {
        playMatch(a, b, cfg, 1, 1, "naive");
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

static void test_rejects_bad_setup() {
    NetConfig other = tinyNet();
    other.filters = 8;
    Network a(tinyNet(), 1), wide(other, 2);
    ArenaConfig cfg = tinyArena();
    assert(throwsInvalid(a, wide, cfg));
    cfg.games = 7;
    assert(throwsInvalid(a, a, cfg));
    cfg.games = 0;
    assert(throwsInvalid(a, a, cfg));
    // The config's own c_puct and batch size: the train config's ranges.
    cfg = tinyArena();
    cfg.cPuct = 0.0f;
    assert(throwsInvalid(a, a, cfg));
    cfg.cPuct = 101.0f;
    assert(throwsInvalid(a, a, cfg));
    cfg = tinyArena();
    cfg.mctsBatch = 0;
    assert(throwsInvalid(a, a, cfg));
    cfg.mctsBatch = 257;
    assert(throwsInvalid(a, a, cfg));
}

// The match as playMatch played it before WorkerEvaluators, written out
// independently: every worker owns, per network player, its own
// single-threaded backend and LocalEvaluator, and per bot a UniformEvaluator.
static MatchResult perWorkerMatch(const ArenaPlayer& a, const ArenaPlayer& b, const ArenaConfig& cfg,
                                  uint64_t seed, int workers, const std::string& backend) {
    const NetConfig shape = (a.net ? a.net : b.net)->config();
    const int n = shape.boardSize;
    struct Side {
        std::unique_ptr<Backend> backend;
        std::unique_ptr<Evaluator> evaluator;
        MctsConfig mcts;
    };
    auto makeSide = [&](const ArenaPlayer& p) {
        Side s;
        s.mcts = arenaSearchConfig(p, cfg);
        if (p.net) {
            s.backend = makeBackend(backend, 1);
            s.evaluator = std::make_unique<LocalEvaluator>(*p.net, *s.backend, s.mcts.batchSize);
        } else {
            s.evaluator = std::make_unique<UniformEvaluator>(n, shape.history, 0.0f, s.mcts.batchSize);
        }
        return s;
    };
    std::vector<Side> sideA, sideB;
    for (int w = 0; w < workers; ++w) {
        sideA.push_back(makeSide(a));
        sideB.push_back(makeSide(b));
    }
    std::vector<double> scores(cfg.games);
    std::vector<std::vector<int>> moves(cfg.games);
    parallelFor(cfg.games, workers, [&](int index, int w) {
        Rng rng(deriveSeed(seed, static_cast<uint64_t>(index)));
        const bool aIsBlack = index % 2 == 0;
        Game game(n, cfg.komi, cfg.maxMoves > 0 ? cfg.maxMoves : defaultMaxMoves(n));
        Mcts searchA(sideA[w].mcts, *sideA[w].evaluator), searchB(sideB[w].mcts, *sideB[w].evaluator);
        while (!game.isTerminal()) {
            Mcts& mover = (game.board().toMove() == Color::Black) == aIsBlack ? searchA : searchB;
            mover.search(game, rng);
            const float temperature = game.moveCount() < cfg.temperatureMoves ? 1.0f : 0.0f;
            const int action = mover.selectAction(temperature, rng);
            game.play(action);
            if (searchA.nodeCount() > 0) searchA.advance(action);
            if (searchB.nodeCount() > 0) searchB.advance(action);
        }
        scores[index] = matchScore(game.resultForBlack(), aIsBlack);
        moves[index] = game.moves();
    });
    MatchResult r;
    r.games = cfg.games;
    for (double s : scores) {
        r.scoreA += s;
        if (s == 1.0) ++r.winsA;
        else if (s == 0.0) ++r.winsB;
        else ++r.draws;
    }
    r.distinctGames = static_cast<int>(std::set<std::vector<int>>(moves.begin(), moves.end()).size());
    return r;
}

// playMatch now builds its evaluators through WorkerEvaluators. With the CPU
// backends that must be exactly the old per-worker evaluators: the same
// results for network against network (random symmetry, per-side batches)
// and against a bot. With metal in a build without Metal, it refuses.
static void test_worker_evaluators_match_per_worker_loop() {
    Network a(tinyNet(), 11), b(tinyNet(), 22);
    ArenaConfig cfg = tinyArena();
    cfg.temperatureMoves = 2;
    std::vector<std::string> backends = {"naive"};
    if (blasAvailable()) backends.push_back("blas");
    for (const std::string& be : backends) {
        for (int workers : {1, 3}) {
            ArenaPlayer pa = ArenaPlayer::network(a, 0, true), pb = ArenaPlayer::network(b);
            pb.mctsBatch = 2;
            assert(sameResult(playMatch(pa, pb, cfg, 7, workers, be),
                              perWorkerMatch(pa, pb, cfg, 7, workers, be)));
            const ArenaPlayer bot = ArenaPlayer::bot(12);
            assert(sameResult(playMatch(pa, bot, cfg, 8, workers, be),
                              perWorkerMatch(pa, bot, cfg, 8, workers, be)));
        }
    }
    if (!metalBuilt()) {
        bool threw = false;
        try {
            playMatch(a, b, cfg, 1, 1, "metal");
        } catch (const std::invalid_argument& e) {
            threw = std::string(e.what()).find("-DAZ_USE_METAL=ON") != std::string::npos;
        }
        assert(threw);
    }
    // inference_batch must hold each network side's batch.
    bool threw = false;
    try {
        ArenaPlayer pa = ArenaPlayer::network(a);
        pa.mctsBatch = 16;
        playMatch(pa, ArenaPlayer::network(b), cfg, 1, 1, "naive", 8);
    } catch (const std::invalid_argument& e) {
        threw = std::string(e.what()).find("inference batch") != std::string::npos;
    }
    assert(threw);
}


// The matches of a round as playMatches plays them: network against network,
// the same network in several matches (a), against a bot from either seat,
// one-sided random symmetry, a simulations override, a network with a
// different batch in another match (b), and a network against itself (c).
static std::vector<ArenaMatchSpec> roundSpecs(const Network& a, const Network& b, const Network& c) {
    ArenaPlayer smallB = ArenaPlayer::network(b);
    smallB.mctsBatch = 2;
    ArenaPlayer puctA = ArenaPlayer::network(a);
    puctA.cPuct = 3.0f;
    return {
        {ArenaPlayer::network(a), ArenaPlayer::network(b), 8, 101},
        {ArenaPlayer::network(a), ArenaPlayer::bot(12), 6, 102},
        {ArenaPlayer::network(a, 0, true), ArenaPlayer::network(c, 16), 4, 103},
        {puctA, smallB, 2, 104},
        {ArenaPlayer::network(c), ArenaPlayer::network(c, 0, true), 4, 105},
        {ArenaPlayer::bot(4), ArenaPlayer::network(b), 2, 106},
    };
}

// playMatches plays every game of every match at once, in one pool of
// workers, with one set of evaluators per network for all of them. Each
// match's result must be exactly what playing it alone gives, today's
// playMatch and the per-worker loop before WorkerEvaluators existed, for
// any worker count.
static void test_play_matches_equal_one_at_a_time() {
    Network a(tinyNet(), 11), b(tinyNet(), 22), c(tinyNet(), 33);
    ArenaConfig cfg = tinyArena();
    cfg.temperatureMoves = 2;
    const std::vector<ArenaMatchSpec> specs = roundSpecs(a, b, c);
    std::vector<std::string> backends = {"naive"};
    if (blasAvailable()) backends.push_back("blas");
    for (const std::string& be : backends) {
        std::vector<MatchResult> alone;
        for (const ArenaMatchSpec& m : specs) {
            ArenaConfig one = cfg;
            one.games = m.games;
            alone.push_back(playMatch(m.a, m.b, one, m.seed, 1, be));
            assert(sameResult(alone.back(), perWorkerMatch(m.a, m.b, one, m.seed, 2, be)));
            checkBookkeeping(alone.back(), m.games);
        }
        for (int workers : {1, 3, 8, 0}) {
            const std::vector<MatchResult> together = playMatches(specs, cfg, workers, be);
            assert(together.size() == specs.size());
            for (size_t i = 0; i < specs.size(); ++i) assert(sameResult(together[i], alone[i]));
        }
        // The test hook that plays them one after another gives the same.
        arena_probe::setOneMatchAtATime(true);
        const std::vector<MatchResult> sequential = playMatches(specs, cfg, 3, be);
        arena_probe::setOneMatchAtATime(false);
        for (size_t i = 0; i < specs.size(); ++i) assert(sameResult(sequential[i], alone[i]));
    }
    assert(playMatches({}, cfg, 3, "naive").empty());
}

// playMatches checks every match as playMatch does, before playing any.
static void test_play_matches_rejects_bad_matches() {
    Network a(tinyNet(), 11), b(tinyNet(), 22);
    NetConfig other = tinyNet();
    other.filters = 8;
    Network wide(other, 33);
    const ArenaConfig cfg = tinyArena();
    auto refuses = [&](const std::vector<ArenaMatchSpec>& specs, const std::string& expected) {
        try {
            playMatches(specs, cfg, 2, "naive");
        } catch (const std::invalid_argument& e) {
            return std::string(e.what()).find(expected) != std::string::npos;
        }
        return false;
    };
    const ArenaMatchSpec good{ArenaPlayer::network(a), ArenaPlayer::network(b), 2, 1};
    assert(refuses({good, {ArenaPlayer::network(a), ArenaPlayer::network(b), 3, 2}}, "games must be even"));
    assert(refuses({good, {ArenaPlayer::bot(4), ArenaPlayer::bot(4), 2, 2}}, "two bots"));
    assert(refuses({good, {ArenaPlayer::network(a), ArenaPlayer::bot(0), 2, 2}}, "at least 1 simulation"));
    // Every network of a round shares one shape (one workspace per worker).
    assert(refuses({good, {ArenaPlayer::network(wide), ArenaPlayer::bot(4), 2, 2}}, "different architectures"));
    ArenaPlayer big = ArenaPlayer::network(a);
    big.mctsBatch = 16;
    try {
        playMatches({good, {big, ArenaPlayer::bot(4), 2, 2}}, cfg, 2, "naive", 8);
        assert(false);
    } catch (const std::invalid_argument& e) {
        assert(std::string(e.what()).find("inference batch") != std::string::npos);
    }
}

// ---- arena games as ranges (distributed arena) ---------------------------------

static bool sameGames(const std::vector<ArenaGameResult>& x, const std::vector<ArenaGameResult>& y) {
    if (x.size() != y.size()) return false;
    for (size_t k = 0; k < x.size(); ++k)
        if (x[k].scoreA != y[k].scoreA || x[k].moves != y[k].moves) return false;
    return true;
}

static int waveGames(const std::vector<ArenaMatchSpec>& wave) {
    int total = 0;
    for (const ArenaMatchSpec& m : wave) total += m.games;
    return total;
}

// waveSlice numbers a wave's games match-major (match 0's games, then
// match 1's, ...) and turns wave indices [first, first + count) into one
// range per match it touches, in match order.
static void test_wave_slice() {
    Network a(tinyNet(), 11), b(tinyNet(), 22);
    const std::vector<ArenaMatchSpec> wave = {
        {ArenaPlayer::network(a), ArenaPlayer::network(b), 4, 101},
        {ArenaPlayer::network(a), ArenaPlayer::bot(12), 6, 102},
        {ArenaPlayer::network(b), ArenaPlayer::network(a), 2, 103},
    };
    const int offsets[] = {0, 4, 10, 12};
    for (int first = 0; first <= 12; ++first)
        for (int count = 0; first + count <= 12; ++count) {
            const std::vector<ArenaGameRange> ranges = waveSlice(wave, first, count);
            int covered = 0, expected = first;
            size_t lastMatch = 0;
            for (const ArenaGameRange& r : ranges) {
                // Which match: the one whose seed it carries.
                size_t i = 0;
                while (wave[i].seed != r.seed) ++i;
                assert(r.a.net == wave[i].a.net && r.b.net == wave[i].b.net &&
                       r.b.simulations == wave[i].b.simulations);
                assert(r.count >= 1 && r.first >= 0 && r.first + r.count <= wave[i].games);
                assert(offsets[i] + r.first == expected);   // contiguous, in wave order
                assert(covered == 0 || i > lastMatch);
                lastMatch = i;
                expected += r.count;
                covered += r.count;
            }
            assert(covered == count);
        }
    const std::vector<ArenaGameRange> middle = waveSlice(wave, 3, 8);
    assert(middle.size() == 3 && middle[0].first == 3 && middle[0].count == 1 && middle[1].first == 0 &&
           middle[1].count == 6 && middle[2].first == 0 && middle[2].count == 1);
    for (const std::pair<int, int>& bad : std::vector<std::pair<int, int>>{{-1, 2}, {0, -1}, {11, 2}}) {
        bool threw = false;
        try {
            waveSlice(wave, bad.first, bad.second);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        assert(threw);
    }
}

// A wave cut into slices, each played on its own by playArenaGames, gives
// game for game what the whole wave gives, and matchResult of each match's
// games is what playMatches reports: the arena's games depend only on
// their match and index, never on what else shares the pool.
static void test_arena_games_slices_equal_whole() {
    Network a(tinyNet(), 11), b(tinyNet(), 22), c(tinyNet(), 33);
    ArenaConfig cfg = tinyArena();
    cfg.temperatureMoves = 2;
    const std::vector<ArenaMatchSpec> wave = roundSpecs(a, b, c);
    const int total = waveGames(wave);
    std::vector<std::string> backends = {"naive"};
    if (blasAvailable()) backends.push_back("blas");
    for (const std::string& be : backends) {
        EngineRun one{be, 1, 256};
        const std::vector<ArenaGameResult> whole = playArenaGames(waveSlice(wave, 0, total), cfg, one);
        assert(static_cast<int>(whole.size()) == total);
        // matchResult per match equals playMatches.
        const std::vector<MatchResult> results = playMatches(wave, cfg, 3, be);
        int offset = 0;
        for (size_t i = 0; i < wave.size(); ++i) {
            const std::vector<ArenaGameResult> games(whole.begin() + offset,
                                                     whole.begin() + offset + wave[i].games);
            assert(sameResult(matchResult(games), results[i]));
            offset += wave[i].games;
        }
        // Any cut into two or three slices, any workers.
        for (int cut1 = 1; cut1 < total; cut1 += 3)
            for (int cut2 = cut1; cut2 <= total; cut2 += 5) {
                std::vector<ArenaGameResult> joined;
                const int bounds[] = {0, cut1, cut2, total};
                for (int k = 0; k < 3; ++k) {
                    EngineRun run{be, k == 1 ? 3 : 0, 256};
                    const std::vector<ArenaGameResult> part =
                        playArenaGames(waveSlice(wave, bounds[k], bounds[k + 1] - bounds[k]), cfg, run);
                    joined.insert(joined.end(), part.begin(), part.end());
                }
                assert(sameGames(joined, whole));
            }
    }
    assert(playArenaGames({}, cfg, EngineRun{"naive", 1, 256}).empty());
}

// The statistics count the plies played and the positions the networks
// evaluated; a set cancel flag stops the slice at its next evaluation.
static void test_arena_games_stats_and_cancel() {
    Network a(tinyNet(), 11), b(tinyNet(), 22);
    const ArenaConfig cfg = tinyArena();
    const std::vector<ArenaGameRange> ranges = {
        {ArenaPlayer::network(a), ArenaPlayer::network(b), 5, 1, 3},
        {ArenaPlayer::network(a), ArenaPlayer::bot(6), 6, 0, 2},
    };
    SliceStats stats;
    const std::vector<ArenaGameResult> games = playArenaGames(ranges, cfg, EngineRun{"naive", 2, 256}, &stats);
    long long plies = 0;
    for (const ArenaGameResult& g : games) plies += static_cast<long long>(g.moves.size());
    assert(games.size() == 5 && stats.positions == plies && stats.evaluations > 0 && stats.seconds >= 0);

    std::atomic<bool> cancel{true};
    EngineRun cancelled{"naive", 2, 256};
    cancelled.cancel = &cancel;
    bool threw = false;
    try {
        playArenaGames(ranges, cfg, cancelled);
    } catch (const SliceCancelled&) {
        threw = true;
    }
    assert(threw);
    // An unset flag changes nothing.
    cancel = false;
    assert(sameGames(playArenaGames(ranges, cfg, cancelled), games));
}

// A source that hands out the wave's indices in the order given and keeps
// each game's result; throwOn >= 0 makes done() throw for that index.
class ListSource : public ArenaGameSource {
public:
    ListSource(std::vector<int> order, size_t games, int throwOn = -1)
        : order_(std::move(order)), results_(games), throwOn_(throwOn) {}
    int next() override {
        if (stopped_) return -1;
        const size_t k = next_.fetch_add(1);
        return k < order_.size() ? order_[k] : -1;
    }
    void done(int index, ArenaGameResult result, long long evaluations) override {
        if (index == throwOn_) throw std::runtime_error("done failed");
        results_[static_cast<size_t>(index)] = std::move(result);
        evaluations_ += evaluations;
        ++finished_;
    }
    void stop() override { stopped_ = true; }
    std::vector<ArenaGameResult> results_;
    std::atomic<long long> evaluations_{0};
    std::atomic<int> finished_{0};
    std::atomic<bool> stopped_{false};
private:
    std::vector<int> order_;
    std::atomic<size_t> next_{0};
    int throwOn_;
};

// playArenaQueue plays wave index i as game j of the range it falls in, so
// whatever order a source hands the indices out in, and on any number of
// workers, each result is what playArenaGames gives that game.
static void test_arena_queue() {
    Network a(tinyNet(), 11), b(tinyNet(), 22);
    ArenaConfig cfg = tinyArena();
    cfg.temperatureMoves = 2;
    const std::vector<ArenaGameRange> wave = {
        {ArenaPlayer::network(a), ArenaPlayer::network(b), 5, 0, 4},
        {ArenaPlayer::network(a), ArenaPlayer::bot(6), 6, 0, 3},
    };
    const std::vector<ArenaGameResult> expected = playArenaGames(wave, cfg, EngineRun{"naive", 1, 256});
    const int total = static_cast<int>(expected.size());
    assert(total == 7);
    std::vector<int> reversed;
    for (int i = total - 1; i >= 0; --i) reversed.push_back(i);
    for (int workers : {1, 3}) {
        ListSource source(reversed, static_cast<size_t>(total));
        SliceStats stats;
        playArenaQueue(wave, cfg, EngineRun{"naive", workers, 256}, source, &stats);
        assert(sameGames(source.results_, expected));
        long long plies = 0;
        for (const ArenaGameResult& g : source.results_) plies += static_cast<long long>(g.moves.size());
        assert(source.finished_ == total && stats.positions == plies);
        assert(stats.evaluations > 0 && stats.evaluations == source.evaluations_ && stats.seconds >= 0);
    }
    // A subset of the indices: only those games are played.
    ListSource some({5, 1}, static_cast<size_t>(total));
    playArenaQueue(wave, cfg, EngineRun{"naive", 2, 256}, some);
    assert(some.finished_ == 2);
    assert(some.results_[5].moves == expected[5].moves && some.results_[1].moves == expected[1].moves);

    // A failing done() stops the source and is rethrown.
    ListSource failing(reversed, static_cast<size_t>(total), 3);
    bool threw = false;
    try {
        playArenaQueue(wave, cfg, EngineRun{"naive", 2, 256}, failing);
    } catch (const std::runtime_error& e) {
        threw = std::string(e.what()) == "done failed";
    }
    assert(threw && failing.stopped_);

    // A wave is checked before any game: a range must be a whole match.
    auto refuses = [&](const std::vector<ArenaGameRange>& w) {
        ListSource none({}, 0);
        try {
            playArenaQueue(w, cfg, EngineRun{"naive", 1, 256}, none);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    assert(refuses({{ArenaPlayer::network(a), ArenaPlayer::network(b), 1, 1, 2}}));
    assert(refuses({{ArenaPlayer::bot(4), ArenaPlayer::bot(4), 1, 0, 2}}));
    // An empty wave plays nothing.
    ListSource none({}, 0);
    playArenaQueue({}, cfg, EngineRun{"naive", 1, 256}, none);
}

// The arena twin of the self-play drop test: wave index 2 is dropped at its
// first progress report; the other games' results are playArenaGames's, and
// only they count.
class DropSource : public ArenaGameSource {
public:
    int next() override {
        const int k = next_.fetch_add(1);
        return k < 4 ? k : -1;
    }
    void done(int index, ArenaGameResult result, long long) override {
        std::lock_guard<std::mutex> lock(mutex_);
        assert(!results_.count(index));
        results_[index] = std::move(result);
    }
    const std::atomic<bool>* dropFlag(int index) override { return &flags_[index]; }
    void progress(int index, long long evaluations, double seconds) override {
        std::lock_guard<std::mutex> lock(mutex_);
        assert(seconds >= 0);
        reports_[index].push_back(evaluations);
        if (index == 2) flags_[2] = true;
    }
    void abandoned(int index) override {
        std::lock_guard<std::mutex> lock(mutex_);
        abandoned_.push_back(index);
    }
    void stop() override { stopped_ = true; }
    std::map<int, ArenaGameResult> results_;
    std::map<int, std::vector<long long>> reports_;
    std::vector<int> abandoned_;
    std::atomic<bool> stopped_{false};
private:
    std::atomic<int> next_{0};
    std::atomic<bool> flags_[4] = {};
    std::mutex mutex_;
};

static void test_arena_queue_drop_and_progress() {
    Network a(tinyNet(), 11), b(tinyNet(), 22);
    const ArenaConfig cfg = tinyArena();
    const std::vector<ArenaGameRange> wave = {{ArenaPlayer::network(a), ArenaPlayer::network(b), 5, 0, 4}};
    const std::vector<ArenaGameResult> expected = playArenaGames(wave, cfg, EngineRun{"naive", 1, 256});
    for (int workers : {1, 2}) {
        DropSource source;
        EngineRun run{"naive", workers, 256};
        run.progressEvery = 8;
        SliceStats stats;
        playArenaQueue(wave, cfg, run, source, &stats);
        assert(!source.stopped_);
        assert(source.results_.size() == 3 && !source.results_.count(2));
        long long plies = 0;
        for (int i : {0, 1, 3}) {
            assert(source.results_.at(i).moves == expected[static_cast<size_t>(i)].moves);
            plies += static_cast<long long>(source.results_.at(i).moves.size());
        }
        assert(source.abandoned_.size() == 1 && source.abandoned_[0] == 2);
        assert(stats.positions == plies);
        for (int i = 0; i < 4; ++i) {
            const std::vector<long long>& r = source.reports_.at(i);
            assert(!r.empty());
            long long lastMultiple = 0;
            for (long long e : r) {
                assert(e / 8 > lastMultiple);
                lastMultiple = e / 8;
            }
        }
        assert(source.reports_.at(2).size() == 1);
    }
}

// Ranges are checked as playMatch checks a match, before any game, except
// that a range may hold an odd number of games (colours alternate with the
// game's index in its match, not in the range).
static void test_arena_games_refusals() {
    Network a(tinyNet(), 11), b(tinyNet(), 22);
    const ArenaConfig cfg = tinyArena();
    auto refuses = [&](const ArenaGameRange& r, const std::string& expected) {
        try {
            playArenaGames({r}, cfg, EngineRun{"naive", 1, 256});
        } catch (const std::invalid_argument& e) {
            return std::string(e.what()).find(expected) != std::string::npos;
        }
        return false;
    };
    assert(refuses({ArenaPlayer::bot(4), ArenaPlayer::bot(4), 1, 0, 2}, "two bots"));
    assert(refuses({ArenaPlayer::network(a), ArenaPlayer::bot(0), 1, 0, 2}, "at least 1 simulation"));
    assert(refuses({ArenaPlayer::network(a), ArenaPlayer::network(b), 1, -1, 2}, "range"));
    assert(refuses({ArenaPlayer::network(a), ArenaPlayer::network(b), 1, 0, -1}, "range"));
    const std::vector<ArenaGameResult> odd =
        playArenaGames({{ArenaPlayer::network(a), ArenaPlayer::network(b), 1, 3, 1}}, cfg, EngineRun{"naive", 1, 256});
    assert(odd.size() == 1);
}

// The arena's worker count: an explicit one as given, never more than the
// games; 0 means a thread per core on the CPU and every game at once with
// metal (a worker waiting for the GPU costs nothing).
static void test_arena_workers() {
    assert(arenaWorkers(5, "naive", 80) == 5 && arenaWorkers(5, "metal", 80) == 5);
    assert(arenaWorkers(100, "blas", 80) == 80);
    assert(arenaWorkers(0, "naive", 80) == std::min(resolveWorkers(0), 80));
    assert(arenaWorkers(0, "metal", 80) == 80);
    assert(arenaWorkers(0, "metal", 1000) == kMaxArenaWorkers);
    assert(arenaWorkers(0, "metal", 2) == 2);
    // cuda, the other GPU backend, as metal.
    assert(arenaWorkers(0, "cuda", 80) == 80 && arenaWorkers(0, "cuda", 1000) == kMaxArenaWorkers);
    assert(arenaWorkers(5, "cuda", 80) == 5);
    assert(arenaWorkers(0, "cuda16", 80) == 80 && arenaWorkers(5, "cuda16", 80) == 5);   // and cuda16
}

int main() {
    test_arena_queue_drop_and_progress();
    test_gate();
    test_worker_evaluators_match_per_worker_loop();
    test_match_score();
    test_deterministic_across_workers_and_runs();
    test_random_symmetry_matches();
    test_one_sided_random_symmetry();
    test_arena_search_config();
    test_search_overrides();
    test_colors_balanced();
    test_opening_temperature_diversifies();
    test_rejects_bad_setup();
    test_bot_matches();
    test_network_wrapper();
    test_simulations_override();
    test_rejects_bad_players();
    test_strongest_reference();
    test_select_opponents();
    test_play_matches_equal_one_at_a_time();
    test_play_matches_rejects_bad_matches();
    test_arena_workers();
    test_wave_slice();
    test_arena_games_slices_equal_whole();
    test_arena_games_stats_and_cancel();
    test_arena_games_refusals();
    test_arena_queue();
    std::printf("test_arena: all tests passed\n");
    return 0;
}

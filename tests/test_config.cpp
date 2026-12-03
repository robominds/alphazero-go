#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
#include "azgo/config.hpp"
#include "azgo/parallel.hpp"

using namespace azgo;

static bool contains(const std::string& s, const std::string& part) {
    return s.find(part) != std::string::npos;
}

// Parses text as file "t.cfg" and returns the ConfigError message.
static std::string errorOf(const std::string& text) {
    try {
        parseConfigText(text, "t.cfg");
    } catch (const ConfigError& e) {
        return e.what();
    }
    assert(false && "expected ConfigError");
    return "";
}

static std::string overrideErrorOf(const std::string& setting) {
    Config cfg;
    try {
        applyOverride(cfg, setting);
    } catch (const ConfigError& e) {
        return e.what();
    }
    assert(false && "expected ConfigError");
    return "";
}

static std::string preset(const std::string& name) {
    return std::string(AZGO_SOURCE_DIR) + "/configs/" + name;
}

static void test_defaults() {
    Config c;
    assert(c.seed == 1 && c.generations == 100 && c.workers == 0 && c.backend == "naive");
    assert(c.boardSize == 9 && c.komi == 7.5f && c.maxMoves == 0);
    assert(c.history == 8 && c.blocks == 6 && c.filters == 64 && c.valueHidden == 64);
    assert(c.gamesPerGeneration == 100 && c.simulations == 200 && c.mctsBatch == 8);
    assert(c.cPuct == 1.5f && c.dirichletScale == 10.0f && c.noiseFraction == 0.25f);
    assert(c.temperatureMoves == 20);
    assert(c.bufferPositions == 200000 && c.trainSteps == 200 && c.batchSize == 256);
    assert(c.lrSchedule == "0:0.02" && c.momentum == 0.9f && c.weightDecay == 1e-4f);
    assert(c.arenaEvery == 1 && c.arenaGames == 20 && c.arenaOpponents == 2);
    assert((c.botSimulations == std::vector<int>{100}));
    assert(c.referenceNetworks.empty());
    assert(c.calibrationGames == 80 && c.promoteThreshold == 0.85f);
    assert(c.arenaSimulations == 100 && c.arenaTemperatureMoves == 4);
    assert(!c.gating && c.gatingThreshold == 0.55f && c.sgfPerGeneration == 2);

    // Empty text changes nothing.
    assert(configToString(parseConfigText("", "empty")) == configToString(c));

    NetConfig net = c.netConfig();
    assert(net.boardSize == 9 && net.history == 8 && net.blocks == 6);
    assert(net.filters == 64 && net.valueHidden == 64);
    assert(c.effectiveMaxMoves() == 2 * 9 * 9);
    c.maxMoves = 50;
    assert(c.effectiveMaxMoves() == 50);
    assert(c.effectiveWorkers() >= 1);
    c.workers = 3;
    assert(c.effectiveWorkers() == 3);
}

static void test_presets_load() {
    Config c5 = loadConfigFile(preset("5x5.cfg"));
    assert(c5.boardSize == 5 && c5.blocks == 3 && c5.filters == 32 && c5.valueHidden == 32);
    assert(c5.lrSchedule == "0:0.02,40:0.002" && c5.arenaTemperatureMoves == 2);

    Config c9 = loadConfigFile(preset("9x9.cfg"));
    assert(c9.boardSize == 9 && c9.blocks == 6 && c9.filters == 64 && c9.valueHidden == 64);
    assert(c9.lrSchedule == "0:0.02,90:0.002" && c9.simulations == 200);
    // The 9x9 recipe: twice the games and steps of the earlier preset,
    // AlphaGo Zero's opening temperature scaled to 81 points, resignation on.
    assert(c9.gamesPerGeneration == 200 && c9.trainSteps == 400);
    assert(c9.temperatureMoves == 7 && c9.resignation);

    Config c19 = loadConfigFile(preset("19x19.cfg"));
    assert(c19.boardSize == 19 && c19.blocks == 10 && c19.filters == 128);
    assert(c19.valueHidden == 256 && c19.simulations == 400 && c19.arenaGames == 10);

    // Every preset uses the same rating-aware arena settings: no bots (a
    // 100-simulation bot saturates early) and no reference networks, which
    // name files of a particular machine's runs.
    for (const Config& c : {c5, c9, c19}) {
        assert(c.arenaOpponents == 2);
        assert(c.botSimulations.empty() && c.referenceNetworks.empty());
        assert(c.calibrationGames == 80 && c.promoteThreshold == 0.85f);
    }
    // The commented-out reference_networks line is there to be filled in.
    for (const char* name : {"5x5.cfg", "9x9.cfg", "19x19.cfg"}) {
        std::ifstream in(preset(name));
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        assert(contains(text, "\nbot_simulations =\n") && contains(text, "\n# reference_networks =\n"));
    }
}

static void test_missing_file() {
    bool threw = false;
    try {
        loadConfigFile("no/such/file.cfg");
    } catch (const ConfigError& e) {
        threw = contains(e.what(), "no/such/file.cfg");
    }
    assert(threw);
}

static void test_round_trip() {
    std::vector<Config> configs = {Config{}, loadConfigFile(preset("5x5.cfg")),
                                   loadConfigFile(preset("9x9.cfg")),
                                   loadConfigFile(preset("19x19.cfg"))};
    // Unusual values too: large seed, negative komi, gating on.
    Config odd;
    odd.seed = 18446744073709551615ull;
    odd.komi = -0.5f;
    odd.gating = true;
    odd.weightDecay = 3e-5f;
    configs.push_back(odd);

    for (const Config& c : configs) {
        std::string text = configToString(c);
        Config back = parseConfigText(text, "roundtrip");
        assert(configToString(back) == text);
    }
    Config back = parseConfigText(configToString(odd), "roundtrip");
    assert(back.seed == odd.seed && back.komi == odd.komi && back.gating);
    assert(back.weightDecay == odd.weightDecay);   // bit-identical float
    assert(contains(configToString(odd), "gating = true\n"));
    assert(contains(configToString(Config{}), "board_size = 9\n"));
    // Floats print in their shortest exact form, not "0.899999976".
    assert(contains(configToString(Config{}), "momentum = 0.9\n"));
    assert(contains(configToString(Config{}), "weight_decay = 0.0001\n"));
}

static void test_overrides() {
    Config c;
    applyOverride(c, "simulations=50");
    assert(c.simulations == 50);
    applyOverride(c, " komi = 6.5 ");
    assert(c.komi == 6.5f);
    applyOverride(c, "gating=on");
    assert(c.gating);

    // Everything else is untouched.
    Config expected;
    expected.simulations = 50;
    expected.komi = 6.5f;
    expected.gating = true;
    assert(configToString(c) == configToString(expected));

    // Base config: text only changes the keys it mentions.
    Config base;
    base.filters = 16;
    Config merged = parseConfigText("blocks = 2\n", "t.cfg", base);
    assert(merged.filters == 16 && merged.blocks == 2);

    std::string msg = overrideErrorOf("simulations=0");
    assert(contains(msg, "--set: simulations: "));
    msg = overrideErrorOf("nonsense=1");
    assert(contains(msg, "--set: nonsense: unknown key"));
    msg = overrideErrorOf("simulations");
    assert(contains(msg, "--set: expected key = value"));
}

static void test_architecture_diff() {
    Config a, b;
    assert(architectureDiff(a, b).empty());
    b.filters = 32;
    b.history = 4;
    b.simulations = 50;        // tunable: not reported
    b.lrSchedule = "0:0.1";    // tunable: not reported
    std::vector<std::string> diff = architectureDiff(a, b);
    assert((diff == std::vector<std::string>{"history", "filters"}));   // table order
    b = a;
    b.boardSize = 5;
    b.valueHidden = 8;
    b.blocks = 0;
    diff = architectureDiff(a, b);
    assert((diff == std::vector<std::string>{"board_size", "blocks", "value_hidden"}));
}

static void test_arena_keys() {
    // A list, printed without spaces whatever the input spacing.
    Config c = parseConfigText("bot_simulations = 50, 200\n", "t.cfg");
    assert((c.botSimulations == std::vector<int>{50, 200}));
    assert(contains(configToString(c), "bot_simulations = 50,200\n"));
    assert(configToString(parseConfigText(configToString(c), "rt")) == configToString(c));

    // Empty means no bots, in a file and as an override, and round-trips.
    Config none = parseConfigText("bot_simulations =\n", "t.cfg");
    assert(none.botSimulations.empty());
    assert(configToString(parseConfigText(configToString(none), "rt")) == configToString(none));
    Config o;
    applyOverride(o, "bot_simulations=");
    assert(o.botSimulations.empty());
    applyOverride(o, "bot_simulations=100000");
    assert((o.botSimulations == std::vector<int>{100000}));

    c = parseConfigText("calibration_games = 2\npromote_threshold = 1\narena_opponents = 0\n", "t.cfg");
    assert(c.calibrationGames == 2 && c.promoteThreshold == 1.0f && c.arenaOpponents == 0);
    c = parseConfigText("calibration_games = 10000\npromote_threshold = 0.5\narena_opponents = 32\n", "t.cfg");
    assert(c.calibrationGames == 10000 && c.promoteThreshold == 0.5f && c.arenaOpponents == 32);

    std::string msg = errorOf("calibration_games = 7");
    assert(contains(msg, "t.cfg:1: calibration_games: ") && contains(msg, "even"));
    assert(contains(errorOf("calibration_games = 0"), "t.cfg:1: calibration_games: "));
    assert(contains(errorOf("calibration_games = 10002"), "t.cfg:1: calibration_games: "));
    assert(contains(errorOf("promote_threshold = 0.4"), "t.cfg:1: promote_threshold: "));
    assert(contains(errorOf("promote_threshold = 1.01"), "t.cfg:1: promote_threshold: "));
    assert(contains(errorOf("arena_opponents = 33"), "t.cfg:1: arena_opponents: "));
    assert(contains(errorOf("arena_opponents = -1"), "t.cfg:1: arena_opponents: "));
}

// Frozen checkpoints as fixed references: a comma-separated list of paths,
// printed without spaces, empty by default; it sits right after bot_simulations.
static void test_reference_networks_key() {
    Config c = parseConfigText("reference_networks = runs/a/gen_0200.azn , /abs/b.azn\n", "t.cfg");
    assert((c.referenceNetworks == std::vector<std::string>{"runs/a/gen_0200.azn", "/abs/b.azn"}));
    const std::string text = configToString(c);
    assert(contains(text, "bot_simulations = 100\nreference_networks = runs/a/gen_0200.azn,/abs/b.azn\n"));
    assert(configToString(parseConfigText(text, "rt")) == text);
    assert(parseConfigText(text, "rt").referenceNetworks == c.referenceNetworks);

    // Empty means none, in a file and as an override, and round-trips.
    assert(contains(configToString(Config{}), "reference_networks = \n"));
    Config none = parseConfigText("reference_networks =\n", "t.cfg");
    assert(none.referenceNetworks.empty());
    assert(configToString(parseConfigText(configToString(none), "rt")) == configToString(none));
    Config o;
    applyOverride(o, "reference_networks=x.azn");
    assert((o.referenceNetworks == std::vector<std::string>{"x.azn"}));
    applyOverride(o, "reference_networks=");
    assert(o.referenceNetworks.empty());

    // An empty item (a stray comma) and a repeated path are rejected, naming the entry.
    for (const char* bad : {"a.azn,", ",a.azn", "a.azn,,b.azn", "a.azn, a.azn"})
        assert(contains(errorOf(std::string("reference_networks = ") + bad), "t.cfg:1: reference_networks: "));
    assert(contains(errorOf("reference_networks = a.azn,"), "reference network 2"));
    assert(contains(errorOf("reference_networks = a.azn, a.azn"), "duplicate"));

    // Reference network j is player -(bots + j), so the list is locked on
    // resume like bot_simulations, and listed after it.
    Config a, b;
    b.referenceNetworks = {"x.azn"};
    assert((resumeLockedDiff(a, b) == std::vector<std::string>{"reference_networks"}));
    assert(architectureDiff(a, b).empty());
    b.botSimulations = {};
    b.blocks = 2;
    assert((resumeLockedDiff(a, b) ==
            std::vector<std::string>{"blocks", "bot_simulations", "reference_networks"}));
}

// Review Focus 2: hand-edited bot lists.
static void test_bot_simulations_rejects_bad_lists() {
    for (const char* bad : {"0", "-5", "100001", "1e3", "abc", "100,", ",100", "100,,200",
                            "100 200", "100,100"}) {
        std::string msg = errorOf(std::string("bot_simulations = ") + bad);
        assert(contains(msg, "t.cfg:1: bot_simulations: "));
    }
    assert(contains(errorOf("bot_simulations = 100,100"), "duplicate"));
    assert(contains(errorOf("bot_simulations = 50,0"), "bot 2"));
}

static void test_resume_locked_diff() {
    Config a, b;
    assert(resumeLockedDiff(a, b).empty());
    // Tunable arena keys are not locked.
    b.arenaOpponents = 5;
    b.calibrationGames = 20;
    b.promoteThreshold = 0.9f;
    assert(resumeLockedDiff(a, b).empty());
    // bot_simulations is locked but is not an architecture key.
    b.botSimulations = {50};
    assert((resumeLockedDiff(a, b) == std::vector<std::string>{"bot_simulations"}));
    assert(architectureDiff(a, b).empty());
    b.filters = 32;
    assert((resumeLockedDiff(a, b) == std::vector<std::string>{"filters", "bot_simulations"}));
    b = a;
    b.botSimulations = {};
    assert((resumeLockedDiff(a, b) == std::vector<std::string>{"bot_simulations"}));
}

static void test_ownership_keys() {
    Config c;
    assert(!c.ownership && c.ownershipWeight == 1.5f && !c.netConfig().ownership);
    // ownership sits with the network keys, ownership_weight with the training keys.
    assert(contains(configToString(c), "value_hidden = 64\nownership = false\n"));
    assert(contains(configToString(c), "weight_decay = 0.0001\nownership_weight = 1.5\n"));

    c = parseConfigText("ownership = on\nownership_weight = 0\n", "t.cfg");
    assert(c.ownership && c.ownershipWeight == 0.0f && c.netConfig().ownership);
    assert(contains(configToString(c), "ownership = true\n"));
    assert(contains(configToString(c), "ownership_weight = 0\n"));
    assert(configToString(parseConfigText(configToString(c), "rt")) == configToString(c));
    assert(parseConfigText("ownership_weight = 10", "t.cfg").ownershipWeight == 10.0f);
    assert(contains(errorOf("ownership = maybe"), "t.cfg:1: ownership: "));
    assert(contains(errorOf("ownership_weight = -0.5"), "t.cfg:1: ownership_weight: "));
    assert(contains(errorOf("ownership_weight = 10.5"), "t.cfg:1: ownership_weight: "));

    // The head changes the parameter set, so ownership is an architecture key
    // (and NetConfig tells the two shapes apart); its weight is tunable.
    Config a, b;
    b.ownership = true;
    assert((architectureDiff(a, b) == std::vector<std::string>{"ownership"}));
    assert((resumeLockedDiff(a, b) == std::vector<std::string>{"ownership"}));
    assert(a.netConfig() != b.netConfig());
    b = a;
    b.ownershipWeight = 3.0f;
    assert(architectureDiff(a, b).empty() && resumeLockedDiff(a, b).empty());

    // A config.cfg written before these keys existed leaves ownership off,
    // and the presets do not turn it on.
    assert(!parseConfigText("filters = 96\n", "old.cfg").ownership);
    for (const char* name : {"5x5.cfg", "9x9.cfg", "19x19.cfg"}) {
        const Config p = loadConfigFile(preset(name));
        assert(!p.ownership && p.ownershipWeight == 1.5f);
    }
}

static void test_random_symmetry_keys() {
    Config c;
    assert(!c.mctsRandomSymmetry && !c.arenaRandomSymmetry);
    // Each sits with the search settings it changes: self-play's after
    // temperature_moves, the arena's after arena_temperature_moves.
    assert(contains(configToString(c), "temperature_moves = 20\nmcts_random_symmetry = false\n"));
    assert(contains(configToString(c), "arena_temperature_moves = 4\narena_random_symmetry = false\n"));

    c = parseConfigText("mcts_random_symmetry = on\narena_random_symmetry = 1\n", "t.cfg");
    assert(c.mctsRandomSymmetry && c.arenaRandomSymmetry);
    assert(contains(configToString(c), "mcts_random_symmetry = true\n"));
    assert(contains(configToString(c), "arena_random_symmetry = true\n"));
    assert(configToString(parseConfigText(configToString(c), "rt")) == configToString(c));
    Config o;
    applyOverride(o, "arena_random_symmetry=true");
    assert(o.arenaRandomSymmetry && !o.mctsRandomSymmetry);
    assert(contains(errorOf("mcts_random_symmetry = maybe"), "t.cfg:1: mcts_random_symmetry: "));
    assert(contains(errorOf("arena_random_symmetry = 2"), "t.cfg:1: arena_random_symmetry: "));

    // They change how search reads the network, not its shape or the
    // players' IDs: both are tunable on resume.
    Config a;
    assert(architectureDiff(a, c).empty() && resumeLockedDiff(a, c).empty());

    // A config.cfg written before these keys existed leaves both off, and
    // the presets do not turn them on.
    const Config old = parseConfigText("filters = 96\n", "old.cfg");
    assert(!old.mctsRandomSymmetry && !old.arenaRandomSymmetry);
    for (const char* name : {"5x5.cfg", "9x9.cfg", "19x19.cfg"}) {
        const Config p = loadConfigFile(preset(name));
        assert(!p.mctsRandomSymmetry && !p.arenaRandomSymmetry);
    }
    // The 9x9 preset, the main target, names both keys in comments.
    std::ifstream in(preset("9x9.cfg"));
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    assert(contains(text, "\n# mcts_random_symmetry = false\n"));
    assert(contains(text, "\n# arena_random_symmetry = false\n"));
}

static std::string consistencyErrorOf(const Config& c) {
    try {
        checkConsistency(c);
    } catch (const ConfigError& e) {
        return e.what();
    }
    return "";
}

static void test_resignation_keys() {
    Config c;
    assert(!c.resignation && c.resignThresholdInitial == -0.9f && c.resignDisabledFraction == 0.1f);
    assert(c.resignFalsePositive == 0.05f && c.resignWindow == 500 && c.resignMinGames == 20);
    // With the self-play settings, after mcts_random_symmetry.
    assert(contains(configToString(c),
                    "mcts_random_symmetry = false\nresignation = false\nresign_threshold_initial = -0.9\n"
                    "resign_disabled_fraction = 0.1\nresign_false_positive = 0.05\n"
                    "resign_window = 500\nresign_min_games = 20\n"));

    c = parseConfigText("resignation = on\nresign_threshold_initial = -0.95\n"
                        "resign_disabled_fraction = 0.2\nresign_false_positive = 0.1\n"
                        "resign_window = 1000\nresign_min_games = 50\n", "t.cfg");
    assert(c.resignation && c.resignThresholdInitial == -0.95f && c.resignDisabledFraction == 0.2f);
    assert(c.resignFalsePositive == 0.1f && c.resignWindow == 1000 && c.resignMinGames == 50);
    assert(configToString(parseConfigText(configToString(c), "rt")) == configToString(c));
    Config o;
    applyOverride(o, "resignation=true");
    assert(o.resignation);

    // Bounds: v_resign in [-1, 0], fractions in [0, 1] and [0, 0.5].
    for (const char* ok : {"resign_threshold_initial = -1", "resign_threshold_initial = 0",
                           "resign_disabled_fraction = 0", "resign_disabled_fraction = 1",
                           "resign_false_positive = 0", "resign_false_positive = 0.5",
                           "resign_window = 1", "resign_min_games = 1"})
        parseConfigText(ok, "t.cfg");
    for (const char* bad : {"resignation = maybe", "resign_threshold_initial = 0.1",
                            "resign_threshold_initial = -1.5", "resign_disabled_fraction = 1.5",
                            "resign_disabled_fraction = -0.1", "resign_false_positive = 0.6",
                            "resign_window = 0", "resign_min_games = 0"}) {
        const std::string text = bad;
        const std::string key = text.substr(0, text.find(' '));
        assert(contains(errorOf(text), "t.cfg:1: " + key + ": "));
    }

    // All tunable: they change when games end, not the network or the players.
    Config a;
    assert(architectureDiff(a, c).empty() && resumeLockedDiff(a, c).empty());

    // Cross-key rules. A resigned game has no final position, so no
    // ownership targets; and a window smaller than resign_min_games could
    // never calibrate.
    Config both;
    both.ownership = true;
    assert(consistencyErrorOf(both).empty());
    both.resignation = true;
    const std::string msg = consistencyErrorOf(both);
    assert(contains(msg, "resignation") && contains(msg, "ownership"));
    assert(consistencyErrorOf(c).empty());
    Config small = c;
    small.resignWindow = 10;
    small.resignMinGames = 11;
    assert(contains(consistencyErrorOf(small), "resign_min_games"));
    small.resignMinGames = 10;
    assert(consistencyErrorOf(small).empty());
    // With no disabled games, false positives cannot be measured, and v_resign
    // would never be checked against how games really end.
    Config unmeasured = c;
    unmeasured.resignDisabledFraction = 0.0f;
    assert(contains(consistencyErrorOf(unmeasured), "resign_disabled_fraction"));
    unmeasured.resignation = false;
    assert(consistencyErrorOf(unmeasured).empty());   // only with resignation on

    // A config.cfg written before these keys existed leaves resignation off,
    // as do the 5x5 and 19x19 presets. The 9x9 preset turns it on and writes
    // the other keys out at their defaults.
    assert(!parseConfigText("filters = 96\n", "old.cfg").resignation);
    for (const char* name : {"5x5.cfg", "19x19.cfg"}) {
        const Config p = loadConfigFile(preset(name));
        assert(!p.resignation);
        assert(consistencyErrorOf(p).empty());
    }
    Config p9 = loadConfigFile(preset("9x9.cfg"));
    assert(p9.resignation && consistencyErrorOf(p9).empty());
    const Config defaults;
    assert(p9.resignThresholdInitial == defaults.resignThresholdInitial);
    assert(p9.resignDisabledFraction == defaults.resignDisabledFraction);
    assert(p9.resignFalsePositive == defaults.resignFalsePositive);
    assert(p9.resignWindow == defaults.resignWindow && p9.resignMinGames == defaults.resignMinGames);
    std::ifstream in(preset("9x9.cfg"));
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    for (const char* line : {"\nresignation = true\n", "\nresign_threshold_initial = -0.9\n",
                             "\nresign_disabled_fraction = 0.1\n", "\nresign_false_positive = 0.05\n",
                             "\nresign_window = 500\n", "\nresign_min_games = 20\n"})
        assert(contains(text, line));
    // The ownership head on top of the 9x9 preset is refused until
    // resignation is turned off, as the README's example does.
    p9.ownership = true;
    const std::string ownMsg = consistencyErrorOf(p9);
    assert(contains(ownMsg, "resignation") && contains(ownMsg, "ownership"));
    p9.resignation = false;
    assert(consistencyErrorOf(p9).empty());
}

static void test_errors_name_key_and_line() {
    std::string msg = errorOf("komi = 7.5\nfoo = 1\n");
    assert(contains(msg, "t.cfg:2") && contains(msg, "foo") && contains(msg, "unknown key"));

    msg = errorOf("board_size = 4");
    assert(contains(msg, "t.cfg:1: board_size: ") && contains(msg, "[5, 19]"));
    msg = errorOf("board_size = 20");
    assert(contains(msg, "t.cfg:1: board_size: "));

    msg = errorOf("\n\nsimulations = 12abc");
    assert(contains(msg, "t.cfg:3: simulations: ") && contains(msg, "12abc"));
    msg = errorOf("simulations =");
    assert(contains(msg, "t.cfg:1: simulations: "));
    msg = errorOf("komi = 1e999");
    assert(contains(msg, "t.cfg:1: komi: "));
    msg = errorOf("komi = nan");
    assert(contains(msg, "t.cfg:1: komi: "));
    msg = errorOf("seed = -1");
    assert(contains(msg, "t.cfg:1: seed: "));
    msg = errorOf("c_puct = 0");   // lower bound excluded
    assert(contains(msg, "t.cfg:1: c_puct: "));
    msg = errorOf("momentum = 1"); // upper bound excluded
    assert(contains(msg, "t.cfg:1: momentum: "));

    msg = errorOf("backend = gpu");
    assert(contains(msg, "t.cfg:1: backend: ") && contains(msg, "naive|blas"));
    msg = errorOf("lr_schedule = 5:0.1");   // first entry must be at generation 0
    assert(contains(msg, "t.cfg:1: lr_schedule: "));
    msg = errorOf("gating = maybe");
    assert(contains(msg, "t.cfg:1: gating: "));

    msg = errorOf("komi = 7.5\nsimulations 50\n");
    assert(contains(msg, "t.cfg:2: expected key = value"));
}

// Review Focus 5: hand-edited files.
static void test_hand_edited_files() {
    std::string text =
        "# my experiment\r\n"
        "\r\n"
        "board_size = 5   # small board\r\n"
        "   komi=6.5\r\n"
        "\t\r\n"
        "lr_schedule =  0:0.05,10:0.005  \r\n"
        "gating\t=\ton # tabs too\r\n";
    Config c = parseConfigText(text, "edited.cfg");
    assert(c.boardSize == 5);
    assert(c.komi == 6.5f);
    assert(c.lrSchedule == "0:0.05,10:0.005");
    assert(c.gating);

    // A key repeated in one file is an error that names the second line.
    std::string msg = errorOf("simulations = 10\r\nkomi = 7\r\nsimulations = 20\r\n");
    assert(contains(msg, "t.cfg:3: simulations: ") && contains(msg, "duplicate"));

    // Colors alternate in the arena, so an odd game count is rejected.
    msg = errorOf("arena_games = 7");
    assert(contains(msg, "t.cfg:1: arena_games: ") && contains(msg, "even"));
    assert(parseConfigText("arena_games = 8", "t.cfg").arenaGames == 8);
}

// validation_loss: a measurement, on unless turned off, tunable on resume.
static void test_validation_loss_key() {
    Config c;
    assert(c.validationLoss);
    // With the training settings, after ownership_weight.
    assert(contains(configToString(c), "ownership_weight = 1.5\nvalidation_loss = true\n"));
    c = parseConfigText("validation_loss = off\n", "t.cfg");
    assert(!c.validationLoss);
    assert(contains(configToString(c), "validation_loss = false\n"));
    assert(configToString(parseConfigText(configToString(c), "rt")) == configToString(c));
    Config o;
    applyOverride(o, "validation_loss=false");
    assert(!o.validationLoss);
    assert(contains(errorOf("validation_loss = sometimes"), "t.cfg:1: validation_loss: "));
    // It reads the network and changes nothing: tunable.
    Config a;
    assert(architectureDiff(a, c).empty() && resumeLockedDiff(a, c).empty());
    // A config.cfg written before the key existed, and every preset, measure it.
    assert(parseConfigText("filters = 96\n", "old.cfg").validationLoss);
    for (const char* name : {"5x5.cfg", "9x9.cfg", "19x19.cfg"}) assert(loadConfigFile(preset(name)).validationLoss);
}

// bn_calibrate: generation 0's batch norm calibration, on unless turned off.
// Only read when a run starts, so it is tunable (and changes nothing later).
static void test_bn_calibrate_key() {
    Config c;
    assert(c.bnCalibrate);
    // With the network keys, after ownership.
    assert(contains(configToString(c), "ownership = false\nbn_calibrate = true\n"));
    c = parseConfigText("bn_calibrate = off\n", "t.cfg");
    assert(!c.bnCalibrate);
    assert(contains(configToString(c), "bn_calibrate = false\n"));
    assert(configToString(parseConfigText(configToString(c), "rt")) == configToString(c));
    Config o;
    applyOverride(o, "bn_calibrate=false");
    assert(!o.bnCalibrate);
    assert(contains(errorOf("bn_calibrate = maybe"), "t.cfg:1: bn_calibrate: "));
    Config a;
    assert(architectureDiff(a, c).empty() && resumeLockedDiff(a, c).empty());
    // Every preset calibrates (by the default). A file without the key takes
    // the base's value: resume passes a base with false for a config.cfg
    // written before the key existed (Trainer::resume).
    for (const char* name : {"5x5.cfg", "9x9.cfg", "19x19.cfg"}) assert(loadConfigFile(preset(name)).bnCalibrate);
    Config before;
    before.bnCalibrate = false;
    assert(!parseConfigText("filters = 96\n", "old.cfg", before).bnCalibrate);
    assert(parseConfigText("bn_calibrate = true\n", "new.cfg", before).bnCalibrate);
}

// train_threads: threads of the training step; 0 = every core. The result
// does not depend on it, so it is tunable on resume.
static void test_train_threads_key() {
    Config c;
    assert(c.trainThreads == 0);
    assert(c.effectiveTrainThreads() >= 1);
    // With the run settings, after workers.
    assert(contains(configToString(c), "workers = 0\ntrain_threads = 0\nbackend = "));
    c = parseConfigText("train_threads = 7\n", "t.cfg");
    // More threads than the hardware has are capped at its count.
    const int cores = resolveWorkers(0);
    assert(c.trainThreads == 7 && c.effectiveTrainThreads() == std::min(7, cores));
    assert(configToString(parseConfigText(configToString(c), "rt")) == configToString(c));
    Config o;
    applyOverride(o, "train_threads=256");
    assert(o.trainThreads == 256 && o.effectiveTrainThreads() == std::min(256, cores));
    assert(Config{}.effectiveTrainThreads() == cores);
    assert(contains(errorOf("train_threads = -1"), "t.cfg:1: train_threads: "));
    assert(contains(errorOf("train_threads = 257"), "t.cfg:1: train_threads: "));
    assert(contains(errorOf("train_threads = two"), "t.cfg:1: train_threads: "));
    Config a;
    assert(architectureDiff(a, c).empty() && resumeLockedDiff(a, c).empty());
    // A config.cfg written before the key existed, and every preset, use every core.
    assert(parseConfigText("filters = 96\n", "old.cfg").trainThreads == 0);
    for (const char* name : {"5x5.cfg", "9x9.cfg", "19x19.cfg"}) assert(loadConfigFile(preset(name)).trainThreads == 0);
}

// backend = metal parses in every build (config files stay portable; a run
// checks availability when it starts). inference_batch caps a GPU pass, must
// hold the largest request (mcts_batch), and workers = 0 means twice the
// cores with metal, so more searches are in flight than one batch holds.
static void test_metal_backend_and_inference_batch() {
    Config c = parseConfigText("backend = metal\n", "t.cfg");
    assert(c.backend == "metal");
    assert(contains(configToString(c), "\nbackend = metal\n"));
    assert(configToString(parseConfigText(configToString(c), "rt")) == configToString(c));
    assert(contains(errorOf("backend = gpu"), "expected naive|blas|metal"));
    // cuda is an engine only (a remote's GPU): the run's own backend
    // (training, arena, validation) cannot be it.
    assert(contains(errorOf("backend = cuda"), "selfplay_engines"));
    assert(contains(errorOf("backend = cuda16"), "selfplay_engines"));   // the 16-bit engine likewise
    // So are the Core ML engines (the Neural Engine, Core ML's GPU path).
    assert(contains(errorOf("backend = ane"), "ane is an engine only") && contains(errorOf("backend = ane"), "selfplay_engines"));
    assert(contains(errorOf("backend = coreml_gpu"), "coreml_gpu is an engine only"));
    Config engines = parseConfigText("selfplay_engines = local/ane:30, mini1/ane:10, local/coreml_gpu:40\n"
                                     "arena_engines = local/ane:1\n", "t.cfg");
    assert(engines.selfplayEngines.size() == 3 && engines.arenaEngines[0].backend == "ane");
    Config d;
    assert(d.inferenceBatch == 256);
    // Printed after mcts_batch.
    assert(contains(configToString(d), "mcts_batch = 8\ninference_batch = 256\n"));
    Config o;
    applyOverride(o, "inference_batch=1024");
    assert(o.inferenceBatch == 1024);
    assert(configToString(parseConfigText(configToString(o), "rt")) == configToString(o));
    assert(contains(errorOf("inference_batch = 0"), "t.cfg:1: inference_batch: "));
    assert(contains(errorOf("inference_batch = 1025"), "t.cfg:1: inference_batch: "));
    // Tunable: results do not depend on it.
    assert(architectureDiff(d, o).empty() && resumeLockedDiff(d, o).empty());
    // Below the largest request: refused, naming both values.
    Config small;
    small.mctsBatch = 16;
    small.inferenceBatch = 8;
    bool threw = false;
    try {
        checkConsistency(small);
    } catch (const ConfigError& e) {
        threw = contains(e.what(), "inference_batch (8)") && contains(e.what(), "mcts_batch (16)");
    }
    assert(threw);
    small.inferenceBatch = 16;
    checkConsistency(small);
    // workers = 0: twice the cores with metal, the cores otherwise.
    const int cores = resolveWorkers(0);
    Config w;
    assert(w.effectiveWorkers() == cores);
    w.backend = "metal";
    assert(w.effectiveWorkers() == 2 * cores);
    w.workers = 5;
    assert(w.effectiveWorkers() == 5);
    // A config.cfg written before the key existed gets the default.
    assert(parseConfigText("filters = 96\n", "old.cfg").inferenceBatch == 256);
}


// Distributed self-play's keys: selfplay_engines (empty: today's single
// engine) after inference_batch, and selfplay_fallback (local | stop).
static void test_config_selfplay_keys() {
    Config d;
    assert(d.selfplayEngines.empty() && d.selfplayFallback == "local");
    // main's 50 keys, these two, arena_engines, selfplay_allocation, pipeline, arena_ladder,
    // arena_allocation, readmit_seconds, tail_takeover and arena_tail_engines.
    const std::string text = configToString(d);
    assert(std::count(text.begin(), text.end(), '\n') == 60);
    assert(contains(text, "\ninference_batch = 256\nselfplay_engines = \n"
                          "selfplay_fallback = local\n"));
    // A config.cfg written before the keys existed gets the defaults.
    const Config old = parseConfigText("filters = 96\n", "old.cfg");
    assert(old.selfplayEngines.empty() && old.selfplayFallback == "local");

    Config c = parseConfigText("games_per_generation = 100\n"
                               "selfplay_engines = local/metal:50 ,local/blas = 12, "
                               "mini1/metal:10\n"
                               "selfplay_fallback = stop\n",
                               "t.cfg");
    assert(c.selfplayEngines.size() == 3 && c.selfplayFallback == "stop");
    assert(c.selfplayEngines[1].machine == "local" && c.selfplayEngines[1].backend == "blas");
    assert(c.selfplayEngines[1].games == 12 && c.selfplayEngines[1].weight == 0);
    assert(contains(configToString(c),
                    "\nselfplay_engines = local/metal:50, local/blas=12, mini1/metal:10\n"));
    assert(configToString(parseConfigText(configToString(c), "rt")) == configToString(c));
    applyOverride(c, "selfplay_engines=");
    assert(c.selfplayEngines.empty());
    applyOverride(c, "selfplay_engines=local/naive:1,local/naive:1");
    assert(c.selfplayEngines.size() == 2);
    assert(contains(errorOf("selfplay_engines = local/gpu:1"), "t.cfg:1: selfplay_engines: "));
    assert(contains(errorOf("selfplay_fallback = remote"), "expected local|stop"));
    // Tunable: changing them on resume is allowed.
    Config e;
    e.selfplayEngines = c.selfplayEngines;
    e.selfplayFallback = "stop";
    assert(architectureDiff(d, e).empty() && resumeLockedDiff(d, e).empty());

    // Fixed counts may not exceed games_per_generation, and without a
    // weighted item they must add up to it.
    auto consistencyError = [](const std::string& engines, int games) {
        Config k;
        k.gamesPerGeneration = games;
        applyOverride(k, "selfplay_engines=" + engines);
        try {
            checkConsistency(k);
        } catch (const ConfigError& err) {
            return std::string(err.what());
        }
        return std::string();
    };
    assert(contains(consistencyError("local/metal:1, local/blas=12", 10), "selfplay_engines"));
    assert(contains(consistencyError("local/metal:1, local/blas=12", 10), "12"));
    assert(contains(consistencyError("local/blas=6, local/naive=3", 10), "exactly"));
    assert(consistencyError("local/blas=6, local/naive=4", 10).empty());
    assert(consistencyError("local/metal:1, local/blas=10", 10).empty());
    assert(consistencyError("local/metal:1, local/metal:1", 1).empty());
    assert(consistencyError("", 10).empty());
}

// Dynamic allocation: selfplay_allocation (static | dynamic), after
// selfplay_fallback. static, the default, is today's assignment; the key is
// tunable, so a running run can switch at a generation boundary.
static void test_config_selfplay_allocation() {
    Config d;
    assert(d.selfplayAllocation == "static");
    assert(contains(configToString(d), "\nselfplay_fallback = local\nselfplay_allocation = static\n"));
    // A config.cfg written before the key existed gets the default.
    assert(parseConfigText("filters = 96\n", "old.cfg").selfplayAllocation == "static");
    Config c = parseConfigText("selfplay_allocation = dynamic\n", "t.cfg");
    assert(c.selfplayAllocation == "dynamic");
    assert(contains(configToString(c), "\nselfplay_allocation = dynamic\n"));
    assert(configToString(parseConfigText(configToString(c), "rt")) == configToString(c));
    assert(contains(errorOf("selfplay_allocation = queue"), "expected static|dynamic"));
    applyOverride(c, "selfplay_allocation=static");
    assert(c.selfplayAllocation == "static");
    Config e;
    e.selfplayAllocation = "dynamic";
    assert(architectureDiff(d, e).empty() && resumeLockedDiff(d, e).empty());
}

// Streamed arena waves: arena_allocation (static | dynamic) and
// readmit_seconds (0 = off), after arena_ladder. Both are tunable on resume.
static void test_config_arena_allocation_readmit() {
    Config d;
    assert(d.arenaAllocation == "static" && d.readmitSeconds == 300);
    assert(contains(configToString(d), "\narena_allocation = static\nreadmit_seconds = 300\n"));
    // A config.cfg written before the keys existed gets the defaults.
    const Config old = parseConfigText("filters = 96\n", "old.cfg");
    assert(old.arenaAllocation == "static" && old.readmitSeconds == 300);
    Config c = parseConfigText("arena_allocation = dynamic\nreadmit_seconds = 0\n", "t.cfg");
    assert(c.arenaAllocation == "dynamic" && c.readmitSeconds == 0);
    applyOverride(c, "readmit_seconds=60.5");
    assert(c.readmitSeconds == 60.5);
    assert(contains(configToString(c), "\narena_allocation = dynamic\nreadmit_seconds = 60.5\n"));
    assert(configToString(parseConfigText(configToString(c), "rt")) == configToString(c));
    assert(contains(errorOf("arena_allocation = foo"), "expected static|dynamic"));
    assert(contains(errorOf("readmit_seconds = -1"), "readmit_seconds"));
    assert(contains(errorOf("readmit_seconds = 86401"), "readmit_seconds"));
    Config e;
    e.arenaAllocation = "dynamic";
    e.readmitSeconds = 0;
    assert(architectureDiff(d, e).empty() && resumeLockedDiff(d, e).empty());
}

// Pipelined generations: pipeline (off | on), after backend. off, the
// default, is the sequential loop; the key is tunable, so a running run
// can switch at a commit.
static void test_config_pipeline() {
    Config d;
    assert(!d.pipeline);
    assert(contains(configToString(d), "\nbackend = naive\npipeline = off\n"));
    // A config.cfg written before the key existed gets the default.
    assert(!parseConfigText("filters = 96\n", "old.cfg").pipeline);
    Config c = parseConfigText("pipeline = on\n", "t.cfg");
    assert(c.pipeline);
    assert(contains(configToString(c), "\npipeline = on\n"));
    assert(configToString(parseConfigText(configToString(c), "rt")) == configToString(c));
    assert(contains(errorOf("pipeline = true"), "expected off|on"));
    assert(contains(errorOf("pipeline = "), "pipeline"));
    applyOverride(c, "pipeline=off");
    assert(!c.pipeline);
    Config e;
    e.pipeline = true;
    assert(architectureDiff(d, e).empty() && resumeLockedDiff(d, e).empty());
}

// Distributed arena: arena_engines, the same list as selfplay_engines
// (empty: today's arena), after arena_random_symmetry. Arena waves differ
// in size, so it takes weights only.
static void test_config_arena_engines() {
    Config d;
    assert(d.arenaEngines.empty());
    assert(contains(configToString(d), "\narena_random_symmetry = false\narena_engines = \ngating = "));
    assert(parseConfigText("filters = 96\n", "old.cfg").arenaEngines.empty());

    Config c = parseConfigText("arena_engines = local/metal:133 ,mini1/metal : 24, pc/cuda:300\n", "t.cfg");
    assert(c.arenaEngines.size() == 3);
    assert(c.arenaEngines[2].machine == "pc" && c.arenaEngines[2].backend == "cuda");
    assert(c.arenaEngines[2].weight == 300 && c.arenaEngines[2].games == -1);
    assert(contains(configToString(c), "\narena_engines = local/metal:133, mini1/metal:24, pc/cuda:300\n"));
    assert(configToString(parseConfigText(configToString(c), "rt")) == configToString(c));
    checkConsistency(c);
    applyOverride(c, "arena_engines=");
    assert(c.arenaEngines.empty());
    assert(contains(errorOf("arena_engines = local/gpu:1"), "t.cfg:1: arena_engines: "));
    // Tunable: a resume may change it.
    Config e;
    applyOverride(e, "arena_engines=local/naive:1");
    assert(architectureDiff(d, e).empty() && resumeLockedDiff(d, e).empty());

    // A fixed count cannot mean the same share of a wave of 40, 80 or 160 games.
    Config k;
    applyOverride(k, "arena_engines=local/metal:1, local/blas=4");
    bool threw = false;
    try {
        checkConsistency(k);
    } catch (const ConfigError& err) {
        threw = contains(err.what(), "arena_engines") && contains(err.what(), "weights");
    }
    assert(threw);
}

// arena_ladder: on (today's round) or off (the gating match alone, AlphaGo
// Zero's evaluator), after gating_threshold; tunable on resume; off needs
// gating, or the arena would play nothing.
static void test_config_arena_ladder() {
    Config d;
    assert(d.arenaLadder);
    assert(contains(configToString(d), "\ngating_threshold = 0.55\narena_ladder = on\narena_allocation = static\n"
                                      "readmit_seconds = 300\ntail_takeover = false\narena_tail_engines = \nsgf_per_generation = "));
    // A config.cfg written before the key existed gets the default.
    assert(parseConfigText("filters = 96\n", "old.cfg").arenaLadder);
    Config c = parseConfigText("gating = true\narena_ladder = off\n", "t.cfg");
    assert(!c.arenaLadder);
    assert(contains(configToString(c), "\narena_ladder = off\n"));
    assert(configToString(parseConfigText(configToString(c), "rt")) == configToString(c));
    checkConsistency(c);
    assert(contains(errorOf("arena_ladder = false"), "t.cfg:1: arena_ladder: expected on|off"));
    applyOverride(c, "arena_ladder=on");
    assert(c.arenaLadder);
    // Tunable: a resume may change it.
    Config e;
    e.arenaLadder = false;
    assert(architectureDiff(d, e).empty() && resumeLockedDiff(d, e).empty());
    // Without gating there is no gating match to play.
    bool threw = false;
    try {
        checkConsistency(e);
    } catch (const ConfigError& err) {
        threw = contains(err.what(), "arena_ladder = off") && contains(err.what(), "gating = true") &&
                contains(err.what(), "arena_every = 0");
    }
    assert(threw);
}

// tail_takeover (false | true) and arena_tail_engines (an engine list),
// after readmit_seconds. Both are tunable on resume.
static void test_config_tail_takeover() {
    Config d;
    assert(!d.tailTakeover && d.arenaTailEngines.empty());
    assert(contains(configToString(d), "\nreadmit_seconds = 300\ntail_takeover = false\narena_tail_engines = \n"));
    const Config old = parseConfigText("filters = 96\n", "old.cfg");
    assert(!old.tailTakeover && old.arenaTailEngines.empty());
    Config c = parseConfigText("arena_engines = mini1/ane:1\narena_allocation = dynamic\ntail_takeover = true\n"
                               "arena_tail_engines = pc/cuda16:1, local/coreml_gpu:5\n", "t.cfg");
    assert(c.tailTakeover && c.arenaTailEngines.size() == 2);
    assert(c.arenaTailEngines[0].machine == "pc" && c.arenaTailEngines[0].backend == "cuda16");
    assert(contains(configToString(c), "\ntail_takeover = true\narena_tail_engines = pc/cuda16:1, local/coreml_gpu:5\n"));
    assert(configToString(parseConfigText(configToString(c), "rt")) == configToString(c));
    checkConsistency(c);
    applyOverride(c, "tail_takeover=false");
    applyOverride(c, "arena_tail_engines=");
    assert(!c.tailTakeover && c.arenaTailEngines.empty());
    assert(contains(errorOf("tail_takeover = yes"), "tail_takeover"));
    assert(contains(errorOf("arena_tail_engines = local/gpu:1"), "t.cfg:1: arena_tail_engines: "));
    Config e;
    applyOverride(e, "tail_takeover=true");
    applyOverride(e, "arena_tail_engines=local/naive:1");
    assert(architectureDiff(d, e).empty() && resumeLockedDiff(d, e).empty());

    // A tail engine already in arena_engines is refused, by name.
    Config k;
    applyOverride(k, "arena_allocation=dynamic");
    applyOverride(k, "arena_engines=local/metal:1, pc/cuda:2");
    applyOverride(k, "arena_tail_engines=local/coreml_gpu:1, pc/cuda:1");
    bool threw = false;
    try {
        checkConsistency(k);
    } catch (const ConfigError& err) {
        threw = contains(err.what(), "arena_tail_engines") && contains(err.what(), "pc/cuda") &&
                contains(err.what(), "arena_engines");
    }
    assert(threw);
    // A tail engine listed twice is refused, by name.
    applyOverride(k, "arena_tail_engines=local/coreml_gpu:1, pc/cuda16:1, local/coreml_gpu:2");
    threw = false;
    try {
        checkConsistency(k);
    } catch (const ConfigError& err) {
        threw = contains(err.what(), "arena_tail_engines") && contains(err.what(), "local/coreml_gpu") &&
                contains(err.what(), "twice");
    }
    assert(threw);
    applyOverride(k, "arena_tail_engines=local/coreml_gpu:1, pc/cuda16:1");
    checkConsistency(k);
    // Tail engines only exist in dynamic waves.
    Config s;
    applyOverride(s, "arena_engines=local/metal:1");
    applyOverride(s, "arena_tail_engines=pc/cuda:1");
    threw = false;
    try {
        checkConsistency(s);
    } catch (const ConfigError& err) {
        threw = contains(err.what(), "arena_tail_engines") && contains(err.what(), "arena_allocation = dynamic");
    }
    assert(threw);
    applyOverride(s, "arena_allocation=dynamic");
    checkConsistency(s);
    // ... which only arena_engines start: without them the tail engines
    // would sit unused, so they are refused.
    applyOverride(s, "arena_engines=");
    threw = false;
    try {
        checkConsistency(s);
    } catch (const ConfigError& err) {
        threw = contains(err.what(), "arena_tail_engines needs arena_engines");
    }
    assert(threw);
}

int main() {
    test_defaults();
    test_config_selfplay_keys();
    test_config_selfplay_allocation();
    test_config_arena_allocation_readmit();
    test_config_tail_takeover();
    test_config_pipeline();
    test_config_arena_engines();
    test_config_arena_ladder();
    test_metal_backend_and_inference_batch();
    test_presets_load();
    test_missing_file();
    test_round_trip();
    test_overrides();
    test_architecture_diff();
    test_arena_keys();
    test_bot_simulations_rejects_bad_lists();
    test_resume_locked_diff();
    test_reference_networks_key();
    test_ownership_keys();
    test_random_symmetry_keys();
    test_resignation_keys();
    test_validation_loss_key();
    test_train_threads_key();
    test_bn_calibrate_key();
    test_errors_name_key_and_line();
    test_hand_edited_files();
    std::printf("test_config: all tests passed\n");
    return 0;
}

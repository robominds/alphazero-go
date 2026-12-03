#include "azgo/game_queue.hpp"
#include <algorithm>
#include <stdexcept>
#include <string>

namespace azgo {

namespace {
constexpr int kQueued = -1, kFinished = -3;
}

GameQueue::GameQueue(int games, std::vector<int> concurrency) {
    if (games < 0) throw std::logic_error("GameQueue: negative game count");
    if (concurrency.empty()) throw std::logic_error("GameQueue: no engines");
    for (int c : concurrency) addEngine(c);
    owner_.assign(static_cast<size_t>(games), kQueued);
    player_.assign(static_cast<size_t>(games), -1);
    takenOver_.assign(static_cast<size_t>(games), 0);
    shadow_.assign(static_cast<size_t>(games), -1);
    for (int i = 0; i < games; ++i) pending_.insert(pending_.end(), i);
}

GameQueue::GameQueue(const std::vector<int>& engineOfGame, std::vector<int> concurrency)
    : GameQueue(0, std::move(concurrency)) {
    forcedMode_ = true;
    owner_.assign(engineOfGame.size(), kQueued);
    player_.assign(engineOfGame.size(), -1);
    takenOver_.assign(engineOfGame.size(), 0);
    shadow_.assign(engineOfGame.size(), -1);
    for (size_t i = 0; i < engineOfGame.size(); ++i) {
        const int e = engineOfGame[i];
        if (e < 0 || e >= engines())
            throw std::logic_error("GameQueue: game " + std::to_string(i) + " forced to engine " +
                                   std::to_string(e) + ", which does not exist");
        at(e).forced.push_back(static_cast<int>(i));
        ++forcedQueued_;
    }
}

GameQueue::Engine& GameQueue::at(int engine) {
    if (engine < 0 || engine >= engines())
        throw std::logic_error("GameQueue: no engine " + std::to_string(engine));
    return engines_[static_cast<size_t>(engine)];
}

const GameQueue::Engine& GameQueue::at(int engine) const {
    if (engine < 0 || engine >= engines())
        throw std::logic_error("GameQueue: no engine " + std::to_string(engine));
    return engines_[static_cast<size_t>(engine)];
}

int GameQueue::addEngine(int concurrency) {
    if (concurrency < 1) throw std::logic_error("GameQueue: an engine's concurrency must be at least 1");
    if (forcedMode_) throw std::logic_error("GameQueue: no engine can join a forced assignment");
    Engine e;
    e.concurrency = concurrency;
    engines_.push_back(e);
    return engines() - 1;
}

bool GameQueue::inTime(int engine, double now) const {
    const double mine = latency(engine);
    if (mine < 0) return true;   // nothing known yet: the start of a generation
    // The latest predicted end of a game in flight: the generation lasts at
    // least that long, whatever this engine does.
    double bound = now;
    for (int f = 0; f < engines(); ++f) {
        const double lf = latency(f);
        if (lf < 0) continue;
        for (const auto& [index, copy] : at(f).inFlight) bound = std::max(bound, copy.start + lf);
    }
    if (now + mine <= bound) return true;
    // The games the other engines can still start and finish by then: a
    // slot whose game is predicted to end early enough to play one more,
    // and a free slot.
    long long absorb = 0;
    for (int f = 0; f < engines(); ++f) {
        const Engine& other = at(f);
        const double lf = latency(f);
        if (f == engine || other.retired || lf < 0) continue;
        for (const auto& [index, copy] : other.inFlight)
            if (std::max(now, copy.start + lf) + lf <= bound) ++absorb;
        const int free = other.concurrency - occupied(other);
        if (free > 0 && now + lf <= bound) absorb += free;
    }
    return queued() > absorb;
}

int GameQueue::take(int engine, double now) {
    Engine& e = at(engine);
    if (done() || e.retired) return kNone;
    if (occupied(e) >= e.concurrency) return kWait;
    int index;
    if (forcedMode_) {
        if (e.forced.empty()) return kWait;
        index = e.forced.front();
        e.forced.pop_front();
        --forcedQueued_;
    } else {
        // The lowest queued index this engine may play: not one it shadows,
        // nor one whose dropped copy there is not yet acknowledged.
        auto it = pending_.begin();
        while (it != pending_.end() &&
               (shadow_[static_cast<size_t>(*it)] == engine || unacknowledged(engine, *it)))
            ++it;
        if (it == pending_.end()) return kWait;
        if (rule_ && !inTime(engine, now)) return kWait;
        index = *it;
        pending_.erase(it);
    }
    owner_[static_cast<size_t>(index)] = engine;
    e.inFlight[index].start = now;
    if (queued() == 0) emptiedAt_ = now;
    return index;
}

void GameQueue::finished(int engine, int index, double now) {
    Engine& e = at(engine);
    auto it = e.inFlight.find(index);
    if (it == e.inFlight.end())
        throw std::logic_error("GameQueue: engine " + std::to_string(engine) + " finished game " +
                               std::to_string(index) + ", which it does not hold");
    e.latencySum += std::max(0.0, now - it->second.start);
    ++e.latencyCount;
    ++e.finished;
    e.inFlight.erase(it);
    owner_[static_cast<size_t>(index)] = kFinished;
    player_[static_cast<size_t>(index)] = engine;
    ++finished_;
}

void GameQueue::finished(int engine, int index, double now, long long evaluations) {
    finished(engine, index, now);
    lengths_.push_back(evaluations);
    lengthSum_ += static_cast<double>(evaluations);
}

void GameQueue::requeue(int engine, int index) {
    Engine& e = at(engine);
    auto it = e.inFlight.find(index);
    if (it == e.inFlight.end())
        throw std::logic_error("GameQueue: engine " + std::to_string(engine) + " requeued game " +
                               std::to_string(index) + ", which it does not hold");
    e.inFlight.erase(it);
    owner_[static_cast<size_t>(index)] = kQueued;
    if (forcedMode_) {
        // Back to its own engine, in index order.
        e.forced.insert(std::lower_bound(e.forced.begin(), e.forced.end(), index), index);
        ++forcedQueued_;
    } else {
        pending_.insert(index);
    }
}

void GameQueue::retire(int engine) {
    if (forcedMode_)
        throw std::logic_error("GameQueue: an engine of a forced assignment cannot retire");
    at(engine).retired = true;
}

void GameQueue::readmit(int engine) {
    if (forcedMode_)
        throw std::logic_error("GameQueue: an engine of a forced assignment cannot be readmitted");
    Engine& e = at(engine);
    if (!e.retired) throw std::logic_error("GameQueue: only a retired engine can be readmitted");
    e.retired = false;
}

bool GameQueue::retired(int engine) const { return at(engine).retired; }

int GameQueue::inFlight(int engine) const { return occupied(at(engine)); }

std::vector<int> GameQueue::held(int engine) const {
    std::vector<int> out;
    for (const auto& [index, copy] : at(engine).inFlight) out.push_back(index);
    return out;
}

int GameQueue::finishedBy(int engine) const { return at(engine).finished; }

int GameQueue::playedBy(int index) const {
    if (index < 0 || index >= games()) throw std::logic_error("GameQueue: no game " + std::to_string(index));
    return player_[static_cast<size_t>(index)];
}

double GameQueue::latency(int engine) const {
    const Engine& e = at(engine);
    return e.latencyCount > 0 ? e.latencySum / e.latencyCount : -1.0;
}

// ---- tail takeover ----------------------------------------------------------

void GameQueue::progress(int engine, int index, long long evaluations, double seconds) {
    Engine& e = at(engine);
    Copy* copy = nullptr;
    if (auto it = e.inFlight.find(index); it != e.inFlight.end()) copy = &it->second;
    else if (auto sh = e.shadows.find(index); sh != e.shadows.end()) copy = &sh->second;
    if (!copy) return;   // not its copy (any more): a late report
    copy->evaluations = evaluations;
    copy->seconds = seconds;
    ++copy->reports;
}

double GameQueue::expectedLength(double w) const {
    double sum = 0;
    int count = 0;
    for (long long n : lengths_)
        if (static_cast<double>(n) > w) {
            sum += static_cast<double>(n);
            ++count;
        }
    return count >= kMinSample ? sum / count : 1.25 * w;
}

double GameQueue::timeLeft(const Copy& c) const {
    if (c.evaluations <= 0 || c.seconds <= 0) return -1;
    const double p = static_cast<double>(c.evaluations);
    return (expectedLength(p) - p) * (c.seconds / p);
}

double GameQueue::freshTime(double secondsPerEvaluation) const {
    return lengthSum_ / static_cast<double>(lengths_.size()) * secondsPerEvaluation;
}

bool GameQueue::defers(int engine, double secondsPerEvaluation, int index, int holder, double left,
                       double now) const {
    for (int f = 0; f < engines(); ++f) {
        const Engine& other = at(f);
        if (f == engine || f == holder || other.retired || occupied(other) >= other.concurrency) continue;
        if (other.pace < 0 || now - other.paceAt > kPaceFreshSeconds) continue;   // not known now
        if (unacknowledged(f, index) || !(freshTime(other.pace) * kTakeoverMargin < left)) continue;   // could not take it
        if (secondsPerEvaluation < 0 || other.pace * kTakeoverMargin < secondsPerEvaluation) return true;
    }
    return false;
}

GameQueue::Takeover GameQueue::takeOver(int engine, double secondsPerEvaluation, double now) {
    const Takeover none;
    Engine& e = at(engine);
    if (secondsPerEvaluation >= 0) {
        e.pace = secondsPerEvaluation;
        e.paceAt = now;
    } else if (e.pace >= 0 && now - e.paceAt <= kPaceFreshSeconds) {
        secondsPerEvaluation = e.pace;   // its last known pace, still fresh: no probe
    }
    if (!takeover_ || forcedMode_ || done() || e.retired || queued() > 0) return none;
    if (occupied(e) >= e.concurrency || lengths_.empty()) return none;
    // One at a time: each takeover or shadow here has reported enough.
    for (const auto& [index, copy] : e.inFlight)
        if (copy.takeover && copy.reports < kMinReports) return none;
    for (const auto& [index, copy] : e.shadows)
        if (copy.reports < kMinReports) return none;
    // The candidate with the largest time left on its holder (the lowest
    // index of equals).
    int best = -1, from = -1;
    double bestLeft = 0;
    for (int f = 0; f < engines(); ++f) {
        if (f == engine) continue;
        for (const auto& [index, copy] : at(f).inFlight) {
            const size_t i = static_cast<size_t>(index);
            if (takenOver_[i] || shadow_[i] >= 0 || copy.reports < kMinReports) continue;
            if (unacknowledged(engine, index)) continue;
            const double left = timeLeft(copy);
            if (left > bestLeft || (left == bestLeft && left > 0 && index < best)) {
                bestLeft = left;
                best = index;
                from = f;
            }
        }
    }
    if (best < 0) return none;
    if (secondsPerEvaluation < 0) {
        // Unknown pace: a probe, unless a known faster idle engine could take it.
        // The holder keeps the game.
        if (defers(engine, secondsPerEvaluation, best, from, bestLeft, now)) return none;
        Copy& shadow = e.shadows[best];
        shadow.start = now;
        shadow.takeover = true;
        shadow.holder = from;
        shadow_[static_cast<size_t>(best)] = engine;
        return {best, from, true, at(from).inFlight.at(best).evaluations, bestLeft, -1};
    }
    if (!(freshTime(secondsPerEvaluation) * kTakeoverMargin < bestLeft)) return none;
    if (defers(engine, secondsPerEvaluation, best, from, bestLeft, now)) return none;
    Engine& holder = at(from);
    const long long evaluations = holder.inFlight.at(best).evaluations;
    holder.inFlight.erase(best);
    ++holder.gaveUp;
    Copy& copy = e.inFlight[best];
    copy.start = now;
    copy.takeover = true;
    ++e.tookOver;
    owner_[static_cast<size_t>(best)] = engine;
    takenOver_[static_cast<size_t>(best)] = 1;
    return {best, from, false, evaluations, bestLeft, freshTime(secondsPerEvaluation)};
}

GameQueue::Takeover GameQueue::resolveProbe(int engine, int index, double secondsPerEvaluation, double now) {
    Engine& e = at(engine);
    if (secondsPerEvaluation >= 0) {
        e.pace = secondsPerEvaluation;
        e.paceAt = now;
    }
    auto it = e.shadows.find(index);
    if (it == e.shadows.end())
        throw std::logic_error("GameQueue: engine " + std::to_string(engine) + " resolved a probe of game " +
                               std::to_string(index) + ", which it does not shadow");
    Copy shadow = it->second;
    e.shadows.erase(it);
    shadow_[static_cast<size_t>(index)] = -1;
    const Takeover none;
    const int from = owner_[static_cast<size_t>(index)];
    if (secondsPerEvaluation < 0 || from < 0 || from != shadow.holder || lengths_.empty()) return none;
    Engine& holder = at(from);
    auto held = holder.inFlight.find(index);
    if (held == holder.inFlight.end() || held->second.reports < kMinReports) return none;
    const double left = timeLeft(held->second);
    if (left < 0 || !(freshTime(secondsPerEvaluation) * kTakeoverMargin < left)) return none;
    // Commit: the shadow becomes the game's copy.
    const long long evaluations = held->second.evaluations;
    holder.inFlight.erase(held);
    ++holder.gaveUp;
    shadow.holder = -1;
    e.inFlight[index] = shadow;
    ++e.tookOver;
    owner_[static_cast<size_t>(index)] = engine;
    takenOver_[static_cast<size_t>(index)] = 1;
    return {index, from, false, evaluations, left, freshTime(secondsPerEvaluation)};
}

void GameQueue::dropShadow(int engine, int index) {
    if (at(engine).shadows.erase(index) > 0) shadow_[static_cast<size_t>(index)] = -1;
}

int GameQueue::shadowOf(int index) const {
    if (index < 0 || index >= games()) throw std::logic_error("GameQueue: no game " + std::to_string(index));
    return shadow_[static_cast<size_t>(index)];
}

std::vector<int> GameQueue::shadows(int engine) const {
    std::vector<int> out;
    for (const auto& [index, copy] : at(engine).shadows) out.push_back(index);
    return out;
}

void GameQueue::dropCopy(int engine, int index) {
    at(engine);   // verifies the engine
    unacked_.insert({engine, index});
}

void GameQueue::acknowledged(int engine, int index) { unacked_.erase({engine, index}); }

bool GameQueue::unacknowledged(int engine, int index) const { return unacked_.count({engine, index}) > 0; }

int GameQueue::takenOverBy(int engine) const { return at(engine).tookOver; }

int GameQueue::givenUpBy(int engine) const { return at(engine).gaveUp; }

} // namespace azgo

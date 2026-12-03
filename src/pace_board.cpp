// PaceBoard (azgo/pace_board.hpp).
//
// Mark Castelluccio, with assistance from Claude (Anthropic).
#include "azgo/pace_board.hpp"
#include <algorithm>
#include <vector>

namespace azgo {

void PaceBoard::started(const std::string& engine, int phase, int index, bool takeover) {
    std::lock_guard<std::mutex> lock(mutex_);
    startedLocked(engine, phase, index, takeover);
}

void PaceBoard::startedLocked(const std::string& engine, int phase, int index, bool takeover) {
    Engine& e = engines_[engine];
    ++e.epoch;
    Copy c;
    c.takeover = takeover;
    e.copies[{phase, index}] = c;
}

void PaceBoard::report(const std::string& engine, int phase, int index, long long evaluations,
                       double seconds) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto eit = engines_.find(engine);
    if (eit == engines_.end()) return;
    auto cit = eit->second.copies.find({phase, index});
    if (cit == eit->second.copies.end()) return;
    Copy& c = cit->second;
    c.evals2 = c.evals1; c.secs2 = c.secs1; c.epoch2 = c.epoch1;
    c.evals1 = evaluations; c.secs1 = seconds; c.epoch1 = eit->second.epoch;
    ++c.reports;
}

void PaceBoard::ended(const std::string& engine, int phase, int index) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto eit = engines_.find(engine);
    if (eit == engines_.end()) return;
    eit->second.copies.erase({phase, index});
}

double PaceBoard::pace(const std::string& engine) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return paceLocked(engine);
}

double PaceBoard::paceLocked(const std::string& engine) const {
    auto eit = engines_.find(engine);
    if (eit == engines_.end()) return -1;
    std::vector<double> rates;
    for (const auto& kv : eit->second.copies) {
        const Copy& c = kv.second;
        if (c.reports < 2 || c.epoch2 != eit->second.epoch || c.epoch1 != eit->second.epoch) continue;
        if (c.evals1 <= c.evals2) continue;
        rates.push_back((c.secs1 - c.secs2) / static_cast<double>(c.evals1 - c.evals2));
    }
    if (rates.empty()) return -1;
    std::sort(rates.begin(), rates.end());
    size_t n = rates.size();
    return n % 2 ? rates[n / 2] : (rates[n / 2 - 1] + rates[n / 2]) / 2;
}

bool PaceBoard::pending(const std::string& engine) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return pendingLocked(engine);
}

bool PaceBoard::pendingLocked(const std::string& engine) const {
    auto eit = engines_.find(engine);
    if (eit == engines_.end()) return false;
    for (const auto& kv : eit->second.copies)
        if (kv.second.takeover && kv.second.reports < 2) return true;
    return false;
}

int PaceBoard::claim(const std::string& engine, int phase, const std::function<int(double)>& take) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (pendingLocked(engine)) return -1;
    const int index = take(paceLocked(engine));
    if (index < 0) return -1;
    startedLocked(engine, phase, index, true);
    return index;
}

}  // namespace azgo

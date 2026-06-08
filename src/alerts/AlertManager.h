#pragma once

#include <string>
#include <chrono>
#include <functional>
#include <fstream>

#include "antispoofing/AntiSpoofing.h"
#include "decision/AccessDecision.h"

namespace fac {

class AlertManager {
public:
    enum class AlertType { None, Denied, Spoof, Tailgating };

    struct Config {
        float deniedThresholdSec{3.0f};
        float spoofThresholdSec{1.5f};
        float tailgatingThresholdSec{2.0f};
        float cooldownSec{30.0f};
        std::string alertLogPath{"alerts.log"};
    };

    explicit AlertManager(Config cfg, std::function<void(AlertType, const std::string&)> onAlert);

    ~AlertManager();

    void update(const std::vector<AccessResult>& results,
        const std::vector<AntiSpoofing::Result>& spoofs, bool multiPerson, float dtSec);

    void reset();

    [[nodiscard]] float deniedTimer() const { return deniedTimer_; }
    [[nodiscard]] float spoofTimer() const { return spoofTimer_; }

private:
    Config cfg_;
    std::function<void(AlertType, const std::string&)> onAlert_;

    float deniedTimer_{0.f};
    float spoofTimer_{0.f};
    float tailgatingTimer_{0.f};
    float deniedCooldown_{0.f};
    float spoofCooldown_{0.f};
    float tailgatingCooldown_{0.f};

    std::ofstream logFile_;

    void fireAlert(AlertType type, const std::string& message);
    void writeLog(const std::string& message);
    static std::string timestamp();
};

}
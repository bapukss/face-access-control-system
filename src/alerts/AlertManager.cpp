#include "AlertManager.h"

#include <iostream>
#include <ctime>
#include <algorithm>

namespace fac {

AlertManager::AlertManager(Config cfg, std::function<void(AlertType, const std::string&)> onAlert)
    : cfg_(std::move(cfg)), onAlert_(std::move(onAlert)) {
    logFile_.open(cfg_.alertLogPath, std::ios::app);
    if (!logFile_.is_open()) {
        std::cerr << "[AlertManager] Cannot open log file: " << cfg_.alertLogPath << "\n";
    }
    std::cout << "[AlertManager] Thresholds - denied: " << cfg_.deniedThresholdSec
              << "s  spoof: " << cfg_.spoofThresholdSec << "s  cooldown: " << cfg_.cooldownSec
              << "s\n";
}

AlertManager::~AlertManager() {
    if (logFile_.is_open())
        logFile_.close();
}

void AlertManager::update(const std::vector<AccessResult>& results,
    const std::vector<AntiSpoofing::Result>& spoofs, bool multiPerson, float dtSec) {

    if (deniedCooldown_ > 0.f)
        deniedCooldown_ = std::max(0.f, deniedCooldown_ - dtSec);
    if (spoofCooldown_ > 0.f)
        spoofCooldown_ = std::max(0.f, spoofCooldown_ - dtSec);
    if (tailgatingCooldown_ > 0.f)
        tailgatingCooldown_ = std::max(0.f, tailgatingCooldown_ - dtSec);

    if (multiPerson) {
        tailgatingTimer_ += dtSec;
        deniedTimer_ = 0.f;
        spoofTimer_ = 0.f;

        if (tailgatingTimer_ >= cfg_.tailgatingThresholdSec && tailgatingCooldown_ <= 0.f) {
            fireAlert(AlertType::Tailgating,
                "Multiple people detected at entry point - access locked");
            tailgatingTimer_ = 0.f;
            tailgatingCooldown_ = cfg_.cooldownSec;
        }
        return;
    }
    tailgatingTimer_ = 0.f;

    if (results.empty()) {
        deniedTimer_ = 0.f;
        spoofTimer_ = 0.f;
        return;
    }

    bool anyGranted = false;
    bool anySpoof = false;
    bool allDeniedOrUnknown = true;

    for (size_t i = 0; i < results.size(); ++i) {
        if (i < spoofs.size() && spoofs[i] == AntiSpoofing::Result::Spoof)
            anySpoof = true;
        if (results[i].status == AccessResult::Status::Granted) {
            anyGranted = true;
            allDeniedOrUnknown = false;
        }
        if (results[i].status != AccessResult::Status::Denied &&
            results[i].status != AccessResult::Status::Unknown) {
            allDeniedOrUnknown = false;
        }
    }

    if (anyGranted) {
        deniedTimer_ = 0.f;
        spoofTimer_ = 0.f;
        return;
    }

    if (anySpoof) {
        spoofTimer_ += dtSec;
        deniedTimer_ = 0.f;
    } else if (allDeniedOrUnknown) {
        deniedTimer_ += dtSec;
        spoofTimer_ = 0.f;
    } else {
        deniedTimer_ = std::max(0.f, deniedTimer_ - dtSec * 0.5f);
        spoofTimer_ = std::max(0.f, spoofTimer_ - dtSec * 0.5f);
    }

    if (spoofTimer_ >= cfg_.spoofThresholdSec && spoofCooldown_ <= 0.f) {
        fireAlert(AlertType::Spoof, "Spoof attack detected - access attempt with non-live face");
        spoofTimer_ = 0.f;
        spoofCooldown_ = cfg_.cooldownSec;
    }

    if (deniedTimer_ >= cfg_.deniedThresholdSec && deniedCooldown_ <= 0.f) {
        fireAlert(AlertType::Denied, "Sustained access denial - unknown person at entry point");
        deniedTimer_ = 0.f;
        deniedCooldown_ = cfg_.cooldownSec;
    }
}

void AlertManager::reset() {
    deniedTimer_ = 0.f;
    spoofTimer_ = 0.f;
    tailgatingTimer_ = 0.f;
    deniedCooldown_ = 0.f;
    spoofCooldown_ = 0.f;
    tailgatingCooldown_ = 0.f;
}

void AlertManager::fireAlert(AlertType type, const std::string& message) {
    std::string ts = timestamp();
    std::string tag;
    switch (type) {
    case AlertType::Spoof:
        tag = "[SPOOF]";
        break;
    case AlertType::Tailgating:
        tag = "[TAILGATING]";
        break;
    case AlertType::Denied:
        tag = "[DENIED]";
        break;
    default:
        tag = "[ALERT]";
        break;
    }
    std::string full = ts + "  " + tag + "  " + message;

    std::cout << "[AlertManager] ALERT: " << full << "\n";
    writeLog(full);

    if (onAlert_)
        onAlert_(type, message);
}

void AlertManager::writeLog(const std::string& message) {
    if (logFile_.is_open()) {
        logFile_ << message << "\n";
        logFile_.flush();
    }
}

std::string AlertManager::timestamp() {
    std::time_t t = std::time(nullptr);
    std::tm* tm = std::localtime(&t);
    char buf[24];
    std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", tm);
    return buf;
}

}
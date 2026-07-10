#pragma once

#include <opencv2/core.hpp>
#include <string>
#include <vector>

#include "antispoofing/AntiSpoofing.h"
#include "database/Database.h"

namespace fac {

struct AccessResult {
    enum class Status { Granted, Denied, Spoof, Unknown };

    Status status{Status::Unknown};
    float score{0.f};
    int userId{-1};
    std::string userName;

    [[nodiscard]] bool isGranted() const { return status == Status::Granted; }
};

class AccessDecision {
public:
    struct Config {
        float acceptThreshold{0.70f};
        float rejectThreshold{0.30f};
    };

    explicit AccessDecision(Config cfg);

    [[nodiscard]] AccessResult decide(const cv::Mat& queryEmbedding,
        AntiSpoofing::Result spoofResult, const Database& db) const;

private:
    Config cfg_;

    struct Match {
        int id;
        std::string name;
        float score;
    };
    [[nodiscard]] Match findBestMatch(const cv::Mat& query, const std::vector<User>& users) const;
};

}
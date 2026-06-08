#include "AccessDecision.h"

#include "recognition/FaceRecognizer.h"
#include <iostream>
#include <algorithm>

namespace fac {

AccessDecision::AccessDecision(Config cfg) : cfg_(cfg) {
    std::cout << "[AccessDecision] Thresholds - accept: " << cfg_.acceptThreshold
              << "  reject: " << cfg_.rejectThreshold << "\n";
}

AccessResult AccessDecision::decide(const cv::Mat& queryEmbedding, AntiSpoofing::Result spoofResult,
    const Database& db) const {
    AccessResult result;

    if (spoofResult == AntiSpoofing::Result::Spoof) {
        result.status = AccessResult::Status::Spoof;
        return result;
    }

    if (queryEmbedding.empty()) {
        result.status = AccessResult::Status::Unknown;
        return result;
    }

    auto users = db.allUsers();
    if (users.empty()) {
        result.status = AccessResult::Status::Unknown;
        return result;
    }

    Match best = findBestMatch(queryEmbedding, users);
    result.score = best.score;
    result.userId = best.id;
    result.userName = best.name;

    if (best.score >= cfg_.acceptThreshold) {
        result.status = AccessResult::Status::Granted;
    } else if (best.score < cfg_.rejectThreshold) {
        result.status = AccessResult::Status::Unknown;
        result.userId = -1;
        result.userName = "";
    } else {
        result.status = AccessResult::Status::Denied;
    }

    return result;
}

AccessDecision::Match AccessDecision::findBestMatch(const cv::Mat& query,
    const std::vector<User>& users) const {
    Match best{-1, "", 0.f};

    for (const auto& user : users) {
        if (!user.hasAccess)
            continue;

        for (const auto& emb : user.embeddings) {
            float sim = FaceRecognizer::similarity(query, emb);
            if (sim > best.score) {
                best = {user.id, user.name, sim};
            }
        }
    }

    return best;
}

}
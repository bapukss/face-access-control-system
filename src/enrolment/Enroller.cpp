#include "Enroller.h"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <numeric>
#include <iostream>
#include <cmath>

namespace fac {

Enroller::Enroller(Config cfg) : cfg_(cfg) {}

float Enroller::secondsLeft() const {
    if (state_ != State::Capturing)
        return 0.f;
    auto elapsed =
        std::chrono::duration<float>(std::chrono::steady_clock::now() - captureStart_).count();
    return std::max(0.f, cfg_.captureDurationSec - elapsed);
}

int Enroller::collectedCount() const {
    return static_cast<int>(collected_.size());
}

bool Enroller::startWithName(const std::string& name) {
    if (state_ != State::Idle || name.empty())
        return false;
    name_ = name;
    collected_.clear();
    startCapture();
    return true;
}

bool Enroller::handleKey(int key) {
    switch (state_) {

    case State::Idle:
        if (key == 'e' || key == 'E') {
            state_ = State::NameInput;
            name_.clear();
            collected_.clear();
            std::cout << "[Enroller] Name input - type name and press ENTER\n";
            return true;
        }
        break;

    case State::NameInput:
        if (key == 27) {
            state_ = State::Idle;
            std::cout << "[Enroller] Cancelled\n";
            return true;
        }
        if ((key == 13 || key == 10) && !name_.empty()) {
            startCapture();
            return true;
        }
        if (key == 8 && !name_.empty()) {
            name_.pop_back();
            return true;
        }
        if (key >= 32 && key < 127) {
            name_ += static_cast<char>(key);
            return true;
        }
        break;

    case State::Capturing:
        if (key == 27) {
            state_ = State::Idle;
            collected_.clear();
            std::cout << "[Enroller] Capture aborted\n";
            return true;
        }
        break;

    case State::Done:
        break;
    }
    return false;
}

void Enroller::feedEmbedding(const cv::Mat& embedding, bool isReal) {
    if (state_ != State::Capturing)
        return;

    if (isReal && !embedding.empty()) {
        collected_.push_back(embedding.clone());
    }

    if (secondsLeft() <= 0.f) {
        finishCapture();
    }
}

Enroller::Result Enroller::takeResult() {
    Result r;
    if (state_ == State::Done) {
        r.name = name_;
        r.embeddings = filterEmbeddings();
    }

    state_ = State::Idle;
    name_.clear();
    collected_.clear();
    return r;
}

void Enroller::drawOverlay(cv::Mat& frame) const {
    switch (state_) {

    case State::Idle:

        cv::putText(frame, "E - Enroll new user", cv::Point(frame.cols - 210, frame.rows - 55),
            cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(160, 160, 160), 1, cv::LINE_AA);
        break;

    case State::NameInput: {

        cv::Mat roi = frame(cv::Rect(0, 0, frame.cols, 70));
        cv::Mat dark(roi.size(), CV_8UC3, cv::Scalar(20, 20, 20));
        cv::addWeighted(dark, 0.7, roi, 0.3, 0.0, roi);

        cv::putText(frame, "Enter name:", cv::Point(20, 28), cv::FONT_HERSHEY_SIMPLEX, 0.7,
            cv::Scalar(200, 200, 200), 1, cv::LINE_AA);

        std::string display = name_ + "_";
        cv::putText(frame, display, cv::Point(20, 58), cv::FONT_HERSHEY_SIMPLEX, 0.9,
            cv::Scalar(50, 220, 255), 2, cv::LINE_AA);

        cv::putText(frame, "ENTER confirm   ESC cancel",
            cv::Point(frame.cols - 260, frame.rows - 55), cv::FONT_HERSHEY_SIMPLEX, 0.38,
            cv::Scalar(160, 160, 160), 1, cv::LINE_AA);
        break;
    }

    case State::Capturing:
        drawCaptureProgress(frame);
        break;

    case State::Done:

        cv::putText(frame, "Enrolment complete!", cv::Point(frame.cols / 2 - 130, frame.rows / 2),
            cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(0, 220, 0), 2, cv::LINE_AA);
        break;
    }
}

void Enroller::startCapture() {
    state_ = State::Capturing;
    captureStart_ = std::chrono::steady_clock::now();
    collected_.clear();
    std::cout << "[Enroller] Capturing '" << name_ << "' for " << cfg_.captureDurationSec
              << "s...\n";
}

void Enroller::finishCapture() {
    std::cout << "[Enroller] Capture finished - " << collected_.size() << " embeddings collected\n";
    state_ = State::Done;
}

std::vector<cv::Mat> Enroller::filterEmbeddings() const {
    if (collected_.empty())
        return {};

    cv::Mat mean = meanEmbedding(collected_);
    if (mean.empty())
        return {};

    std::vector<std::pair<float, int>> scored;
    scored.reserve(collected_.size());
    for (int i = 0; i < (int)collected_.size(); ++i) {
        float sim = static_cast<float>(mean.dot(collected_[i]));
        scored.push_back({sim, i});
    }

    std::sort(scored.begin(), scored.end(),
        [](const auto& a, const auto& b) { return a.first > b.first; });

    std::vector<cv::Mat> filtered;
    for (const auto& [sim, idx] : scored) {
        if (sim < cfg_.qualityThreshold)
            break;
        filtered.push_back(collected_[idx]);
        if ((int)filtered.size() >= cfg_.maxSaved)
            break;
    }

    if (filtered.empty()) {

        filtered.push_back(collected_[scored[0].second]);
        std::cout << "[Enroller] Warning: quality low, saving best sample only\n";
    }

    std::cout << "[Enroller] Saved " << filtered.size() << " / " << collected_.size()
              << " embeddings\n";
    return filtered;
}

cv::Mat Enroller::meanEmbedding(const std::vector<cv::Mat>& embeds) {
    if (embeds.empty())
        return {};

    cv::Mat sum = cv::Mat::zeros(embeds[0].size(), CV_32F);
    for (const auto& e : embeds) {
        sum += e;
    }
    sum /= static_cast<float>(embeds.size());
    cv::normalize(sum, sum, 1.0, 0.0, cv::NORM_L2);
    return sum;
}

void Enroller::drawCaptureProgress(cv::Mat& frame) const {
    const float total = cfg_.captureDurationSec;
    const float left = secondsLeft();
    const float progress = 1.f - (left / total);

    const cv::Point centre(frame.cols / 2, frame.rows / 2);

    cv::Mat overlay = frame.clone();
    cv::circle(overlay, centre, 72, cv::Scalar(20, 20, 20), cv::FILLED, cv::LINE_AA);
    cv::addWeighted(overlay, 0.65, frame, 0.35, 0.0, frame);

    const int angle = static_cast<int>(360.f * progress);
    const double startAngle = -90.0;
    cv::ellipse(frame, centre, cv::Size(64, 64), 0.0, startAngle, startAngle + angle,
        cv::Scalar(50, 220, 255), 6, cv::LINE_AA);

    std::string countStr = std::to_string(static_cast<int>(std::ceil(left)));
    int baseline = 0;
    cv::Size ts = cv::getTextSize(countStr, cv::FONT_HERSHEY_SIMPLEX, 1.6, 3, &baseline);
    cv::putText(frame, countStr, cv::Point(centre.x - ts.width / 2, centre.y + ts.height / 2),
        cv::FONT_HERSHEY_SIMPLEX, 1.6, cv::Scalar(255, 255, 255), 3, cv::LINE_AA);

    std::string nameLabel = "Enrolling: " + name_;
    cv::Size nl = cv::getTextSize(nameLabel, cv::FONT_HERSHEY_SIMPLEX, 0.65, 1, &baseline);
    cv::putText(frame, nameLabel, cv::Point(centre.x - nl.width / 2, centre.y - 85),
        cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(50, 220, 255), 1, cv::LINE_AA);

    std::string sampLabel = "Samples: " + std::to_string(collected_.size());
    cv::Size sl = cv::getTextSize(sampLabel, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
    cv::putText(frame, sampLabel, cv::Point(centre.x - sl.width / 2, centre.y + 90),
        cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(200, 200, 200), 1, cv::LINE_AA);

    const int barY = frame.rows - 50;
    const int barX = 20;
    const int barW = frame.cols - 40;
    const int barH = 6;
    cv::rectangle(frame, cv::Rect(barX, barY, barW, barH), cv::Scalar(60, 60, 60), cv::FILLED);
    cv::rectangle(frame, cv::Rect(barX, barY, static_cast<int>(barW * progress), barH),
        cv::Scalar(50, 220, 255), cv::FILLED);

    cv::putText(frame, "ESC - abort", cv::Point(frame.cols - 120, frame.rows - 55),
        cv::FONT_HERSHEY_SIMPLEX, 0.38, cv::Scalar(160, 160, 160), 1, cv::LINE_AA);
}

}
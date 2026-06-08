#pragma once

#include <opencv2/core.hpp>
#include <string>
#include <vector>
#include <chrono>

namespace fac {

class Enroller {
public:
    enum class State { Idle, NameInput, Capturing, Done };

    struct Result {
        std::string name;
        std::vector<cv::Mat> embeddings;
    };

    struct Config {
        float captureDurationSec{3.0f};
        float qualityThreshold{0.55f};
        int maxSaved{5};
    };

    explicit Enroller(Config cfg);

    [[nodiscard]] State state() const { return state_; }
    [[nodiscard]] bool isIdle() const { return state_ == State::Idle; }
    [[nodiscard]] bool isCapturing() const { return state_ == State::Capturing; }
    [[nodiscard]] std::string name() const { return name_; }

    [[nodiscard]] float secondsLeft() const;

    [[nodiscard]] int collectedCount() const;

    bool handleKey(int key);

    bool startWithName(const std::string& name);

    void feedEmbedding(const cv::Mat& embedding, bool isReal);

    Result takeResult();

    void drawOverlay(cv::Mat& frame) const;

private:
    Config cfg_;
    State state_{State::Idle};
    std::string name_;

    std::vector<cv::Mat> collected_;
    std::chrono::steady_clock::time_point captureStart_;

    void startCapture();
    void finishCapture();

    std::vector<cv::Mat> filterEmbeddings() const;

    static cv::Mat meanEmbedding(const std::vector<cv::Mat>& embeds);

    void drawCaptureProgress(cv::Mat& frame) const;
};

}
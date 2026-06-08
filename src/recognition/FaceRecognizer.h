#pragma once

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>
#include <string>

namespace fac {

class FaceRecognizer {
public:
    static constexpr int EMBEDDING_DIM = 512;

    struct Config {
        std::string modelPath;
        cv::Size inputSize{112, 112};
    };

    explicit FaceRecognizer(const Config& cfg);

    [[nodiscard]] bool isLoaded() const { return loaded_; }

    [[nodiscard]] cv::Mat embed(const cv::Mat& alignedFace) const;

    static float similarity(const cv::Mat& a, const cv::Mat& b);

private:
    Config cfg_;
    mutable cv::dnn::Net net_;
    bool loaded_{false};

    void warmUp();
};

}
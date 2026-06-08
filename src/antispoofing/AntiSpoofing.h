#pragma once

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>
#include <string>

#include "detection/FaceDetector.h"

namespace fac {

class AntiSpoofing {
public:
    enum class Result { Real, Spoof, Unknown };

    struct Config {
        std::string modelPathV1;
        std::string modelPathV2;
        float scaleV1{4.0f};
        float scaleV2{2.7f};
        float threshold{0.5f};
        cv::Size inputSize{80, 80};
    };

    explicit AntiSpoofing(const Config& cfg);

    [[nodiscard]] bool isLoaded() const { return loadedV1_ || loadedV2_; }

    [[nodiscard]] Result classify(const cv::Mat& frame, const Detection& detection) const;

private:
    Config cfg_;
    cv::dnn::Net netV1_;
    cv::dnn::Net netV2_;
    bool loadedV1_{false};
    bool loadedV2_{false};

    [[nodiscard]] cv::Mat cropForModel(const cv::Mat& frame, const Detection& detection,
        float scale) const;

    [[nodiscard]] float runInference(cv::dnn::Net& net, const cv::Mat& crop) const;

    bool loadModel(const std::string& path, cv::dnn::Net& net, const std::string& tag);
    void warmUp(cv::dnn::Net& net, const std::string& tag);
};

}
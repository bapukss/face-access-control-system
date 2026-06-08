#pragma once

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>
#include <string>
#include <vector>
#include <array>

namespace fac {

struct Detection {
    cv::Rect2f box;
    float score{0.f};
    cv::Point2f landmarks[5];
};

class FaceDetector {
public:
    struct Config {
        std::string modelPath;
        float scoreThreshold{0.5f};
        float nmsThreshold{0.4f};
        cv::Size inputSize{640, 640};
    };

    explicit FaceDetector(const Config& cfg);

    [[nodiscard]] bool isLoaded() const { return loaded_; }

    [[nodiscard]] std::vector<Detection> detect(const cv::Mat& frame) const;

private:
    struct Candidate {
        cv::Rect2f box;
        float score;
        std::array<cv::Point2f, 5> landmarks;
    };

    struct StrideGroup {
        cv::Mat scores;
        cv::Mat bboxes;
        cv::Mat kps;
        int stride;
    };

    Config cfg_;
    mutable cv::dnn::Net net_;
    bool loaded_{false};

    cv::Mat preprocess(const cv::Mat& frame) const;

    std::vector<StrideGroup> groupOutputs(const std::vector<cv::Mat>& rawOutputs) const;

    std::vector<cv::Point2f> generateAnchors(int stride) const;

    void decodeGroup(const StrideGroup& group, const std::vector<cv::Point2f>& anchors,
        float scaleX, float scaleY, std::vector<Candidate>& out) const;

    void warmUp();
    static void printNetInfo(const cv::dnn::Net& net, const std::string& tag);
};

}
#pragma once

#include <opencv2/core.hpp>
#include "detection/FaceDetector.h"

namespace fac {

class FaceAligner {
public:
    static constexpr int OUTPUT_SIZE = 112;

    FaceAligner() = default;

    [[nodiscard]] cv::Mat align(const cv::Mat& frame, const Detection& detection) const;

    static void drawAlignedThumbnails(cv::Mat& frame, const std::vector<cv::Mat>& aligned);

private:
    static const cv::Mat kTemplate;
};

}
#include "FaceAligner.h"

#include <opencv2/imgproc.hpp>
#include <opencv2/calib3d.hpp>
#include <iostream>

namespace fac {

const cv::Mat FaceAligner::kTemplate = (cv::Mat_<float>(5, 2) <<
    38.2946f, 51.6963f,   // left-eye
    73.5318f, 51.5014f,   // right-eye
    56.0252f, 71.7366f,   // nose
    41.5493f, 92.3655f,   // mouth-left
    70.7299f, 92.2041f    // mouth-right
);
cv::Mat FaceAligner::align(const cv::Mat& frame, const Detection& detection) const {
    if (frame.empty())
        return {};

    cv::Mat src(5, 2, CV_32F);
    for (int i = 0; i < 5; ++i) {
        src.at<float>(i, 0) = detection.landmarks[i].x;
        src.at<float>(i, 1) = detection.landmarks[i].y;
    }

    cv::Mat M = cv::estimateAffinePartial2D(src, kTemplate, cv::noArray(), cv::LMEDS);

    if (M.empty()) {
        std::cerr << "[FaceAligner] estimateAffinePartial2D failed\n";
        return {};
    }

    cv::Mat aligned;
    cv::warpAffine(frame, aligned, M, cv::Size(OUTPUT_SIZE, OUTPUT_SIZE), cv::INTER_LINEAR,
        cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));

    return aligned;
}

void FaceAligner::drawAlignedThumbnails(cv::Mat& frame, const std::vector<cv::Mat>& aligned) {
    if (aligned.empty())
        return;

    const int thumbSize = 80;
    const int padding = 4;
    int xOffset = frame.cols - thumbSize - padding;

    for (const auto& face : aligned) {
        if (face.empty())
            continue;

        const int yOffset = padding;

        if (xOffset < 0)
            break;

        cv::Mat thumb;
        cv::resize(face, thumb, cv::Size(thumbSize, thumbSize));

        cv::Rect roi(xOffset, yOffset, thumbSize, thumbSize);
        if (roi.x >= 0 && roi.y >= 0 && roi.x + roi.width <= frame.cols &&
            roi.y + roi.height <= frame.rows) {
            thumb.copyTo(frame(roi));

            cv::rectangle(frame, cv::Point(roi.x - 1, roi.y - 1),
                cv::Point(roi.x + roi.width, roi.y + roi.height), cv::Scalar(200, 200, 200), 1);
        }

        xOffset -= thumbSize + padding;
    }
}

}
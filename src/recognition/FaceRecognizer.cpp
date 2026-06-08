#include "FaceRecognizer.h"

#include <opencv2/imgproc.hpp>
#include <iostream>

namespace fac {

FaceRecognizer::FaceRecognizer(const Config& cfg) : cfg_(cfg) {
    try {
        net_ = cv::dnn::readNetFromONNX(cfg_.modelPath);
        loaded_ = true;
    } catch (const cv::Exception& e) {
        std::cerr << "[FaceRecognizer] Failed to load model: " << e.what() << "\n";
        return;
    }

    net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);

    auto outNames = net_.getUnconnectedOutLayersNames();
    std::cout << "[FaceRecognizer] Loaded: " << cfg_.modelPath << "\n";
    std::cout << "[FaceRecognizer] Output layer(s): ";
    for (const auto& n : outNames)
        std::cout << n << " ";
    std::cout << "\n";

    warmUp();
}

cv::Mat FaceRecognizer::embed(const cv::Mat& alignedFace) const {
    if (!loaded_ || alignedFace.empty())
        return {};

    cv::Mat blob = cv::dnn::blobFromImage(alignedFace, 1.0 / 128.0, cfg_.inputSize,
        cv::Scalar(127.5f, 127.5f, 127.5f), true, false);

    net_.setInput(blob);
    std::vector<cv::Mat> outputs;
    net_.forward(outputs, net_.getUnconnectedOutLayersNames());

    if (outputs.empty())
        return {};

    cv::Mat embedding = outputs[0].reshape(1, 1);
    cv::normalize(embedding, embedding, 1.0, 0.0, cv::NORM_L2);

    return embedding;
}

float FaceRecognizer::similarity(const cv::Mat& a, const cv::Mat& b) {
    if (a.empty() || b.empty())
        return 0.f;

    return static_cast<float>(a.dot(b));
}

void FaceRecognizer::warmUp() {
    cv::Mat dummy = cv::Mat::zeros(cfg_.inputSize, CV_8UC3);
    cv::Mat blob = cv::dnn::blobFromImage(dummy, 1.0 / 128.0, cfg_.inputSize,
        cv::Scalar(127.5f, 127.5f, 127.5f), true, false);

    net_.setInput(blob);
    std::vector<cv::Mat> outputs;
    net_.forward(outputs, net_.getUnconnectedOutLayersNames());

    std::cout << "[FaceRecognizer] Warm-up OK - output shape: ";
    if (!outputs.empty()) {
        for (int d = 0; d < outputs[0].dims; ++d) {
            std::cout << outputs[0].size[d];
            if (d < outputs[0].dims - 1)
                std::cout << " x ";
        }
    }
    std::cout << "\n";
}

}
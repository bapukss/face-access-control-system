#include "AntiSpoofing.h"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <iostream>

namespace fac {

AntiSpoofing::AntiSpoofing(const Config& cfg) : cfg_(cfg) {
    loadedV1_ = loadModel(cfg_.modelPathV1, netV1_, "AntiSpoofing/V1SE");
    loadedV2_ = loadModel(cfg_.modelPathV2, netV2_, "AntiSpoofing/V2");

    if (loadedV1_)
        warmUp(netV1_, "AntiSpoofing/V1SE");
    if (loadedV2_)
        warmUp(netV2_, "AntiSpoofing/V2");

    if (!isLoaded())
        std::cerr << "[AntiSpoofing] Warning: no models loaded.\n";
}

AntiSpoofing::Result AntiSpoofing::classify(const cv::Mat& frame,
    const Detection& detection) const {
    if (!isLoaded() || frame.empty())
        return Result::Unknown;

    float sumReal = 0.f;
    int numVotes = 0;

    if (loadedV1_) {
        cv::Mat crop = cropForModel(frame, detection, cfg_.scaleV1);
        if (!crop.empty()) {
            sumReal += runInference(const_cast<cv::dnn::Net&>(netV1_), crop);
            ++numVotes;
        }
    }

    if (loadedV2_) {
        cv::Mat crop = cropForModel(frame, detection, cfg_.scaleV2);
        if (!crop.empty()) {
            sumReal += runInference(const_cast<cv::dnn::Net&>(netV2_), crop);
            ++numVotes;
        }
    }

    if (numVotes == 0)
        return Result::Unknown;

    const float avgReal = sumReal / static_cast<float>(numVotes);
    return (avgReal >= cfg_.threshold) ? Result::Real : Result::Spoof;
}

cv::Mat AntiSpoofing::cropForModel(const cv::Mat& frame, const Detection& detection,
    float scale) const {

    const float cx = detection.box.x + detection.box.width * 0.5f;
    const float cy = detection.box.y + detection.box.height * 0.5f;
    const float w = detection.box.width * scale;
    const float h = detection.box.height * scale;

    const int x1 = std::max(0, static_cast<int>(cx - w * 0.5f));
    const int y1 = std::max(0, static_cast<int>(cy - h * 0.5f));
    const int x2 = std::min(frame.cols, static_cast<int>(cx + w * 0.5f));
    const int y2 = std::min(frame.rows, static_cast<int>(cy + h * 0.5f));

    if (x2 <= x1 || y2 <= y1)
        return {};

    cv::Mat crop;
    cv::resize(frame(cv::Rect(x1, y1, x2 - x1, y2 - y1)), crop, cfg_.inputSize);
    return crop;
}

float AntiSpoofing::runInference(cv::dnn::Net& net, const cv::Mat& crop) const {
    cv::Mat blob = cv::dnn::blobFromImage(crop, 1.0, cfg_.inputSize, cv::Scalar(), false, false);

    net.setInput(blob);

    std::vector<cv::Mat> outputs;
    net.forward(outputs, net.getUnconnectedOutLayersNames());

    if (outputs.empty())
        return 0.f;

    cv::Mat out = outputs[0].reshape(1, 1);
    const int n = static_cast<int>(out.total());
    const float* data = out.ptr<float>();

    if (n != 3)
        return 0.f;

    std::vector<float> probs(n);

    float mx = data[0];
    for (int i = 1; i < n; ++i)
        mx = std::max(mx, data[i]);

    float sum = 0.f;
    for (int i = 0; i < n; ++i) {
        probs[i] = std::exp(data[i] - mx);
        sum += probs[i];
    }
    
    for (float& p : probs) p /= sum;

    return probs[1];
}

bool AntiSpoofing::loadModel(const std::string& path, cv::dnn::Net& net, const std::string& tag) {
    if (path.empty()) {
        std::cout << "[" << tag << "] No path configured - skipping.\n";
        return false;
    }
    try {
        net = cv::dnn::readNetFromONNX(path);
        net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
        std::cout << "[" << tag << "] Loaded: " << path << "\n";
        return true;
    } catch (const cv::Exception& e) {
        std::cerr << "[" << tag << "] Failed to load: " << e.what() << "\n";
        return false;
    }
}

void AntiSpoofing::warmUp(cv::dnn::Net& net, const std::string& tag) {
    cv::Mat dummy = cv::Mat::zeros(cfg_.inputSize, CV_8UC3);
    cv::Mat blob = cv::dnn::blobFromImage(dummy, 1.0, cfg_.inputSize, cv::Scalar(), false, false);

    net.setInput(blob);
    std::vector<cv::Mat> outputs;
    net.forward(outputs, net.getUnconnectedOutLayersNames());

    std::cout << "[" << tag << "] Warm-up OK - output shape: ";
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
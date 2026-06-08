#include "FaceDetector.h"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <iostream>
#include <stdexcept>

namespace fac {

FaceDetector::FaceDetector(const Config& cfg) : cfg_(cfg) {
    try {
        net_ = cv::dnn::readNetFromONNX(cfg_.modelPath);
        loaded_ = true;
    } catch (const cv::Exception& e) {
        std::cerr << "[FaceDetector] Failed to load model: " << e.what() << "\n";
        return;
    }

    net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);

    printNetInfo(net_, "FaceDetector");
    warmUp();
}

std::vector<Detection> FaceDetector::detect(const cv::Mat& frame) const {
    if (!loaded_ || frame.empty())
        return {};

    cv::Mat blob = preprocess(frame);

    net_.setInput(blob);
    std::vector<cv::Mat> rawOutputs;
    net_.forward(rawOutputs, net_.getUnconnectedOutLayersNames());

    std::vector<StrideGroup> groups = groupOutputs(rawOutputs);
    if (groups.size() != 3) {
        std::cerr << "[FaceDetector] Expected 3 stride groups, got " << groups.size() << "\n";
        return {};
    }

    const float scaleX = static_cast<float>(frame.cols) / cfg_.inputSize.width;
    const float scaleY = static_cast<float>(frame.rows) / cfg_.inputSize.height;

    std::vector<Candidate> candidates;
    candidates.reserve(16800);

    for (const auto& group : groups) {
        auto anchors = generateAnchors(group.stride);
        decodeGroup(group, anchors, scaleX, scaleY, candidates);
    }

    std::vector<cv::Rect2d> boxes;
    std::vector<float> scores;
    boxes.reserve(candidates.size());
    scores.reserve(candidates.size());

    for (const auto& c : candidates) {
        boxes.push_back(cv::Rect2d(c.box.x, c.box.y, c.box.width, c.box.height));
        scores.push_back(c.score);
    }

    std::vector<int> indices;
    cv::dnn::NMSBoxes(boxes, scores, cfg_.scoreThreshold, cfg_.nmsThreshold, indices);

    std::vector<Detection> detections;
    detections.reserve(indices.size());

    for (int idx : indices) {
        const auto& c = candidates[idx];
        Detection d;
        d.box = c.box;
        d.score = c.score;
        for (int i = 0; i < 5; ++i)
            d.landmarks[i] = c.landmarks[i];
        detections.push_back(d);
    }

    std::sort(detections.begin(), detections.end(),
        [](const Detection& a, const Detection& b) { return a.score > b.score; });

    return detections;
}

cv::Mat FaceDetector::preprocess(const cv::Mat& frame) const {

    return cv::dnn::blobFromImage(frame, 1.0 / 128.0, cfg_.inputSize,
        cv::Scalar(127.5, 127.5, 127.5), true, false);
}

std::vector<FaceDetector::StrideGroup> FaceDetector::groupOutputs(
    const std::vector<cv::Mat>& rawOutputs) const {

    auto getShape = [](const cv::Mat& m) -> std::pair<int, int> {
        if (m.dims == 3)
            return {m.size[1], m.size[2]};
        if (m.dims == 2)
            return {m.rows, m.cols};
        return {-1, -1};
    };

    const std::vector<int> strides = {8, 16, 32};

    std::map<int, int> anchorToStride;
    for (int s : strides) {
        int n = (cfg_.inputSize.height / s) * (cfg_.inputSize.width / s) * 2;
        anchorToStride[n] = s;
    }

    std::map<int, StrideGroup> groups;

    for (const auto& t : rawOutputs) {
        auto [nAnchors, lastDim] = getShape(t);
        if (nAnchors <= 0)
            continue;

        auto it = anchorToStride.find(nAnchors);
        if (it == anchorToStride.end())
            continue;

        int stride = it->second;

        cv::Mat flat = (t.dims == 3) ? t.reshape(1, nAnchors) : t;

        if (lastDim == 1)
            groups[stride].scores = flat;
        else if (lastDim == 4)
            groups[stride].bboxes = flat;
        else if (lastDim == 10)
            groups[stride].kps = flat;
    }

    std::vector<StrideGroup> result;
    result.reserve(3);
    for (int s : strides) {
        auto it = groups.find(s);
        if (it == groups.end())
            continue;
        it->second.stride = s;
        result.push_back(std::move(it->second));
    }
    return result;
}

std::vector<cv::Point2f> FaceDetector::generateAnchors(int stride) const {

    const int featH = cfg_.inputSize.height / stride;
    const int featW = cfg_.inputSize.width / stride;

    std::vector<cv::Point2f> anchors;
    anchors.reserve(featH * featW * 2);

    for (int row = 0; row < featH; ++row) {
        for (int col = 0; col < featW; ++col) {
            const float cx = static_cast<float>(col * stride);
            const float cy = static_cast<float>(row * stride);

            anchors.push_back({cx, cy});
            anchors.push_back({cx, cy});
        }
    }
    return anchors;
}

void FaceDetector::decodeGroup(const StrideGroup& group, const std::vector<cv::Point2f>& anchors,
    float scaleX, float scaleY, std::vector<Candidate>& out) const {
    if (group.scores.empty() || group.bboxes.empty())
        return;

    const int n = static_cast<int>(anchors.size());
    const float stride = static_cast<float>(group.stride);

    for (int i = 0; i < n; ++i) {

        const float score = group.scores.at<float>(i, 0);
        if (score < cfg_.scoreThreshold)
            continue;

        const cv::Point2f& ac = anchors[i];

        const float* bptr = group.bboxes.ptr<float>(i);
        const float x1 = (ac.x - bptr[0] * stride) * scaleX;
        const float y1 = (ac.y - bptr[1] * stride) * scaleY;
        const float x2 = (ac.x + bptr[2] * stride) * scaleX;
        const float y2 = (ac.y + bptr[3] * stride) * scaleY;

        Candidate c;
        c.score = score;
        c.box = cv::Rect2f(x1, y1, x2 - x1, y2 - y1);

        if (!group.kps.empty()) {
            const float* kptr = group.kps.ptr<float>(i);
            for (int k = 0; k < 5; ++k) {
                c.landmarks[k].x = (ac.x + kptr[k * 2] * stride) * scaleX;
                c.landmarks[k].y = (ac.y + kptr[k * 2 + 1] * stride) * scaleY;
            }
        }

        out.push_back(std::move(c));
    }
}

void FaceDetector::warmUp() {
    cv::Mat dummy = cv::Mat::zeros(cfg_.inputSize, CV_8UC3);
    cv::Mat blob = preprocess(dummy);
    net_.setInput(blob);

    std::vector<cv::Mat> outputs;
    net_.forward(outputs, net_.getUnconnectedOutLayersNames());

    std::cout << "[FaceDetector] Warm-up OK - " << outputs.size() << " output tensor(s)\n";
    for (size_t i = 0; i < outputs.size(); ++i) {
        std::cout << "  out[" << i << "] shape: ";
        for (int d = 0; d < outputs[i].dims; ++d) {
            std::cout << outputs[i].size[d];
            if (d < outputs[i].dims - 1)
                std::cout << " x ";
        }
        std::cout << "\n";
    }
}

void FaceDetector::printNetInfo(const cv::dnn::Net& net, const std::string& tag) {
    auto names = net.getUnconnectedOutLayersNames();
    std::cout << "[" << tag << "] Loaded - " << names.size() << " output layer(s):\n";
    for (const auto& n : names)
        std::cout << "  " << n << "\n";
}

}
#include "Camera.h"

#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <iostream>

namespace fac {

Camera::Camera(int source, int width, int height) {
    cap_.open(source);
    if (!cap_.isOpened()) {
        throw std::runtime_error("Camera: failed to open device index " + std::to_string(source));
    }
    applySettings(width, height);
    std::cout << "[Camera] Opened device " << source << " @ " << resolution().width << "x"
              << resolution().height << "\n";
}

Camera::Camera(const std::string& source, int width, int height) {
    cap_.open(source);
    if (!cap_.isOpened()) {
        throw std::runtime_error("Camera: failed to open source: " + source);
    }
    applySettings(width, height);
    std::cout << "[Camera] Opened file/stream: " << source << " @ " << resolution().width << "x"
              << resolution().height << "\n";
}

Camera::~Camera() {
    if (cap_.isOpened()) {
        cap_.release();
    }
}

bool Camera::isOpen() const {
    return cap_.isOpened();
}

bool Camera::read(cv::Mat& frame) {
    if (!cap_.read(frame) || frame.empty()) {
        return false;
    }
    if (horizontalFlip_) {
        cv::flip(frame, frame, 1);
    }
    return true;
}

cv::Size Camera::resolution() const {
    return {static_cast<int>(cap_.get(cv::CAP_PROP_FRAME_WIDTH)),
        static_cast<int>(cap_.get(cv::CAP_PROP_FRAME_HEIGHT))};
}

void Camera::setHorizontalFlip(bool flip) {
    horizontalFlip_ = flip;
}

void Camera::applySettings(int width, int height) {
    cap_.set(cv::CAP_PROP_FRAME_WIDTH, width);
    cap_.set(cv::CAP_PROP_FRAME_HEIGHT, height);
    cap_.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
}

}
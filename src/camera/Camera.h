#pragma once

#include <opencv2/videoio.hpp>
#include <opencv2/core.hpp>
#include <string>

namespace fac {

class Camera {
public:
    explicit Camera(int source = 0, int width = 1280, int height = 720);
    explicit Camera(const std::string& source, int width = 1280, int height = 720);

    ~Camera();

    Camera(const Camera&) = delete;
    Camera& operator=(const Camera&) = delete;
    Camera(Camera&&) = default;
    Camera& operator=(Camera&&) = default;

    [[nodiscard]] bool isOpen() const;

    bool read(cv::Mat& frame);

    [[nodiscard]] cv::Size resolution() const;

    void setHorizontalFlip(bool flip);

private:
    cv::VideoCapture cap_;
    bool horizontalFlip_{false};

    void applySettings(int width, int height);
};

}
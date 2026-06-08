#pragma once

#include <QMainWindow>
#include <QTimer>
#include <QLabel>
#include <QTableWidget>
#include <QListWidget>
#include <QSlider>
#include <QDoubleSpinBox>
#include <QPushButton>
#include <QGroupBox>
#include <QStatusBar>
#include <QSystemTrayIcon>

#include <memory>
#include <chrono>

#include "camera/Camera.h"
#include "detection/FaceDetector.h"
#include "alignment/FaceAligner.h"
#include "antispoofing/AntiSpoofing.h"
#include "recognition/FaceRecognizer.h"
#include "database/Database.h"
#include "decision/AccessDecision.h"
#include "enrolment/Enroller.h"
#include "alerts/AlertManager.h"

namespace fac {

class MainWindow : public QMainWindow {
    Q_OBJECT

public:
    explicit MainWindow(QWidget* parent = nullptr, bool calibrateMode = false);
    ~MainWindow() override = default;

private slots:
    void onTimer();
    void onEnrollClicked();
    void onDeleteUserClicked();
    void onAcceptThresholdChanged(double value);
    void onRejectThresholdChanged(double value);
    void onClearLogClicked();
    void onExportCsvClicked();

private:
    std::unique_ptr<Camera> camera_;
    std::unique_ptr<FaceDetector> detector_;
    std::unique_ptr<FaceAligner> aligner_;
    std::unique_ptr<AntiSpoofing> spoofer_;
    std::unique_ptr<FaceRecognizer> recognizer_;
    std::unique_ptr<Database> db_;
    std::unique_ptr<AccessDecision> decision_;
    std::unique_ptr<Enroller> enroller_;
    std::unique_ptr<AlertManager> alertManager_;

    QLabel* cameraLabel_{nullptr};
    QListWidget* userList_{nullptr};
    QTableWidget* accessLogTable_{nullptr};
    QDoubleSpinBox* acceptSpin_{nullptr};
    QDoubleSpinBox* rejectSpin_{nullptr};
    QPushButton* enrollBtn_{nullptr};
    QPushButton* deleteUserBtn_{nullptr};
    QPushButton* clearLogBtn_{nullptr};
    QPushButton* exportCsvBtn_{nullptr};
    QLabel* modelStatusLabel_{nullptr};
    QSystemTrayIcon* trayIcon_{nullptr};

    QTimer* timer_{nullptr};

    cv::Mat frame_;
    int frameCount_{0};
    std::vector<Detection> cachedDetections_;
    std::vector<AntiSpoofing::Result> cachedSpoof_;
    std::vector<AccessResult> cachedResults_;
    std::vector<cv::Mat> cachedAligned_;
    static constexpr int PIPELINE_EVERY = 3;

    static constexpr float CLOSE_FACE_RATIO = 0.15f;
    bool multiPersonLockdown_{false};

    std::string alertBannerMsg_;
    cv::Scalar alertBannerColour_{0, 0, 200};
    std::chrono::steady_clock::time_point alertBannerExpiry_{};

    std::chrono::steady_clock::time_point fpsT0_{std::chrono::steady_clock::now()};
    int fpsFrameCount_{0};
    float fps_{0.f};

    std::chrono::steady_clock::time_point lastTick_{std::chrono::steady_clock::now()};

    bool calibrateMode_{false};

    void buildLayout();
    QWidget* buildRightPanel();

    void runPipeline();
    void drawOverlaysOnFrame();
    void updateCameraLabel();
    void refreshUserList();
    void appendLogRow(const AccessResult& result, const std::string& statusStr);
    void updateModelStatus();

    static QPixmap matToPixmap(const cv::Mat& mat, int targetW, int targetH);
    static void drawDetection(cv::Mat& frame, const Detection& det, const AccessResult& res,
        AntiSpoofing::Result spoof);
    static void drawAlertBanner(cv::Mat& frame, const std::string& msg, const cv::Scalar& colour);
};

}
#include "MainWindow.h"

#include <QApplication>
#include <QHBoxLayout>
#include <QVBoxLayout>
#include <QSplitter>
#include <QHeaderView>
#include <QInputDialog>
#include <QMessageBox>
#include <QFileDialog>
#include <QGroupBox>
#include <QFormLayout>
#include <QFont>
#include <QIcon>

#include <opencv2/imgproc.hpp>
#include <iostream>

namespace fac {

MainWindow::MainWindow(QWidget* parent, bool calibrateMode)
    : QMainWindow(parent), calibrateMode_(calibrateMode) {
    setWindowTitle(
        calibrateMode_ ? "Face Access Control - CALIBRATION MODE" : "Face Access Control System");
    setMinimumSize(1100, 620);

    camera_ = std::make_unique<Camera>(0, 640, 480);
    camera_->setHorizontalFlip(true);

    FaceDetector::Config detCfg;
    detCfg.modelPath = "models/retinaface.onnx";
    detector_ = std::make_unique<FaceDetector>(detCfg);

    aligner_ = std::make_unique<FaceAligner>();

    AntiSpoofing::Config spoofCfg;
    spoofCfg.modelPathV1 = "models/antispoofing_v1.onnx";
    spoofCfg.modelPathV2 = "models/antispoofing_v2.onnx";
    spoofer_ = std::make_unique<AntiSpoofing>(spoofCfg);

    FaceRecognizer::Config recCfg;
    recCfg.modelPath = "models/arcface.onnx";
    recognizer_ = std::make_unique<FaceRecognizer>(recCfg);

    db_ = std::make_unique<Database>("access_control.db");
    decision_ = std::make_unique<AccessDecision>(AccessDecision::Config{});
    enroller_ = std::make_unique<Enroller>(Enroller::Config{});

    alertManager_ = std::make_unique<AlertManager>(AlertManager::Config{},
        [this](AlertManager::AlertType type, const std::string& message) {
            QString title;
            cv::Scalar colour;
            switch (type) {
            case AlertManager::AlertType::Spoof:
                title = "⚠ Spoof Attack Detected";
                alertBannerMsg_ = "SPOOF ATTACK DETECTED";
                colour = cv::Scalar(0, 0, 200);
                break;
            case AlertManager::AlertType::Tailgating:
                title = "⚠ Multiple People - Access Locked";
                alertBannerMsg_ = "MULTIPLE PEOPLE - ACCESS LOCKED";
                colour = cv::Scalar(0, 0, 200);
                break;
            default:
                title = "⚠ Access Denied - Unknown Person";
                alertBannerMsg_ = "UNAUTHORIZED PERSON DETECTED";
                colour = cv::Scalar(0, 120, 220);
                break;
            }
            QString body = QString::fromStdString(message);

            alertBannerColour_ = colour;
            alertBannerExpiry_ = std::chrono::steady_clock::now() + std::chrono::seconds(5);

            if (trayIcon_) {
                trayIcon_->showMessage(title, body, QSystemTrayIcon::Warning, 6000);
            }
        });

    buildLayout();
    updateModelStatus();
    refreshUserList();

    if (QSystemTrayIcon::isSystemTrayAvailable()) {
        trayIcon_ = new QSystemTrayIcon(
            QIcon::fromTheme("security-high", QIcon::fromTheme("dialog-warning")), this);
        trayIcon_->setToolTip("Face Access Control");
        trayIcon_->show();
    } else {
        std::cout << "[MainWindow] System tray not available - "
                     "alerts shown in status bar only.\n";
    }

    timer_ = new QTimer(this);
    connect(timer_, &QTimer::timeout, this, &MainWindow::onTimer);
    timer_->start(33);
}

void MainWindow::buildLayout() {

    cameraLabel_ = new QLabel(this);
    cameraLabel_->setMinimumSize(640, 480);
    cameraLabel_->setAlignment(Qt::AlignCenter);
    cameraLabel_->setStyleSheet("background: #111;");
    cameraLabel_->setText("Loading camera...");

    QSplitter* splitter = new QSplitter(Qt::Horizontal, this);
    splitter->addWidget(cameraLabel_);
    splitter->addWidget(buildRightPanel());
    splitter->setStretchFactor(0, 3);
    splitter->setStretchFactor(1, 1);

    setCentralWidget(splitter);

    modelStatusLabel_ = new QLabel("Initialising...", this);
    statusBar()->addWidget(modelStatusLabel_);
}

QWidget* MainWindow::buildRightPanel() {
    QWidget* panel = new QWidget(this);
    QVBoxLayout* layout = new QVBoxLayout(panel);
    layout->setContentsMargins(6, 6, 6, 6);
    layout->setSpacing(8);

    QGroupBox* usersBox = new QGroupBox("Registered Users", panel);
    QVBoxLayout* usersLayout = new QVBoxLayout(usersBox);

    userList_ = new QListWidget(usersBox);
    userList_->setMaximumHeight(160);
    usersLayout->addWidget(userList_);

    QHBoxLayout* userBtns = new QHBoxLayout;
    enrollBtn_ = new QPushButton("Enroll New", usersBox);
    deleteUserBtn_ = new QPushButton("Delete", usersBox);
    deleteUserBtn_->setEnabled(false);
    userBtns->addWidget(enrollBtn_);
    userBtns->addWidget(deleteUserBtn_);
    usersLayout->addLayout(userBtns);

    connect(enrollBtn_, &QPushButton::clicked, this, &MainWindow::onEnrollClicked);
    connect(deleteUserBtn_, &QPushButton::clicked, this, &MainWindow::onDeleteUserClicked);
    connect(userList_, &QListWidget::itemSelectionChanged,
        [this]() { deleteUserBtn_->setEnabled(!userList_->selectedItems().isEmpty()); });

    layout->addWidget(usersBox);

    QGroupBox* logBox = new QGroupBox("Access Log", panel);
    QVBoxLayout* logLayout = new QVBoxLayout(logBox);

    accessLogTable_ = new QTableWidget(0, 4, logBox);
    accessLogTable_->setHorizontalHeaderLabels({"Time", "Name", "Status", "Score"});
    accessLogTable_->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);
    accessLogTable_->setEditTriggers(QAbstractItemView::NoEditTriggers);
    accessLogTable_->setSelectionBehavior(QAbstractItemView::SelectRows);
    accessLogTable_->verticalHeader()->setVisible(false);
    accessLogTable_->setMaximumHeight(200);
    logLayout->addWidget(accessLogTable_);

    clearLogBtn_ = new QPushButton("Clear Display", logBox);
    connect(clearLogBtn_, &QPushButton::clicked, this, &MainWindow::onClearLogClicked);

    exportCsvBtn_ = new QPushButton("Export CSV…", logBox);
    connect(exportCsvBtn_, &QPushButton::clicked, this, &MainWindow::onExportCsvClicked);

    QHBoxLayout* logBtns = new QHBoxLayout;
    logBtns->addWidget(clearLogBtn_);
    logBtns->addWidget(exportCsvBtn_);
    logLayout->addLayout(logBtns);

    layout->addWidget(logBox);

    QGroupBox* threshBox = new QGroupBox("Recognition Thresholds", panel);
    QFormLayout* threshLayout = new QFormLayout(threshBox);

    acceptSpin_ = new QDoubleSpinBox(threshBox);
    acceptSpin_->setRange(0.0, 1.0);
    acceptSpin_->setSingleStep(0.01);
    acceptSpin_->setDecimals(2);
    acceptSpin_->setValue(0.50);
    acceptSpin_->setToolTip("Similarity >= this value → ACCESS GRANTED");
    threshLayout->addRow("Accept threshold:", acceptSpin_);

    rejectSpin_ = new QDoubleSpinBox(threshBox);
    rejectSpin_->setRange(0.0, 1.0);
    rejectSpin_->setSingleStep(0.01);
    rejectSpin_->setDecimals(2);
    rejectSpin_->setValue(0.30);
    rejectSpin_->setToolTip("Similarity < this value → UNKNOWN person");
    threshLayout->addRow("Reject threshold:", rejectSpin_);

    connect(acceptSpin_, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
        &MainWindow::onAcceptThresholdChanged);
    connect(rejectSpin_, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
        &MainWindow::onRejectThresholdChanged);

    layout->addWidget(threshBox);
    layout->addStretch();

    return panel;
}

void MainWindow::onTimer() {
    if (!camera_->read(frame_) || frame_.empty())
        return;
    ++frameCount_;

    auto now = std::chrono::steady_clock::now();
    float dtSec = std::chrono::duration<float>(now - lastTick_).count();
    lastTick_ = now;

    if (frameCount_ % PIPELINE_EVERY == 0) {
        runPipeline();
    }

    if (!enroller_->isCapturing()) {
        alertManager_->update(cachedResults_, cachedSpoof_, multiPersonLockdown_, dtSec);
    }

    cv::Mat display = frame_.clone();

    for (size_t i = 0; i < cachedDetections_.size(); ++i) {
        AccessResult res = (i < cachedResults_.size()) ? cachedResults_[i] : AccessResult{};
        AntiSpoofing::Result sp =
            (i < cachedSpoof_.size()) ? cachedSpoof_[i] : AntiSpoofing::Result::Unknown;
        drawDetection(display, cachedDetections_[i], res, sp);
    }

    if (enroller_->state() != fac::Enroller::State::Idle &&
        enroller_->state() != fac::Enroller::State::NameInput)
        enroller_->drawOverlay(display);

    FaceAligner::drawAlignedThumbnails(display, cachedAligned_);

    if (!alertBannerMsg_.empty() && std::chrono::steady_clock::now() < alertBannerExpiry_) {
        drawAlertBanner(display, alertBannerMsg_, alertBannerColour_);
    }

    if (calibrateMode_) {
        cv::Mat roi = display(cv::Rect(0, 0, display.cols, 30));
        cv::Mat bar(roi.size(), CV_8UC3, cv::Scalar(180, 60, 0));
        cv::addWeighted(bar, 0.75, roi, 0.25, 0.0, roi);
        cv::putText(display, "CALIBRATION MODE - scores printed to console", cv::Point(8, 20),
            cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    }
    ++fpsFrameCount_;
    float elapsed = std::chrono::duration<float>(std::chrono::steady_clock::now() - fpsT0_).count();
    if (elapsed >= 0.5f) {
        fps_ = fpsFrameCount_ / elapsed;
        fpsFrameCount_ = 0;
        fpsT0_ = std::chrono::steady_clock::now();
    }
    std::string fpsStr = "FPS: " + cv::format("%.1f", fps_);

    cv::Point fpsPos(12, 24);
    cv::putText(display, fpsStr, fpsPos + cv::Point(1, 1), cv::FONT_HERSHEY_SIMPLEX, 0.6,
        cv::Scalar(0, 0, 0), 2, cv::LINE_AA);
    cv::putText(display, fpsStr, fpsPos, cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(220, 220, 220),
        1, cv::LINE_AA);

    updateCameraLabel();

    cameraLabel_->setPixmap(matToPixmap(display, cameraLabel_->width(), cameraLabel_->height()));

    if (enroller_->state() == Enroller::State::Done) {
        auto res = enroller_->takeResult();
        if (!res.name.empty() && !res.embeddings.empty()) {
            int id = db_->addUser(res.name, res.embeddings[0]);
            if (id >= 0) {
                for (size_t i = 1; i < res.embeddings.size(); ++i)
                    db_->addEmbedding(id, res.embeddings[i]);
                refreshUserList();
                statusBar()->showMessage(QString("Enrolled '%1' with %2 embedding(s)")
                                             .arg(QString::fromStdString(res.name))
                                             .arg(res.embeddings.size()),
                    4000);
            } else {
                statusBar()->showMessage("Enrolment failed - name may already exist.", 3000);
            }
        }
        enrollBtn_->setEnabled(true);
    }
}

void MainWindow::runPipeline() {
    cachedDetections_.clear();
    cachedSpoof_.clear();
    cachedResults_.clear();
    cachedAligned_.clear();

    cachedDetections_ = detector_->detect(frame_);

    int closeFaces = 0;
    const float minWidth = frame_.cols * CLOSE_FACE_RATIO;
    for (const auto& det : cachedDetections_) {
        if (det.box.width >= minWidth)
            ++closeFaces;
    }
    multiPersonLockdown_ = (closeFaces > 1);

    for (const auto& det : cachedDetections_) {
        cv::Mat aligned = aligner_->align(frame_, det);
        cachedAligned_.push_back(aligned);

        auto spoof = spoofer_->classify(frame_, det);
        cachedSpoof_.push_back(spoof);

        cv::Mat emb = recognizer_->embed(aligned);

        bool isReal = (spoof == AntiSpoofing::Result::Real);
        enroller_->feedEmbedding(emb, isReal);

        if (enroller_->isIdle()) {
            if (calibrateMode_) {
                auto users = db_->allUsers();
                for (const auto& user : users) {
                    float best = 0.f;
                    for (const auto& stored : user.embeddings) {
                        float s = FaceRecognizer::similarity(emb, stored);
                        if (s > best)
                            best = s;
                    }
                    std::cout << "[Calibrate] user=" << user.name
                              << "  score=" << cv::format("%.4f", best) << "\n";
                }
            } else if (multiPersonLockdown_) {

                AccessResult r;
                r.status = AccessResult::Status::Denied;
                cachedResults_.push_back(r);
                db_->logAccess(-1, "Multiple", "denied", 0.f);
            } else {
                auto result = decision_->decide(emb, spoof, *db_);
                cachedResults_.push_back(result);

                std::string statusStr;
                switch (result.status) {
                case AccessResult::Status::Granted:
                    statusStr = "granted";
                    break;
                case AccessResult::Status::Denied:
                    statusStr = "denied";
                    break;
                case AccessResult::Status::Spoof:
                    statusStr = "spoof";
                    break;
                default:
                    statusStr = "unknown";
                    break;
                }

                if (spoof == AntiSpoofing::Result::Spoof)
                    statusStr = "spoof";

                db_->logAccess(result.userId, result.userName, statusStr, result.score);

                if (result.status == AccessResult::Status::Granted ||
                    result.status == AccessResult::Status::Denied ||
                    spoof == AntiSpoofing::Result::Spoof) {
                    appendLogRow(result, statusStr);
                }
            }
        }
    }
}

void MainWindow::onEnrollClicked() {
    if (!enroller_->isIdle())
        return;

    bool ok = false;
    QString name = QInputDialog::getText(this, "Enroll New User",
        "Enter name for the new user:", QLineEdit::Normal, "", &ok);

    if (!ok || name.trimmed().isEmpty()) {
        statusBar()->showMessage("Enrolment cancelled.", 2000);
        return;
    }

    if (enroller_->startWithName(name.trimmed().toStdString())) {
        enrollBtn_->setEnabled(false);
        statusBar()->showMessage(
            QString("Enrolling '%1' - look at the camera...").arg(name.trimmed()));
    }
}

void MainWindow::onDeleteUserClicked() {
    auto items = userList_->selectedItems();
    if (items.isEmpty())
        return;

    QString displayText = items.first()->text();

    int userId = items.first()->data(Qt::UserRole).toInt();

    auto reply = QMessageBox::question(this, "Delete User",
        QString("Delete user '%1'?").arg(displayText), QMessageBox::Yes | QMessageBox::No);

    if (reply == QMessageBox::Yes) {
        db_->deleteUser(userId);
        refreshUserList();
        statusBar()->showMessage(QString("User '%1' deleted").arg(displayText), 3000);
    }
}

void MainWindow::onAcceptThresholdChanged(double value) {

    AccessDecision::Config cfg;
    cfg.acceptThreshold = static_cast<float>(value);
    cfg.rejectThreshold = static_cast<float>(rejectSpin_->value());
    decision_ = std::make_unique<AccessDecision>(cfg);
}

void MainWindow::onRejectThresholdChanged(double value) {
    AccessDecision::Config cfg;
    cfg.acceptThreshold = static_cast<float>(acceptSpin_->value());
    cfg.rejectThreshold = static_cast<float>(value);
    decision_ = std::make_unique<AccessDecision>(cfg);
}

void MainWindow::onClearLogClicked() {
    accessLogTable_->setRowCount(0);
}

void MainWindow::onExportCsvClicked() {

    std::time_t t = std::time(nullptr);
    std::tm* tm = std::localtime(&t);
    char dateBuf[16];
    std::strftime(dateBuf, sizeof(dateBuf), "%Y%m%d_%H%M%S", tm);
    QString defaultName = QString("access_log_%1.csv").arg(dateBuf);

    QString path = QFileDialog::getSaveFileName(this, "Export Access Log", defaultName,
        "CSV Files (*.csv);;All Files (*)");

    if (path.isEmpty())
        return;

    if (db_->exportCsv(path.toStdString())) {
        statusBar()->showMessage(QString("Log exported to: %1").arg(path), 5000);
    } else {
        QMessageBox::warning(this, "Export Failed",
            "Could not write CSV file.\nCheck the path and permissions.");
    }
}

void MainWindow::refreshUserList() {
    userList_->clear();
    for (const auto& user : db_->allUsers()) {
        auto* item = new QListWidgetItem(
            QString::fromStdString(user.name) + QString("  (%1 emb)").arg(user.embeddings.size()));
        item->setData(Qt::UserRole, user.id);
        userList_->addItem(item);
    }
}

void MainWindow::appendLogRow(const AccessResult& result, const std::string& statusStr) {

    if (accessLogTable_->rowCount() >= 50)
        accessLogTable_->removeRow(accessLogTable_->rowCount() - 1);

    accessLogTable_->insertRow(0);

    auto now2 = std::chrono::system_clock::now();
    std::time_t t = std::chrono::system_clock::to_time_t(now2);
    char buf[16];
    std::strftime(buf, sizeof(buf), "%H:%M:%S", std::localtime(&t));
    accessLogTable_->setItem(0, 0, new QTableWidgetItem(buf));

    accessLogTable_->setItem(0, 1,
        new QTableWidgetItem(
            QString::fromStdString(result.userName.empty() ? "Unknown" : result.userName)));

    QString statusQ = QString::fromStdString(statusStr).toUpper();
    QColor statusCol;
    if (statusStr == "granted")
        statusCol = QColor(40, 180, 40);
    else if (statusStr == "denied")
        statusCol = QColor(220, 140, 40);
    else if (statusStr == "spoof")
        statusCol = QColor(220, 40, 40);
    else
        statusCol = QColor(140, 140, 140);

    auto* statusItem = new QTableWidgetItem(statusQ);
    statusItem->setForeground(statusCol);
    accessLogTable_->setItem(0, 2, statusItem);

    accessLogTable_->setItem(0, 3,
        new QTableWidgetItem(QString::number(static_cast<double>(result.score), 'f', 3)));
}

void MainWindow::updateModelStatus() {
    QString msg = QString("Models: RetinaFace %1  MiniFASNet %2  ArcFace %3")
                      .arg(detector_->isLoaded() ? "✓" : "✗")
                      .arg(spoofer_->isLoaded() ? "✓" : "✗")
                      .arg(recognizer_->isLoaded() ? "✓" : "✗");
    modelStatusLabel_->setText(msg);
}

void MainWindow::updateCameraLabel() {}

void MainWindow::drawDetection(cv::Mat& frame, const Detection& det, const AccessResult& res,
    AntiSpoofing::Result spoof) {
    cv::Scalar colour;
    std::string label;

    if (spoof == AntiSpoofing::Result::Spoof) {
        colour = {0, 0, 220};
        label = "SPOOF";
    } else {
        switch (res.status) {
        case AccessResult::Status::Granted:
            colour = {0, 220, 0};
            label = "GRANTED: " + res.userName + " (" + cv::format("%.2f", res.score) + ")";
            break;
        case AccessResult::Status::Denied:
            colour = {0, 140, 255};
            label = "DENIED (" + cv::format("%.2f", res.score) + ")";
            break;
        default:
            colour = {160, 160, 160};
            label = "UNKNOWN";
            break;
        }
    }

    cv::rectangle(frame, cv::Point((int)det.box.x, (int)det.box.y),
        cv::Point((int)(det.box.x + det.box.width), (int)(det.box.y + det.box.height)), colour, 2,
        cv::LINE_AA);

    cv::putText(frame, label, cv::Point((int)det.box.x, (int)det.box.y - 6),
        cv::FONT_HERSHEY_SIMPLEX, 0.55, colour, 1, cv::LINE_AA);

    const cv::Scalar lmC[5] = {{220, 100, 0}, {220, 220, 0}, {0, 220, 220}, {220, 0, 220},
        {0, 80, 220}};
    for (int k = 0; k < 5; ++k)
        cv::circle(frame, cv::Point((int)det.landmarks[k].x, (int)det.landmarks[k].y), 3, lmC[k],
            cv::FILLED, cv::LINE_AA);
}

void MainWindow::drawAlertBanner(cv::Mat& frame, const std::string& msg, const cv::Scalar& colour) {
    const int bh = 56;
    const int margin = 12;
    cv::Rect band(0, frame.rows - bh - margin, frame.cols, bh);
    cv::Mat roi = frame(band);
    cv::Mat fill(roi.size(), CV_8UC3, colour);
    cv::addWeighted(fill, 0.55, roi, 0.45, 0.0, roi);

    int baseline = 0;
    cv::Size ts = cv::getTextSize(msg, cv::FONT_HERSHEY_SIMPLEX, 0.8, 2, &baseline);
    cv::putText(frame, msg,
        cv::Point(frame.cols / 2 - ts.width / 2, band.y + bh / 2 + ts.height / 2),
        cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
}

QPixmap MainWindow::matToPixmap(const cv::Mat& mat, int targetW, int targetH) {
    if (mat.empty())
        return {};

    cv::Mat rgb;
    cv::cvtColor(mat, rgb, cv::COLOR_BGR2RGB);

    QImage img(rgb.data, rgb.cols, rgb.rows, static_cast<int>(rgb.step), QImage::Format_RGB888);

    return QPixmap::fromImage(img.copy())
        .scaled(targetW, targetH, Qt::KeepAspectRatio, Qt::SmoothTransformation);
}

}
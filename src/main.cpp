#include <QApplication>
#include <QStyleFactory>
#include <iostream>

#include "gui/MainWindow.h"

int main(int argc, char* argv[]) {
    QApplication app(argc, argv);

    app.setStyle(QStyleFactory::create("Fusion"));
    QPalette dark;
    dark.setColor(QPalette::Window, QColor(45, 45, 45));
    dark.setColor(QPalette::WindowText, QColor(220, 220, 220));
    dark.setColor(QPalette::Base, QColor(30, 30, 30));
    dark.setColor(QPalette::AlternateBase, QColor(50, 50, 50));
    dark.setColor(QPalette::ToolTipBase, QColor(60, 60, 60));
    dark.setColor(QPalette::ToolTipText, QColor(220, 220, 220));
    dark.setColor(QPalette::Text, QColor(220, 220, 220));
    dark.setColor(QPalette::Button, QColor(60, 60, 60));
    dark.setColor(QPalette::ButtonText, QColor(220, 220, 220));
    dark.setColor(QPalette::BrightText, Qt::red);
    dark.setColor(QPalette::Highlight, QColor(42, 130, 218));
    dark.setColor(QPalette::HighlightedText, Qt::black);
    app.setPalette(dark);

    std::cout << "========================================\n"
              << "       Face Access Control System\n       "
              << "========================================\n\n";

    bool calibrateMode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--calibrate") {
            calibrateMode = true;
            std::cout << "[main] Calibration mode. Raw similarity scores will be printed to stdout.\n\n";
        }
    }

    fac::MainWindow window(nullptr, calibrateMode);
    window.show();

    return app.exec();
}
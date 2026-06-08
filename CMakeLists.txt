cmake_minimum_required(VERSION 3.16)
project(FaceAccessControl VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTOUIC ON)
set(CMAKE_AUTORCC ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc videoio highgui dnn calib3d)
find_package(Qt6 REQUIRED COMPONENTS Core Gui Widgets)

find_package(SQLite3 QUIET)
if(NOT SQLite3_FOUND)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(SQLITE3 REQUIRED sqlite3)
    set(SQLite3_INCLUDE_DIRS ${SQLITE3_INCLUDE_DIRS})
    set(SQLite3_LIBRARIES    ${SQLITE3_LIBRARIES})
endif()

set(SOURCES
    src/main.cpp
    src/camera/Camera.cpp
    src/detection/FaceDetector.cpp
    src/alignment/FaceAligner.cpp
    src/antispoofing/AntiSpoofing.cpp
    src/recognition/FaceRecognizer.cpp
    src/database/Database.cpp
    src/decision/AccessDecision.cpp
    src/enrolment/Enroller.cpp
    src/alerts/AlertManager.cpp
    src/gui/MainWindow.cpp
)

add_executable(${PROJECT_NAME} ${SOURCES})

target_include_directories(${PROJECT_NAME} PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${SQLite3_INCLUDE_DIRS}
    ${CMAKE_SOURCE_DIR}/src
)

target_link_libraries(${PROJECT_NAME} PRIVATE
    ${OpenCV_LIBS}
    ${SQLite3_LIBRARIES}
    Qt6::Core
    Qt6::Gui
    Qt6::Widgets
)

if(MSVC)
    target_compile_options(${PROJECT_NAME} PRIVATE /W4)
else()
    target_compile_options(${PROJECT_NAME} PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        ${CMAKE_SOURCE_DIR}/models
        $<TARGET_FILE_DIR:${PROJECT_NAME}>/models
    COMMENT "Copying models directory...")

message(STATUS "")
message(STATUS "=== FaceAccessControl build configuration ===")
message(STATUS "  Build type : ${CMAKE_BUILD_TYPE}")
message(STATUS "  C++ std    : ${CMAKE_CXX_STANDARD}")
message(STATUS "  OpenCV     : ${OpenCV_VERSION}")
message(STATUS "  Qt         : ${Qt6_VERSION}")
message(STATUS "=============================================")
message(STATUS "")
#pragma once

#include <opencv2/core.hpp>
#include <string>
#include <vector>
#include <optional>
#include <chrono>

struct sqlite3;

namespace fac {

struct User {
    int id{-1};
    std::string name;
    std::vector<cv::Mat> embeddings;
    bool hasAccess{true};
};

struct AccessEvent {
    int userId{-1};
    std::string userName;
    std::string status;
    float score{0.f};
    std::string timestamp;
};

class Database {
public:
    explicit Database(const std::string& path = "access_control.db");
    ~Database();

    Database(const Database&) = delete;
    Database& operator=(const Database&) = delete;

    [[nodiscard]] bool isOpen() const { return db_ != nullptr; }

    int addUser(const std::string& name, const cv::Mat& embedding);

    bool addEmbedding(int userId, const cv::Mat& embedding);

    bool deleteUser(int userId);

    [[nodiscard]] std::optional<User> findUserById(int id) const;
    [[nodiscard]] std::optional<User> findUserByName(const std::string& name) const;
    [[nodiscard]] std::vector<User> allUsers() const;

    bool logAccess(int userId, const std::string& userName, const std::string& status, float score);

    [[nodiscard]] std::vector<AccessEvent> recentEvents(int limit = 20) const;

    bool exportCsv(const std::string& path) const;

private:
    sqlite3* db_{nullptr};
    std::string path_;

    bool createTables();

    static std::vector<uint8_t> embeddingToBlob(const cv::Mat& embedding);
    static cv::Mat blobToEmbedding(const void* data, int bytes);

    bool exec(const std::string& sql) const;
    std::string currentTimestamp() const;
};

}
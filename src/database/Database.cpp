#include "Database.h"

#include <sqlite3.h>
#include <iostream>
#include <fstream>
#include <cstring>
#include <ctime>
#include <sstream>

namespace fac {

Database::Database(const std::string& path) : path_(path) {
    int rc = sqlite3_open(path_.c_str(), &db_);
    if (rc != SQLITE_OK) {
        std::cerr << "[Database] Cannot open: " << sqlite3_errmsg(db_) << "\n";
        sqlite3_close(db_);
        db_ = nullptr;
        return;
    }

    exec("PRAGMA journal_mode=WAL;");
    exec("PRAGMA foreign_keys=ON;");

    if (!createTables()) {
        std::cerr << "[Database] Failed to create tables.\n";
    } else {
        std::cout << "[Database] Opened: " << path_ << "\n";
    }
}

Database::~Database() {
    if (db_) {
        sqlite3_close(db_);
        db_ = nullptr;
    }
}

bool Database::createTables() {
    const std::string sql = R"(
        CREATE TABLE IF NOT EXISTS users (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            name       TEXT    NOT NULL UNIQUE,
            has_access INTEGER NOT NULL DEFAULT 1
        );

        CREATE TABLE IF NOT EXISTS embeddings (
            id      INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            data    BLOB    NOT NULL
        );

        CREATE TABLE IF NOT EXISTS access_log (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id   INTEGER,
            user_name TEXT    NOT NULL,
            status    TEXT    NOT NULL DEFAULT 'unknown',
            score     REAL    NOT NULL DEFAULT 0,
            timestamp TEXT    NOT NULL
        );
    )";

    if (!exec(sql))
        return false;

    exec("ALTER TABLE access_log ADD COLUMN status TEXT DEFAULT 'unknown';");

    return true;
}

int Database::addUser(const std::string& name, const cv::Mat& embedding) {
    if (!db_)
        return -1;

    sqlite3_stmt* stmt = nullptr;
    const char* sql = "INSERT INTO users (name, has_access) VALUES (?, 1);";

    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        std::cerr << "[Database] addUser prepare failed: " << sqlite3_errmsg(db_) << "\n";
        return -1;
    }
    sqlite3_bind_text(stmt, 1, name.c_str(), -1, SQLITE_STATIC);

    int userId = -1;
    if (sqlite3_step(stmt) == SQLITE_DONE) {
        userId = static_cast<int>(sqlite3_last_insert_rowid(db_));
    } else {
        std::cerr << "[Database] addUser step failed: " << sqlite3_errmsg(db_) << "\n";
    }
    sqlite3_finalize(stmt);

    if (userId < 0)
        return -1;

    if (!addEmbedding(userId, embedding))
        return -1;

    std::cout << "[Database] Added user '" << name << "' with id=" << userId << "\n";
    return userId;
}

bool Database::addEmbedding(int userId, const cv::Mat& embedding) {
    if (!db_ || embedding.empty())
        return false;

    auto blob = embeddingToBlob(embedding);

    sqlite3_stmt* stmt = nullptr;
    const char* sql = "INSERT INTO embeddings (user_id, data) VALUES (?, ?);";

    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK)
        return false;

    sqlite3_bind_int(stmt, 1, userId);
    sqlite3_bind_blob(stmt, 2, blob.data(), static_cast<int>(blob.size()), SQLITE_TRANSIENT);

    bool ok = (sqlite3_step(stmt) == SQLITE_DONE);
    sqlite3_finalize(stmt);
    return ok;
}

bool Database::deleteUser(int userId) {
    if (!db_)
        return false;

    sqlite3_stmt* stmt = nullptr;
    const char* sql = "DELETE FROM users WHERE id = ?;";

    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK)
        return false;

    sqlite3_bind_int(stmt, 1, userId);
    bool ok = (sqlite3_step(stmt) == SQLITE_DONE);
    sqlite3_finalize(stmt);
    return ok;
}

std::optional<User> Database::findUserById(int id) const {
    if (!db_)
        return std::nullopt;

    sqlite3_stmt* stmt = nullptr;
    const char* sql = "SELECT id, name, has_access FROM users WHERE id = ?;";

    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK)
        return std::nullopt;

    sqlite3_bind_int(stmt, 1, id);

    std::optional<User> result;
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        User u;
        u.id = sqlite3_column_int(stmt, 0);
        u.name = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 1));
        u.hasAccess = sqlite3_column_int(stmt, 2) != 0;
        result = std::move(u);
    }
    sqlite3_finalize(stmt);
    if (!result)
        return std::nullopt;

    const char* eSql = "SELECT data FROM embeddings WHERE user_id = ?;";
    if (sqlite3_prepare_v2(db_, eSql, -1, &stmt, nullptr) == SQLITE_OK) {
        sqlite3_bind_int(stmt, 1, result->id);
        while (sqlite3_step(stmt) == SQLITE_ROW) {
            const void* data = sqlite3_column_blob(stmt, 0);
            int bytes = sqlite3_column_bytes(stmt, 0);
            cv::Mat emb = blobToEmbedding(data, bytes);
            if (!emb.empty())
                result->embeddings.push_back(emb);
        }
        sqlite3_finalize(stmt);
    }

    return result;
}

std::optional<User> Database::findUserByName(const std::string& name) const {
    if (!db_)
        return std::nullopt;

    sqlite3_stmt* stmt = nullptr;
    const char* sql = "SELECT id FROM users WHERE name = ?;";

    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK)
        return std::nullopt;

    sqlite3_bind_text(stmt, 1, name.c_str(), -1, SQLITE_STATIC);

    int id = -1;
    if (sqlite3_step(stmt) == SQLITE_ROW)
        id = sqlite3_column_int(stmt, 0);
    sqlite3_finalize(stmt);

    if (id < 0)
        return std::nullopt;
    return findUserById(id);
}

std::vector<User> Database::allUsers() const {
    std::vector<User> users;
    if (!db_)
        return users;

    sqlite3_stmt* stmt = nullptr;
    const char* sql = "SELECT id FROM users ORDER BY id;";

    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK)
        return users;

    while (sqlite3_step(stmt) == SQLITE_ROW) {
        int id = sqlite3_column_int(stmt, 0);
        if (auto u = findUserById(id))
            users.push_back(std::move(*u));
    }
    sqlite3_finalize(stmt);
    return users;
}

bool Database::logAccess(int userId, const std::string& userName, const std::string& status,
    float score) {
    if (!db_)
        return false;

    sqlite3_stmt* stmt = nullptr;
    const char* sql = "INSERT INTO access_log (user_id, user_name, status, score, timestamp)"
                      " VALUES (?, ?, ?, ?, ?);";

    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK)
        return false;

    std::string ts = currentTimestamp();
    sqlite3_bind_int(stmt, 1, userId);
    sqlite3_bind_text(stmt, 2, userName.c_str(), -1, SQLITE_STATIC);
    sqlite3_bind_text(stmt, 3, status.c_str(), -1, SQLITE_STATIC);
    sqlite3_bind_double(stmt, 4, static_cast<double>(score));
    sqlite3_bind_text(stmt, 5, ts.c_str(), -1, SQLITE_STATIC);

    bool ok = (sqlite3_step(stmt) == SQLITE_DONE);
    sqlite3_finalize(stmt);
    return ok;
}

std::vector<AccessEvent> Database::recentEvents(int limit) const {
    std::vector<AccessEvent> events;
    if (!db_)
        return events;

    sqlite3_stmt* stmt = nullptr;
    const char* sql = "SELECT user_id, user_name, status, score, timestamp"
                      " FROM access_log ORDER BY id DESC LIMIT ?;";

    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK)
        return events;

    sqlite3_bind_int(stmt, 1, limit);
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        AccessEvent e;
        e.userId = sqlite3_column_int(stmt, 0);
        e.userName = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 1));
        e.status = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 2));
        e.score = static_cast<float>(sqlite3_column_double(stmt, 3));
        e.timestamp = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 4));
        events.push_back(std::move(e));
    }
    sqlite3_finalize(stmt);
    return events;
}

bool Database::exportCsv(const std::string& path) const {
    if (!db_)
        return false;

    std::ofstream file(path);
    if (!file.is_open()) {
        std::cerr << "[Database] Cannot open CSV path: " << path << "\n";
        return false;
    }

    file << "id,timestamp,user_id,user_name,status,score\n";

    sqlite3_stmt* stmt = nullptr;
    const char* sql = "SELECT id, timestamp, user_id, user_name, status, score"
                      " FROM access_log ORDER BY id ASC;";

    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK)
        return false;

    while (sqlite3_step(stmt) == SQLITE_ROW) {
        int id = sqlite3_column_int(stmt, 0);
        const char* ts = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 1));
        int userId = sqlite3_column_int(stmt, 2);
        const char* userName = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 3));
        const char* status = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 4));
        double score = sqlite3_column_double(stmt, 5);

        file << id << "," << (ts ? ts : "") << "," << userId << "," << (userName ? userName : "")
             << "," << (status ? status : "") << "," << score << "\n";
    }
    sqlite3_finalize(stmt);

    std::cout << "[Database] CSV exported to: " << path << "\n";
    return true;
}

std::vector<uint8_t> Database::embeddingToBlob(const cv::Mat& embedding) {

    cv::Mat flat = embedding.reshape(1, 1);
    const size_t bytes = flat.total() * flat.elemSize();
    std::vector<uint8_t> blob(bytes);
    std::memcpy(blob.data(), flat.ptr<float>(), bytes);
    return blob;
}

cv::Mat Database::blobToEmbedding(const void* data, int bytes) {
    if (!data || bytes <= 0)
        return {};
    const int count = bytes / static_cast<int>(sizeof(float));
    cv::Mat embedding(1, count, CV_32F);
    std::memcpy(embedding.ptr<float>(), data, bytes);
    return embedding;
}

bool Database::exec(const std::string& sql) const {
    char* errMsg = nullptr;
    int rc = sqlite3_exec(db_, sql.c_str(), nullptr, nullptr, &errMsg);
    if (rc != SQLITE_OK) {
        std::cerr << "[Database] SQL error: " << errMsg << "\n";
        sqlite3_free(errMsg);
        return false;
    }
    return true;
}

std::string Database::currentTimestamp() const {
    std::time_t t = std::time(nullptr);
    std::tm* tm = std::localtime(&t);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", tm);
    return buf;
}

}
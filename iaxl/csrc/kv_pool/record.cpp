// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "kv_pool.h"
#include "task_queue.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <iostream>
#include <limits>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <sqlite3.h>

#define SQLITE_CHECK(call)                                                                         \
    do {                                                                                           \
        int rc_ = (call);                                                                          \
        if (rc_ != SQLITE_OK) {                                                                    \
            fprintf(stderr, "SQLite error %s:%d: %s returned %d\n", __FILE__, __LINE__, #call,     \
                    rc_);                                                                          \
            abort();                                                                               \
        }                                                                                          \
    } while (0)

#define SQLITE_CHECK_DONE(call)                                                                    \
    do {                                                                                           \
        int rc_ = (call);                                                                          \
        if (rc_ != SQLITE_DONE) {                                                                  \
            fprintf(stderr, "SQLite error %s:%d: %s returned %d\n", __FILE__, __LINE__, #call,     \
                    rc_);                                                                          \
            abort();                                                                               \
        }                                                                                          \
    } while (0)

namespace kv_pool {

namespace {

double now_seconds() {
    // Wall clock: comparable with Python time.time() and across restarts.
    auto now = std::chrono::system_clock::now();
    return std::chrono::duration<double>(now.time_since_epoch()).count();
}

// Rows of one batch get strictly increasing timestamps (1 us apart, ~4 double ulps at epoch
// scale) so that Record::evict's timestamp cut can stop inside a batch instead of taking all of it.
constexpr double kRowStep = 1e-6;

} // namespace

class Record::Impl {
  public:
    Impl(const std::string &sqlite_path, bool cleanup_unpersisted)
        : sqlite_path_(sqlite_path), db_(nullptr), read_db_(nullptr), stmt_(nullptr),
          touch_stmt_(nullptr), has_stmt_(nullptr), has_stmt_db_(nullptr), persisted_stmt_(nullptr),
          persisted_stmt_db_(nullptr), queue_("TZ-REC") {

        int rc = sqlite3_open(sqlite_path_.c_str(), &db_);
        if (rc != SQLITE_OK) {
            std::string err = "[Record] Failed to open SQLite: " + std::string(sqlite3_errmsg(db_));
            throw std::runtime_error(err);
        }

        SQLITE_CHECK(sqlite3_exec(db_, "PRAGMA journal_mode=WAL", nullptr, nullptr, nullptr));
        SQLITE_CHECK(sqlite3_exec(db_, "PRAGMA synchronous=OFF", nullptr, nullptr, nullptr));
        SQLITE_CHECK(sqlite3_exec(db_, "PRAGMA cache_size=-1048576", nullptr, nullptr, nullptr));
        SQLITE_CHECK(sqlite3_exec(db_, "PRAGMA temp_store=MEMORY", nullptr, nullptr, nullptr));
        SQLITE_CHECK(sqlite3_exec(db_, "PRAGMA mmap_size=1073741824", nullptr, nullptr, nullptr));
        sqlite3_busy_timeout(db_, 60000);

        const char *create_sql = "CREATE TABLE IF NOT EXISTS chunks ("
                                 "  chunk_label TEXT PRIMARY KEY,"
                                 "  last_access REAL,"
                                 "  persisted INTEGER DEFAULT 0"
                                 ");"
                                 "CREATE INDEX IF NOT EXISTS chunks_lru ON chunks(last_access)";
        rc = sqlite3_exec(db_, create_sql, nullptr, nullptr, nullptr);
        if (rc != SQLITE_OK) {
            std::string err =
                "[Record] Failed to create table: " + std::string(sqlite3_errmsg(db_));
            sqlite3_close(db_);
            throw std::runtime_error(err);
        }

        if (cleanup_unpersisted) {
            int changes_before = sqlite3_total_changes(db_);
            SQLITE_CHECK(sqlite3_exec(db_, "DELETE FROM chunks WHERE persisted = 0", nullptr,
                                      nullptr, nullptr));
            int deleted = sqlite3_total_changes(db_) - changes_before;
            if (deleted > 0) {
                std::cerr << "[Record] Cleaned up " << deleted
                          << " unpersisted records from previous run" << std::endl;
            }
        }

        const char *insert_sql =
            "INSERT OR REPLACE INTO chunks (chunk_label, last_access, persisted) VALUES (?, ?, 0)";
        SQLITE_CHECK(sqlite3_prepare_v2(db_, insert_sql, -1, &stmt_, nullptr));

        const char *touch_sql = "UPDATE chunks SET last_access = ? WHERE chunk_label = ?";
        SQLITE_CHECK(sqlite3_prepare_v2(db_, touch_sql, -1, &touch_stmt_, nullptr));

        const char *has_sql = "SELECT 1 FROM chunks WHERE chunk_label = ?";
        SQLITE_CHECK(sqlite3_prepare_v2(db_, has_sql, -1, &has_stmt_db_, nullptr));

        const char *persisted_sql = "SELECT persisted FROM chunks WHERE chunk_label = ?";
        SQLITE_CHECK(sqlite3_prepare_v2(db_, persisted_sql, -1, &persisted_stmt_db_, nullptr));

        if (sqlite_path_ != ":memory:") {
            int read_rc = sqlite3_open_v2(sqlite_path_.c_str(), &read_db_, SQLITE_OPEN_READONLY,
                                          nullptr);
            if (read_rc == SQLITE_OK && read_db_) {
                SQLITE_CHECK(sqlite3_exec(read_db_, "PRAGMA query_only=ON", nullptr, nullptr, nullptr));
                SQLITE_CHECK(
                    sqlite3_exec(read_db_, "PRAGMA cache_size=-1048576", nullptr, nullptr, nullptr));
                SQLITE_CHECK(
                    sqlite3_exec(read_db_, "PRAGMA mmap_size=1073741824", nullptr, nullptr, nullptr));
                sqlite3_busy_timeout(read_db_, 60000);
                SQLITE_CHECK(sqlite3_prepare_v2(read_db_, has_sql, -1, &has_stmt_, nullptr));
                SQLITE_CHECK(
                    sqlite3_prepare_v2(read_db_, persisted_sql, -1, &persisted_stmt_, nullptr));
            } else if (read_db_) {
                sqlite3_close(read_db_);
                read_db_ = nullptr;
            }
        }

        queue_.init();
    }

    ~Impl() { shutdown(); }

    void submit(const std::string &label, const std::vector<std::string> &chunk_labels) {
        if (chunk_labels.empty())
            return;
        std::lock_guard<std::mutex> lock(operation_mutex_);
        auto group_keys = make_group_keys(label, chunk_labels);

        structural_pending_.fetch_add(1, std::memory_order_release);
        std::future<void> future;
        try {
            future = queue_.submit([this, group_keys = std::move(group_keys)]() {
                struct PendingGuard {
                    std::atomic<uint64_t> *counter;
                    ~PendingGuard() { counter->fetch_sub(1, std::memory_order_release); }
                } guard{&structural_pending_};

                double current_time = now_seconds();

                SQLITE_CHECK(sqlite3_exec(db_, "BEGIN TRANSACTION", nullptr, nullptr, nullptr));

                for (size_t j = 0; j < group_keys.size(); j++) {
                    sqlite3_reset(stmt_);
                    SQLITE_CHECK(sqlite3_bind_text(stmt_, 1, group_keys[j].data(),
                                                   static_cast<int>(group_keys[j].size()),
                                                   SQLITE_STATIC));
                    SQLITE_CHECK(sqlite3_bind_double(stmt_, 2, current_time + j * kRowStep));

                    SQLITE_CHECK_DONE(sqlite3_step(stmt_));
                }
                sqlite3_reset(stmt_);

                SQLITE_CHECK(sqlite3_exec(db_, "COMMIT", nullptr, nullptr, nullptr));
            });
        } catch (...) {
            structural_pending_.fetch_sub(1, std::memory_order_release);
            throw;
        }

        track_future_locked(std::move(future));
    }

    // Async like submit(); rows that do not exist are left alone.
    void touch(const std::string &label, const std::vector<std::string> &chunk_labels) {
        if (chunk_labels.empty())
            return;
        std::lock_guard<std::mutex> lock(operation_mutex_);
        submit_touch_group_keys_locked(make_group_keys(label, chunk_labels));
    }

    // Rows with last_access > after are DDR-resident; returns the evicted group keys and the new cut.
    // Up to max_count rows older than `before` (the lease); if fewer than min_count qualify, the
    // oldest rows are taken regardless of `before` until min_count is reached.
    std::pair<std::vector<std::string>, double> evict(double after, double before, size_t max_count,
                                                      size_t min_count) {
        std::lock_guard<std::mutex> lock(operation_mutex_);
        sync_locked();
        assert(db_ && "[Record] db_ must not be null");

        // Rows sharing the cut timestamp are selected together (see kvstore.py evicted_until);
        // submit/touch keep timestamps distinct within a batch so this is the rare case.
        const char *until_sql = "SELECT MAX(last_access) FROM "
                                "(SELECT last_access FROM chunks "
                                " WHERE last_access > ? AND last_access < ? "
                                " ORDER BY last_access LIMIT ?)";
        const char *select_sql =
            "SELECT chunk_label FROM chunks WHERE last_access > ? AND last_access <= ?";
        const char *delete_sql = "DELETE FROM chunks "
                                 "WHERE last_access > ? AND last_access <= ? AND persisted = 0";

        SQLITE_CHECK(sqlite3_exec(db_, "BEGIN IMMEDIATE", nullptr, nullptr, nullptr));

        auto cut = [&](double upper, size_t limit) {
            sqlite3_stmt *stmt = nullptr;
            SQLITE_CHECK(sqlite3_prepare_v2(db_, until_sql, -1, &stmt, nullptr));
            sqlite3_bind_double(stmt, 1, after);
            sqlite3_bind_double(stmt, 2, upper);
            sqlite3_bind_int64(stmt, 3, (sqlite3_int64)limit);
            double until = after;
            if (sqlite3_step(stmt) == SQLITE_ROW && sqlite3_column_type(stmt, 0) != SQLITE_NULL) {
                until = sqlite3_column_double(stmt, 0);
            }
            sqlite3_finalize(stmt);
            return until;
        };

        double until = cut(before, max_count);
        if (min_count > 0) {
            // Sorted by last_access, the leased rows are a prefix: when fewer than min_count rows
            // are past the lease, the min_count-th oldest row (lease ignored) lies beyond `until`.
            until = std::max(until, cut(std::numeric_limits<double>::max(),
                                        std::min(min_count, max_count)));
        }

        std::vector<std::string> keys;
        sqlite3_stmt *stmt = nullptr;
        if (until > after) {
            SQLITE_CHECK(sqlite3_prepare_v2(db_, select_sql, -1, &stmt, nullptr));
            sqlite3_bind_double(stmt, 1, after);
            sqlite3_bind_double(stmt, 2, until);
            while (sqlite3_step(stmt) == SQLITE_ROW) {
                const char *text = (const char *)sqlite3_column_text(stmt, 0);
                if (text)
                    keys.emplace_back(text);
            }
            sqlite3_finalize(stmt);

            SQLITE_CHECK(sqlite3_prepare_v2(db_, delete_sql, -1, &stmt, nullptr));
            sqlite3_bind_double(stmt, 1, after);
            sqlite3_bind_double(stmt, 2, until);
            SQLITE_CHECK_DONE(sqlite3_step(stmt));
            sqlite3_finalize(stmt);
        }

        SQLITE_CHECK(sqlite3_exec(db_, "COMMIT", nullptr, nullptr, nullptr));
        return {std::move(keys), until};
    }

    void mark_persisted(const std::vector<std::string> &chunk_labels) {
        if (chunk_labels.empty())
            return;
        std::lock_guard<std::mutex> lock(operation_mutex_);

        auto future = queue_.submit([this, chunk_labels = chunk_labels]() {
            SQLITE_CHECK(sqlite3_exec(db_, "PRAGMA synchronous=NORMAL", nullptr, nullptr, nullptr));

            sqlite3_stmt *update_stmt = nullptr;
            const char *update_sql = "UPDATE chunks SET persisted = 1 WHERE chunk_label = ?";

            SQLITE_CHECK(sqlite3_prepare_v2(db_, update_sql, -1, &update_stmt, nullptr));
            SQLITE_CHECK(sqlite3_exec(db_, "BEGIN TRANSACTION", nullptr, nullptr, nullptr));

            for (const auto &gk : chunk_labels) {
                sqlite3_reset(update_stmt);
                sqlite3_bind_text(update_stmt, 1, gk.c_str(), -1, SQLITE_TRANSIENT);

                SQLITE_CHECK_DONE(sqlite3_step(update_stmt));
            }

            SQLITE_CHECK(sqlite3_exec(db_, "COMMIT", nullptr, nullptr, nullptr));
            sqlite3_finalize(update_stmt);

            SQLITE_CHECK(sqlite3_exec(db_, "PRAGMA synchronous=OFF", nullptr, nullptr, nullptr));
        });

        track_future_locked(std::move(future));
        sync_locked();
    }

    void remove(const std::vector<std::string> &chunk_labels) {
        if (chunk_labels.empty())
            return;
        std::lock_guard<std::mutex> lock(operation_mutex_);

        auto future = queue_.submit([this, chunk_labels]() {
            sqlite3_stmt *delete_stmt = nullptr;
            const char *delete_sql = "DELETE FROM chunks WHERE chunk_label = ?";

            SQLITE_CHECK(sqlite3_prepare_v2(db_, delete_sql, -1, &delete_stmt, nullptr));
            SQLITE_CHECK(sqlite3_exec(db_, "BEGIN TRANSACTION", nullptr, nullptr, nullptr));

            for (const auto &label : chunk_labels) {
                sqlite3_reset(delete_stmt);
                sqlite3_bind_text(delete_stmt, 1, label.c_str(), -1, SQLITE_TRANSIENT);

                SQLITE_CHECK_DONE(sqlite3_step(delete_stmt));
            }

            SQLITE_CHECK(sqlite3_exec(db_, "COMMIT", nullptr, nullptr, nullptr));
            sqlite3_finalize(delete_stmt);
        });

        track_future_locked(std::move(future));
        sync_locked();
    }

    std::vector<bool> is_persisted(const std::vector<std::string> &chunk_labels) {
        std::lock_guard<std::mutex> lock(operation_mutex_);
        if (!read_db_ || structural_pending_.load(std::memory_order_acquire) > 0)
            sync_locked();
        assert(db_ && "[Record] db_ must not be null");

        const size_t n = chunk_labels.size();
        std::vector<bool> results(n, false);
        if (n == 0)
            return results;

        sqlite3 *query_db = read_db_ ? read_db_ : db_;
        sqlite3_stmt *query_stmt = read_db_ ? persisted_stmt_ : persisted_stmt_db_;

        SQLITE_CHECK(sqlite3_exec(query_db, "BEGIN", nullptr, nullptr, nullptr));
        for (size_t i = 0; i < n; ++i) {
            sqlite3_reset(query_stmt);
            SQLITE_CHECK(sqlite3_bind_text(query_stmt, 1, chunk_labels[i].data(),
                                           static_cast<int>(chunk_labels[i].size()), SQLITE_STATIC));
            int rc = sqlite3_step(query_stmt);
            if (rc == SQLITE_ROW) {
                results[i] = (sqlite3_column_int(query_stmt, 0) == 1);
            } else {
                SQLITE_CHECK_DONE(rc);
            }
        }
        sqlite3_reset(query_stmt);
        SQLITE_CHECK(sqlite3_exec(query_db, "COMMIT", nullptr, nullptr, nullptr));

        return results;
    }

    void sync() {
        std::lock_guard<std::mutex> lock(operation_mutex_);
        sync_locked();
    }

    std::vector<bool> has(const std::string &label, const std::vector<std::string> &chunk_labels) {
        return query_existence(label, chunk_labels, false);
    }

    std::vector<bool> has_and_touch(const std::string &label,
                                    const std::vector<std::string> &chunk_labels) {
        return query_existence(label, chunk_labels, true);
    }

    void shutdown() {
        std::lock_guard<std::mutex> lock(operation_mutex_);
        if (!db_)
            return;

        sync_locked();
        queue_.shutdown();

        if (has_stmt_) {
            sqlite3_finalize(has_stmt_);
            has_stmt_ = nullptr;
        }
        if (persisted_stmt_) {
            sqlite3_finalize(persisted_stmt_);
            persisted_stmt_ = nullptr;
        }
        if (read_db_) {
            sqlite3_close(read_db_);
            read_db_ = nullptr;
        }

        if (has_stmt_db_) {
            sqlite3_finalize(has_stmt_db_);
            has_stmt_db_ = nullptr;
        }
        if (persisted_stmt_db_) {
            sqlite3_finalize(persisted_stmt_db_);
            persisted_stmt_db_ = nullptr;
        }
        if (touch_stmt_) {
            sqlite3_finalize(touch_stmt_);
            touch_stmt_ = nullptr;
        }
        if (stmt_) {
            sqlite3_finalize(stmt_);
            stmt_ = nullptr;
        }

        if (db_) {
            sqlite3_close(db_);
            db_ = nullptr;
        }
    }

    size_t pending_count() const {
        std::lock_guard<std::mutex> lock(operation_mutex_);
        return futures_.size();
    }

  private:
    void submit_touch_group_keys_locked(std::vector<std::string> group_keys) {
        if (group_keys.empty())
            return;
        auto future = queue_.submit([this, group_keys = std::move(group_keys)]() {
            const double now = now_seconds();
            SQLITE_CHECK(sqlite3_exec(db_, "BEGIN IMMEDIATE", nullptr, nullptr, nullptr));
            for (size_t j = 0; j < group_keys.size(); j++) {
                sqlite3_reset(touch_stmt_);
                SQLITE_CHECK(sqlite3_bind_double(touch_stmt_, 1, now + j * kRowStep));
                SQLITE_CHECK(sqlite3_bind_text(touch_stmt_, 2, group_keys[j].data(),
                                               static_cast<int>(group_keys[j].size()),
                                               SQLITE_STATIC));
                SQLITE_CHECK_DONE(sqlite3_step(touch_stmt_));
            }
            sqlite3_reset(touch_stmt_);
            SQLITE_CHECK(sqlite3_exec(db_, "COMMIT", nullptr, nullptr, nullptr));
        });
        track_future_locked(std::move(future));
    }

    std::vector<bool> query_existence(const std::string &label,
                                      const std::vector<std::string> &chunk_labels,
                                      bool touch_hits) {
        std::lock_guard<std::mutex> lock(operation_mutex_);
        if (!read_db_ || structural_pending_.load(std::memory_order_acquire) > 0)
            sync_locked();
        assert(db_ && "[Record] db_ must not be null");

        const size_t n = chunk_labels.size();
        std::vector<bool> results(n, false);
        if (n == 0)
            return results;

        validate_label_component(label);
        std::string group_key = label + LABEL_SEP;
        const size_t prefix = group_key.size();

        std::vector<std::string> hit_group_keys;
        if (touch_hits)
            hit_group_keys.reserve(n);

        sqlite3 *query_db = read_db_ ? read_db_ : db_;
        sqlite3_stmt *query_stmt = read_db_ ? has_stmt_ : has_stmt_db_;

        SQLITE_CHECK(sqlite3_exec(query_db, "BEGIN", nullptr, nullptr, nullptr));
        for (size_t i = 0; i < n; ++i) {
            validate_label_component(chunk_labels[i]);
            group_key.resize(prefix);
            group_key.append(chunk_labels[i]);
            sqlite3_reset(query_stmt);
            SQLITE_CHECK(sqlite3_bind_text(query_stmt, 1, group_key.data(),
                                           static_cast<int>(group_key.size()), SQLITE_STATIC));
            int rc = sqlite3_step(query_stmt);
            if (rc == SQLITE_ROW) {
                results[i] = true;
                if (touch_hits)
                    hit_group_keys.push_back(group_key);
            } else {
                SQLITE_CHECK_DONE(rc);
            }
        }
        sqlite3_reset(query_stmt);
        SQLITE_CHECK(sqlite3_exec(query_db, "COMMIT", nullptr, nullptr, nullptr));

        if (touch_hits && !hit_group_keys.empty())
            submit_touch_group_keys_locked(std::move(hit_group_keys));

        return results;
    }

    void sync_locked() {
        std::list<std::future<void>> futures_copy = std::move(futures_);
        futures_.clear();

        std::exception_ptr first_error;
        for (auto &future : futures_copy) {
            if (!future.valid())
                continue;
            try {
                future.get();
            } catch (...) {
                if (!first_error)
                    first_error = std::current_exception();
            }
        }
        if (first_error)
            std::rethrow_exception(first_error);
    }

    void track_future_locked(std::future<void> future) {
        futures_.push_back(std::move(future));

        std::exception_ptr first_error;
        for (auto it = futures_.begin(); it != futures_.end();) {
            if (it->wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
                ++it;
                continue;
            }
            try {
                it->get();
            } catch (...) {
                if (!first_error)
                    first_error = std::current_exception();
            }
            it = futures_.erase(it);
        }
        if (first_error)
            std::rethrow_exception(first_error);
    }

    std::string sqlite_path_;
    sqlite3 *db_;
    sqlite3 *read_db_;
    sqlite3_stmt *stmt_;
    sqlite3_stmt *touch_stmt_;
    sqlite3_stmt *has_stmt_;
    sqlite3_stmt *has_stmt_db_;
    sqlite3_stmt *persisted_stmt_;
    sqlite3_stmt *persisted_stmt_db_;
    TaskQueue queue_;

    mutable std::mutex operation_mutex_;
    std::list<std::future<void>> futures_;
    std::atomic<uint64_t> structural_pending_{0};
};

Record::Record(const std::string &sqlite_path, bool cleanup_unpersisted)
    : impl_(std::make_unique<Impl>(sqlite_path, cleanup_unpersisted)) {}

Record::~Record() = default;

void Record::submit(const std::string &label, const std::vector<std::string> &chunk_labels) {
    impl_->submit(label, chunk_labels);
}

void Record::touch(const std::string &label, const std::vector<std::string> &chunk_labels) {
    impl_->touch(label, chunk_labels);
}

std::pair<std::vector<std::string>, double> Record::evict(double after, double before,
                                                          size_t max_count, size_t min_count) {
    return impl_->evict(after, before, max_count, min_count);
}

void Record::mark_persisted(const std::vector<std::string> &chunk_labels) {
    impl_->mark_persisted(chunk_labels);
}

void Record::remove(const std::vector<std::string> &chunk_labels) { impl_->remove(chunk_labels); }

std::vector<bool> Record::is_persisted(const std::vector<std::string> &chunk_labels) {
    return impl_->is_persisted(chunk_labels);
}

void Record::sync() { impl_->sync(); }

std::vector<bool> Record::has(const std::string &label,
                              const std::vector<std::string> &chunk_labels) {
    return impl_->has(label, chunk_labels);
}

std::vector<bool> Record::has_and_touch(const std::string &label,
                                        const std::vector<std::string> &chunk_labels) {
    return impl_->has_and_touch(label, chunk_labels);
}

void Record::shutdown() { impl_->shutdown(); }

size_t Record::pending_count() const { return impl_->pending_count(); }

} // namespace kv_pool

// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Times the scheduler's existence query on a 100,000-row Record, 2,000 chunks per query.
// -DBENCH_UPSTREAM: the Record has no has_and_touch(); has() followed by touch() is timed instead.

#include "kv_pool.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace {

constexpr size_t kSeededRows = 100000;
constexpr size_t kChunksPerQuery = 2000;
constexpr size_t kRounds = 10;
const std::string kLabel = "kv";

struct Query {
    const char *hit_rate;
    std::vector<std::string> hashes;
    size_t existing_count;
};

std::vector<std::string> make_hashes(const std::string &prefix, size_t count) {
    std::vector<std::string> hashes;
    hashes.reserve(count);
    for (size_t index = 0; index < count; index++) {
        uint64_t state = std::hash<std::string>{}(prefix + "#" + std::to_string(index));
        char hex[65];
        for (int part = 0; part < 4; part++) {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            std::snprintf(hex + part * 16, 17, "%016llx", static_cast<unsigned long long>(state));
        }
        hashes.emplace_back(hex, 64);
    }
    return hashes;
}

double elapsed_ms(std::chrono::steady_clock::time_point start) {
    auto elapsed = std::chrono::steady_clock::now() - start;
    return std::chrono::duration<double, std::milli>(elapsed).count();
}

void print_stats(const char *what, const char *hit_rate, std::vector<double> samples_ms) {
    double sum = 0;
    for (double sample_ms : samples_ms)
        sum += sample_ms;
    std::sort(samples_ms.begin(), samples_ms.end());
    const size_t count = samples_ms.size();
    const double median = (samples_ms[(count - 1) / 2] + samples_ms[count / 2]) / 2;
    std::printf("%-26s %-7s mean=%.3fms median=%.3fms (n=%zu)\n", what, hit_rate, sum / count,
                median, count);
}

bool has_expected_count(const std::vector<bool> &results, const Query &query) {
    size_t existing_count = 0;
    for (bool exists : results) {
        if (exists)
            existing_count++;
    }
    if (existing_count != query.existing_count) {
        std::fprintf(stderr, "%s: %zu chunks exist, expected %zu\n", query.hit_rate, existing_count,
                     query.existing_count);
        return false;
    }
    return true;
}

} // namespace

int main(int argc, char **argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <db_path>\n", argv[0]);
        return 2;
    }
    const std::string db_path = argv[1];

    std::vector<std::string> first_batch;
    std::vector<std::string> second_batch;
    {
        kv_pool::Record writer(db_path, true);
        for (size_t batch = 0; batch < kSeededRows / kChunksPerQuery; batch++) {
            auto hashes = make_hashes("seeded_" + std::to_string(batch), kChunksPerQuery);
            writer.submit(kLabel, hashes);
            if (batch == 0)
                first_batch = hashes;
            if (batch == 1)
                second_batch = hashes;
        }
        writer.sync();
        writer.shutdown();
    }

    const size_t hit80_existing = kChunksPerQuery * 8 / 10;
    std::vector<std::string> hit80(second_batch.begin(), second_batch.begin() + hit80_existing);
    for (const auto &hash : make_hashes("miss80", kChunksPerQuery - hit80_existing))
        hit80.push_back(hash);

    const std::vector<Query> queries = {
        {"hit100", first_batch, kChunksPerQuery},
        {"hit80", hit80, hit80_existing},
        {"hit0", make_hashes("miss0", kChunksPerQuery), 0},
    };

    kv_pool::Record record(db_path, false);
    // Untimed: the first queries after opening the Record pay for cold caches.
    for (const Query &query : queries) {
        if (!has_expected_count(record.has(kLabel, query.hashes), query))
            return 1;
    }

    for (const Query &query : queries) {
        std::vector<double> samples_ms;
        for (size_t round = 0; round < kRounds; round++) {
            auto start = std::chrono::steady_clock::now();
            std::vector<bool> results = record.has(kLabel, query.hashes);
            samples_ms.push_back(elapsed_ms(start));
            if (!has_expected_count(results, query))
                return 1;
        }
        print_stats("has only", query.hit_rate, samples_ms);
    }

    for (const Query &query : queries) {
        std::vector<double> samples_ms;
        for (size_t round = 0; round < kRounds; round++) {
            auto start = std::chrono::steady_clock::now();
#ifdef BENCH_UPSTREAM
            std::vector<bool> results = record.has(kLabel, query.hashes);
            record.touch(kLabel, query.hashes);
#else
            std::vector<bool> results = record.has_and_touch(kLabel, query.hashes);
#endif
            samples_ms.push_back(elapsed_ms(start));
            if (!has_expected_count(results, query))
                return 1;
        }
        record.sync();
        print_stats("has + touch, back to back", query.hit_rate, samples_ms);
    }

    record.shutdown();
    return 0;
}

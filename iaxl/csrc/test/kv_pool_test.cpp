// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "kv_pool.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s (%s:%d)\n", (msg), __FILE__, __LINE__);                \
            ++g_failures;                                                                          \
        } else {                                                                                   \
            std::printf("[ok]   %s\n", (msg));                                                     \
        }                                                                                          \
    } while (0)

static char *dup_buf(const std::string &s) {
    char *p = static_cast<char *>(std::malloc(s.size()));
    std::memcpy(p, s.data(), s.size());
    return p;
}

static bool buf_eq(const char *p, size_t n, const std::string &s) {
    return p != nullptr && n == s.size() && std::memcmp(p, s.data(), n) == 0;
}

int main(int argc, char **argv) {
    const std::string dir = (argc > 1) ? argv[1] : "/tmp/kv_pool_test_dir";
    const std::string db_path = (argc > 2) ? argv[2] : "/tmp/kv_pool_test.db";

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::remove(db_path.c_str());
    std::remove((db_path + "-wal").c_str());
    std::remove((db_path + "-shm").c_str());

    {
        kv_pool::Storage storage(dir);
        const std::string label = "kv:abc123:0";
        const std::string payload = "hello-storage";
        CHECK(storage.save(label, payload.data(), payload.size()), "storage.save() ok");
        auto [buf, n] = storage.load(label);
        CHECK(buf_eq(buf, n, payload), "storage.load() returns saved bytes");
        std::free(buf);
    }

    {
        kv_pool::Mem mem(0);
        const std::vector<std::string> keys = {"kv:0:k", "kv:0:v", "kv:1:k"};
        const std::string d0 = "AAAA", d1 = "BBBBBB", d2 = "CC";

        std::vector<char *> ptrs = {dup_buf(d0), dup_buf(d1), dup_buf(d2)};
        std::vector<size_t> sizes = {d0.size(), d1.size(), d2.size()};
        mem.put(keys, std::move(ptrs), sizes);

        CHECK(mem.size() == 3, "size() == 3 after put");
        CHECK(mem.group_count() == 2, "group_count() == 2 (kv:0, kv:1)");
        CHECK(mem.current_bytes() == d0.size() + d1.size() + d2.size(),
              "current_bytes() sums buffers");

        auto got = mem.get(keys);
        CHECK(buf_eq(got[0].first, got[0].second, d0), "get() key0 matches");
        CHECK(buf_eq(got[1].first, got[1].second, d1), "get() key1 matches");
        CHECK(buf_eq(got[2].first, got[2].second, d2), "get() key2 matches");
        CHECK(mem.hits() == 3, "hits() == 3 after 3 gets");

        auto present = mem.has({"kv:0:k", "kv:9:x"});
        CHECK(present.size() == 2 && present[0] && !present[1], "has() reports presence");

        size_t freed = mem.remove("kv:0:k");
        CHECK(freed == d0.size() + d1.size(), "remove() frees whole group bytes");
        CHECK(mem.group_count() == 1, "group_count() == 1 after remove");
        CHECK(mem.size() == 1, "size() == 1 after remove");

        auto miss = mem.get({"kv:0:k"});
        CHECK(miss[0].first == nullptr, "get() after remove is a miss");
        CHECK(mem.misses() >= 1, "misses() incremented");
    }

    {
        kv_pool::Mem mem(0);
        std::vector<std::string> keys;
        std::vector<char *> ptrs;
        std::vector<size_t> sizes;
        for (int i = 0; i < 4; ++i) {
            keys.push_back("kv:" + std::to_string(i) + ":k");
            std::string d(100, 'x');
            ptrs.push_back(dup_buf(d));
            sizes.push_back(d.size());
        }
        mem.put(keys, std::move(ptrs), sizes);
        CHECK(mem.current_bytes() == 400, "current_bytes() == 400 before evict");

        size_t evicted = mem.evict_to_size(150);
        CHECK(evicted >= 250, "evict_to_size() freed oldest groups");
        CHECK(mem.current_bytes() <= 150, "current_bytes() <= target after evict");
        CHECK(mem.evictions() >= 1, "evictions() incremented");
    }

    {
        kv_pool::Storage storage(dir);
        kv_pool::Record record(db_path, true);
        kv_pool::Mem mem(0, &storage, &record);

        const std::vector<std::string> keys = {"kv:aa:k", "kv:bb:k"};
        const std::string da = "payload-A", db = "payload-B";
        std::vector<char *> ptrs = {dup_buf(da), dup_buf(db)};
        std::vector<size_t> sizes = {da.size(), db.size()};

        record.submit("kv", {"aa", "bb"});
        record.sync();
        mem.put(keys, std::move(ptrs), sizes);
        CHECK(mem.unpersisted_count() == 2, "unpersisted_count() == 2 after put");

        auto persisted = mem.persist_groups(10);
        CHECK(persisted.size() == 2, "persist_groups() persisted 2 groups");
        CHECK(mem.unpersisted_count() == 0, "unpersisted_count() == 0 after persist");

        size_t evicted = mem.force_evict_to_size(0);
        CHECK(evicted == da.size() + db.size(), "force_evict_to_size(0) cleared memory");
        CHECK(mem.group_count() == 0, "group_count() == 0 after full evict");

        auto reloaded = mem.get(keys, true);
        CHECK(buf_eq(reloaded[0].first, reloaded[0].second, da), "get() reloads key0 from storage");
        CHECK(buf_eq(reloaded[1].first, reloaded[1].second, db), "get() reloads key1 from storage");
        CHECK(mem.hits_in_storage() == 2, "hits_in_storage() == 2 after reload");
    }

    {
        kv_pool::Mem mem(0);
        const std::vector<std::string> chunk_ids = {"aa", "bb", "cc"};
        const std::vector<std::string> tensor_keys = {"0", "1", "2"};

        kv_pool::LookupCache put_cache;
        for (const auto &tensor_key : tensor_keys) {
            std::vector<char *> ptrs;
            std::vector<size_t> sizes;
            for (const auto &chunk_id : chunk_ids) {
                const std::string payload = chunk_id + "@" + tensor_key;
                ptrs.push_back(dup_buf(payload));
                sizes.push_back(payload.size());
            }
            mem.put("kv", tensor_key, chunk_ids, std::move(ptrs), sizes, {}, &put_cache);
        }
        CHECK(mem.group_count() == 3, "put() with a LookupCache keeps one group per chunk");
        CHECK(mem.size() == 9, "put() with a LookupCache stores every tensor key");

        kv_pool::LookupCache get_cache;
        bool same_as_plain = true;
        for (const auto &tensor_key : tensor_keys) {
            auto cached = mem.get("kv", tensor_key, chunk_ids, false, &get_cache);
            auto plain = mem.get("kv", tensor_key, chunk_ids);
            for (size_t i = 0; i < chunk_ids.size(); ++i) {
                const std::string payload = chunk_ids[i] + "@" + tensor_key;
                same_as_plain = same_as_plain && cached[i] == plain[i] &&
                                buf_eq(cached[i].first, cached[i].second, payload);
            }
        }
        CHECK(same_as_plain, "get() with a LookupCache matches get() without one");
        CHECK(mem.hits() == 18, "get() with a LookupCache counts every hit");

        kv_pool::Mem other(0);
        kv_pool::LookupCache copied_cache = get_cache;
        auto foreign = other.get("kv", "0", chunk_ids, false, &copied_cache);
        CHECK(!foreign[0].first && !foreign[1].first && !foreign[2].first,
              "a LookupCache filled by another Mem is not reused");

        mem.remove("kv:bb:0");
        auto after_remove = mem.get("kv", "1", chunk_ids, false, &get_cache);
        CHECK(buf_eq(after_remove[0].first, after_remove[0].second, "aa@1") &&
                  !after_remove[1].first &&
                  buf_eq(after_remove[2].first, after_remove[2].second, "cc@1"),
              "get() with a LookupCache finds the groups again after a removal");

        std::vector<char *> ptrs;
        std::vector<size_t> sizes;
        for (const auto &chunk_id : chunk_ids) {
            const std::string payload = chunk_id + "@3";
            ptrs.push_back(dup_buf(payload));
            sizes.push_back(payload.size());
        }
        mem.put("kv", "3", chunk_ids, std::move(ptrs), sizes, {}, &put_cache);
        CHECK(mem.group_count() == 3, "put() with a LookupCache re-creates a removed group");

        auto recreated = mem.get("kv", "3", chunk_ids, false, &get_cache);
        CHECK(buf_eq(recreated[0].first, recreated[0].second, "aa@3") &&
                  buf_eq(recreated[1].first, recreated[1].second, "bb@3") &&
                  buf_eq(recreated[2].first, recreated[2].second, "cc@3"),
              "a LookupCache with a missing group is not reused");

        mem.clear();
        auto cleared = mem.get("kv", "3", chunk_ids, false, &get_cache);
        CHECK(!cleared[0].first && !cleared[1].first && !cleared[2].first,
              "get() with a LookupCache misses after clear()");
    }

    std::filesystem::remove_all(dir, ec);
    std::remove(db_path.c_str());
    std::remove((db_path + "-wal").c_str());
    std::remove((db_path + "-shm").c_str());

    if (g_failures == 0) {
        std::printf("\nAll kv_pool checks passed.\n");
        return 0;
    }
    std::fprintf(stderr, "\n%d kv_pool check(s) failed.\n", g_failures);
    return 1;
}

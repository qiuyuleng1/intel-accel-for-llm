#include "task_queue.h"

#include <cstdio>
#include <future>
#include <mutex>
#include <stdexcept>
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

int main() {
    {
        bool bad_low_without_high = false;
        try {
            TaskQueue bad_q("TQ-BAD-1", 0, 1, 2);
        } catch (const std::invalid_argument &) {
            bad_low_without_high = true;
        }
        CHECK(bad_low_without_high, "rejects low watermark when high watermark is 0");

        bool bad_low_ge_high = false;
        try {
            TaskQueue bad_q("TQ-BAD-2", 4, 4, 2);
        } catch (const std::invalid_argument &) {
            bad_low_ge_high = true;
        }
        CHECK(bad_low_ge_high, "rejects low watermark >= high watermark");

        bool bad_drain_batch = false;
        try {
            TaskQueue bad_q("TQ-BAD-3", 4, 2, 0);
        } catch (const std::invalid_argument &) {
            bad_drain_batch = true;
        }
        CHECK(bad_drain_batch, "rejects zero drain batch");
    }

    {
        TaskQueue queue("TQ-BELOW", 4, 2, 2);
        queue.init();
        std::promise<void> release;
        std::shared_future<void> gate(release.get_future());
        std::vector<std::string> order;
        std::mutex order_mutex;
        auto blocker = queue.submit([&]() { gate.wait(); });
        std::vector<std::future<void>> futs;
        for (int i = 0; i < 3; ++i) {
            futs.push_back(queue.submit(
                [&, i]() {
                    std::lock_guard<std::mutex> lock(order_mutex);
                    order.push_back("L" + std::to_string(i));
                },
                TaskQueue::PRIORITY_LOW));
        }
        for (int i = 0; i < 2; ++i) {
            futs.push_back(queue.submit(
                [&, i]() {
                    std::lock_guard<std::mutex> lock(order_mutex);
                    order.push_back("P1_" + std::to_string(i));
                },
                TaskQueue::PRIORITY_P1));
        }
        release.set_value();
        blocker.get();
        for (auto &f : futs) {
            f.get();
        }
        CHECK(order == std::vector<std::string>({"P1_0", "P1_1", "L0", "L1", "L2"}),
              "does not preempt P1 when LOW is below high watermark");
        queue.shutdown();
    }

    {
        TaskQueue queue("TQ-DRAIN", 4, 2, 2);
        queue.init();
        std::promise<void> release;
        std::shared_future<void> gate(release.get_future());
        std::vector<std::string> order;
        std::mutex order_mutex;
        auto blocker = queue.submit([&]() { gate.wait(); });
        std::vector<std::future<void>> futs;
        for (int i = 0; i < 5; ++i) {
            futs.push_back(queue.submit(
                [&, i]() {
                    std::lock_guard<std::mutex> lock(order_mutex);
                    order.push_back("L" + std::to_string(i));
                },
                TaskQueue::PRIORITY_LOW));
        }
        for (int i = 0; i < 3; ++i) {
            futs.push_back(queue.submit(
                [&, i]() {
                    std::lock_guard<std::mutex> lock(order_mutex);
                    order.push_back("P1_" + std::to_string(i));
                },
                TaskQueue::PRIORITY_P1));
        }
        futs.push_back(queue.submit(
            [&]() {
                std::lock_guard<std::mutex> lock(order_mutex);
                order.push_back("P0_0");
            },
            TaskQueue::PRIORITY_P0));
        release.set_value();
        blocker.get();
        for (auto &f : futs) {
            f.get();
        }
        CHECK(order ==
                  std::vector<std::string>(
                      {"P0_0", "L0", "L1", "P1_0", "L2", "P1_1", "P1_2", "L3", "L4"}),
              "keeps P0 strict, drains LOW at 2:1 until low watermark, then restores P1");
        queue.shutdown();
    }

    {
        TaskQueue queue("TQ-REENTER", 4, 2, 2);
        queue.init();
        std::promise<void> release;
        std::shared_future<void> gate(release.get_future());
        std::vector<std::string> order;
        std::mutex order_mutex;
        auto blocker = queue.submit([&]() { gate.wait(); });
        std::vector<std::future<void>> futs;
        for (int i = 0; i < 4; ++i) {
            futs.push_back(queue.submit(
                [&, i]() {
                    std::lock_guard<std::mutex> lock(order_mutex);
                    order.push_back("L" + std::to_string(i));
                },
                TaskQueue::PRIORITY_LOW));
        }
        futs.push_back(queue.submit(
            [&]() {
                std::lock_guard<std::mutex> lock(order_mutex);
                order.push_back("P2_0");
            },
            TaskQueue::PRIORITY_P2));
        release.set_value();
        blocker.get();
        for (auto &f : futs) {
            f.get();
        }
        CHECK(order == std::vector<std::string>({"L0", "L1", "P2_0", "L2", "L3"}),
              "exits drain once low watermark reached and resumes P2");
        queue.shutdown();
    }

    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED %d check(s)\n", g_failures);
        return 1;
    }
    std::printf("ALL_TASK_QUEUE_HYSTERESIS_TESTS_PASS\n");
    return 0;
}

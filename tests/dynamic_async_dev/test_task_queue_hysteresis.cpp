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
        TaskQueue queue("TQ-OFF");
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
              "keeps strict priority when low-priority drain is disabled");
        queue.shutdown();
    }

    {
        TaskQueue queue("TQ-DRAIN");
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
        queue.set_low_priority_drain(true);
        release.set_value();
        blocker.get();
        for (auto &f : futs) {
            f.get();
        }
        CHECK(order ==
                  std::vector<std::string>(
                      {"P0_0", "L0", "L1", "P1_0", "L2", "L3", "P1_1", "L4", "P1_2"}),
              "keeps P0 strict and interleaves LOW:P1 at 2:1 while drain is enabled");
        queue.shutdown();
    }

    {
        TaskQueue queue("TQ-TOGGLE");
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
                    if (i == 1) {
                        queue.set_low_priority_drain(false);
                    }
                },
                TaskQueue::PRIORITY_LOW));
        }
        for (int i = 0; i < 2; ++i) {
            futs.push_back(queue.submit(
                [&, i]() {
                    std::lock_guard<std::mutex> lock(order_mutex);
                    order.push_back("P2_" + std::to_string(i));
                },
                TaskQueue::PRIORITY_P2));
        }
        queue.set_low_priority_drain(true);
        release.set_value();
        blocker.get();
        for (auto &f : futs) {
            f.get();
        }
        CHECK(order == std::vector<std::string>({"L0", "L1", "P2_0", "P2_1", "L2", "L3"}),
              "stops draining immediately after set_low_priority_drain(false)");
        queue.shutdown();
    }

    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED %d check(s)\n", g_failures);
        return 1;
    }
    std::printf("ALL_TASK_QUEUE_HYSTERESIS_TESTS_PASS\n");
    return 0;
}

// Copyright © 2026 Apple Inc.

#include <chrono>
#include <future>
#include <limits>
#include <thread>

#include "doctest/doctest.h"

#include "mlx/backend/metal/stream_budget.h"

using namespace mlx::core;
using metal::StreamBudget;
using Clock = std::chrono::steady_clock;
constexpr int kNoLimit = std::numeric_limits<int>::max();

namespace {

constexpr double ms = 1e-3;
constexpr double us = 1e-6;
constexpr double kLongPeriod = 60.0;

Clock::time_point at(double t) {
  return Clock::time_point() +
      std::chrono::round<Clock::duration>(std::chrono::duration<double>(t));
}

// Complete `n` measured buffers of `ops` ops each, each op consumes 'op_time'
// time.
void add_samples(StreamBudget& b, int n, int ops, double op_time) {
  double t = 0;
  for (int i = 0; i < n; ++i) {
    double reserved = b.commit(ops);
    b.complete(reserved, ops, t, t + ops * op_time, true);
    t += ops * op_time;
  }
}

// Call wait_for_ops() in a new thread. So test won't hang if the wait does not
// return.
std::future<int> wait_in_thread(std::shared_ptr<StreamBudget> b) {
  std::promise<int> p;
  auto f = p.get_future();
  std::thread([b = std::move(b), p = std::move(p)]() mutable {
    p.set_value(b->wait_for_ops());
  }).detach();
  return f;
}

// Return true if the wait does not return in 50 ms.
bool blocked(std::future<int>& f) {
  return f.wait_for(std::chrono::milliseconds(50)) ==
      std::future_status::timeout;
}

// Return the result of the wait. Fail if the wait does not return in 10 s.
int wait_result(std::future<int>& f) {
  REQUIRE_EQ(f.wait_for(std::chrono::seconds(10)), std::future_status::ready);
  return f.get();
}

} // namespace

TEST_CASE("test stream budget registry") {
  // No real stream has this index.
  int index = -1;
  auto b = metal::make_stream_budget(index);
  CHECK(metal::get_stream_budget(index) == b);
  b = nullptr;
  CHECK_THROWS_AS(metal::get_stream_budget(index), std::invalid_argument);
}

TEST_CASE("test stream budget usage without a limit") {
  StreamBudget b;
  double r1 = b.commit(1);
  double r2 = b.commit(1);
  CHECK_EQ(b.max_ops(at(0)), kNoLimit);

  // Overlapping spans count once.
  b.complete(r1, 1, 0 * ms, 2 * ms, true);
  b.complete(r2, 1, 1 * ms, 3 * ms, true);
  CHECK_EQ(b.usage(), doctest::Approx(3 * ms));
}

TEST_CASE("test stream budget progress with large ops") {
  StreamBudget b;
  // The bound per op (2 ms) is larger than the budget.
  add_samples(b, 5, 1, 2 * ms);
  b.set(1 * ms, 10 * ms, at(0));
  CHECK_EQ(b.max_ops(at(0)), 1);

  double reserved = b.commit(1);
  b.complete(reserved, 1, 1.0, 1.0 + 0.1 * ms, true);
  // Only the first buffer of a window can start without budget.
  CHECK_EQ(b.max_ops(at(0)), 0);
  CHECK_EQ(b.max_ops(at(15 * ms)), 1);
}

TEST_CASE("test stream budget debt") {
  StreamBudget b;
  b.set(1 * ms, 10 * ms, at(0));
  CHECK_EQ(b.max_ops(at(0)), 33);
  double reserved = b.commit(33);
  b.complete(reserved, 33, 0, 4.45 * ms, true);

  // Used time is 3.45 ms after 1 period, 1.45 ms after 3 and 0.45 ms after 4.
  CHECK_EQ(b.max_ops(at(15 * ms)), 0);
  CHECK_EQ(b.max_ops(at(35 * ms)), 0);
  CHECK_EQ(b.max_ops(at(45 * ms)), 18);
}

TEST_CASE("test stream budget pause") {
  StreamBudget b;
  b.set(0, 10 * ms, at(0));
  CHECK_EQ(b.max_ops(at(0)), 0);
  CHECK_EQ(b.max_ops(at(1.0)), 0);
  // reset() does not end a pause.
  b.reset(at(1.0));
  CHECK_EQ(b.max_ops(at(1.0)), 0);
}

TEST_CASE("test stream budget reset") {
  StreamBudget b;
  b.reset(at(1.0));
  CHECK_EQ(b.max_ops(at(1.0)), kNoLimit);

  b.set(1 * ms, 100 * ms, at(0));
  double reserved = b.commit(33);
  b.complete(reserved, 33, 0, 1 * ms, true);
  CHECK_EQ(b.max_ops(at(10 * ms)), 0);
  b.reset(at(10 * ms));
  CHECK_EQ(b.max_ops(at(10 * ms)), 33);

  // The next window starts 100 ms after the reset.
  reserved = b.commit(33);
  b.complete(reserved, 33, 1 * ms, 2 * ms, true);
  CHECK_EQ(b.max_ops(at(105 * ms)), 0);
  CHECK_EQ(b.max_ops(at(115 * ms)), 33);
}

TEST_CASE("test stream budget wait for ops") {
  // With a 60 s period, only a notify can end the wait.
  auto b = std::make_shared<StreamBudget>();

  // A paused stream waits until clear() or set().
  b->set(0, kLongPeriod);
  auto ops = wait_in_thread(b);
  CHECK(blocked(ops));
  b->clear();
  CHECK_EQ(wait_result(ops), kNoLimit);

  b->set(0, kLongPeriod);
  ops = wait_in_thread(b);
  CHECK(blocked(ops));
  b->set(2 * ms, kLongPeriod);
  CHECK_EQ(wait_result(ops), 66);

  // A stream at the in-flight cap waits until a buffer completes.
  double reserved = b->commit(10);
  for (int i = 0; i < 3; ++i) {
    b->commit(10);
  }
  ops = wait_in_thread(b);
  CHECK(blocked(ops));
  b->complete(reserved, 10, 0, 0.1 * ms, true);
  // floor((2 ms - 0.1 ms - 30 x 30 us) / 30 us)
  CHECK_EQ(wait_result(ops), 33);

  // A stream that has used up its budget waits until reset().
  b = std::make_shared<StreamBudget>();
  b->set(1 * ms, kLongPeriod);
  reserved = b->commit(33);
  b->complete(reserved, 33, 0, 1 * ms, true);
  ops = wait_in_thread(b);
  CHECK(blocked(ops));
  b->reset();
  CHECK_EQ(wait_result(ops), 33);

  // It also waits until the window ends.
  b = std::make_shared<StreamBudget>();
  b->set(1 * ms, 50 * ms);
  reserved = b->commit(33);
  b->complete(reserved, 33, 0, 1 * ms, true);
  ops = wait_in_thread(b);
  CHECK_EQ(wait_result(ops), 33);
}

TEST_CASE("test stream budget sizing from measured samples") {
  StreamBudget b;
  add_samples(b, 4, 10, 100 * us);
  b.set(2.05 * ms, 20 * ms, at(0));
  // floor(2.05 ms / 30 us) in warm-up.
  CHECK_EQ(b.max_ops(at(0)), 68);

  add_samples(b, 1, 10, 100 * us);
  b.set(2.05 * ms, 20 * ms, at(0));
  // floor(2.05 ms / 100 us) after 5 samples.
  CHECK_EQ(b.max_ops(at(0)), 20);
}

TEST_CASE("test stream budget count of limited streams") {
  // Other tests clear their budgets.
  REQUIRE_FALSE(metal::any_stream_budget());

  StreamBudget a;
  a.set(1 * ms, 10 * ms);
  CHECK(metal::any_stream_budget());
  // A second set does not count the stream again.
  a.set(2 * ms, 10 * ms);
  a.clear();
  CHECK_FALSE(metal::any_stream_budget());
  a.clear();
  CHECK_FALSE(metal::any_stream_budget());

  a.set(0, 10 * ms);
  {
    StreamBudget b;
    b.set(1 * ms, 10 * ms);
    a.clear();
    CHECK(metal::any_stream_budget());
  }

  CHECK_FALSE(metal::any_stream_budget());
}

/*
 * Copyright 2022 Google LLC.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "yggdrasil_decision_forests/utils/distribute/implementations/grpc/grpc_common.h"

#include <cstddef>
#include <limits>
#include <map>
#include <string>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "grpc/grpc.h"
#include "grpcpp/support/channel_arguments.h"
#include "grpcpp/support/status.h"

namespace yggdrasil_decision_forests::distribute {
namespace {

using ::testing::Contains;
using ::testing::IsSupersetOf;
using ::testing::Key;
using ::testing::Not;
using ::testing::Pair;

std::map<std::string, int> ExtractIntChannelArgs(
    const grpc::ChannelArguments& channel_args) {
  std::map<std::string, int> int_args;
  const grpc_channel_args c_args = channel_args.c_channel_args();
  for (size_t i = 0; i < c_args.num_args; ++i) {
    const grpc_arg& arg = c_args.args[i];
    if (arg.type == GRPC_ARG_INTEGER) {
      int_args.emplace(arg.key, arg.value.integer);
    }
  }
  return int_args;
}

TEST(IsTransientError, TransientErrors) {
  EXPECT_TRUE(IsTransientError(
      grpc::Status(grpc::StatusCode::UNAVAILABLE, "Socket closed")));
  EXPECT_TRUE(IsTransientError(
      grpc::Status(grpc::StatusCode::UNAVAILABLE, "socket CLOSED")));
  EXPECT_TRUE(IsTransientError(
      grpc::Status(grpc::StatusCode::UNAVAILABLE, "Warning: socket CLOSED")));
}

TEST(IsTransientError, DeadOrRestartedWorker) {
  for (const char* message : {
           "keepalive watchdog timeout",
           "keepalive timeout",
           "ping timeout",
           "ipv4:10.0.0.1:1234: Connection timed out",
           "connections to all backends failing; last error: UNAVAILABLE: "
           "ipv6:[::1]:1234: Connection refused",
           "DNS resolution failed for worker:1234",
           "empty address list: name resolution failed",
       }) {
    EXPECT_TRUE(
        IsTransientError(grpc::Status(grpc::StatusCode::UNAVAILABLE, message)))
        << message;
  }
}

TEST(IsTransientError, NonTransientErrors) {
  EXPECT_FALSE(IsTransientError(grpc::Status::OK));
  EXPECT_FALSE(IsTransientError(
      grpc::Status(grpc::StatusCode::INTERNAL, "Some internal error")));
  EXPECT_FALSE(IsTransientError(
      grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "Invalid argument")));
}

TEST(WorkerChannelArguments, WithoutKeepAlive) {
  const auto args = ExtractIntChannelArgs(WorkerChannelArguments(
      /*keepalive_time_ms=*/0, /*keepalive_timeout_ms=*/20000));
  EXPECT_THAT(args, IsSupersetOf({
                        Pair(GRPC_ARG_MAX_RECEIVE_MESSAGE_LENGTH,
                             std::numeric_limits<int>::max()),
                        Pair(GRPC_ARG_MAX_SEND_MESSAGE_LENGTH,
                             std::numeric_limits<int>::max()),
                        Pair(GRPC_ARG_USE_LOCAL_SUBCHANNEL_POOL, 1),
                    }));
  EXPECT_THAT(args, Not(Contains(Key(GRPC_ARG_KEEPALIVE_TIME_MS))));
  EXPECT_THAT(args, Not(Contains(Key(GRPC_ARG_KEEPALIVE_TIMEOUT_MS))));
}

TEST(WorkerChannelArguments, WithKeepAlive) {
  const auto args = ExtractIntChannelArgs(WorkerChannelArguments(
      /*keepalive_time_ms=*/15000, /*keepalive_timeout_ms=*/5000));
  EXPECT_THAT(args, IsSupersetOf({
                        Pair(GRPC_ARG_MAX_RECEIVE_MESSAGE_LENGTH,
                             std::numeric_limits<int>::max()),
                        Pair(GRPC_ARG_MAX_SEND_MESSAGE_LENGTH,
                             std::numeric_limits<int>::max()),
                        Pair(GRPC_ARG_USE_LOCAL_SUBCHANNEL_POOL, 1),
                        Pair(GRPC_ARG_KEEPALIVE_TIME_MS, 15000),
                        Pair(GRPC_ARG_KEEPALIVE_TIMEOUT_MS, 5000),
                        Pair("grpc.http2.ping_timeout_ms", 5000),
                        Pair(GRPC_ARG_KEEPALIVE_PERMIT_WITHOUT_CALLS, 1),
                        Pair(GRPC_ARG_HTTP2_MAX_PINGS_WITHOUT_DATA, 0),
                    }));
}

}  // namespace
}  // namespace yggdrasil_decision_forests::distribute

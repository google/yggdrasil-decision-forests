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

#include "yggdrasil_decision_forests/learner/decision_tree/histogram_binning.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "absl/types/span.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "hwy/targets.h"

namespace yggdrasil_decision_forests::model::decision_tree::internal {
namespace {

int32_t ReferenceIndex(const std::vector<float>& thresholds,
                       const float value) {
  const auto it = std::upper_bound(thresholds.begin(), thresholds.end(), value);
  return static_cast<int32_t>(it - thresholds.begin()) - 1;
}

// Values around every threshold plus the special cases.
std::vector<float> ProbeValues(const std::vector<float>& thresholds) {
  constexpr float kInf = std::numeric_limits<float>::infinity();
  std::vector<float> values = {-kInf,
                               kInf,
                               0.f,
                               -0.f,
                               std::numeric_limits<float>::quiet_NaN(),
                               std::numeric_limits<float>::lowest(),
                               std::numeric_limits<float>::max()};
  for (const float threshold : thresholds) {
    values.push_back(threshold);
    values.push_back(std::nextafter(threshold, -kInf));
    values.push_back(std::nextafter(threshold, kInf));
  }
  return values;
}

// Checks Index() against std::upper_bound on every Highway target.
void CheckAllTargets(const std::vector<float>& thresholds) {
  const std::vector<float> values = ProbeValues(thresholds);
  for (const int64_t target : hwy::SupportedAndGeneratedTargets()) {
    hwy::SetSupportedTargetsForTest(target);
    const HistogramBinner binner(thresholds);
    std::vector<int32_t> bin_idxs(values.size());
    binner.Index(values, absl::MakeSpan(bin_idxs));
    for (size_t i = 0; i < values.size(); i++) {
      ASSERT_EQ(bin_idxs[i], ReferenceIndex(thresholds, values[i]))
          << "target=" << hwy::TargetName(target)
          << " num_thresholds=" << thresholds.size() << " value=" << values[i];
    }
  }
  hwy::SetSupportedTargetsForTest(0);
}

TEST(HistogramBinner, MatchesUpperBound) {
  for (const int num_thresholds :
       {1, 3, 4, 5, 15, 16, 17, 63, 64, 65, 255, 256, 257, 1023, 1024}) {
    std::vector<float> thresholds(num_thresholds);
    for (int i = 0; i < num_thresholds; i++) {
      thresholds[i] = 0.25f * i - 1.f;
    }
    CheckAllTargets(thresholds);
  }
}

TEST(HistogramBinner, DuplicatesAndInfiniteThresholds) {
  constexpr float kInf = std::numeric_limits<float>::infinity();
  std::vector<float> thresholds;
  for (int i = 0; i < 70; i++) {
    thresholds.push_back(static_cast<float>(i / 9));
  }
  CheckAllTargets(thresholds);
  thresholds = std::vector<float>(255, 0.5f);
  CheckAllTargets(thresholds);
  thresholds = {-kInf, -1.f, 0.f, 0.f, 1.f, kInf, kInf};
  CheckAllTargets(thresholds);
}

TEST(HistogramBinner, TooManyThresholdsFallsBackToScalar) {
  std::vector<float> thresholds(HistogramBinner::kMaxThresholds + 1);
  for (size_t i = 0; i < thresholds.size(); i++) {
    thresholds[i] = static_cast<float>(i);
  }
  EXPECT_FALSE(HistogramBinner(thresholds).simd());
  CheckAllTargets(thresholds);
}

TEST(HistogramBinner, Empty) {
  const std::vector<float> thresholds;
  const HistogramBinner binner(thresholds);
  EXPECT_FALSE(binner.simd());
  const std::vector<float> values = {0.f, 1.f};
  std::vector<int32_t> bin_idxs(values.size());
  binner.Index(values, absl::MakeSpan(bin_idxs));
  EXPECT_THAT(bin_idxs, testing::ElementsAre(-1, -1));
}

}  // namespace
}  // namespace yggdrasil_decision_forests::model::decision_tree::internal

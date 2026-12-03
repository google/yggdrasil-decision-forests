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

#include "yggdrasil_decision_forests/dataset/builder/numeric_column_builder.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status.h"
#include "yggdrasil_decision_forests/dataset/builder/record_batch.h"
#include "yggdrasil_decision_forests/dataset/data_spec.h"
#include "yggdrasil_decision_forests/dataset/data_spec.pb.h"
#include "yggdrasil_decision_forests/dataset/vertical_dataset.h"
#include "yggdrasil_decision_forests/utils/strided_span.h"
#include "yggdrasil_decision_forests/utils/test.h"

namespace yggdrasil_decision_forests::dataset::internal {
namespace {

using test::StatusIs;
using ::testing::DoubleNear;
using ::testing::ElementsAre;
using ::testing::FloatEq;
using ::testing::IsEmpty;
using ::testing::Not;

TEST(NumericColumnBuilderTest, NumericalStatsAndValuesAcrossBatches) {
  const std::vector<float> batch1 = {
      1.0f, std::numeric_limits<float>::quiet_NaN(), 3.0f};
  const std::vector<double> batch2 = {5.0, 7.0};

  ASSERT_OK_AND_ASSIGN(auto builder,
                       NumericColumnBuilder::Create(
                           "x", proto::ColumnType::NUMERICAL, {},
                           /*is_manual_type=*/false, proto::DTYPE_FLOAT32));
  ASSERT_OK(builder.Add(utils::StridedSpan<float>(batch1), {}));
  ASSERT_OK(builder.Add(utils::StridedSpan<double>(batch2), {}));
  ASSERT_OK(builder.AddNA(1));

  ASSERT_OK_AND_ASSIGN(const BuiltColumn built, std::move(builder).Build());

  EXPECT_EQ(built.spec.name(), "x");
  EXPECT_EQ(built.spec.type(), proto::ColumnType::NUMERICAL);
  EXPECT_FALSE(built.spec.is_manual_type());
  EXPECT_EQ(built.spec.dtype(), proto::DTYPE_FLOAT32);
  EXPECT_EQ(built.spec.count_nas(), 2);
  EXPECT_DOUBLE_EQ(built.spec.numerical().mean(), 4.0);
  EXPECT_THAT(built.spec.numerical().standard_deviation(),
              DoubleNear(std::sqrt(5.0), 1e-12));
  EXPECT_FLOAT_EQ(built.spec.numerical().min_value(), 1.0f);
  EXPECT_FLOAT_EQ(built.spec.numerical().max_value(), 7.0f);

  const auto* col =
      dynamic_cast<const VerticalDataset::NumericalColumn*>(built.column.get());
  ASSERT_NE(col, nullptr);
  ASSERT_EQ(col->nrows(), 6);
  EXPECT_FLOAT_EQ(col->values()[0], 1.0f);
  EXPECT_TRUE(col->IsNa(1));
  EXPECT_FLOAT_EQ(col->values()[2], 3.0f);
  EXPECT_FLOAT_EQ(col->values()[3], 5.0f);
  EXPECT_FLOAT_EQ(col->values()[4], 7.0f);
  EXPECT_TRUE(col->IsNa(5));
}

TEST(NumericColumnBuilderTest, TwoPassVarianceAvoidsCatastrophicCancellation) {
  // Large base (~1e7) with small spread (0, 1, 2, 3): naive sum_sq - sum^2
  // loses precision, while two-pass variance in double computes exact 1.25.
  constexpr float kBase = 10000000.0f;
  const std::vector<float> values = {kBase + 0.0f, kBase + 1.0f, kBase + 2.0f,
                                     kBase + 3.0f};
  ASSERT_OK_AND_ASSIGN(auto builder, NumericColumnBuilder::Create(
                                         "ts", proto::ColumnType::NUMERICAL, {},
                                         false, proto::DTYPE_FLOAT32));
  ASSERT_OK(builder.Add(utils::StridedSpan<float>(values), {}));
  ASSERT_OK_AND_ASSIGN(const BuiltColumn built, std::move(builder).Build());

  EXPECT_DOUBLE_EQ(built.spec.numerical().mean(),
                   static_cast<double>(kBase) + 1.5);
  EXPECT_THAT(built.spec.numerical().standard_deviation(),
              DoubleNear(std::sqrt(1.25), 1e-12));
}

TEST(NumericColumnBuilderTest, AllNaNumericalLeavesStatsUnset) {
  const std::vector<float> nans = {std::numeric_limits<float>::quiet_NaN(),
                                   std::numeric_limits<float>::quiet_NaN()};
  ASSERT_OK_AND_ASSIGN(
      auto builder,
      NumericColumnBuilder::Create("empty_num", proto::ColumnType::NUMERICAL,
                                   {}, false, proto::DTYPE_FLOAT32));
  ASSERT_OK(builder.Add(utils::StridedSpan<float>(nans), {}));
  ASSERT_OK_AND_ASSIGN(const BuiltColumn built, std::move(builder).Build());

  EXPECT_EQ(built.spec.count_nas(), 2);
  EXPECT_TRUE(built.spec.has_numerical());
  EXPECT_FALSE(built.spec.numerical().has_mean());
  EXPECT_FALSE(built.spec.numerical().has_standard_deviation());
  EXPECT_FALSE(built.spec.numerical().has_min_value());
  EXPECT_FALSE(built.spec.numerical().has_max_value());
}

TEST(NumericColumnBuilderTest, RejectsInfinitiesAndDoubleOverflow) {
  const std::vector<float> pos_inf = {1.0f,
                                      std::numeric_limits<float>::infinity()};
  const std::vector<double> overflow_f32 = {1e300};

  ASSERT_OK_AND_ASSIGN(
      auto b1, NumericColumnBuilder::Create("a", proto::ColumnType::NUMERICAL,
                                            {}, false, proto::DTYPE_FLOAT32));
  EXPECT_THAT(b1.Add(utils::StridedSpan<float>(pos_inf), {}),
              StatusIs(absl::StatusCode::kInvalidArgument));

  ASSERT_OK_AND_ASSIGN(
      auto b2, NumericColumnBuilder::Create("b", proto::ColumnType::NUMERICAL,
                                            {}, false, proto::DTYPE_FLOAT64));
  EXPECT_THAT(b2.Add(utils::StridedSpan<double>(overflow_f32), {}),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Masked-out Inf via ValidityBitmap is treated as NA and accepted.
  const std::array<uint8_t, 1> mask_bytes = {0b01};  // index 0 valid, 1 NA
  ASSERT_OK_AND_ASSIGN(const ValidityBitmap mask,
                       ValidityBitmap::Create(mask_bytes, /*num_bits=*/2));
  ASSERT_OK_AND_ASSIGN(
      auto b3, NumericColumnBuilder::Create("c", proto::ColumnType::NUMERICAL,
                                            {}, false, proto::DTYPE_FLOAT32));
  ASSERT_OK(b3.Add(utils::StridedSpan<float>(pos_inf), mask));
  ASSERT_OK_AND_ASSIGN(const BuiltColumn built, std::move(b3).Build());
  EXPECT_EQ(built.spec.count_nas(), 1);
  EXPECT_DOUBLE_EQ(built.spec.numerical().mean(), 1.0);
}

TEST(NumericColumnBuilderTest, DiscretizedNumericalBinsAndNormalizesNegZero) {
  proto::ColumnGuide guide;
  guide.mutable_discretized_numerical()->set_maximum_num_bins(10);
  guide.mutable_discretized_numerical()->set_min_obs_in_bins(1);

  const std::vector<float> values = {
      -0.0f, 0.0f, 1.0f, 2.0f, std::numeric_limits<float>::quiet_NaN(), 10.0f};
  ASSERT_OK_AND_ASSIGN(auto builder,
                       NumericColumnBuilder::Create(
                           "d", proto::ColumnType::DISCRETIZED_NUMERICAL, guide,
                           /*is_manual_type=*/true, proto::DTYPE_FLOAT32));
  ASSERT_OK(builder.Add(utils::StridedSpan<float>(values), {}));
  ASSERT_OK_AND_ASSIGN(const BuiltColumn built, std::move(builder).Build());

  EXPECT_EQ(built.spec.type(), proto::ColumnType::DISCRETIZED_NUMERICAL);
  EXPECT_TRUE(built.spec.is_manual_type());
  EXPECT_EQ(built.spec.count_nas(), 1);
  // -0.0f and +0.0f collapse to one unique value -> {0, 1, 2, 10} = 4 unique.
  EXPECT_EQ(built.spec.discretized_numerical().original_num_unique_values(), 4);
  EXPECT_THAT(built.spec.discretized_numerical().boundaries(), Not(IsEmpty()));
  EXPECT_FLOAT_EQ(built.spec.numerical().min_value(), 0.0f);
  EXPECT_FLOAT_EQ(built.spec.numerical().max_value(), 10.0f);

  const auto* col =
      dynamic_cast<const VerticalDataset::DiscretizedNumericalColumn*>(
          built.column.get());
  ASSERT_NE(col, nullptr);
  ASSERT_EQ(col->nrows(), 6);
  // -0.0f and +0.0f land in the same bin; NA is marked missing.
  EXPECT_EQ(col->values()[0], col->values()[1]);
  EXPECT_EQ(col->values()[0], NumericalToDiscretizedNumerical(built.spec, 0.f));
  EXPECT_EQ(col->values()[2], NumericalToDiscretizedNumerical(built.spec, 1.f));
  EXPECT_EQ(col->values()[3], NumericalToDiscretizedNumerical(built.spec, 2.f));
  EXPECT_TRUE(col->IsNa(4));
  EXPECT_EQ(col->values()[5],
            NumericalToDiscretizedNumerical(built.spec, 10.f));
}

TEST(NumericColumnBuilderTest, DiscretizedAllNaProducesDefaultBoundaries) {
  ASSERT_OK_AND_ASSIGN(
      auto builder, NumericColumnBuilder::Create(
                        "d_empty", proto::ColumnType::DISCRETIZED_NUMERICAL, {},
                        false, proto::DTYPE_FLOAT32));
  ASSERT_OK(builder.AddNA(3));
  ASSERT_OK_AND_ASSIGN(const BuiltColumn built, std::move(builder).Build());

  EXPECT_EQ(built.spec.count_nas(), 3);
  EXPECT_TRUE(built.spec.has_numerical());
  EXPECT_EQ(built.spec.discretized_numerical().original_num_unique_values(), 0);
  EXPECT_THAT(
      built.spec.discretized_numerical().boundaries(),
      ElementsAre(FloatEq(0.0f), FloatEq(std::numeric_limits<float>::min())));
  EXPECT_FALSE(built.spec.numerical().has_mean());

  const auto* col =
      dynamic_cast<const VerticalDataset::DiscretizedNumericalColumn*>(
          built.column.get());
  ASSERT_NE(col, nullptr);
  ASSERT_EQ(col->nrows(), 3);
  EXPECT_TRUE(col->IsNa(0));
  EXPECT_TRUE(col->IsNa(1));
  EXPECT_TRUE(col->IsNa(2));

  // Loading non-NA values against the all-NA training spec produces bins that
  // decode cleanly via DiscretizedNumericalToNumerical.
  const std::vector<float> eval_vals = {-1.0f, 0.0f, 1.0f};
  ASSERT_OK_AND_ASSIGN(auto eval_builder,
                       NumericColumnBuilder::CreateWithSpec(built.spec));
  ASSERT_OK(eval_builder.Add(utils::StridedSpan<float>(eval_vals), {}));
  ASSERT_OK_AND_ASSIGN(const BuiltColumn eval_built,
                       std::move(eval_builder).Build());
  const auto* eval_col =
      dynamic_cast<const VerticalDataset::DiscretizedNumericalColumn*>(
          eval_built.column.get());
  ASSERT_NE(eval_col, nullptr);
  ASSERT_EQ(eval_col->nrows(), 3);
  for (size_t i = 0; i < eval_vals.size(); ++i) {
    EXPECT_OK(
        DiscretizedNumericalToNumerical(built.spec, eval_col->values()[i]));
  }
}

TEST(NumericColumnBuilderTest,
     DiscretizedNumericalAllZerosZeroMeanAndSubnormalMean) {
  for (const std::vector<float>& values : std::vector<std::vector<float>>{
           {0.0f, 0.0f, 0.0f},
           {-1.0f, 1.0f},
           {-1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f},
           {std::numeric_limits<float>::denorm_min()},
           {-std::numeric_limits<float>::denorm_min()},
       }) {
    ASSERT_OK_AND_ASSIGN(auto builder,
                         NumericColumnBuilder::Create(
                             "d_zero", proto::ColumnType::DISCRETIZED_NUMERICAL,
                             {}, false, proto::DTYPE_FLOAT32));
    ASSERT_OK(builder.Add(utils::StridedSpan<float>(values), {}));
    ASSERT_OK_AND_ASSIGN(const BuiltColumn built, std::move(builder).Build());

    EXPECT_TRUE(built.spec.has_numerical());
    EXPECT_THAT(
        built.spec.discretized_numerical().boundaries(),
        ElementsAre(FloatEq(0.0f), FloatEq(std::numeric_limits<float>::min())));
    const auto* col =
        dynamic_cast<const VerticalDataset::DiscretizedNumericalColumn*>(
            built.column.get());
    ASSERT_NE(col, nullptr);
    ASSERT_EQ(col->nrows(), values.size());
    for (size_t i = 0; i < values.size(); ++i) {
      EXPECT_EQ(col->values()[i],
                NumericalToDiscretizedNumerical(built.spec, values[i]));
    }
  }
}

TEST(NumericColumnBuilderTest, BooleanCountsAndRejectsInvalidValues) {
  const std::vector<int32_t> ints = {0, 1, 1, 99};  // index 3 masked as NA
  const std::array<uint8_t, 1> mask_bytes = {0b0111};
  ASSERT_OK_AND_ASSIGN(const ValidityBitmap mask,
                       ValidityBitmap::Create(mask_bytes, /*num_bits=*/4));
  const std::array<bool, 2> bools = {false, true};

  ASSERT_OK_AND_ASSIGN(auto builder, NumericColumnBuilder::Create(
                                         "flag", proto::ColumnType::BOOLEAN, {},
                                         false, proto::DTYPE_INT32));
  ASSERT_OK(builder.Add(utils::StridedSpan<int32_t>(ints), mask));
  ASSERT_OK(builder.Add(utils::StridedSpan<bool>(bools), {}));
  ASSERT_OK_AND_ASSIGN(const BuiltColumn built, std::move(builder).Build());

  EXPECT_EQ(built.spec.count_nas(), 1);
  EXPECT_EQ(built.spec.boolean().count_true(), 3);
  EXPECT_EQ(built.spec.boolean().count_false(), 2);

  const auto* col =
      dynamic_cast<const VerticalDataset::BooleanColumn*>(built.column.get());
  ASSERT_NE(col, nullptr);
  EXPECT_THAT(col->values(),
              ElementsAre(VerticalDataset::BooleanColumn::kFalseValue,
                          VerticalDataset::BooleanColumn::kTrueValue,
                          VerticalDataset::BooleanColumn::kTrueValue,
                          VerticalDataset::BooleanColumn::kNaValue,
                          VerticalDataset::BooleanColumn::kFalseValue,
                          VerticalDataset::BooleanColumn::kTrueValue));

  // Non-0/1 value without NA mask fails.
  const std::vector<int32_t> bad = {0, 2};
  ASSERT_OK_AND_ASSIGN(
      auto bad_builder,
      NumericColumnBuilder::Create("bad_flag", proto::ColumnType::BOOLEAN, {},
                                   false, proto::DTYPE_INT32));
  EXPECT_THAT(bad_builder.Add(utils::StridedSpan<int32_t>(bad), {}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(NumericColumnBuilderTest, CreateWithSpecDiscretizedPreservesSpecVerbatim) {
  proto::Column spec;
  spec.set_name("d");
  spec.set_type(proto::ColumnType::DISCRETIZED_NUMERICAL);
  spec.set_count_nas(99);  // Must remain untouched in CreateWithSpec mode.
  spec.mutable_discretized_numerical()->add_boundaries(0.5f);
  spec.mutable_discretized_numerical()->add_boundaries(2.5f);

  const std::vector<float> vals = {0.0f, 1.0f, 3.0f,
                                   std::numeric_limits<float>::quiet_NaN()};
  ASSERT_OK_AND_ASSIGN(auto builder,
                       NumericColumnBuilder::CreateWithSpec(spec));
  ASSERT_OK(builder.Add(utils::StridedSpan<float>(vals), {}));
  ASSERT_OK_AND_ASSIGN(const BuiltColumn built, std::move(builder).Build());

  EXPECT_EQ(built.spec.count_nas(), 99);
  EXPECT_THAT(built.spec.discretized_numerical().boundaries(),
              ElementsAre(FloatEq(0.5f), FloatEq(2.5f)));

  const auto* col =
      dynamic_cast<const VerticalDataset::DiscretizedNumericalColumn*>(
          built.column.get());
  ASSERT_NE(col, nullptr);
  EXPECT_THAT(
      col->values(),
      ElementsAre(0, 1, 2,
                  VerticalDataset::DiscretizedNumericalColumn::kNaValue));
}

TEST(NumericColumnBuilderTest, AllValidValuesAreBoolean) {
  const std::vector<int64_t> only_01 = {0, 1, 0, 1};
  const std::vector<int64_t> with_2 = {0, 1, 2};
  const std::array<uint8_t, 1> mask_out_2 = {0b011};
  ASSERT_OK_AND_ASSIGN(const ValidityBitmap mask,
                       ValidityBitmap::Create(mask_out_2, /*num_bits=*/3));
  const std::vector<float> with_inf = {0.0f,
                                       std::numeric_limits<float>::infinity()};
  const std::array<bool, 3> bools = {false, true, false};

  ASSERT_OK_AND_ASSIGN(
      const bool only_01_res,
      AllValidValuesAreBoolean(utils::StridedSpan<int64_t>(only_01), {}));
  EXPECT_TRUE(only_01_res);
  ASSERT_OK_AND_ASSIGN(
      const bool with_2_res,
      AllValidValuesAreBoolean(utils::StridedSpan<int64_t>(with_2), {}));
  EXPECT_FALSE(with_2_res);
  ASSERT_OK_AND_ASSIGN(
      const bool masked_res,
      AllValidValuesAreBoolean(utils::StridedSpan<int64_t>(with_2), mask));
  EXPECT_TRUE(masked_res);
  ASSERT_OK_AND_ASSIGN(
      const bool with_inf_res,
      AllValidValuesAreBoolean(utils::StridedSpan<float>(with_inf), {}));
  EXPECT_FALSE(with_inf_res);

  // Mismatched non-empty ValidityBitmap size is rejected at runtime.
  const std::array<uint8_t, 1> short_bytes = {0b11};
  ASSERT_OK_AND_ASSIGN(const ValidityBitmap short_mask,
                       ValidityBitmap::Create(short_bytes, /*num_bits=*/2));
  EXPECT_THAT(
      AllValidValuesAreBoolean(utils::StridedSpan<int64_t>(with_2), short_mask)
          .status(),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      AllValidValuesAreBoolean(utils::StridedSpan<bool>(bools), short_mask)
          .status(),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(NumericColumnBuilderTest, RejectsInvalidHintsGuidesAndBoundaries) {
  // Invalid num_rows_hint exceeding SignedExampleIdx::max().
  EXPECT_THAT(
      NumericColumnBuilder::Create(
          "x", proto::ColumnType::NUMERICAL, {}, false, proto::DTYPE_FLOAT32,
          /*num_rows_hint=*/std::numeric_limits<size_t>::max())
          .status(),
      StatusIs(absl::StatusCode::kInvalidArgument));

  // Invalid discretized guide bounds caught eagerly in Create().
  proto::ColumnGuide bad_bins;
  bad_bins.mutable_discretized_numerical()->set_maximum_num_bins(0);
  EXPECT_THAT(NumericColumnBuilder::Create(
                  "d", proto::ColumnType::DISCRETIZED_NUMERICAL, bad_bins, true,
                  proto::DTYPE_FLOAT32)
                  .status(),
              StatusIs(absl::StatusCode::kInvalidArgument));

  proto::ColumnGuide too_many_bins;
  too_many_bins.mutable_discretized_numerical()->set_maximum_num_bins(
      kDiscretizedNumericalMissingValue);
  EXPECT_THAT(NumericColumnBuilder::Create(
                  "d", proto::ColumnType::DISCRETIZED_NUMERICAL, too_many_bins,
                  true, proto::DTYPE_FLOAT32)
                  .status(),
              StatusIs(absl::StatusCode::kInvalidArgument));

  proto::ColumnGuide bad_min_obs;
  bad_min_obs.mutable_discretized_numerical()->set_min_obs_in_bins(0);
  EXPECT_THAT(NumericColumnBuilder::Create(
                  "d", proto::ColumnType::DISCRETIZED_NUMERICAL, bad_min_obs,
                  true, proto::DTYPE_FLOAT32)
                  .status(),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Unsorted, NaN, infinite, or too many boundaries rejected in
  // CreateWithSpec().
  proto::Column unsorted_spec;
  unsorted_spec.set_name("d");
  unsorted_spec.set_type(proto::ColumnType::DISCRETIZED_NUMERICAL);
  unsorted_spec.mutable_discretized_numerical()->add_boundaries(2.0f);
  unsorted_spec.mutable_discretized_numerical()->add_boundaries(1.0f);
  EXPECT_THAT(NumericColumnBuilder::CreateWithSpec(unsorted_spec).status(),
              StatusIs(absl::StatusCode::kInvalidArgument));

  proto::Column nan_spec;
  nan_spec.set_name("d");
  nan_spec.set_type(proto::ColumnType::DISCRETIZED_NUMERICAL);
  nan_spec.mutable_discretized_numerical()->add_boundaries(
      std::numeric_limits<float>::quiet_NaN());
  EXPECT_THAT(NumericColumnBuilder::CreateWithSpec(nan_spec).status(),
              StatusIs(absl::StatusCode::kInvalidArgument));

  for (const float inf_val : {std::numeric_limits<float>::infinity(),
                              -std::numeric_limits<float>::infinity()}) {
    proto::Column inf_spec;
    inf_spec.set_name("d");
    inf_spec.set_type(proto::ColumnType::DISCRETIZED_NUMERICAL);
    inf_spec.mutable_discretized_numerical()->add_boundaries(inf_val);
    EXPECT_THAT(NumericColumnBuilder::CreateWithSpec(inf_spec).status(),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  proto::Column too_many_bounds_spec;
  too_many_bounds_spec.set_name("d");
  too_many_bounds_spec.set_type(proto::ColumnType::DISCRETIZED_NUMERICAL);
  auto* repeated_bounds = too_many_bounds_spec.mutable_discretized_numerical()
                              ->mutable_boundaries();
  repeated_bounds->Reserve(kDiscretizedNumericalMissingValue);
  for (int i = 0; i < kDiscretizedNumericalMissingValue; ++i) {
    repeated_bounds->Add(static_cast<float>(i));
  }
  EXPECT_THAT(
      NumericColumnBuilder::CreateWithSpec(too_many_bounds_spec).status(),
      StatusIs(absl::StatusCode::kInvalidArgument));

  // Overflowing AddNA rejected without size_t wrap-around.
  ASSERT_OK_AND_ASSIGN(auto builder, NumericColumnBuilder::Create(
                                         "x", proto::ColumnType::NUMERICAL, {},
                                         false, proto::DTYPE_FLOAT32));
  ASSERT_OK(builder.AddNA(1));
  EXPECT_THAT(builder.AddNA(std::numeric_limits<size_t>::max()),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(NumericColumnBuilderTest, RejectsMismatchedValidityBitmap) {
  const std::vector<float> values = {1.0f, 2.0f, 3.0f};
  const std::array<uint8_t, 1> mask_bytes = {0b11};
  ASSERT_OK_AND_ASSIGN(const ValidityBitmap mask,
                       ValidityBitmap::Create(mask_bytes, /*num_bits=*/2));
  ASSERT_OK_AND_ASSIGN(auto builder, NumericColumnBuilder::Create(
                                         "x", proto::ColumnType::NUMERICAL, {},
                                         false, proto::DTYPE_FLOAT32));
  EXPECT_THAT(builder.Add(utils::StridedSpan<float>(values), mask),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(NumericColumnBuilderTest, StridedInputWithValidity) {
  // Row-major 3x2 matrix; read column 1 (stride 2).
  const std::vector<float> matrix = {1.f, 10.f, 2.f, 20.f, 3.f, 30.f};
  const utils::StridedSpan<float> col1(matrix.data() + 1, /*size=*/3,
                                       /*item_stride=*/2);
  const std::array<uint8_t, 1> mask_bytes = {0b101};  // Row 1 missing.
  ASSERT_OK_AND_ASSIGN(const ValidityBitmap mask,
                       ValidityBitmap::Create(mask_bytes, /*num_bits=*/3));
  ASSERT_OK_AND_ASSIGN(auto builder, NumericColumnBuilder::Create(
                                         "x", proto::ColumnType::NUMERICAL, {},
                                         false, proto::DTYPE_FLOAT32));
  ASSERT_OK(builder.Add(col1, mask));
  ASSERT_OK_AND_ASSIGN(const BuiltColumn built, std::move(builder).Build());
  const auto* col =
      dynamic_cast<const VerticalDataset::NumericalColumn*>(built.column.get());
  ASSERT_NE(col, nullptr);
  ASSERT_EQ(col->nrows(), 3);
  EXPECT_FLOAT_EQ(col->values()[0], 10.f);
  EXPECT_TRUE(col->IsNa(1));
  EXPECT_FLOAT_EQ(col->values()[2], 30.f);
  EXPECT_EQ(built.spec.count_nas(), 1);
  EXPECT_DOUBLE_EQ(built.spec.numerical().mean(), 20.0);
}

TEST(NumericColumnBuilderTest, MoveTransfersAccumulatedState) {
  const std::vector<float> batch1 = {1.0f, 3.0f};
  const std::vector<float> batch2 = {5.0f};

  ASSERT_OK_AND_ASSIGN(
      auto src, NumericColumnBuilder::Create("x", proto::ColumnType::NUMERICAL,
                                             {}, false, proto::DTYPE_FLOAT32));
  ASSERT_OK(src.Add(utils::StridedSpan<float>(batch1), {}));

  NumericColumnBuilder moved_ctor = std::move(src);
  ASSERT_OK(moved_ctor.Add(utils::StridedSpan<float>(batch2), {}));

  ASSERT_OK_AND_ASSIGN(
      auto moved_assign,
      NumericColumnBuilder::Create("other", proto::ColumnType::BOOLEAN, {},
                                   false, proto::DTYPE_BOOL));
  moved_assign = std::move(moved_ctor);

  ASSERT_OK_AND_ASSIGN(const BuiltColumn built,
                       std::move(moved_assign).Build());
  EXPECT_EQ(built.spec.name(), "x");
  EXPECT_EQ(built.spec.type(), proto::ColumnType::NUMERICAL);
  EXPECT_DOUBLE_EQ(built.spec.numerical().mean(), 3.0);
  const auto* col =
      dynamic_cast<const VerticalDataset::NumericalColumn*>(built.column.get());
  ASSERT_NE(col, nullptr);
  EXPECT_THAT(col->values(),
              ElementsAre(FloatEq(1.0f), FloatEq(3.0f), FloatEq(5.0f)));
}

TEST(NumericColumnBuilderTest, RejectsUnsupportedColumnTypes) {
  for (const proto::ColumnType bad_type :
       {proto::ColumnType::UNKNOWN, proto::ColumnType::CATEGORICAL,
        proto::ColumnType::STRING}) {
    EXPECT_THAT(NumericColumnBuilder::Create("bad", bad_type, {}, false,
                                             proto::DTYPE_FLOAT32)
                    .status(),
                StatusIs(absl::StatusCode::kInvalidArgument));

    proto::Column spec;
    spec.set_name("bad");
    spec.set_type(bad_type);
    EXPECT_THAT(NumericColumnBuilder::CreateWithSpec(spec).status(),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(NumericColumnBuilderTest,
     CreateWithSpecNumericalAndBooleanPreserveSpecVerbatim) {
  proto::Column num_spec;
  num_spec.set_name("x");
  num_spec.set_type(proto::ColumnType::NUMERICAL);
  num_spec.set_count_nas(42);
  num_spec.mutable_numerical()->set_mean(123.0);

  const std::vector<float> num_vals = {1.0f,
                                       std::numeric_limits<float>::quiet_NaN()};
  ASSERT_OK_AND_ASSIGN(auto num_builder,
                       NumericColumnBuilder::CreateWithSpec(num_spec));
  ASSERT_OK(num_builder.Add(utils::StridedSpan<float>(num_vals), {}));
  ASSERT_OK(num_builder.AddNA(1));
  ASSERT_OK_AND_ASSIGN(const BuiltColumn num_built,
                       std::move(num_builder).Build());
  EXPECT_EQ(num_built.spec.count_nas(), 42);
  EXPECT_DOUBLE_EQ(num_built.spec.numerical().mean(), 123.0);
  const auto* num_col = dynamic_cast<const VerticalDataset::NumericalColumn*>(
      num_built.column.get());
  ASSERT_NE(num_col, nullptr);
  ASSERT_EQ(num_col->nrows(), 3);
  EXPECT_FLOAT_EQ(num_col->values()[0], 1.0f);
  EXPECT_TRUE(num_col->IsNa(1));
  EXPECT_TRUE(num_col->IsNa(2));

  proto::Column bool_spec;
  bool_spec.set_name("flag");
  bool_spec.set_type(proto::ColumnType::BOOLEAN);
  bool_spec.set_count_nas(7);
  bool_spec.mutable_boolean()->set_count_true(10);
  bool_spec.mutable_boolean()->set_count_false(20);

  const std::vector<int32_t> bool_vals = {0, 1};
  ASSERT_OK_AND_ASSIGN(auto bool_builder,
                       NumericColumnBuilder::CreateWithSpec(bool_spec));
  ASSERT_OK(bool_builder.Add(utils::StridedSpan<int32_t>(bool_vals), {}));
  ASSERT_OK(bool_builder.AddNA(1));
  ASSERT_OK_AND_ASSIGN(const BuiltColumn bool_built,
                       std::move(bool_builder).Build());
  EXPECT_EQ(bool_built.spec.count_nas(), 7);
  EXPECT_EQ(bool_built.spec.boolean().count_true(), 10);
  EXPECT_EQ(bool_built.spec.boolean().count_false(), 20);
  const auto* bool_col = dynamic_cast<const VerticalDataset::BooleanColumn*>(
      bool_built.column.get());
  ASSERT_NE(bool_col, nullptr);
  EXPECT_THAT(bool_col->values(),
              ElementsAre(VerticalDataset::BooleanColumn::kFalseValue,
                          VerticalDataset::BooleanColumn::kTrueValue,
                          VerticalDataset::BooleanColumn::kNaValue));
}

TEST(NumericColumnBuilderTest, ZeroRowsBuildAcrossAllTypes) {
  ASSERT_OK_AND_ASSIGN(auto num_builder, NumericColumnBuilder::Create(
                                             "n", proto::ColumnType::NUMERICAL,
                                             {}, false, proto::DTYPE_FLOAT32));
  ASSERT_OK_AND_ASSIGN(const BuiltColumn num_built,
                       std::move(num_builder).Build());
  EXPECT_EQ(num_built.spec.count_nas(), 0);
  EXPECT_TRUE(num_built.spec.has_numerical());
  EXPECT_FALSE(num_built.spec.numerical().has_mean());
  EXPECT_EQ(num_built.column->nrows(), 0);

  ASSERT_OK_AND_ASSIGN(auto disc_builder,
                       NumericColumnBuilder::Create(
                           "d", proto::ColumnType::DISCRETIZED_NUMERICAL, {},
                           false, proto::DTYPE_FLOAT32));
  ASSERT_OK_AND_ASSIGN(const BuiltColumn disc_built,
                       std::move(disc_builder).Build());
  EXPECT_EQ(disc_built.spec.count_nas(), 0);
  EXPECT_TRUE(disc_built.spec.has_numerical());
  EXPECT_FALSE(disc_built.spec.numerical().has_mean());
  EXPECT_EQ(
      disc_built.spec.discretized_numerical().original_num_unique_values(), 0);
  EXPECT_THAT(
      disc_built.spec.discretized_numerical().boundaries(),
      ElementsAre(FloatEq(0.0f), FloatEq(std::numeric_limits<float>::min())));
  EXPECT_EQ(disc_built.column->nrows(), 0);

  ASSERT_OK_AND_ASSIGN(auto bool_builder, NumericColumnBuilder::Create(
                                              "b", proto::ColumnType::BOOLEAN,
                                              {}, false, proto::DTYPE_BOOL));
  ASSERT_OK_AND_ASSIGN(const BuiltColumn bool_built,
                       std::move(bool_builder).Build());
  EXPECT_EQ(bool_built.spec.count_nas(), 0);
  EXPECT_EQ(bool_built.spec.boolean().count_true(), 0);
  EXPECT_EQ(bool_built.spec.boolean().count_false(), 0);
  EXPECT_EQ(bool_built.column->nrows(), 0);
}

TEST(NumericColumnBuilderTest, BooleanAcceptsAndRejectsFloatingPointValues) {
  const std::vector<float> valid_floats = {
      0.0f, -0.0f, 1.0f, std::numeric_limits<float>::quiet_NaN()};
  ASSERT_OK_AND_ASSIGN(auto builder, NumericColumnBuilder::Create(
                                         "bf", proto::ColumnType::BOOLEAN, {},
                                         false, proto::DTYPE_FLOAT32));
  ASSERT_OK(builder.Add(utils::StridedSpan<float>(valid_floats), {}));
  ASSERT_OK_AND_ASSIGN(const BuiltColumn built, std::move(builder).Build());
  EXPECT_EQ(built.spec.count_nas(), 1);
  EXPECT_EQ(built.spec.boolean().count_true(), 1);
  EXPECT_EQ(built.spec.boolean().count_false(), 2);
  const auto* col =
      dynamic_cast<const VerticalDataset::BooleanColumn*>(built.column.get());
  ASSERT_NE(col, nullptr);
  EXPECT_THAT(col->values(),
              ElementsAre(VerticalDataset::BooleanColumn::kFalseValue,
                          VerticalDataset::BooleanColumn::kFalseValue,
                          VerticalDataset::BooleanColumn::kTrueValue,
                          VerticalDataset::BooleanColumn::kNaValue));

  for (const float bad_val : {0.5f, std::numeric_limits<float>::infinity(),
                              -std::numeric_limits<float>::infinity()}) {
    const std::vector<float> bad_floats = {0.0f, bad_val};
    ASSERT_OK_AND_ASSIGN(
        auto bad_builder,
        NumericColumnBuilder::Create("bf_bad", proto::ColumnType::BOOLEAN, {},
                                     false, proto::DTYPE_FLOAT32));
    EXPECT_THAT(bad_builder.Add(utils::StridedSpan<float>(bad_floats), {}),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(NumericColumnBuilderTest, MovedFromAndBuiltBuildersReturnInvalidArgument) {
  const std::vector<float> vals = {1.0f};
  auto check_dead = [&](NumericColumnBuilder& dead) {
    EXPECT_EQ(dead.type(), proto::ColumnType::UNKNOWN);
    EXPECT_THAT(dead.Add(utils::StridedSpan<float>(vals), {}),
                StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(dead.AddNA(0), StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(dead.AddNA(1), StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(std::move(dead).Build().status(),
                StatusIs(absl::StatusCode::kInvalidArgument));
  };

  for (const proto::ColumnType type :
       {proto::ColumnType::NUMERICAL, proto::ColumnType::DISCRETIZED_NUMERICAL,
        proto::ColumnType::BOOLEAN}) {
    ASSERT_OK_AND_ASSIGN(auto src,
                         NumericColumnBuilder::Create("c", type, {}, false,
                                                      proto::DTYPE_FLOAT32));
    NumericColumnBuilder dst = std::move(src);
    check_dead(src);

    ASSERT_OK(std::move(dst).Build().status());
    check_dead(dst);
  }

  proto::Column fixed_disc;
  fixed_disc.set_name("fd");
  fixed_disc.set_type(proto::ColumnType::DISCRETIZED_NUMERICAL);
  fixed_disc.mutable_discretized_numerical()->add_boundaries(0.5f);
  ASSERT_OK_AND_ASSIGN(auto fixed_src,
                       NumericColumnBuilder::CreateWithSpec(fixed_disc));
  NumericColumnBuilder fixed_dst = std::move(fixed_src);
  check_dead(fixed_src);
  ASSERT_OK(std::move(fixed_dst).Build().status());
  check_dead(fixed_dst);
}

}  // namespace
}  // namespace yggdrasil_decision_forests::dataset::internal

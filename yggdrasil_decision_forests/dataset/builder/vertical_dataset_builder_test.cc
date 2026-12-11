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

#include "yggdrasil_decision_forests/dataset/builder/vertical_dataset_builder.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "yggdrasil_decision_forests/dataset/builder/record_batch.h"
#include "yggdrasil_decision_forests/dataset/data_spec.h"
#include "yggdrasil_decision_forests/dataset/data_spec.pb.h"
#include "yggdrasil_decision_forests/dataset/vertical_dataset.h"
#include "yggdrasil_decision_forests/utils/test.h"

namespace yggdrasil_decision_forests::dataset {
namespace {

using test::StatusIs;
using ::testing::DoubleNear;
using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::Not;

TEST(VerticalDatasetBuilderTest, MultiBatchNumericalDiscretizedAndNativeBool) {
  proto::DataSpecificationGuide guide;
  guide.set_detect_numerical_as_discretized_numerical(true);

  const std::vector<double> price_b1 = {1.0, 2.0, 3.0};
  const std::vector<int32_t> int_01_b1 = {0, 1, 0};
  const std::array<bool, 3> flag_b1 = {false, true, false};
  const std::vector<double> price_b2 = {
      4.0, std::numeric_limits<double>::quiet_NaN()};
  const std::vector<int32_t> int_01_b2 = {1, 1};
  const std::array<bool, 2> flag_b2 = {true, true};

  ASSERT_OK_AND_ASSIGN(auto builder, VerticalDatasetBuilder::Create(guide));

  RecordBatch batch;
  batch.Reset(3);
  ASSERT_OK(batch.Add("price", price_b1));
  ASSERT_OK(batch.Add("int_01", int_01_b1));
  ASSERT_OK(batch.Add("flag", flag_b1));
  ASSERT_OK(builder.Add(batch));

  batch.Reset(2);
  ASSERT_OK(batch.Add("price", price_b2));
  ASSERT_OK(batch.Add("int_01", int_01_b2));
  ASSERT_OK(batch.Add("flag", flag_b2));
  ASSERT_OK(builder.Add(batch));

  ASSERT_OK_AND_ASSIGN(const VerticalDataset ds, std::move(builder).Build());

  EXPECT_EQ(ds.nrow(), 5);
  EXPECT_EQ(ds.data_spec().created_num_rows(), 5);
  ASSERT_EQ(ds.ncol(), 3);

  // "price" -> DISCRETIZED_NUMERICAL (dtype FLOAT64).
  const proto::Column& price_spec = ds.data_spec().columns(0);
  EXPECT_EQ(price_spec.name(), "price");
  EXPECT_EQ(price_spec.type(), proto::ColumnType::DISCRETIZED_NUMERICAL);
  EXPECT_EQ(price_spec.dtype(), proto::DTYPE_FLOAT64);
  EXPECT_FALSE(price_spec.is_manual_type());
  EXPECT_EQ(price_spec.count_nas(), 1);
  EXPECT_DOUBLE_EQ(price_spec.numerical().mean(), 2.5);
  EXPECT_FLOAT_EQ(price_spec.numerical().min_value(), 1.0f);
  EXPECT_FLOAT_EQ(price_spec.numerical().max_value(), 4.0f);
  EXPECT_EQ(price_spec.discretized_numerical().original_num_unique_values(), 4);

  ASSERT_OK_AND_ASSIGN(
      const auto* price_col,
      ds.ColumnWithCastWithStatus<VerticalDataset::DiscretizedNumericalColumn>(
          0));
  ASSERT_EQ(price_col->nrows(), 5);
  EXPECT_EQ(price_col->values()[0],
            NumericalToDiscretizedNumerical(price_spec, 1.0f));
  EXPECT_EQ(price_col->values()[3],
            NumericalToDiscretizedNumerical(price_spec, 4.0f));
  EXPECT_TRUE(price_col->IsNa(4));

  // Typed numeric int32_t with 0/1 stays numerical/discretized unless guided.
  const proto::Column& int_spec = ds.data_spec().columns(1);
  EXPECT_EQ(int_spec.name(), "int_01");
  EXPECT_EQ(int_spec.type(), proto::ColumnType::DISCRETIZED_NUMERICAL);
  EXPECT_EQ(int_spec.dtype(), proto::DTYPE_INT32);

  // Native bool -> BOOLEAN.
  const proto::Column& flag_spec = ds.data_spec().columns(2);
  EXPECT_EQ(flag_spec.name(), "flag");
  EXPECT_EQ(flag_spec.type(), proto::ColumnType::BOOLEAN);
  EXPECT_EQ(flag_spec.dtype(), proto::DTYPE_BOOL);
  EXPECT_EQ(flag_spec.boolean().count_true(), 3);
  EXPECT_EQ(flag_spec.boolean().count_false(), 2);

  ASSERT_OK_AND_ASSIGN(
      const auto* flag_col,
      ds.ColumnWithCastWithStatus<VerticalDataset::BooleanColumn>(2));
  EXPECT_THAT(flag_col->values(), ElementsAre(0, 1, 0, 1, 1));
}

TEST(VerticalDatasetBuilderTest, ExplicitBooleanGuideOnFloatAndIntColumns) {
  proto::DataSpecificationGuide guide;
  auto* cg = guide.add_column_guides();
  cg->set_column_name_pattern("^(f_bool|i_bool)$");
  cg->set_type(proto::ColumnType::BOOLEAN);

  const std::vector<float> f_vals = {
      0.0f, 1.0f, std::numeric_limits<float>::quiet_NaN()};
  const std::vector<int32_t> i_vals = {1, 0, 1};

  ASSERT_OK_AND_ASSIGN(auto builder, VerticalDatasetBuilder::Create(guide));
  RecordBatch batch(3);
  ASSERT_OK(batch.Add("f_bool", f_vals));
  ASSERT_OK(batch.Add("i_bool", i_vals));
  ASSERT_OK(builder.Add(batch));

  ASSERT_OK_AND_ASSIGN(const VerticalDataset ds, std::move(builder).Build());
  ASSERT_EQ(ds.ncol(), 2);
  EXPECT_EQ(ds.data_spec().columns(0).type(), proto::ColumnType::BOOLEAN);
  EXPECT_TRUE(ds.data_spec().columns(0).is_manual_type());
  EXPECT_EQ(ds.data_spec().columns(0).dtype(), proto::DTYPE_FLOAT32);
  EXPECT_EQ(ds.data_spec().columns(0).count_nas(), 1);
  EXPECT_EQ(ds.data_spec().columns(0).boolean().count_true(), 1);
  EXPECT_EQ(ds.data_spec().columns(0).boolean().count_false(), 1);

  ASSERT_OK_AND_ASSIGN(
      const auto* f_col,
      ds.ColumnWithCastWithStatus<VerticalDataset::BooleanColumn>(0));
  EXPECT_THAT(f_col->values(),
              ElementsAre(0, 1, VerticalDataset::BooleanColumn::kNaValue));

  // Non-0/1 value in a guided BOOLEAN float column errors and poisons builder.
  ASSERT_OK_AND_ASSIGN(auto bad_builder, VerticalDatasetBuilder::Create(guide));
  const std::vector<float> bad_f = {0.0f, 0.5f};
  RecordBatch bad_batch(2);
  ASSERT_OK(bad_batch.Add("f_bool", bad_f));
  EXPECT_THAT(bad_builder.Add(bad_batch),
              StatusIs(absl::StatusCode::kInvalidArgument, "f_bool"));
  EXPECT_THAT(bad_builder.Add(bad_batch),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(std::move(bad_builder).Build().status(),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST(VerticalDatasetBuilderTest, CreateWithDataSpecAndRequiredColumns) {
  proto::DataSpecification spec;
  spec.set_created_num_rows(100);
  auto* c0 = spec.add_columns();
  c0->set_name("a");
  c0->set_type(proto::ColumnType::NUMERICAL);
  auto* c1 = spec.add_columns();
  c1->set_name("b");
  c1->set_type(proto::ColumnType::DISCRETIZED_NUMERICAL);
  c1->mutable_discretized_numerical()->add_boundaries(0.5f);
  c1->mutable_discretized_numerical()->add_boundaries(2.5f);
  auto* c2 = spec.add_columns();
  c2->set_name("c");
  c2->set_type(proto::ColumnType::BOOLEAN);

  // Only "a" and "c" are required; "b" is omitted (filled with NA); "c" is fed
  // from float 0/1; "extra" is ignored.
  ASSERT_OK_AND_ASSIGN(
      auto builder,
      VerticalDatasetBuilder::CreateWithDataSpec(
          spec, BuildOptions{}, std::vector<std::string>{"a", "c"}));

  const std::vector<float> a_vals = {1.0f, 2.0f};
  const std::vector<float> c_vals = {0.0f, 1.0f};
  const std::vector<float> extra_vals = {9.0f, 9.0f};
  RecordBatch batch(2);
  ASSERT_OK(batch.Add("a", a_vals));
  ASSERT_OK(batch.Add("c", c_vals));
  ASSERT_OK(batch.Add("extra", extra_vals));
  ASSERT_OK(builder.Add(batch));

  ASSERT_OK_AND_ASSIGN(const VerticalDataset ds, std::move(builder).Build());
  EXPECT_EQ(ds.nrow(), 2);
  EXPECT_EQ(ds.data_spec().created_num_rows(), 100);
  ASSERT_EQ(ds.ncol(), 3);

  ASSERT_OK_AND_ASSIGN(
      const auto* a_col,
      ds.ColumnWithCastWithStatus<VerticalDataset::NumericalColumn>(0));
  EXPECT_THAT(a_col->values(), ElementsAre(1.0f, 2.0f));

  ASSERT_OK_AND_ASSIGN(
      const auto* b_col,
      ds.ColumnWithCastWithStatus<VerticalDataset::DiscretizedNumericalColumn>(
          1));
  EXPECT_TRUE(b_col->IsNa(0));
  EXPECT_TRUE(b_col->IsNa(1));

  ASSERT_OK_AND_ASSIGN(
      const auto* c_col,
      ds.ColumnWithCastWithStatus<VerticalDataset::BooleanColumn>(2));
  EXPECT_THAT(c_col->values(), ElementsAre(0, 1));

  // Default required_columns (all columns) errors when "b" is missing.
  ASSERT_OK_AND_ASSIGN(auto strict_builder,
                       VerticalDatasetBuilder::CreateWithDataSpec(spec));
  ASSERT_OK(strict_builder.Add(batch));
  EXPECT_THAT(std::move(strict_builder).Build().status(),
              StatusIs(absl::StatusCode::kInvalidArgument, "b"));
}

TEST(VerticalDatasetBuilderTest, CreateWithDataSpecZeroBatchAndZeroRowBatch) {
  proto::DataSpecification spec;
  auto* c0 = spec.add_columns();
  c0->set_name("a");
  c0->set_type(proto::ColumnType::NUMERICAL);
  auto* c1 = spec.add_columns();
  c1->set_name("b");
  c1->set_type(proto::ColumnType::NUMERICAL);

  // Zero batches: succeeds with a 0-row dataset matching the spec.
  ASSERT_OK_AND_ASSIGN(auto empty_builder,
                       VerticalDatasetBuilder::CreateWithDataSpec(spec));
  ASSERT_OK_AND_ASSIGN(const VerticalDataset empty_ds,
                       std::move(empty_builder).Build());
  EXPECT_EQ(empty_ds.nrow(), 0);
  EXPECT_EQ(empty_ds.ncol(), 2);

  // Zero-row batch with all required columns: succeeds.
  ASSERT_OK_AND_ASSIGN(auto header_ok_builder,
                       VerticalDatasetBuilder::CreateWithDataSpec(spec));
  const std::vector<float> empty_vals;
  RecordBatch header_ok(0);
  ASSERT_OK(header_ok.Add("a", empty_vals));
  ASSERT_OK(header_ok.Add("b", empty_vals));
  ASSERT_OK(header_ok_builder.Add(header_ok));
  ASSERT_OK_AND_ASSIGN(const VerticalDataset header_ok_ds,
                       std::move(header_ok_builder).Build());
  EXPECT_EQ(header_ok_ds.nrow(), 0);
  EXPECT_EQ(header_ok_ds.ncol(), 2);

  // Zero-row batch missing a required column: errors on Build().
  ASSERT_OK_AND_ASSIGN(auto header_missing_builder,
                       VerticalDatasetBuilder::CreateWithDataSpec(spec));
  RecordBatch header_missing(0);
  ASSERT_OK(header_missing.Add("a", empty_vals));
  ASSERT_OK(header_missing_builder.Add(header_missing));
  EXPECT_THAT(std::move(header_missing_builder).Build().status(),
              StatusIs(absl::StatusCode::kInvalidArgument, "b"));
}

TEST(VerticalDatasetBuilderTest, ColumnsFilterAndGuideIgnoreOptions) {
  proto::DataSpecificationGuide guide;
  auto* cg = guide.add_column_guides();
  cg->set_column_name_pattern("^drop_.*");
  cg->set_ignore_column(true);

  const std::vector<float> v = {1.0f, 2.0f};
  ASSERT_OK_AND_ASSIGN(
      auto builder,
      VerticalDatasetBuilder::Create(
          guide, BuildOptions{}, std::vector<std::string>{"keep", "drop_me"}));
  RecordBatch batch(2);
  ASSERT_OK(batch.Add("keep", v));
  ASSERT_OK(batch.Add("drop_me", v));
  ASSERT_OK(batch.Add("unlisted", v));
  ASSERT_OK(builder.Add(batch));

  ASSERT_OK_AND_ASSIGN(const VerticalDataset ds, std::move(builder).Build());
  ASSERT_EQ(ds.ncol(), 1);
  EXPECT_EQ(ds.data_spec().columns(0).name(), "keep");

  // ignore_columns_without_guides excludes unmatched columns.
  proto::DataSpecificationGuide strict_guide;
  strict_guide.set_ignore_columns_without_guides(true);
  auto* keep_cg = strict_guide.add_column_guides();
  keep_cg->set_column_name_pattern("^keep$");
  ASSERT_OK_AND_ASSIGN(auto strict_builder,
                       VerticalDatasetBuilder::Create(strict_guide));
  ASSERT_OK(strict_builder.Add(batch));
  ASSERT_OK_AND_ASSIGN(const VerticalDataset strict_ds,
                       std::move(strict_builder).Build());
  ASSERT_EQ(strict_ds.ncol(), 1);
  EXPECT_EQ(strict_ds.data_spec().columns(0).name(), "keep");
}

TEST(VerticalDatasetBuilderTest, AllFilteredBatchStillAdvancesRowCount) {
  const std::vector<float> v1 = {1.0f, 2.0f};
  const std::vector<float> v2 = {10.0f, 20.0f};

  // Batch 1 contains only a filtered-out column; batch 2 introduces "keep".
  // "keep" must be backfilled with 2 NAs so rows stay aligned.
  ASSERT_OK_AND_ASSIGN(auto builder,
                       VerticalDatasetBuilder::Create(
                           {}, BuildOptions{}, std::vector<std::string>{"keep"}));
  RecordBatch batch(2);
  ASSERT_OK(batch.Add("ignored", v1));
  ASSERT_OK(builder.Add(batch));

  batch.Reset(2);
  ASSERT_OK(batch.Add("keep", v2));
  ASSERT_OK(builder.Add(batch));

  ASSERT_OK_AND_ASSIGN(const VerticalDataset ds, std::move(builder).Build());
  EXPECT_EQ(ds.nrow(), 4);
  EXPECT_EQ(ds.data_spec().created_num_rows(), 4);
  ASSERT_EQ(ds.ncol(), 1);
  ASSERT_OK_AND_ASSIGN(
      const auto* keep_col,
      ds.ColumnWithCastWithStatus<VerticalDataset::NumericalColumn>(0));
  ASSERT_EQ(keep_col->nrows(), 4);
  EXPECT_TRUE(keep_col->IsNa(0));
  EXPECT_TRUE(keep_col->IsNa(1));
  EXPECT_FLOAT_EQ(keep_col->values()[2], 10.0f);
  EXPECT_FLOAT_EQ(keep_col->values()[3], 20.0f);

  // If no column is ever accepted, row count is still recorded.
  ASSERT_OK_AND_ASSIGN(
      auto empty_cols_builder,
      VerticalDatasetBuilder::Create({}, BuildOptions{},
                                     std::vector<std::string>{"missing"}));
  batch.Reset(2);
  ASSERT_OK(batch.Add("ignored", v1));
  ASSERT_OK(empty_cols_builder.Add(batch));
  ASSERT_OK_AND_ASSIGN(const VerticalDataset empty_cols_ds,
                       std::move(empty_cols_builder).Build());
  EXPECT_EQ(empty_cols_ds.nrow(), 2);
  EXPECT_EQ(empty_cols_ds.data_spec().created_num_rows(), 2);
  EXPECT_EQ(empty_cols_ds.ncol(), 0);
}

TEST(VerticalDatasetBuilderTest, AbsentLateAndReorderedColumns) {
  const std::vector<float> a1 = {1.0f, 2.0f};
  const std::vector<float> b1 = {3.0f, 4.0f};
  const std::vector<float> b2 = {5.0f, 6.0f};
  const std::vector<float> c2 = {10.0f, 20.0f};
  const std::vector<float> a3 = {100.0f};
  const std::vector<float> b3 = {200.0f};

  ASSERT_OK_AND_ASSIGN(auto builder, VerticalDatasetBuilder::Create());

  // Batch 1 (rows 0..1): ["a", "b"].
  RecordBatch batch(2);
  ASSERT_OK(batch.Add("a", a1));
  ASSERT_OK(batch.Add("b", b1));
  ASSERT_OK(builder.Add(batch));

  // Batch 2 (rows 2..3): "a" absent, "c" appears late (backfilled with 2 NAs),
  // order reversed relative to existing slots: ["c", "b"].
  batch.Reset(2);
  ASSERT_OK(batch.Add("c", c2));
  ASSERT_OK(batch.Add("b", b2));
  ASSERT_OK(builder.Add(batch));

  // Batch 3 (row 4): ["b", "a"], "c" absent.
  batch.Reset(1);
  ASSERT_OK(batch.Add("b", b3));
  ASSERT_OK(batch.Add("a", a3));
  ASSERT_OK(builder.Add(batch));

  ASSERT_OK_AND_ASSIGN(const VerticalDataset ds, std::move(builder).Build());
  EXPECT_EQ(ds.nrow(), 5);
  ASSERT_EQ(ds.ncol(), 3);
  EXPECT_EQ(ds.data_spec().columns(0).name(), "a");
  EXPECT_EQ(ds.data_spec().columns(1).name(), "b");
  EXPECT_EQ(ds.data_spec().columns(2).name(), "c");

  ASSERT_OK_AND_ASSIGN(
      const auto* a_col,
      ds.ColumnWithCastWithStatus<VerticalDataset::NumericalColumn>(0));
  EXPECT_FLOAT_EQ(a_col->values()[0], 1.0f);
  EXPECT_FLOAT_EQ(a_col->values()[1], 2.0f);
  EXPECT_TRUE(a_col->IsNa(2));
  EXPECT_TRUE(a_col->IsNa(3));
  EXPECT_FLOAT_EQ(a_col->values()[4], 100.0f);

  ASSERT_OK_AND_ASSIGN(
      const auto* b_col,
      ds.ColumnWithCastWithStatus<VerticalDataset::NumericalColumn>(1));
  EXPECT_THAT(b_col->values(), ElementsAre(3.0f, 4.0f, 5.0f, 6.0f, 200.0f));

  ASSERT_OK_AND_ASSIGN(
      const auto* c_col,
      ds.ColumnWithCastWithStatus<VerticalDataset::NumericalColumn>(2));
  EXPECT_TRUE(c_col->IsNa(0));
  EXPECT_TRUE(c_col->IsNa(1));
  EXPECT_FLOAT_EQ(c_col->values()[2], 10.0f);
  EXPECT_FLOAT_EQ(c_col->values()[3], 20.0f);
  EXPECT_TRUE(c_col->IsNa(4));
}

TEST(VerticalDatasetBuilderTest, ValidityBitmapMasksMissingValues) {
  proto::DataSpecificationGuide guide;
  auto* cg = guide.add_column_guides();
  cg->set_column_name_pattern("^flag$");
  cg->set_type(proto::ColumnType::BOOLEAN);

  // Row 1 is marked invalid by the bitmap; its raw payload (99.0f / 42) must
  // be ignored rather than validated or read as a value.
  const std::vector<float> x_vals = {
      1.0f, std::numeric_limits<float>::infinity(), 3.0f};
  const std::vector<int32_t> flag_vals = {0, 42, 1};
  const std::array<uint8_t, 1> bitmap_bytes = {0b101};  // rows 0 and 2 valid.
  ASSERT_OK_AND_ASSIGN(const ValidityBitmap validity,
                       ValidityBitmap::Create(bitmap_bytes, 3));

  ASSERT_OK_AND_ASSIGN(auto builder, VerticalDatasetBuilder::Create(guide));
  RecordBatch batch(3);
  ASSERT_OK(batch.Add("x", x_vals, validity));
  ASSERT_OK(batch.Add("flag", flag_vals, validity));
  ASSERT_OK(builder.Add(batch));

  ASSERT_OK_AND_ASSIGN(const VerticalDataset ds, std::move(builder).Build());
  ASSERT_OK_AND_ASSIGN(
      const auto* x_col,
      ds.ColumnWithCastWithStatus<VerticalDataset::NumericalColumn>(0));
  EXPECT_FLOAT_EQ(x_col->values()[0], 1.0f);
  EXPECT_TRUE(x_col->IsNa(1));
  EXPECT_FLOAT_EQ(x_col->values()[2], 3.0f);

  ASSERT_OK_AND_ASSIGN(
      const auto* flag_col,
      ds.ColumnWithCastWithStatus<VerticalDataset::BooleanColumn>(1));
  EXPECT_THAT(flag_col->values(),
              ElementsAre(0, VerticalDataset::BooleanColumn::kNaValue, 1));
}

TEST(VerticalDatasetBuilderTest, RejectsInvalidOptionsDuplicatesAndRawType) {
  // Duplicate in columns filter.
  EXPECT_THAT(
      VerticalDatasetBuilder::Create({}, BuildOptions{},
                                     std::vector<std::string>{"a", "a"})
          .status(),
      StatusIs(absl::StatusCode::kInvalidArgument, "a"));

  // Unsupported finite stats window fails fast.
  proto::DataSpecificationGuide stats_cap_guide;
  stats_cap_guide.set_max_num_scanned_rows_to_accumulate_statistics(100);
  EXPECT_THAT(VerticalDatasetBuilder::Create(stats_cap_guide).status(),
              StatusIs(absl::StatusCode::kUnimplemented));

  // Duplicate column in DataSpecification.
  proto::DataSpecification dup_spec;
  auto* d0 = dup_spec.add_columns();
  d0->set_name("x");
  d0->set_type(proto::ColumnType::NUMERICAL);
  auto* d1 = dup_spec.add_columns();
  d1->set_name("x");
  d1->set_type(proto::ColumnType::NUMERICAL);
  EXPECT_THAT(VerticalDatasetBuilder::CreateWithDataSpec(dup_spec).status(),
              StatusIs(absl::StatusCode::kInvalidArgument, "x"));

  // Duplicate and unknown required_columns.
  proto::DataSpecification spec;
  auto* s0 = spec.add_columns();
  s0->set_name("a");
  s0->set_type(proto::ColumnType::NUMERICAL);
  EXPECT_THAT(
      VerticalDatasetBuilder::CreateWithDataSpec(
          spec, BuildOptions{}, std::vector<std::string>{"a", "a"})
          .status(),
      StatusIs(absl::StatusCode::kInvalidArgument, "a"));
  EXPECT_THAT(
      VerticalDatasetBuilder::CreateWithDataSpec(
          spec, BuildOptions{}, std::vector<std::string>{"nope"})
          .status(),
      StatusIs(absl::StatusCode::kInvalidArgument, "nope"));

  const std::vector<float> f_vals = {1.0f, 2.0f};
  const std::vector<double> d_vals = {1.0, 2.0};

  // Duplicate names in one batch.
  ASSERT_OK_AND_ASSIGN(auto b1, VerticalDatasetBuilder::Create());
  RecordBatch dup_batch(2);
  ASSERT_OK(dup_batch.Add("x", f_vals));
  ASSERT_OK(dup_batch.Add("x", f_vals));
  EXPECT_THAT(b1.Add(dup_batch),
              StatusIs(absl::StatusCode::kInvalidArgument, "x"));

  // RawType change across batches (float -> double).
  ASSERT_OK_AND_ASSIGN(auto b2, VerticalDatasetBuilder::Create());
  RecordBatch batch(2);
  ASSERT_OK(batch.Add("x", f_vals));
  ASSERT_OK(b2.Add(batch));

  batch.Reset(2);
  ASSERT_OK(batch.Add("x", d_vals));
  EXPECT_THAT(b2.Add(batch), StatusIs(absl::StatusCode::kInvalidArgument, "x"));
}

TEST(VerticalDatasetBuilderTest, UnsupportedAndUnimplementedColumnTypes) {
  const std::vector<float> vals = {1.0f, 2.0f};

  // Permanently unsupported type in ColumnGuide mentions ignore_column=true.
  proto::DataSpecificationGuide guide;
  auto* cg = guide.add_column_guides();
  cg->set_column_name_pattern("^bad$");
  cg->set_type(proto::ColumnType::NUMERICAL_SET);
  ASSERT_OK_AND_ASSIGN(auto builder, VerticalDatasetBuilder::Create(guide));
  RecordBatch batch(2);
  ASSERT_OK(batch.Add("bad", vals));
  EXPECT_THAT(builder.Add(batch),
              StatusIs(absl::StatusCode::kInvalidArgument, "ignore_column"));

  // Permanently unsupported type in CreateWithDataSpec does not suggest
  // ColumnGuide.
  proto::DataSpecification bad_spec;
  auto* bad_col = bad_spec.add_columns();
  bad_col->set_name("bad");
  bad_col->set_type(proto::ColumnType::NUMERICAL_SET);
  const absl::Status bad_spec_status =
      VerticalDatasetBuilder::CreateWithDataSpec(bad_spec).status();
  EXPECT_THAT(bad_spec_status,
              StatusIs(absl::StatusCode::kInvalidArgument, "bad"));
  EXPECT_EQ(bad_spec_status.message().find("ColumnGuide"), std::string::npos);

  // Not-yet-implemented types return UnimplementedError in both modes.
  proto::DataSpecificationGuide cat_guide;
  auto* cat_cg = cat_guide.add_column_guides();
  cat_cg->set_column_name_pattern("^cat$");
  cat_cg->set_type(proto::ColumnType::CATEGORICAL);
  ASSERT_OK_AND_ASSIGN(auto cat_builder,
                       VerticalDatasetBuilder::Create(cat_guide));
  RecordBatch cat_batch(2);
  ASSERT_OK(cat_batch.Add("cat", vals));
  EXPECT_THAT(cat_builder.Add(cat_batch),
              StatusIs(absl::StatusCode::kUnimplemented, "cat"));

  proto::DataSpecification cat_spec;
  auto* cat_col = cat_spec.add_columns();
  cat_col->set_name("cat");
  cat_col->set_type(proto::ColumnType::CATEGORICAL);
  EXPECT_THAT(VerticalDatasetBuilder::CreateWithDataSpec(cat_spec).status(),
              StatusIs(absl::StatusCode::kUnimplemented, "cat"));
}

TEST(VerticalDatasetBuilderTest, CancellationStopsAddAndBuild) {
  const std::vector<float> vals = {1.0f, 2.0f};
  RecordBatch batch(2);
  ASSERT_OK(batch.Add("x", vals));

  // Cancelled before Add().
  std::atomic<bool> stop_add(true);
  BuildOptions add_opts;
  add_opts.stop = &stop_add;
  ASSERT_OK_AND_ASSIGN(auto b1, VerticalDatasetBuilder::Create({}, add_opts));
  EXPECT_THAT(b1.Add(batch), StatusIs(absl::StatusCode::kCancelled));
  EXPECT_THAT(std::move(b1).Build().status(),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  // Cancelled after Add(), before Build().
  std::atomic<bool> stop_build(false);
  BuildOptions build_opts;
  build_opts.stop = &stop_build;
  ASSERT_OK_AND_ASSIGN(auto b2, VerticalDatasetBuilder::Create({}, build_opts));
  ASSERT_OK(b2.Add(batch));
  stop_build.store(true);
  EXPECT_THAT(std::move(b2).Build().status(),
              StatusIs(absl::StatusCode::kCancelled));
}

TEST(VerticalDatasetBuilderTest, MultiThreadedMatchesSingleThreaded) {
  // Exceed kParallelThreshold (10,000) so parallel path executes.
  constexpr size_t kNumRows = 2500;
  constexpr size_t kNumCols = 8;

  std::vector<std::vector<float>> columns(kNumCols,
                                          std::vector<float>(kNumRows));
  for (size_t c = 0; c < kNumCols; ++c) {
    for (size_t r = 0; r < kNumRows; ++r) {
      columns[c][r] = static_cast<float>((r * (c + 1)) % 97) * 0.25f;
    }
  }

  proto::DataSpecificationGuide guide;
  guide.set_detect_numerical_as_discretized_numerical(true);

  RecordBatch batch(kNumRows);
  for (size_t c = 0; c < kNumCols; ++c) {
    ASSERT_OK(batch.Add(absl::StrCat("f", c), columns[c]));
  }

  BuildOptions single_opts;
  single_opts.num_threads = 1;
  ASSERT_OK_AND_ASSIGN(auto single_builder,
                       VerticalDatasetBuilder::Create(guide, single_opts));
  ASSERT_OK(single_builder.Add(batch));
  ASSERT_OK_AND_ASSIGN(const VerticalDataset single_ds,
                       std::move(single_builder).Build());

  BuildOptions multi_opts;
  multi_opts.num_threads = 4;
  ASSERT_OK_AND_ASSIGN(auto multi_builder,
                       VerticalDatasetBuilder::Create(guide, multi_opts));
  ASSERT_OK(multi_builder.Add(batch));
  ASSERT_OK_AND_ASSIGN(const VerticalDataset multi_ds,
                       std::move(multi_builder).Build());

  ASSERT_EQ(single_ds.ncol(), multi_ds.ncol());
  ASSERT_EQ(single_ds.nrow(), multi_ds.nrow());
  for (int c = 0; c < single_ds.ncol(); ++c) {
    EXPECT_EQ(single_ds.data_spec().columns(c).name(),
              multi_ds.data_spec().columns(c).name());
    EXPECT_THAT(
        single_ds.data_spec().columns(c).numerical().mean(),
        DoubleNear(multi_ds.data_spec().columns(c).numerical().mean(), 1e-12));
    const auto& s_disc =
        single_ds.data_spec().columns(c).discretized_numerical();
    const auto& m_disc =
        multi_ds.data_spec().columns(c).discretized_numerical();
    EXPECT_EQ(std::vector<float>(s_disc.boundaries().begin(),
                                 s_disc.boundaries().end()),
              std::vector<float>(m_disc.boundaries().begin(),
                                 m_disc.boundaries().end()));
    using DiscCol = VerticalDataset::DiscretizedNumericalColumn;
    ASSERT_OK_AND_ASSIGN(const auto* s_col,
                         single_ds.ColumnWithCastWithStatus<DiscCol>(c));
    ASSERT_OK_AND_ASSIGN(const auto* m_col,
                         multi_ds.ColumnWithCastWithStatus<DiscCol>(c));
    EXPECT_EQ(s_col->values(), m_col->values());
  }

  // Parallel error propagation poisons the builder.
  columns[kNumCols - 1][100] = std::numeric_limits<float>::infinity();
  RecordBatch bad_batch(kNumRows);
  for (size_t c = 0; c < kNumCols; ++c) {
    ASSERT_OK(bad_batch.Add(absl::StrCat("f", c), columns[c]));
  }
  ASSERT_OK_AND_ASSIGN(auto err_builder,
                       VerticalDatasetBuilder::Create(guide, multi_opts));
  EXPECT_THAT(err_builder.Add(bad_batch),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(std::move(err_builder).Build().status(),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST(VerticalDatasetBuilderTest, DenseMatrixHelperFloatAndDouble) {
  // 3 rows x 2 columns (row-major). Column "y" has only 0.0f/1.0f but stays
  // DISCRETIZED_NUMERICAL (typed float does not silently become BOOLEAN).
  const std::vector<float> f_matrix = {1.0f, 0.0f,  //
                                       2.0f, 1.0f,  //
                                       3.0f, 0.0f};
  const std::vector<std::string> names = {"x", "y"};

  proto::DataSpecificationGuide guide;
  guide.set_detect_numerical_as_discretized_numerical(true);

  ASSERT_OK_AND_ASSIGN(
      const VerticalDataset f_ds,
      CreateVerticalDatasetFromDenseMatrix(f_matrix, names, guide));
  EXPECT_EQ(f_ds.nrow(), 3);
  ASSERT_EQ(f_ds.ncol(), 2);
  EXPECT_EQ(f_ds.data_spec().columns(0).type(),
            proto::ColumnType::DISCRETIZED_NUMERICAL);
  EXPECT_EQ(f_ds.data_spec().columns(1).type(),
            proto::ColumnType::DISCRETIZED_NUMERICAL);
  EXPECT_THAT(f_ds.data_spec().columns(0).discretized_numerical().boundaries(),
              Not(IsEmpty()));

  const std::vector<double> d_matrix = {10.5, 20.5,  //
                                        30.5, 40.5};
  ASSERT_OK_AND_ASSIGN(const VerticalDataset d_ds,
                       CreateVerticalDatasetFromDenseMatrix(d_matrix, names));
  EXPECT_EQ(d_ds.nrow(), 2);
  EXPECT_EQ(d_ds.data_spec().columns(0).dtype(), proto::DTYPE_FLOAT64);
  ASSERT_OK_AND_ASSIGN(
      const auto* x_col,
      d_ds.ColumnWithCastWithStatus<VerticalDataset::NumericalColumn>(0));
  EXPECT_THAT(x_col->values(), ElementsAre(10.5f, 30.5f));

  // Zero-row matrix succeeds with 0 rows and all named columns.
  const std::vector<float> empty_matrix;
  ASSERT_OK_AND_ASSIGN(
      const VerticalDataset empty_ds,
      CreateVerticalDatasetFromDenseMatrix(empty_matrix, names));
  EXPECT_EQ(empty_ds.nrow(), 0);
  EXPECT_EQ(empty_ds.ncol(), 2);

  // Empty column_names and non-multiple matrix size error.
  const std::vector<std::string> no_names;
  EXPECT_THAT(CreateVerticalDatasetFromDenseMatrix(f_matrix, no_names).status(),
              StatusIs(absl::StatusCode::kInvalidArgument));
  const std::vector<float> bad_matrix = {1.0f, 2.0f, 3.0f};
  EXPECT_THAT(CreateVerticalDatasetFromDenseMatrix(bad_matrix, names).status(),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace yggdrasil_decision_forests::dataset

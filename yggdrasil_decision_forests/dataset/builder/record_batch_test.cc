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

#include "yggdrasil_decision_forests/dataset/builder/record_batch.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "yggdrasil_decision_forests/dataset/data_spec.pb.h"
#include "yggdrasil_decision_forests/utils/strided_span.h"
#include "yggdrasil_decision_forests/utils/test.h"

namespace yggdrasil_decision_forests::dataset {
namespace {

using test::StatusIs;
using ::testing::ElementsAre;
using ::testing::IsEmpty;

template <typename T, typename = void>
struct CanAddToRecordBatch : std::false_type {};

template <typename T>
struct CanAddToRecordBatch<
    T, std::void_t<decltype(std::declval<RecordBatch&>().Add(
           "col", std::declval<T>()))>> : std::true_type {};

template <typename T, typename = void>
struct CanCreateValidityBitmap : std::false_type {};

template <typename T>
struct CanCreateValidityBitmap<
    T, std::void_t<decltype(ValidityBitmap::Create(std::declval<T>(), 1))>>
    : std::true_type {};

// Lvalue owning containers and rvalue/lvalue non-owning views are allowed.
static_assert(CanAddToRecordBatch<const std::vector<float>&>::value);
static_assert(CanAddToRecordBatch<const std::vector<double>&>::value);
static_assert(CanAddToRecordBatch<const std::vector<int32_t>&>::value);
static_assert(CanAddToRecordBatch<const std::vector<uint64_t>&>::value);
static_assert(CanAddToRecordBatch<const std::array<float, 2>&>::value);
static_assert(CanAddToRecordBatch<absl::Span<const float>&&>::value);
static_assert(CanAddToRecordBatch<absl::Span<float>&&>::value);
static_assert(CanAddToRecordBatch<utils::StridedSpan<float>&&>::value);

// Bit-packed std::vector<bool> and rvalue owning containers are rejected at
// compile time to prevent dangling views.
static_assert(!CanAddToRecordBatch<const std::vector<bool>&>::value);
static_assert(!CanAddToRecordBatch<std::vector<float>&&>::value);
static_assert(!CanAddToRecordBatch<std::vector<double>&&>::value);
static_assert(!CanAddToRecordBatch<std::array<int32_t, 2>&&>::value);

// ValidityBitmap rejects rvalue owning byte containers while allowing lvalues
// and spans.
static_assert(CanCreateValidityBitmap<const std::vector<uint8_t>&>::value);
static_assert(CanCreateValidityBitmap<const std::array<uint8_t, 1>&>::value);
static_assert(CanCreateValidityBitmap<absl::Span<const uint8_t>&&>::value);
static_assert(CanCreateValidityBitmap<absl::Span<uint8_t>&&>::value);
static_assert(!CanCreateValidityBitmap<std::vector<uint8_t>&&>::value);
static_assert(!CanCreateValidityBitmap<std::array<uint8_t, 1>&&>::value);

template <typename T>
std::vector<T> ReadColumnValues(const internal::RawColumn& col) {
  const auto& span = std::get<utils::StridedSpan<T>>(col.values);
  std::vector<T> result;
  result.reserve(span.size());
  for (size_t i = 0; i < span.size(); ++i) {
    result.push_back(span[i]);
  }
  return result;
}

TEST(RecordBatchTest, DefaultConstructedIsEmpty) {
  const RecordBatch batch;
  EXPECT_EQ(batch.num_rows(), 0);
  EXPECT_EQ(batch.num_columns(), 0);
  EXPECT_THAT(internal::RecordBatchAccess::Columns(batch), IsEmpty());
}

TEST(RecordBatchTest, ConstructedWithNumRows) {
  const RecordBatch batch(42);
  EXPECT_EQ(batch.num_rows(), 42);
  EXPECT_EQ(batch.num_columns(), 0);
  EXPECT_THAT(internal::RecordBatchAccess::Columns(batch), IsEmpty());
}

TEST(RecordBatchTest, AllNumericScalarOverloadsAndAutoDType) {
  const std::vector<float> f32 = {1.5f, -2.5f};
  const std::vector<double> f64 = {3.25, -4.75};
  const std::vector<int8_t> i8 = {-8, 127};
  const std::vector<int16_t> i16 = {-1000, 2000};
  const std::vector<int32_t> i32 = {-100000, 200000};
  const std::vector<int64_t> i64 = {-10000000000LL, 20000000000LL};
  const std::vector<uint8_t> u8 = {0, 255};
  const std::vector<uint16_t> u16 = {10, 65535};
  const std::vector<uint32_t> u32 = {100, 4000000000U};
  const std::vector<uint64_t> u64 = {1, std::numeric_limits<uint64_t>::max()};
  const std::array<bool, 2> b = {true, false};

  RecordBatch batch(2);
  ASSERT_OK(batch.Add("f32", f32));
  ASSERT_OK(batch.Add("f64", f64));
  ASSERT_OK(batch.Add("i8", i8));
  ASSERT_OK(batch.Add("i16", i16));
  ASSERT_OK(batch.Add("i32", i32));
  ASSERT_OK(batch.Add("i64", i64));
  ASSERT_OK(batch.Add("u8", u8));
  ASSERT_OK(batch.Add("u16", u16));
  ASSERT_OK(batch.Add("u32", u32));
  ASSERT_OK(batch.Add("u64", u64));
  ASSERT_OK(batch.Add("b", b));

  EXPECT_EQ(batch.num_rows(), 2);
  EXPECT_EQ(batch.num_columns(), 11);

  const absl::Span<const internal::RawColumn> cols =
      internal::RecordBatchAccess::Columns(batch);
  ASSERT_EQ(cols.size(), 11);

  EXPECT_EQ(cols[0].name, "f32");
  EXPECT_EQ(cols[0].dtype, proto::DTYPE_FLOAT32);
  EXPECT_THAT(ReadColumnValues<float>(cols[0]), ElementsAre(1.5f, -2.5f));

  EXPECT_EQ(cols[1].name, "f64");
  EXPECT_EQ(cols[1].dtype, proto::DTYPE_FLOAT64);
  EXPECT_THAT(ReadColumnValues<double>(cols[1]), ElementsAre(3.25, -4.75));

  EXPECT_EQ(cols[2].name, "i8");
  EXPECT_EQ(cols[2].dtype, proto::DTYPE_INT8);
  EXPECT_THAT(ReadColumnValues<int8_t>(cols[2]), ElementsAre(-8, 127));

  EXPECT_EQ(cols[3].name, "i16");
  EXPECT_EQ(cols[3].dtype, proto::DTYPE_INT16);
  EXPECT_THAT(ReadColumnValues<int16_t>(cols[3]), ElementsAre(-1000, 2000));

  EXPECT_EQ(cols[4].name, "i32");
  EXPECT_EQ(cols[4].dtype, proto::DTYPE_INT32);
  EXPECT_THAT(ReadColumnValues<int32_t>(cols[4]), ElementsAre(-100000, 200000));

  EXPECT_EQ(cols[5].name, "i64");
  EXPECT_EQ(cols[5].dtype, proto::DTYPE_INT64);
  EXPECT_THAT(ReadColumnValues<int64_t>(cols[5]),
              ElementsAre(-10000000000LL, 20000000000LL));

  EXPECT_EQ(cols[6].name, "u8");
  EXPECT_EQ(cols[6].dtype, proto::DTYPE_UINT8);
  EXPECT_THAT(ReadColumnValues<uint8_t>(cols[6]), ElementsAre(0, 255));

  EXPECT_EQ(cols[7].name, "u16");
  EXPECT_EQ(cols[7].dtype, proto::DTYPE_UINT16);
  EXPECT_THAT(ReadColumnValues<uint16_t>(cols[7]), ElementsAre(10, 65535));

  EXPECT_EQ(cols[8].name, "u32");
  EXPECT_EQ(cols[8].dtype, proto::DTYPE_UINT32);
  EXPECT_THAT(ReadColumnValues<uint32_t>(cols[8]),
              ElementsAre(100U, 4000000000U));

  EXPECT_EQ(cols[9].name, "u64");
  EXPECT_EQ(cols[9].dtype, proto::DTYPE_UINT64);
  EXPECT_THAT(ReadColumnValues<uint64_t>(cols[9]),
              ElementsAre(1ULL, std::numeric_limits<uint64_t>::max()));

  EXPECT_EQ(cols[10].name, "b");
  EXPECT_EQ(cols[10].dtype, proto::DTYPE_BOOL);
  EXPECT_THAT(ReadColumnValues<bool>(cols[10]), ElementsAre(true, false));
}

TEST(RecordBatchTest, RejectsMismatchedRowCountWithoutMutatingBatch) {
  const std::vector<float> two_vals = {1.0f, 2.0f};
  const std::vector<float> three_vals = {1.0f, 2.0f, 3.0f};
  RecordBatch batch(2);
  ASSERT_OK(batch.Add("good", two_vals));

  EXPECT_THAT(batch.Add("bad", three_vals),
              StatusIs(absl::StatusCode::kInvalidArgument, "bad"));
  EXPECT_EQ(batch.num_columns(), 1);
  EXPECT_EQ(internal::RecordBatchAccess::Columns(batch).size(), 1);
}

TEST(RecordBatchTest, RejectsMismatchedValidityBitmapSize) {
  const std::vector<float> two_vals = {1.0f, 2.0f};
  const std::array<uint8_t, 1> mask_bytes = {0b111};
  ASSERT_OK_AND_ASSIGN(const ValidityBitmap three_bit_mask,
                       ValidityBitmap::Create(mask_bytes, /*num_bits=*/3));

  RecordBatch batch(2);
  EXPECT_THAT(batch.Add("x", two_vals, three_bit_mask),
              StatusIs(absl::StatusCode::kInvalidArgument, "x"));
  EXPECT_EQ(batch.num_columns(), 0);
}

TEST(RecordBatchTest, ExplicitDTypeOverride) {
  const std::vector<float> values = {1.0f, 2.0f};
  RecordBatch batch(2);
  ASSERT_OK(batch.Add("as_f16", values, {}, proto::DTYPE_FLOAT16));

  const absl::Span<const internal::RawColumn> cols =
      internal::RecordBatchAccess::Columns(batch);
  ASSERT_EQ(cols.size(), 1);
  EXPECT_EQ(cols[0].dtype, proto::DTYPE_FLOAT16);
  EXPECT_THAT(ReadColumnValues<float>(cols[0]), ElementsAre(1.0f, 2.0f));
}

TEST(RecordBatchTest, SupportsSpansAndStridedViews) {
  // Row-major 3x2 matrix.
  std::vector<double> matrix = {1.0, 10.0,  //
                                2.0, 20.0,  //
                                3.0, 30.0};
  const double constant = 7.5;
  bool bool_array[3] = {false, true, true};

  RecordBatch batch(3);
  ASSERT_OK(batch.Add("col0", utils::StridedSpan<double>(matrix.data(),
                                                         /*size=*/3,
                                                         /*item_stride=*/2)));
  ASSERT_OK(batch.Add("col1_rev", utils::StridedSpan<double>(
                                      matrix.data() + 5,
                                      /*size=*/3,
                                      /*item_stride=*/-2)));
  ASSERT_OK(batch.Add("const", utils::StridedSpan<double>(&constant,
                                                          /*size=*/3,
                                                          /*item_stride=*/0)));
  ASSERT_OK(batch.Add("span_mut", absl::MakeSpan(matrix).subspan(0, 3)));
  ASSERT_OK(batch.Add("span_const", absl::MakeConstSpan(matrix).subspan(3, 3)));
  ASSERT_OK(batch.Add("bool_arr", bool_array));

  const absl::Span<const internal::RawColumn> cols =
      internal::RecordBatchAccess::Columns(batch);
  ASSERT_EQ(cols.size(), 6);
  EXPECT_THAT(ReadColumnValues<double>(cols[0]), ElementsAre(1.0, 2.0, 3.0));
  EXPECT_THAT(ReadColumnValues<double>(cols[1]), ElementsAre(30.0, 20.0, 10.0));
  EXPECT_THAT(ReadColumnValues<double>(cols[2]), ElementsAre(7.5, 7.5, 7.5));
  EXPECT_THAT(ReadColumnValues<double>(cols[3]), ElementsAre(1.0, 10.0, 2.0));
  EXPECT_THAT(ReadColumnValues<double>(cols[4]), ElementsAre(20.0, 3.0, 30.0));
  EXPECT_THAT(ReadColumnValues<bool>(cols[5]), ElementsAre(false, true, true));
}

TEST(RecordBatchTest, CopiesColumnNamesFromTemporaries) {
  const std::vector<float> values = {1.0f, 2.0f};
  RecordBatch batch(2);
  for (int i = 0; i < 4; ++i) {
    ASSERT_OK(batch.Add(
        absl::StrCat("long_temporary_column_name_for_lifetime_test_", i),
        values));
  }

  const absl::Span<const internal::RawColumn> cols =
      internal::RecordBatchAccess::Columns(batch);
  ASSERT_EQ(cols.size(), 4);
  EXPECT_EQ(cols[0].name, "long_temporary_column_name_for_lifetime_test_0");
  EXPECT_EQ(cols[1].name, "long_temporary_column_name_for_lifetime_test_1");
  EXPECT_EQ(cols[2].name, "long_temporary_column_name_for_lifetime_test_2");
  EXPECT_EQ(cols[3].name, "long_temporary_column_name_for_lifetime_test_3");
}

TEST(RecordBatchTest, ResetPreservesCapacityAndReusesNameBuffers) {
  const std::vector<float> f_vals = {1.0f, 2.0f};
  const std::vector<int32_t> i_vals = {10, 20, 30};
  const std::string long_name_0(64, 'a');
  const std::string long_name_1(64, 'b');

  RecordBatch batch(2);
  ASSERT_OK(batch.Add(long_name_0, f_vals));
  ASSERT_OK(batch.Add(long_name_1, f_vals));

  const absl::Span<const internal::RawColumn> first_cols =
      internal::RecordBatchAccess::Columns(batch);
  ASSERT_EQ(first_cols.size(), 2);
  const internal::RawColumn* const first_vec_data = first_cols.data();
  const char* const first_name0_data = first_cols[0].name.data();
  const size_t first_name0_cap = first_cols[0].name.capacity();

  batch.Reset(3);
  EXPECT_EQ(batch.num_rows(), 3);
  EXPECT_EQ(batch.num_columns(), 0);
  EXPECT_THAT(internal::RecordBatchAccess::Columns(batch), IsEmpty());

  // Re-add fewer columns with a different type and shorter name; backing
  // storage and name buffer capacity should be reused without reallocation.
  ASSERT_OK(batch.Add("short_col", i_vals));
  EXPECT_EQ(batch.num_rows(), 3);
  EXPECT_EQ(batch.num_columns(), 1);

  const absl::Span<const internal::RawColumn> second_cols =
      internal::RecordBatchAccess::Columns(batch);
  ASSERT_EQ(second_cols.size(), 1);
  EXPECT_EQ(second_cols.data(), first_vec_data);
  EXPECT_EQ(second_cols[0].name, "short_col");
  EXPECT_EQ(second_cols[0].name.data(), first_name0_data);
  EXPECT_GE(second_cols[0].name.capacity(), first_name0_cap);
  EXPECT_EQ(second_cols[0].dtype, proto::DTYPE_INT32);
  EXPECT_THAT(ReadColumnValues<int32_t>(second_cols[0]),
              ElementsAre(10, 20, 30));
}

TEST(ValidityBitmapTest, EmptyBitmapIsAlwaysValid) {
  const ValidityBitmap bitmap;
  EXPECT_TRUE(bitmap.empty());
  EXPECT_EQ(bitmap.size(), 0);
  EXPECT_TRUE(bitmap.IsValid(0));
  EXPECT_TRUE(bitmap.IsValid(7));
  EXPECT_TRUE(bitmap.IsValid(1000));
}

TEST(ValidityBitmapTest, CreateValidatesBoundsAndOverflow) {
  const std::array<uint8_t, 1> one_byte = {0xFF};

  // Exact fit (8 bits) and exact fit with offset (5 + 3 = 8 bits) succeed.
  EXPECT_OK(ValidityBitmap::Create(one_byte, /*num_bits=*/8));
  EXPECT_OK(
      ValidityBitmap::Create(one_byte, /*num_bits=*/3, /*bit_offset=*/5));
  EXPECT_OK(ValidityBitmap::Create(absl::Span<const uint8_t>{},
                                   /*num_bits=*/0));

  // Exceeding buffer length fails.
  EXPECT_THAT(ValidityBitmap::Create(one_byte, /*num_bits=*/9).status(),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ValidityBitmap::Create(one_byte, /*num_bits=*/4, /*bit_offset=*/5)
                  .status(),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      ValidityBitmap::Create(absl::Span<const uint8_t>{}, /*num_bits=*/1)
          .status(),
      StatusIs(absl::StatusCode::kInvalidArgument));

  // Overflowing bit_offset + num_bits fails.
  EXPECT_THAT(ValidityBitmap::Create(one_byte, /*num_bits=*/1,
                                     std::numeric_limits<size_t>::max())
                  .status(),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ValidityBitmapTest, LsbFirstBitOrderAcrossBytes) {
  // Byte 0: 0b10100101 -> valid at 0, 2, 5, 7
  // Byte 1: 0b00001010 -> valid at 9, 11
  const std::array<uint8_t, 2> bytes = {0b10100101, 0b00001010};
  ASSERT_OK_AND_ASSIGN(
      const ValidityBitmap bitmap,
      ValidityBitmap::Create(bytes, /*num_bits=*/12, /*bit_offset=*/0));

  EXPECT_FALSE(bitmap.empty());
  EXPECT_EQ(bitmap.size(), 12);
  EXPECT_TRUE(bitmap.IsValid(0));
  EXPECT_FALSE(bitmap.IsValid(1));
  EXPECT_TRUE(bitmap.IsValid(2));
  EXPECT_FALSE(bitmap.IsValid(3));
  EXPECT_FALSE(bitmap.IsValid(4));
  EXPECT_TRUE(bitmap.IsValid(5));
  EXPECT_FALSE(bitmap.IsValid(6));
  EXPECT_TRUE(bitmap.IsValid(7));
  EXPECT_FALSE(bitmap.IsValid(8));
  EXPECT_TRUE(bitmap.IsValid(9));
  EXPECT_FALSE(bitmap.IsValid(10));
  EXPECT_TRUE(bitmap.IsValid(11));
}

TEST(ValidityBitmapTest, RespectsBitOffsetAndAttachesToColumn) {
  // Bits [0..15]: byte 0 = 0b10100000 (bits 5, 7 valid),
  //               byte 1 = 0b00000011 (bits 8, 9 valid).
  const std::array<uint8_t, 2> bytes = {0b10100000, 0b00000011};
  ASSERT_OK_AND_ASSIGN(
      const ValidityBitmap bitmap,
      ValidityBitmap::Create(bytes, /*num_bits=*/6, /*bit_offset=*/5));

  const std::vector<int32_t> values = {10, 20, 30, 40, 50, 60};
  RecordBatch batch(6);
  ASSERT_OK(batch.Add("x", values, bitmap));

  const absl::Span<const internal::RawColumn> cols =
      internal::RecordBatchAccess::Columns(batch);
  ASSERT_EQ(cols.size(), 1);
  EXPECT_FALSE(cols[0].validity.empty());
  EXPECT_EQ(cols[0].validity.size(), 6);
  EXPECT_EQ(cols[0].validity.bit_offset(), 5);
  EXPECT_TRUE(cols[0].validity.IsValid(0));   // bit 5
  EXPECT_FALSE(cols[0].validity.IsValid(1));  // bit 6
  EXPECT_TRUE(cols[0].validity.IsValid(2));   // bit 7
  EXPECT_TRUE(cols[0].validity.IsValid(3));   // bit 8
  EXPECT_TRUE(cols[0].validity.IsValid(4));   // bit 9
  EXPECT_FALSE(cols[0].validity.IsValid(5));  // bit 10
}

}  // namespace
}  // namespace yggdrasil_decision_forests::dataset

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

#ifndef YGGDRASIL_DECISION_FORESTS_DATASET_BUILDER_RECORD_BATCH_H_
#define YGGDRASIL_DECISION_FORESTS_DATASET_BUILDER_RECORD_BATCH_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "absl/base/attributes.h"
#include "absl/base/macros.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "yggdrasil_decision_forests/dataset/data_spec.pb.h"
#include "yggdrasil_decision_forests/utils/strided_span.h"

namespace yggdrasil_decision_forests::dataset {

// Arrow-compatible bounded optional per-column validity bitmap.
// Bit (bit_offset + i) == 1 means row i is valid; 0 means missing.
// A default-constructed (empty()) bitmap indicates no validity mask (all
// entries are treated as valid, and sentinels like NaN mark missing values).
class ABSL_ATTRIBUTE_VIEW ValidityBitmap {
 public:
  constexpr ValidityBitmap() noexcept = default;

  // Creates a bounded view over `bytes` covering `num_bits` rows starting at
  // `bit_offset`.
  static absl::StatusOr<ValidityBitmap> Create(absl::Span<const uint8_t> bytes,
                                               size_t num_bits,
                                               size_t bit_offset = 0);

  // Reject rvalue owning containers.
  template <typename C,
            typename = std::enable_if_t<
                !std::is_lvalue_reference_v<C> &&
                !std::is_same_v<std::decay_t<C>, absl::Span<const uint8_t>> &&
                !std::is_same_v<std::decay_t<C>, absl::Span<uint8_t>>>>
  static absl::StatusOr<ValidityBitmap> Create(C&& bytes, size_t num_bits,
                                               size_t bit_offset = 0) = delete;

  constexpr bool IsValid(size_t i) const noexcept {
    if (bytes_.empty()) return true;
    ABSL_HARDENING_ASSERT(i < num_bits_);
    const size_t bit = bit_offset_ + i;
    // Arrow-style LSB numbering, see
    // https://arrow.apache.org/docs/format/Columnar.html#validity-bitmaps
    return ((bytes_[bit / 8] >> (bit % 8)) & 1) != 0;
  }

  constexpr bool empty() const noexcept { return bytes_.empty(); }
  constexpr size_t size() const noexcept { return num_bits_; }
  constexpr size_t bit_offset() const noexcept { return bit_offset_; }
  constexpr absl::Span<const uint8_t> bytes() const noexcept { return bytes_; }

 private:
  constexpr ValidityBitmap(absl::Span<const uint8_t> bytes, size_t num_bits,
                           size_t bit_offset) noexcept
      : bytes_(bytes), num_bits_(num_bits), bit_offset_(bit_offset) {}

  absl::Span<const uint8_t> bytes_;
  size_t num_bits_ = 0;
  size_t bit_offset_ = 0;
};

class RecordBatch;

namespace internal {

template <typename T>
struct IsNonOwningView : std::false_type {};

template <typename T>
struct IsNonOwningView<utils::StridedSpan<T>> : std::true_type {};

template <typename T>
struct IsNonOwningView<absl::Span<T>> : std::true_type {};

using RawColumnValues =
    std::variant<utils::StridedSpan<float>, utils::StridedSpan<double>,
                 utils::StridedSpan<int8_t>, utils::StridedSpan<int16_t>,
                 utils::StridedSpan<int32_t>, utils::StridedSpan<int64_t>,
                 utils::StridedSpan<uint8_t>, utils::StridedSpan<uint16_t>,
                 utils::StridedSpan<uint32_t>, utils::StridedSpan<uint64_t>,
                 utils::StridedSpan<bool>>;

struct RawColumn {
  std::string name;
  RawColumnValues values;
  ValidityBitmap validity;
  proto::DType dtype = proto::DTYPE_INVALID;
};

struct RecordBatchAccess {
  static absl::Span<const RawColumn> Columns(const RecordBatch& batch);
};

}  // namespace internal

// A batch of rows stored by column in raw (pre-encoding) types.
// Copies column names, values are non-owning views.
class RecordBatch {
 public:
  RecordBatch() = default;
  explicit RecordBatch(size_t num_rows) : num_rows_(num_rows) {}

  RecordBatch(const RecordBatch&) = default;
  RecordBatch& operator=(const RecordBatch&) = default;

  RecordBatch(RecordBatch&& other) noexcept
      : num_rows_(std::exchange(other.num_rows_, 0)),
        num_columns_(std::exchange(other.num_columns_, 0)),
        columns_(std::move(other.columns_)) {}

  RecordBatch& operator=(RecordBatch&& other) noexcept {
    if (this != &other) {
      num_rows_ = std::exchange(other.num_rows_, 0);
      num_columns_ = std::exchange(other.num_columns_, 0);
      columns_ = std::move(other.columns_);
    }
    return *this;
  }

  void Reset(size_t num_rows);

  size_t num_rows() const { return num_rows_; }
  size_t num_columns() const { return num_columns_; }

  // Adds a scalar numeric or boolean column.
  // proto::DType is deduced automatically from the value type unless explicitly
  // overridden.
  // Note: std::vector<bool> is bit-packed and does not bind to
  // StridedSpan<bool>; pass bool[] or std::vector<uint8_t> instead.
  // Note: If dtype is not given, it's inferred automatically. If dtype is
  // given, it is not checked whether that dtype makes sense.
  absl::Status Add(absl::string_view name, utils::StridedSpan<float> values,
                   ValidityBitmap validity = {},
                   std::optional<proto::DType> dtype = std::nullopt);
  absl::Status Add(absl::string_view name, utils::StridedSpan<double> values,
                   ValidityBitmap validity = {},
                   std::optional<proto::DType> dtype = std::nullopt);
  absl::Status Add(absl::string_view name, utils::StridedSpan<int8_t> values,
                   ValidityBitmap validity = {},
                   std::optional<proto::DType> dtype = std::nullopt);
  absl::Status Add(absl::string_view name, utils::StridedSpan<int16_t> values,
                   ValidityBitmap validity = {},
                   std::optional<proto::DType> dtype = std::nullopt);
  absl::Status Add(absl::string_view name, utils::StridedSpan<int32_t> values,
                   ValidityBitmap validity = {},
                   std::optional<proto::DType> dtype = std::nullopt);
  absl::Status Add(absl::string_view name, utils::StridedSpan<int64_t> values,
                   ValidityBitmap validity = {},
                   std::optional<proto::DType> dtype = std::nullopt);
  absl::Status Add(absl::string_view name, utils::StridedSpan<uint8_t> values,
                   ValidityBitmap validity = {},
                   std::optional<proto::DType> dtype = std::nullopt);
  absl::Status Add(absl::string_view name, utils::StridedSpan<uint16_t> values,
                   ValidityBitmap validity = {},
                   std::optional<proto::DType> dtype = std::nullopt);
  absl::Status Add(absl::string_view name, utils::StridedSpan<uint32_t> values,
                   ValidityBitmap validity = {},
                   std::optional<proto::DType> dtype = std::nullopt);
  absl::Status Add(absl::string_view name, utils::StridedSpan<uint64_t> values,
                   ValidityBitmap validity = {},
                   std::optional<proto::DType> dtype = std::nullopt);
  absl::Status Add(absl::string_view name, utils::StridedSpan<bool> values,
                   ValidityBitmap validity = {},
                   std::optional<proto::DType> dtype = std::nullopt);

  // Reject rvalue owning containers.
  template <typename C, typename = std::enable_if_t<
                            !std::is_lvalue_reference_v<C> &&
                            !internal::IsNonOwningView<std::decay_t<C>>::value>>
  absl::Status Add(absl::string_view name, C&& values,
                   ValidityBitmap validity = {},
                   std::optional<proto::DType> dtype = std::nullopt) = delete;

 private:
  friend struct internal::RecordBatchAccess;

  absl::Status AddColumn(absl::string_view name, size_t num_values,
                         internal::RawColumnValues values,
                         ValidityBitmap validity, proto::DType dtype);

  size_t num_rows_ = 0;
  size_t num_columns_ = 0;
  std::vector<internal::RawColumn> columns_;
};

}  // namespace yggdrasil_decision_forests::dataset

#endif  // YGGDRASIL_DECISION_FORESTS_DATASET_BUILDER_RECORD_BATCH_H_

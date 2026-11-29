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

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "yggdrasil_decision_forests/dataset/data_spec.pb.h"
#include "yggdrasil_decision_forests/utils/strided_span.h"

namespace yggdrasil_decision_forests::dataset {

absl::StatusOr<ValidityBitmap> ValidityBitmap::Create(
    absl::Span<const uint8_t> bytes, size_t num_bits, size_t bit_offset) {
  if (num_bits > std::numeric_limits<size_t>::max() - bit_offset) {
    return absl::InvalidArgumentError(absl::StrCat(
        "ValidityBitmap bit range overflows (bit_offset=", bit_offset,
        ", num_bits=", num_bits, ")."));
  }
  const size_t end_bit = bit_offset + num_bits;
  const size_t required_bytes = end_bit / 8 + (end_bit % 8 != 0 ? 1 : 0);
  if (required_bytes > bytes.size()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "ValidityBitmap buffer too small: need ", required_bytes,
        " bytes for bit_offset=", bit_offset, " and num_bits=", num_bits,
        ", got ", bytes.size(), " bytes."));
  }
  return ValidityBitmap(bytes, num_bits, bit_offset);
}

namespace internal {

absl::Span<const RawColumn> RecordBatchAccess::Columns(
    const RecordBatch& batch) {
  return absl::MakeConstSpan(batch.columns_.data(), batch.num_columns_);
}

}  // namespace internal

void RecordBatch::Reset(size_t num_rows) {
  for (size_t i = 0; i < num_columns_; ++i) {
    columns_[i].values = utils::StridedSpan<float>{};
    columns_[i].validity = {};
    columns_[i].dtype = proto::DTYPE_INVALID;
  }
  num_rows_ = num_rows;
  num_columns_ = 0;
}

absl::Status RecordBatch::AddColumn(absl::string_view name, size_t num_values,
                                    internal::RawColumnValues values,
                                    ValidityBitmap validity,
                                    proto::DType dtype) {
  if (num_values != num_rows_) {
    return absl::InvalidArgumentError(
        absl::StrCat("Column \"", name, "\" has ", num_values,
                     " values, expected ", num_rows_, " rows."));
  }
  if (!validity.empty() && validity.size() != num_rows_) {
    return absl::InvalidArgumentError(
        absl::StrCat("Column \"", name, "\" validity bitmap has ",
                     validity.size(), " bits, expected ", num_rows_, " rows."));
  }
  if (num_columns_ < columns_.size()) {
    internal::RawColumn& col = columns_[num_columns_++];
    col.name.assign(name.data(), name.size());
    col.values = values;
    col.validity = validity;
    col.dtype = dtype;
  } else {
    columns_.push_back(
        internal::RawColumn{std::string(name), values, validity, dtype});
    ++num_columns_;
  }
  return absl::OkStatus();
}

absl::Status RecordBatch::Add(absl::string_view name,
                              utils::StridedSpan<float> values,
                              ValidityBitmap validity,
                              std::optional<proto::DType> dtype) {
  return AddColumn(name, values.size(), values, validity,
                   dtype.value_or(proto::DTYPE_FLOAT32));
}

absl::Status RecordBatch::Add(absl::string_view name,
                              utils::StridedSpan<double> values,
                              ValidityBitmap validity,
                              std::optional<proto::DType> dtype) {
  return AddColumn(name, values.size(), values, validity,
                   dtype.value_or(proto::DTYPE_FLOAT64));
}

absl::Status RecordBatch::Add(absl::string_view name,
                              utils::StridedSpan<int8_t> values,
                              ValidityBitmap validity,
                              std::optional<proto::DType> dtype) {
  return AddColumn(name, values.size(), values, validity,
                   dtype.value_or(proto::DTYPE_INT8));
}

absl::Status RecordBatch::Add(absl::string_view name,
                              utils::StridedSpan<int16_t> values,
                              ValidityBitmap validity,
                              std::optional<proto::DType> dtype) {
  return AddColumn(name, values.size(), values, validity,
                   dtype.value_or(proto::DTYPE_INT16));
}

absl::Status RecordBatch::Add(absl::string_view name,
                              utils::StridedSpan<int32_t> values,
                              ValidityBitmap validity,
                              std::optional<proto::DType> dtype) {
  return AddColumn(name, values.size(), values, validity,
                   dtype.value_or(proto::DTYPE_INT32));
}

absl::Status RecordBatch::Add(absl::string_view name,
                              utils::StridedSpan<int64_t> values,
                              ValidityBitmap validity,
                              std::optional<proto::DType> dtype) {
  return AddColumn(name, values.size(), values, validity,
                   dtype.value_or(proto::DTYPE_INT64));
}

absl::Status RecordBatch::Add(absl::string_view name,
                              utils::StridedSpan<uint8_t> values,
                              ValidityBitmap validity,
                              std::optional<proto::DType> dtype) {
  return AddColumn(name, values.size(), values, validity,
                   dtype.value_or(proto::DTYPE_UINT8));
}

absl::Status RecordBatch::Add(absl::string_view name,
                              utils::StridedSpan<uint16_t> values,
                              ValidityBitmap validity,
                              std::optional<proto::DType> dtype) {
  return AddColumn(name, values.size(), values, validity,
                   dtype.value_or(proto::DTYPE_UINT16));
}

absl::Status RecordBatch::Add(absl::string_view name,
                              utils::StridedSpan<uint32_t> values,
                              ValidityBitmap validity,
                              std::optional<proto::DType> dtype) {
  return AddColumn(name, values.size(), values, validity,
                   dtype.value_or(proto::DTYPE_UINT32));
}

absl::Status RecordBatch::Add(absl::string_view name,
                              utils::StridedSpan<uint64_t> values,
                              ValidityBitmap validity,
                              std::optional<proto::DType> dtype) {
  return AddColumn(name, values.size(), values, validity,
                   dtype.value_or(proto::DTYPE_UINT64));
}

absl::Status RecordBatch::Add(absl::string_view name,
                              utils::StridedSpan<bool> values,
                              ValidityBitmap validity,
                              std::optional<proto::DType> dtype) {
  return AddColumn(name, values.size(), values, validity,
                   dtype.value_or(proto::DTYPE_BOOL));
}

}  // namespace yggdrasil_decision_forests::dataset

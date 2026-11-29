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

#ifndef YGGDRASIL_DECISION_FORESTS_DATASET_BUILDER_NUMERIC_COLUMN_BUILDER_H_
#define YGGDRASIL_DECISION_FORESTS_DATASET_BUILDER_NUMERIC_COLUMN_BUILDER_H_

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "yggdrasil_decision_forests/dataset/builder/record_batch.h"
#include "yggdrasil_decision_forests/dataset/data_spec.pb.h"
#include "yggdrasil_decision_forests/dataset/vertical_dataset.h"
#include "yggdrasil_decision_forests/utils/strided_span.h"

namespace yggdrasil_decision_forests::dataset::internal {

// Result of finalizing a single column builder.
struct BuiltColumn {
  proto::Column spec;
  std::unique_ptr<VerticalDataset::AbstractColumn> column;
};

// Accumulates statistics and builds a VerticalDataset column for NUMERICAL,
// DISCRETIZED_NUMERICAL, or BOOLEAN columns from scalar numeric/boolean
// RawColumnValues spans.
//
// Modes:
// 1. Create(): computes statistics and builds the proto::Column spec alongside
//    column storage. NUMERICAL and BOOLEAN write directly into their final
//    VerticalDataset column during Add(); DISCRETIZED_NUMERICAL stages float
//    values during Add(), computes boundaries and bins into uint16_t in
//    Build(), and frees the staged float vector before returning.
// 2. CreateWithSpec(): writes directly into final VerticalDataset storage using
//    an existing proto::Column spec without mutating or recomputing stats.
class NumericColumnBuilder {
 public:
  NumericColumnBuilder(const NumericColumnBuilder&) = delete;
  NumericColumnBuilder& operator=(const NumericColumnBuilder&) = delete;

  NumericColumnBuilder(NumericColumnBuilder&& other)
      : name_(std::move(other.name_)),
        type_(std::exchange(other.type_, proto::ColumnType::UNKNOWN)),
        fixed_spec_(std::exchange(other.fixed_spec_, false)),
        spec_(std::move(other.spec_)),
        numerical_col_(std::move(other.numerical_col_)),
        discretized_col_(std::move(other.discretized_col_)),
        boolean_col_(std::move(other.boolean_col_)),
        staged_floats_(std::move(other.staged_floats_)) {}

  NumericColumnBuilder& operator=(NumericColumnBuilder&& other) {
    if (this != &other) {
      name_ = std::move(other.name_);
      type_ = std::exchange(other.type_, proto::ColumnType::UNKNOWN);
      fixed_spec_ = std::exchange(other.fixed_spec_, false);
      spec_ = std::move(other.spec_);
      numerical_col_ = std::move(other.numerical_col_);
      discretized_col_ = std::move(other.discretized_col_);
      boolean_col_ = std::move(other.boolean_col_);
      staged_floats_ = std::move(other.staged_floats_);
    }
    return *this;
  }

  static absl::StatusOr<NumericColumnBuilder> Create(
      absl::string_view name, proto::ColumnType type,
      const proto::ColumnGuide& col_guide, bool is_manual_type,
      proto::DType dtype, std::optional<size_t> num_rows_hint = std::nullopt);

  static absl::StatusOr<NumericColumnBuilder> CreateWithSpec(
      const proto::Column& spec,
      std::optional<size_t> num_rows_hint = std::nullopt);

  // Appends a batch of raw scalar numeric/boolean values.
  // Rejects ±Inf (including doubles overflowing float to ±Inf) for NUMERICAL
  // and DISCRETIZED_NUMERICAL, and rejects non-0/1 values for BOOLEAN.
  // On error, the builder is left in an unspecified state.
  absl::Status Add(const RawColumnValues& values, ValidityBitmap validity);

  // Appends `num_rows` missing (NA) values (for absent or late-appearing
  // columns).
  absl::Status AddNA(size_t num_rows);

  // Finalizes statistics/boundaries (in Create mode) and returns the built
  // column spec and VerticalDataset column. Consumes the builder.
  absl::StatusOr<BuiltColumn> Build() &&;

  proto::ColumnType type() const { return type_; }
  const std::string& name() const { return name_; }

 private:
  NumericColumnBuilder() = default;

  absl::Status InitStorage(std::optional<size_t> num_rows_hint);

  template <typename T>
  absl::Status AddFloatSpan(utils::StridedSpan<T> span, ValidityBitmap validity,
                            std::vector<float>* dst);
  template <typename T>
  absl::Status AddFixedDiscretizedSpan(utils::StridedSpan<T> span,
                                       ValidityBitmap validity);
  template <typename T>
  absl::Status AddBooleanSpan(utils::StridedSpan<T> span,
                              ValidityBitmap validity);

  std::string name_;
  proto::ColumnType type_ = proto::ColumnType::UNKNOWN;
  bool fixed_spec_ = false;
  proto::Column spec_;

  // Storage: final column for NUMERICAL, BOOLEAN, and fixed-spec
  // DISCRETIZED_NUMERICAL; staged_floats_ for inferring DISCRETIZED_NUMERICAL.
  std::unique_ptr<VerticalDataset::NumericalColumn> numerical_col_;
  std::unique_ptr<VerticalDataset::DiscretizedNumericalColumn> discretized_col_;
  std::unique_ptr<VerticalDataset::BooleanColumn> boolean_col_;
  std::vector<float> staged_floats_;
};

// Returns true if every valid (non-NA) value in `values` is strictly 0 or 1
// (or boolean true/false). Returns InvalidArgumentError if `validity` is
// non-empty and its size does not match `values`.
absl::StatusOr<bool> AllValidValuesAreBoolean(const RawColumnValues& values,
                                              ValidityBitmap validity);

}  // namespace yggdrasil_decision_forests::dataset::internal

#endif  // YGGDRASIL_DECISION_FORESTS_DATASET_BUILDER_NUMERIC_COLUMN_BUILDER_H_

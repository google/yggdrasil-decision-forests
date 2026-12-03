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

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "yggdrasil_decision_forests/dataset/builder/record_batch.h"
#include "yggdrasil_decision_forests/dataset/data_spec.h"
#include "yggdrasil_decision_forests/dataset/data_spec.pb.h"
#include "yggdrasil_decision_forests/dataset/data_spec_inference.h"
#include "yggdrasil_decision_forests/dataset/types.h"
#include "yggdrasil_decision_forests/dataset/vertical_dataset.h"
#include "yggdrasil_decision_forests/utils/status_macros.h"
#include "yggdrasil_decision_forests/utils/strided_span.h"

namespace yggdrasil_decision_forests::dataset::internal {
namespace {

template <typename T>
bool IsMissingValue(utils::StridedSpan<T> span, size_t idx,
                    ValidityBitmap validity) {
  if (!validity.IsValid(idx)) return true;
  if constexpr (std::is_floating_point_v<T>) {
    return std::isnan(span[idx]);
  }
  return false;
}

template <typename T>
absl::StatusOr<float> ToFiniteFloat(T v, absl::string_view col_name) {
  if constexpr (std::is_floating_point_v<T>) {
    if (std::isinf(v)) {
      return absl::InvalidArgumentError(
          absl::StrCat("Column \"", col_name, "\" contains infinite values."));
    }
  }
  if constexpr (std::is_same_v<T, double>) {
    if (v < static_cast<double>(std::numeric_limits<float>::lowest()) ||
        v > static_cast<double>(std::numeric_limits<float>::max())) {
      return absl::InvalidArgumentError(
          absl::StrCat("Column \"", col_name,
                       "\" contains double values overflowing float32."));
    }
  }
  return static_cast<float>(v);
}

template <typename T>
absl::StatusOr<int8_t> ToBooleanValue(T v, absl::string_view col_name) {
  if constexpr (std::is_same_v<T, bool>) {
    return v ? VerticalDataset::BooleanColumn::kTrueValue
             : VerticalDataset::BooleanColumn::kFalseValue;
  } else {
    if ((v != static_cast<T>(0)) && (v != static_cast<T>(1))) {
      return absl::InvalidArgumentError(
          absl::StrCat("Boolean column \"", col_name,
                       "\" contains non-boolean value ", v, "."));
    }
    return v == static_cast<T>(1) ? VerticalDataset::BooleanColumn::kTrueValue
                                  : VerticalDataset::BooleanColumn::kFalseValue;
  }
}

absl::Status CheckRowCountAfterAdd(size_t current, size_t added) {
  if (added > std::numeric_limits<size_t>::max() - current) {
    return absl::InvalidArgumentError("Too many examples.");
  }
  return CheckNumExamples(current + added);
}

template <typename T>
void ReserveGeometric(std::vector<T>* dst, size_t added) {
  const size_t required = dst->size() + added;
  if (required <= dst->capacity()) return;
  const size_t doubled =
      dst->capacity() <= std::numeric_limits<size_t>::max() / 2
          ? dst->capacity() * 2
          : required;
  dst->reserve(std::max(required, doubled));
}

int64_t ComputeNumericalStats(absl::Span<const float> values,
                              proto::Column* spec) {
  int64_t count = 0;
  double sum = 0.0;
  float min_val = std::numeric_limits<float>::infinity();
  float max_val = -std::numeric_limits<float>::infinity();
  for (const float v : values) {
    if (std::isnan(v)) continue;
    ++count;
    sum += static_cast<double>(v);
    if (v < min_val) min_val = v;
    if (v > max_val) max_val = v;
  }
  spec->set_count_nas(static_cast<int64_t>(values.size()) - count);
  // We want numerical to be active even if the column is all-nan.
  proto::NumericalSpec* num_spec = spec->mutable_numerical();
  if (count == 0) return 0;

  const double mean = sum / static_cast<double>(count);
  double sum_sq_diff = 0.0;
  for (const float v : values) {
    if (std::isnan(v)) continue;
    const double d = static_cast<double>(v) - mean;
    sum_sq_diff += d * d;
  }
  num_spec->set_mean(mean);
  num_spec->set_standard_deviation(
      std::sqrt(std::max(0.0, sum_sq_diff / static_cast<double>(count))));
  num_spec->set_min_value(min_val);
  num_spec->set_max_value(max_val);
  return count;
}

}  // namespace

NumericColumnBuilder::NumericColumnBuilder(
    NumericColumnBuilder&& other) noexcept
    : name_(std::move(other.name_)),
      type_(std::exchange(other.type_, proto::ColumnType::UNKNOWN)),
      fixed_spec_(std::exchange(other.fixed_spec_, false)),
      spec_(std::move(other.spec_)),
      numerical_col_(std::move(other.numerical_col_)),
      discretized_col_(std::move(other.discretized_col_)),
      boolean_col_(std::move(other.boolean_col_)),
      staged_floats_(std::move(other.staged_floats_)) {}

NumericColumnBuilder& NumericColumnBuilder::operator=(
    NumericColumnBuilder&& other) noexcept {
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

absl::Status NumericColumnBuilder::InitStorage(
    std::optional<size_t> num_rows_hint) {
  if (num_rows_hint.has_value()) {
    RETURN_IF_ERROR(CheckNumExamples(*num_rows_hint));
  }
  switch (type_) {
    case proto::ColumnType::NUMERICAL:
      numerical_col_ = std::make_unique<VerticalDataset::NumericalColumn>();
      numerical_col_->set_name(name_);
      if (num_rows_hint.has_value()) numerical_col_->Reserve(*num_rows_hint);
      return absl::OkStatus();
    case proto::ColumnType::DISCRETIZED_NUMERICAL:
      if (fixed_spec_) {
        discretized_col_ =
            std::make_unique<VerticalDataset::DiscretizedNumericalColumn>();
        discretized_col_->set_name(name_);
        if (num_rows_hint.has_value()) {
          discretized_col_->Reserve(*num_rows_hint);
        }
      } else if (num_rows_hint.has_value()) {
        staged_floats_.reserve(*num_rows_hint);
      }
      return absl::OkStatus();
    case proto::ColumnType::BOOLEAN:
      boolean_col_ = std::make_unique<VerticalDataset::BooleanColumn>();
      boolean_col_->set_name(name_);
      if (num_rows_hint.has_value()) boolean_col_->Reserve(*num_rows_hint);
      return absl::OkStatus();
    default:
      return absl::InvalidArgumentError(
          absl::StrCat("Column \"", name_, "\" has unsupported column type ",
                       proto::ColumnType_Name(type_)));
  }
}

absl::StatusOr<NumericColumnBuilder> NumericColumnBuilder::Create(
    absl::string_view name, proto::ColumnType type,
    const proto::ColumnGuide& col_guide, bool is_manual_type,
    proto::DType dtype, std::optional<size_t> num_rows_hint) {
  if (type != proto::ColumnType::NUMERICAL &&
      type != proto::ColumnType::DISCRETIZED_NUMERICAL &&
      type != proto::ColumnType::BOOLEAN) {
    return absl::InvalidArgumentError(
        absl::StrCat("Column \"", name, "\" has unsupported column type ",
                     proto::ColumnType_Name(type)));
  }

  NumericColumnBuilder builder;
  builder.name_ = std::string(name);
  builder.type_ = type;
  builder.fixed_spec_ = false;

  builder.spec_.set_name(builder.name_);
  builder.spec_.set_type(type);
  builder.spec_.set_is_manual_type(is_manual_type);
  if (dtype != proto::DTYPE_INVALID) {
    builder.spec_.set_dtype(dtype);
  }
  RETURN_IF_ERROR(UpdateSingleColSpecWithGuideInfo(col_guide, &builder.spec_));

  if (type == proto::ColumnType::DISCRETIZED_NUMERICAL) {
    const auto& disc = builder.spec_.discretized_numerical();
    if (disc.maximum_num_bins() < 1 ||
        disc.maximum_num_bins() >= kDiscretizedNumericalMissingValue) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Column \"", name,
          "\" has invalid maximum_num_bins: ", disc.maximum_num_bins()));
    }
    if (disc.min_obs_in_bins() < 1) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Column \"", name,
          "\" has invalid min_obs_in_bins: ", disc.min_obs_in_bins()));
    }
  }
  RETURN_IF_ERROR(builder.InitStorage(num_rows_hint));
  return builder;
}

absl::StatusOr<NumericColumnBuilder> NumericColumnBuilder::CreateWithSpec(
    const proto::Column& spec, std::optional<size_t> num_rows_hint) {
  if (spec.type() == proto::ColumnType::DISCRETIZED_NUMERICAL) {
    const auto& bounds = spec.discretized_numerical().boundaries();
    if (bounds.size() >= kDiscretizedNumericalMissingValue) {
      return absl::InvalidArgumentError(
          absl::StrCat("Column \"", spec.name(),
                       "\" has too many boundaries: ", bounds.size()));
    }
    for (int i = 0; i < bounds.size(); ++i) {
      if (!std::isfinite(bounds[i]) || (i > 0 && bounds[i] < bounds[i - 1])) {
        return absl::InvalidArgumentError(
            absl::StrCat("Column \"", spec.name(),
                         "\" has non-finite or unsorted discretized "
                         "boundaries."));
      }
    }
  }

  NumericColumnBuilder builder;
  builder.name_ = spec.name();
  builder.type_ = spec.type();
  builder.fixed_spec_ = true;
  builder.spec_ = spec;
  RETURN_IF_ERROR(builder.InitStorage(num_rows_hint));
  return builder;
}

template <typename T>
absl::Status NumericColumnBuilder::AddFloatSpan(utils::StridedSpan<T> span,
                                                ValidityBitmap validity,
                                                std::vector<float>* dst) {
  RETURN_IF_ERROR(CheckRowCountAfterAdd(dst->size(), span.size()));
  ReserveGeometric(dst, span.size());

  for (size_t i = 0; i < span.size(); ++i) {
    if (IsMissingValue(span, i, validity)) {
      dst->push_back(VerticalDataset::NumericalColumn::kNaValue);
      continue;
    }
    ASSIGN_OR_RETURN(const float f, ToFiniteFloat(span[i], name_));
    dst->push_back(f);
  }
  return absl::OkStatus();
}

template <typename T>
absl::Status NumericColumnBuilder::AddFixedDiscretizedSpan(
    utils::StridedSpan<T> span, ValidityBitmap validity) {
  auto* dst = discretized_col_->mutable_values();
  const absl::Span<const float> bounds =
      spec_.discretized_numerical().boundaries();
  RETURN_IF_ERROR(CheckRowCountAfterAdd(dst->size(), span.size()));
  ReserveGeometric(dst, span.size());
  for (size_t i = 0; i < span.size(); ++i) {
    if (IsMissingValue(span, i, validity)) {
      dst->push_back(VerticalDataset::DiscretizedNumericalColumn::kNaValue);
      continue;
    }
    ASSIGN_OR_RETURN(const float f, ToFiniteFloat(span[i], name_));
    dst->push_back(NumericalToDiscretizedNumerical(bounds, f));
  }
  return absl::OkStatus();
}

template <typename T>
absl::Status NumericColumnBuilder::AddBooleanSpan(utils::StridedSpan<T> span,
                                                  ValidityBitmap validity) {
  std::vector<int8_t>* dst = boolean_col_->mutable_values();
  RETURN_IF_ERROR(CheckRowCountAfterAdd(dst->size(), span.size()));
  ReserveGeometric(dst, span.size());
  for (size_t i = 0; i < span.size(); ++i) {
    if (IsMissingValue(span, i, validity)) {
      dst->push_back(VerticalDataset::BooleanColumn::kNaValue);
      continue;
    }
    ASSIGN_OR_RETURN(const int8_t b, ToBooleanValue(span[i], name_));
    dst->push_back(b);
  }
  return absl::OkStatus();
}

absl::Status NumericColumnBuilder::Add(const RawColumnValues& values,
                                       ValidityBitmap validity) {
  if (type_ == proto::ColumnType::UNKNOWN) {
    return absl::InvalidArgumentError(
        "NumericColumnBuilder has been moved from or already built.");
  }
  return std::visit(
      [&](auto span) -> absl::Status {
        if (!validity.empty() && validity.size() != span.size()) {
          return absl::InvalidArgumentError(absl::StrCat(
              "Column \"", name_, "\" has ", span.size(),
              " values but a validity bitmap of ", validity.size(), " bits."));
        }
        switch (type_) {
          case proto::ColumnType::NUMERICAL:
            return AddFloatSpan(span, validity,
                                numerical_col_->mutable_values());
          case proto::ColumnType::DISCRETIZED_NUMERICAL:
            return fixed_spec_ ? AddFixedDiscretizedSpan(span, validity)
                               : AddFloatSpan(span, validity, &staged_floats_);
          case proto::ColumnType::BOOLEAN:
            return AddBooleanSpan(span, validity);
          default:
            return absl::InvalidArgumentError(
                "NumericColumnBuilder has been moved from or already built.");
        }
      },
      values);
}

absl::Status NumericColumnBuilder::AddNA(size_t num_rows) {
  auto append_na = [num_rows](auto* dst, auto na_value) -> absl::Status {
    if (num_rows == 0) return absl::OkStatus();
    RETURN_IF_ERROR(CheckRowCountAfterAdd(dst->size(), num_rows));
    dst->insert(dst->end(), num_rows, na_value);
    return absl::OkStatus();
  };
  switch (type_) {
    case proto::ColumnType::NUMERICAL:
      return append_na(numerical_col_->mutable_values(),
                       VerticalDataset::NumericalColumn::kNaValue);
    case proto::ColumnType::DISCRETIZED_NUMERICAL:
      if (fixed_spec_) {
        return append_na(discretized_col_->mutable_values(),
                         VerticalDataset::DiscretizedNumericalColumn::kNaValue);
      }
      return append_na(&staged_floats_,
                       VerticalDataset::NumericalColumn::kNaValue);
    case proto::ColumnType::BOOLEAN:
      return append_na(boolean_col_->mutable_values(),
                       VerticalDataset::BooleanColumn::kNaValue);
    default:
      return absl::InvalidArgumentError(
          "NumericColumnBuilder has been moved from or already built.");
  }
}

absl::StatusOr<BuiltColumn> NumericColumnBuilder::Build() && {
  const proto::ColumnType type =
      std::exchange(type_, proto::ColumnType::UNKNOWN);
  if (fixed_spec_) {
    std::unique_ptr<VerticalDataset::AbstractColumn> col;
    switch (type) {
      case proto::ColumnType::NUMERICAL:
        col = std::move(numerical_col_);
        break;
      case proto::ColumnType::DISCRETIZED_NUMERICAL:
        col = std::move(discretized_col_);
        break;
      case proto::ColumnType::BOOLEAN:
        col = std::move(boolean_col_);
        break;
      default:
        return absl::InvalidArgumentError(
            "NumericColumnBuilder has been moved from or already built.");
    }
    return BuiltColumn{std::move(spec_), std::move(col)};
  }

  switch (type) {
    case proto::ColumnType::NUMERICAL: {
      ComputeNumericalStats(numerical_col_->values(), &spec_);
      return BuiltColumn{std::move(spec_), std::move(numerical_col_)};
    }
    case proto::ColumnType::DISCRETIZED_NUMERICAL: {
      const int64_t valid_count = ComputeNumericalStats(staged_floats_, &spec_);

      std::vector<float> sorted_values;
      sorted_values.reserve(valid_count);
      for (const float v : staged_floats_) {
        if (!std::isnan(v)) sorted_values.push_back(v + 0.0f);  // -0 -> +0.
      }
      std::sort(sorted_values.begin(), sorted_values.end());
      ASSIGN_OR_RETURN(const auto sorted_counts,
                       UniqueCountsFromSortedValues(sorted_values));
      std::vector<float>().swap(sorted_values);

      // Always include 0.0f so all-NA and empty columns still get non-empty
      // boundaries, matching existing YDF dataspec inference and
      // DiscretizedNumericalToNumerical's non-empty boundaries precondition.
      std::vector<float> special_values = {0.0f};
      if (valid_count > 0) {
        const float mean_f = static_cast<float>(spec_.numerical().mean());
        // Avoid reserving duplicate bin budget when the mean is already 0.
        if (mean_f != 0.0f) {
          special_values.push_back(mean_f);
        }
      }
      ASSIGN_OR_RETURN(
          const auto bounds,
          GenDiscretizedBoundaries(
              sorted_counts, spec_.discretized_numerical().maximum_num_bins(),
              spec_.discretized_numerical().min_obs_in_bins(), special_values));

      auto* disc_spec = spec_.mutable_discretized_numerical();
      disc_spec->set_original_num_unique_values(sorted_counts.size());
      *disc_spec->mutable_boundaries() = {bounds.begin(), bounds.end()};

      auto col =
          std::make_unique<VerticalDataset::DiscretizedNumericalColumn>();
      col->set_name(name_);
      auto* dst = col->mutable_values();
      dst->reserve(staged_floats_.size());
      for (const float v : staged_floats_) {
        dst->push_back(NumericalToDiscretizedNumerical(bounds, v));
      }
      // Immediately release staged float storage to minimize peak RAM.
      std::vector<float>().swap(staged_floats_);

      return BuiltColumn{std::move(spec_), std::move(col)};
    }
    case proto::ColumnType::BOOLEAN: {
      const std::vector<int8_t>& values = boolean_col_->values();
      const int64_t count_true =
          std::count(values.begin(), values.end(),
                     VerticalDataset::BooleanColumn::kTrueValue);
      const int64_t count_false =
          std::count(values.begin(), values.end(),
                     VerticalDataset::BooleanColumn::kFalseValue);
      spec_.set_count_nas(static_cast<int64_t>(values.size()) - count_true -
                          count_false);
      auto* bool_spec = spec_.mutable_boolean();
      bool_spec->set_count_true(count_true);
      bool_spec->set_count_false(count_false);
      return BuiltColumn{std::move(spec_), std::move(boolean_col_)};
    }
    default:
      return absl::InvalidArgumentError(
          "NumericColumnBuilder has been moved from or already built.");
  }
}

absl::StatusOr<bool> AllValidValuesAreBoolean(const RawColumnValues& values,
                                              ValidityBitmap validity) {
  return std::visit(
      [&](auto span) -> absl::StatusOr<bool> {
        if (!validity.empty() && validity.size() != span.size()) {
          return absl::InvalidArgumentError(absl::StrCat(
              "Values have ", span.size(), " entries but validity bitmap has ",
              validity.size(), " bits."));
        }
        using T = typename decltype(span)::value_type;
        if constexpr (std::is_same_v<T, bool>) {
          return true;
        } else {
          for (size_t i = 0; i < span.size(); i++) {
            if (IsMissingValue(span, i, validity)) continue;
            const T raw = span[i];
            if (raw != static_cast<T>(0) && raw != static_cast<T>(1)) {
              return false;
            }
          }
          return true;
        }
      },
      values);
}

}  // namespace yggdrasil_decision_forests::dataset::internal

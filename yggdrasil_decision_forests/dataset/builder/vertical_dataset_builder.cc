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

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "yggdrasil_decision_forests/dataset/builder/numeric_column_builder.h"
#include "yggdrasil_decision_forests/dataset/builder/record_batch.h"
#include "yggdrasil_decision_forests/dataset/data_spec.pb.h"
#include "yggdrasil_decision_forests/dataset/data_spec_inference.h"
#include "yggdrasil_decision_forests/dataset/types.h"
#include "yggdrasil_decision_forests/dataset/vertical_dataset.h"
#include "yggdrasil_decision_forests/utils/concurrency.h"
#include "yggdrasil_decision_forests/utils/status_macros.h"
#include "yggdrasil_decision_forests/utils/strided_span.h"

namespace yggdrasil_decision_forests::dataset {
namespace {

// Minimum total elements (num_rows * num_slots) in a batch before dispatching
// column work to the thread pool.
constexpr size_t kParallelThreshold = 10000;

absl::Status ValidateColumnType(absl::string_view col_name,
                                proto::ColumnType type, bool for_guide) {
  switch (type) {
    case proto::ColumnType::NUMERICAL:
    case proto::ColumnType::DISCRETIZED_NUMERICAL:
    case proto::ColumnType::BOOLEAN:
      return absl::OkStatus();
    case proto::ColumnType::NUMERICAL_SET:
    case proto::ColumnType::NUMERICAL_LIST:
    case proto::ColumnType::CATEGORICAL_LIST:
      if (for_guide) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Column \"", col_name, "\" has unsupported type ",
            proto::ColumnType_Name(type),
            ". To ignore this column, add a ColumnGuide with "
            "ignore_column=true."));
      }
      return absl::InvalidArgumentError(
          absl::StrCat("Column \"", col_name,
                       "\" in DataSpecification has unsupported type ",
                       proto::ColumnType_Name(type), "."));
    case proto::ColumnType::CATEGORICAL:
    case proto::ColumnType::CATEGORICAL_SET:
    case proto::ColumnType::STRING:
    case proto::ColumnType::HASH:
    case proto::ColumnType::NUMERICAL_VECTOR_SEQUENCE:
      return absl::UnimplementedError(absl::StrCat(
          "Column \"", col_name, "\" has type ", proto::ColumnType_Name(type),
          ", which is not yet supported by VerticalDatasetBuilder."));
    default:
      return absl::InvalidArgumentError(absl::StrCat(
          "Column \"", col_name, "\" has invalid column type ",
          proto::ColumnType_Name(type), "."));
  }
}

template <typename T>
absl::StatusOr<VerticalDataset> CreateFromDenseMatrixImpl(
    absl::Span<const T> row_major_values,
    absl::Span<const std::string> column_names,
    const proto::DataSpecificationGuide& guide, BuildOptions options) {
  if (column_names.empty()) {
    return absl::InvalidArgumentError("column_names must not be empty.");
  }
  const size_t num_cols = column_names.size();
  if (row_major_values.size() % num_cols != 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "row_major_values size (", row_major_values.size(),
        ") is not a multiple of column_names size (", num_cols, ")."));
  }
  const size_t num_rows = row_major_values.size() / num_cols;

  RecordBatch batch(num_rows);
  for (size_t col_idx = 0; col_idx < num_cols; ++col_idx) {
    const T* col_ptr =
        num_rows > 0 ? row_major_values.data() + col_idx : nullptr;
    RETURN_IF_ERROR(batch.Add(
        column_names[col_idx],
        utils::StridedSpan<T>(col_ptr, num_rows,
                              static_cast<std::ptrdiff_t>(num_cols))));
  }

  if (!options.num_rows_hint.has_value()) {
    options.num_rows_hint = num_rows;
  }
  ASSIGN_OR_RETURN(auto builder,
                   VerticalDatasetBuilder::Create(guide, std::move(options)));
  RETURN_IF_ERROR(builder.Add(batch));
  return std::move(builder).Build();
}

}  // namespace

absl::StatusOr<VerticalDatasetBuilder> VerticalDatasetBuilder::Create(
    const proto::DataSpecificationGuide& guide, BuildOptions options,
    std::optional<std::vector<std::string>> columns) {
  if (guide.max_num_scanned_rows_to_accumulate_statistics() >= 0) {
    return absl::UnimplementedError(
        "DataSpecificationGuide::"
        "max_num_scanned_rows_to_accumulate_statistics is not yet "
        "supported.");
  }
  if (options.num_rows_hint.has_value()) {
    RETURN_IF_ERROR(CheckNumExamples(*options.num_rows_hint));
  }

  VerticalDatasetBuilder builder;
  builder.fixed_spec_ = false;
  builder.guide_ = guide;
  builder.options_ = std::move(options);

  if (columns.has_value()) {
    builder.wanted_columns_.emplace();
    for (const std::string& col_name : *columns) {
      if (!builder.wanted_columns_->insert(col_name).second) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Duplicate column name \"", col_name, "\" in columns."));
      }
    }
  }
  return builder;
}

absl::StatusOr<VerticalDatasetBuilder>
VerticalDatasetBuilder::CreateWithDataSpec(
    const proto::DataSpecification& data_spec, BuildOptions options,
    std::optional<std::vector<std::string>> required_columns) {
  if (options.num_rows_hint.has_value()) {
    RETURN_IF_ERROR(CheckNumExamples(*options.num_rows_hint));
  }

  VerticalDatasetBuilder builder;
  builder.fixed_spec_ = true;
  builder.input_data_spec_ = data_spec;
  builder.options_ = std::move(options);

  builder.slots_.reserve(data_spec.columns_size());
  for (int i = 0; i < data_spec.columns_size(); ++i) {
    const proto::Column& col_spec = data_spec.columns(i);
    RETURN_IF_ERROR(ValidateColumnType(col_spec.name(), col_spec.type(),
                                       /*for_guide=*/false));
    if (!builder.column_name_to_slot_.emplace(col_spec.name(), i).second) {
      return absl::InvalidArgumentError(
          absl::StrCat("Duplicate column name \"", col_spec.name(),
                       "\" in DataSpecification."));
    }
    ASSIGN_OR_RETURN(auto col_builder,
                     internal::NumericColumnBuilder::CreateWithSpec(
                         col_spec, builder.options_.num_rows_hint));
    builder.slots_.push_back(ColumnSlot{
        col_spec.name(),
        /*raw_type_index=*/std::nullopt,
        /*is_required=*/false,
        /*seen_in_any_batch=*/false,
        std::move(col_builder),
    });
  }

  if (required_columns.has_value()) {
    absl::flat_hash_set<std::string> seen_req;
    for (const std::string& req : *required_columns) {
      if (!seen_req.insert(req).second) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Duplicate column name \"", req, "\" in required_columns."));
      }
      auto it = builder.column_name_to_slot_.find(req);
      if (it == builder.column_name_to_slot_.end()) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Required column \"", req, "\" is not in DataSpecification."));
      }
      builder.slots_[it->second].is_required = true;
    }
  } else {
    for (ColumnSlot& slot : builder.slots_) {
      slot.is_required = true;
    }
  }
  return builder;
}

VerticalDatasetBuilder::VerticalDatasetBuilder(
    VerticalDatasetBuilder&& other) noexcept {
  *this = std::move(other);
}

VerticalDatasetBuilder& VerticalDatasetBuilder::operator=(
    VerticalDatasetBuilder&& other) noexcept {
  // Lists every data member, so update it when adding one.
  if (this != &other) {
    fixed_spec_ = other.fixed_spec_;
    guide_ = std::move(other.guide_);
    input_data_spec_ = std::move(other.input_data_spec_);
    options_ = other.options_;
    wanted_columns_ = std::move(other.wanted_columns_);
    slots_ = std::move(other.slots_);
    column_name_to_slot_ = std::move(other.column_name_to_slot_);
    batch_slot_indices_ = std::move(other.batch_slot_indices_);
    slot_to_batch_col_ = std::move(other.slot_to_batch_col_);
    total_rows_ = other.total_rows_;
    batches_added_ = other.batches_added_;
    poisoned_ = other.poisoned_;
    consumed_ = std::exchange(other.consumed_, true);
    thread_pool_ = std::move(other.thread_pool_);
  }
  return *this;
}

absl::Status VerticalDatasetBuilder::Add(const RecordBatch& batch) {
  if (consumed_) {
    return absl::FailedPreconditionError(
        "VerticalDatasetBuilder has been moved from or already built.");
  }
  if (poisoned_) {
    return absl::FailedPreconditionError(
        "VerticalDatasetBuilder is in an error state after a previous "
        "failed Add() call.");
  }
  if (IsCancelled()) {
    poisoned_ = true;
    return absl::CancelledError("VerticalDatasetBuilder cancelled.");
  }

  const absl::Status status = AddInternal(batch);
  if (!status.ok()) {
    poisoned_ = true;
  }
  return status;
}

absl::StatusOr<VerticalDataset> VerticalDatasetBuilder::Build() && {
  if (consumed_) {
    return absl::FailedPreconditionError(
        "VerticalDatasetBuilder has been moved from or already built.");
  }
  absl::StatusOr<VerticalDataset> dataset = BuildInternal();
  // On success and on error, release the worker threads and the remaining
  // column storage, and leave the builder consumed.
  *this = VerticalDatasetBuilder();
  consumed_ = true;
  return dataset;
}

bool VerticalDatasetBuilder::IsCancelled() const {
  return options_.stop != nullptr &&
         options_.stop->load(std::memory_order_relaxed);
}

proto::ColumnType VerticalDatasetBuilder::DefaultNumericType() const {
  return guide_.detect_numerical_as_discretized_numerical()
             ? proto::ColumnType::DISCRETIZED_NUMERICAL
             : proto::ColumnType::NUMERICAL;
}

absl::StatusOr<int> VerticalDatasetBuilder::ResolveOrCreateSlot(
    const internal::RawColumn& col) {
  auto it = column_name_to_slot_.find(col.name);
  if (it != column_name_to_slot_.end()) {
    return it->second;
  }

  if (fixed_spec_) {
    return -1;  // Extra column not in DataSpecification is ignored.
  }

  if (wanted_columns_.has_value() && !wanted_columns_->contains(col.name)) {
    return -1;
  }

  proto::ColumnGuide col_guide;
  ASSIGN_OR_RETURN(const bool found_user_guide,
                   BuildColumnGuide(col.name, guide_, &col_guide));
  if (guide_.ignore_columns_without_guides() && !found_user_guide) {
    return -1;
  }
  if (col_guide.ignore_column()) {
    return -1;
  }

  proto::ColumnType type;
  bool is_manual_type = false;
  if (col_guide.has_type()) {
    type = col_guide.type();
    is_manual_type = true;
    RETURN_IF_ERROR(ValidateColumnType(col.name, type, /*for_guide=*/true));
  } else if (std::holds_alternative<utils::StridedSpan<bool>>(col.values) &&
             !guide_.detect_boolean_as_numerical()) {
    type = proto::ColumnType::BOOLEAN;
  } else {
    type = DefaultNumericType();
  }

  ASSIGN_OR_RETURN(auto col_builder,
                   internal::NumericColumnBuilder::Create(
                       col.name, type, col_guide, is_manual_type, col.dtype,
                       options_.num_rows_hint));
  // Backfill prior rows with NA for columns appearing in later batches (also
  // required by schemaless sources such as tf.Example).
  RETURN_IF_ERROR(col_builder.AddNA(total_rows_));

  const int slot_idx = static_cast<int>(slots_.size());
  column_name_to_slot_.emplace(col.name, slot_idx);
  slots_.push_back(ColumnSlot{
      col.name,
      col.values.index(),
      /*is_required=*/false,
      /*seen_in_any_batch=*/false,
      std::move(col_builder),
  });
  return slot_idx;
}

absl::Status VerticalDatasetBuilder::ProcessSlotForBatch(
    size_t slot_idx, int batch_col_idx,
    absl::Span<const internal::RawColumn> batch_cols, size_t num_rows) {
  ColumnSlot& slot = slots_[slot_idx];
  if (batch_col_idx < 0) {
    return slot.builder.AddNA(num_rows);
  }
  const internal::RawColumn& col = batch_cols[batch_col_idx];
  return slot.builder.Add(col.values, col.validity);
}

absl::Status VerticalDatasetBuilder::AddInternal(const RecordBatch& batch) {
  const absl::Span<const internal::RawColumn> cols =
      internal::RecordBatchAccess::Columns(batch);

  absl::flat_hash_set<absl::string_view> seen_in_batch;
  seen_in_batch.reserve(cols.size());
  batch_slot_indices_.clear();
  batch_slot_indices_.reserve(cols.size());
  for (const internal::RawColumn& col : cols) {
    if (!seen_in_batch.insert(col.name).second) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Duplicate column name \"", col.name, "\" in RecordBatch."));
    }
    ASSIGN_OR_RETURN(const int slot_idx, ResolveOrCreateSlot(col));
    batch_slot_indices_.push_back(slot_idx);
  }

  // Validate cross-batch RawType stability and record presence.
  slot_to_batch_col_.assign(slots_.size(), -1);
  for (size_t i = 0; i < cols.size(); ++i) {
    const int slot_idx = batch_slot_indices_[i];
    if (slot_idx < 0) continue;
    ColumnSlot& slot = slots_[slot_idx];
    slot.seen_in_any_batch = true;
    if (slot.raw_type_index.has_value()) {
      if (*slot.raw_type_index != cols[i].values.index()) {
        return absl::InvalidArgumentError(
            absl::StrCat("Column \"", slot.name,
                         "\" changed raw input type across batches."));
      }
    } else {
      slot.raw_type_index = cols[i].values.index();
    }
    slot_to_batch_col_[slot_idx] = static_cast<int>(i);
  }

  ++batches_added_;
  const size_t num_rows = batch.num_rows();
  if (num_rows == 0) {
    return absl::OkStatus();
  }
  if (num_rows > std::numeric_limits<size_t>::max() - total_rows_) {
    return absl::InvalidArgumentError("Too many examples.");
  }
  RETURN_IF_ERROR(CheckNumExamples(total_rows_ + num_rows));

  if (!slots_.empty()) {
    const size_t num_slots = slots_.size();
    const bool run_parallel =
        options_.num_threads > 1 && num_slots > 1 &&
        num_rows >= (kParallelThreshold + num_slots - 1) / num_slots;

    if (run_parallel) {
      if (!thread_pool_) {
        utils::concurrency::ThreadPool::Options pool_options;
        pool_options.name_prefix = "VerticalDatasetBuilder";
        thread_pool_ = std::make_unique<utils::concurrency::ThreadPool>(
            options_.num_threads, std::move(pool_options));
      }
      const size_t num_blocks = std::min<size_t>(
          num_slots, static_cast<size_t>(options_.num_threads));
      RETURN_IF_ERROR(utils::concurrency::ConcurrentForLoopWithStatus(
          num_blocks, thread_pool_.get(), num_slots,
          [&](size_t /*block_idx*/, size_t begin_slot,
              size_t end_slot) -> absl::Status {
            for (size_t s = begin_slot; s < end_slot; ++s) {
              RETURN_IF_ERROR(ProcessSlotForBatch(s, slot_to_batch_col_[s],
                                                  cols, num_rows));
            }
            return absl::OkStatus();
          }));
    } else {
      for (size_t s = 0; s < num_slots; ++s) {
        RETURN_IF_ERROR(
            ProcessSlotForBatch(s, slot_to_batch_col_[s], cols, num_rows));
      }
    }
  }

  total_rows_ += num_rows;
  return absl::OkStatus();
}

absl::StatusOr<VerticalDataset> VerticalDatasetBuilder::BuildInternal() {
  if (poisoned_) {
    return absl::FailedPreconditionError(
        "VerticalDatasetBuilder is in an error state after a previous "
        "failed Add() call.");
  }
  if (IsCancelled()) {
    return absl::CancelledError("VerticalDatasetBuilder cancelled.");
  }

  // Only enforce required columns once at least one batch has been added, so
  // an empty 0-batch stream builds a valid 0-row dataset matching the spec
  // while a 0-row header-only batch still catches missing required columns.
  if (fixed_spec_ && batches_added_ > 0) {
    for (const ColumnSlot& slot : slots_) {
      if (slot.is_required && !slot.seen_in_any_batch) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Required column \"", slot.name, "\" was never provided."));
      }
    }
  }

  VerticalDataset dataset;
  if (fixed_spec_) {
    *dataset.mutable_data_spec() = input_data_spec_;
    dataset.mutable_data_spec()->clear_columns();
  } else {
    dataset.mutable_data_spec()->set_created_num_rows(total_rows_);
  }
  dataset.set_nrow(total_rows_);

  // Finalize columns sequentially so DISCRETIZED_NUMERICAL staged float
  // vectors are binned and released one column at a time (keeping peak RAM
  // ~2x instead of ~3x).
  for (ColumnSlot& slot : slots_) {
    if (IsCancelled()) {
      return absl::CancelledError("VerticalDatasetBuilder cancelled.");
    }
    ASSIGN_OR_RETURN(internal::BuiltColumn built,
                     std::move(slot.builder).Build());
    *dataset.mutable_data_spec()->add_columns() = std::move(built.spec);
    dataset.PushBackOwnedColumn(std::move(built.column));
  }

  return dataset;
}

absl::StatusOr<VerticalDataset> CreateVerticalDatasetFromDenseMatrix(
    absl::Span<const float> row_major_values,
    absl::Span<const std::string> column_names,
    const proto::DataSpecificationGuide& guide, BuildOptions options) {
  return CreateFromDenseMatrixImpl(row_major_values, column_names, guide,
                                   std::move(options));
}

absl::StatusOr<VerticalDataset> CreateVerticalDatasetFromDenseMatrix(
    absl::Span<const double> row_major_values,
    absl::Span<const std::string> column_names,
    const proto::DataSpecificationGuide& guide, BuildOptions options) {
  return CreateFromDenseMatrixImpl(row_major_values, column_names, guide,
                                   std::move(options));
}

}  // namespace yggdrasil_decision_forests::dataset

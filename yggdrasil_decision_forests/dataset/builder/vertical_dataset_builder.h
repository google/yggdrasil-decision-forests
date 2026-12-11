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

#ifndef YGGDRASIL_DECISION_FORESTS_DATASET_BUILDER_VERTICAL_DATASET_BUILDER_H_
#define YGGDRASIL_DECISION_FORESTS_DATASET_BUILDER_VERTICAL_DATASET_BUILDER_H_

#include <atomic>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "yggdrasil_decision_forests/dataset/builder/numeric_column_builder.h"
#include "yggdrasil_decision_forests/dataset/builder/record_batch.h"
#include "yggdrasil_decision_forests/dataset/data_spec.pb.h"
#include "yggdrasil_decision_forests/dataset/vertical_dataset.h"
#include "yggdrasil_decision_forests/utils/concurrency.h"

namespace yggdrasil_decision_forests::dataset {

// Execution options shared across VerticalDatasetBuilder modes.
struct BuildOptions {
  // Number of threads used to process columns of a batch in parallel.
  // Values <= 1 run sequentially on the caller thread.
  int num_threads = 1;

  // Optional row count hint for pre-allocating column storage.
  std::optional<size_t> num_rows_hint;

  // Optional cancellation flag checked on Add() and Build().
  std::atomic<bool>* stop = nullptr;
};

// Unified single-pass builder constructing a VerticalDataset (and its
// DataSpecification) from streamed or single-batch RecordBatch inputs.
//
// In Create() mode, typed scalar columns map directly to their semantic types
// unless overridden by a ColumnGuide: `bool` -> BOOLEAN, numeric types ->
// NUMERICAL (or DISCRETIZED_NUMERICAL when
// `guide.detect_numerical_as_discretized_numerical()` is true). Passing a
// ColumnGuide with `type: BOOLEAN` encodes 0/1 numeric columns as BOOLEAN.
//
// Not thread-safe for concurrent Add() calls; parallelizes internally across
// columns using BuildOptions::num_threads.
class VerticalDatasetBuilder {
 public:
  // Creates a builder that constructs the DataSpecification following `guide`.
  // If `columns` is provided, only columns in this list are included in the
  // resulting DataSpecification and dataset.
  static absl::StatusOr<VerticalDatasetBuilder> Create(
      const proto::DataSpecificationGuide& guide = {},
      BuildOptions options = {},
      std::optional<std::vector<std::string>> columns = std::nullopt);

  // Creates a builder that encodes rows according to an existing `data_spec`.
  // If `required_columns` is nullopt, all columns in `data_spec` must appear
  // in at least one batch when batches are added; otherwise only the listed
  // columns are required and omitted non-required columns are filled with NA.
  static absl::StatusOr<VerticalDatasetBuilder> CreateWithDataSpec(
      const proto::DataSpecification& data_spec, BuildOptions options = {},
      std::optional<std::vector<std::string>> required_columns = std::nullopt);

  VerticalDatasetBuilder(const VerticalDatasetBuilder&) = delete;
  VerticalDatasetBuilder& operator=(const VerticalDatasetBuilder&) = delete;

  // Moving marks `other` as moved from, so its Add() and Build() fail.
  VerticalDatasetBuilder(VerticalDatasetBuilder&& other) noexcept;
  VerticalDatasetBuilder& operator=(VerticalDatasetBuilder&& other) noexcept;

  // Appends the rows of `batch`. Views inside `batch` only need to remain valid
  // for the duration of this call. If Add() returns an error, the builder
  // enters an error state and subsequent Add()/Build() calls fail.
  absl::Status Add(const RecordBatch& batch);

  // Finalizes statistics/encodings and returns the completed VerticalDataset.
  // Consumes the builder and releases internal resources (including worker
  // threads).
  absl::StatusOr<VerticalDataset> Build() &&;

 private:
  // Future column types (categorical, string, hash, lists) and source-specific
  // value-based type inference (such as CSV unparsed text or tf.Example 0/1
  // float/int -> BOOLEAN inference) plug in behind this per-column builder
  // seam, keeping VerticalDatasetBuilder as a table-level coordinator.
  struct ColumnSlot {
    std::string name;
    std::optional<size_t> raw_type_index;
    bool is_required = false;
    bool seen_in_any_batch = false;
    internal::NumericColumnBuilder builder;
  };

  VerticalDatasetBuilder() = default;

  bool IsCancelled() const;
  proto::ColumnType DefaultNumericType() const;
  absl::StatusOr<int> ResolveOrCreateSlot(const internal::RawColumn& col);
  absl::Status ProcessSlotForBatch(
      size_t slot_idx, int batch_col_idx,
      absl::Span<const internal::RawColumn> batch_cols, size_t num_rows);
  absl::Status AddInternal(const RecordBatch& batch);
  absl::StatusOr<VerticalDataset> BuildInternal();

  bool fixed_spec_ = false;
  proto::DataSpecificationGuide guide_;
  proto::DataSpecification input_data_spec_;
  BuildOptions options_;
  std::optional<absl::flat_hash_set<std::string>> wanted_columns_;

  std::vector<ColumnSlot> slots_;
  absl::flat_hash_map<std::string, int> column_name_to_slot_;
  std::vector<int> batch_slot_indices_;
  std::vector<int> slot_to_batch_col_;

  size_t total_rows_ = 0;
  size_t batches_added_ = 0;
  bool poisoned_ = false;
  // Set when the builder is moved from or built.
  bool consumed_ = false;

  std::unique_ptr<utils::concurrency::ThreadPool> thread_pool_;
};

// Convenience helpers creating a VerticalDataset from a dense row-major matrix
// of float or double values, with one column per entry in `column_names`.
absl::StatusOr<VerticalDataset> CreateVerticalDatasetFromDenseMatrix(
    absl::Span<const float> row_major_values,
    absl::Span<const std::string> column_names,
    const proto::DataSpecificationGuide& guide = {}, BuildOptions options = {});

absl::StatusOr<VerticalDataset> CreateVerticalDatasetFromDenseMatrix(
    absl::Span<const double> row_major_values,
    absl::Span<const std::string> column_names,
    const proto::DataSpecificationGuide& guide = {}, BuildOptions options = {});

}  // namespace yggdrasil_decision_forests::dataset

#endif  // YGGDRASIL_DECISION_FORESTS_DATASET_BUILDER_VERTICAL_DATASET_BUILDER_H_

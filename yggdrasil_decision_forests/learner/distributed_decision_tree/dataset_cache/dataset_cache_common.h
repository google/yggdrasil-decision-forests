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

#ifndef YGGDRASIL_DECISION_FORESTS_LEARNER_DISTRIBUTED_DECISION_TREE_DATASET_CACHE_DATASET_CACHE_COMMON_H_
#define YGGDRASIL_DECISION_FORESTS_LEARNER_DISTRIBUTED_DECISION_TREE_DATASET_CACHE_DATASET_CACHE_COMMON_H_

#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "yggdrasil_decision_forests/dataset/types.h"

namespace yggdrasil_decision_forests {
namespace model {
namespace distributed_decision_tree {
namespace dataset_cache {

// How to represent a label.
typedef int32_t ClassificationLabelType;
typedef float RegressionLabelType;
typedef RegressionLabelType RankingLabelType;
typedef uint64_t RankingGroupType;

// How to index an example.
typedef SignedExampleIdx ExampleIdxType;
typedef int32_t CategoricalType;
typedef int32_t DiscretizedIndexedNumericalType;
typedef int8_t BooleanType;
typedef int64_t HashType;

constexpr int64_t kMaxValueHashType = std::numeric_limits<HashType>::max();

// File and directory names.
constexpr char kFilenameColumn[] = "column_";
constexpr char kFilenameShard[] = "shard_";
constexpr char kFilenameShardNoUnderscore[] = "shard";

constexpr char kFilenameIndexed[] = "indexed";
constexpr char kFilenameRaw[] = "raw";
constexpr char kFilenamePartialRaw[] = "partial_raw";
constexpr char kFilenameTmp[] = "tmp";
constexpr char kFilenameDone[] = "done";
constexpr char kFilenamePartialDone[] = "partial_done";

constexpr char kFilenameExampleIdx[] = "example_idx_with_delta_";
constexpr char kFilenameExampleIdxNoUnderscore[] = "example_idx_with_delta";
constexpr char kFilenameDeltaValue[] = "delta_value_";
constexpr char kFilenameDeltaValueNoUnderscore[] = "delta_value";
constexpr char kFilenameBoundaryValue[] = "boundary_value_";
constexpr char kFilenameBoundaryValueNoUnderscore[] = "boundary_value";
constexpr char kFilenameDiscretizedValues[] = "discretized_values_";
constexpr char kFilenameDiscretizedValuesNoUnderscore[] = "discretized_values";

// Meta-data file names.
constexpr char kFilenameShardMetaData[] = "shard_metadata.pb";
constexpr char kFilenamePresortedMetaData[] = "presorted_metadata.pb";
constexpr char kFilenameMetaData[] = "metadata.pb";
constexpr char kFilenameMetaDataPostfix[] = "_metadata.pb";
constexpr char kFilenameShardMetadataNoUnderscore[] = "shard_metadata";
constexpr char kFilenamePartialMetaData[] = "partial_metadata.pb";

// Path of the directory containing the column data.
std::string ColumnPath(absl::string_view directory, int column_idx);

// Path of the directory contained an indexed column data.
std::string IndexedColumnPath(absl::string_view directory, int column_idx);

// Path of the file containing the meta data of a single shard.
std::string ShardMetadataPath(absl::string_view directory, int shard_idx,
                              int num_shards);

// Path to the file containing the raw / in-order column data.
std::string RawColumnFilePath(absl::string_view directory, int column_idx,
                              int shard_idx, int num_shards);

// Path to the file containing the partial raw column data.
std::string PartialRawColumnFilePath(absl::string_view directory,
                                     int column_idx, int shard_idx);

// Path to the directory containing the raw / in-order column data.
std::string RawColumnFileDirectory(absl::string_view directory, int column_idx);

// Path to the directory containing the partial raw column data.
std::string PartialRawColumnFileDirectory(absl::string_view directory,
                                          int column_idx);

// Checks that the files expected to be created by the worker are present in the
// cache directory. This method is expensive.
//
// This method is used when using the TensorFlow distribution library to
// double check that a worker returning a successful work has effectively done
// the work.
//
// This function does not check the validity of the content of the files.
bool HasAllRequiredFiles(absl::string_view cache_path, int num_columns,
                         int num_shards);

// Background:
// An "example index with delta bit" is an example index (i.e. an integer
// specifying the index of an example in a list) with an extra bit of
// information called the "delta bit". For a given numerical feature value, the
// delta bit is 1 iif. this example index is the smallest example index with
// this numerical feature value. When examples are sorted according to a feature
// value, the delta bit is true iif. the value of the feature changes between
// the current and previous example.
//
// The two following functions extract the mask of the delta bit and the example
// index (without delta bit).
//
// For example, if the dataset contains 10 examples. The first 4 bits will
// encode the example index, and the 5-th bit will be the delta-bit. In this
// case, we will have:
//   MaskDeltaBit(1000) == 0b10000
//   MaskExampleIdx(1000) == 0b01111
//

// Index of the delta bit.
int DeltaBitIdx(uint64_t num_examples);
// Mask to extract the delta bit.
uint64_t MaskDeltaBit(uint64_t num_examples);
// Mask to extract the example index.
uint64_t MaskExampleIdx(uint64_t num_examples);

// Mask to extract the delta bit.
uint64_t MaskDeltaBitFromDeltaBitIdx(int deltabit);
// Mask to extract the example index.
uint64_t MaskExampleIdxFromDeltaBitIdx(int deltabit);

// Maximum possible value of an "example index with delta bit" where the example
// index (without the delta bit) is in [0,num_examples).
//
// For example:
//   num_examples = 10 = 0b00001010
//   MaxValueWithDeltaBit(num_examples) = 0b00011010 = 26
uint64_t MaxValueWithDeltaBit(uint64_t num_examples);
uint64_t MaxValueWithDeltaBitFromDeltaBitIdx(int deltabit);

// Converts a numerical value into a discretized numerical value.
// This function is not compatible with
// (nondistribute)dataset::NumericalToDiscretizedNumerical.
DiscretizedIndexedNumericalType NumericalToDiscretizedNumerical(
    const std::vector<float>& boundaries, float value);

// Converts a discretized numerical value into a numerical value.
// This function is not compatible with
// (nondistribute)dataset::DiscretizedNumericalToNumerical.
float DiscretizedNumericalToNumerical(const std::vector<float>& boundaries,
                                      DiscretizedIndexedNumericalType value);

// Generates the boundaries of a discretized numerical feature.
//
// Creates exactly enough boundaries to separate all the values in
// "value_and_example_idxs".
//
// "value_and_example_idxs" needs to be sorted according to the float value.
absl::StatusOr<std::vector<float>>
ExtractDiscretizedBoundariesWithoutDownsampling(
    const std::vector<std::pair<float, model::SignedExampleIdx>>&
        value_and_example_idxs,
    int64_t num_unique_values);

// Generates the boundaries of a discretized numerical feature.
//
// Creates "num_discretized_values" boundaries to separate the values in
// "value_and_example_idxs" as well as possible. The boundaries are essentially
// quantiles (with some improvement in case a given value speads over multiple
// quantiles).
//
// "value_and_example_idxs" needs to be sorted according to the float value and
// should not contain NaNs.
absl::StatusOr<std::vector<float>> ExtractDiscretizedBoundariesWithDownsampling(
    const std::vector<std::pair<float, model::SignedExampleIdx>>&
        value_and_example_idxs,
    int64_t num_discretized_values);

}  // namespace dataset_cache
}  // namespace distributed_decision_tree
}  // namespace model
}  // namespace yggdrasil_decision_forests

#endif  // YGGDRASIL_DECISION_FORESTS_LEARNER_DISTRIBUTED_DECISION_TREE_DATASET_CACHE_COMMON_H_

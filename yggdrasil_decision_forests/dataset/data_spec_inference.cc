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

#include "yggdrasil_decision_forests/dataset/data_spec_inference.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <regex>  // NOLINT
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "yggdrasil_decision_forests/dataset/data_spec.h"
#include "yggdrasil_decision_forests/dataset/data_spec.pb.h"
#include "yggdrasil_decision_forests/dataset/formats.h"
#include "yggdrasil_decision_forests/dataset/formats.pb.h"
#include "yggdrasil_decision_forests/dataset/types.h"
#include "yggdrasil_decision_forests/utils/accurate_sum.h"
#include "yggdrasil_decision_forests/utils/concurrency.h"
#include "yggdrasil_decision_forests/utils/logging.h"
#include "yggdrasil_decision_forests/utils/sharded_io.h"
#include "yggdrasil_decision_forests/utils/status_macros.h"

namespace yggdrasil_decision_forests {
namespace dataset {

using proto::ColumnType;
using proto::Tokenizer;
using yggdrasil_decision_forests::utils::AccurateSum;

void FillContentNumericalFeature(
    const float num_value,
    proto::DataSpecificationAccumulator::Column* col_acc) {
  // Mean
  AccurateSum kahanAcc(col_acc->kahan_sum(), col_acc->kahan_sum_error());
  kahanAcc.Add(num_value);
  col_acc->set_kahan_sum(kahanAcc.Sum());
  col_acc->set_kahan_sum_error(kahanAcc.ErrorSum());

  // Sd
  AccurateSum kahanSquareAcc(col_acc->kahan_sum_of_square(),
                             col_acc->kahan_sum_of_square_error());
  kahanSquareAcc.Add(num_value * num_value);
  col_acc->set_kahan_sum_of_square(kahanSquareAcc.Sum());
  col_acc->set_kahan_sum_of_square_error(kahanSquareAcc.ErrorSum());

  if (!col_acc->has_min_value() || num_value < col_acc->min_value()) {
    col_acc->set_min_value(num_value);
  }
  if (!col_acc->has_max_value() || num_value > col_acc->max_value()) {
    col_acc->set_max_value(num_value);
  }
}

absl::Status InitializeDataSpecFromColumnNames(
    const proto::DataSpecificationGuide& guide,
    const std::vector<std::string>& header, proto::DataSpecification* data_spec,
    std::vector<std::pair<int, proto::ColumnGuide>>*
        spec_col_idx_2_csv_col_idx) {
  spec_col_idx_2_csv_col_idx->clear();
  data_spec->clear_columns();
  for (int head_col_idx = 0; head_col_idx < header.size(); head_col_idx++) {
    const auto& col_name = header[head_col_idx];
    proto::ColumnGuide col_guide;
    ASSIGN_OR_RETURN(bool has_user_col_guide,
                     BuildColumnGuide(col_name, guide, &col_guide));
    if (!has_user_col_guide && guide.ignore_columns_without_guides()) {
      continue;
    }
    if (col_guide.ignore_column()) {
      continue;
    }
    proto::Column* column = data_spec->add_columns();
    column->set_name(col_name);
    spec_col_idx_2_csv_col_idx->push_back(
        std::make_pair(head_col_idx, col_guide));
    if (has_user_col_guide && col_guide.has_type()) {
      column->set_is_manual_type(true);
      column->set_type(col_guide.type());
    } else {
      column->set_is_manual_type(false);
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<bool> LooksMultiDimensional(const absl::string_view value,
                                           const Tokenizer& tokenizer) {
  std::vector<std::string> tokens;
  RETURN_IF_ERROR(Tokenize(value, tokenizer, &tokens));
  return tokens.size() >= 2;
}

absl::Status UpdateColSpecsWithGuideInfo(
    const std::vector<std::pair<int, proto::ColumnGuide>>&
        spec_col_idx_2_csv_col_idx,
    proto::DataSpecification* data_spec) {
  for (int col_idx = 0; col_idx < data_spec->columns_size(); col_idx++) {
    proto::Column* col = data_spec->mutable_columns(col_idx);
    const auto& col_guide = spec_col_idx_2_csv_col_idx[col_idx].second;
    RETURN_IF_ERROR(UpdateSingleColSpecWithGuideInfo(col_guide, col));
  }
  return absl::OkStatus();
}

absl::Status AddTokensToCategoricalColumnSpec(
    const std::vector<std::string>& tokens, proto::Column* col) {
  if (col->categorical().is_already_integerized()) {
    // The tokens are already numbers (stored as strings).
    for (const std::string& token : tokens) {
      int32_t int_value;
      if (!absl::SimpleAtoi(token, &int_value)) {
        return absl::InvalidArgumentError(
            absl::StrCat(token, " is not an integer"));
      }
      if (int_value < 0) {
        return absl::InvalidArgumentError(
            "Already integerized categories should be positive (non strict).");
      }
      if (int_value >= col->categorical().number_of_unique_values()) {
        col->mutable_categorical()->set_number_of_unique_values(int_value + 1);
      }
    }
  } else {
    // Update the dictionary mapping.
    for (const std::string& token : tokens) {
      auto* items = col->mutable_categorical()->mutable_items();
      auto& item = (*items)[token];
      item.set_count(item.count() + 1);
    }
  }
  return absl::OkStatus();
}

void UpdateComputeSpecDiscretizedNumerical(
    const float value, proto::Column* column,
    proto::DataSpecificationAccumulator::Column* accumulator) {
  if (!std::isnan(value)) {
    // TODO: Use absl::bit_cast.
    const uint32_t int_value = *reinterpret_cast<const uint32_t*>(&value);
    (*accumulator->mutable_discretized_numerical())[int_value]++;
  }
}

void UpdateComputeSpecBooleanFeature(float value, proto::Column* column) {
  UpdateComputeSpecBooleanFeatureWithBool(value >= 0.5f, column);
}

void UpdateComputeSpecBooleanFeatureWithBool(bool value,
                                             proto::Column* column) {
  if (value) {
    column->mutable_boolean()->set_count_true(column->boolean().count_true() +
                                              1);
  } else {
    column->mutable_boolean()->set_count_false(column->boolean().count_false() +
                                               1);
  }
}

absl::Status UpdateComputeSpecNumericalVectorSequenceWithArrayArrayNumerical(
    const std::vector<std::vector<float>>& values, proto::Column* column,
    proto::DataSpecificationAccumulator::Column* col_acc) {
  auto* col_spec = column->mutable_numerical_vector_sequence();
  int64_t seen_values = 0;
  for (const auto& sub_values : values) {
    if (col_spec->has_vector_length()) {
      if (sub_values.size() != col_spec->vector_length()) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Inconsistent vector length in a SEQUENCE_VECTOR feature. Got "
            "vectors of size ",
            sub_values.size(), " and ", col_spec->vector_length()));
      }
    } else {
      col_spec->set_vector_length(sub_values.size());
    }
    seen_values += sub_values.size();
    for (const float value : sub_values) {
      FillContentNumericalFeature(value, col_acc);
    }
  }
  col_spec->set_count_values(col_spec->count_values() + seen_values);

  if (col_spec->has_min_num_vectors()) {
    col_spec->set_min_num_vectors(std::min(
        col_spec->min_num_vectors(), static_cast<int32_t>(values.size())));
  } else {
    col_spec->set_min_num_vectors(values.size());
  }

  if (col_spec->has_max_num_vectors()) {
    col_spec->set_max_num_vectors(std::max(
        col_spec->max_num_vectors(), static_cast<int32_t>(values.size())));
  } else {
    col_spec->set_max_num_vectors(values.size());
  }

  return absl::OkStatus();
}

absl::Status FinalizeComputeSpecDiscretizedNumerical(
    const proto::DataSpecificationAccumulator::Column& accumulator,
    proto::Column* column) {
  std::vector<std::pair<float, SignedExampleIdx>> unique_values_and_counts;
  unique_values_and_counts.reserve(accumulator.discretized_numerical_size());
  for (const auto& item : accumulator.discretized_numerical()) {
    unique_values_and_counts.emplace_back(
        *reinterpret_cast<const float*>(&item.first), item.second);
  }
  std::sort(unique_values_and_counts.begin(), unique_values_and_counts.end());

  ASSIGN_OR_RETURN(const auto bounds,
                   GenDiscretizedBoundaries(
                       unique_values_and_counts,
                       column->discretized_numerical().maximum_num_bins(),
                       column->discretized_numerical().min_obs_in_bins(),
                       {0.f, static_cast<float>(column->numerical().mean())}));

  column->mutable_discretized_numerical()->set_original_num_unique_values(
      unique_values_and_counts.size());

  *column->mutable_discretized_numerical()->mutable_boundaries() = {
      bounds.begin(), bounds.end()};
  return absl::OkStatus();
}

// Finalize the information of a numerical column.
void FinalizeComputeSpecColumnNumerical(
    const uint64_t count_valid_records,
    const proto::DataSpecificationAccumulator::Column& col_acc,
    proto::Column* col) {
  if (count_valid_records >= 0) {
    // TODO: Replace kahanAcc with a simple double sum.
    AccurateSum kahanAcc(col_acc.kahan_sum(), col_acc.kahan_sum_error());
    const double mean = kahanAcc.Sum() / count_valid_records;
    col->mutable_numerical()->set_mean(mean);

    AccurateSum kahanSquareAcc(col_acc.kahan_sum_of_square(),
                               col_acc.kahan_sum_of_square_error());
    double var = kahanSquareAcc.Sum() / count_valid_records - mean * mean;
    if (var < 0) {
      // Possible with rounding error.
      var = 0;
    }
    col->mutable_numerical()->set_standard_deviation(std::sqrt(var));

    col->mutable_numerical()->set_min_value(col_acc.min_value());
    col->mutable_numerical()->set_max_value(col_acc.max_value());
  }
}

absl::StatusOr<std::vector<std::pair<std::string, int64_t>>> BuildVocabulary(
    const proto::Column& col, const proto::ColumnGuide& col_guide) {
  const auto& raw_vocabulary = col.categorical().items();
  std::vector<std::pair<std::string, int64_t>> vocabulary;
  // OOD item is always the first one.
  static_assert(kOutOfDictionaryItemIndex == 0,
                "This function assumest that the OOD item has index 0");
  vocabulary.push_back({kOutOfDictionaryItemKey, 0});

  if (col_guide.categorial().vocabulary_size() > 0) {
    const auto& user_vocab = col_guide.categorial().vocabulary();
    absl::flat_hash_set<std::string> vocabulary_set(user_vocab.begin(),
                                                    user_vocab.end());
    if (vocabulary_set.contains(kOutOfDictionaryItemKey)) {
      return absl::InvalidArgumentError(
          "The forced vocabulary must not contain the OOD item.");
    }
    if (user_vocab.size() != vocabulary_set.size()) {
      return absl::InvalidArgumentError(
          "The forced vocabulary argument contains duplicate values");
    }

    if (col_guide.categorial().vocabulary_must_be_complete()) {
      std::vector<std::string> missing_items;
      for (const auto& item : raw_vocabulary) {
        if (item.first != kOutOfDictionaryItemKey &&
            !vocabulary_set.contains(item.first)) {
          missing_items.push_back(item.first);
        }
      }
      if (!missing_items.empty()) {
        std::sort(missing_items.begin(), missing_items.end());
        return absl::InvalidArgumentError(absl::StrCat(
            "The provided vocabulary for column \"", col.name(),
            "\" is incomplete. The following values are present in the data "
            "but missing from the vocabulary: ",
            absl::StrJoin(missing_items, ", ")));
      }
    }

    int64_t count_ood_items = 0;
    for (const auto& item : raw_vocabulary) {
      if (item.first == kOutOfDictionaryItemKey) {
        count_ood_items += item.second.count();
      } else if (!vocabulary_set.contains(item.first)) {
        count_ood_items += item.second.count();
      }
    }
    vocabulary[0].second = count_ood_items;

    for (const auto& value : user_vocab) {
      int64_t count = 0;
      const auto it = raw_vocabulary.find(value);
      if (it != raw_vocabulary.end()) {
        count = it->second.count();
      }
      vocabulary.push_back({value, count});
    }

  } else {
    std::vector<std::pair<int64_t, std::string>> sorted_items;
    int64_t count_ood_items = 0;
    for (const auto& item : raw_vocabulary) {
      if (item.first == kOutOfDictionaryItemKey) {
        count_ood_items = item.second.count();
      } else {
        sorted_items.push_back({item.second.count(), item.first});
      }
    }
    std::sort(sorted_items.begin(), sorted_items.end(),
              std::greater<std::pair<int64_t, std::string>>());

    const uint64_t non_pruned_number_of_unique_values = sorted_items.size();

    if (col_guide.categorial().min_vocab_frequency() > 0) {
      while (!sorted_items.empty() &&
             sorted_items.back().first <
                 col_guide.categorial().min_vocab_frequency()) {
        count_ood_items += sorted_items.back().first;
        sorted_items.pop_back();
      }
    }

    if (col_guide.categorial().max_vocab_count() > 0 &&
        sorted_items.size() > col_guide.categorial().max_vocab_count()) {
      for (size_t i = col_guide.categorial().max_vocab_count();
           i < sorted_items.size(); ++i) {
        count_ood_items += sorted_items[i].first;
      }
      sorted_items.resize(col_guide.categorial().max_vocab_count());
    }

    const uint64_t count_pruned_items =
        non_pruned_number_of_unique_values - sorted_items.size();
    if (count_pruned_items > 0) {
      LOG(INFO) << count_pruned_items
                << " item(s) have been pruned (i.e. they are considered "
                   "out of dictionary) for the column "
                << col.name() << " (" << sorted_items.size()
                << " item(s) left) because min_value_count="
                << col_guide.categorial().min_vocab_frequency()
                << " and max_number_of_unique_values="
                << col_guide.categorial().max_vocab_count();
    }

    vocabulary[0].second = count_ood_items;
    for (const auto& item : sorted_items) {
      vocabulary.push_back({item.second, item.first});
    }
  }
  return vocabulary;
}

// Finalize the information about a categorical column i.e. finalize the
// token dictionary.
absl::Status FinalizeComputeSpecColumnCategorical(
    const proto::DataSpecificationGuide& guide, proto::Column* col) {
  proto::ColumnGuide col_guide;
  ASSIGN_OR_RETURN(bool has_user_col_guide,
                   BuildColumnGuide(col->name(), guide, &col_guide));
  bool has_custom_vocabulary =
      has_user_col_guide && col_guide.categorial().vocabulary_size() > 0;
  if (col->categorical().is_already_integerized()) {
    if (has_custom_vocabulary) {
      return absl::InvalidArgumentError(
          "A vocabulary cannot be provided for an already integerized "
          "categorical column.");
    }
    // Nothing to finalize for integerized categorical columns.
    return absl::OkStatus();
  }

  ASSIGN_OR_RETURN(const auto vocabulary, BuildVocabulary(*col, col_guide));

  // Update the column spec.
  auto* items = col->mutable_categorical()->mutable_items();
  items->clear();
  int64_t most_frequent_idx = -1;
  int64_t most_frequent_count = -1;
  for (size_t token_idx = 0; token_idx < vocabulary.size(); token_idx++) {
    const auto& token = vocabulary[token_idx].first;
    const auto& token_count = vocabulary[token_idx].second;
    auto& col_vocab_item = (*items)[token];
    col_vocab_item.set_count(token_count);
    col_vocab_item.set_index(token_idx);
    // If the OOD token and one or more other tokens have the same count, the
    // most frequent value is the first non-OOD token.
    if (token_idx > 0) {
      if (token_count > most_frequent_count) {
        most_frequent_count = token_count;
        most_frequent_idx = token_idx;
      }
    }
  }

  // Set helper fields in the column spec.
  if (!vocabulary.empty()) {
    int64_t count_ood_items = vocabulary[0].second;
    if (most_frequent_count >= count_ood_items && most_frequent_idx != -1) {
      col->mutable_categorical()->set_most_frequent_value(most_frequent_idx);
    } else {
      col->mutable_categorical()->set_most_frequent_value(
          kOutOfDictionaryItemIndex);
    }
  }

  // Override most frequent item.
  if (has_user_col_guide &&
      col_guide.categorial().has_override_most_frequent_item()) {
    if (col_guide.categorial().vocabulary_size() > 0) {
      return absl::InvalidArgumentError(
          "override_most_frequent_item cannot be set when a vocabulary is "
          "provided.");
    }
    // Check the column does not have missing values.
    if (col->count_nas() > 0) {
      return absl::InvalidArgumentError(
          "The most frequent item / global imputation item cannot be "
          "overridden "
          "if the column contains missing values.");
    }

    // Get the index of the overridden item.
    const auto& item = col_guide.categorial().override_most_frequent_item();
    if (item.has_str_value()) {
      auto item_it = col->categorical().items().find(item.str_value());
      if (item_it == col->categorical().items().end()) {
        return absl::InvalidArgumentError(
            "The overridden frequent item / global imputation item does not "
            "exist in the dataset");
      } else {
        col->mutable_categorical()->set_most_frequent_value(
            item_it->second.index());
      }
    } else {
      return absl::InvalidArgumentError(
          "override_most_frequent_item's value not set");
    }
  }

  // Number of unique items.
  col->mutable_categorical()->set_number_of_unique_values(items->size());
  return absl::OkStatus();
}

void InitializeDataspecAccumulator(
    const proto::DataSpecification& data_spec,
    proto::DataSpecificationAccumulator* accumulator) {
  accumulator->mutable_columns()->Reserve(data_spec.columns_size());
  for (int col_idx = 0; col_idx < data_spec.columns_size(); col_idx++) {
    accumulator->mutable_columns()->Add();
  }
}

void MergeColumnGuide(const proto::ColumnGuide& src, proto::ColumnGuide* dst) {
  dst->MergeFrom(src);
}

absl::StatusOr<proto::DataSpecification> CreateDataSpec(
    absl::string_view typed_path, const proto::DataSpecificationGuide& guide) {
  proto::DataSpecification spec;
  RETURN_IF_ERROR(
      CreateDataSpecWithStatus(typed_path, /*use_flume=*/false, guide, &spec));
  return spec;
}

void CreateDataSpec(absl::string_view typed_path, bool use_flume,
                    const proto::DataSpecificationGuide& guide,
                    proto::DataSpecification* data_spec) {
  // Note: Temporary okay CHECK_OK.
  CHECK_OK(CreateDataSpecWithStatus(typed_path, use_flume, guide, data_spec));
}

absl::Status AbstractDataSpecCreator::CreateDataspec(
    const std::vector<std::string>& paths,
    const proto::DataSpecificationGuide& guide,
    proto::DataSpecification* data_spec) {
  // Detect the column names and semantics.
  RETURN_IF_ERROR(InferColumnsAndTypes(paths, guide, data_spec));

  FinalizeInferTypes(guide, data_spec);
  LOG(INFO) << data_spec->columns_size() << " column(s) found";

  // Computes the statistics (e.g. dictionaries, ratio of missing values) for
  // each column.
  proto::DataSpecificationAccumulator accumulator;
  InitializeDataspecAccumulator(*data_spec, &accumulator);
  // TODO: Call ComputeColumnStatistics in parallel on the other paths.
  RETURN_IF_ERROR(
      ComputeColumnStatistics(paths, guide, data_spec, &accumulator));
  RETURN_IF_ERROR(FinalizeComputeSpec(guide, accumulator, data_spec));
  return absl::OkStatus();
}

absl::Status CreateDataSpecWithStatus(
    const absl::string_view typed_path, const bool use_flume,
    const proto::DataSpecificationGuide& guide,
    proto::DataSpecification* data_spec, const CreateDataSpecConfig& config) {
  if (use_flume) {
    return absl::InvalidArgumentError(
        "Dataspec inference with flume is not implemented");
  }

  // Format of the dataset.
  std::string sharded_path;
  proto::DatasetFormat format;
  ASSIGN_OR_RETURN(std::tie(sharded_path, format),
                   GetDatasetPathAndTypeOrStatus(typed_path));

  // Files in the dataset.
  std::vector<std::string> paths;
  RETURN_IF_ERROR(utils::ExpandInputShards(sharded_path, &paths));

  // Create the dataspec creator.
  const auto& format_name = proto::DatasetFormat_Name(format);
  ASSIGN_OR_RETURN(auto creator,
                   AbstractDataSpecCreatorRegisterer::Create(format_name));
  creator->config = config;
  RETURN_IF_ERROR(creator->CreateDataspec(paths, guide, data_spec));

  LOG(INFO) << "Finalizing [" << data_spec->created_num_rows()
            << " row(s) found]";
  return absl::OkStatus();
}

void FinalizeInferTypes(const proto::DataSpecificationGuide& guide,
                        proto::DataSpecification* data_spec) {
  // Columns to remove at the end of the finalization.
  absl::flat_hash_set<std::string> columns_to_remove;

  // Name of the first unstacked column for each "unstacked" items in
  // "data_spec".
  std::vector<std::string> unstack_begin_column_name;

  if (guide.unstack_numerical_set_as_numericals()) {
    // Unstack the numerical set features.
    for (int column_idx = 0; column_idx < data_spec->columns_size();
         column_idx++) {
      auto& column = *data_spec->mutable_columns(column_idx);

      // Logic:
      //   - A NUMERICAL_SET column with a fix number of values is converted
      //     into an unstackeds (i.e. multi-dimensional) column.
      //   - A NUMERICAL_SET column with a variable number of values is
      //     converted into a CATEGORICAL_SET column.

      if (column.type() != proto::NUMERICAL_SET) {
        continue;
      }

      if (column.multi_values().max_observed_size() !=
          column.multi_values().min_observed_size()) {
        column.set_type(proto::CATEGORICAL_SET);
        column.mutable_categorical()->set_is_already_integerized(true);
        continue;
      }

      // The original feature will be removed.
      columns_to_remove.insert(column.name());

      // Unstacking information.
      const auto type = guide.detect_numerical_as_discretized_numerical()
                            ? proto::DISCRETIZED_NUMERICAL
                            : proto::NUMERICAL;
      DCHECK_GT(column.multi_values().max_observed_size(), 0);
      unstack_begin_column_name.push_back(
          UnstackedColumnName(column.name(), 0));
      auto* unstacked = data_spec->add_unstackeds();
      unstacked->set_original_name(column.name());
      unstacked->set_size(column.multi_values().max_observed_size());
      unstacked->set_type(type);

      // Create the unstacked features.
      for (int dim_idx = 0; dim_idx < column.multi_values().max_observed_size();
           dim_idx++) {
        auto* sub_col = data_spec->add_columns();
        sub_col->set_name(UnstackedColumnName(column.name(), dim_idx));
        sub_col->set_type(type);
        sub_col->set_is_unstacked(true);
      }
    }
  }

  // Remove the unstacked and unknown columns.
  auto saved_columns = std::move(*data_spec->mutable_columns());
  data_spec->mutable_columns()->Clear();
  for (auto& column : saved_columns) {
    if (columns_to_remove.find(column.name()) != columns_to_remove.end()) {
      continue;
    }
    if (guide.ignore_unknown_type_columns() &&
        column.type() == proto::ColumnType::UNKNOWN) {
      continue;
    }
    data_spec->mutable_columns()->Add(std::move(column));
  }

  // Clear multi-values meta-data.
  for (auto& column : *data_spec->mutable_columns()) {
    column.clear_multi_values();
  }

  // After this point, the feature indices cannot be changed anymore.

  // Resolve the "begin_column_idx" in the unstacked metadata.
  for (int unstack_idx = 0; unstack_idx < unstack_begin_column_name.size();
       unstack_idx++) {
    const int column_idx = GetColumnIdxFromName(
        unstack_begin_column_name[unstack_idx], *data_spec);
    data_spec->mutable_unstackeds(unstack_idx)
        ->set_begin_column_idx(column_idx);
  }
}

absl::Status FinalizeComputeSpec(
    const proto::DataSpecificationGuide& guide,
    const proto::DataSpecificationAccumulator& accumulator,
    proto::DataSpecification* data_spec) {
  for (int col_idx = 0; col_idx < data_spec->columns_size(); col_idx++) {
    auto* col = data_spec->mutable_columns(col_idx);
    const auto& col_acc = accumulator.columns(col_idx);
    // Valid records i.e. non NA records.
    // Numerical type.
    if (IsNumerical(col->type())) {
      uint64_t count_valid_records =
          data_spec->created_num_rows() - col->count_nas();
      if (col->type() == ColumnType::NUMERICAL_VECTOR_SEQUENCE) {
        count_valid_records = col->numerical_vector_sequence().count_values();
      }
      FinalizeComputeSpecColumnNumerical(count_valid_records, col_acc, col);
    }
    // Categorical type.
    if (IsCategorical(col->type())) {
      RETURN_IF_ERROR(FinalizeComputeSpecColumnCategorical(guide, col));
    }
    if (col->type() == ColumnType::DISCRETIZED_NUMERICAL) {
      RETURN_IF_ERROR(FinalizeComputeSpecDiscretizedNumerical(col_acc, col));
    }
  }
  return absl::OkStatus();
}

absl::Status UpdateNumericalColumnSpec(
    const float num_value, proto::Column* col,
    proto::DataSpecificationAccumulator::Column* col_acc) {
  if (std::isnan(num_value)) {
    col->set_count_nas(col->count_nas() + 1);
  } else {
    if (std::isinf(num_value)) {
      return absl::InvalidArgumentError(absl::Substitute(
          "Found infinite value for numerical feature $0", col->name()));
    }

    // Mean
    AccurateSum kahanAcc(col_acc->kahan_sum(), col_acc->kahan_sum_error());
    kahanAcc.Add(num_value);
    col_acc->set_kahan_sum(kahanAcc.Sum());
    col_acc->set_kahan_sum_error(kahanAcc.ErrorSum());

    // SD
    AccurateSum kahanSquareAcc(col_acc->kahan_sum_of_square(),
                               col_acc->kahan_sum_of_square_error());
    kahanSquareAcc.Add(num_value * num_value);
    col_acc->set_kahan_sum_of_square(kahanSquareAcc.Sum());
    col_acc->set_kahan_sum_of_square_error(kahanSquareAcc.ErrorSum());

    if (!col_acc->has_min_value() || num_value < col_acc->min_value()) {
      col_acc->set_min_value(num_value);
    }
    if (!col_acc->has_max_value() || num_value > col_acc->max_value()) {
      col_acc->set_max_value(num_value);
    }
  }
  return absl::OkStatus();
}

absl::Status UpdateCategoricalStringColumnSpec(
    const std::string& str_value, proto::Column* col,
    proto::DataSpecificationAccumulator::Column* col_acc) {
  if (str_value.empty()) {
    col->set_count_nas(col->count_nas() + 1);
  } else {
    auto* items = col->mutable_categorical()->mutable_items();
    auto& item = (*items)[str_value];
    item.set_count(item.count() + 1);
  }
  return absl::OkStatus();
}

absl::Status UpdateCategoricalIntColumnSpec(
    int int_value, proto::Column* col,
    proto::DataSpecificationAccumulator::Column* col_acc) {
  if (int_value <= -1) {
    col->set_count_nas(col->count_nas() + 1);
  } else {
    if (int_value >= col->categorical().number_of_unique_values()) {
      col->mutable_categorical()->set_number_of_unique_values(int_value + 1);
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<int64_t> CountNumberOfExamples(absl::string_view typed_path) {
  std::string sharded_path;
  proto::DatasetFormat format;
  ASSIGN_OR_RETURN(std::tie(sharded_path, format),
                   GetDatasetPathAndTypeOrStatus(typed_path));
  std::vector<std::string> paths;
  RETURN_IF_ERROR(utils::ExpandInputShards(sharded_path, &paths));
  LOG(INFO) << "Counting the number of examples on " << paths.size()
            << " shard(s)";
  std::atomic<int64_t> number_of_examples{0};

  const auto& format_name = proto::DatasetFormat_Name(format);
  ASSIGN_OR_RETURN(
      auto creator, AbstractDataSpecCreatorRegisterer::Create(format_name),
      _ << "When creating a dataspec creator to read " << sharded_path
        << ". Make sure the format dependency is linked");

  {
    yggdrasil_decision_forests::utils::concurrency::ThreadPool pool(
        50, {.name_prefix = std::string("CountNumberOfExamples")});
    for (const auto& path : paths) {
      pool.Schedule([&, path]() {
        number_of_examples += creator->CountExamples(path).value();
      });
    }
  }
  return number_of_examples;
}

absl::StatusOr<bool> BuildColumnGuide(
    const absl::string_view col_name,
    const proto::DataSpecificationGuide& guide, proto::ColumnGuide* col_guide) {
  bool found_user_guide = false;
  std::string matched_column_guide_pattern;

  // Set the default guide.
  *col_guide = guide.default_column_guide();

  // Search for a matching guide.
  for (auto& candidate_guide : guide.column_guides()) {
    if (!std::regex_match(std::string(col_name),
                          std::regex(candidate_guide.column_name_pattern()))) {
      continue;
    }
    // The spec guide contains a column guide matching this column name.

    if (found_user_guide && !candidate_guide.allow_multi_match()) {
      return absl::InvalidArgumentError(absl::Substitute(
          "At least two different column guides are matching the same "
          "column \"$0\".\nColumn guide 1: $1\nColumn guide 2: $2"
          "\n. If this is expected, set allow_multi_match=true in"
          " the column guide. Alterntively, ensure that each column is "
          "matched by only one column guide.",
          col_name, matched_column_guide_pattern,
          candidate_guide.column_name_pattern()));
    }
    MergeColumnGuide(candidate_guide, col_guide);
    found_user_guide = true;
    matched_column_guide_pattern = candidate_guide.column_name_pattern();
  }

  return found_user_guide;
}

absl::Status UpdateSingleColSpecWithGuideInfo(
    const proto::ColumnGuide& col_guide, proto::Column* col) {
  if (IsCategorical(col->type()) && col_guide.has_categorial()) {
    col->mutable_categorical()->set_max_number_of_unique_values(
        col_guide.categorial().max_vocab_count());

    col->mutable_categorical()->set_min_value_count(
        col_guide.categorial().min_vocab_frequency());

    col->mutable_categorical()->set_is_already_integerized(
        col_guide.categorial().is_already_integerized());

    if (col_guide.categorial().has_number_of_already_integerized_values()) {
      if (!col_guide.categorial().is_already_integerized()) {
        return absl::InvalidArgumentError(
            "\"number_of_already_integerized_values\" is set for a categorical "
            "column that is not already integerized.");
      }
      col->mutable_categorical()->set_number_of_unique_values(
          col_guide.categorial().number_of_already_integerized_values());
    }
  }
  if (IsMultiDimensional(col->type()) && col_guide.has_tokenizer()) {
    *col->mutable_tokenizer() = col_guide.tokenizer().tokenizer();
  }

  if (col->type() == ColumnType::DISCRETIZED_NUMERICAL) {
    col->mutable_discretized_numerical()->set_maximum_num_bins(
        col_guide.discretized_numerical().maximum_num_bins());
    col->mutable_discretized_numerical()->set_min_obs_in_bins(
        col_guide.discretized_numerical().min_obs_in_bins());
  }
  return absl::OkStatus();
}

}  // namespace dataset
}  // namespace yggdrasil_decision_forests

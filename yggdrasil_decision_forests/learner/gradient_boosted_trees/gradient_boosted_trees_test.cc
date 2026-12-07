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

// Gradient Boosted Trees algorithms tests.

#include "yggdrasil_decision_forests/learner/gradient_boosted_trees/gradient_boosted_trees.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/base/log_severity.h"
#include "absl/container/btree_set.h"
#include "absl/container/fixed_array.h"
#include "absl/log/log.h"
#include "absl/log/scoped_mock_log.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "yggdrasil_decision_forests/dataset/data_spec.h"
#include "yggdrasil_decision_forests/dataset/data_spec.pb.h"
#include "yggdrasil_decision_forests/dataset/data_spec_inference.h"
#include "yggdrasil_decision_forests/dataset/types.h"
#include "yggdrasil_decision_forests/dataset/vertical_dataset.h"
#include "yggdrasil_decision_forests/dataset/vertical_dataset_io.h"
#include "yggdrasil_decision_forests/learner/abstract_learner.h"
#include "yggdrasil_decision_forests/learner/abstract_learner.pb.h"
#include "yggdrasil_decision_forests/learner/decision_tree/decision_tree.pb.h"
#include "yggdrasil_decision_forests/learner/gradient_boosted_trees/gradient_boosted_trees.pb.h"
#include "yggdrasil_decision_forests/learner/gradient_boosted_trees/loss/loss_imp_custom_binary_classification.h"
#include "yggdrasil_decision_forests/learner/gradient_boosted_trees/loss/loss_imp_custom_multi_classification.h"
#include "yggdrasil_decision_forests/learner/gradient_boosted_trees/loss/loss_imp_custom_regression.h"
#include "yggdrasil_decision_forests/learner/gradient_boosted_trees/loss/loss_interface.h"
#include "yggdrasil_decision_forests/learner/gradient_boosted_trees/loss/loss_library.h"
#include "yggdrasil_decision_forests/learner/learner_library.h"
#include "yggdrasil_decision_forests/metric/metric.h"
#include "yggdrasil_decision_forests/metric/report.h"
#include "yggdrasil_decision_forests/model/abstract_model.h"
#include "yggdrasil_decision_forests/model/abstract_model.pb.h"
#include "yggdrasil_decision_forests/model/decision_tree/decision_tree.h"
#include "yggdrasil_decision_forests/model/decision_tree/decision_tree.pb.h"
#include "yggdrasil_decision_forests/model/gradient_boosted_trees/gradient_boosted_trees.h"
#include "yggdrasil_decision_forests/model/gradient_boosted_trees/gradient_boosted_trees.pb.h"
#include "yggdrasil_decision_forests/utils/distribution.pb.h"
#include "yggdrasil_decision_forests/utils/filesystem.h"
#include "yggdrasil_decision_forests/utils/logging.h"
#include "yggdrasil_decision_forests/utils/model_analysis.h"
#include "yggdrasil_decision_forests/utils/random.h"
#include "yggdrasil_decision_forests/utils/sharded_io.h"
#include "yggdrasil_decision_forests/utils/snapshot.h"
#include "yggdrasil_decision_forests/utils/status_macros.h"
#include "yggdrasil_decision_forests/utils/test.h"
#include "yggdrasil_decision_forests/utils/test_utils.h"

namespace yggdrasil_decision_forests {
namespace model {
namespace gradient_boosted_trees {
namespace {

using test::EqualsProto;
using test::StatusIs;
using ::testing::_;
using ::testing::AnyNumber;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::SizeIs;
using ::testing::UnorderedElementsAre;
using Internal = ::yggdrasil_decision_forests::model::decision_tree::proto::
    DecisionTreeTrainingConfig::Internal;

std::string DatasetDir() {
  return file::JoinPath(
      test::DataRootDirectory(),
      "yggdrasil_decision_forests/test_data/dataset");
}

absl::StatusOr<dataset::VerticalDataset> CreateToyDataset() {
  dataset::VerticalDataset dataset;
  *dataset.mutable_data_spec() = PARSE_TEST_PROTO(R"pb(
    columns { type: NUMERICAL name: "a" }
    columns {
      type: CATEGORICAL
      name: "b"
      categorical { number_of_unique_values: 3 is_already_integerized: true }
    }
  )pb");
  RETURN_IF_ERROR(dataset.CreateColumnsFromDataspec());
  RETURN_IF_ERROR(dataset.AppendExampleWithStatus({{"a", "1"}, {"b", "1"}}));
  RETURN_IF_ERROR(dataset.AppendExampleWithStatus({{"a", "2"}, {"b", "2"}}));
  RETURN_IF_ERROR(dataset.AppendExampleWithStatus({{"a", "3"}, {"b", "1"}}));
  RETURN_IF_ERROR(dataset.AppendExampleWithStatus({{"a", "4"}, {"b", "2"}}));
  return dataset;
}

// Same as "CreateToyDataset", with a constant example weight of 2.
absl::StatusOr<dataset::VerticalDataset> CreateWeightedToyDataset() {
  dataset::VerticalDataset dataset;
  *dataset.mutable_data_spec() = PARSE_TEST_PROTO(R"pb(
    columns { type: NUMERICAL name: "a" }
    columns {
      type: CATEGORICAL
      name: "b"
      categorical { number_of_unique_values: 3 is_already_integerized: true }
    }
    columns { type: NUMERICAL name: "w" }
  )pb");
  RETURN_IF_ERROR(dataset.CreateColumnsFromDataspec());
  RETURN_IF_ERROR(
      dataset.AppendExampleWithStatus({{"a", "1"}, {"b", "1"}, {"w", "2"}}));
  RETURN_IF_ERROR(
      dataset.AppendExampleWithStatus({{"a", "2"}, {"b", "2"}, {"w", "2"}}));
  RETURN_IF_ERROR(
      dataset.AppendExampleWithStatus({{"a", "3"}, {"b", "1"}, {"w", "2"}}));
  RETURN_IF_ERROR(
      dataset.AppendExampleWithStatus({{"a", "4"}, {"b", "2"}, {"w", "2"}}));
  return dataset;
}

// Shards a dataset. Returns the sharded path in the temp directory.
std::string ShardDataset(const dataset::VerticalDataset& dataset,
                         const int num_shards, const float sampling) {
  const auto sharded_dir = file::JoinPath(test::TmpDirectory(), "sharded");
  const auto sharded_path =
      file::JoinPath(sharded_dir, absl::StrCat("dataset@", num_shards));
  const auto typed_sharded_path = absl::StrCat("csv:", sharded_path);
  CHECK_OK(file::RecursivelyCreateDir(sharded_dir, file::Defaults()));
  std::vector<std::string> shards;
  CHECK_OK(utils::ExpandOutputShards(sharded_path, &shards));

  // Down-sample the number of examples.
  std::vector<UnsignedExampleIdx> examples(dataset.nrow());
  std::iota(examples.begin(), examples.end(), 0);
  std::mt19937 rnd;
  std::shuffle(examples.begin(), examples.end(), rnd);
  examples.resize(std::lround(sampling * dataset.nrow()));

  for (int shard_idx = 0; shard_idx < num_shards; shard_idx++) {
    std::vector<UnsignedExampleIdx> idxs;
    for (int i = shard_idx; i < examples.size(); i += num_shards) {
      idxs.push_back(examples[i]);
    }
    CHECK_OK(
        dataset::SaveVerticalDataset(dataset.Extract(idxs).value(),
                                     absl::StrCat("csv:", shards[shard_idx])));
  }
  return typed_sharded_path;
}

// Custom loss for mean squared error loss.
CustomRegressionLossFunctions MeanSquaredErrorCustomLoss() {
  auto initial_predictions =
      [](const absl::Span<const float>& labels,
         const absl::Span<const float>& weights) -> absl::StatusOr<float> {
    STATUS_CHECK_EQ(labels.size(), weights.size());
    double weighted_sum_values = 0;
    double sum_weights = 0;

    for (size_t example_idx = 0; example_idx < labels.size(); example_idx++) {
      sum_weights += weights[example_idx];
      weighted_sum_values += weights[example_idx] * labels[example_idx];
    }
    return weighted_sum_values / sum_weights;
  };
  auto loss =
      [](const absl::Span<const float>& labels,
         const absl::Span<const float>& predictions,
         const absl::Span<const float>& weights) -> absl::StatusOr<float> {
    STATUS_CHECK_EQ(labels.size(), predictions.size());
    STATUS_CHECK_EQ(labels.size(), weights.size());
    return metric::RMSE(labels, predictions, weights).value();
  };
  auto gradient_and_hessian = [](const absl::Span<const float>& labels,
                                 const absl::Span<const float>& predictions,
                                 absl::Span<float> gradients,
                                 absl::Span<float> hessian) -> absl::Status {
    const auto num_examples = labels.size();
    STATUS_CHECK_EQ(predictions.size(), num_examples);
    STATUS_CHECK_EQ(gradients.size(), num_examples);
    STATUS_CHECK_EQ(hessian.size(), num_examples);

    for (size_t example_idx = 0; example_idx < num_examples; example_idx++) {
      const float label = labels[example_idx];
      const float prediction = predictions[example_idx];
      gradients[example_idx] = label - prediction;
      hessian[example_idx] = 1.f;
    }
    return absl::OkStatus();
  };
  return CustomRegressionLossFunctions{initial_predictions, loss,
                                       gradient_and_hessian};
}

// Custom loss for binomial loss.
CustomBinaryClassificationLossFunctions BinomialCustomLoss() {
  auto initial_predictions =
      [](const absl::Span<const int32_t>& labels,
         const absl::Span<const float>& weights) -> absl::StatusOr<float> {
    STATUS_CHECK_EQ(labels.size(), weights.size());

    double weighted_sum_positive = 0;
    double sum_weights = 0;
    for (size_t example_idx = 0; example_idx < labels.size(); example_idx++) {
      sum_weights += weights[example_idx];
      weighted_sum_positive +=
          weights[example_idx] * (labels[example_idx] == 2);
    }
    const double ratio_positive = weighted_sum_positive / sum_weights;

    if (ratio_positive == 0.0) {
      return -std::numeric_limits<float>::max();
    } else if (ratio_positive == 1.0) {
      return std::numeric_limits<float>::max();
    } else {
      return std::log(ratio_positive / (1. - ratio_positive));
    }
  };
  auto loss =
      [](const absl::Span<const int32_t>& labels,
         const absl::Span<const float>& predictions,
         const absl::Span<const float>& weights) -> absl::StatusOr<float> {
    STATUS_CHECK_EQ(labels.size(), predictions.size());
    STATUS_CHECK_EQ(labels.size(), weights.size());

    double sum_loss = 0;
    double sum_weights = 0;
    for (size_t example_idx = 0; example_idx < labels.size(); example_idx++) {
      // The loss function expects a 0/1 label.
      const bool pos_label = labels[example_idx] == 2;
      const float label_for_loss = pos_label ? 1.f : 0.f;
      const float prediction = predictions[example_idx];
      const float weight = weights[example_idx];
      sum_weights += weight;
      sum_loss -=
          2 * weight *
          (label_for_loss * prediction - std::log(1.f + std::exp(prediction)));
    }
    return sum_loss / sum_weights;
  };
  auto gradient_and_hessian =
      [](const absl::Span<const int32_t>& labels,
         const absl::Span<const float>& predictions,
         const absl::Span<float> gradient,
         const absl::Span<float> hessian) -> absl::Status {
    const auto num_examples = labels.size();
    STATUS_CHECK_EQ(gradient.size(), num_examples);
    STATUS_CHECK_EQ(hessian.size(), num_examples);

    for (size_t example_idx = 0; example_idx < num_examples; example_idx++) {
      const float label = (labels[example_idx] == 2) ? 1.f : 0.f;
      const float prediction = predictions[example_idx];
      const float prediction_proba = 1.f / (1.f + std::exp(-prediction));
      gradient[example_idx] = label - prediction_proba;
      hessian[example_idx] = prediction_proba * (1 - prediction_proba);
    }
    return absl::OkStatus();
  };
  return CustomBinaryClassificationLossFunctions{initial_predictions, loss,
                                                 gradient_and_hessian};
}

// Custom Loss for equal to three-class multinomial loss.
CustomMultiClassificationLossFunctions Multinomial3CustomLoss() {
  constexpr int dimension = 3;
  auto initial_predictions =
      [](const absl::Span<const int32_t>& labels,
         const absl::Span<const float>& weights,
         const absl::Span<float> initial_predictions_out) -> absl::Status {
    for (int i = 0; i < dimension; i++) {
      initial_predictions_out[i] = 0;
    }
    return absl::OkStatus();
  };
  auto loss =
      [](const absl::Span<const int32_t>& labels,
         const absl::Span<const float>& predictions,
         const absl::Span<const float>& weights) -> absl::StatusOr<float> {
    double loss = 0;
    double sum_weights = 0;
    for (size_t example_idx = 0; example_idx < labels.size(); example_idx++) {
      const int label = labels[example_idx];
      float sum_exp = 0;
      const float weight = weights[example_idx];
      sum_weights += weight;
      for (int grad_idx = 0; grad_idx < dimension; grad_idx++) {
        const float exp_val =
            std::exp(predictions[grad_idx + example_idx * dimension]);
        sum_exp += exp_val;
      }
      // Loss: - log(predict_proba[true_label])
      const float tree_label_exp_value =
          std::exp(predictions[(label - 1) + example_idx * dimension]);
      loss -= weight * std::log(tree_label_exp_value / sum_exp);
    }
    return loss / sum_weights;
  };
  auto gradient_and_hessian =
      [](const absl::Span<const int32_t>& labels,
         const absl::Span<const float>& predictions,
         absl::Span<const absl::Span<float>> gradient,
         absl::Span<const absl::Span<float>> hessian) -> absl::Status {
    absl::FixedArray<float> accumulator(dimension);
    const auto num_examples = labels.size();

    for (size_t example_idx = 0; example_idx < num_examples; example_idx++) {
      // Compute normalization term.
      float sum_exp = 0;
      for (int grad_idx = 0; grad_idx < dimension; grad_idx++) {
        float exp_val =
            std::exp(predictions[grad_idx + example_idx * dimension]);
        accumulator[grad_idx] = exp_val;
        sum_exp += exp_val;
      }
      const float normalization = 1.f / sum_exp;
      // Update gradient.
      const int label_cat = labels[example_idx];
      for (int grad_idx = 0; grad_idx < dimension; grad_idx++) {
        const float label = (label_cat == (grad_idx + 1)) ? 1.f : 0.f;
        const float prediction = accumulator[grad_idx] * normalization;
        const float grad = label - prediction;
        const float abs_grad = std::abs(grad);
        // Examples should be blocks
        gradient[grad_idx][example_idx] = grad;
        hessian[grad_idx][example_idx] = abs_grad * (1 - abs_grad);
      }
    }
    return absl::OkStatus();
  };
  return CustomMultiClassificationLossFunctions{initial_predictions, loss,
                                                gradient_and_hessian};
}

// Utility to set the configured and expected sorting strategy.
void SetSortingStrategy(Internal::SortingStrategy set,
                        std::optional<Internal::SortingStrategy> expected,
                        model::proto::TrainingConfig* train_config) {
  auto* gbt_config = train_config->MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->mutable_decision_tree()->mutable_internal()->set_sorting_strategy(
      set);
  if (expected.has_value()) {
    gbt_config->mutable_decision_tree()
        ->mutable_internal()
        ->set_ensure_effective_sorting_strategy(*expected);
  }
}

TEST(GradientBoostedTrees, ExtractValidationDataset) {
  const std::string ds_typed_path =
      absl::StrCat("csv:", file::JoinPath(DatasetDir(), "adult.csv"));
  dataset::proto::DataSpecification data_spec;
  dataset::proto::DataSpecificationGuide guide;
  dataset::CreateDataSpec(ds_typed_path, false, guide, &data_spec);
  dataset::VerticalDataset dataset;
  CHECK_OK(LoadVerticalDataset(ds_typed_path, data_spec, &dataset));

  utils::RandomEngine random(1234);

  dataset::VerticalDataset training_1;
  dataset::VerticalDataset validation_1;
  CHECK_OK(internal::ExtractValidationDataset(dataset, 0.5f, -1, &training_1,
                                              &validation_1, &random));
  EXPECT_NEAR(training_1.nrow(), 0.5f * dataset.nrow(), dataset.nrow() * 0.05);
  EXPECT_EQ(training_1.nrow() + validation_1.nrow(), dataset.nrow());
  EXPECT_TRUE(training_1.OwnsColumn(0));

  dataset::VerticalDataset training_2;
  dataset::VerticalDataset validation_2;
  CHECK_OK(internal::ExtractValidationDataset(dataset, 0.0f, {}, &training_2,
                                              &validation_2, &random));
  EXPECT_EQ(training_2.nrow(), dataset.nrow());
  EXPECT_EQ(validation_2.nrow(), 0);
  EXPECT_FALSE(training_2.OwnsColumn(0));
}

TEST(GradientBoostedTrees, ExtractValidationDatasetWithGroup) {
  const std::string ds_typed_path =
      absl::StrCat("csv:", file::JoinPath(DatasetDir(), "adult.csv"));
  dataset::proto::DataSpecification data_spec;
  dataset::proto::DataSpecificationGuide guide;
  dataset::CreateDataSpec(ds_typed_path, false, guide, &data_spec);
  dataset::VerticalDataset dataset;
  CHECK_OK(LoadVerticalDataset(ds_typed_path, data_spec, &dataset));

  utils::RandomEngine random(1234);

  const int group_feature_idx =
      dataset::GetColumnIdxFromName("education", data_spec);

  const float validation_set_ratio = 0.2f;
  dataset::VerticalDataset training;
  dataset::VerticalDataset validation;
  CHECK_OK(internal::ExtractValidationDataset(dataset, validation_set_ratio,
                                              group_feature_idx, &training,
                                              &validation, &random));
  // Note: The most popular group contains ~32% of the dataset.
  EXPECT_NEAR(training.nrow(), (1.f - validation_set_ratio) * dataset.nrow(),
              dataset.nrow() * 0.20);
  EXPECT_EQ(training.nrow() + validation.nrow(), dataset.nrow());
  EXPECT_TRUE(training.OwnsColumn(0));

  const auto train_group =
      training
          .ColumnWithCastWithStatus<
              dataset::VerticalDataset::CategoricalColumn>(group_feature_idx)
          .value();
  const auto validation_group =
      validation
          .ColumnWithCastWithStatus<
              dataset::VerticalDataset::CategoricalColumn>(group_feature_idx)
          .value();

  // Ensure the intersection of the groups is empty.
  absl::btree_set<int> train_group_values(train_group->values().begin(),
                                          train_group->values().end());
  absl::btree_set<int> validation_group_values(
      validation_group->values().begin(), validation_group->values().end());
  std::vector<int> group_intersection;
  std::set_intersection(train_group_values.begin(), train_group_values.end(),
                        validation_group_values.begin(),
                        validation_group_values.end(),
                        std::back_inserter(group_intersection));
  EXPECT_TRUE(group_intersection.empty());
}

// The largest group must not be held out if it is much larger than the
// target validation set. Previously, the first (largest) group always went to
// the validation set: grouped by "native_country", "United-States" (~90% of
// the examples) was held out.
TEST(GradientBoostedTrees, ExtractValidationDatasetWithDominantGroup) {
  const std::string ds_typed_path =
      absl::StrCat("csv:", file::JoinPath(DatasetDir(), "adult.csv"));
  dataset::proto::DataSpecification data_spec;
  dataset::proto::DataSpecificationGuide guide;
  dataset::CreateDataSpec(ds_typed_path, false, guide, &data_spec);
  dataset::VerticalDataset dataset;
  CHECK_OK(LoadVerticalDataset(ds_typed_path, data_spec, &dataset));
  const int group_feature_idx =
      dataset::GetColumnIdxFromName("native_country", data_spec);

  utils::RandomEngine random(1234);
  dataset::VerticalDataset training;
  dataset::VerticalDataset validation;
  CHECK_OK(internal::ExtractValidationDataset(dataset, 0.2f, group_feature_idx,
                                              &training, &validation, &random));
  EXPECT_EQ(training.nrow() + validation.nrow(), dataset.nrow());
  EXPECT_GT(training.nrow(), 0.75 * dataset.nrow());
  EXPECT_GT(validation.nrow(), 0);
}

// With many groups of the same size, the validation set contains
// "validation_set_ratio" of the examples, like the sampling per example.
// Previously, it contained ratio / (1 + ratio) of the examples.
TEST(GradientBoostedTrees, ExtractValidationDatasetWithEqualGroups) {
  dataset::VerticalDataset dataset;
  *dataset.mutable_data_spec() = PARSE_TEST_PROTO(R"pb(
    columns {
      type: CATEGORICAL
      name: "group"
      categorical { number_of_unique_values: 201 is_already_integerized: true }
    }
  )pb");
  CHECK_OK(dataset.CreateColumnsFromDataspec());
  // 200 groups of 5 examples.
  for (int i = 0; i < 1000; i++) {
    dataset.AppendExample({{"group", absl::StrCat(1 + i / 5)}});
  }
  utils::RandomEngine random(1234);
  dataset::VerticalDataset training;
  dataset::VerticalDataset validation;
  CHECK_OK(internal::ExtractValidationDataset(dataset, 0.2f, /*group=*/0,
                                              &training, &validation, &random));
  EXPECT_EQ(validation.nrow(), 200);
  EXPECT_EQ(training.nrow(), 800);
}

// Each range of group sizes is represented in the validation set: the
// largest groups do not all go to the validation set.
TEST(GradientBoostedTrees, ExtractValidationDatasetGroupSizesAreMixed) {
  dataset::VerticalDataset dataset;
  *dataset.mutable_data_spec() = PARSE_TEST_PROTO(R"pb(
    columns {
      type: CATEGORICAL
      name: "group"
      categorical { number_of_unique_values: 1001 is_already_integerized: true }
    }
  )pb");
  CHECK_OK(dataset.CreateColumnsFromDataspec());
  // 100 groups of 10 examples (first), and 500 groups of 2 examples.
  int group = 1;
  for (int i = 0; i < 100; i++, group++) {
    for (int j = 0; j < 10; j++) {
      dataset.AppendExample({{"group", absl::StrCat(group)}});
    }
  }
  for (int i = 0; i < 500; i++, group++) {
    for (int j = 0; j < 2; j++) {
      dataset.AppendExample({{"group", absl::StrCat(group)}});
    }
  }
  utils::RandomEngine random(1234);
  dataset::VerticalDataset training;
  dataset::VerticalDataset validation;
  CHECK_OK(internal::ExtractValidationDataset(dataset, 0.2f, /*group=*/0,
                                              &training, &validation, &random));
  EXPECT_EQ(validation.nrow(), 400);
  // The validation examples of the large groups (group <= 100).
  const auto& values =
      validation.ColumnWithCast<dataset::VerticalDataset::CategoricalColumn>(0)
          ->values();
  const int64_t large = std::count_if(values.begin(), values.end(),
                                      [](int value) { return value <= 100; });
  EXPECT_EQ(large, 200);
}

TEST(GradientBoostedTrees, CreateGradientDataset) {
  ASSERT_OK_AND_ASSIGN(const dataset::VerticalDataset dataset,
                       CreateToyDataset());

  dataset::VerticalDataset gradient_dataset;
  std::vector<GradientData> gradients;
  std::vector<float> predictions;

  const auto loss_imp = CreateLoss(proto::Loss::BINOMIAL_LOG_LIKELIHOOD,
                                   model::proto::Task::CLASSIFICATION,
                                   dataset.data_spec().columns(1), {}, {})
                            .value();
  CHECK_OK(internal::CreateGradientDataset(dataset,
                                           /* label_col_idx= */ 1, *loss_imp,
                                           &gradient_dataset, &gradients,
                                           &predictions));
  EXPECT_EQ(gradient_dataset.nrow(), 4);
  const dataset::proto::DataSpecification expected_data_spec = PARSE_TEST_PROTO(
      R"pb(
        columns { type: NUMERICAL name: "a" }
        columns {
          type: CATEGORICAL
          name: "b"
          categorical {
            number_of_unique_values: 3
            is_already_integerized: true
          }
        }
        columns { type: NUMERICAL name: "__gradient__0" }
        columns { type: NUMERICAL name: "__hessian__0" }
      )pb");
  EXPECT_THAT(gradient_dataset.data_spec(), EqualsProto(expected_data_spec));

  EXPECT_EQ(gradients.size(), 1);
  EXPECT_EQ(gradients[0].gradient_column_name, "__gradient__0");
  EXPECT_EQ(gradients[0].gradient.size(), 4);
  EXPECT_EQ(predictions.size(), 4);
}

TEST(GradientBoostedTrees, SetInitialPredictions) {
  std::vector<float> predictions;
  internal::SetInitialPredictions({1, 2}, 3, &predictions);
  EXPECT_THAT(predictions, ElementsAre(1, 2, 1, 2, 1, 2));
}

TEST(GradientBoostedTrees, SampleTrainingExamplesWithGoss) {
  const UnsignedExampleIdx num_rows = 4;
  std::vector<float> weights(num_rows, 1.f);

  std::vector<float> dim1_values = {0.8, 2.0, -0.1, -3.2};
  std::vector<float> hessian_values = {1, 1, 1, 1, 1};
  GradientData dim1{.gradient = dim1_values, .hessian = hessian_values};
  std::vector<GradientData> gradients = {dim1};

  utils::RandomEngine random(1234);
  std::vector<UnsignedExampleIdx> selected_examples;

  internal::SampleTrainingExamplesWithGoss(gradients, num_rows, /*alpha=*/1.,
                                           /*beta=*/0., &random,
                                           &selected_examples, &weights);
  EXPECT_THAT(selected_examples, ElementsAre(0, 1, 2, 3));
  EXPECT_THAT(weights, ElementsAre(1, 1, 1, 1));

  selected_examples.clear();
  std::fill(weights.begin(), weights.end(), 1.f);
  internal::SampleTrainingExamplesWithGoss(gradients, num_rows, /*alpha=*/0.2,
                                           /*beta=*/0., &random,
                                           &selected_examples, &weights);
  EXPECT_THAT(selected_examples, ElementsAre(3));
  EXPECT_THAT(weights, ElementsAre(1, 1, 1, 1));

  selected_examples.clear();
  std::fill(weights.begin(), weights.end(), 1.f);
  internal::SampleTrainingExamplesWithGoss(gradients, num_rows, /*alpha=*/0.5,
                                           /*beta=*/0.2, &random,
                                           &selected_examples, &weights);
  EXPECT_THAT(selected_examples, ElementsAre(0, 1, 3));
  EXPECT_THAT(weights, ElementsAre(2.5, 1, 1, 1));
}

TEST(GradientBoostedTrees, SampleTrainingExamplesWithSelGB) {
  dataset::VerticalDataset dataset;
  *dataset.mutable_data_spec() = PARSE_TEST_PROTO(R"pb(
    columns { type: NUMERICAL name: "a" }
    columns {
      type: CATEGORICAL
      name: "b"
      categorical { number_of_unique_values: 3 is_already_integerized: true }
    }
  )pb");
  CHECK_OK(dataset.CreateColumnsFromDataspec());
  CHECK_OK(dataset.AppendExampleWithStatus({{"a", "1"}, {"b", "1"}}));
  CHECK_OK(dataset.AppendExampleWithStatus({{"a", "2"}, {"b", "2"}}));
  CHECK_OK(dataset.AppendExampleWithStatus({{"a", "0"}, {"b", "2"}}));
  CHECK_OK(dataset.AppendExampleWithStatus({{"a", "3"}, {"b", "1"}}));
  CHECK_OK(dataset.AppendExampleWithStatus({{"a", "0"}, {"b", "2"}}));
  CHECK_OK(dataset.AppendExampleWithStatus({{"a", "4"}, {"b", "2"}}));
  CHECK_OK(dataset.AppendExampleWithStatus({{"a", "0"}, {"b", "2"}}));

  RankingGroupsIndices index;
  EXPECT_OK(index.Initialize(dataset, 0, 1));
  EXPECT_EQ(index.groups().size(), 2);

  std::vector<float> predictions = {0.8, -0.1, -4.0, 2.0, 1.2, -3.2, -0.3};
  std::vector<UnsignedExampleIdx> selected_examples;

  CHECK_OK(internal::SampleTrainingExamplesWithSelGB(
      model::proto::Task::RANKING, dataset.nrow(), &index, predictions,
      /*ratio=*/1., &selected_examples));
  EXPECT_THAT(selected_examples, ElementsAre(0, 1, 2, 3, 4, 5, 6));

  selected_examples.clear();
  CHECK_OK(internal::SampleTrainingExamplesWithSelGB(
      model::proto::Task::RANKING, dataset.nrow(), &index, predictions,
      /*ratio=*/0., &selected_examples));
  EXPECT_THAT(selected_examples, ElementsAre(0, 1, 3, 5));

  selected_examples.clear();
  CHECK_OK(internal::SampleTrainingExamplesWithSelGB(
      model::proto::Task::RANKING, dataset.nrow(), &index, predictions,
      /*ratio=*/0.1, &selected_examples));
  EXPECT_THAT(selected_examples, ElementsAre(0, 1, 3, 4, 5));
}

// Helper for the training and testing on two non-overlapping samples from the
// adult dataset.
class GradientBoostedTreesOnAdult : public utils::TrainAndTestTester {
  void SetUp() override {
    train_config_.set_learner(GradientBoostedTreesLearner::kRegisteredName);
    train_config_.set_task(model::proto::Task::CLASSIFICATION);
    train_config_.set_label("income");
    dataset_filename_ = "adult.csv";
    dataset_sampling_ = 0.2f;
    deployment_config_.set_num_threads(1);
    auto* gbt_config = train_config_.MutableExtension(
        gradient_boosted_trees::proto::gradient_boosted_trees_config);
    gbt_config->mutable_decision_tree()
        ->set_internal_error_on_wrong_splitter_statistics(true);

    // By default, we expect all the learners to use pre-sortings.
    SetSortingStrategy(Internal::AUTO, Internal::PRESORTED, &train_config_);
  }
};

TEST_F(GradientBoostedTreesOnAdult, Base) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(100);
  gbt_config->mutable_decision_tree()->set_max_depth(4);

  TrainAndEvaluateModel();

  // Note: Accuracy is similar as RF (see :random_forest_test). However logloss
  // is significantly better (which is expected as, unlike RF,  GBT is
  // calibrated).
  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8644, 0.0099, 0.8636);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.2979, 0.0127, 0.2970);

  auto* gbt_model = dynamic_cast<GradientBoostedTreesModel*>(model_.get());
  EXPECT_TRUE(gbt_model->CheckStructure(
      decision_tree::CheckStructureOptions::GlobalImputation()));

  utils::ExpectEqualGoldenModel(*model_, "gbt_adult_base");
}

TEST_F(GradientBoostedTreesOnAdult, SparseOblique) {
  SetSortingStrategy(Internal::AUTO, Internal::IN_NODE, &train_config_);
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  deployment_config_.set_num_threads(5);
  gbt_config->set_num_trees(100);
  gbt_config->mutable_decision_tree()->mutable_sparse_oblique_split();

  TrainAndEvaluateModel();

  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8615, 0.01, 0.861486);
}

TEST_F(GradientBoostedTreesOnAdult, GuidedOblique) {
  SetSortingStrategy(Internal::AUTO, Internal::IN_NODE, &train_config_);
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  deployment_config_.set_num_threads(5);
  gbt_config->set_num_trees(100);
  gbt_config->mutable_decision_tree()->mutable_guided_oblique_split();

  TrainAndEvaluateModel();

  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.859336, 0.006, 0.859336);
}

TEST_F(GradientBoostedTreesOnAdult, SubsamplingDeprecatedParam) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(100);
  gbt_config->mutable_decision_tree()->set_max_depth(4);
  gbt_config->set_shrinkage(0.1f);
  gbt_config->set_subsample(0.9f);
  TrainAndEvaluateModel();

  // Note: Accuracy is similar as RF (see :random_forest_test). However logloss
  // is significantly better (which is expected as, unlike RF,  GBT is
  // calibrated).
  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8644, 0.0099, 0.8658);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.2979, 0.0127, 0.294);

  auto* gbt_model = dynamic_cast<GradientBoostedTreesModel*>(model_.get());
  EXPECT_TRUE(gbt_model->CheckStructure(
      decision_tree::CheckStructureOptions::GlobalImputation()));

  utils::ExpectEqualGoldenModel(*model_, "gbt_adult_subsampling");
}

// Train and test a model on the adult dataset.
TEST_F(GradientBoostedTreesOnAdult, SubsamplingNewParam) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(100);
  gbt_config->mutable_decision_tree()->set_max_depth(4);
  gbt_config->set_shrinkage(0.1f);
  gbt_config->mutable_stochastic_gradient_boosting()->set_ratio(0.9f);
  TrainAndEvaluateModel();

  // Note: Accuracy is similar as RF (see :random_forest_test). However, logloss
  // is significantly better (which is expected as, unlike RF, GBT is
  // calibrated).
  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8647, 0.0099, 0.8658);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.2984, 0.0162, 0.294);

  auto* gbt_model =
      dynamic_cast<const GradientBoostedTreesModel*>(model_.get());
  EXPECT_TRUE(gbt_model->CheckStructure(
      decision_tree::CheckStructureOptions::GlobalImputation()));

  utils::ExpectEqualGoldenModel(*model_, "gbt_adult_subsampling");
}

// Train and test a model on the adult dataset.
TEST_F(GradientBoostedTreesOnAdult, BaseWithNAConditions) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(100);
  gbt_config->mutable_decision_tree()->set_max_depth(4);
  gbt_config->mutable_decision_tree()->set_allow_na_conditions(true);
  TrainAndEvaluateModel();

  // Note: Accuracy is similar as RF (see :random_forest_test). However logloss
  // is significantly better (which is expected as, unlike RF,  GBT is
  // calibrated).
  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8662, 0.0104, 0.8636);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.2975, 0.0145, 0.2970);

  auto* gbt_model =
      dynamic_cast<const GradientBoostedTreesModel*>(model_.get());
  EXPECT_TRUE(gbt_model->CheckStructure(
      decision_tree::CheckStructureOptions::GlobalImputation()));

  utils::ExpectEqualGoldenModel(*model_, "gbt_adult_base_with_na");
}

TEST_F(GradientBoostedTreesOnAdult, MonotonicConstraints) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);

  gbt_config->set_use_hessian_gain(true);

  // Ensures that the tree is monotonic.
  gbt_config->mutable_decision_tree()
      ->mutable_internal()
      ->set_check_monotonic_constraints(true);

  auto* constrain_1 = train_config_.mutable_monotonic_constraints()->Add();
  constrain_1->set_feature("^age$");
  constrain_1->set_direction(model::proto::MonotonicConstraint::INCREASING);

  auto* constrain_2 = train_config_.mutable_monotonic_constraints()->Add();
  constrain_2->set_feature("^hours_per_week$");
  constrain_2->set_direction(model::proto::MonotonicConstraint::INCREASING);

  auto* constrain_3 = train_config_.mutable_monotonic_constraints()->Add();
  constrain_3->set_feature("^education_num$");
  constrain_3->set_direction(model::proto::MonotonicConstraint::INCREASING);

  TrainAndEvaluateModel();

  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8655, 0.0134, 0.8673);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.2964, 0.0138, 0.2913);

  // Show the tree structure.
  std::string description;
  model_->AppendDescriptionAndStatistics(true, &description);
  LOG(INFO) << description;

  QCHECK_OK(utils::model_analysis::AnalyseAndCreateHtmlReport(
      *model_, test_dataset_, "", "",
      file::JoinPath(test::TmpDirectory(), "analysis"), {}));
}

TEST_F(GradientBoostedTreesOnAdult, MonotonicConstraintsPure) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);

  gbt_config->set_use_hessian_gain(true);
  train_config_.set_pure_serving_model(true);

  // Ensures that the tree is monotonic.
  gbt_config->mutable_decision_tree()
      ->mutable_internal()
      ->set_check_monotonic_constraints(true);

  auto* constrain_1 = train_config_.mutable_monotonic_constraints()->Add();
  constrain_1->set_feature("^age$");
  constrain_1->set_direction(model::proto::MonotonicConstraint::INCREASING);

  auto* constrain_2 = train_config_.mutable_monotonic_constraints()->Add();
  constrain_2->set_feature("^hours_per_week$");
  constrain_2->set_direction(model::proto::MonotonicConstraint::INCREASING);

  auto* constrain_3 = train_config_.mutable_monotonic_constraints()->Add();
  constrain_3->set_feature("^education_num$");
  constrain_3->set_direction(model::proto::MonotonicConstraint::INCREASING);

  TrainAndEvaluateModel();

  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.867, 0.0111, 0.8673);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.3001, 0.0212, 0.2913);

  // Show the tree structure.
  std::string description;
  model_->AppendDescriptionAndStatistics(true, &description);
  LOG(INFO) << description;

  EXPECT_OK(utils::model_analysis::AnalyseAndCreateHtmlReport(
      *model_, test_dataset_, "", "",
      file::JoinPath(test::TmpDirectory(), "analysis"), {}));
}

TEST_F(GradientBoostedTreesOnAdult, DecreasingMonotonicConstraints) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);

  gbt_config->set_use_hessian_gain(true);

  // Ensures that the tree is monotonic.
  gbt_config->mutable_decision_tree()
      ->mutable_internal()
      ->set_check_monotonic_constraints(true);

  auto* constrain_1 = train_config_.mutable_monotonic_constraints()->Add();
  constrain_1->set_feature("^age$");
  constrain_1->set_direction(model::proto::MonotonicConstraint::DECREASING);

  auto* constrain_2 = train_config_.mutable_monotonic_constraints()->Add();
  constrain_2->set_feature("^hours_per_week$");
  constrain_2->set_direction(model::proto::MonotonicConstraint::INCREASING);

  auto* constrain_3 = train_config_.mutable_monotonic_constraints()->Add();
  constrain_3->set_feature("^education_num$");
  constrain_3->set_direction(model::proto::MonotonicConstraint::DECREASING);

  TrainAndEvaluateModel();

  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8566, 0.0097, 0.8510);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.3128, 0.0164, 0.3102);

  // Show the tree structure.
  std::string description;
  model_->AppendDescriptionAndStatistics(true, &description);
  LOG(INFO) << description;

  QCHECK_OK(utils::model_analysis::AnalyseAndCreateHtmlReport(
      *model_, test_dataset_, "", "",
      file::JoinPath(test::TmpDirectory(), "analysis"), {}));
}

TEST_F(GradientBoostedTreesOnAdult, ObliqueMonotonicConstraints) {
  SetSortingStrategy(Internal::AUTO, Internal::IN_NODE, &train_config_);

  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);

  gbt_config->mutable_decision_tree()->mutable_sparse_oblique_split();

  gbt_config->set_use_hessian_gain(true);

  auto* constrain_1 = train_config_.mutable_monotonic_constraints()->Add();
  constrain_1->set_feature("^age$");
  constrain_1->set_direction(model::proto::MonotonicConstraint::INCREASING);

  auto* constrain_2 = train_config_.mutable_monotonic_constraints()->Add();
  constrain_2->set_feature("^hours_per_week$");
  constrain_2->set_direction(model::proto::MonotonicConstraint::INCREASING);

  auto* constrain_3 = train_config_.mutable_monotonic_constraints()->Add();
  constrain_3->set_feature("^education_num$");
  constrain_3->set_direction(model::proto::MonotonicConstraint::INCREASING);

  TrainAndEvaluateModel();

  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8615, 0.0124, 0.8600);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.3059, 0.0164, 0.3046);

  // Show the tree structure.
  std::string description;
  model_->AppendDescriptionAndStatistics(true, &description);
  LOG(INFO) << description;

  QCHECK_OK(utils::model_analysis::AnalyseAndCreateHtmlReport(
      *model_, test_dataset_, "", "",
      file::JoinPath(test::TmpDirectory(), "analysis"), {}));
}

// Train and test a model on the adult dataset.
TEST_F(GradientBoostedTreesOnAdult, CustomLossBase) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(100);
  gbt_config->mutable_decision_tree()->set_max_depth(4);
  gbt_config->set_shrinkage(0.1f);
  gbt_config->mutable_stochastic_gradient_boosting()->set_ratio(0.9f);
  custom_loss_ = BinomialCustomLoss();
  TrainAndEvaluateModel();

  // The expected accuracy is the same as for the built-in loss.
  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8647, 0.0099, 0.8658);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.2984, 0.0162, 0.294);
}

// Train and test a model on the adult dataset with focal loss, but with gamma
// equals zero, which equals to log loss.
TEST_F(GradientBoostedTreesOnAdult, FocalLossWithGammaZero) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_loss(proto::Loss::BINARY_FOCAL_LOSS);
  gbt_config->set_num_trees(100);
  gbt_config->mutable_decision_tree()->set_max_depth(4);
  gbt_config->set_shrinkage(0.1f);
  gbt_config->mutable_stochastic_gradient_boosting()->set_ratio(0.9f);
  gbt_config->mutable_binary_focal_loss_options()->set_misprediction_exponent(
      0.0f);
  TrainAndEvaluateModel();

  // Similar metrics as with log loss.
  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8647, 0.0122, 0.8658);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.2969, 0.0107, 0.2949);
}

// Train and test a model on the adult dataset with focal loss, now with
// an effective gamma of 0.5.
TEST_F(GradientBoostedTreesOnAdult, FocalLossWithGammaHalf) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_loss(proto::Loss::BINARY_FOCAL_LOSS);
  gbt_config->set_num_trees(100);
  gbt_config->mutable_decision_tree()->set_max_depth(4);
  gbt_config->set_shrinkage(0.1f);
  gbt_config->mutable_stochastic_gradient_boosting()->set_ratio(0.9f);
  gbt_config->mutable_binary_focal_loss_options()->set_misprediction_exponent(
      0.5f);
  TrainAndEvaluateModel();

  // Slightly better accuracy, but worse log loss; we are not
  // optimizing for log loss directly any more.
  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8653, 0.0094, 0.8624);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.3226, 0.0218, 0.3145);
}

// Train and test a model on the adult dataset with focal loss, now with
// an effective gamma of 2.
TEST_F(GradientBoostedTreesOnAdult, FocalLossWithGammaTwo) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_loss(proto::Loss::BINARY_FOCAL_LOSS);
  gbt_config->set_num_trees(100);
  gbt_config->mutable_decision_tree()->set_max_depth(4);
  gbt_config->set_shrinkage(0.1f);
  gbt_config->mutable_stochastic_gradient_boosting()->set_ratio(0.9f);
  gbt_config->mutable_binary_focal_loss_options()->set_misprediction_exponent(
      2.0f);
  TrainAndEvaluateModel();

  // Even slightly better accuracy (could be just noise, but illustrative),
  // log loss deviates even more
  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8638, 0.0094, 0.8643);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.4107, 0.0351, 0.3924);
}

// Train and test a model on the adult dataset with focal loss, adding a
// non-default, 0.25 alpha parameter to the gamma of 2.0
TEST_F(GradientBoostedTreesOnAdult, FocalLossWithGammaTwoAlphaQuarter) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_loss(proto::Loss::BINARY_FOCAL_LOSS);
  gbt_config->set_num_trees(100);
  gbt_config->mutable_decision_tree()->set_max_depth(4);
  gbt_config->set_shrinkage(0.1f);
  gbt_config->mutable_stochastic_gradient_boosting()->set_ratio(0.9f);
  gbt_config->mutable_binary_focal_loss_options()->set_misprediction_exponent(
      2.0f);
  gbt_config->mutable_binary_focal_loss_options()
      ->set_positive_sample_coefficient(0.25f);
  TrainAndEvaluateModel();

  // Worse accuracy but smaller log loss due to low alpha
  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8503, 0.0177, 0.8553);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.3907, 0.036, 0.3753);
}

// Separate the examples used for the structure and the leaves of the model.
TEST_F(GradientBoostedTreesOnAdult, Honest) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->mutable_decision_tree()->mutable_honest();
  TrainAndEvaluateModel();
  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8589, 0.0131, 0.8606);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.3095, 0.015, 0.3065);
}
// Train a GBT with a validation dataset provided as a VerticalDataset.
TEST_F(GradientBoostedTreesOnAdult, ValidVerticalDataset) {
  pass_validation_dataset_ = true;
  inject_random_noise_ = true;
  TrainAndEvaluateModel();
  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8716, 0.0074, 0.8747);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.2795, 0.0032, 0.2776);
}

// Train a GBT with a validation dataset provided as a path.
TEST_F(GradientBoostedTreesOnAdult, ValidPathDataset) {
  pass_training_dataset_as_path_ = true;
  pass_validation_dataset_ = true;
  inject_random_noise_ = true;
  TrainAndEvaluateModel();
  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8716, 0.0074, 0.8747);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.2795, 0.0032, 0.2776);
}

TEST_F(GradientBoostedTreesOnAdult, DISABLED_VariableImportance) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_compute_permutation_variable_importance(true);

  TrainAndEvaluateModel();

  EXPECT_THAT(model_->AvailableVariableImportances(),
              UnorderedElementsAre("MEAN_DECREASE_IN_ACCURACY",
                                   "MEAN_DECREASE_IN_AP_>50K_VS_OTHERS",
                                   "MEAN_DECREASE_IN_AUC_>50K_VS_OTHERS",
                                   "MEAN_DECREASE_IN_PRAUC_>50K_VS_OTHERS",
                                   "INV_MEAN_MIN_DEPTH", "NUM_AS_ROOT",
                                   "NUM_NODES", "SUM_SCORE"));

  const auto mean_decrease_accuracy =
      model_->GetVariableImportance("MEAN_DECREASE_IN_ACCURACY").value();

  // Top 3 variables.
  const int rank_capital_gain = utils::GetVariableImportanceRank(
      "capital_gain", model_->data_spec(), mean_decrease_accuracy);
  const int rank_relationship = utils::GetVariableImportanceRank(
      "relationship", model_->data_spec(), mean_decrease_accuracy);
  const int rank_occupation = utils::GetVariableImportanceRank(
      "occupation", model_->data_spec(), mean_decrease_accuracy);

  EXPECT_LE(rank_capital_gain, 3);
  EXPECT_LE(rank_relationship, 3);
  EXPECT_LE(rank_occupation, 7);
}

class PerShardSamplingOnAdult : public ::testing::Test {
 public:
  void SetUp() override {
    // Load the datasets.
    const auto train_ds_path = absl::StrCat(
        "csv:", file::JoinPath(
                    test::DataRootDirectory(),
                    "yggdrasil_decision_forests/test_data/dataset/"
                    "adult_train.csv"));
    const auto test_ds_path = absl::StrCat(
        "csv:", file::JoinPath(
                    test::DataRootDirectory(),
                    "yggdrasil_decision_forests/test_data/dataset/"
                    "adult_test.csv"));
    dataset::CreateDataSpec(train_ds_path, false, {}, &data_spec_);
    CHECK_OK(LoadVerticalDataset(train_ds_path, data_spec_, &train_ds_));
    CHECK_OK(LoadVerticalDataset(test_ds_path, data_spec_, &test_ds_));
  }

  std::unique_ptr<model::AbstractLearner> BuildBaseLearner() {
    // Configure model training.
    model::proto::DeploymentConfig deployment_config;
    model::proto::TrainingConfig train_config;
    train_config.set_learner(GradientBoostedTreesLearner::kRegisteredName);
    train_config.set_task(model::proto::Task::CLASSIFICATION);
    train_config.set_label("income");
    train_config.add_features(".*");
    std::unique_ptr<model::AbstractLearner> learner;
    CHECK_OK(model::GetLearner(train_config, &learner, deployment_config));
    return learner;
  }

  dataset::proto::DataSpecification data_spec_;
  dataset::VerticalDataset train_ds_;
  dataset::VerticalDataset test_ds_;
};

// Training a model with the shard sampler algorithm, but with all the shards
// used for each tree.
TEST_F(PerShardSamplingOnAdult, PerShardSamplingExact) {
  auto learner = BuildBaseLearner();
  auto* gbt_config = learner->mutable_training_config()->MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);

  // Shard the training dataset.
  const auto sharded_path = ShardDataset(train_ds_, 20, 0.3);

  LOG(INFO) << "Train sharded model";
  gbt_config->mutable_sample_with_shards();

  const auto model = learner->TrainWithStatus(sharded_path, data_spec_).value();

  LOG(INFO) << "Evaluate models";
  // Evaluate the models.
  utils::RandomEngine rnd(1234);
  const auto evaluation = model->Evaluate(test_ds_, {}, &rnd);
  LOG(INFO) << "Evaluation:" << metric::TextReport(evaluation).value();

  // Sharded model is "good".
  const auto nan = std::numeric_limits<double>::quiet_NaN();
  YDF_TEST_METRIC(metric::Accuracy(evaluation), 0.8667, 0.008, nan);
}

// Model trained with the sharded algorithm and sampling.
TEST_F(PerShardSamplingOnAdult, PerShardSamplingSampling) {
  auto learner = BuildBaseLearner();
  auto* gbt_config = learner->mutable_training_config()->MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);

  // Shard the training dataset.
  const auto sharded_path = ShardDataset(train_ds_, 20, 1.0);

  // Model trained with the sharded algorithm and sampling.
  gbt_config->mutable_sample_with_shards();
  gbt_config->set_subsample(0.1f);
  const auto sharded_sampled_model =
      learner->TrainWithStatus(sharded_path, data_spec_).value();

  // Evaluate the models.
  utils::RandomEngine rnd(1234);
  const auto eval = sharded_sampled_model->Evaluate(test_ds_, {}, &rnd);

  YDF_TEST_METRIC(metric::Accuracy(eval), 0.8633, 0.006, 0.8627);
}

// Model trained with the sharded algorithm and sampling.
TEST_F(PerShardSamplingOnAdult, PerShardSamplingSamplingRecycle) {
  auto learner = BuildBaseLearner();
  auto* gbt_config = learner->mutable_training_config()->MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);

  // Shard the training dataset.
  const auto sharded_path = ShardDataset(train_ds_, 20, 1.0);

  // Model trained with the sharded algorithm and sampling.
  gbt_config->set_subsample(0.1f);
  gbt_config->mutable_sample_with_shards()->set_num_recycling(5);
  const auto sharded_sampled_model =
      learner->TrainWithStatus(sharded_path, data_spec_).value();

  // Evaluate the models.
  utils::RandomEngine rnd(1234);
  const auto eval = sharded_sampled_model->Evaluate(test_ds_, {}, &rnd);

  YDF_TEST_METRIC(metric::Accuracy(eval), 0.8589, 0.005, 0.8579);
}

// Train and test a model on the adult dataset using random categorical splits.
TEST_F(GradientBoostedTreesOnAdult, RandomCategorical) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(100);
  gbt_config->mutable_decision_tree()->set_max_depth(4);
  gbt_config->set_shrinkage(0.1f);
  gbt_config->mutable_stochastic_gradient_boosting()->set_ratio(0.9f);
  gbt_config->mutable_decision_tree()->mutable_categorical()->mutable_random();
  TrainAndEvaluateModel();

  // Note: Accuracy is similar as RF (see :random_forest_test). However logloss
  // is significantly better (which is expected as, unlike RF,  GBT is
  // calibrated).
  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8642, 0.0097, 0.8639);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.2954, 0.0095, 0.2944);

  auto* gbt_model =
      dynamic_cast<const GradientBoostedTreesModel*>(model_.get());
  EXPECT_TRUE(gbt_model->CheckStructure(
      decision_tree::CheckStructureOptions::GlobalImputation()));
}

// Train and test a model on the adult dataset with too much nodes for the
// QuickScorer serving algorithm.
TEST_F(GradientBoostedTreesOnAdult, BaseNoQuickScorer) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(100);
  gbt_config->mutable_decision_tree()->set_max_depth(10);
  gbt_config->set_shrinkage(0.1f);
  gbt_config->set_subsample(0.9f);
  TrainAndEvaluateModel();

  // Note: Accuracy is similar as RF (see :random_forest_test). However logloss
  // is significantly better (which is expected as, unlike RF,  GBT is
  // calibrated).
  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8596, 0.0134, 0.8560);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.3146, 0.0212, 0.3077);

  auto* gbt_model =
      dynamic_cast<const GradientBoostedTreesModel*>(model_.get());
  EXPECT_TRUE(gbt_model->CheckStructure(
      decision_tree::CheckStructureOptions::GlobalImputation()));
}

// Train and test a model on the adult dataset.
TEST_F(GradientBoostedTreesOnAdult, BaseConcurrentDeprecated) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(100);
  gbt_config->mutable_decision_tree()->set_max_depth(4);
  gbt_config->set_shrinkage(0.1f);
  gbt_config->set_subsample(1.0f);
  deployment_config_.set_num_threads(4);
  TrainAndEvaluateModel();

  // Note: Accuracy is similar as RF (see :random_forest_test). However logloss
  // is significantly better (which is expected as, unlike RF,  GBT is
  // calibrated).
  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8662, 0.0094, 0.8636);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.2966, 0.0145, 0.2970);

  utils::ExpectEqualGoldenModel(*model_,
                                "gbt_adult_base_concurrent_deprecated");
}

// Train and test a model on the adult dataset.
TEST_F(GradientBoostedTreesOnAdult, BaseConcurrent) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(100);
  gbt_config->mutable_decision_tree()->set_max_depth(4);
  gbt_config->set_shrinkage(0.1f);
  gbt_config->mutable_stochastic_gradient_boosting()->set_ratio(1.0f);
  deployment_config_.set_num_threads(4);
  TrainAndEvaluateModel();

  // Note: Accuracy is similar as RF (see :random_forest_test). However logloss
  // is significantly better (which is expected as, unlike RF,  GBT is
  // calibrated).
  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8656, 0.0094, 0.8636);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.296, 0.0117, 0.2970);
}

// Train and test a model on the adult dataset with Goss sampling.
TEST_F(GradientBoostedTreesOnAdult, GossDeprecated) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(100);
  gbt_config->mutable_decision_tree()->set_max_depth(4);
  gbt_config->set_shrinkage(0.1f);
  gbt_config->set_use_goss(true);
  TrainAndEvaluateModel();

  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8613, 0.0122, 0.8557);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.3062, 0.0126, 0.3092);
}

// Train and test a model on the adult dataset with Goss sampling.
TEST_F(GradientBoostedTreesOnAdult, Goss) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(100);
  gbt_config->mutable_decision_tree()->set_max_depth(4);
  gbt_config->set_shrinkage(0.1f);
  gbt_config->mutable_gradient_one_side_sampling();
  TrainAndEvaluateModel();

  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8606, 0.0106, 0.8557);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.3075, 0.0138, 0.3092);
}

// Train and test a model on the adult dataset.
TEST_F(GradientBoostedTreesOnAdult, BaseDiscretizedNumerical) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(100);
  gbt_config->mutable_decision_tree()->set_max_depth(4);
  gbt_config->set_shrinkage(0.1f);
  gbt_config->set_subsample(0.9f);
  guide_.set_detect_numerical_as_discretized_numerical(true);

  TrainAndEvaluateModel();

  // Note: Accuracy is similar as RF (see :random_forest_test). However logloss
  // is significantly better (which is expected as, unlike RF,  GBT is
  // calibrated).
  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8649, 0.0097, 0.8621);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.2986, 0.0148, 0.2957);
}

// Train and test a model on the adult dataset.
TEST_F(GradientBoostedTreesOnAdult, BaseAggressiveDiscretizedNumerical) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(100);
  gbt_config->mutable_decision_tree()->set_max_depth(4);
  gbt_config->set_shrinkage(0.1f);
  gbt_config->set_subsample(0.9f);
  guide_.set_detect_numerical_as_discretized_numerical(true);
  guide_.mutable_default_column_guide()
      ->mutable_discretized_numerical()
      ->set_maximum_num_bins(16);

  TrainAndEvaluateModel();

  // Note: Accuracy is similar as RF (see :random_forest_test). However logloss
  // is significantly better (which is expected as, unlike RF,  GBT is
  // calibrated).
  const auto nan = std::numeric_limits<double>::quiet_NaN();
  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8607, 0.0131, nan);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.3099, 0.0183, nan);
}

TEST_F(GradientBoostedTreesOnAdult, BaseWithWeights) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(100);
  gbt_config->mutable_decision_tree()->set_max_depth(4);
  gbt_config->set_shrinkage(0.1f);
  gbt_config->set_subsample(0.9f);

  TrainAndEvaluateModel(/*numerical_weight_attribute=*/"age");

  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8388, 0.0146, 0.8375);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.3614, 0.0313, 0.3533);
}

// Train and test a model on the adult dataset.
TEST_F(GradientBoostedTreesOnAdult, CustomLossWithWeights) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(100);
  gbt_config->mutable_decision_tree()->set_max_depth(4);
  gbt_config->set_shrinkage(0.1f);
  gbt_config->mutable_stochastic_gradient_boosting()->set_ratio(0.9f);
  custom_loss_ = BinomialCustomLoss();
  TrainAndEvaluateModel(/*numerical_weight_attribute=*/"age");

  // The expected accuracy is the same as for the built-in loss.
  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8388, 0.0146, 0.8375);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.3614, 0.0313, 0.3533);
}

TEST_F(GradientBoostedTreesOnAdult, NumCandidateAttributeRatio) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(100);
  gbt_config->mutable_decision_tree()->set_max_depth(4);
  gbt_config->mutable_decision_tree()->set_num_candidate_attributes_ratio(0.5f);
  gbt_config->set_shrinkage(0.1f);
  gbt_config->set_subsample(0.9f);

  TrainAndEvaluateModel();

  // Note: Accuracy is similar as RF (see :random_forest_test). However logloss
  // is significantly better (which is expected as, unlike RF,  GBT is
  // calibrated).
  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8644, 0.0108, 0.8649);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.3011, 0.0151, 0.2972);
}

// Train and test a model on the adult dataset.
TEST_F(GradientBoostedTreesOnAdult, LeafWiseGrow) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(100);
  gbt_config->mutable_decision_tree()->set_max_depth(4);
  gbt_config->set_shrinkage(0.1f);
  gbt_config->set_subsample(0.9f);
  gbt_config->mutable_decision_tree()
      ->mutable_growing_strategy_best_first_global();

  TrainAndEvaluateModel();

  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8662, 0.0094, 0.8646);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.3026, 0.0218, 0.2958);
}

// Train and test a model on the adult dataset with L2 regularization.
TEST_F(GradientBoostedTreesOnAdult, L2Regularization) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(100);
  gbt_config->mutable_decision_tree()->set_max_depth(4);
  gbt_config->set_shrinkage(0.1f);
  gbt_config->set_subsample(0.9f);
  gbt_config->set_l2_regularization(0.1f);

  TrainAndEvaluateModel();

  // Note: Accuracy is similar as RF (see :random_forest_test). However logloss
  // is significantly better (which is expected as, unlike RF,  GBT is
  // calibrated).
  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8639, 0.0097, 0.8624);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.2977, 0.011, 0.2957);
}

// Multiclass version of the algorithm on the binary class adult dataset.
TEST_F(GradientBoostedTreesOnAdult, FakeMulticlass) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_loss(proto::Loss::MULTINOMIAL_LOG_LIKELIHOOD);
  gbt_config->set_num_trees(100);
  gbt_config->mutable_decision_tree()->set_max_depth(4);
  gbt_config->set_shrinkage(0.1f);
  gbt_config->set_subsample(0.9f);

  TrainAndEvaluateModel();

  // Note: As expected, the results are similar to the binary class
  // implementation.
  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8641, 0.0099, 0.8646);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.2979, 0.0126, 0.2966);
}

// Multiclass version of the algorithm on the binary class adult dataset with L2
// regularization.
TEST_F(GradientBoostedTreesOnAdult, FakeMulticlassL2Regularization) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_loss(proto::Loss::MULTINOMIAL_LOG_LIKELIHOOD);
  gbt_config->set_num_trees(100);
  gbt_config->mutable_decision_tree()->set_max_depth(4);
  gbt_config->set_shrinkage(0.1f);
  gbt_config->set_subsample(0.9f);
  gbt_config->set_l2_regularization(0.1f);

  TrainAndEvaluateModel();

  // Note: As expected, the results are similar to the binary class
  // implementation.
  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8649, 0.0092, 0.8725);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.3002, 0.0152, 0.2953);
}

// Train and test a model on the adult dataset for a maximum given duration.
TEST_F(GradientBoostedTreesOnAdult, MaximumDuration) {
  dataset_sampling_ = 1.0f;
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(100000);  // Would train for a long time.
  train_config_.set_maximum_training_duration_seconds(10);

  TrainAndEvaluateModel();
  // Note: The "TrainAndEvaluateModel" function last a bit more because it is
  // also preparing the dataset and evaluating the final model.
#if !defined(MEMORY_SANITIZER) && !defined(THREAD_SANITIZER) && \
    !defined(ADDRESS_SANITIZER) && !defined(SKIP_TIMING_TESTS)
  EXPECT_LE(absl::ToDoubleSeconds(training_duration_), 15);
  EXPECT_GE(metric::Accuracy(evaluation_), 0.840);
#endif
}

TEST_F(GradientBoostedTreesOnAdult, MaximumDurationInTreeLocalGrowth) {
  SetSortingStrategy(Internal::AUTO, Internal::IN_NODE, &train_config_);
  dataset_sampling_ = 1.0f;
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(1);
  // Would take a very long time without a timeout inside of the tree building.
  gbt_config->mutable_decision_tree()
      ->mutable_sparse_oblique_split()
      ->set_max_num_projections(10000);
  gbt_config->mutable_decision_tree()
      ->mutable_sparse_oblique_split()
      ->set_num_projections_exponent(10);

  const double kMaximumGrowthDurationSec = 10;
  train_config_.set_maximum_training_duration_seconds(
      kMaximumGrowthDurationSec);

  TrainAndEvaluateModel();
  // Note: The "TrainAndEvaluateModel" function last a bit more because it is
  // also preparing the dataset and evaluating the final model.
#if !defined(MEMORY_SANITIZER) && !defined(THREAD_SANITIZER) && \
    !defined(ADDRESS_SANITIZER) && !defined(SKIP_TIMING_TESTS)
  EXPECT_LE(absl::ToDoubleSeconds(training_duration_),
            2 * kMaximumGrowthDurationSec);
#endif
}

TEST_F(GradientBoostedTreesOnAdult, MaximumDurationInTreeGlobalGrowth) {
  SetSortingStrategy(Internal::AUTO, Internal::IN_NODE, &train_config_);
  dataset_sampling_ = 1.0f;
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->mutable_decision_tree()
      ->mutable_growing_strategy_best_first_global();
  gbt_config->set_num_trees(1);
  // Would take a very long time without a timeout inside of the tree building.
  gbt_config->mutable_decision_tree()
      ->mutable_sparse_oblique_split()
      ->set_max_num_projections(10000);
  gbt_config->mutable_decision_tree()
      ->mutable_sparse_oblique_split()
      ->set_num_projections_exponent(10);

  const double kMaximumGrowthDurationSec = 10;
  train_config_.set_maximum_training_duration_seconds(
      kMaximumGrowthDurationSec);

  TrainAndEvaluateModel();
  // Note: The "TrainAndEvaluateModel" function last a bit more because it is
  // also preparing the dataset and evaluating the final model.
#if !defined(MEMORY_SANITIZER) && !defined(THREAD_SANITIZER) && \
    !defined(ADDRESS_SANITIZER) && !defined(SKIP_TIMING_TESTS)
  EXPECT_LE(absl::ToDoubleSeconds(training_duration_),
            3 * kMaximumGrowthDurationSec);
#endif
}

TEST_F(GradientBoostedTreesOnAdult, MaximumDurationAdaptSubsample) {
  dataset_sampling_ = 1.0f;
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(1000);
  gbt_config->set_early_stopping(
      proto::GradientBoostedTreesTrainingConfig::NONE);
  train_config_.set_maximum_training_duration_seconds(10);
  gbt_config->set_adapt_subsample_for_maximum_training_duration(true);

  TrainAndEvaluateModel();
  // Note: The "TrainAndEvaluateModel" function last a bit more because it is
  // also preparing the dataset and evaluating the final model.
#if !defined(MEMORY_SANITIZER) && !defined(THREAD_SANITIZER) && \
    !defined(ADDRESS_SANITIZER) && !defined(SKIP_TIMING_TESTS)
  EXPECT_LE(absl::ToDoubleSeconds(training_duration_), 20);
  EXPECT_GE(metric::Accuracy(evaluation_), 0.80);
#endif
}

TEST_F(GradientBoostedTreesOnAdult,
       DisableEarlyStoppingBecauseOfZeroValidationRatio) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(100);
  gbt_config->set_validation_set_ratio(0.f);
  TrainAndEvaluateModel();
}

// Train and test a model on the adult dataset.
TEST_F(GradientBoostedTreesOnAdult, Dart) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(100);
  gbt_config->mutable_dart()->set_dropout_rate(0.1f);
  gbt_config->mutable_decision_tree()->set_num_candidate_attributes(8);

  dataset_sampling_ = 1.0f;

  TrainAndEvaluateModel();

  // Note: Dart seems to be unstable.
  const auto nan = std::numeric_limits<double>::quiet_NaN();
  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8459, 0.0449, nan);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.3293, 0.0727, nan);
}

TEST_F(GradientBoostedTreesOnAdult, HessianAndSubsampling) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(100);
  gbt_config->mutable_decision_tree()->set_max_depth(4);
  gbt_config->set_subsample(0.9f);
  gbt_config->set_use_hessian_gain(true);

  TrainAndEvaluateModel();

  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8633, 0.0078, 0.8612);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.2952, 0.0104, 0.2924);
}

TEST_F(GradientBoostedTreesOnAdult, CustomLossHessian) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(100);
  gbt_config->mutable_decision_tree()->set_max_depth(4);
  gbt_config->set_subsample(0.9f);
  gbt_config->set_use_hessian_gain(true);
  custom_loss_ = BinomialCustomLoss();

  TrainAndEvaluateModel();

  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8635, 0.0085, 0.8612);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.2965, 0.0123, 0.2924);
}

TEST_F(GradientBoostedTreesOnAdult, HessianRandomCategorical) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(100);
  gbt_config->mutable_decision_tree()->set_max_depth(4);
  gbt_config->set_subsample(0.9f);
  gbt_config->set_use_hessian_gain(true);
  gbt_config->mutable_decision_tree()->mutable_categorical()->mutable_random();

  TrainAndEvaluateModel();

  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8638, 0.0085, 0.86425);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.2945, 0.0103, 0.2890);
}

TEST_F(GradientBoostedTreesOnAdult, HessianDiscretizedNumerical) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(100);
  gbt_config->mutable_decision_tree()->set_max_depth(4);
  gbt_config->set_subsample(0.9f);
  gbt_config->set_use_hessian_gain(true);
  guide_.set_detect_numerical_as_discretized_numerical(true);

  TrainAndEvaluateModel();

  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.863, 0.0092, 0.8624);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.2953, 0.0123, 0.2936);
}

TEST_F(GradientBoostedTreesOnAdult, HessianL2Categorical) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(100);
  gbt_config->mutable_decision_tree()->set_max_depth(4);
  gbt_config->set_subsample(0.9f);
  gbt_config->set_use_hessian_gain(true);
  gbt_config->set_l2_regularization_categorical(10.f);

  TrainAndEvaluateModel();

  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8638, 0.0099, 0.8627);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.2948, 0.0127, 0.2886);
}

TEST_F(GradientBoostedTreesOnAdult, MinSumHessianInLeaf) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(10);
  gbt_config->mutable_decision_tree()->set_max_depth(4);
  gbt_config->set_use_hessian_gain(true);
  constexpr float kMinSumHessian = 100.f;
  gbt_config->set_min_sum_hessian_in_leaf(kMinSumHessian);

  TrainAndEvaluateModel();

  auto* gbt_model =
      dynamic_cast<const GradientBoostedTreesModel*>(model_.get());
  ASSERT_NE(gbt_model, nullptr);
  int num_leaves = 0;
  int num_split_trees = 0;
  for (const auto& tree : gbt_model->decision_trees()) {
    if (tree->NumNodes() > 1) {
      num_split_trees++;
    }
    tree->IterateOnNodes(
        [&](const decision_tree::NodeWithChildren& node, const int depth) {
          if (node.IsLeaf()) {
            num_leaves++;
            if (tree->NumNodes() > 1) {
              EXPECT_GE(node.node().regressor().sum_hessians(), kMinSumHessian);
            }
          }
        });
  }
  EXPECT_GT(num_split_trees, 0);
}

TEST_F(GradientBoostedTreesOnAdult, MinSumHessianInLeafTooLargePreventsSplits) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(5);
  gbt_config->mutable_decision_tree()->set_max_depth(4);
  gbt_config->set_use_hessian_gain(true);
  // Setting min_sum_hessian_in_leaf higher than total dataset hessian prevents
  // all splits.
  gbt_config->set_min_sum_hessian_in_leaf(1e9f);

  TrainAndEvaluateModel();

  auto* gbt_model =
      dynamic_cast<const GradientBoostedTreesModel*>(model_.get());
  ASSERT_NE(gbt_model, nullptr);
  for (const auto& tree : gbt_model->decision_trees()) {
    EXPECT_EQ(tree->NumNodes(), 1);
  }
}

TEST_F(GradientBoostedTreesOnAdult, PureServingModel) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(100);
  train_config_.set_pure_serving_model(true);
  TrainAndEvaluateModel();

  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8661, 0.0134, 0.8618);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.3001, 0.0204, 0.2970);
}

TEST_F(GradientBoostedTreesOnAdult, MakingAModelPurePureServingModel) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(100);
  TrainAndEvaluateModel();

  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8676, 0.0129, 0.8618);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.2977, 0.0167, 0.2970);
  const auto pre_pruning_size = model_->ModelSizeInBytes().value();
  LOG(INFO) << "pre_pruning_size:" << pre_pruning_size;

  CHECK_OK(model_->MakePureServing());

  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8676, 0.0129, 0.8618);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.2977, 0.0167, 0.2970);

  const auto post_pruning_size = model_->ModelSizeInBytes().value();
  LOG(INFO) << "post_pruning_size:" << post_pruning_size;
  EXPECT_LE(static_cast<float>(post_pruning_size) / pre_pruning_size, 0.80);
}

TEST_F(GradientBoostedTreesOnAdult, PoissonLoss) {
  SetSortingStrategy(Internal::AUTO, Internal::IN_NODE, &train_config_);

  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_loss(proto::Loss::POISSON);
  train_config_.set_label("hours_per_week");
  train_config_.set_task(model::proto::Task::REGRESSION);
  gbt_config->set_num_trees(10);
  gbt_config->mutable_decision_tree()
      ->mutable_growing_strategy_best_first_global();
  gbt_config->mutable_decision_tree()->mutable_sparse_oblique_split();
  TrainAndEvaluateModel();
}

TEST_F(GradientBoostedTreesOnAdult, PoissonLossLogits) {
  SetSortingStrategy(Internal::AUTO, Internal::IN_NODE, &train_config_);

  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_loss(proto::Loss::POISSON);
  train_config_.set_label("hours_per_week");
  train_config_.set_task(model::proto::Task::REGRESSION);
  gbt_config->set_num_trees(10);
  gbt_config->mutable_decision_tree()
      ->mutable_growing_strategy_best_first_global();
  gbt_config->mutable_decision_tree()->mutable_sparse_oblique_split();
  gbt_config->set_apply_link_function(false);
  TrainAndEvaluateModel();
}

TEST_F(GradientBoostedTreesOnAdult, TotalMaxNumNodes) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_total_max_num_nodes(1000);
  TrainAndEvaluateModel();
  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.8575, 0.0115, 0.855);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.3242, 0.0113, 0.3296);
  auto* gbt_model =
      dynamic_cast<const GradientBoostedTreesModel*>(model_.get());
  EXPECT_GE(gbt_model->NumTrees(), 18);
  EXPECT_LE(gbt_model->NumTrees(), 22);
  int64_t total_num_nodes = 0;
  for (const auto& t : gbt_model->decision_trees()) {
    total_num_nodes += t->NumNodes();
  }
  EXPECT_LE(total_num_nodes, 1000);
}

// Helper for the training and testing on two non-overlapping samples from the
// Abalone dataset.
class GradientBoostedTreesOnAbalone : public utils::TrainAndTestTester {
  void SetUp() override {
    train_config_.set_learner(GradientBoostedTreesLearner::kRegisteredName);
    train_config_.set_task(model::proto::Task::REGRESSION);
    train_config_.set_label("Rings");
    dataset_filename_ = "abalone.csv";
    deployment_config_.set_num_threads(1);
    auto* gbt_config = train_config_.MutableExtension(
        gradient_boosted_trees::proto::gradient_boosted_trees_config);
    gbt_config->mutable_decision_tree()
        ->set_internal_error_on_wrong_splitter_statistics(true);
  }
};

TEST_F(GradientBoostedTreesOnAbalone, Base) {
  TrainAndEvaluateModel();
  YDF_TEST_METRIC(metric::RMSE(evaluation_), 2.1684, 0.0979, 2.1138);

  utils::ExpectEqualGoldenModel(*model_, "gbt_abalone");
}

TEST_F(GradientBoostedTreesOnAbalone, CustomLoss) {
  custom_loss_ = MeanSquaredErrorCustomLoss();
  TrainAndEvaluateModel();
  // We expect the same error as for the built-in loss.
  YDF_TEST_METRIC(metric::RMSE(evaluation_), 2.1684, 0.0979, 2.1138);
}

TEST_F(GradientBoostedTreesOnAbalone, NoValidation) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_validation_set_ratio(0);
  TrainAndEvaluateModel();
  ASSERT_OK_AND_ASSIGN(const auto plot, model_->PlotTrainingLogs());
}

TEST_F(GradientBoostedTreesOnAbalone, L2Regularization) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_l2_regularization(0.1f);
  TrainAndEvaluateModel();
  YDF_TEST_METRIC(metric::RMSE(evaluation_), 2.1593, 0.0776, 2.1241);
}

TEST_F(GradientBoostedTreesOnAbalone, SparseOblique) {
  SetSortingStrategy(Internal::AUTO, Internal::IN_NODE, &train_config_);
  deployment_config_.set_num_threads(5);
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->mutable_decision_tree()->mutable_sparse_oblique_split();
  TrainAndEvaluateModel();
  YDF_TEST_METRIC(metric::RMSE(evaluation_), 2.0971, 0.0612, 2.0842);
  utils::ExpectEqualGoldenModel(*model_, "gbt_abalone_sparse_oblique");
}

TEST_F(GradientBoostedTreesOnAbalone, SparseObliqueWithAxisAlignedSplits) {
  deployment_config_.set_num_threads(5);
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->mutable_decision_tree()
      ->mutable_sparse_oblique_split()
      ->set_include_axis_aligned_splits(true);
  TrainAndEvaluateModel();
  EXPECT_LT(metric::RMSE(evaluation_), 2.2);

  int num_higher = 0;
  int num_oblique = 0;
  int num_single_feature_oblique = 0;
  const auto* gbt_model =
      dynamic_cast<const GradientBoostedTreesModel*>(model_.get());
  ASSERT_NE(gbt_model, nullptr);
  for (const auto& tree : gbt_model->decision_trees()) {
    tree->IterateOnNodes(
        [&](const decision_tree::NodeWithChildren& node, const int depth) {
          if (node.IsLeaf()) {
            return;
          }
          const auto& condition = node.node().condition().condition();
          if (condition.has_higher_condition()) {
            num_higher++;
          }
          if (condition.has_oblique_condition()) {
            num_oblique++;
            if (condition.oblique_condition().attributes_size() < 2) {
              num_single_feature_oblique++;
            }
          }
        });
  }

  EXPECT_GT(num_higher, 0);
  EXPECT_GT(num_oblique, 0);
  EXPECT_EQ(num_single_feature_oblique, 0);
}

TEST_F(GradientBoostedTreesOnAbalone, PoissonLoss) {
  deployment_config_.set_num_threads(5);
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_loss(proto::Loss::POISSON);

  TrainAndEvaluateModel();
  YDF_TEST_METRIC(metric::RMSE(evaluation_), 2.1563, 0.0852, 2.1491);
}

TEST_F(GradientBoostedTreesOnAbalone, MAELoss) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_loss(proto::Loss::MEAN_AVERAGE_ERROR);
  TrainAndEvaluateModel();
  YDF_TEST_METRIC(metric::MAE(evaluation_), 1.5155, 0.0599, 1.5082);
  YDF_TEST_METRIC(metric::RMSE(evaluation_), 2.2608, 0.1464, 2.1864);
}

TEST_F(GradientBoostedTreesOnAbalone, MonotonicConstraintsPure) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_use_hessian_gain(true);
  train_config_.set_pure_serving_model(true);

  // Ensures that the tree is monotonic.
  gbt_config->mutable_decision_tree()
      ->mutable_internal()
      ->set_check_monotonic_constraints(true);

  auto* constrain_1 = train_config_.mutable_monotonic_constraints()->Add();
  constrain_1->set_feature("^LongestShell$");
  constrain_1->set_direction(model::proto::MonotonicConstraint::INCREASING);

  auto* constrain_2 = train_config_.mutable_monotonic_constraints()->Add();
  constrain_2->set_feature("^Diameter$");
  constrain_2->set_direction(model::proto::MonotonicConstraint::INCREASING);

  TrainAndEvaluateModel();
  YDF_TEST_METRIC(metric::MAE(evaluation_), 1.541, 0.0775, 1.5066);
  YDF_TEST_METRIC(metric::RMSE(evaluation_), 2.1702, 0.0821, 2.1427);

  // Show the tree structure.
  std::string description;
  model_->AppendDescriptionAndStatistics(true, &description);
  LOG(INFO) << description;

  EXPECT_OK(utils::model_analysis::AnalyseAndCreateHtmlReport(
      *model_, test_dataset_, "", "",
      file::JoinPath(test::TmpDirectory(), "analysis"), {}));
}

class GradientBoostedTreesOnIris : public utils::TrainAndTestTester {
  void SetUp() override {
    train_config_.set_learner(GradientBoostedTreesLearner::kRegisteredName);
    train_config_.set_task(model::proto::Task::CLASSIFICATION);
    train_config_.set_label("class");
    dataset_filename_ = "iris.csv";
    deployment_config_.set_num_threads(1);
    auto* gbt_config = train_config_.MutableExtension(
        gradient_boosted_trees::proto::gradient_boosted_trees_config);
    gbt_config->mutable_decision_tree()
        ->set_internal_error_on_wrong_splitter_statistics(true);
  }
};

TEST_F(GradientBoostedTreesOnIris, Base) {
  TrainAndEvaluateModel();
  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.9533, 0.03, 0.96);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.2988, 0.2562, 0.2597);
  // Note: R RandomForest has an OOB accuracy of 0.9467.
  utils::ExpectEqualGoldenModel(*model_, "gbt_iris");
}

// Train and test a model on the adult dataset.
TEST_F(GradientBoostedTreesOnIris, CustomLossBase) {
  custom_loss_ = Multinomial3CustomLoss();
  TrainAndEvaluateModel();
  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.9533, 0.03, 0.96);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.2988, 0.2562, 0.2255);
}

TEST_F(GradientBoostedTreesOnIris, Hessian) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_use_hessian_gain(true);
  TrainAndEvaluateModel();
  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.9533, 0.03, 0.9733);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.3628, 0.3514, 0.1464);
  utils::ExpectEqualGoldenModel(*model_, "gbt_iris_hessian");
}

// Train and test a model on the adult dataset.
TEST_F(GradientBoostedTreesOnIris, CustomLossHessian) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_use_hessian_gain(true);
  custom_loss_ = Multinomial3CustomLoss();
  TrainAndEvaluateModel();
  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.9533, 0.03, 0.9733);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.36, 0.3525, 0.1464);
}

TEST_F(GradientBoostedTreesOnIris, Dart) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(100);
  gbt_config->mutable_dart()->set_dropout_rate(0.1f);
  gbt_config->mutable_decision_tree()->set_num_candidate_attributes(8);
  TrainAndEvaluateModel();
  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.9467, 0.04, 0.9466);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.1925, 0.1226, 0.19854);
  // Note: R RandomForest has an OOB accuracy of 0.9467.
}

TEST_F(GradientBoostedTreesOnIris, InitializeWithClassPriors) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->mutable_multinomial_loss_options()
      ->set_initialize_with_class_priors(true);
  pass_validation_dataset_ = true;
  TrainAndEvaluateModel();

  ASSERT_TRUE(model_->ValidationEvaluation().has_classification());
  ASSERT_TRUE(model_->ValidationEvaluation().classification().has_confusion());
  auto training_logs_confusion_table =
      model_->ValidationEvaluation().classification().confusion();

  utils::RandomEngine rnd(1234);
  const auto a_posteriori_evaluation =
      model_->Evaluate(valid_dataset_, {}, &rnd);

  ASSERT_TRUE(a_posteriori_evaluation.has_classification());
  ASSERT_TRUE(a_posteriori_evaluation.classification().has_confusion());
  auto evaluation_confusion_table =
      a_posteriori_evaluation.classification().confusion();
  EXPECT_THAT(training_logs_confusion_table,
              EqualsProto(evaluation_confusion_table));
}

class GradientBoostedTreesOnDNA : public utils::TrainAndTestTester {
  void SetUp() override {
    train_config_.set_learner(GradientBoostedTreesLearner::kRegisteredName);
    train_config_.set_task(model::proto::Task::CLASSIFICATION);
    train_config_.set_label("LABEL");
    dataset_filename_ = "dna.csv";
    deployment_config_.set_num_threads(1);
    auto* gbt_config = train_config_.MutableExtension(
        gradient_boosted_trees::proto::gradient_boosted_trees_config);
    gbt_config->mutable_decision_tree()
        ->set_internal_error_on_wrong_splitter_statistics(true);
  }
};

TEST_F(GradientBoostedTreesOnDNA, Base) {
  TrainAndEvaluateModel();
  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.9507, 0.0108, 0.9510);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.1933, 0.08, 0.1440);
  // Note: R RandomForest has an OOB accuracy of 0.909.
}

// Unlike on Iris, the class priors on DNA are not uniform.
TEST_F(GradientBoostedTreesOnDNA, InitializeWithClassPriors) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->mutable_multinomial_loss_options()
      ->set_initialize_with_class_priors(true);
  gbt_config->set_num_trees(5);
  TrainAndEvaluateModel();
}

TEST_F(GradientBoostedTreesOnDNA, Hessian) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_use_hessian_gain(true);
  TrainAndEvaluateModel();
  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.9545, 0.0099, 0.9579);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.1733, 0.0596, 0.1404);
}

TEST_F(GradientBoostedTreesOnDNA, BaseBooleanAsNumerical) {
  guide_filename_ = "dna_guide.pbtxt";
  TrainAndEvaluateModel();
  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.9514, 0.0118, 0.9510);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.1757, 0.0568, 0.144);
  // Note: R RandomForest has an OOB accuracy of 0.909.
}

TEST_F(GradientBoostedTreesOnDNA, HessianBooleanAsNumerical) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_use_hessian_gain(true);
  guide_filename_ = "dna_guide.pbtxt";
  TrainAndEvaluateModel();
  YDF_TEST_METRIC(metric::Accuracy(evaluation_), 0.9529, 0.0104, 0.9579);
  YDF_TEST_METRIC(metric::LogLoss(evaluation_), 0.164, 0.0487, 0.1404);
}

TEST_F(GradientBoostedTreesOnDNA, ResumeTrainingWithClassPriors) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->mutable_multinomial_loss_options()
      ->set_initialize_with_class_priors(true);
  gbt_config->set_early_stopping(
      proto::GradientBoostedTreesTrainingConfig::NONE);

  // Reference: 40 iterations trained in one go.
  gbt_config->set_num_trees(40);
  TrainAndEvaluateModel();
  const double reference_logloss = metric::LogLoss(evaluation_);

  // Same budget, but interrupted and resumed at iteration 2.
  deployment_config_.set_cache_path(
      file::JoinPath(test::TmpDirectory(), "cache_class_priors_resume"));
  deployment_config_.set_try_resume_training(true);
  gbt_config->set_num_trees(2);
  TrainAndEvaluateModel();

  // Direct invariant on the intermediate model: the fast-engine path of
  // "ComputePredictions" must produce the exact same raw accumulator as the
  // slow no-engine reference path.
  auto* gbt_model = dynamic_cast<GradientBoostedTreesModel*>(model_.get());
  ASSERT_THAT(gbt_model, testing::NotNull());
  ASSERT_THAT(gbt_model->initial_predictions(),
              testing::Each(testing::Ne(0.f)));
  ASSERT_OK_AND_ASSIGN(const auto engine,
                       internal::BuildFastEngineForRawPredictions(gbt_model));
  std::vector<decision_tree::DecisionTree*> all_trees;
  all_trees.reserve(gbt_model->NumTrees());
  for (const auto& tree : gbt_model->decision_trees()) {
    all_trees.push_back(tree.get());
  }
  std::vector<float> predictions_with_engine;
  std::vector<float> predictions_without_engine;
  ASSERT_OK(internal::ComputePredictions(gbt_model, engine.get(), {}, {},
                                         test_dataset_,
                                         &predictions_with_engine));
  ASSERT_OK(internal::ComputePredictions(gbt_model, nullptr, all_trees, {},
                                         test_dataset_,
                                         &predictions_without_engine));
  EXPECT_THAT(
      predictions_with_engine,
      testing::Pointwise(testing::FloatEq(), predictions_without_engine));

  // End-to-end invariant: resuming must reproduce the uninterrupted model (up
  // to float associativity between "(initial + leaf_0) + leaf_1" and
  // "(leaf_0 + leaf_1) + initial"; without the fix this drifts by ~3e-3).
  gbt_config->set_num_trees(40);
  TrainAndEvaluateModel();
  const double resumed_logloss = metric::LogLoss(evaluation_);
  EXPECT_NEAR(resumed_logloss, reference_logloss, 5e-4);
}

TEST(GradientBoostedTrees, SetHyperParameters) {
  GradientBoostedTreesLearner learner{model::proto::TrainingConfig()};
  const auto hparam_spec =
      learner.GetGenericHyperParameterSpecification().value();
  const auto& gbdt_config =
      *learner.mutable_training_config()->MutableExtension(
          gradient_boosted_trees::proto::gradient_boosted_trees_config);
  const float epsilon = 0.0001f;

  // Defaults
  EXPECT_EQ(gbdt_config.num_trees(), 300);
  EXPECT_FALSE(
      learner.training_config().has_maximum_training_duration_seconds());
  EXPECT_NEAR(gbdt_config.validation_set_ratio(), 0.1f, epsilon);
  EXPECT_EQ(gbdt_config.early_stopping_num_trees_look_ahead(), 30);
  EXPECT_EQ(
      gbdt_config.early_stopping(),
      proto::GradientBoostedTreesTrainingConfig::VALIDATION_LOSS_INCREASE);

  EXPECT_OK(learner.SetHyperParameters(PARSE_TEST_PROTO(R"pb(
    fields {
      name: "num_trees"
      value { integer: 10 }
    }
    fields {
      name: "maximum_training_duration_seconds"
      value { real: 10 }
    }
    fields {
      name: "validation_ratio"
      value { real: 0.2 }
    }
    fields {
      name: "early_stopping_num_trees_look_ahead"
      value { integer: 10 }
    }
    fields {
      name: "early_stopping"
      value { categorical: "NONE" }
    }
  )pb")));

  // Set
  EXPECT_EQ(gbdt_config.num_trees(), 10);
  EXPECT_NEAR(learner.training_config().maximum_training_duration_seconds(),
              10., epsilon);
  EXPECT_NEAR(gbdt_config.validation_set_ratio(), 0.2, epsilon);
  EXPECT_EQ(gbdt_config.early_stopping_num_trees_look_ahead(), 10);
  EXPECT_EQ(gbdt_config.early_stopping(),
            proto::GradientBoostedTreesTrainingConfig::NONE);
  EXPECT_TRUE(gbdt_config.has_stochastic_gradient_boosting());
  EXPECT_NEAR(gbdt_config.stochastic_gradient_boosting().ratio(), 1.0, epsilon);
  EXPECT_FALSE(gbdt_config.has_subsample());

  // Extra test for the sampling.

  // Old / simple way to specify Random sampling.
  EXPECT_OK(learner.SetHyperParameters(PARSE_TEST_PROTO(R"pb(
    fields {
      name: "subsample"
      value { real: 0.2 }
    }
  )pb")));
  EXPECT_FALSE(gbdt_config.has_subsample());
  EXPECT_TRUE(gbdt_config.has_stochastic_gradient_boosting());
  EXPECT_NEAR(gbdt_config.stochastic_gradient_boosting().ratio(), 0.2, epsilon);

  // Goss
  EXPECT_OK(learner.SetHyperParameters(PARSE_TEST_PROTO(R"pb(
    fields {
      name: "sampling_method"
      value { categorical: "GOSS" }
    }
    fields {
      name: "goss_alpha"
      value { real: 0.4 }
    }
    fields {
      name: "goss_beta"
      value { real: 0.5 }
    }
  )pb")));
  EXPECT_TRUE(gbdt_config.has_gradient_one_side_sampling());
  EXPECT_NEAR(gbdt_config.gradient_one_side_sampling().alpha(), 0.4, epsilon);
  EXPECT_NEAR(gbdt_config.gradient_one_side_sampling().beta(), 0.5, epsilon);

  // Random sampling
  EXPECT_OK(learner.SetHyperParameters(PARSE_TEST_PROTO(R"pb(
    fields {
      name: "sampling_method"
      value { categorical: "RANDOM" }
    }
    fields {
      name: "subsample"
      value { real: 0.3 }
    }
  )pb")));
  EXPECT_TRUE(gbdt_config.has_stochastic_gradient_boosting());
  EXPECT_NEAR(gbdt_config.stochastic_gradient_boosting().ratio(), 0.3, epsilon);

  // No sampling.
  EXPECT_OK(learner.SetHyperParameters(PARSE_TEST_PROTO(R"pb(
    fields {
      name: "sampling_method"
      value { categorical: "NONE" }
    }
  )pb")));
  EXPECT_FALSE(gbdt_config.has_stochastic_gradient_boosting());

  // Ransom sampling with compatibility mode
  EXPECT_OK(learner.SetHyperParameters(PARSE_TEST_PROTO(R"pb(
    fields {
      name: "sampling_method"
      value { categorical: "NONE" }
    }
    fields {
      name: "subsample"
      value { real: 0.4 }
    }
  )pb")));
  EXPECT_TRUE(gbdt_config.has_stochastic_gradient_boosting());
  EXPECT_NEAR(gbdt_config.stochastic_gradient_boosting().ratio(), 0.4, epsilon);

  // Min sum hessian in leaf.
  EXPECT_OK(learner.SetHyperParameters(PARSE_TEST_PROTO(R"pb(
    fields {
      name: "min_sum_hessian_in_leaf"
      value { real: 5.0 }
    }
  )pb")));
  EXPECT_NEAR(gbdt_config.min_sum_hessian_in_leaf(), 5.0f, epsilon);

  EXPECT_THAT(learner.SetHyperParameters(PARSE_TEST_PROTO(R"pb(
    fields {
      name: "min_sum_hessian_in_leaf"
      value { real: -1.0 }
    }
  )pb")),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(GradientBoostedTrees, MinSumHessianNegativeRejected) {
  model::proto::TrainingConfig train_config;
  train_config.set_learner("GRADIENT_BOOSTED_TREES");
  auto* gbt_config = train_config.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_min_sum_hessian_in_leaf(-1.0f);
  dataset::VerticalDataset dataset;
  GradientBoostedTreesLearner learner(train_config);
  EXPECT_THAT(learner.TrainWithStatus(dataset).status(),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(GradientBoostedTrees, MinSumHessianWithoutHessianGainRejected) {
  model::proto::TrainingConfig train_config;
  train_config.set_learner("GRADIENT_BOOSTED_TREES");
  auto* gbt_config = train_config.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_min_sum_hessian_in_leaf(5.0f);
  gbt_config->set_use_hessian_gain(false);
  dataset::VerticalDataset dataset;
  GradientBoostedTreesLearner learner(train_config);
  EXPECT_THAT(learner.TrainWithStatus(dataset).status(),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(DartPredictionAccumulator, Base) {
  ASSERT_OK_AND_ASSIGN(const dataset::VerticalDataset dataset,
                       CreateToyDataset());
  std::vector<float> weights(dataset.nrow(), 1.f);

  dataset::VerticalDataset gradient_dataset;
  std::vector<GradientData> gradients;
  std::vector<float> predictions;
  const auto loss_imp =
      CreateLoss(proto::Loss::SQUARED_ERROR, model::proto::Task::REGRESSION,
                 dataset.data_spec().columns(0), {}, {})
          .value();
  CHECK_OK(internal::CreateGradientDataset(dataset,
                                           /* label_col_idx= */ 0, *loss_imp,
                                           &gradient_dataset, &gradients,
                                           &predictions));
  const auto initial_predictions =
      loss_imp
          ->InitialPredictions(dataset,
                               /* label_col_idx =*/0, weights)
          .value();
  internal::SetInitialPredictions(initial_predictions, dataset.nrow(),
                                  &predictions);
  EXPECT_NEAR(initial_predictions[0], 2.5f, 0.001f);

  utils::RandomEngine random(1234);
  CHECK_OK(loss_imp->UpdateGradients(gradient_dataset,
                                     /* label_col_idx= */ 0, predictions,
                                     /*ranking_index=*/nullptr, &gradients,
                                     &random));

  utils::RandomEngine rnd(12345);
  internal::DartPredictionAccumulator acc;
  acc.Initialize(initial_predictions, dataset.nrow());
  EXPECT_TRUE(acc.SampleIterIndices(0.5f, &rnd).empty());

  CHECK_OK(acc.GetSampledPredictions({}, &predictions));
  EXPECT_NEAR(predictions[0], 2.5f, 0.0001f);

  CHECK_OK(acc.GetAllPredictions(&predictions));
  EXPECT_NEAR(predictions[0], 2.5f, 0.0001f);

  auto tree = std::make_unique<decision_tree::DecisionTree>();
  tree->CreateRoot();
  tree->mutable_root()->CreateChildren();
  tree->mutable_root()->mutable_node()->mutable_condition()->set_attribute(0);
  tree->mutable_root()
      ->mutable_node()
      ->mutable_condition()
      ->mutable_condition()
      ->mutable_higher_condition()
      ->set_threshold(2.5f);

  tree->mutable_root()
      ->mutable_pos_child()
      ->mutable_node()
      ->mutable_regressor()
      ->set_top_value(2.0f);
  tree->mutable_root()
      ->mutable_neg_child()
      ->mutable_node()
      ->mutable_regressor()
      ->set_top_value(1.0f);

  std::vector<std::unique_ptr<decision_tree::DecisionTree>> trees;
  trees.push_back(std::move(tree));

  double mean_abs_prediction;
  CHECK_OK(acc.UpdateWithNewIteration(
      {}, proto::Loss::SQUARED_ERROR, *loss_imp, trees, gradient_dataset,
      /* num_gradient_dimensions= */ 1, &mean_abs_prediction));

  CHECK_OK(acc.GetSampledPredictions({}, &predictions));
  EXPECT_NEAR(predictions[0], 3.5f, 0.0001f);

  CHECK_OK(acc.GetAllPredictions(&predictions));
  EXPECT_NEAR(predictions[0], 3.5f, 0.0001f);

  EXPECT_EQ(acc.SampleIterIndices(0.5f, &rnd).size(), 1);
  CHECK_OK(acc.UpdateWithNewIteration(
      {0}, proto::Loss::SQUARED_ERROR, *loss_imp, trees, gradient_dataset,
      /* num_gradient_dimensions= */ 1, &mean_abs_prediction));

  CHECK_OK(acc.GetSampledPredictions({}, &predictions));
  EXPECT_NEAR(predictions[0], 2.5 + 1. * 1. * 1. / 2. + 1. * 1. / 2., 0.0001f);

  // Same value as above.
  CHECK_OK(acc.GetAllPredictions(&predictions));
  EXPECT_NEAR(predictions[0], 3.5f, 0.0001f);

  CHECK_OK(acc.GetSampledPredictions({0}, &predictions));
  EXPECT_NEAR(predictions[0], 3.f, 0.0001f);  // 2.5

  CHECK_OK(acc.GetSampledPredictions({1}, &predictions));
  EXPECT_NEAR(predictions[0], 3.f, 0.0001f);  // 2.5

  const auto scaling = acc.TreeOutputScaling();
  EXPECT_EQ(scaling.size(), 2);
  EXPECT_NEAR(scaling[0], 0.5f, 0.0001f);
  EXPECT_NEAR(scaling[1], 0.5f, 0.0001f);
}

TEST(GradientBoostedTrees, PredefinedHyperParametersClassification) {
  model::proto::TrainingConfig train_config;
  train_config.set_learner(GradientBoostedTreesLearner::kRegisteredName);
  utils::TestPredefinedHyperParametersAdultDataset(train_config, 2, 0.86);
}

TEST(GradientBoostedTrees, PredefinedHyperParametersRanking) {
  model::proto::TrainingConfig train_config;
  train_config.set_learner(GradientBoostedTreesLearner::kRegisteredName);
  utils::TestPredefinedHyperParametersRankingDataset(train_config, 2,
                                                     std::nullopt);
}

TEST(GradientBoostedTrees, RankingDeprecatedLoss) {
  model::proto::TrainingConfig train_config;
  train_config.set_learner(GradientBoostedTreesLearner::kRegisteredName);
  auto* gbt_config =
      train_config.MutableExtension(proto::gradient_boosted_trees_config);
  gbt_config->set_loss(proto::LAMBDA_MART_NDCG5);
  utils::TestPredefinedHyperParametersRankingDataset(train_config, 2,
                                                     std::nullopt);
}

TEST(GradientBoostedTrees, RankingConfigureNDCG) {
  model::proto::TrainingConfig train_config;
  train_config.set_learner(GradientBoostedTreesLearner::kRegisteredName);
  auto* gbt_config =
      train_config.MutableExtension(proto::gradient_boosted_trees_config);
  gbt_config->mutable_lambda_mart_ndcg()->set_ndcg_truncation(2);
  // Speed up this test.
  gbt_config->set_num_trees(2);

  utils::TestPredefinedHyperParametersRankingDataset(train_config, 2,
                                                     std::nullopt);
  const auto base_ds_path = absl::StrCat(
      "csv:", file::JoinPath(
                  test::DataRootDirectory(),
                  "yggdrasil_decision_forests/test_data/dataset"));
  const auto train_ds_path =
      file::JoinPath(base_ds_path, "synthetic_ranking_train.csv");
  const auto test_ds_path =
      file::JoinPath(base_ds_path, "synthetic_ranking_test.csv");

  train_config.set_label("LABEL");
  train_config.set_ranking_group("GROUP");
  train_config.set_task(model::proto::Task::RANKING);

  // Create a dataspec.
  dataset::proto::DataSpecificationGuide guide;
  auto* group_guide = guide.add_column_guides();
  group_guide->set_column_name_pattern("^GROUP$");
  group_guide->set_type(dataset::proto::HASH);

  dataset::proto::DataSpecification data_spec;
  ASSERT_OK(dataset::CreateDataSpecWithStatus(train_ds_path, false, guide,
                                              &data_spec));
  dataset::VerticalDataset train_ds;
  ASSERT_OK(LoadVerticalDataset(train_ds_path, data_spec, &train_ds));
  dataset::VerticalDataset test_ds;
  ASSERT_OK(LoadVerticalDataset(test_ds_path, data_spec, &test_ds));

  // Retrieve the preconfigured parameters.
  std::unique_ptr<model::AbstractLearner> learner;
  ASSERT_OK(model::GetLearner(train_config, &learner));
  const auto model = learner->TrainWithStatus(train_ds).value();

  const auto* gbt_model = dynamic_cast<
      const model::gradient_boosted_trees::GradientBoostedTreesModel*>(
      model.get());
  ASSERT_NE(gbt_model, nullptr);
  EXPECT_EQ(gbt_model->loss(), proto::LAMBDA_MART_NDCG);
  ASSERT_TRUE(gbt_model->loss_config().has_lambda_mart_ndcg());
  ASSERT_TRUE(
      gbt_model->loss_config().lambda_mart_ndcg().has_ndcg_truncation());
  EXPECT_EQ(gbt_model->loss_config().lambda_mart_ndcg().ndcg_truncation(), 2);
  std::string description = gbt_model->DescriptionAndStatistics();
  EXPECT_THAT(description, testing::HasSubstr("LAMBDA_MART_NDCG@2"));
}

TEST_F(GradientBoostedTreesOnAdult, InterruptAndResumeTraining) {
  // Train a model for a few seconds, interrupt its training, and resume it.

  deployment_config_.set_cache_path(
      file::JoinPath(test::TmpDirectory(), "cache"));
  deployment_config_.set_try_resume_training(true);
  deployment_config_.set_resume_training_snapshot_interval_seconds(1);

  // Configure a training that would take a long time.
  // Note: The quality of this model will be poor as it will overfit strongly
  // the training dataset.
  auto* gbt_config =
      train_config_.MutableExtension(proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(100000);
  gbt_config->set_early_stopping(
      proto::GradientBoostedTreesTrainingConfig::NONE);

  // Train for 10 seconds.
  interrupt_training_after = absl::Seconds(10);
  check_model = false;
  TrainAndEvaluateModel();
  auto interrupted_model = std::move(model_);

  const auto get_gbt = [](const std::unique_ptr<model::AbstractModel>& mdl) {
    return dynamic_cast<const GradientBoostedTreesModel*>(mdl.get());
  };

  // Check snapshots
  ASSERT_OK_AND_ASSIGN(std::deque<int> snapshots,
                       utils::GetSnapshots(file::JoinPath(
                           deployment_config_.cache_path(), "snapshot")));
  // The training will create 9 or 10 snapshots, but we guarantee that only 3 of
  // them will be there.
  ASSERT_THAT(snapshots, SizeIs(3));
  EXPECT_EQ(snapshots.back(), get_gbt(interrupted_model)->NumTrees());

  // Resume the training with 100 extra trees.
  gbt_config->set_num_trees(get_gbt(interrupted_model)->NumTrees() + 100);
  interrupt_training_after = {};
  check_model = true;
  TrainAndEvaluateModel();
  auto resumed_model = std::move(model_);

  // Ensures that the final model contains +100 iterations from the interrupted
  // model.
  EXPECT_EQ(get_gbt(interrupted_model)->NumTrees() + 100,
            get_gbt(resumed_model)->NumTrees());

  // Check snapshots again.
  ASSERT_OK_AND_ASSIGN(snapshots,
                       utils::GetSnapshots(file::JoinPath(
                           deployment_config_.cache_path(), "snapshot")));
  ASSERT_THAT(snapshots, SizeIs(3));
  EXPECT_EQ(snapshots.back(), get_gbt(resumed_model)->NumTrees());
}

TEST_F(GradientBoostedTreesOnAdult, EarlyStoppingInitialIteration) {
  ASSERT_OK_AND_ASSIGN(const dataset::VerticalDataset dataset,
                       CreateToyDataset());
  // Configure model training.
  model::proto::DeploymentConfig deployment_config;
  model::proto::TrainingConfig train_config;
  train_config.set_learner(GradientBoostedTreesLearner::kRegisteredName);
  train_config.set_task(model::proto::Task::CLASSIFICATION);
  train_config.set_label("b");
  train_config.add_features("a");

  std::unique_ptr<model::AbstractLearner> learner;
  auto* gbt_config = train_config.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_early_stopping_num_trees_look_ahead(1);
  gbt_config->set_validation_set_ratio(0.3f);
  gbt_config->set_early_stopping_initial_iteration(0);
  ASSERT_OK(model::GetLearner(train_config, &learner, deployment_config));
  ASSERT_OK_AND_ASSIGN(const std::unique_ptr<AbstractModel> model,
                       learner->TrainWithStatus(dataset));
  const GradientBoostedTreesModel* gbt_model =
      dynamic_cast<const GradientBoostedTreesModel*>(model.get());
  EXPECT_EQ(gbt_model->NumTrees(), 1);
  EXPECT_EQ(gbt_model->early_stopping_triggered(), true);
}

// The validation loss is only computed before "early_stopping_initial_iteration
// i.e. early stopping never selects a best model. The training should still
// succeed and the model should not be truncated.
TEST(GradientBoostedTrees, EarlyStoppingWithoutBestModel) {
  absl::ScopedMockLog log;
  EXPECT_CALL(log, Log).Times(AnyNumber());
  EXPECT_CALL(log, Log(absl::LogSeverity::kInfo, _,
                       HasSubstr("Final model num-trees:15")));

  ASSERT_OK_AND_ASSIGN(const dataset::VerticalDataset dataset,
                       CreateToyDataset());
  model::proto::TrainingConfig train_config;
  train_config.set_learner(GradientBoostedTreesLearner::kRegisteredName);
  train_config.set_task(model::proto::Task::CLASSIFICATION);
  train_config.set_label("b");
  train_config.add_features("a");
  auto* gbt_config = train_config.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_validation_set_ratio(0.3f);
  gbt_config->set_num_trees(15);
  gbt_config->set_validation_interval_in_trees(10);
  ASSERT_EQ(gbt_config->early_stopping_initial_iteration(), 10);

  std::unique_ptr<model::AbstractLearner> learner;
  ASSERT_OK(model::GetLearner(train_config, &learner));

  log.StartCapturingLogs();
  ASSERT_OK_AND_ASSIGN(const std::unique_ptr<AbstractModel> model,
                       learner->TrainWithStatus(dataset));

  const auto* gbt_model =
      dynamic_cast<const GradientBoostedTreesModel*>(model.get());
  EXPECT_EQ(gbt_model->NumTrees(), 15);
  EXPECT_EQ(gbt_model->early_stopping_triggered(), false);
  // The periodic evaluation only covers 10 trees, but the reported loss is
  // always computed on the final model.
  EXPECT_FALSE(std::isnan(gbt_model->validation_loss()));
}

TEST(GradientBoostedTrees, ValidationEvaluationWithoutPeriodicEvaluation) {
  ASSERT_OK_AND_ASSIGN(const dataset::VerticalDataset dataset,
                       CreateToyDataset());
  model::proto::TrainingConfig train_config;
  train_config.set_learner(GradientBoostedTreesLearner::kRegisteredName);
  train_config.set_task(model::proto::Task::CLASSIFICATION);
  train_config.set_label("b");
  train_config.add_features("a");
  auto* gbt_config = train_config.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_validation_set_ratio(0.3f);
  gbt_config->set_num_trees(5);
  gbt_config->set_validation_interval_in_trees(10);

  std::unique_ptr<model::AbstractLearner> learner;
  ASSERT_OK(model::GetLearner(train_config, &learner));
  ASSERT_OK_AND_ASSIGN(const std::unique_ptr<AbstractModel> model,
                       learner->TrainWithStatus(dataset));

  const auto* gbt_model =
      dynamic_cast<const GradientBoostedTreesModel*>(model.get());
  EXPECT_EQ(gbt_model->NumTrees(), 5);
  // The early stopping had no validation loss to work with, so it cannot have
  // removed any tree.
  EXPECT_EQ(gbt_model->early_stopping_triggered(), false);
  EXPECT_FALSE(std::isnan(gbt_model->validation_loss()));
  EXPECT_TRUE(gbt_model->training_logs().has_final_evaluation());
}

// The best model is the full model: early stopping does not remove any tree,
// and is therefore not "triggered".
TEST(GradientBoostedTrees, EarlyStoppingKeepingTheFullModel) {
  ASSERT_OK_AND_ASSIGN(const dataset::VerticalDataset dataset,
                       CreateToyDataset());
  model::proto::TrainingConfig train_config;
  train_config.set_learner(GradientBoostedTreesLearner::kRegisteredName);
  train_config.set_task(model::proto::Task::CLASSIFICATION);
  train_config.set_label("b");
  train_config.add_features("a");
  auto* gbt_config = train_config.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_validation_set_ratio(0.3f);
  // The model is only evaluated once, on the full model.
  gbt_config->set_num_trees(1);
  gbt_config->set_early_stopping_initial_iteration(0);

  std::unique_ptr<model::AbstractLearner> learner;
  ASSERT_OK(model::GetLearner(train_config, &learner));
  ASSERT_OK_AND_ASSIGN(const std::unique_ptr<AbstractModel> model,
                       learner->TrainWithStatus(dataset));

  const auto* gbt_model =
      dynamic_cast<const GradientBoostedTreesModel*>(model.get());
  EXPECT_EQ(gbt_model->NumTrees(), 1);
  EXPECT_EQ(gbt_model->early_stopping_triggered(), false);
  EXPECT_FALSE(std::isnan(gbt_model->validation_loss()));
}

TEST(GradientBoostedTrees, FinalValidationEvaluationIsStored) {
  ASSERT_OK_AND_ASSIGN(const dataset::VerticalDataset dataset,
                       CreateToyDataset());
  model::proto::TrainingConfig train_config;
  train_config.set_learner(GradientBoostedTreesLearner::kRegisteredName);
  train_config.set_task(model::proto::Task::CLASSIFICATION);
  train_config.set_label("b");
  train_config.add_features("a");
  auto* gbt_config = train_config.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_validation_set_ratio(0.3f);
  gbt_config->set_num_trees(5);

  std::unique_ptr<model::AbstractLearner> learner;
  ASSERT_OK(model::GetLearner(train_config, &learner));
  ASSERT_OK_AND_ASSIGN(const std::unique_ptr<AbstractModel> model,
                       learner->TrainWithStatus(dataset));

  const auto* gbt_model =
      dynamic_cast<const GradientBoostedTreesModel*>(model.get());
  ASSERT_TRUE(gbt_model->training_logs().has_final_evaluation());

  const auto validation_evaluation = gbt_model->ValidationEvaluation();
  EXPECT_EQ(validation_evaluation.task(), model::proto::Task::CLASSIFICATION);
  EXPECT_EQ(validation_evaluation.loss_name(), gbt_model->GetLossName());
  EXPECT_EQ(validation_evaluation.loss_value(), gbt_model->validation_loss());
  EXPECT_GT(validation_evaluation.count_predictions_no_weight(), 0);
  EXPECT_TRUE(validation_evaluation.classification().has_confusion());

  EXPECT_THAT(validation_evaluation.sampled_predictions(), IsEmpty());
}

TEST(GradientBoostedTrees, ValidationEvaluationCoversTheFinalModel) {
  // "CreateToyDataset" is too small: no split satisfies "min_examples", so all
  // the trees are empty and the validation loss does not depend on the number
  // of trees.
  dataset::VerticalDataset dataset;
  *dataset.mutable_data_spec() = PARSE_TEST_PROTO(R"pb(
    columns { type: NUMERICAL name: "a" }
    columns {
      type: CATEGORICAL
      name: "b"
      categorical { number_of_unique_values: 3 is_already_integerized: true }
    }
  )pb");
  ASSERT_OK(dataset.CreateColumnsFromDataspec());
  for (int example_idx = 0; example_idx < 100; example_idx++) {
    ASSERT_OK(dataset.AppendExampleWithStatus(
        {{"a", absl::StrCat(example_idx)},
         {"b", (example_idx % 3 == 0) ? "1" : "2"}}));
  }

  const auto train = [&dataset](const int num_trees,
                                const int validation_interval_in_trees) {
    model::proto::TrainingConfig train_config;
    train_config.set_learner(GradientBoostedTreesLearner::kRegisteredName);
    train_config.set_task(model::proto::Task::CLASSIFICATION);
    train_config.set_label("b");
    train_config.add_features("a");
    auto* gbt_config = train_config.MutableExtension(
        gradient_boosted_trees::proto::gradient_boosted_trees_config);
    gbt_config->set_validation_set_ratio(0.3f);
    gbt_config->set_num_trees(num_trees);
    gbt_config->set_validation_interval_in_trees(validation_interval_in_trees);
    // Keep all the trees so that the comparisons below are about the
    // evaluation, not about the model selection.
    gbt_config->set_early_stopping(
        proto::GradientBoostedTreesTrainingConfig::NONE);
    std::unique_ptr<model::AbstractLearner> learner;
    CHECK_OK(model::GetLearner(train_config, &learner));
    return learner->TrainWithStatus(dataset);
  };

  // The last periodic evaluation covers 3 of the 5 trees.
  ASSERT_OK_AND_ASSIGN(
      const std::unique_ptr<AbstractModel> model,
      train(/*num_trees=*/5, /*validation_interval_in_trees=*/3));
  // The same model, but the last periodic evaluation covers all the trees.
  ASSERT_OK_AND_ASSIGN(
      const std::unique_ptr<AbstractModel> reference_model,
      train(/*num_trees=*/5, /*validation_interval_in_trees=*/1));
  // The intermediate model covered by the last periodic evaluation of "model".
  ASSERT_OK_AND_ASSIGN(
      const std::unique_ptr<AbstractModel> intermediate_model,
      train(/*num_trees=*/3, /*validation_interval_in_trees=*/3));

  const auto* gbt_model =
      dynamic_cast<const GradientBoostedTreesModel*>(model.get());
  const auto* gbt_reference_model =
      dynamic_cast<const GradientBoostedTreesModel*>(reference_model.get());
  const auto* gbt_intermediate_model =
      dynamic_cast<const GradientBoostedTreesModel*>(intermediate_model.get());
  ASSERT_EQ(gbt_model->NumTrees(), 5);
  ASSERT_EQ(gbt_reference_model->NumTrees(), 5);
  ASSERT_EQ(gbt_intermediate_model->NumTrees(), 3);
  ASSERT_FALSE(std::isnan(gbt_model->validation_loss()));

  EXPECT_FLOAT_EQ(gbt_model->validation_loss(),
                  gbt_reference_model->validation_loss());
  EXPECT_NE(gbt_model->validation_loss(),
            gbt_intermediate_model->validation_loss());
  EXPECT_FLOAT_EQ(gbt_model->ValidationEvaluation().loss_value(),
                  gbt_reference_model->ValidationEvaluation().loss_value());
}

TEST(GradientBoostedTrees, FinalValidationEvaluationIsWeighted) {
  ASSERT_OK_AND_ASSIGN(const dataset::VerticalDataset dataset,
                       CreateWeightedToyDataset());
  model::proto::TrainingConfig train_config;
  train_config.set_learner(GradientBoostedTreesLearner::kRegisteredName);
  train_config.set_task(model::proto::Task::CLASSIFICATION);
  train_config.set_label("b");
  train_config.add_features("a");
  train_config.mutable_weight_definition()->set_attribute("w");
  train_config.mutable_weight_definition()->mutable_numerical();
  auto* gbt_config = train_config.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_validation_set_ratio(0.3f);
  gbt_config->set_num_trees(5);

  std::unique_ptr<model::AbstractLearner> learner;
  ASSERT_OK(model::GetLearner(train_config, &learner));
  ASSERT_OK_AND_ASSIGN(const std::unique_ptr<AbstractModel> model,
                       learner->TrainWithStatus(dataset));

  const auto* gbt_model =
      dynamic_cast<const GradientBoostedTreesModel*>(model.get());
  ASSERT_TRUE(gbt_model->training_logs().has_final_evaluation());

  const auto validation_evaluation = gbt_model->ValidationEvaluation();
  ASSERT_GT(validation_evaluation.count_predictions_no_weight(), 0);
  // All the examples have a weight of 2.
  EXPECT_DOUBLE_EQ(validation_evaluation.count_predictions(),
                   2. * validation_evaluation.count_predictions_no_weight());
}

TEST_F(GradientBoostedTreesOnAdult,
       EarlyStoppingBaseTriggeredWithValidationLossIncrease) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(200);
  gbt_config->mutable_decision_tree()->set_max_depth(4);

  TrainAndEvaluateModel();

  auto* gbt_model = dynamic_cast<GradientBoostedTreesModel*>(model_.get());
  EXPECT_EQ(
      gbt_config->early_stopping(),
      proto::GradientBoostedTreesTrainingConfig::VALIDATION_LOSS_INCREASE);
  EXPECT_TRUE(gbt_model->early_stopping_triggered().has_value());
  EXPECT_TRUE(gbt_model->early_stopping_triggered().value());

  EXPECT_THAT(gbt_model->DescriptionAndStatistics(),
              testing::HasSubstr("Early stopping triggered: true"));
}

TEST_F(GradientBoostedTreesOnAdult,
       EarlyStoppingBaseTriggeredWithMinValidationLossOnFullModel) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(200);
  gbt_config->mutable_decision_tree()->set_max_depth(4);
  gbt_config->set_early_stopping(proto::GradientBoostedTreesTrainingConfig::
                                     MIN_VALIDATION_LOSS_ON_FULL_MODEL);

  TrainAndEvaluateModel();

  auto* gbt_model = dynamic_cast<GradientBoostedTreesModel*>(model_.get());
  EXPECT_TRUE(gbt_model->early_stopping_triggered().has_value());
  EXPECT_TRUE(gbt_model->early_stopping_triggered().value());
}

TEST_F(GradientBoostedTreesOnAdult, EarlyStoppingTooEarlyStopWarning) {
  absl::ScopedMockLog log;
  EXPECT_CALL(log, Log).Times(AnyNumber());
  EXPECT_CALL(
      log,
      Log(absl::LogSeverity::kWarning, _,
          HasSubstr(
              "The best validation loss was obtained during iteration 3")));
  ASSERT_OK_AND_ASSIGN(const dataset::VerticalDataset dataset,
                       CreateToyDataset());
  // Configure model training.
  model::proto::DeploymentConfig deployment_config;
  model::proto::TrainingConfig train_config;
  train_config.set_learner(GradientBoostedTreesLearner::kRegisteredName);
  train_config.set_task(model::proto::Task::CLASSIFICATION);
  train_config.set_label("b");
  train_config.add_features("a");

  std::unique_ptr<model::AbstractLearner> learner;
  auto* gbt_config = train_config.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_early_stopping_num_trees_look_ahead(1);
  gbt_config->set_early_stopping_initial_iteration(3);
  gbt_config->set_validation_set_ratio(0.3f);
  ASSERT_OK(model::GetLearner(train_config, &learner, deployment_config));

  log.StartCapturingLogs();

  ASSERT_OK_AND_ASSIGN(const std::unique_ptr<AbstractModel> model,
                       learner->TrainWithStatus(dataset));
  const GradientBoostedTreesModel* gbt_model =
      dynamic_cast<const GradientBoostedTreesModel*>(model.get());
  EXPECT_EQ(gbt_model->early_stopping_triggered(), true);
}

TEST_F(GradientBoostedTreesOnAdult, EarlyStoppingTriggeredProgression) {
  // Before training, it is not set (std::nullopt).
  GradientBoostedTreesModel empty_model;
  EXPECT_FALSE(empty_model.early_stopping_triggered().has_value());

  // Once training starts but isn't early-stopped, it is false.
  // We can interrupt training to inspect the model mid-training.
  deployment_config_.set_try_resume_training(true);
  deployment_config_.set_cache_path(
      file::JoinPath(test::TmpDirectory(), "cache_progression"));
  auto* gbt_config =
      train_config_.MutableExtension(proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(100000);
  gbt_config->set_early_stopping(
      proto::GradientBoostedTreesTrainingConfig::VALIDATION_LOSS_INCREASE);
  gbt_config->set_early_stopping_num_trees_look_ahead(5000);

  interrupt_training_after = absl::ZeroDuration();
  check_model = false;
  TrainAndEvaluateModel();

  auto* interrupted_model =
      dynamic_cast<GradientBoostedTreesModel*>(model_.get());
  ASSERT_TRUE(interrupted_model->early_stopping_triggered().has_value());
  EXPECT_FALSE(interrupted_model->early_stopping_triggered().value());
}

TEST_F(GradientBoostedTreesOnIris, EarlyStoppingResetAfterTrainingStarts) {
  deployment_config_.set_cache_path(
      file::JoinPath(test::TmpDirectory(), "cache_iris"));
  deployment_config_.set_try_resume_training(true);
  deployment_config_.set_resume_training_snapshot_interval_seconds(1);

  auto* gbt_config =
      train_config_.MutableExtension(proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(100000);

  // Early stopping is triggered.
  gbt_config->set_early_stopping(
      proto::GradientBoostedTreesTrainingConfig::VALIDATION_LOSS_INCREASE);
  gbt_config->set_early_stopping_num_trees_look_ahead(1);

  check_model = false;
  TrainAndEvaluateModel();
  auto interrupted_model = std::move(model_);

  const auto get_gbt = [](const std::unique_ptr<model::AbstractModel>& mdl) {
    return dynamic_cast<const GradientBoostedTreesModel*>(mdl.get());
  };

  // Check that the early stopping is triggered.
  EXPECT_TRUE(
      get_gbt(interrupted_model)->early_stopping_triggered().has_value());
  EXPECT_TRUE(get_gbt(interrupted_model)->early_stopping_triggered().value());

  // Disable early stopping.
  gbt_config->set_early_stopping(
      proto::GradientBoostedTreesTrainingConfig::NONE);

  // Resume the training, and interrupt it again.
  interrupt_training_after = absl::Seconds(1);
  check_model = true;
  TrainAndEvaluateModel();
  auto resumed_model = std::move(model_);

  // Check that the early stopping is reset.
  EXPECT_TRUE(get_gbt(resumed_model)->early_stopping_triggered().has_value());
  EXPECT_FALSE(get_gbt(resumed_model)->early_stopping_triggered().value());
}

TEST_F(GradientBoostedTreesOnIris, InterruptAndResumeTraining) {
  // Train a model for a few seconds, interrupt its training, and resume it.

  deployment_config_.set_cache_path(
      file::JoinPath(test::TmpDirectory(), "cache_iris"));
  deployment_config_.set_try_resume_training(true);
  deployment_config_.set_resume_training_snapshot_interval_seconds(1);

  // Configure a training that would take a long time.
  // Note: The quality of this model will be poor as it will overfit strongly
  // the training dataset.
  auto* gbt_config =
      train_config_.MutableExtension(proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(100000);
  gbt_config->set_early_stopping(
      proto::GradientBoostedTreesTrainingConfig::NONE);

  // Train for 5 seconds.
  interrupt_training_after = absl::Seconds(5);
  check_model = false;
  TrainAndEvaluateModel();
  auto interrupted_model = std::move(model_);

  const auto get_gbt = [](const std::unique_ptr<model::AbstractModel>& mdl) {
    return dynamic_cast<const GradientBoostedTreesModel*>(mdl.get());
  };

  const int num_classes = 3;  // The dataset contains 3 classes.
  EXPECT_EQ(get_gbt(interrupted_model)->num_trees_per_iter(), num_classes);

  // Resume the training with 100 extra trees.
  // There are 3 trees per iterations (because the dataset contains 3 classes).
  gbt_config->set_num_trees(
      get_gbt(interrupted_model)->NumTrees() / num_classes + 100);
  interrupt_training_after = {};
  check_model = true;
  TrainAndEvaluateModel();
  auto resumed_model = std::move(model_);

  // Ensures that the final model contains +100 iterations from the interrupted
  // model.
  EXPECT_EQ(get_gbt(interrupted_model)->NumTrees() + 100 * num_classes,
            get_gbt(resumed_model)->NumTrees());
}

// Make sure that the confusion table of the training logs agrees with the
// confusion table computed a posteriori on the validation dataset.
TEST_F(GradientBoostedTreesOnAdult, BinomialLogLikelihoodConfusionTablesAgree) {
  pass_training_dataset_as_path_ = false;
  pass_validation_dataset_ = true;
  TrainAndEvaluateModel();

  ASSERT_TRUE(model_->ValidationEvaluation().has_classification());
  ASSERT_TRUE(model_->ValidationEvaluation().classification().has_confusion());
  auto training_logs_confusion_table =
      model_->ValidationEvaluation().classification().confusion();

  utils::RandomEngine rnd(1234);
  const auto a_posteriori_evaluation =
      model_->Evaluate(valid_dataset_, {}, &rnd);

  ASSERT_TRUE(a_posteriori_evaluation.has_classification());
  ASSERT_TRUE(a_posteriori_evaluation.classification().has_confusion());
  auto evaluation_confusion_table =
      a_posteriori_evaluation.classification().confusion();
  EXPECT_THAT(training_logs_confusion_table,
              EqualsProto(evaluation_confusion_table));
}

// Make sure that the confusion table of the training logs agrees with the
// confusion table computed a posteriori on the validation dataset.
// This test specifically tests sharded datasets.
TEST_F(GradientBoostedTreesOnAdult,
       BinomialLogLikelihoodConfusionTablesAgreeSharded) {
  pass_training_dataset_as_path_ = true;
  pass_validation_dataset_ = true;
  TrainAndEvaluateModel();

  ASSERT_TRUE(model_->ValidationEvaluation().has_classification());
  ASSERT_TRUE(model_->ValidationEvaluation().classification().has_confusion());
  auto training_logs_confusion_table =
      model_->ValidationEvaluation().classification().confusion();

  utils::RandomEngine rnd(1234);
  const auto a_posteriori_evaluation =
      model_->Evaluate(valid_dataset_, {}, &rnd);

  ASSERT_TRUE(a_posteriori_evaluation.has_classification());
  ASSERT_TRUE(a_posteriori_evaluation.classification().has_confusion());
  auto evaluation_confusion_table =
      a_posteriori_evaluation.classification().confusion();
  EXPECT_THAT(training_logs_confusion_table,
              EqualsProto(evaluation_confusion_table));
}

// TODO - b/311636358 Refactor the GBT tests to be more cohesive and
// comprehensive.
struct RegressionEnd2EndTestParams {
  const proto::Loss loss;
  const float expected_rmse;
};

using RegressionEnd2EndTest =
    testing::TestWithParam<RegressionEnd2EndTestParams>;

TEST_P(RegressionEnd2EndTest, LargeValues) {
  const std::string train_typed_path = absl::StrCat(
      "csv:", file::JoinPath(DatasetDir(), "two_center_regression_train.csv"));
  const std::string test_typed_path = absl::StrCat(
      "csv:", file::JoinPath(DatasetDir(), "two_center_regression_test.csv"));
  dataset::proto::DataSpecification data_spec;
  dataset::proto::DataSpecificationGuide guide;
  dataset::CreateDataSpec(train_typed_path, false, guide, &data_spec);
  dataset::VerticalDataset train_dataset;
  CHECK_OK(LoadVerticalDataset(train_typed_path, data_spec, &train_dataset));
  dataset::VerticalDataset test_dataset;
  CHECK_OK(LoadVerticalDataset(test_typed_path, data_spec, &test_dataset));
  utils::RandomEngine random(1234);

  model::proto::DeploymentConfig deployment_config;
  model::proto::TrainingConfig train_config;
  train_config.set_label("target");
  train_config.set_learner(GradientBoostedTreesLearner::kRegisteredName);
  train_config.set_task(model::proto::Task::REGRESSION);
  auto* gbt_config = train_config.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_loss(GetParam().loss);
  std::unique_ptr<model::AbstractLearner> learner;
  CHECK_OK(model::GetLearner(train_config, &learner, deployment_config));

  ASSERT_OK_AND_ASSIGN(auto model, learner->TrainWithStatus(train_dataset));
  metric::proto::EvaluationOptions eval_options;
  eval_options.set_task(model::proto::Task::REGRESSION);
  eval_options.mutable_regression()->set_enable_regression_plots(false);
  ASSERT_OK_AND_ASSIGN(auto eval, model->EvaluateWithStatus(
                                      test_dataset, eval_options, &random));

  EXPECT_NEAR(metric::RMSE(eval), GetParam().expected_rmse, 1.0);
}

INSTANTIATE_TEST_SUITE_P(
    RegressionEnd2EndTest, RegressionEnd2EndTest,
    testing::ValuesIn<RegressionEnd2EndTestParams>({
        {proto::SQUARED_ERROR, 114.8},
        {proto::MEAN_AVERAGE_ERROR, 4051.6},
        {proto::POISSON, 114.8},
    }),
    [](const testing::TestParamInfo<RegressionEnd2EndTest::ParamType>& info) {
      return proto::Loss_Name(info.param.loss);
    });

TEST_F(GradientBoostedTreesOnAdult, Determinism) {
  TrainAndEvaluateModel();
  auto model_1 = std::move(model_);

  TrainAndEvaluateModel();
  auto model_2 = std::move(model_);

  EXPECT_TRUE(model_1->DebugCompare(*model_2).empty());
}

TEST_F(GradientBoostedTreesOnAdult, Nondeterminism) {
  TrainAndEvaluateModel();
  auto model_1 = std::move(model_);

  train_config_.set_random_seed(train_config_.random_seed() + 1);
  TrainAndEvaluateModel();
  auto model_2 = std::move(model_);

  EXPECT_THAT(model_1->DebugCompare(*model_2),
              ::testing::ContainsRegex("Non matching initial predictions"));
}

class GradientBoostedTreesOnSyntheticRanking
    : public utils::TrainAndTestTester {
  void SetUp() override {
    auto* hash_column = guide_.add_column_guides();
    hash_column->set_column_name_pattern("^GROUP$");
    hash_column->set_type(dataset::proto::ColumnType::HASH);
    auto* label_column = guide_.add_column_guides();
    label_column->set_column_name_pattern("^LABEL$");
    label_column->set_type(dataset::proto::ColumnType::NUMERICAL);

    train_config_.set_learner(GradientBoostedTreesLearner::kRegisteredName);
    train_config_.set_task(model::proto::Task::RANKING);
    train_config_.set_label("LABEL");
    train_config_.set_ranking_group("GROUP");

    dataset_filename_ = "synthetic_ranking_train.csv";
    dataset_test_filename_ = "synthetic_ranking_test.csv";

    auto* gbt_config = train_config_.MutableExtension(
        gradient_boosted_trees::proto::gradient_boosted_trees_config);
    gbt_config->mutable_decision_tree()
        ->set_internal_error_on_wrong_splitter_statistics(true);
  }
};

TEST_F(GradientBoostedTreesOnSyntheticRanking, Base) {
  TrainAndEvaluateModel();
  YDF_TEST_METRIC(metric::NDCG(evaluation_), 0.7151, 0.025, 0.7169);
}

TEST_F(GradientBoostedTreesOnSyntheticRanking, SquaredError) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_loss(proto::Loss::SQUARED_ERROR);
  gbt_config->set_num_trees(5);
  TrainAndEvaluateModel();
}

TEST_F(GradientBoostedTreesOnSyntheticRanking,
       IndicatorLabelsEqualArbitraryLabels) {
  dataset_filename_ = "synthetic_ranking_indicator_train.csv";
  dataset_test_filename_ = "synthetic_ranking_indicator_test.csv";
  PrepareDataset();
  TrainModel();
  auto indicator_labels_optimized_model = std::move(model_);

  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->mutable_internal()->set_enable_ndcg_indicator_labels_optimization(
      false);
  TrainModel();

  ASSERT_THAT(model_->DebugCompare(*indicator_labels_optimized_model),
              IsEmpty());
}

TEST_F(GradientBoostedTreesOnSyntheticRanking, IndicatorLabelsQuality) {
  dataset_filename_ = "synthetic_ranking_indicator_train.csv";
  dataset_test_filename_ = "synthetic_ranking_indicator_test.csv";
  TrainAndEvaluateModel();
  YDF_TEST_METRIC(metric::NDCG(evaluation_), 0.5337, 0.0725, 0.5047);
}

class GradientBoostedTreesOnSurvivalAnalysisWithLeftTruncation
    : public utils::TrainAndTestTester {
  void SetUp() override {
    auto* deletion_observed_column = guide_.add_column_guides();
    deletion_observed_column->set_column_name_pattern("^deletion_observed$");
    deletion_observed_column->set_type(dataset::proto::ColumnType::BOOLEAN);
    train_config_.set_learner(GradientBoostedTreesLearner::kRegisteredName);
    train_config_.set_task(model::proto::Task::SURVIVAL_ANALYSIS);
    train_config_.set_label("deletion_age");
    train_config_.set_label_event_observed("deletion_observed");
    train_config_.set_label_entry_age("arrival_age");
    dataset_filename_ = "file_deletions_train.csv";
    dataset_test_filename_ = "file_deletions_test.csv";
    deployment_config_.set_num_threads(1);
    auto* gbt_config = train_config_.MutableExtension(
        gradient_boosted_trees::proto::gradient_boosted_trees_config);
    gbt_config->set_num_trees(2);
    gbt_config->mutable_decision_tree()
        ->set_internal_error_on_wrong_splitter_statistics(true);
  }
};

TEST_F(GradientBoostedTreesOnSurvivalAnalysisWithLeftTruncation, Base) {
  TrainAndEvaluateModel();
  auto* gbt_model = dynamic_cast<GradientBoostedTreesModel*>(model_.get());
  // TODO: Test the test loss instead of the validation loss.
  CHECK_NEAR(gbt_model->validation_loss(), 0.354653, 0.001);
  // TODO: Test model structure.
}

CustomMetric CreateStaticMetric() {
  CustomMetric metric;
  metric.name = "static_metric";
  metric.evaluation_function =
      [](absl::Span<const int32_t> labels, absl::Span<const float> predictions,
         absl::Span<const float> weights) { return 42.0f; };
  return metric;
}

CustomMetric CreateF1ScoreMetric() {
  CustomMetric metric;
  metric.name = "f1_score";
  metric.evaluation_function = [](absl::Span<const int32_t> labels,
                                  absl::Span<const float> predictions,
                                  absl::Span<const float> weights) {
    double tp = 0, fp = 0, fn = 0;
    for (size_t i = 0; i < predictions.size(); ++i) {
      bool pred_pos = predictions[i] > 0.0f;
      bool label_pos = labels[i] == 2;
      if (pred_pos && label_pos)
        tp += 1.0;
      else if (pred_pos && !label_pos)
        fp += 1.0;
      else if (!pred_pos && label_pos)
        fn += 1.0;
    }
    if (tp + fp == 0 || tp + fn == 0) return 0.0f;
    double precision = tp / (tp + fp);
    double recall = tp / (tp + fn);
    if (precision + recall == 0) return 0.0f;
    return static_cast<float>(2.0 * precision * recall / (precision + recall));
  };
  return metric;
}

CustomMetric CreateMseMetric() {
  CustomMetric metric;
  metric.name = "mse-custom";
  metric.evaluation_function = [](absl::Span<const float> labels,
                                  absl::Span<const float> predictions,
                                  absl::Span<const float> weights) {
    double sum_err = 0;
    for (size_t i = 0; i < predictions.size(); ++i) {
      double err = predictions[i] - labels[i];
      sum_err += err * err;
    }
    return predictions.empty()
               ? 0.0f
               : static_cast<float>(sum_err / predictions.size());
  };
  return metric;
}

TEST_F(GradientBoostedTreesOnAdult, CustomMetricsF1Score) {
  train_config_.set_task(model::proto::Task::CLASSIFICATION);
  train_config_.set_label("income");
  dataset_filename_ = "adult.csv";
  pass_validation_dataset_ = false;

  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(20);
  gbt_config->set_validation_set_ratio(0.0f);

  PrepareDataset();
  CHECK_OK(model::GetLearner(train_config_, &learner_, deployment_config_));

  auto* gbt_learner =
      dynamic_cast<model::gradient_boosted_trees::GradientBoostedTreesLearner*>(
          learner_.get());

  gbt_learner->SetCustomMetrics({CreateF1ScoreMetric()});

  ASSERT_OK_AND_ASSIGN(model_, gbt_learner->TrainWithStatus(train_dataset_));

  auto* gbt_model = dynamic_cast<GradientBoostedTreesModel*>(model_.get());

  EXPECT_THAT(gbt_model->training_logs().secondary_metric_names(),
              ::testing::Contains("f1_score"));

  std::vector<model::proto::Prediction> predictions;
  utils::RandomEngine rnd(1234);
  gbt_model->Evaluate(train_dataset_, eval_options_, &rnd, &predictions);

  double tp = 0, fp = 0, fn = 0;
  for (const auto& p : predictions) {
    bool pred_pos = p.classification().value() == 2;
    bool label_pos = p.classification().ground_truth() == 2;
    if (pred_pos && label_pos)
      tp += 1.0;
    else if (pred_pos && !label_pos)
      fp += 1.0;
    else if (!pred_pos && label_pos)
      fn += 1.0;
  }
  double precision = tp / (tp + fp);
  double recall = tp / (tp + fn);
  float expected_f1 =
      static_cast<float>(2.0 * precision * recall / (precision + recall));

  const auto& last_entry = *gbt_model->training_logs().entries().rbegin();
  EXPECT_NEAR(last_entry.training_secondary_metrics(1), expected_f1, 1e-4f);
}

TEST_F(GradientBoostedTreesOnIris, CustomMetricsMultiClass) {
  train_config_.set_task(model::proto::Task::CLASSIFICATION);
  train_config_.set_label("class");
  dataset_filename_ = "iris.csv";
  pass_validation_dataset_ = false;

  PrepareDataset();
  CHECK_OK(model::GetLearner(train_config_, &learner_, deployment_config_));

  auto* gbt_learner =
      dynamic_cast<model::gradient_boosted_trees::GradientBoostedTreesLearner*>(
          learner_.get());

  gbt_learner->SetCustomMetrics({CreateStaticMetric()});

  ASSERT_OK_AND_ASSIGN(model_, gbt_learner->TrainWithStatus(train_dataset_));

  auto* gbt_model = dynamic_cast<GradientBoostedTreesModel*>(model_.get());

  EXPECT_THAT(gbt_model->training_logs().secondary_metric_names(),
              ::testing::Contains("static_metric"));

  const auto& last_entry = *gbt_model->training_logs().entries().rbegin();
  // By design, the custom metric is appended to the list of secondary metrics.
  // As this is a multi-class classification, it uses by default the
  // MULTINOMIAL_LOG_LIKELIHOOD loss, which has accuracy as secondary metric.
  // Thus, the metric at index 1 is the custom metric.
  EXPECT_EQ(last_entry.training_secondary_metrics(1), 42.0f);
}

TEST_F(GradientBoostedTreesOnAbalone, CustomMetricsMSE) {
  train_config_.set_task(model::proto::Task::REGRESSION);
  train_config_.set_label("Rings");
  dataset_filename_ = "abalone.csv";
  pass_validation_dataset_ = false;

  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_validation_set_ratio(0.0f);

  PrepareDataset();
  CHECK_OK(model::GetLearner(train_config_, &learner_, deployment_config_));

  auto* gbt_learner =
      dynamic_cast<model::gradient_boosted_trees::GradientBoostedTreesLearner*>(
          learner_.get());

  gbt_learner->SetCustomMetrics({CreateMseMetric()});

  ASSERT_OK_AND_ASSIGN(model_, gbt_learner->TrainWithStatus(train_dataset_));

  auto* gbt_model = dynamic_cast<GradientBoostedTreesModel*>(model_.get());
  ASSERT_NE(gbt_model, nullptr);

  EXPECT_THAT(gbt_model->training_logs().secondary_metric_names(),
              ::testing::Contains("mse-custom"));

  std::vector<model::proto::Prediction> predictions;
  utils::RandomEngine rnd(1234);
  gbt_model->Evaluate(train_dataset_, eval_options_, &rnd, &predictions);

  double sum_err = 0;
  for (const auto& p : predictions) {
    double err = p.regression().value() - p.regression().ground_truth();
    sum_err += err * err;
  }
  float expected_mse = static_cast<float>(sum_err / predictions.size());

  const auto& last_entry = *gbt_model->training_logs().entries().rbegin();
  EXPECT_NEAR(last_entry.training_secondary_metrics(1), expected_mse, 1e-4f);
}

TEST_F(GradientBoostedTreesOnAdult, CustomMetricsTrainAndValidation) {
  train_config_.set_task(model::proto::Task::CLASSIFICATION);
  train_config_.set_label("income");
  dataset_filename_ = "adult.csv";
  pass_validation_dataset_ = false;

  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_validation_set_ratio(0.2f);

  PrepareDataset();
  CHECK_OK(model::GetLearner(train_config_, &learner_, deployment_config_));

  auto* gbt_learner =
      dynamic_cast<model::gradient_boosted_trees::GradientBoostedTreesLearner*>(
          learner_.get());

  gbt_learner->SetCustomMetrics({CreateStaticMetric()});

  ASSERT_OK_AND_ASSIGN(model_, gbt_learner->TrainWithStatus(train_dataset_));

  auto* gbt_model = dynamic_cast<GradientBoostedTreesModel*>(model_.get());
  ASSERT_NE(gbt_model, nullptr);

  EXPECT_THAT(gbt_model->training_logs().secondary_metric_names(),
              ::testing::Contains("static_metric"));

  const auto& last_entry = *gbt_model->training_logs().entries().rbegin();
  // By design, the custom metric is appended to the list of secondary metrics.
  // As this is a binary classification, it uses by default the
  // BINOMIAL_LOG_LIKELIHOOD loss, which has accuracy as secondary metric. Thus,
  // the metric at index 1 is the custom metric.
  EXPECT_EQ(last_entry.training_secondary_metrics(1), 42.0f);
  EXPECT_EQ(last_entry.validation_secondary_metrics(1), 42.0f);

  const auto self_evaluation = gbt_model->ValidationEvaluation();
  EXPECT_THAT(
      self_evaluation.user_metrics(),
      ::testing::UnorderedElementsAre(::testing::Pair("static_metric", 42.0)));
  EXPECT_TRUE(self_evaluation.classification().has_confusion());
}

TEST_F(GradientBoostedTreesOnAdult,
       FailsOnCustomMetricMissingEvalIntForClassification) {
  train_config_.set_task(model::proto::Task::CLASSIFICATION);
  train_config_.set_label("income");
  dataset_filename_ = "adult.csv";
  pass_validation_dataset_ = false;

  PrepareDataset();
  CHECK_OK(model::GetLearner(train_config_, &learner_, deployment_config_));

  auto* gbt_learner =
      dynamic_cast<model::gradient_boosted_trees::GradientBoostedTreesLearner*>(
          learner_.get());

  gbt_learner->SetCustomMetrics({CreateMseMetric()});

  EXPECT_THAT(
      gbt_learner->TrainWithStatus(train_dataset_).status(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               "Custom metric type not compatible with task=CLASSIFICATION."));
}

TEST_F(GradientBoostedTreesOnAbalone,
       FailsOnCustomMetricMissingEvalFloatForRegression) {
  train_config_.set_task(model::proto::Task::REGRESSION);
  train_config_.set_label("Rings");
  dataset_filename_ = "abalone.csv";
  pass_validation_dataset_ = false;

  PrepareDataset();
  CHECK_OK(model::GetLearner(train_config_, &learner_, deployment_config_));

  auto* gbt_learner =
      dynamic_cast<model::gradient_boosted_trees::GradientBoostedTreesLearner*>(
          learner_.get());

  gbt_learner->SetCustomMetrics({CreateF1ScoreMetric()});

  EXPECT_THAT(
      gbt_learner->TrainWithStatus(train_dataset_).status(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               "Custom metric type not compatible with task=REGRESSION."));
}

TEST_F(GradientBoostedTreesOnSyntheticRanking,
       FailsOnCustomMetricForTasksOtherThanClassificationAndRegression) {
  pass_validation_dataset_ = false;

  PrepareDataset();
  CHECK_OK(model::GetLearner(train_config_, &learner_, deployment_config_));

  auto* gbt_learner =
      dynamic_cast<model::gradient_boosted_trees::GradientBoostedTreesLearner*>(
          learner_.get());

  gbt_learner->SetCustomMetrics({CreateF1ScoreMetric()});

  EXPECT_THAT(
      gbt_learner->TrainWithStatus(train_dataset_).status(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               "Custom metric are not supported for any task other than "
               "CLASSIFICATION or REGRESSION."));
}

TEST_F(GradientBoostedTreesOnAdult,
       EarlyStoppingCustomMetricValidationLossIncrease) {
  train_config_.set_task(model::proto::Task::CLASSIFICATION);
  train_config_.set_label("income");
  dataset_filename_ = "adult.csv";
  pass_validation_dataset_ = false;

  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(20);
  gbt_config->set_validation_set_ratio(0.2f);
  gbt_config->set_early_stopping(
      proto::GradientBoostedTreesTrainingConfig::VALIDATION_LOSS_INCREASE);
  gbt_config->set_early_stopping_initial_iteration(3);
  gbt_config->set_early_stopping_num_trees_look_ahead(2);

  PrepareDataset();

  // Select the second custom metric (*matched_custom_idx == 1) while primary
  // validation loss and f1_score continue to change on adult.csv.
  ASSERT_OK(model::GetLearner(train_config_, &learner_, deployment_config_));
  auto* gbt_learner =
      dynamic_cast<GradientBoostedTreesLearner*>(learner_.get());
  ASSERT_NE(gbt_learner, nullptr);
  gbt_learner->SetCustomMetrics({CreateF1ScoreMetric(), CreateStaticMetric()},
                                "static_metric");
  ASSERT_OK_AND_ASSIGN(const std::unique_ptr<AbstractModel> static_model,
                       gbt_learner->TrainWithStatus(train_dataset_));
  const auto* static_gbt_model =
      dynamic_cast<const GradientBoostedTreesModel*>(static_model.get());
  ASSERT_NE(static_gbt_model, nullptr);
  EXPECT_EQ(static_gbt_model->NumTrees(),
            4 * static_gbt_model->num_trees_per_iter());
  EXPECT_EQ(static_gbt_model->early_stopping_triggered(), true);

  // Minimizing an improving metric (f1_score) stops right after look-ahead,
  // whereas maximizing it continues training.
  ASSERT_OK(model::GetLearner(train_config_, &learner_, deployment_config_));
  gbt_learner = dynamic_cast<GradientBoostedTreesLearner*>(learner_.get());
  CustomMetric f1_min = CreateF1ScoreMetric();
  f1_min.higher_is_better = false;
  gbt_learner->SetCustomMetrics({f1_min}, "f1_score");
  ASSERT_OK_AND_ASSIGN(const std::unique_ptr<AbstractModel> min_model,
                       gbt_learner->TrainWithStatus(train_dataset_));
  const auto* min_gbt_model =
      dynamic_cast<const GradientBoostedTreesModel*>(min_model.get());
  ASSERT_NE(min_gbt_model, nullptr);

  ASSERT_OK(model::GetLearner(train_config_, &learner_, deployment_config_));
  gbt_learner = dynamic_cast<GradientBoostedTreesLearner*>(learner_.get());
  CustomMetric f1_max = CreateF1ScoreMetric();
  f1_max.higher_is_better = true;
  gbt_learner->SetCustomMetrics({f1_max}, "f1_score");
  ASSERT_OK_AND_ASSIGN(const std::unique_ptr<AbstractModel> max_model,
                       gbt_learner->TrainWithStatus(train_dataset_));
  const auto* max_gbt_model =
      dynamic_cast<const GradientBoostedTreesModel*>(max_model.get());
  ASSERT_NE(max_gbt_model, nullptr);

  EXPECT_GT(max_gbt_model->NumTrees(), min_gbt_model->NumTrees());
}

TEST_F(GradientBoostedTreesOnIris,
       EarlyStoppingCustomMetricMinValidationLossOnFullModel) {
  train_config_.set_task(model::proto::Task::CLASSIFICATION);
  train_config_.set_label("class");
  dataset_filename_ = "iris.csv";
  pass_validation_dataset_ = false;

  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(10);
  gbt_config->set_validation_set_ratio(0.2f);
  gbt_config->set_early_stopping(proto::GradientBoostedTreesTrainingConfig::
                                     MIN_VALIDATION_LOSS_ON_FULL_MODEL);
  gbt_config->set_early_stopping_initial_iteration(2);
  gbt_config->set_early_stopping_num_trees_look_ahead(2);

  PrepareDataset();
  ASSERT_OK(model::GetLearner(train_config_, &learner_, deployment_config_));
  auto* gbt_learner =
      dynamic_cast<GradientBoostedTreesLearner*>(learner_.get());
  ASSERT_NE(gbt_learner, nullptr);
  gbt_learner->SetCustomMetrics({CreateStaticMetric()}, "static_metric");

  ASSERT_OK_AND_ASSIGN(model_, gbt_learner->TrainWithStatus(train_dataset_));
  const auto* gbt_model =
      dynamic_cast<const GradientBoostedTreesModel*>(model_.get());
  ASSERT_NE(gbt_model, nullptr);
  EXPECT_EQ(gbt_model->NumTrees(), 3 * gbt_model->num_trees_per_iter());
  EXPECT_EQ(gbt_model->early_stopping_triggered(), true);
}

TEST_F(GradientBoostedTreesOnAdult,
       FailsOnInvalidEarlyStoppingCustomMetricConfiguration) {
  ASSERT_OK_AND_ASSIGN(const dataset::VerticalDataset dataset,
                       CreateToyDataset());
  model::proto::DeploymentConfig deployment_config;
  model::proto::TrainingConfig train_config;
  train_config.set_learner(GradientBoostedTreesLearner::kRegisteredName);
  train_config.set_task(model::proto::Task::CLASSIFICATION);
  train_config.set_label("b");
  train_config.add_features("a");
  auto* gbt_config = train_config.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(5);
  gbt_config->set_validation_set_ratio(0.3f);

  // Unregistered metric name.
  std::unique_ptr<model::AbstractLearner> learner;
  ASSERT_OK(model::GetLearner(train_config, &learner, deployment_config));
  dynamic_cast<GradientBoostedTreesLearner*>(learner.get())
      ->SetCustomMetrics({CreateStaticMetric()}, "unknown_metric");
  EXPECT_THAT(learner->TrainWithStatus(dataset).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "does not match any registered custom metric"));

  // Ambiguous duplicate metric name matching early_stopping_custom_metric.
  ASSERT_OK(model::GetLearner(train_config, &learner, deployment_config));
  dynamic_cast<GradientBoostedTreesLearner*>(learner.get())
      ->SetCustomMetrics({CreateStaticMetric(), CreateStaticMetric()},
                         "static_metric");
  EXPECT_THAT(learner->TrainWithStatus(dataset).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "Multiple custom metrics registered with name "
                       "\"static_metric\"."));

  // Early stopping disabled while early_stopping_custom_metric is set.
  gbt_config->set_early_stopping(
      proto::GradientBoostedTreesTrainingConfig::NONE);
  ASSERT_OK(model::GetLearner(train_config, &learner, deployment_config));
  dynamic_cast<GradientBoostedTreesLearner*>(learner.get())
      ->SetCustomMetrics({CreateStaticMetric()}, "static_metric");
  EXPECT_THAT(learner->TrainWithStatus(dataset).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "\"early_stopping_custom_metric\" is set to "
                       "\"static_metric\", but early stopping is disabled"));
}

TEST_F(GradientBoostedTreesOnAdult, FailsOnCustomMetricWithResumeTraining) {
  ASSERT_OK_AND_ASSIGN(const dataset::VerticalDataset dataset,
                       CreateToyDataset());
  model::proto::DeploymentConfig deployment_config;
  deployment_config.set_try_resume_training(true);
  deployment_config.set_cache_path(
      file::JoinPath(test::TmpDirectory(), "cache_custom_metric_resume"));
  model::proto::TrainingConfig train_config;
  train_config.set_learner(GradientBoostedTreesLearner::kRegisteredName);
  train_config.set_task(model::proto::Task::CLASSIFICATION);
  train_config.set_label("b");
  train_config.add_features("a");

  std::unique_ptr<model::AbstractLearner> learner;
  ASSERT_OK(model::GetLearner(train_config, &learner, deployment_config));
  dynamic_cast<GradientBoostedTreesLearner*>(learner.get())
      ->SetCustomMetrics({CreateStaticMetric()});
  EXPECT_THAT(learner->TrainWithStatus(dataset).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "Custom metrics are not supported with "
                       "\"try_resume_training=True\""));
}

// Builds a regression dataset with two branches separated by feature "branch":
// - Branch A (branch=0): `num_a` examples with weight `weight_a`, half at
//   `mean_a + delta_a` (x_a=1) and half at `mean_a - delta_a` (x_a=0).
//   Total SSE reduction of splitting Branch A on `x_a` is
//   `num_a * weight_a * delta_a^2`.
// - Branch B (branch=1): `num_b` examples with weight `weight_b`, half at
//   `mean_b + delta_b` (x_b=1) and half at `mean_b - delta_b` (x_b=0).
//   Total SSE reduction of splitting Branch B on `x_b` is
//   `num_b * weight_b * delta_b^2`.
absl::StatusOr<dataset::VerticalDataset> CreateTwoBranchRegressionDataset(
    int num_a, float weight_a, float mean_a, float delta_a, int num_b,
    float weight_b, float mean_b, float delta_b) {
  dataset::VerticalDataset dataset;
  *dataset.mutable_data_spec() = PARSE_TEST_PROTO(R"pb(
    columns { type: NUMERICAL name: "branch" }
    columns { type: NUMERICAL name: "x_a" }
    columns { type: NUMERICAL name: "x_b" }
    columns { type: NUMERICAL name: "y" }
    columns { type: NUMERICAL name: "w" }
  )pb");
  RETURN_IF_ERROR(dataset.CreateColumnsFromDataspec());
  for (int i = 0; i < num_a; ++i) {
    const bool high = (i % 2 == 1);
    RETURN_IF_ERROR(dataset.AppendExampleWithStatus(
        {{"branch", "0"},
         {"x_a", high ? "1" : "0"},
         {"x_b", "0"},
         {"y", absl::StrCat(high ? mean_a + delta_a : mean_a - delta_a)},
         {"w", absl::StrCat(weight_a)}}));
  }
  for (int i = 0; i < num_b; ++i) {
    const bool high = (i % 2 == 1);
    RETURN_IF_ERROR(dataset.AppendExampleWithStatus(
        {{"branch", "1"},
         {"x_a", "0"},
         {"x_b", high ? "1" : "0"},
         {"y", absl::StrCat(high ? mean_b + delta_b : mean_b - delta_b)},
         {"w", absl::StrCat(weight_b)}}));
  }
  return dataset;
}

TEST(GradientBoostedTrees, BestFirstGlobalHessianSplitPriorityUnweighted) {
  // Branch A: 10 examples, delta=10 -> total SSE gain = 1000.
  // Branch B: 1000 examples, delta=0.2 -> total SSE gain = 40 (25x smaller).
  // Without per-weight Hessian normalization, BFG priority would be
  // 1000*10=10000 for A vs 40*1000=40000 for B, wrongly splitting B first.
  ASSERT_OK_AND_ASSIGN(
      const dataset::VerticalDataset dataset,
      CreateTwoBranchRegressionDataset(/*num_a=*/10, /*weight_a=*/1.f,
                                       /*mean_a=*/100.f, /*delta_a=*/10.f,
                                       /*num_b=*/1000, /*weight_b=*/1.f,
                                       /*mean_b=*/0.f, /*delta_b=*/0.2f));

  const auto train_one_tree = [&](bool use_hessian_gain)
      -> absl::StatusOr<std::unique_ptr<GradientBoostedTreesModel>> {
    model::proto::TrainingConfig train_config;
    train_config.set_learner(GradientBoostedTreesLearner::kRegisteredName);
    train_config.set_task(model::proto::Task::REGRESSION);
    train_config.set_label("y");
    train_config.add_features("branch");
    train_config.add_features("x_a");
    train_config.add_features("x_b");
    auto* gbt_config = train_config.MutableExtension(
        gradient_boosted_trees::proto::gradient_boosted_trees_config);
    gbt_config->set_loss(proto::Loss::SQUARED_ERROR);
    gbt_config->set_num_trees(1);
    gbt_config->set_validation_set_ratio(0.f);
    gbt_config->set_early_stopping(
        proto::GradientBoostedTreesTrainingConfig::NONE);
    gbt_config->set_use_hessian_gain(use_hessian_gain);
    gbt_config->set_l1_regularization(0.f);
    gbt_config->set_l2_regularization(0.f);
    auto* dt = gbt_config->mutable_decision_tree();
    dt->set_min_examples(2);
    dt->set_max_depth(-1);
    dt->mutable_growing_strategy_best_first_global()->set_max_num_nodes(3);
    dt->mutable_internal()->set_hessian_split_score_subtract_parent(true);

    std::unique_ptr<model::AbstractLearner> learner;
    RETURN_IF_ERROR(model::GetLearner(train_config, &learner));
    ASSIGN_OR_RETURN(std::unique_ptr<AbstractModel> model,
                     learner->TrainWithStatus(dataset));
    auto* gbt_model = dynamic_cast<GradientBoostedTreesModel*>(model.get());
    STATUS_CHECK(gbt_model != nullptr);
    model.release();
    return std::unique_ptr<GradientBoostedTreesModel>(gbt_model);
  };

  ASSERT_OK_AND_ASSIGN(auto hessian_model,
                       train_one_tree(/*use_hessian_gain=*/true));
  ASSERT_OK_AND_ASSIGN(auto variance_model,
                       train_one_tree(/*use_hessian_gain=*/false));
  ASSERT_EQ(hessian_model->NumTrees(), 1);
  ASSERT_EQ(variance_model->NumTrees(), 1);

  const int branch_idx =
      dataset::GetColumnIdxFromName("branch", dataset.data_spec());
  const int x_a_idx = dataset::GetColumnIdxFromName("x_a", dataset.data_spec());

  const auto& h_root = hessian_model->decision_trees()[0]->root();
  const auto& v_root = variance_model->decision_trees()[0]->root();
  EXPECT_EQ(h_root.node().condition().attribute(), branch_idx);
  EXPECT_EQ(v_root.node().condition().attribute(), branch_idx);
  // Branch A is the negative child (branch < 0.5) and must be split second.
  ASSERT_FALSE(h_root.neg_child()->IsLeaf());
  EXPECT_TRUE(h_root.pos_child()->IsLeaf());
  EXPECT_EQ(h_root.neg_child()->node().condition().attribute(), x_a_idx);
  ASSERT_FALSE(v_root.neg_child()->IsLeaf());
  EXPECT_TRUE(v_root.pos_child()->IsLeaf());
  EXPECT_EQ(v_root.neg_child()->node().condition().attribute(), x_a_idx);
  EXPECT_NEAR(h_root.neg_child()->node().condition().split_score(),
              v_root.neg_child()->node().condition().split_score(), 1e-3);
}

TEST(GradientBoostedTrees, BestFirstGlobalWeightedSplitPriority) {
  // Branch A: 10 examples * weight 100 = W 1000, delta=1 -> total gain = 1000.
  // Branch B: 200 examples * weight 0.5 = W 100, delta=1 -> total gain = 100.
  // Using unweighted example count in BFG would pick B for both variance and
  // Hessian gain; using weighted count picks A for both.
  ASSERT_OK_AND_ASSIGN(
      const dataset::VerticalDataset dataset,
      CreateTwoBranchRegressionDataset(/*num_a=*/10, /*weight_a=*/100.f,
                                       /*mean_a=*/100.f, /*delta_a=*/1.f,
                                       /*num_b=*/200, /*weight_b=*/0.5f,
                                       /*mean_b=*/0.f, /*delta_b=*/1.f));

  const int x_a_idx = dataset::GetColumnIdxFromName("x_a", dataset.data_spec());
  for (const bool use_hessian_gain : {false, true}) {
    model::proto::TrainingConfig train_config;
    train_config.set_learner(GradientBoostedTreesLearner::kRegisteredName);
    train_config.set_task(model::proto::Task::REGRESSION);
    train_config.set_label("y");
    train_config.mutable_weight_definition()->set_attribute("w");
    train_config.mutable_weight_definition()->mutable_numerical();
    train_config.add_features("branch");
    train_config.add_features("x_a");
    train_config.add_features("x_b");
    auto* gbt_config = train_config.MutableExtension(
        gradient_boosted_trees::proto::gradient_boosted_trees_config);
    gbt_config->set_loss(proto::Loss::SQUARED_ERROR);
    gbt_config->set_num_trees(1);
    gbt_config->set_validation_set_ratio(0.f);
    gbt_config->set_early_stopping(
        proto::GradientBoostedTreesTrainingConfig::NONE);
    gbt_config->set_use_hessian_gain(use_hessian_gain);
    gbt_config->set_l1_regularization(0.f);
    gbt_config->set_l2_regularization(0.f);
    auto* dt = gbt_config->mutable_decision_tree();
    dt->set_min_examples(2);
    dt->set_max_depth(-1);
    dt->mutable_growing_strategy_best_first_global()->set_max_num_nodes(3);
    dt->mutable_internal()->set_hessian_split_score_subtract_parent(true);

    std::unique_ptr<model::AbstractLearner> learner;
    ASSERT_OK(model::GetLearner(train_config, &learner));
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<AbstractModel> model,
                         learner->TrainWithStatus(dataset));
    const auto* gbt_model =
        dynamic_cast<const GradientBoostedTreesModel*>(model.get());
    ASSERT_NE(gbt_model, nullptr);
    ASSERT_EQ(gbt_model->NumTrees(), 1);
    const auto& root = gbt_model->decision_trees()[0]->root();
    ASSERT_FALSE(root.neg_child()->IsLeaf())
        << "use_hessian_gain=" << use_hessian_gain;
    EXPECT_TRUE(root.pos_child()->IsLeaf())
        << "use_hessian_gain=" << use_hessian_gain;
    EXPECT_EQ(root.neg_child()->node().condition().attribute(), x_a_idx)
        << "use_hessian_gain=" << use_hessian_gain;
  }
}

TEST(GradientBoostedTrees, SumScoreVariableImportanceHessianMatchesVariance) {
  // Branch A (10 rows): x_a SSE gain = 1000.
  // Branch B (1000 rows): x_b SSE gain = 40.
  // SUM_SCORE must rank x_a (~1000) above x_b (~40) for both LOCAL and
  // BEST_FIRST_GLOBAL and match variance-based GBT on MSE with subtract_parent.
  ASSERT_OK_AND_ASSIGN(
      const dataset::VerticalDataset dataset,
      CreateTwoBranchRegressionDataset(/*num_a=*/10, /*weight_a=*/1.f,
                                       /*mean_a=*/100.f, /*delta_a=*/10.f,
                                       /*num_b=*/1000, /*weight_b=*/1.f,
                                       /*mean_b=*/0.f, /*delta_b=*/0.2f));

  const auto get_sum_scores = [&](bool use_hessian_gain, bool best_first_global)
      -> absl::StatusOr<std::vector<model::proto::VariableImportance>> {
    model::proto::TrainingConfig train_config;
    train_config.set_learner(GradientBoostedTreesLearner::kRegisteredName);
    train_config.set_task(model::proto::Task::REGRESSION);
    train_config.set_label("y");
    train_config.add_features("branch");
    train_config.add_features("x_a");
    train_config.add_features("x_b");
    auto* gbt_config = train_config.MutableExtension(
        gradient_boosted_trees::proto::gradient_boosted_trees_config);
    gbt_config->set_loss(proto::Loss::SQUARED_ERROR);
    gbt_config->set_num_trees(1);
    gbt_config->set_validation_set_ratio(0.f);
    gbt_config->set_early_stopping(
        proto::GradientBoostedTreesTrainingConfig::NONE);
    gbt_config->set_use_hessian_gain(use_hessian_gain);
    gbt_config->set_l1_regularization(0.f);
    gbt_config->set_l2_regularization(0.f);
    auto* dt = gbt_config->mutable_decision_tree();
    dt->set_min_examples(2);
    dt->set_max_depth(3);
    if (best_first_global) {
      dt->mutable_growing_strategy_best_first_global()->set_max_num_nodes(16);
    }
    dt->mutable_internal()->set_hessian_split_score_subtract_parent(true);

    std::unique_ptr<model::AbstractLearner> learner;
    RETURN_IF_ERROR(model::GetLearner(train_config, &learner));
    ASSIGN_OR_RETURN(std::unique_ptr<AbstractModel> model,
                     learner->TrainWithStatus(dataset));
    return model->GetVariableImportance(
        decision_tree::kVariableImportanceSumScore);
  };

  for (const bool best_first_global : {false, true}) {
    ASSERT_OK_AND_ASSIGN(
        const auto hessian_vi,
        get_sum_scores(/*use_hessian_gain=*/true, best_first_global));
    ASSERT_OK_AND_ASSIGN(
        const auto variance_vi,
        get_sum_scores(/*use_hessian_gain=*/false, best_first_global));
    ASSERT_OK_AND_ASSIGN(
        const double hessian_xa,
        utils::GetVariableImportanceScore("x_a", dataset.data_spec(),
                                          hessian_vi));
    ASSERT_OK_AND_ASSIGN(
        const double hessian_xb,
        utils::GetVariableImportanceScore("x_b", dataset.data_spec(),
                                          hessian_vi));
    ASSERT_OK_AND_ASSIGN(
        const double variance_xa,
        utils::GetVariableImportanceScore("x_a", dataset.data_spec(),
                                          variance_vi));
    ASSERT_OK_AND_ASSIGN(
        const double variance_xb,
        utils::GetVariableImportanceScore("x_b", dataset.data_spec(),
                                          variance_vi));
    EXPECT_NEAR(hessian_xa, 1000.0, 1.0)
        << "best_first_global=" << best_first_global;
    EXPECT_NEAR(hessian_xb, 40.0, 0.5)
        << "best_first_global=" << best_first_global;
    EXPECT_NEAR(hessian_xa, variance_xa, 1e-2)
        << "best_first_global=" << best_first_global;
    EXPECT_NEAR(hessian_xb, variance_xb, 1e-2)
        << "best_first_global=" << best_first_global;
  }
}

TEST(GradientBoostedTrees,
     DiscretizedNumericalWithSparseObliqueFloatRoundingMean) {
  // Build a dataset where x_disc is DISCRETIZED_NUMERICAL around 2^25
  // (float32 ULP = 4) with double mean 33554434.333333336, which rounds UP to
  // float32 33554436.0f. AddBucket inserts 33554436.0f verbatim as a bin
  // boundary, so a split at that boundary sets na_value=true from float(mean)
  // while double(mean) < 33554436.0.
  const std::vector<std::pair<float, int>> x_disc_counts = {
      {33554428.f, 40},
      {33554432.f, 60},
      {33554436.f, 100},
      {33554440.f, 40},
  };
  std::string csv_content = "x_disc,x_num1,x_num2,label\n";
  for (const auto& [val, count] : x_disc_counts) {
    for (int i = 0; i < count; ++i) {
      const float u1 =
          static_cast<float>((i * 7 + 3) % count) / count * 2.f - 1.f;
      const float u2 =
          static_cast<float>((i * 13 + 5) % count) / count * 2.f - 1.f;
      const absl::string_view label = (val >= 33554436.f)
                                          ? ((u1 + u2 >= -0.8f) ? "POS" : "NEG")
                                          : ((u1 + u2 >= 0.8f) ? "POS" : "NEG");
      absl::StrAppend(&csv_content, static_cast<int64_t>(val), ",", u1, ",", u2,
                      ",", label, "\n");
    }
  }
  const std::string csv_path =
      file::JoinPath(test::TmpDirectory(), "discretized_oblique_rounding.csv");
  ASSERT_OK(file::SetContent(csv_path, csv_content));

  const dataset::proto::DataSpecificationGuide guide = PARSE_TEST_PROTO(R"pb(
    column_guides {
      column_name_pattern: "^x_disc$"
      type: DISCRETIZED_NUMERICAL
    }
    column_guides { column_name_pattern: "^x_num[12]$" type: NUMERICAL }
    column_guides { column_name_pattern: "^label$" type: CATEGORICAL }
  )pb");
  dataset::proto::DataSpecification data_spec;
  ASSERT_OK(dataset::CreateDataSpecWithStatus(absl::StrCat("csv:", csv_path),
                                              false, guide, &data_spec));

  dataset::VerticalDataset train_dataset;
  ASSERT_OK(dataset::LoadVerticalDataset(absl::StrCat("csv:", csv_path),
                                         data_spec, &train_dataset));

  model::proto::TrainingConfig train_config;
  train_config.set_learner(GradientBoostedTreesLearner::kRegisteredName);
  train_config.set_task(model::proto::Task::CLASSIFICATION);
  train_config.set_label("label");
  auto* gbt_config = train_config.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(5);
  gbt_config->set_shrinkage(0.5f);
  gbt_config->set_validation_set_ratio(0.0f);
  gbt_config->set_early_stopping(
      proto::GradientBoostedTreesTrainingConfig::NONE);
  gbt_config->mutable_decision_tree()->set_max_depth(3);
  gbt_config->mutable_decision_tree()->set_min_examples(5);
  auto* oblique =
      gbt_config->mutable_decision_tree()->mutable_sparse_oblique_split();
  oblique->set_include_axis_aligned_splits(true);
  oblique->set_num_projections_exponent(2.0f);

  std::unique_ptr<model::AbstractLearner> learner;
  ASSERT_OK(model::GetLearner(train_config, &learner));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<model::AbstractModel> model,
                       learner->TrainWithStatus(train_dataset));
  const auto* gbt_model =
      dynamic_cast<const GradientBoostedTreesModel*>(model.get());
  ASSERT_NE(gbt_model, nullptr);

  // Confirm the model has oblique splits and still passes GlobalImputation.
  EXPECT_FALSE(gbt_model->CheckStructure(
      decision_tree::CheckStructureOptions::NoObliqueConditions()));
  EXPECT_TRUE(gbt_model->CheckStructure(
      decision_tree::CheckStructureOptions::GlobalImputation()));

  // BuildFastEngine() must succeed and match slow-engine predictions,
  // including on examples with a missing x_disc value.
  ASSERT_OK_AND_ASSIGN(auto engine, model->BuildFastEngine());

  dataset::VerticalDataset eval_dataset;
  eval_dataset.set_data_spec(data_spec);
  ASSERT_OK(eval_dataset.CreateColumnsFromDataspec());
  ASSERT_OK(eval_dataset.AppendExampleWithStatus(
      {{"x_disc", ""}, {"x_num1", "0"}, {"x_num2", "0"}, {"label", "POS"}}));
  ASSERT_OK(eval_dataset.AppendExampleWithStatus({{"x_disc", "33554432"},
                                                  {"x_num1", "0"},
                                                  {"x_num2", "0"},
                                                  {"label", "NEG"}}));
  ASSERT_OK(eval_dataset.AppendExampleWithStatus({{"x_disc", "33554436"},
                                                  {"x_num1", "0"},
                                                  {"x_num2", "0"},
                                                  {"label", "POS"}}));
  utils::ExpectEqualPredictions(eval_dataset, *model, *engine);
}

}  // namespace
}  // namespace gradient_boosted_trees
}  // namespace model
}  // namespace yggdrasil_decision_forests

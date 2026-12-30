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

#include <stddef.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/memory/memory.h"
#include "absl/strings/str_cat.h"
#include "yggdrasil_decision_forests/dataset/data_spec.h"
#include "yggdrasil_decision_forests/dataset/data_spec.pb.h"
#include "yggdrasil_decision_forests/dataset/data_spec_inference.h"
#include "yggdrasil_decision_forests/dataset/example.pb.h"
#include "yggdrasil_decision_forests/dataset/types.h"
#include "yggdrasil_decision_forests/dataset/vertical_dataset.h"
#include "yggdrasil_decision_forests/dataset/vertical_dataset_io.h"
#include "yggdrasil_decision_forests/learner/abstract_learner.h"
#include "yggdrasil_decision_forests/learner/abstract_learner.pb.h"
#include "yggdrasil_decision_forests/learner/decision_tree/decision_tree.pb.h"
#include "yggdrasil_decision_forests/learner/decision_tree/generic_parameters.h"
#include "yggdrasil_decision_forests/learner/decision_tree/label.h"
#include "yggdrasil_decision_forests/learner/decision_tree/preprocessing.h"
#include "yggdrasil_decision_forests/learner/decision_tree/splitter_accumulator.h"
#include "yggdrasil_decision_forests/learner/decision_tree/training.h"
#include "yggdrasil_decision_forests/learner/decision_tree/uplift.h"
#include "yggdrasil_decision_forests/learner/decision_tree/utils.h"
#include "yggdrasil_decision_forests/model/abstract_model.pb.h"
#include "yggdrasil_decision_forests/model/decision_tree/decision_tree.pb.h"
#include "yggdrasil_decision_forests/utils/bitmap.h"
#include "yggdrasil_decision_forests/utils/distribution.h"
#include "yggdrasil_decision_forests/utils/distribution.pb.h"
#include "yggdrasil_decision_forests/utils/filesystem.h"
#include "yggdrasil_decision_forests/utils/hyper_parameters.h"
#include "yggdrasil_decision_forests/utils/logging.h"
#include "yggdrasil_decision_forests/utils/random.h"
#include "yggdrasil_decision_forests/utils/test.h"

#include "yggdrasil_decision_forests/model/decision_tree/decision_tree.h"

namespace yggdrasil_decision_forests {
namespace model {
namespace decision_tree {
namespace {

using test::EqualsProto;

// Margin of error for numerical tests.
constexpr float TEST_PRECISION = 0.000001f;

std::string DatasetDir() {
  return file::JoinPath(
      test::DataRootDirectory(),
      "yggdrasil_decision_forests/test_data/dataset");
}

struct FakeLabelStats : LabelStats {};

// A fake consumer that persistently fails to find a valid attribute.
SplitterWorkResponse FakeFindBestConditionConcurrentConsumerAlwaysInvalid(
    SplitterWorkRequest request) {
  return SplitterWorkResponse(request.manager_data,
                              SplitSearchResult::kInvalidAttribute, {});
}

// A fake consumer that sets the split score to 10 times the request index.
SplitterWorkResponse FakeFindBestConditionConcurrentConsumerMultiplicative(
    SplitterWorkRequest request) {
  SplitterWorkResponse response(request.manager_data,
                                SplitSearchResult::kBetterSplitFound,
                                std::make_unique<proto::NodeCondition>());
  response.condition->set_split_score(request.attribute_idx * 10.f);
  return response;
}

// A fake consumer that fails if the attribute_idx is even, and set the score to
// 10 times the attribute_idx otherwise.
SplitterWorkResponse FakeFindBestConditionConcurrentConsumerAlternate(
    SplitterWorkRequest request) {
  auto response = SplitterWorkResponse(
      request.manager_data, SplitSearchResult::kBetterSplitFound,
      std::make_unique<proto::NodeCondition>());
  if (request.attribute_idx % 2 == 0) {
    response.status = SplitSearchResult::kInvalidAttribute;
  }
  response.condition->set_split_score(request.attribute_idx * 10.f);
  return response;
}

TEST(DecisionTree, FakeTrain) {
  const std::string ds_typed_path =
      absl::StrCat("csv:", file::JoinPath(DatasetDir(), "adult.csv"));
  dataset::proto::DataSpecification data_spec;
  dataset::proto::DataSpecificationGuide guide;
  dataset::CreateDataSpec(ds_typed_path, false, guide, &data_spec);

  dataset::VerticalDataset train_dataset;
  CHECK_OK(LoadVerticalDataset(ds_typed_path, data_spec, &train_dataset));

  std::vector<UnsignedExampleIdx> selected_examples(train_dataset.nrow());
  std::iota(selected_examples.begin(), selected_examples.end(), 0);

  const std::vector<float> weights(train_dataset.nrow(), 1.f);

  model::proto::TrainingConfig config;
  config.set_task(model::proto::Task::CLASSIFICATION);
  config.set_label("income");
  config.add_features(".*");

  const model::proto::DeploymentConfig deployment;

  model::proto::TrainingConfigLinking config_link;
  CHECK_OK(
      AbstractLearner::LinkTrainingConfig(config, data_spec, &config_link));

  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.set_internal_error_on_wrong_splitter_statistics(true);
  dt_config.mutable_growing_strategy_local();

  utils::RandomEngine random;
  DecisionTree dt;
  CHECK_OK(Train(train_dataset, selected_examples, config, config_link,
                 dt_config, deployment, weights, &random, &dt, {}));
}

TEST(DecisionTree, FindBestNumericalSplitCartBase) {
  const std::vector<UnsignedExampleIdx> selected_examples = {0, 1, 2, 3, 4, 5};
  const std::vector<float> weights = {1.f, 1.f, 1.f, 1.f, 1.f, 1.f};
  const float na = std::numeric_limits<float>::quiet_NaN();
  std::vector<float> attributes = {2, 3, 0, 1, na, na};
  const std::vector<int32_t> labels = {1, 1, 0, 0, 1, 0};
  const int32_t num_label_classes = 2;
  const float na_replacement = 2;
  const UnsignedExampleIdx min_num_obs = 1;
  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.mutable_internal()->set_sorting_strategy(
      proto::DecisionTreeTrainingConfig::Internal::IN_NODE);
  utils::IntegerDistributionDouble label_distribution;
  label_distribution.SetNumClasses(num_label_classes);
  for (int example_idx = 0; example_idx < selected_examples.size();
       example_idx++) {
    label_distribution.Add(labels[example_idx], weights[example_idx]);
  }
  proto::NodeCondition best_condition;
  SplitterPerThreadCache cache;
  EXPECT_EQ(FindSplitLabelClassificationFeatureNumericalCart(
                selected_examples, weights, attributes, labels,
                num_label_classes, na_replacement, min_num_obs, dt_config,
                label_distribution, -1, {}, &best_condition, &cache)
                .value(),
            SplitSearchResult::kBetterSplitFound);

  EXPECT_EQ(best_condition.condition().higher_condition().threshold(), 1.5f);
  EXPECT_EQ(best_condition.num_training_examples_without_weight(), 6);
  EXPECT_EQ(best_condition.num_training_examples_with_weight(), 6);
  EXPECT_EQ(best_condition.num_pos_training_examples_without_weight(), 4);
  EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 4);
  EXPECT_EQ(best_condition.na_value(), true);

  EXPECT_EQ(FindSplitLabelClassificationFeatureNumericalCart(
                selected_examples, weights, attributes, labels,
                num_label_classes, na_replacement, min_num_obs, dt_config,
                label_distribution, -1, {}, &best_condition, &cache)
                .value(),
            SplitSearchResult::kNoBetterSplitFound);

  attributes = {1, 1, 1, 1, 1, 1};
  EXPECT_EQ(FindSplitLabelClassificationFeatureNumericalCart(
                selected_examples, weights, attributes, labels,
                num_label_classes, na_replacement, min_num_obs, dt_config,
                label_distribution, -1, {}, &best_condition, &cache)
                .value(),
            SplitSearchResult::kInvalidAttribute);
}

TEST(DecisionTree, FindSplitLabelClassificationFeatureNumericalHistogram) {
  const std::vector<UnsignedExampleIdx> selected_examples = {0, 1, 2};
  const std::vector<float> weights = {1.f, 1.f, 1.f};
  const float na = std::numeric_limits<float>::quiet_NaN();
  std::vector<float> attributes = {0, 1, na};
  const std::vector<int32_t> labels = {0, 1, 0};
  const int32_t num_label_classes = 2;
  const float na_replacement = 2;
  const UnsignedExampleIdx min_num_obs = 1;
  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.mutable_numerical_split()->set_type(
      proto::NumericalSplit::HISTOGRAM_RANDOM);
  dt_config.mutable_numerical_split()->set_num_candidates(1);
  utils::IntegerDistributionDouble label_distribution;
  label_distribution.SetNumClasses(num_label_classes);
  for (int example_idx = 0; example_idx < selected_examples.size();
       example_idx++) {
    label_distribution.Add(labels[example_idx], weights[example_idx]);
  }
  proto::NodeCondition best_condition;
  utils::RandomEngine random(123456);
  const auto saved_state = random;

  std::uniform_real_distribution<float> threshold_distribution(0, 1);
  const float threshold = threshold_distribution(random);

  random = saved_state;
  EXPECT_EQ(FindSplitLabelClassificationFeatureNumericalHistogram(
                selected_examples, weights, attributes, labels,
                num_label_classes, na_replacement, min_num_obs,
                dt_config.numerical_split(), dt_config, label_distribution, -1,
                &random, &best_condition)
                .value(),
            SplitSearchResult::kBetterSplitFound);

  EXPECT_EQ(best_condition.condition().higher_condition().threshold(),
            threshold);
  EXPECT_EQ(best_condition.num_training_examples_without_weight(), 3);
  EXPECT_EQ(best_condition.num_training_examples_with_weight(), 3);
  EXPECT_EQ(best_condition.num_pos_training_examples_without_weight(), 2);
  EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 2);
  EXPECT_EQ(best_condition.na_value(), true);

  random = saved_state;
  EXPECT_EQ(FindSplitLabelClassificationFeatureNumericalHistogram(
                selected_examples, weights, attributes, labels,
                num_label_classes, na_replacement, min_num_obs,
                dt_config.numerical_split(), dt_config, label_distribution, -1,
                &random, &best_condition)
                .value(),
            SplitSearchResult::kNoBetterSplitFound);

  attributes = {1, 1, 1, 1, 1, 1};
  random = saved_state;
  EXPECT_EQ(FindSplitLabelClassificationFeatureNumericalHistogram(
                selected_examples, weights, attributes, labels,
                num_label_classes, na_replacement, min_num_obs,
                dt_config.numerical_split(), dt_config, label_distribution, -1,
                &random, &best_condition)
                .value(),
            SplitSearchResult::kInvalidAttribute);
}

TEST(DecisionTree, FindBestNumericalSplitCartWeighted) {
  const std::vector<UnsignedExampleIdx> selected_examples = {0, 1, 2, 3, 4, 5};
  const std::vector<float> weights = {2.f, 1.f, 1.f, 1.f, 1.f, 3.f};
  const float na = std::numeric_limits<float>::quiet_NaN();
  std::vector<float> attributes = {2, 3, 0, 1, na, na};
  const std::vector<int32_t> labels = {1, 1, 0, 0, 1, 0};
  const int32_t num_label_classes = 2;
  const float na_replacement = 2;
  const UnsignedExampleIdx min_num_obs = 1;
  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.mutable_internal()->set_sorting_strategy(
      proto::DecisionTreeTrainingConfig::Internal::IN_NODE);
  utils::IntegerDistributionDouble label_distribution;
  label_distribution.SetNumClasses(num_label_classes);
  for (int example_idx = 0; example_idx < selected_examples.size();
       example_idx++) {
    label_distribution.Add(labels[example_idx], weights[example_idx]);
  }
  proto::NodeCondition best_condition;
  SplitterPerThreadCache cache;
  EXPECT_EQ(FindSplitLabelClassificationFeatureNumericalCart(
                selected_examples, weights, attributes, labels,
                num_label_classes, na_replacement, min_num_obs, dt_config,
                label_distribution, -1, {}, &best_condition, &cache)
                .value(),
            SplitSearchResult::kBetterSplitFound);

  EXPECT_EQ(best_condition.condition().higher_condition().threshold(), 1.5f);
  EXPECT_EQ(best_condition.num_training_examples_without_weight(), 6);
  EXPECT_EQ(best_condition.num_training_examples_with_weight(), 9);
  EXPECT_EQ(best_condition.num_pos_training_examples_without_weight(), 4);
  EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 7);
  EXPECT_TRUE(best_condition.na_value());
}

// Tests the case of two distinct attribute values with the mean of the two
// values being equal to the first value because of float limited precision:
// i.e. a == (a+b)/2 with a<b.
TEST(DecisionTree, FindBestNumericalSplitCartVeryClose) {
  const float a = 0.1234567;
  const float b = nextafterf(a, std::numeric_limits<float>::infinity());
  const std::vector<UnsignedExampleIdx> selected_examples = {0, 1};
  const std::vector<float> weights = {1, 1};
  const std::vector<float> attributes = {a, b};
  const std::vector<int32_t> labels = {0, 1};
  const int32_t num_label_classes = 2;
  const float na_replacement = 2;
  const UnsignedExampleIdx min_num_obs = 1;
  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.mutable_internal()->set_sorting_strategy(
      proto::DecisionTreeTrainingConfig::Internal::IN_NODE);
  utils::IntegerDistributionDouble label_distribution;
  label_distribution.SetNumClasses(num_label_classes);
  for (const int32_t label : labels) {
    label_distribution.Add(label);
  }
  proto::NodeCondition best_condition;
  SplitterPerThreadCache cache;
  EXPECT_EQ(FindSplitLabelClassificationFeatureNumericalCart(
                selected_examples, weights, attributes, labels,
                num_label_classes, na_replacement, min_num_obs, dt_config,
                label_distribution, -1, {}, &best_condition, &cache)
                .value(),
            SplitSearchResult::kBetterSplitFound);
  EXPECT_EQ(best_condition.condition().higher_condition().threshold(), b);
  EXPECT_EQ(best_condition.num_training_examples_without_weight(), 2);
  EXPECT_EQ(best_condition.num_training_examples_with_weight(), 2);
  EXPECT_EQ(best_condition.num_pos_training_examples_without_weight(), 1);
  EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 1);
  EXPECT_EQ(best_condition.na_value(), true);
}

TEST(DecisionTree, FindBestCategoricalSplitCartBaseBasic) {
  // Small basic dataset.
  const std::vector<UnsignedExampleIdx> selected_examples = {0, 1, 2, 3, 4, 5};
  const std::vector<float> weights = {1, 1, 1, 1, 1, 1};
  std::vector<int32_t> attributes = {2, 3, 0, 1, -1, -1};
  const std::vector<int32_t> labels = {1, 1, 0, 0, 1, 0};
  const int32_t num_label_classes = 2;
  const int32_t num_attribute_classes = 4;

  // Configuration.
  const int32_t na_replacement = 1;
  const UnsignedExampleIdx min_num_obs = 1;
  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.mutable_internal()->set_sorting_strategy(
      proto::DecisionTreeTrainingConfig::Internal::IN_NODE);

  // Compute the label distribution.
  utils::IntegerDistributionDouble label_distribution;
  label_distribution.SetNumClasses(num_label_classes);
  for (int example_idx = 0; example_idx < selected_examples.size();
       example_idx++) {
    label_distribution.Add(labels[example_idx], weights[example_idx]);
  }

  proto::NodeCondition best_condition;
  SplitterPerThreadCache cache;
  utils::RandomEngine rnd;
  EXPECT_EQ(
      FindSplitLabelClassificationFeatureCategorical(
          selected_examples, weights, attributes, labels, num_attribute_classes,
          num_label_classes, na_replacement, min_num_obs, dt_config,
          label_distribution, -1, &rnd, &best_condition, &cache)
          .value(),
      SplitSearchResult::kBetterSplitFound);

  EXPECT_EQ(best_condition.condition().type_case(),
            proto::Condition::kContainsBitmapConditionFieldNumber);
  // The expected element map is "0011".
  EXPECT_EQ(
      best_condition.condition().contains_bitmap_condition().elements_bitmap(),
      "\003");
  EXPECT_EQ(best_condition.num_training_examples_without_weight(), 6);
  EXPECT_EQ(best_condition.num_training_examples_with_weight(), 6);
  EXPECT_EQ(best_condition.num_pos_training_examples_without_weight(), 4);
  EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 4);
  EXPECT_EQ(best_condition.na_value(), true);
  // R> entropy(c(3,3)) - 4/6*entropy(c(3,1)) - 2/6*entropy(c(2)) = 0.3182571
  EXPECT_NEAR(best_condition.split_score(), 0.3182571, 0.0001);
  EXPECT_EQ(
      FindSplitLabelClassificationFeatureCategorical(
          selected_examples, weights, attributes, labels, num_attribute_classes,
          num_label_classes, na_replacement, min_num_obs, dt_config,
          label_distribution, -1, &rnd, &best_condition, &cache)
          .value(),
      SplitSearchResult::kNoBetterSplitFound);
  LOG(INFO) << "Condition:\n" << best_condition.DebugString();

  // Since all the attributes have the same value, there are no valid splits.
  attributes = {1, 1, 1, 1, 1, 1};

  EXPECT_EQ(
      FindSplitLabelClassificationFeatureCategorical(
          selected_examples, weights, attributes, labels, num_attribute_classes,
          num_label_classes, na_replacement, min_num_obs, dt_config,
          label_distribution, -1, &rnd, &best_condition, &cache)
          .value(),
      SplitSearchResult::kInvalidAttribute);
  LOG(INFO) << "Condition:\n" << best_condition.DebugString();
}

TEST(DecisionTree, FindBestCategoricalSplitCartBaseWithWeights) {
  // Small basic dataset.
  const std::vector<UnsignedExampleIdx> selected_examples = {0, 1, 2, 3, 4, 5};
  const std::vector<float> weights = {2, 1, 1, 1, 1, 3};
  std::vector<int32_t> attributes = {2, 3, 0, 1, -1, -1};
  const std::vector<int32_t> labels = {1, 1, 0, 0, 1, 0};
  const int32_t num_label_classes = 2;
  const int32_t num_attribute_classes = 4;

  // Configuration.
  const int32_t na_replacement = 1;
  const UnsignedExampleIdx min_num_obs = 1;
  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.mutable_internal()->set_sorting_strategy(
      proto::DecisionTreeTrainingConfig::Internal::IN_NODE);

  // Compute the label distribution.
  utils::IntegerDistributionDouble label_distribution;
  label_distribution.SetNumClasses(num_label_classes);
  for (int example_idx = 0; example_idx < selected_examples.size();
       example_idx++) {
    label_distribution.Add(labels[example_idx], weights[example_idx]);
  }

  proto::NodeCondition best_condition;
  SplitterPerThreadCache cache;
  utils::RandomEngine rnd;
  EXPECT_EQ(
      FindSplitLabelClassificationFeatureCategorical(
          selected_examples, weights, attributes, labels, num_attribute_classes,
          num_label_classes, na_replacement, min_num_obs, dt_config,
          label_distribution, -1, &rnd, &best_condition, &cache)
          .value(),
      SplitSearchResult::kBetterSplitFound);

  EXPECT_EQ(best_condition.condition().type_case(),
            proto::Condition::kContainsBitmapConditionFieldNumber);
  // The expected element map is "0011".
  EXPECT_EQ(
      best_condition.condition().contains_bitmap_condition().elements_bitmap(),
      "\003");
  EXPECT_EQ(best_condition.num_training_examples_without_weight(), 6);
  EXPECT_EQ(best_condition.num_training_examples_with_weight(), 9);
  EXPECT_EQ(best_condition.num_pos_training_examples_without_weight(), 4);
  EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 6);
  EXPECT_EQ(best_condition.na_value(), true);
  // R> entropy(c(4,5)) - 3/9*entropy(c(3)) - 6/9*entropy(c(1,5)) = 0.3865874
  EXPECT_NEAR(best_condition.split_score(), 0.3865874, 0.0001);

  EXPECT_EQ(
      FindSplitLabelClassificationFeatureCategorical(
          selected_examples, weights, attributes, labels, num_attribute_classes,
          num_label_classes, na_replacement, min_num_obs, dt_config,
          label_distribution, -1, &rnd, &best_condition, &cache)
          .value(),
      SplitSearchResult::kNoBetterSplitFound);
  LOG(INFO) << "Condition:\n" << best_condition.DebugString();

  // Since all the attributes have the same value, there are no valid splits.
  attributes = {1, 1, 1, 1, 1, 1};

  EXPECT_EQ(
      FindSplitLabelClassificationFeatureCategorical(
          selected_examples, weights, attributes, labels, num_attribute_classes,
          num_label_classes, na_replacement, min_num_obs, dt_config,
          label_distribution, -1, &rnd, &best_condition, &cache)
          .value(),
      SplitSearchResult::kInvalidAttribute);
  LOG(INFO) << "Condition:\n" << best_condition.DebugString();
}

TEST(DecisionTree, FindBestCategoricalSplitCartBaseAdvances) {
  // Configuration.
  for (const int32_t num_label_classes : {2, 4, 8}) {
    for (const int32_t num_attribute_classes : {2, 4, 200, 1000}) {
      const int32_t na_replacement = 1;
      const UnsignedExampleIdx min_num_obs = 1;
      const UnsignedExampleIdx num_examples = 10000;
      proto::DecisionTreeTrainingConfig dt_config;
      dt_config.mutable_internal()->set_sorting_strategy(
          proto::DecisionTreeTrainingConfig::Internal::IN_NODE);

      // Generate random attribute and label values.
      std::uniform_int_distribution<int32_t> attribute_dist(
          0, num_attribute_classes - 1);
      std::uniform_int_distribution<int32_t> label_dist(0,
                                                        num_label_classes - 1);
      utils::RandomEngine rnd;

      std::vector<UnsignedExampleIdx> selected_examples;
      std::vector<float> weights;
      std::vector<int32_t> attributes;
      std::vector<int32_t> labels;
      utils::IntegerDistributionDouble label_distribution;
      label_distribution.SetNumClasses(num_label_classes);
      selected_examples.reserve(num_examples);
      attributes.reserve(num_examples);
      labels.reserve(num_examples);
      for (UnsignedExampleIdx example_idx = 0; example_idx < num_examples;
           example_idx++) {
        selected_examples.push_back(example_idx);
        attributes.push_back(attribute_dist(rnd));
        const auto label = label_dist(rnd);
        labels.push_back(label);
        const float weight = 1.f;
        weights.push_back(weight);
        label_distribution.Add(label, weight);
      }

      // Look for the best condition.
      proto::NodeCondition best_condition;
      SplitterPerThreadCache cache;
      EXPECT_EQ(FindSplitLabelClassificationFeatureCategorical(
                    selected_examples, weights, attributes, labels,
                    num_attribute_classes, num_label_classes, na_replacement,
                    min_num_obs, dt_config, label_distribution, -1, &rnd,
                    &best_condition, &cache)
                    .value(),
                SplitSearchResult::kBetterSplitFound);
      LOG(INFO) << "num_label_classes:" << num_label_classes
                << " num_attribute_classes:" << num_attribute_classes;
      LOG(INFO) << "Condition:\n" << best_condition.DebugString();
    }
  }
}

// The random categorical splitter is non deterministic (unless the see is
// fixed). This test (1) ensure that the random categorical splitter runs, (2)
// that the categorical splitter return splits, (3) and that the categorical
// splitter splits are always worst that the CART splitter (in the case of
// binary classification).
TEST(DecisionTree, FindBestCategoricalSplitRandom) {
  SplitterPerThreadCache cache;
  utils::RandomEngine rnd;

  const int num_attribute_classes = 100;
  const int num_label_classes = 2;
  const int32_t na_replacement = 1;
  const UnsignedExampleIdx min_num_obs = 1;
  const UnsignedExampleIdx num_examples = 10000;

  proto::DecisionTreeTrainingConfig random_dt_config;
  random_dt_config.mutable_categorical()->mutable_random();

  // Generate random attribute and label values.
  std::uniform_int_distribution<int32_t> attribute_dist(
      0, num_attribute_classes - 1);
  std::uniform_int_distribution<int32_t> label_dist(0, num_label_classes - 1);

  for (int trial_idx = 0; trial_idx < 10; trial_idx++) {
    std::vector<UnsignedExampleIdx> selected_examples;
    std::vector<float> weights;
    std::vector<int32_t> attributes;
    std::vector<int32_t> labels;
    utils::IntegerDistributionDouble label_distribution;
    label_distribution.SetNumClasses(num_label_classes);
    selected_examples.reserve(num_examples);
    attributes.reserve(num_examples);
    labels.reserve(num_examples);
    for (UnsignedExampleIdx example_idx = 0; example_idx < num_examples;
         example_idx++) {
      selected_examples.push_back(example_idx);
      attributes.push_back(attribute_dist(rnd));
      const auto label = label_dist(rnd);
      labels.push_back(label);
      const float weight = 1.f;
      weights.push_back(weight);
      label_distribution.Add(label, weight);
    }

    // Look for the best condition.
    proto::NodeCondition cart_condition;
    EXPECT_EQ(FindSplitLabelClassificationFeatureCategorical(
                  selected_examples, weights, attributes, labels,
                  num_attribute_classes, num_label_classes, na_replacement,
                  min_num_obs, {}, label_distribution, -1, &rnd,
                  &cart_condition, &cache)
                  .value(),
              SplitSearchResult::kBetterSplitFound);

    proto::NodeCondition random_condition;
    EXPECT_EQ(FindSplitLabelClassificationFeatureCategorical(
                  selected_examples, weights, attributes, labels,
                  num_attribute_classes, num_label_classes, na_replacement,
                  min_num_obs, random_dt_config, label_distribution, -1, &rnd,
                  &random_condition, &cache)
                  .value(),
              SplitSearchResult::kBetterSplitFound);

    EXPECT_LE(random_condition.split_score(), cart_condition.split_score());
  }
}

// Regression test: The random categorical splitter must draw a random bit for
// every bucket. Previously, it consumed 64 bits per call to the random engine
// while std::mt19937 only produces 32 random bits, so the buckets with index
// 32-63 (mod 64) were always assigned to the positive branch.
TEST(DecisionTree, FindBestCategoricalSplitRandomUsesAllRandomBits) {
  const int num_attribute_classes = 64;
  const int num_label_classes = 2;
  const int num_examples_per_class = 20;
  const int32_t na_replacement = 0;
  const UnsignedExampleIdx min_num_obs = 1;

  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.mutable_categorical()->mutable_random();

  // The label is the parity of the attribute value. The best split separates
  // the odd from the even attribute values.
  std::vector<UnsignedExampleIdx> selected_examples;
  std::vector<float> weights;
  std::vector<int32_t> attributes;
  std::vector<int32_t> labels;
  utils::IntegerDistributionDouble label_distribution;
  label_distribution.SetNumClasses(num_label_classes);
  for (int value = 0; value < num_attribute_classes; value++) {
    for (int i = 0; i < num_examples_per_class; i++) {
      selected_examples.push_back(selected_examples.size());
      attributes.push_back(value);
      labels.push_back(value % 2);
      weights.push_back(1.f);
      label_distribution.Add(value % 2, 1.f);
    }
  }

  SplitterPerThreadCache cache;
  utils::RandomEngine rnd(1234);
  proto::NodeCondition condition;
  ASSERT_EQ(FindSplitLabelClassificationFeatureCategorical(
                selected_examples, weights, attributes, labels,
                num_attribute_classes, num_label_classes, na_replacement,
                min_num_obs, dt_config, label_distribution, -1, &rnd,
                &condition, &cache)
                .value(),
            SplitSearchResult::kBetterSplitFound);

  const auto is_positive = [&](const int value) {
    const auto& cond = condition.condition();
    if (cond.has_contains_bitmap_condition()) {
      return utils::bitmap::GetValueBit(
          cond.contains_bitmap_condition().elements_bitmap(), value);
    }
    const auto& elements = cond.contains_condition().elements();
    return std::find(elements.begin(), elements.end(), value) !=
           elements.end();
  };

  // Count the attribute values in [32, 64) sent to the negative branch. With
  // the bug, this count was always zero.
  int num_negative_upper_values = 0;
  for (int value = 32; value < num_attribute_classes; value++) {
    if (!is_positive(value)) {
      num_negative_upper_values++;
    }
  }
  EXPECT_GT(num_negative_upper_values, 0);
  EXPECT_LT(num_negative_upper_values, 32);
}

TEST(DecisionTree, CategoricalSplitConditionStorageVector) {
  const size_t num_elements = 500;
  std::vector<std::pair<float, int32_t>> ratio_true_label_by_attr_value;
  ratio_true_label_by_attr_value.reserve(num_elements);
  for (int i = 0; i < num_elements; i++) {
    // The smaller the element index, the larger the ratio of positive label.
    ratio_true_label_by_attr_value.push_back({i, num_elements - i - 1});
  }
  EXPECT_TRUE(std::is_sorted(ratio_true_label_by_attr_value.begin(),
                             ratio_true_label_by_attr_value.end()));
  proto::NodeCondition condition;
  SetPositiveAttributeSetOfCategoricalContainsCondition(
      ratio_true_label_by_attr_value, 2, num_elements, &condition);
  EXPECT_EQ(condition.condition().type_case(),
            proto::Condition::kContainsBitmapConditionFieldNumber);

  SetPositiveAttributeSetOfCategoricalContainsCondition(
      ratio_true_label_by_attr_value, 251, num_elements, &condition);
  EXPECT_EQ(condition.condition().type_case(),
            proto::Condition::kContainsBitmapConditionFieldNumber);

  SetPositiveAttributeSetOfCategoricalContainsCondition(
      ratio_true_label_by_attr_value, 496, num_elements, &condition);
  EXPECT_EQ(condition.condition().type_case(),
            proto::Condition::kContainsConditionFieldNumber);
  EXPECT_TRUE(std::is_sorted(
      condition.condition().contains_condition().elements().begin(),
      condition.condition().contains_condition().elements().end()));
}

TEST(DecisionTree, GetCandidateAttributes) {
  model::proto::TrainingConfig config;
  proto::DecisionTreeTrainingConfig dt_config;
  utils::RandomEngine random;
  model::proto::TrainingConfigLinking config_link;
  config_link.add_features(0);
  config_link.add_features(1);
  config_link.add_features(2);
  config_link.add_features(3);

  int num_attributes_to_test;
  std::vector<int32_t> candidate_attributes;

  GetCandidateAttributes(config, config_link, dt_config,
                         &num_attributes_to_test, &candidate_attributes,
                         &random);

  CHECK_EQ(candidate_attributes.size(), 4);
  CHECK_EQ(num_attributes_to_test, 2);
}

TEST(DecisionTree, FindBestConditionClassification) {
  dataset::VerticalDataset dataset;
  dataset::proto::DataSpecification dataspec = PARSE_TEST_PROTO(R"pb(
    columns { type: NUMERICAL name: "a" }
    columns {
      type: CATEGORICAL
      name: "b"
      categorical { is_already_integerized: true number_of_unique_values: 3 }
    }
    columns {
      type: CATEGORICAL
      name: "label"
      categorical { is_already_integerized: true number_of_unique_values: 3 }
    }
  )pb");

  dataset.set_data_spec(dataspec);
  CHECK_OK(dataset.CreateColumnsFromDataspec());
  auto* col_1 = dataset
                    .MutableColumnWithCastWithStatus<
                        dataset::VerticalDataset::NumericalColumn>(0)
                    .value();
  col_1->Add(0);
  col_1->Add(2);

  auto* col_2 = dataset
                    .MutableColumnWithCastWithStatus<
                        dataset::VerticalDataset::CategoricalColumn>(1)
                    .value();
  col_2->Add(1);
  col_2->Add(2);

  auto* col_3 = dataset
                    .MutableColumnWithCastWithStatus<
                        dataset::VerticalDataset::CategoricalColumn>(2)
                    .value();
  col_3->Add(1);
  col_3->Add(2);

  const std::vector<UnsignedExampleIdx> selected_examples = {0, 1};
  const std::vector<float> weights = {1.f, 1.f};
  DecisionTree tree;
  tree.CreateRoot();
  auto* label_distribution = tree.mutable_root()
                                 ->mutable_node()
                                 ->mutable_classifier()
                                 ->mutable_distribution();
  label_distribution->set_sum(2);
  label_distribution->add_counts(0);
  label_distribution->add_counts(1);
  label_distribution->add_counts(1);

  model::proto::TrainingConfig config;
  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.set_min_examples(1);
  utils::RandomEngine random(1234);
  model::proto::TrainingConfigLinking config_link;
  config_link.add_features(0);
  config_link.add_features(1);
  config_link.set_label(2);

  proto::NodeCondition condition;
  PerThreadCache cache;
  EXPECT_TRUE(FindBestCondition(dataset, selected_examples, weights, config,
                                config_link, dt_config, tree.root().node(), {},
                                {}, &condition, &random, &cache)
                  .value());

  // We test that a condition was created on attribute 0 or 1 (non
  // deterministic). If the attribute 0 is selected, the condition should be
  // x>=1. If the second attribute is selected, the condition should be "x \in
  // {1}" or (exclusive) "x \in {2}" (non deterministic).
  EXPECT_TRUE(condition.attribute() == 0 || condition.attribute() == 1);
  if (condition.attribute() == 0) {
    EXPECT_NEAR(1.0f, condition.condition().higher_condition().threshold(),
                0.01f);
  } else if (condition.attribute() == 1) {
    const auto& bitmap_condition =
        condition.condition().contains_bitmap_condition().elements_bitmap();
    EXPECT_EQ(bitmap_condition.size(), 1);
    EXPECT_TRUE((bitmap_condition[0] == 2) != (bitmap_condition[0] == 4));
  }
}

TEST(DecisionTree, FindBestCategoricalSplitCartIsNaForClassification) {
  // Small basic dataset.
  const std::vector<UnsignedExampleIdx> selected_examples = {0, 1, 2, 3, 4, 5};
  const std::vector<float> weights = {1, 1, 1, 1, 1, 1};
  const std::vector<int32_t> labels = {1, 1, 0, 0, 1, 0};
  const int32_t num_label_classes = 2;

  dataset::VerticalDataset::NumericalColumn attributes;
  attributes.Add(0.f);
  attributes.Add(1.f);
  attributes.Add(std::numeric_limits<float>::quiet_NaN());
  attributes.Add(std::numeric_limits<float>::quiet_NaN());
  attributes.Add(std::numeric_limits<float>::quiet_NaN());
  attributes.Add(std::numeric_limits<float>::quiet_NaN());

  // Configuration.
  const UnsignedExampleIdx min_num_obs = 1;
  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.set_allow_na_conditions(true);

  // Compute the label distribution.
  utils::IntegerDistributionDouble label_distribution;
  label_distribution.SetNumClasses(num_label_classes);
  for (int example_idx = 0; example_idx < selected_examples.size();
       example_idx++) {
    label_distribution.Add(labels[example_idx], weights[example_idx]);
  }

  proto::NodeCondition best_condition;
  SplitterPerThreadCache cache;
  EXPECT_EQ(FindSplitLabelClassificationFeatureNA(
                selected_examples, weights, &attributes, labels,
                num_label_classes, min_num_obs, dt_config, label_distribution,
                -1, &best_condition, &cache)
                .value(),
            SplitSearchResult::kBetterSplitFound);

  EXPECT_EQ(best_condition.condition().type_case(),
            proto::Condition::kNaCondition);
  EXPECT_EQ(best_condition.num_training_examples_without_weight(), 6);
  EXPECT_EQ(best_condition.num_training_examples_with_weight(), 6);
  EXPECT_EQ(best_condition.num_pos_training_examples_without_weight(), 4);
  EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 4);
  // R> entropy(c(3,3)) - 4/6*entropy(c(3,1)) - 2/6*entropy(c(2)) = 0.3182571
  EXPECT_NEAR(best_condition.split_score(), 0.3182571, 0.0001);

  EXPECT_EQ(FindSplitLabelClassificationFeatureNA(
                selected_examples, weights, &attributes, labels,
                num_label_classes, min_num_obs, dt_config, label_distribution,
                -1, &best_condition, &cache)
                .value(),
            SplitSearchResult::kNoBetterSplitFound);
  LOG(INFO) << "Condition:\n" << best_condition.DebugString();
}

template <typename TestParam>
class FindBestSplitTest;

template <bool weighted>
class FindBestSplitTest<std::integral_constant<bool, weighted>>
    : public ::testing::Test {
 protected:
  static inline constexpr bool kWeighted = weighted;
};
using BoolTypes = ::testing::Types<std::false_type, std::true_type>;

TYPED_TEST_SUITE(FindBestSplitTest, BoolTypes);

TYPED_TEST(FindBestSplitTest, FindBestCategoricalSplitCartIsNaForRegression) {
  // Small basic dataset.
  const std::vector<UnsignedExampleIdx> selected_examples = {0, 1, 2, 3, 4, 5};
  std::vector<float> weights;
  if constexpr (TestFixture::kWeighted) {
    weights = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
  }
  const std::vector<float> labels = {1, 1, 0, 0, 1, 0};

  dataset::VerticalDataset::NumericalColumn attributes;
  attributes.Add(0.f);
  attributes.Add(1.f);
  attributes.Add(std::numeric_limits<float>::quiet_NaN());
  attributes.Add(std::numeric_limits<float>::quiet_NaN());
  attributes.Add(std::numeric_limits<float>::quiet_NaN());
  attributes.Add(std::numeric_limits<float>::quiet_NaN());

  // Configuration.
  const UnsignedExampleIdx min_num_obs = 1;
  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.set_allow_na_conditions(true);

  // Compute the label distribution.
  utils::NormalDistributionDouble label_distribution;
  for (int example_idx = 0; example_idx < selected_examples.size();
       example_idx++) {
    if constexpr (TestFixture::kWeighted) {
      label_distribution.Add(labels[example_idx], weights[example_idx]);
    } else {
      label_distribution.Add(labels[example_idx]);
    }
  }

  proto::NodeCondition best_condition;
  SplitterPerThreadCache cache;
  EXPECT_EQ(FindSplitLabelRegressionFeatureNA<TestFixture::kWeighted>(
                selected_examples, weights, &attributes, labels, min_num_obs,
                dt_config, label_distribution, -1, &best_condition, &cache)
                .value(),
            SplitSearchResult::kBetterSplitFound);

  EXPECT_EQ(best_condition.condition().type_case(),
            proto::Condition::kNaCondition);
  EXPECT_EQ(best_condition.num_training_examples_without_weight(), 6);
  EXPECT_EQ(best_condition.num_pos_training_examples_without_weight(), 4);
  if constexpr (TestFixture::kWeighted) {
    EXPECT_EQ(best_condition.num_training_examples_with_weight(), 21);
    EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 18);
    // Same split as unweighted, score manually verified with numpy.
    EXPECT_NEAR(best_condition.split_score(), 0.063869f, TEST_PRECISION);
    // TODO: The "better split" is just an artifact of incorrect
    // rounding.
    EXPECT_EQ(FindSplitLabelRegressionFeatureNA<TestFixture::kWeighted>(
                  selected_examples, weights, &attributes, labels, min_num_obs,
                  dt_config, label_distribution, -1, &best_condition, &cache)
                  .value(),
              SplitSearchResult::kBetterSplitFound);
  } else {
    EXPECT_EQ(best_condition.num_training_examples_with_weight(), 6);
    EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 4);
    // > varb = function (x) { mean(x*x) - mean(x)^2 }
    // > varb(c(1,1,0,0,1,0)) - 4/6*varb(c(1,1,1,0)) - 2/6*varb(c(0,0))
    EXPECT_NEAR(best_condition.split_score(), 0.125, 0.01);
    EXPECT_EQ(FindSplitLabelRegressionFeatureNA<TestFixture::kWeighted>(
                  selected_examples, weights, &attributes, labels, min_num_obs,
                  dt_config, label_distribution, -1, &best_condition, &cache)
                  .value(),
              SplitSearchResult::kNoBetterSplitFound);
  }

  LOG(INFO) << "Condition:\n" << best_condition.DebugString();
}

TYPED_TEST(FindBestSplitTest, FindBestNumericalSplitHistogramForRegression) {
  const std::vector<UnsignedExampleIdx> selected_examples = {0, 1, 2};
  std::vector<float> weights;
  if constexpr (TestFixture::kWeighted) {
    weights = {1.f, 2.f, 3.f};
  }
  const float na = std::numeric_limits<float>::quiet_NaN();
  std::vector<float> attributes = {0, 1, na};
  const std::vector<float> labels = {0, 1, 0};
  const float na_replacement = 2;
  const UnsignedExampleIdx min_num_obs = 1;
  // Compute the label distribution.
  utils::NormalDistributionDouble label_distribution;
  if constexpr (TestFixture::kWeighted) {
    for (int example_idx = 0; example_idx < selected_examples.size();
         example_idx++) {
      label_distribution.Add(labels[example_idx], weights[example_idx]);
    }
  } else {
    for (int example_idx = 0; example_idx < selected_examples.size();
         example_idx++) {
      label_distribution.Add(labels[example_idx]);
    }
  }
  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.mutable_numerical_split()->set_type(
      proto::NumericalSplit::HISTOGRAM_RANDOM);
  dt_config.mutable_numerical_split()->set_num_candidates(1);
  proto::NodeCondition best_condition;
  utils::RandomEngine random(123456);
  const auto saved_state = random;

  std::uniform_real_distribution<float> threshold_distribution(0, 1);
  const float threshold = threshold_distribution(random);

  random = saved_state;
  EXPECT_EQ(
      FindSplitLabelRegressionFeatureNumericalHistogram<TestFixture::kWeighted>(
          selected_examples, weights, attributes, labels, na_replacement,
          min_num_obs, dt_config.numerical_split(), dt_config,
          label_distribution, -1, &random, &best_condition)
          .value(),
      SplitSearchResult::kBetterSplitFound);

  EXPECT_EQ(best_condition.condition().higher_condition().threshold(),
            threshold);
  EXPECT_EQ(best_condition.num_training_examples_without_weight(), 3);
  EXPECT_EQ(best_condition.num_pos_training_examples_without_weight(), 2);
  if constexpr (TestFixture::kWeighted) {
    EXPECT_EQ(best_condition.num_training_examples_with_weight(), 6);
    EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 5);
  } else {
    EXPECT_EQ(best_condition.num_training_examples_with_weight(), 3);
    EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 2);
  }
  EXPECT_EQ(best_condition.na_value(), true);

  random = saved_state;
  EXPECT_EQ(
      FindSplitLabelRegressionFeatureNumericalHistogram<TestFixture::kWeighted>(
          selected_examples, weights, attributes, labels, na_replacement,
          min_num_obs, dt_config.numerical_split(), dt_config,
          label_distribution, -1, &random, &best_condition)
          .value(),
      SplitSearchResult::kNoBetterSplitFound);

  attributes = {1, 1, 1, 1, 1, 1};
  random = saved_state;
  EXPECT_EQ(
      FindSplitLabelRegressionFeatureNumericalHistogram<TestFixture::kWeighted>(
          selected_examples, weights, attributes, labels, na_replacement,
          min_num_obs, dt_config.numerical_split(), dt_config,
          label_distribution, -1, &random, &best_condition)
          .value(),
      SplitSearchResult::kInvalidAttribute);
}

// The weighted number of examples of the condition is the total of the node,
// also when the best threshold is not the last one evaluated.
TYPED_TEST(FindBestSplitTest,
           FindBestNumericalSplitHistogramForRegressionWeightedCounts) {
  const std::vector<UnsignedExampleIdx> selected_examples = {0, 1, 2, 3};
  std::vector<float> weights;
  if constexpr (TestFixture::kWeighted) {
    weights = {1.f, 2.f, 3.f, 4.f};
  }
  const std::vector<float> attributes = {0, 1, 2, 3};
  const std::vector<float> labels = {0, 0, 1, 1};
  utils::NormalDistributionDouble label_distribution;
  for (int example_idx = 0; example_idx < selected_examples.size();
       example_idx++) {
    if constexpr (TestFixture::kWeighted) {
      label_distribution.Add(labels[example_idx], weights[example_idx]);
    } else {
      label_distribution.Add(labels[example_idx]);
    }
  }
  // Candidate thresholds: 0.5, 1.5 and 2.5.
  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.mutable_numerical_split()->set_type(
      proto::NumericalSplit::HISTOGRAM_EQUAL_WIDTH);
  dt_config.mutable_numerical_split()->set_num_candidates(3);
  proto::NodeCondition best_condition;
  utils::RandomEngine random(123456);
  EXPECT_EQ(
      FindSplitLabelRegressionFeatureNumericalHistogram<TestFixture::kWeighted>(
          selected_examples, weights, attributes, labels,
          /*na_replacement=*/1.5f, /*min_num_obs=*/1, dt_config,
          label_distribution, -1, &random, &best_condition)
          .value(),
      SplitSearchResult::kBetterSplitFound);
  EXPECT_EQ(best_condition.condition().higher_condition().threshold(), 1.5f);
  EXPECT_EQ(best_condition.num_training_examples_without_weight(), 4);
  EXPECT_EQ(best_condition.num_pos_training_examples_without_weight(), 2);
  if constexpr (TestFixture::kWeighted) {
    EXPECT_EQ(best_condition.num_training_examples_with_weight(), 10);
    EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 7);
  } else {
    EXPECT_EQ(best_condition.num_training_examples_with_weight(), 4);
    EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 2);
  }
}

TYPED_TEST(FindBestSplitTest, FindBestNumericalSplitCartNumericalLabelBase) {
  std::vector<float> weights;
  if constexpr (TestFixture::kWeighted) {
    weights = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
  }
  const std::vector<UnsignedExampleIdx> selected_examples = {0, 1, 2, 3, 4, 5};
  const float na = std::numeric_limits<float>::quiet_NaN();
  std::vector<float> attributes = {2, 3, 0, 1, na, na};
  const std::vector<float> labels = {1.f, 1.f, 0.f, 0.f, 1.f, 0.f};
  const float na_replacement = 2;
  const UnsignedExampleIdx min_num_obs = 1;
  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.mutable_internal()->set_sorting_strategy(
      proto::DecisionTreeTrainingConfig::Internal::IN_NODE);
  utils::NormalDistributionDouble label_distribution;
  for (int example_idx = 0; example_idx < selected_examples.size();
       example_idx++) {
    if constexpr (TestFixture::kWeighted) {
      label_distribution.Add(labels[example_idx], weights[example_idx]);
    } else {
      label_distribution.Add(labels[example_idx]);
    }
  }
  proto::NodeCondition best_condition;
  SplitterPerThreadCache cache;
  EXPECT_EQ(
      FindSplitLabelRegressionFeatureNumericalCart<TestFixture::kWeighted>(
          selected_examples, weights, attributes, labels, na_replacement,
          min_num_obs, dt_config, label_distribution, -1, {}, &best_condition,
          &cache)
          .value(),
      SplitSearchResult::kBetterSplitFound);

  EXPECT_EQ(best_condition.condition().higher_condition().threshold(), 1.5f);
  EXPECT_EQ(best_condition.num_training_examples_without_weight(), 6);
  EXPECT_EQ(best_condition.num_pos_training_examples_without_weight(), 4);
  EXPECT_EQ(best_condition.na_value(), true);
  if constexpr (TestFixture::kWeighted) {
    EXPECT_EQ(best_condition.num_training_examples_with_weight(), 21);
    EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 14);
    // Same split as unweighted, score manually verified with numpy.
    EXPECT_NEAR(best_condition.split_score(), 0.0725623, TEST_PRECISION);
  } else {
    EXPECT_EQ(best_condition.num_training_examples_with_weight(), 6);
    EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 4);
    // > varb = function (x) { mean(x*x) - mean(x)^2 }
    // > varb(c(1,1,0,0,1,0)) - 4/6*varb(c(1,1,1,0)) - 2/6*varb(c(0,0))
    EXPECT_NEAR(best_condition.split_score(), 0.125, TEST_PRECISION);
  }

  EXPECT_EQ(
      FindSplitLabelRegressionFeatureNumericalCart<TestFixture::kWeighted>(
          selected_examples, weights, attributes, labels, na_replacement,
          min_num_obs, dt_config, label_distribution, -1, {}, &best_condition,
          &cache)
          .value(),
      SplitSearchResult::kNoBetterSplitFound);

  attributes = {1, 1, 1, 1, 1, 1};
  EXPECT_EQ(
      FindSplitLabelRegressionFeatureNumericalCart<TestFixture::kWeighted>(
          selected_examples, weights, attributes, labels, na_replacement,
          min_num_obs, dt_config, label_distribution, -1, {}, &best_condition,
          &cache)
          .value(),
      SplitSearchResult::kInvalidAttribute);
}

template <typename TestParam>
class FindBestSplitWithDuplicatesTest;

typedef ::testing::Types<std::pair<std::false_type, std::false_type>,
                         std::pair<std::false_type, std::true_type>,
                         std::pair<std::true_type, std::false_type>,
                         std::pair<std::true_type, std::true_type>>
    WeightedAndWithDuplicates;

TYPED_TEST_SUITE(FindBestSplitWithDuplicatesTest, WeightedAndWithDuplicates);

template <typename TestParam>
class FindBestSplitWithDuplicatesTest : public ::testing::Test {
 protected:
  static inline constexpr bool kWeighted =
      std::tuple_element<0, decltype(TestParam())>::type::value;
  static inline constexpr bool kWithDuplicates =
      std::tuple_element<1, decltype(TestParam())>::type::value;
};

TYPED_TEST(FindBestSplitWithDuplicatesTest,
           FindBestNumericalSplitCartNumericalLabelBasePresortedTest) {
  const bool duplicated_selected_examples = TestFixture::kWithDuplicates;

  // Similar examples as for the
  // DecisionTree.FindBestNumericalSplitCartNumericalLabelBase test.
  const std::vector<UnsignedExampleIdx> selected_examples = {0, 1, 2, 3, 4, 5};
  std::vector<float> weights;
  if constexpr (TestFixture::kWeighted) {
    weights = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
  }
  const float na = std::numeric_limits<float>::quiet_NaN();
  std::vector<float> attributes = {2, 3, 0, 1, na, na};
  const std::vector<float> labels = {1.f, 1.f, 0.f, 0.f, 1.f, 0.f};
  const float na_replacement = 2;
  const UnsignedExampleIdx min_num_obs = 1;

  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.mutable_internal()->set_sorting_strategy(
      proto::DecisionTreeTrainingConfig::Internal::FORCE_PRESORTED);

  // Computes the preprocessing.
  Preprocessing preprocessing;
  {
    dataset::VerticalDataset dataset;
    dataset.set_data_spec(PARSE_TEST_PROTO(
        R"pb(
          columns {
            type: NUMERICAL
            name: "a"
            numerical { mean: 2 }
          }
        )pb"));
    CHECK_OK(dataset.CreateColumnsFromDataspec());
    for (const auto attribute : attributes) {
      dataset::proto::Example example;
      if (std::isnan(attribute)) {
        example.add_attributes();
      } else {
        example.add_attributes()->set_numerical(attribute);
      }
      CHECK_OK(dataset.AppendExampleWithStatus(example));
    }
    model::proto::TrainingConfigLinking config_link;
    config_link.add_features(0);
    CHECK_OK(PresortNumericalFeatures(dataset, config_link, dt_config, 6,
                                      &preprocessing));
    preprocessing.set_num_examples(dataset.nrow());
  }

  utils::NormalDistributionDouble label_distribution;
  for (const auto example_idx : selected_examples) {
    if constexpr (TestFixture::kWeighted) {
      label_distribution.Add(labels[example_idx], weights[example_idx]);
    } else {
      label_distribution.Add(labels[example_idx]);
    }
  }
  proto::NodeCondition best_condition;
  SplitterPerThreadCache cache;
  InternalTrainConfig internal_config;
  internal_config.preprocessing = &preprocessing;
  internal_config.duplicated_selected_examples = duplicated_selected_examples;
  EXPECT_EQ(
      FindSplitLabelRegressionFeatureNumericalCart<TestFixture::kWeighted>(
          selected_examples, weights, attributes, labels, na_replacement,
          min_num_obs, dt_config, label_distribution, 0, internal_config,
          &best_condition, &cache)
          .value(),
      SplitSearchResult::kBetterSplitFound);

  EXPECT_EQ(best_condition.condition().higher_condition().threshold(), 1.5f);
  EXPECT_EQ(best_condition.num_training_examples_without_weight(), 6);
  EXPECT_EQ(best_condition.num_pos_training_examples_without_weight(), 4);
  EXPECT_EQ(best_condition.na_value(), true);
  if constexpr (TestFixture::kWeighted) {
    EXPECT_EQ(best_condition.num_training_examples_with_weight(), 21);
    EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 14);
    // Same split as unweighted, score manually verified with numpy.
    EXPECT_NEAR(best_condition.split_score(), 0.0725623, TEST_PRECISION);
  } else {
    EXPECT_EQ(best_condition.num_training_examples_with_weight(), 6);
    EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 4);
    // > varb = function (x) { mean(x*x) - mean(x)^2 }
    // > varb(c(1,1,0,0,1,0)) - 4/6*varb(c(1,1,1,0)) - 2/6*varb(c(0,0))
    EXPECT_NEAR(best_condition.split_score(), 0.125, TEST_PRECISION);
  }

  EXPECT_EQ(
      FindSplitLabelRegressionFeatureNumericalCart<TestFixture::kWeighted>(
          selected_examples, weights, attributes, labels, na_replacement,
          min_num_obs, dt_config, label_distribution, 0, internal_config,
          &best_condition, &cache)
          .value(),
      SplitSearchResult::kNoBetterSplitFound);
}

TYPED_TEST(FindBestSplitTest,
           FindBestNumericalSplitCartNumericalLabelBasePresortedTestManual) {
  const std::vector<UnsignedExampleIdx> selected_examples = {0, 1, 3, 4, 9};
  std::vector<float> weights;
  if (TestFixture::kWeighted) {
    weights = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 10.f, 11.f};
  }
  std::vector<float> attributes = {0, 0, 1, 1, 1, 1, 2, 2, 5, 5, 5};
  const std::vector<float> labels = {0, 0, 1, 1, 1, 1, 1, 1, 1000, 1000, 1000};
  const float na_replacement = 2;
  const UnsignedExampleIdx min_num_obs = 1;

  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.mutable_internal()->set_sorting_strategy(
      proto::DecisionTreeTrainingConfig::Internal::FORCE_PRESORTED);

  // Computes the preprocessing.
  Preprocessing preprocessing;
  {
    dataset::VerticalDataset dataset;
    dataset.set_data_spec(PARSE_TEST_PROTO(
        R"pb(
          columns {
            type: NUMERICAL
            name: "a"
            numerical { mean: 2 }
          }
        )pb"));
    CHECK_OK(dataset.CreateColumnsFromDataspec());
    for (const auto attribute : attributes) {
      dataset::proto::Example example;
      example.add_attributes()->set_numerical(attribute);
      CHECK_OK(dataset.AppendExampleWithStatus(example));
    }
    model::proto::TrainingConfigLinking config_link;
    config_link.add_features(0);
    CHECK_OK(PresortNumericalFeatures(dataset, config_link, dt_config, 6,
                                      &preprocessing));
    preprocessing.set_num_examples(dataset.nrow());
  }

  utils::NormalDistributionDouble label_distribution;
  for (const auto example_idx : selected_examples) {
    if constexpr (TestFixture::kWeighted) {
      label_distribution.Add(labels[example_idx], weights[example_idx]);
    } else {
      label_distribution.Add(labels[example_idx]);
    }
  }
  proto::NodeCondition best_condition;
  SplitterPerThreadCache cache;
  InternalTrainConfig internal_config;
  internal_config.preprocessing = &preprocessing;
  internal_config.duplicated_selected_examples = false;
  EXPECT_EQ(
      FindSplitLabelRegressionFeatureNumericalCart<TestFixture::kWeighted>(
          selected_examples, weights, attributes, labels, na_replacement,
          min_num_obs, dt_config, label_distribution, 0, internal_config,
          &best_condition, &cache)
          .value(),
      SplitSearchResult::kBetterSplitFound);

  LOG(INFO) << "Condition: " << best_condition.condition().DebugString();

  EXPECT_EQ(best_condition.condition().higher_condition().threshold(), 3.0f);
  EXPECT_EQ(best_condition.num_training_examples_without_weight(), 5);
  EXPECT_EQ(best_condition.num_pos_training_examples_without_weight(), 1);
  if constexpr (TestFixture::kWeighted) {
    EXPECT_EQ(best_condition.num_training_examples_with_weight(), 22);
    EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 10);
  } else {
    EXPECT_EQ(best_condition.num_training_examples_with_weight(), 5);
    EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 1);
  }
}

TEST(DecisionTree, FindBestNumericalSplitCartPresortedFractionalWeights) {
  const std::vector<UnsignedExampleIdx> selected_examples = {0, 1, 2, 3, 4, 5};
  const std::vector<float> weights = {1.25f, 2.5f, 3.25f, 4.0f, 1.25f,
                                      1.5f,  1.f,  1.f,   1.f};
  const std::vector<float> attributes = {0.f, 0.f, 5.f, 1.f, 5.f,
                                         1.f, 2.f, 2.f, 2.f};
  const std::vector<float> labels = {0.f, 0.f, 1000.f, 0.f, 1000.f,
                                     0.f, 0.f, 0.f,    0.f};
  const float na_replacement = 2;
  const UnsignedExampleIdx min_num_obs = 1;

  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.mutable_internal()->set_sorting_strategy(
      proto::DecisionTreeTrainingConfig::Internal::FORCE_PRESORTED);

  Preprocessing preprocessing;
  {
    dataset::VerticalDataset dataset;
    dataset.set_data_spec(PARSE_TEST_PROTO(
        R"pb(
          columns {
            type: NUMERICAL
            name: "a"
            numerical { mean: 2 }
          }
        )pb"));
    CHECK_OK(dataset.CreateColumnsFromDataspec());
    for (const auto attribute : attributes) {
      dataset::proto::Example example;
      example.add_attributes()->set_numerical(attribute);
      CHECK_OK(dataset.AppendExampleWithStatus(example));
    }
    model::proto::TrainingConfigLinking config_link;
    config_link.add_features(0);
    CHECK_OK(PresortNumericalFeatures(dataset, config_link, dt_config, 6,
                                      &preprocessing));
    preprocessing.set_num_examples(dataset.nrow());
  }

  utils::NormalDistributionDouble label_distribution;
  for (const auto example_idx : selected_examples) {
    label_distribution.Add(labels[example_idx], weights[example_idx]);
  }

  proto::NodeCondition best_condition;
  SplitterPerThreadCache cache;
  InternalTrainConfig internal_config;
  internal_config.preprocessing = &preprocessing;
  internal_config.duplicated_selected_examples = false;

  EXPECT_EQ(FindSplitLabelRegressionFeatureNumericalCart</*weighted=*/true>(
                selected_examples, weights, attributes, labels, na_replacement,
                min_num_obs, dt_config, label_distribution, 0, internal_config,
                &best_condition, &cache)
                .value(),
            SplitSearchResult::kBetterSplitFound);

  EXPECT_EQ(best_condition.num_training_examples_with_weight(), 13.75);
  EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 4.5);
}

TEST(DecisionTree, FindBestNumericalSplitCartPresortedLargeWeights) {
  const std::vector<UnsignedExampleIdx> selected_examples = {0, 1, 2, 3, 4, 5};
  const std::vector<float> weights = {1.25e9f, 2.5e9f, 3.25e9f, 4.0e9f, 1.25e9f,
                                      1.5e9f,  1.f,    1.f,     1.f};
  const std::vector<float> attributes = {0.f, 0.f, 5.f, 1.f, 5.f,
                                         1.f, 2.f, 2.f, 2.f};
  const std::vector<float> labels = {0.f, 0.f, 1000.f, 0.f, 1000.f,
                                     0.f, 0.f, 0.f,    0.f};
  const float na_replacement = 2;
  const UnsignedExampleIdx min_num_obs = 1;

  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.mutable_internal()->set_sorting_strategy(
      proto::DecisionTreeTrainingConfig::Internal::FORCE_PRESORTED);

  Preprocessing preprocessing;
  {
    dataset::VerticalDataset dataset;
    dataset.set_data_spec(PARSE_TEST_PROTO(
        R"pb(
          columns {
            type: NUMERICAL
            name: "a"
            numerical { mean: 2 }
          }
        )pb"));
    CHECK_OK(dataset.CreateColumnsFromDataspec());
    for (const auto attribute : attributes) {
      dataset::proto::Example example;
      example.add_attributes()->set_numerical(attribute);
      CHECK_OK(dataset.AppendExampleWithStatus(example));
    }
    model::proto::TrainingConfigLinking config_link;
    config_link.add_features(0);
    CHECK_OK(PresortNumericalFeatures(dataset, config_link, dt_config, 6,
                                      &preprocessing));
    preprocessing.set_num_examples(dataset.nrow());
  }

  utils::NormalDistributionDouble label_distribution;
  for (const auto example_idx : selected_examples) {
    label_distribution.Add(labels[example_idx], weights[example_idx]);
  }

  proto::NodeCondition best_condition;
  SplitterPerThreadCache cache;
  InternalTrainConfig internal_config;
  internal_config.preprocessing = &preprocessing;
  internal_config.duplicated_selected_examples = false;

  EXPECT_EQ(FindSplitLabelRegressionFeatureNumericalCart</*weighted=*/true>(
                selected_examples, weights, attributes, labels, na_replacement,
                min_num_obs, dt_config, label_distribution, 0, internal_config,
                &best_condition, &cache)
                .value(),
            SplitSearchResult::kBetterSplitFound);

  EXPECT_NEAR(best_condition.num_training_examples_with_weight(), 13.75e9, 1e3);
  EXPECT_NEAR(best_condition.num_pos_training_examples_with_weight(), 4.5e9,
              1e3);
}

TYPED_TEST(FindBestSplitTest, FindBestCategoricalSplitCartNumericalLabels) {
  // Small basic dataset.
  const std::vector<UnsignedExampleIdx> selected_examples = {0, 1, 2, 3, 4, 5};
  std::vector<float> weights;
  if constexpr (TestFixture::kWeighted) {
    weights = {1., 2., 3., 4., 5., 6.};
  }
  std::vector<int32_t> attributes = {2, 3, 0, 1, -1, -1};
  const std::vector<float> labels = {1.f, 1.f, 0.f, 0.f, 1.f, 0.f};
  const int32_t num_attribute_classes = 4;
  utils::RandomEngine rnd;

  // Configuration.
  const int32_t na_replacement = 1;
  const UnsignedExampleIdx min_num_obs = 1;
  const proto::DecisionTreeTrainingConfig dt_config;

  // Compute the label distribution.
  utils::NormalDistributionDouble label_distribution;
  for (int example_idx = 0; example_idx < selected_examples.size();
       example_idx++) {
    if constexpr (TestFixture::kWeighted) {
      label_distribution.Add(labels[example_idx], weights[example_idx]);
    } else {
      label_distribution.Add(labels[example_idx]);
    }
  }

  proto::NodeCondition best_condition;
  SplitterPerThreadCache cache;
  EXPECT_EQ(FindSplitLabelRegressionFeatureCategorical<TestFixture::kWeighted>(
                selected_examples, weights, attributes, labels,
                num_attribute_classes, na_replacement, min_num_obs, dt_config,
                label_distribution, -1, &best_condition, &cache, &rnd)
                .value(),
            SplitSearchResult::kBetterSplitFound);

  EXPECT_EQ(best_condition.condition().type_case(),
            proto::Condition::kContainsBitmapConditionFieldNumber);
  // The expected element map is "1100".
  EXPECT_EQ(
      best_condition.condition().contains_bitmap_condition().elements_bitmap(),
      "\014");
  EXPECT_EQ(best_condition.num_training_examples_without_weight(), 6);
  EXPECT_EQ(best_condition.num_pos_training_examples_without_weight(), 2);
  if constexpr (TestFixture::kWeighted) {
    EXPECT_EQ(best_condition.num_training_examples_with_weight(), 21);
    EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 3);
    EXPECT_EQ(best_condition.na_value(), false);
    // Verified with numpy, same split as unweighted
    EXPECT_NEAR(best_condition.split_score(), 0.0638699, 0.0001);
    // TODO: The better split is the same as before, but it's an
    // artifact of incorrect rounding.
    EXPECT_EQ(
        FindSplitLabelRegressionFeatureCategorical<TestFixture::kWeighted>(
            selected_examples, weights, attributes, labels,
            num_attribute_classes, na_replacement, min_num_obs, dt_config,
            label_distribution, -1, &best_condition, &cache, &rnd)
            .value(),
        SplitSearchResult::kBetterSplitFound);
  } else {
    EXPECT_EQ(best_condition.num_training_examples_with_weight(), 6);
    EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 2);
    EXPECT_EQ(best_condition.na_value(), false);
    // > varb = function (x) { mean(x*x) - mean(x)^2 }
    // > varb(c(1,1,0,0,1,0)) - 4/6*varb(c(0,0,1,0)) - 2/6*varb(c(1,1))
    EXPECT_NEAR(best_condition.split_score(), 0.125, 0.0001);
    EXPECT_EQ(
        FindSplitLabelRegressionFeatureCategorical<TestFixture::kWeighted>(
            selected_examples, weights, attributes, labels,
            num_attribute_classes, na_replacement, min_num_obs, dt_config,
            label_distribution, -1, &best_condition, &cache, &rnd)
            .value(),
        SplitSearchResult::kNoBetterSplitFound);
  }

  LOG(INFO) << "Condition:\n" << best_condition.DebugString();

  // Since all the attributes have the same value, there are no valid splits.
  attributes = {1, 1, 1, 1, 1, 1};

  EXPECT_EQ(FindSplitLabelRegressionFeatureCategorical<TestFixture::kWeighted>(
                selected_examples, weights, attributes, labels,
                num_attribute_classes, na_replacement, min_num_obs, dt_config,
                label_distribution, -1, &best_condition, &cache, &rnd)
                .value(),
            SplitSearchResult::kInvalidAttribute);
  LOG(INFO) << "Condition:\n" << best_condition.DebugString();
}

TEST(DecisionTree, NumTrialsForRandomCategoricalSplit) {
  proto::Categorical::Random config;
  config.set_num_trial_exponent(2);
  config.set_max_num_trials(5000);
  const auto num_trials = NumTrialsForRandomCategoricalSplit(config);
  EXPECT_EQ(num_trials(0), 32);
  EXPECT_EQ(num_trials(10), 132);
  EXPECT_EQ(num_trials(70), 4932);
  EXPECT_EQ(num_trials(71), 5000);
  // Large dictionaries: "32 + active^2" exceeds the range of an int. Before
  // the fix, the conversion was undefined behavior (in practice, a negative
  // number of trials).
  EXPECT_EQ(num_trials(46341), 5000);
  EXPECT_EQ(num_trials(1000000), 5000);
  config.set_max_num_trials(std::numeric_limits<int>::max());
  EXPECT_EQ(NumTrialsForRandomCategoricalSplit(config)(100000),
            std::numeric_limits<int>::max());
}

// With "min_num_obs", the order of the categories with the same label mean
// matters: only the prefixes of the sorted categories are tested. The ties are
// broken by category index.
TEST(DecisionTree, FindBestCategoricalSplitCartTiesAreBrokenByCategoryIndex) {
  // 4 examples with the label -1 (categories 4, 4, 8, 9), and 6 examples with
  // the label 1 in the categories "positive_categories". The split must keep
  // 5 examples on each side: it moves exactly one example with the label 1 to
  // the negative side, which is only a prefix if the first category (by index)
  // with the label 1 has a single example.
  const auto find_split = [](const std::vector<int32_t>& positive_categories,
                             proto::NodeCondition* condition) {
    std::vector<int32_t> attributes = {4, 4, 8, 9};
    std::vector<float> labels = {-1.f, -1.f, -1.f, -1.f};
    for (const int32_t category : positive_categories) {
      attributes.push_back(category);
      labels.push_back(1.f);
    }
    std::vector<UnsignedExampleIdx> selected_examples(attributes.size());
    std::iota(selected_examples.begin(), selected_examples.end(), 0);
    utils::NormalDistributionDouble label_distribution;
    for (const float label : labels) label_distribution.Add(label);
    const proto::DecisionTreeTrainingConfig dt_config;
    SplitterPerThreadCache cache;
    utils::RandomEngine rnd;
    return FindSplitLabelRegressionFeatureCategorical</*weighted=*/false>(
               selected_examples, /*weights=*/{}, attributes, labels,
               /*num_attribute_classes=*/14, /*na_replacement=*/0,
               /*min_num_obs=*/5, dt_config, label_distribution, -1, condition,
               &cache, &rnd)
        .value();
  };
  // The first category with the label 1 has 3 examples: no valid split.
  proto::NodeCondition condition;
  EXPECT_EQ(find_split({1, 1, 1, 2, 5, 11}, &condition),
            SplitSearchResult::kInvalidAttribute);
  // The first category with the label 1 has 1 example.
  // Score: var(4 x -1, 6 x 1) - 5/10 var(4 x -1, 1 x 1) = 0.96 - 0.32.
  condition.Clear();
  EXPECT_EQ(find_split({1, 2, 2, 2, 5, 11}, &condition),
            SplitSearchResult::kBetterSplitFound);
  EXPECT_NEAR(condition.split_score(), 0.64, 1e-5);
  EXPECT_EQ(condition.num_pos_training_examples_without_weight(), 5);
}

TEST(DecisionTree, FindBestCategoricalSplitCartBooleanForClassification) {
  // Small basic dataset.
  const std::vector<UnsignedExampleIdx> selected_examples = {0, 1, 2, 3, 4, 5};
  std::vector<int8_t> attributes = {0, 1, 0, 1, 0, 0};
  const std::vector<float> weights = {1, 1, 1, 1, 1, 1};
  const std::vector<int32_t> labels = {1, 0, 0, 0, 0, 1};
  const int32_t num_label_classes = 2;

  // Configuration.
  const UnsignedExampleIdx min_num_obs = 1;
  proto::DecisionTreeTrainingConfig dt_config;

  // Compute the label distribution.
  utils::IntegerDistributionDouble label_distribution;
  label_distribution.SetNumClasses(num_label_classes);
  for (int example_idx = 0; example_idx < selected_examples.size();
       example_idx++) {
    label_distribution.Add(labels[example_idx], weights[example_idx]);
  }

  proto::NodeCondition best_condition;
  SplitterPerThreadCache cache;
  EXPECT_EQ(FindSplitLabelClassificationFeatureBoolean(
                selected_examples, weights, attributes, labels,
                num_label_classes, false, min_num_obs, dt_config,
                label_distribution, -1, &best_condition, &cache)
                .value(),
            SplitSearchResult::kBetterSplitFound);

  EXPECT_EQ(best_condition.condition().type_case(),
            proto::Condition::kTrueValueCondition);
  EXPECT_EQ(best_condition.num_training_examples_without_weight(), 6);
  EXPECT_EQ(best_condition.num_training_examples_with_weight(), 6);
  EXPECT_EQ(best_condition.num_pos_training_examples_without_weight(), 2);
  EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 2);
  // R> entropy(c(2,4)) - 4/6*entropy(c(2,2)) - 2/6*entropy(c(2)) = 0.1744
  EXPECT_NEAR(best_condition.split_score(), 0.1744, 0.0001);

  EXPECT_EQ(FindSplitLabelClassificationFeatureBoolean(
                selected_examples, weights, attributes, labels,
                num_label_classes, false, min_num_obs, dt_config,
                label_distribution, -1, &best_condition, &cache)
                .value(),
            SplitSearchResult::kNoBetterSplitFound);
  LOG(INFO) << "Condition:\n" << best_condition.DebugString();
}

TYPED_TEST(FindBestSplitTest,
           FindBestCategoricalSplitCartBooleanForRegression) {
  // Small basic dataset.
  const std::vector<UnsignedExampleIdx> selected_examples = {0, 1, 2, 3, 4, 5};
  std::vector<int8_t> attributes = {0, 1, 0, 1, 0, 0};
  std::vector<float> weights;
  if constexpr (TestFixture::kWeighted) {
    weights = {1., 2., 3., 4., 5., 6.};
  }
  const std::vector<float> labels = {1, 0, 0, 0, 0, 1};

  // Configuration.
  const UnsignedExampleIdx min_num_obs = 1;
  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.mutable_internal()->set_sorting_strategy(
      proto::DecisionTreeTrainingConfig::Internal::IN_NODE);

  // Compute the label distribution.
  utils::NormalDistributionDouble label_distribution;
  for (int example_idx = 0; example_idx < selected_examples.size();
       example_idx++) {
    if constexpr (TestFixture::kWeighted) {
      label_distribution.Add(labels[example_idx], weights[example_idx]);
    } else {
      label_distribution.Add(labels[example_idx]);
    }
  }

  proto::NodeCondition best_condition;
  SplitterPerThreadCache cache;
  EXPECT_EQ(
      FindSplitLabelRegressionFeatureBoolean<TestFixture::kWeighted>(
          selected_examples, weights, attributes, labels, false, min_num_obs,
          dt_config, label_distribution, -1, &best_condition, &cache)
          .value(),
      SplitSearchResult::kBetterSplitFound);

  EXPECT_EQ(best_condition.condition().type_case(),
            proto::Condition::kTrueValueCondition);
  EXPECT_EQ(best_condition.num_training_examples_without_weight(), 6);
  EXPECT_EQ(best_condition.num_pos_training_examples_without_weight(), 2);
  if constexpr (TestFixture::kWeighted) {
    EXPECT_EQ(best_condition.num_training_examples_with_weight(), 21);
    EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 6);
    // Verified with Numpy
    EXPECT_NEAR(best_condition.split_score(), 0.0444, 0.0001);
  } else {
    EXPECT_EQ(best_condition.num_training_examples_with_weight(), 6);
    EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 2);
    // > varb = function (x) { mean(x*x) - mean(x)^2 }
    // > varb(c(1,0,0,0,0,1)) - 4/6*varb(c(1,0,0,1)) - 2/6*varb(c(0,0))
    EXPECT_NEAR(best_condition.split_score(), 0.055, 0.01);
  }

  EXPECT_EQ(
      FindSplitLabelRegressionFeatureBoolean<TestFixture::kWeighted>(
          selected_examples, weights, attributes, labels, false, min_num_obs,
          dt_config, label_distribution, -1, &best_condition, &cache)
          .value(),
      SplitSearchResult::kNoBetterSplitFound);
  LOG(INFO) << "Condition:\n" << best_condition.DebugString();
}

TEST(DecisionTree, LocalImputationForNumericalAttribute) {
  const std::vector<UnsignedExampleIdx> selected_examples = {0, 1, 2, 3, 4, 5};
  const std::vector<float> weights = {1.f, 1.f, 1.f, 1.f, 1.f, 1.f};
  const float na = std::numeric_limits<float>::quiet_NaN();
  std::vector<float> attributes = {2, 3, 0, 1, na, na};
  const std::vector<int32_t> labels = {1, 1, 0, 0, 1, 0};
  const int32_t num_label_classes = 2;

  // This "na_replacement" value will be ignored and replaced with
  // "mean(attributes) = 1.5".
  const float na_replacement = -1;
  const UnsignedExampleIdx min_num_obs = 1;
  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.mutable_internal()->set_sorting_strategy(
      proto::DecisionTreeTrainingConfig::Internal::IN_NODE);
  dt_config.set_missing_value_policy(
      proto::DecisionTreeTrainingConfig::LOCAL_IMPUTATION);

  utils::IntegerDistributionDouble label_distribution;
  label_distribution.SetNumClasses(num_label_classes);
  for (int example_idx = 0; example_idx < selected_examples.size();
       example_idx++) {
    label_distribution.Add(labels[example_idx], weights[example_idx]);
  }

  proto::NodeCondition best_condition;
  SplitterPerThreadCache cache;
  EXPECT_EQ(FindSplitLabelClassificationFeatureNumericalCart(
                selected_examples, weights, attributes, labels,
                num_label_classes, na_replacement, min_num_obs, dt_config,
                label_distribution, -1, {}, &best_condition, &cache)
                .value(),
            SplitSearchResult::kBetterSplitFound);

  // > mean(c(1, 1.5)) = 1.25
  EXPECT_EQ(best_condition.condition().higher_condition().threshold(), 1.25f);
  EXPECT_EQ(best_condition.num_training_examples_without_weight(), 6);
  EXPECT_EQ(best_condition.num_training_examples_with_weight(), 6);
  EXPECT_EQ(best_condition.num_pos_training_examples_without_weight(), 4);
  EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 4);
  EXPECT_EQ(best_condition.na_value(), true);

  EXPECT_EQ(FindSplitLabelClassificationFeatureNumericalCart(
                selected_examples, weights, attributes, labels,
                num_label_classes, na_replacement, min_num_obs, dt_config,
                label_distribution, -1, {}, &best_condition, &cache)
                .value(),
            SplitSearchResult::kNoBetterSplitFound);

  attributes = {1, 1, 1, 1, 1, 1};
  EXPECT_EQ(FindSplitLabelClassificationFeatureNumericalCart(
                selected_examples, weights, attributes, labels,
                num_label_classes, na_replacement, min_num_obs, dt_config,
                label_distribution, -1, {}, &best_condition, &cache)
                .value(),
            SplitSearchResult::kInvalidAttribute);
}

TEST(DecisionTree, LocalImputationForCategoricalAttribute) {
  // Small basic dataset.
  const std::vector<UnsignedExampleIdx> selected_examples = {0, 1, 2, 3, 4, 5};
  const std::vector<float> weights = {1, 1, 1, 1, 1, 1};
  std::vector<int32_t> attributes = {2, 2, 0, 1, -1, -1};
  const std::vector<int32_t> labels = {1, 1, 0, 0, 1, 0};
  const int32_t num_label_classes = 2;
  const int32_t num_attribute_classes = 8;

  // This "na_replacement" value will be ignored and replaced with
  // the most frequent item = 2.
  const int32_t na_replacement = 0;

  // Configuration.
  const UnsignedExampleIdx min_num_obs = 1;
  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.set_missing_value_policy(
      proto::DecisionTreeTrainingConfig::LOCAL_IMPUTATION);

  // Compute the label distribution.
  utils::IntegerDistributionDouble label_distribution;
  label_distribution.SetNumClasses(num_label_classes);
  for (int example_idx = 0; example_idx < selected_examples.size();
       example_idx++) {
    label_distribution.Add(labels[example_idx], weights[example_idx]);
  }

  proto::NodeCondition best_condition;
  SplitterPerThreadCache cache;
  utils::RandomEngine rnd;
  EXPECT_EQ(
      FindSplitLabelClassificationFeatureCategorical(
          selected_examples, weights, attributes, labels, num_attribute_classes,
          num_label_classes, na_replacement, min_num_obs, dt_config,
          label_distribution, -1, &rnd, &best_condition, &cache)
          .value(),
      SplitSearchResult::kBetterSplitFound);

  EXPECT_EQ(best_condition.condition().type_case(),
            proto::Condition::kContainsBitmapConditionFieldNumber);
  // The expected element map is "0011".
  EXPECT_EQ(
      best_condition.condition().contains_bitmap_condition().elements_bitmap(),
      "\003");
  EXPECT_EQ(best_condition.num_training_examples_without_weight(), 6);
  EXPECT_EQ(best_condition.num_training_examples_with_weight(), 6);
  EXPECT_EQ(best_condition.num_pos_training_examples_without_weight(), 2);
  EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 2);
  EXPECT_EQ(best_condition.na_value(), false);
  // R> entropy(c(3,3)) - 4/6*entropy(c(3,1)) - 2/6*entropy(c(2)) = 0.3182571
  EXPECT_NEAR(best_condition.split_score(), 0.3182571, 0.0001);

  EXPECT_EQ(
      FindSplitLabelClassificationFeatureCategorical(
          selected_examples, weights, attributes, labels, num_attribute_classes,
          num_label_classes, na_replacement, min_num_obs, dt_config,
          label_distribution, -1, &rnd, &best_condition, &cache)
          .value(),
      SplitSearchResult::kNoBetterSplitFound);
  LOG(INFO) << "Condition:\n" << best_condition.DebugString();

  // Since all the attributes have the same value, there are no valid splits.
  attributes = {1, 1, 1, 1, 1, 1};
  EXPECT_EQ(
      FindSplitLabelClassificationFeatureCategorical(
          selected_examples, weights, attributes, labels, num_attribute_classes,
          num_label_classes, na_replacement, min_num_obs, dt_config,
          label_distribution, -1, &rnd, &best_condition, &cache)
          .value(),
      SplitSearchResult::kInvalidAttribute);
  LOG(INFO) << "Condition:\n" << best_condition.DebugString();

  // All the attribute value are NA.
  attributes = {-1, -1, -1, -1, -1, -1};
  EXPECT_EQ(
      FindSplitLabelClassificationFeatureCategorical(
          selected_examples, weights, attributes, labels, num_attribute_classes,
          num_label_classes, na_replacement, min_num_obs, dt_config,
          label_distribution, -1, &rnd, &best_condition, &cache)
          .value(),
      SplitSearchResult::kInvalidAttribute);
  LOG(INFO) << "Condition:\n" << best_condition.DebugString();
}

TEST(DecisionTree, LocalImputationForBooleanAttribute) {
  const std::vector<UnsignedExampleIdx> selected_examples = {0, 1, 2, 3, 4, 5};
  const std::vector<float> weights = {1.f, 1.f, 1.f, 1.f, 1.f, 1.f};
  const int8_t na = dataset::VerticalDataset::BooleanColumn::kNaValue;
  std::vector<int8_t> attributes = {0, 1, 0, 0, na, na};
  const std::vector<int32_t> labels = {1, 1, 0, 0, 1, 0};
  const int32_t num_label_classes = 2;

  // This "na_replacement" value will be ignored and replaced with
  // the most frequent attribute (0).
  const bool na_replacement = true;
  const UnsignedExampleIdx min_num_obs = 1;
  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.set_missing_value_policy(
      proto::DecisionTreeTrainingConfig::LOCAL_IMPUTATION);

  utils::IntegerDistributionDouble label_distribution;
  label_distribution.SetNumClasses(num_label_classes);
  for (int example_idx = 0; example_idx < selected_examples.size();
       example_idx++) {
    label_distribution.Add(labels[example_idx], weights[example_idx]);
  }

  proto::NodeCondition best_condition;
  SplitterPerThreadCache cache;
  EXPECT_EQ(FindSplitLabelClassificationFeatureBoolean(
                selected_examples, weights, attributes, labels,
                num_label_classes, na_replacement, min_num_obs, dt_config,
                label_distribution, -1, &best_condition, &cache)
                .value(),
            SplitSearchResult::kBetterSplitFound);

  EXPECT_EQ(best_condition.condition().type_case(),
            proto::Condition::kTrueValueCondition);
  EXPECT_EQ(best_condition.num_training_examples_without_weight(), 6);
  EXPECT_EQ(best_condition.num_training_examples_with_weight(), 6);
  EXPECT_EQ(best_condition.num_pos_training_examples_without_weight(), 1);
  EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 1);
  EXPECT_EQ(best_condition.na_value(), false);

  EXPECT_EQ(FindSplitLabelClassificationFeatureBoolean(
                selected_examples, weights, attributes, labels,
                num_label_classes, na_replacement, min_num_obs, dt_config,
                label_distribution, -1, &best_condition, &cache)
                .value(),
            SplitSearchResult::kNoBetterSplitFound);

  attributes = {1, 1, 1, 1, 1, 1};
  EXPECT_EQ(FindSplitLabelClassificationFeatureBoolean(
                selected_examples, weights, attributes, labels,
                num_label_classes, na_replacement, min_num_obs, dt_config,
                label_distribution, -1, &best_condition, &cache)
                .value(),
            SplitSearchResult::kInvalidAttribute);

  // Test majority positive case.
  attributes = {1, 1, 1, 0, na, na};
  proto::NodeCondition best_condition_pos_na;
  SplitterPerThreadCache cache_pos_na;
  EXPECT_EQ(FindSplitLabelClassificationFeatureBoolean(
                selected_examples, weights, attributes, labels,
                num_label_classes, na_replacement, min_num_obs, dt_config,
                label_distribution, -1, &best_condition_pos_na, &cache_pos_na)
                .value(),
            SplitSearchResult::kBetterSplitFound);

  EXPECT_EQ(best_condition_pos_na.condition().type_case(),
            proto::Condition::kTrueValueCondition);
  EXPECT_EQ(best_condition_pos_na.num_training_examples_without_weight(), 6);
  EXPECT_EQ(best_condition_pos_na.num_training_examples_with_weight(), 6);
  EXPECT_EQ(best_condition_pos_na.num_pos_training_examples_without_weight(),
            5);
  EXPECT_EQ(best_condition_pos_na.num_pos_training_examples_with_weight(), 5);
  EXPECT_EQ(best_condition_pos_na.na_value(), true);
}

TEST(DecisionTree, GenerateRandomImputation) {
  // The test defines 4 example: 0 and 2 are valid non-na examples, 1 is an
  // example filled with na-values, and 3 is a forbidden example.

  dataset::VerticalDataset dataset;
  dataset.set_data_spec(PARSE_TEST_PROTO(
      R"pb(
        columns { type: NUMERICAL name: "a" }
        columns { type: NUMERICAL_SET name: "b" }
        columns { type: CATEGORICAL name: "d" }
        columns { type: STRING name: "h" }
        columns { type: NUMERICAL name: "non_copied" }
      )pb"));
  CHECK_OK(dataset.CreateColumnsFromDataspec());

  const dataset::proto::Example example_1 = PARSE_TEST_PROTO(
      R"pb(
        attributes { numerical: 1 }
        attributes { numerical_set: { values: 1 } }
        attributes { categorical: 1 }
        attributes { text: "riri" }
        attributes { numerical: 1 }
      )pb");
  CHECK_OK(dataset.AppendExampleWithStatus(example_1));

  const dataset::proto::Example example_2 = PARSE_TEST_PROTO(
      R"pb(
        attributes {}
        attributes {}
        attributes {}
        attributes {}
        attributes {}
      )pb");
  CHECK_OK(dataset.AppendExampleWithStatus(example_2));

  const dataset::proto::Example example_3 = PARSE_TEST_PROTO(
      R"pb(
        attributes { numerical: 2 }
        attributes { numerical_set: { values: 2 values: 3 } }
        attributes { categorical: 2 }
        attributes { text: "fifi" }
        attributes { numerical: 1 }
      )pb");
  CHECK_OK(dataset.AppendExampleWithStatus(example_3));

  const dataset::proto::Example example_4 = PARSE_TEST_PROTO(
      R"pb(
        attributes { numerical: 3 }
        attributes { numerical_set: { values: 4 values: 5 } }
        attributes { categorical: 3 }
        attributes { text: "loulou" }
        attributes { numerical: 1 }
      )pb");
  CHECK_OK(dataset.AppendExampleWithStatus(example_4));

  utils::RandomEngine rnd(1324);
  dataset::VerticalDataset imputed;
  EXPECT_OK(GenerateRandomImputation(dataset, {0, 1, 2, 3}, {0, 1, 2}, &imputed,
                                     &rnd));

  EXPECT_EQ(dataset.nrow(), 4);
  EXPECT_EQ(imputed.nrow(), 3);

  EXPECT_EQ(imputed.column(0)->nrows(), 3);
  EXPECT_EQ(imputed.column(1)->nrows(), 3);
  EXPECT_EQ(imputed.column(2)->nrows(), 3);
  EXPECT_EQ(imputed.column(3)->nrows(), 3);
  EXPECT_EQ(imputed.column(4)->nrows(), 0);

  EXPECT_TRUE((imputed
                   .MutableColumnWithCastWithStatus<
                       dataset::VerticalDataset::NumericalColumn>(0)
                   .value()
                   ->values() == std::vector<float>{1, 1, 2}) ||
              (imputed
                   .MutableColumnWithCastWithStatus<
                       dataset::VerticalDataset::NumericalColumn>(0)
                   .value()
                   ->values() == std::vector<float>{1, 2, 2}));

  EXPECT_TRUE((imputed
                   .MutableColumnWithCastWithStatus<
                       dataset::VerticalDataset::CategoricalColumn>(2)
                   .value()
                   ->values() == std::vector<int>{1, 1, 2}) ||
              (imputed
                   .MutableColumnWithCastWithStatus<
                       dataset::VerticalDataset::CategoricalColumn>(2)
                   .value()
                   ->values() == std::vector<int>{1, 2, 2}));
}

TEST(DecisionTree,
     FindSplitLabelClassificationFeatureCategoricalSetGreedyForward) {
  std::vector<UnsignedExampleIdx> selected = {0, 1, 2, 3, 4, 5, 6, 7};
  std::vector<float> weights;
  std::vector<int32_t> labels = {0, 0, 0, 0, 1, 1, 1, 1};

  // A good attribute that perfectly separate the labels.
  dataset::VerticalDataset::CategoricalSetColumn attributes_perfect;
  // Will end up in the positive set.
  attributes_perfect.AddVector({0});
  attributes_perfect.AddVector({1, 3});
  attributes_perfect.AddVector({2, 4});
  attributes_perfect.AddVector({0, 1, 4});
  // Will end up in the negative set.
  attributes_perfect.AddVector({3});
  attributes_perfect.AddVector({4});
  attributes_perfect.AddVector({3, 5});
  attributes_perfect.AddVector({4, 5});

  // A bad attribute that does not separate the labels at all. All the item
  // values are present twice for each label value.
  dataset::VerticalDataset::CategoricalSetColumn attributes_bad;
  attributes_bad.AddVector({0, 1});
  attributes_bad.AddVector({0, 1, 3});
  attributes_bad.AddVector({2, 3, 4});
  attributes_bad.AddVector({2, 4});
  attributes_bad.AddVector({0, 2, 3});
  attributes_bad.AddVector({0, 2, 4});
  attributes_bad.AddVector({1, 4});
  attributes_bad.AddVector({1, 3});

  // A pure/non-valid attribute.
  dataset::VerticalDataset::CategoricalSetColumn attributes_non_valid;
  attributes_non_valid.AddVector({1, 2});
  attributes_non_valid.AddVector({1, 2});
  attributes_non_valid.AddVector({1, 2});
  attributes_non_valid.AddVector({1, 2});
  attributes_non_valid.AddVector({1, 2});
  attributes_non_valid.AddVector({1, 2});
  attributes_non_valid.AddVector({1, 2});
  attributes_non_valid.AddVector({1, 2});

  int num_attribute_classes = 6;
  int num_label_classes = 3;
  int min_num_obs = 1;

  // Compute the label distribution.
  utils::IntegerDistributionDouble label_distribution;
  label_distribution.SetNumClasses(num_label_classes);
  for (const auto example_idx : selected) {
    label_distribution.Add(labels[example_idx]);
  }

  utils::RandomEngine rnd(1234);
  proto::NodeCondition best_condition;
  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.mutable_categorical_set_greedy_forward()->set_sampling(1.f);

  EXPECT_EQ(
      FindSplitLabelClassificationFeatureCategoricalSetGreedyForward<false>(
          selected, weights, attributes_bad, labels, num_attribute_classes,
          num_label_classes, min_num_obs, dt_config, label_distribution, -1,
          &best_condition, &rnd)
          .value(),
      SplitSearchResult::kNoBetterSplitFound);

  EXPECT_EQ(
      FindSplitLabelClassificationFeatureCategoricalSetGreedyForward<false>(
          selected, weights, attributes_non_valid, labels,
          num_attribute_classes, num_label_classes, min_num_obs, dt_config,
          label_distribution, -1, &best_condition, &rnd)
          .value(),
      SplitSearchResult::kInvalidAttribute);

  EXPECT_EQ(
      FindSplitLabelClassificationFeatureCategoricalSetGreedyForward<false>(
          selected, weights, attributes_perfect, labels, num_attribute_classes,
          num_label_classes, min_num_obs, dt_config, label_distribution, -1,
          &best_condition, &rnd)
          .value(),
      SplitSearchResult::kBetterSplitFound);

  EXPECT_EQ(best_condition.condition().type_case(),
            proto::Condition::kContainsBitmapConditionFieldNumber);
  // The expected element map is "000111".
  EXPECT_EQ(
      best_condition.condition().contains_bitmap_condition().elements_bitmap(),
      "\07");
  EXPECT_EQ(best_condition.num_training_examples_without_weight(), 8);
  EXPECT_EQ(best_condition.num_training_examples_with_weight(), 8);
  EXPECT_EQ(best_condition.num_pos_training_examples_without_weight(), 4);
  EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 4);
  EXPECT_EQ(best_condition.na_value(), false);
  // R> entropy(c(4,4)) = 0.6931472
  EXPECT_NEAR(best_condition.split_score(), 0.6931472, 0.0001);
}

TEST(DecisionTree, FindBestCategoricalSetSplitCartWithNA) {
  std::vector<UnsignedExampleIdx> selected = {0, 1, 2, 3, 4, 5, 6, 7};
  std::vector<float> weights;
  std::vector<int32_t> labels = {0, 0, 0, 0, 1, 1, 1, 1};

  // A attribute that does not perfectly separate the labels.
  dataset::VerticalDataset::CategoricalSetColumn attributes;
  // Label = 0 + put in negative split.
  attributes.AddVector({0});
  attributes.AddVector({1});
  attributes.AddVector({0, 1});
  attributes.AddNA();
  // Label = 1 + put in negative split.
  attributes.AddVector({0});
  attributes.AddNA();
  // Label = 1 + put in positive split.
  attributes.AddVector({2});
  attributes.AddVector({0, 2});

  int num_attribute_classes = 4;
  int num_label_classes = 3;
  int min_num_obs = 1;

  // Compute the label distribution.
  utils::IntegerDistributionDouble label_distribution;
  label_distribution.SetNumClasses(num_label_classes);
  for (const auto example_idx : selected) {
    label_distribution.Add(labels[example_idx]);
  }

  utils::RandomEngine rnd(1234);
  proto::NodeCondition best_condition;
  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.mutable_categorical_set_greedy_forward()->set_sampling(1.f);

  EXPECT_EQ(
      FindSplitLabelClassificationFeatureCategoricalSetGreedyForward<false>(
          selected, weights, attributes, labels, num_attribute_classes,
          num_label_classes, min_num_obs, dt_config, label_distribution, -1,
          &best_condition, &rnd)
          .value(),
      SplitSearchResult::kBetterSplitFound);

  EXPECT_EQ(best_condition.condition().type_case(),
            proto::Condition::kContainsBitmapConditionFieldNumber);
  // The expected element map is "0010" + padding.
  EXPECT_EQ(
      best_condition.condition().contains_bitmap_condition().elements_bitmap(),
      "\02");
  EXPECT_EQ(best_condition.num_training_examples_without_weight(), 8);
  EXPECT_EQ(best_condition.num_training_examples_with_weight(), 8);
  EXPECT_EQ(best_condition.num_pos_training_examples_without_weight(), 2);
  EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 2);
  EXPECT_EQ(best_condition.na_value(), false);
  // R> entropy(c(4,4)) - 6/8 * entropy(c(4,2)) = 0.2157616
  EXPECT_NEAR(best_condition.split_score(), 0.2157616, 0.0001);
}

TEST(
    DecisionTree,
    FindSplitLabelClassificationFeatureCategoricalSetGreedyForwardMaxIterations) {
  std::vector<UnsignedExampleIdx> selected = {0, 1, 2, 3, 4, 5, 6, 7};
  std::vector<float> weights;
  std::vector<int32_t> labels = {0, 0, 0, 0, 1, 1, 1, 1};

  // A good attribute that can perfectly separate the labels if max_iterations
  // is not limited.
  // The order is: First, add 0, then 1, then 2 (as attribute values are not
  // shuffled).
  dataset::VerticalDataset::CategoricalSetColumn attributes_perfect;
  attributes_perfect.AddVector({0});
  attributes_perfect.AddVector({1, 3});
  attributes_perfect.AddVector({2, 4});
  attributes_perfect.AddVector({0, 1, 4});
  attributes_perfect.AddVector({3});
  attributes_perfect.AddVector({4});
  attributes_perfect.AddVector({3, 5});
  attributes_perfect.AddVector({4, 5});

  int num_attribute_classes = 6;
  int num_label_classes = 3;
  int min_num_obs = 1;

  // Compute the label distribution.
  utils::IntegerDistributionDouble label_distribution;
  label_distribution.SetNumClasses(num_label_classes);
  for (const auto example_idx : selected) {
    label_distribution.Add(labels[example_idx]);
  }

  utils::RandomEngine rnd(1234);
  proto::NodeCondition best_condition;
  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.mutable_categorical_set_greedy_forward()->set_sampling(1.f);
  dt_config.mutable_categorical_set_greedy_forward()->set_max_selected_items(1);

  EXPECT_EQ(
      FindSplitLabelClassificationFeatureCategoricalSetGreedyForward<false>(
          selected, weights, attributes_perfect, labels, num_attribute_classes,
          num_label_classes, min_num_obs, dt_config, label_distribution, -1,
          &best_condition, &rnd)
          .value(),
      SplitSearchResult::kBetterSplitFound);

  EXPECT_EQ(best_condition.condition().type_case(),
            proto::Condition::kContainsBitmapConditionFieldNumber);
  // The expected element map is "000001".
  EXPECT_EQ(
      best_condition.condition().contains_bitmap_condition().elements_bitmap(),
      "\01");
  EXPECT_EQ(best_condition.num_training_examples_without_weight(), 8);
  EXPECT_EQ(best_condition.num_training_examples_with_weight(), 8);
  EXPECT_EQ(best_condition.num_pos_training_examples_without_weight(), 2);
  EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 2);
  EXPECT_EQ(best_condition.na_value(), false);
  // R> entropy(c(4,4)) - 6/8 * entropy(c(4,2)) = 0.2157616
  EXPECT_NEAR(best_condition.split_score(), 0.2157616, 0.0001);
}

TEST(DecisionTree,
     FindSplitLabelClassificationFeatureCategoricalSetGreedyForwardWeighted) {
  std::vector<UnsignedExampleIdx> selected{0, 1, 2, 3, 4, 5, 6, 7};
  std::vector<float> weights{1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f};
  std::vector<int32_t> labels{0, 0, 0, 0, 1, 1, 1, 1};

  // A good attribute that perfectly separate the labels.
  dataset::VerticalDataset::CategoricalSetColumn attributes_perfect;
  // Will end up in the positive set.
  attributes_perfect.AddVector({0});
  attributes_perfect.AddVector({1, 3});
  attributes_perfect.AddVector({2, 4});
  attributes_perfect.AddVector({0, 1, 4});
  // Will end up in the negative set.
  attributes_perfect.AddVector({3});
  attributes_perfect.AddVector({4});
  attributes_perfect.AddVector({3, 5});
  attributes_perfect.AddVector({4, 5});

  int num_attribute_classes = 6;
  int num_label_classes = 3;
  int min_num_obs = 1;

  // Compute the label distribution.
  utils::IntegerDistributionDouble label_distribution;
  label_distribution.SetNumClasses(num_label_classes);
  for (const auto example_idx : selected) {
    label_distribution.Add(labels[example_idx], weights[example_idx]);
  }

  utils::RandomEngine rnd(1234);
  proto::NodeCondition best_condition;
  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.mutable_categorical_set_greedy_forward()->set_sampling(1.f);

  EXPECT_EQ(
      FindSplitLabelClassificationFeatureCategoricalSetGreedyForward<true>(
          selected, weights, attributes_perfect, labels, num_attribute_classes,
          num_label_classes, min_num_obs, dt_config, label_distribution, -1,
          &best_condition, &rnd)
          .value(),
      SplitSearchResult::kBetterSplitFound);

  EXPECT_EQ(best_condition.condition().type_case(),
            proto::Condition::kContainsBitmapConditionFieldNumber);
  // The expected element map is "000111".
  EXPECT_EQ(
      best_condition.condition().contains_bitmap_condition().elements_bitmap(),
      "\07");
  EXPECT_EQ(best_condition.num_training_examples_without_weight(), 8);
  EXPECT_EQ(best_condition.num_training_examples_with_weight(), 36);
  EXPECT_EQ(best_condition.num_pos_training_examples_without_weight(), 4);
  EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 10);
  EXPECT_EQ(best_condition.na_value(), false);
  // R> entropy(c(10,26)) = 0.590842247
  EXPECT_NEAR(best_condition.split_score(), 0.590842247, 0.0001);
}

TYPED_TEST(FindBestSplitTest, FindBestCategoricalSetSplitCartForRegression) {
  // List of selected examples.
  std::vector<UnsignedExampleIdx> selected = {0, 1, 2, 3, 4, 5, 6, 7};
  // Uniform weights.
  std::vector<float> weights;
  if constexpr (TestFixture::kWeighted) {
    weights = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f};
  }
  // Example labels. Ultimately, we want the first 4 examples to be in one
  // child, and the 4 other in the other.
  std::vector<float> labels_v1 = {1, 2, 3, 4, 11, 12, 13, 14};
  std::vector<float> labels_v2 = {1, 3, 4, 2, 13, 12, 11, 14};

  // A good attribute that perfectly separates the labels.
  // We would want the split to be "attribute \intersect {0,1,2} is empty".
  //
  // In the case of label_v1 because of the greedy selection, item 5 will be
  // selected first. Therefore the condition will be "attribute \intersect {5}
  // is empty".
  //
  // In the case of label_v2, the item 0 will be selected first, leading to the
  // best possible outcome.
  dataset::VerticalDataset::CategoricalSetColumn attributes_perfect;

  // Will end up in the positive set.
  attributes_perfect.AddVector({0});
  attributes_perfect.AddVector({1, 3});
  attributes_perfect.AddVector({2, 4});
  attributes_perfect.AddVector({0, 1, 4});
  // Will end up in the negative set.
  attributes_perfect.AddVector({3});
  attributes_perfect.AddVector({4});
  attributes_perfect.AddVector({3, 5});
  attributes_perfect.AddVector({4, 5});

  // A pure/non-valid attribute.
  dataset::VerticalDataset::CategoricalSetColumn attributes_non_valid;
  attributes_non_valid.AddVector({1, 2});
  attributes_non_valid.AddVector({1, 2});
  attributes_non_valid.AddVector({1, 2});
  attributes_non_valid.AddVector({1, 2});
  attributes_non_valid.AddVector({1, 2});
  attributes_non_valid.AddVector({1, 2});
  attributes_non_valid.AddVector({1, 2});
  attributes_non_valid.AddVector({1, 2});

  int num_attribute_classes = 6;
  int min_num_obs = 1;

  // Compute the label distribution.
  utils::NormalDistributionDouble label_distribution_v1;
  for (const auto example_idx : selected) {
    if constexpr (TestFixture::kWeighted) {
      label_distribution_v1.Add(labels_v1[example_idx], weights[example_idx]);
    } else {
      label_distribution_v1.Add(labels_v1[example_idx]);
    }
  }

  utils::NormalDistributionDouble label_distribution_v2;
  for (const auto example_idx : selected) {
    if constexpr (TestFixture::kWeighted) {
      label_distribution_v2.Add(labels_v2[example_idx], weights[example_idx]);
    } else {
      label_distribution_v2.Add(labels_v2[example_idx]);
    }
  }

  utils::RandomEngine rnd(1234);
  proto::NodeCondition best_condition;
  SplitterPerThreadCache cache;
  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.mutable_categorical_set_greedy_forward()->set_sampling(1.f);

  EXPECT_EQ(FindSplitLabelRegressionFeatureCategoricalSetGreedyForward<
                TestFixture::kWeighted>(
                selected, weights, attributes_non_valid, labels_v1,
                num_attribute_classes, min_num_obs, dt_config,
                label_distribution_v1, -1, &best_condition, &cache, &rnd)
                .value(),
            SplitSearchResult::kInvalidAttribute);

  EXPECT_EQ(FindSplitLabelRegressionFeatureCategoricalSetGreedyForward<
                TestFixture::kWeighted>(
                selected, weights, attributes_perfect, labels_v1,
                num_attribute_classes, min_num_obs, dt_config,
                label_distribution_v1, -1, &best_condition, &cache, &rnd)
                .value(),
            SplitSearchResult::kBetterSplitFound);

  EXPECT_EQ(best_condition.condition().type_case(),
            proto::Condition::kContainsBitmapConditionFieldNumber);
  // The expected element map is "100000" (32).
  EXPECT_EQ(
      best_condition.condition().contains_bitmap_condition().elements_bitmap(),
      " ");
  EXPECT_EQ(best_condition.num_training_examples_without_weight(), 8);
  EXPECT_EQ(best_condition.num_pos_training_examples_without_weight(), 2);
  if constexpr (TestFixture::kWeighted) {
    EXPECT_EQ(best_condition.num_training_examples_with_weight(), 36);
    EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 15);
    EXPECT_EQ(best_condition.na_value(), false);
    // Same split as unweighted, verified with numpy
    EXPECT_NEAR(best_condition.split_score(), 8.9174, 0.0001);
  } else {
    EXPECT_EQ(best_condition.num_training_examples_with_weight(), 8);
    EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 2);
    EXPECT_EQ(best_condition.na_value(), false);
    // R>  var(c(1,2,3,4,11,12,13,14)) - (var(c(1,2,3,4,11,12)) * (6/8) +
    // var(c(13,14)) * (2/8)) = 12
    // With "var" the variance.
    EXPECT_NEAR(best_condition.split_score(), 12., 0.0001);
  }

  proto::NodeCondition best_condition_v2;
  EXPECT_EQ(FindSplitLabelRegressionFeatureCategoricalSetGreedyForward<
                TestFixture::kWeighted>(
                selected, weights, attributes_perfect, labels_v2,
                num_attribute_classes, min_num_obs, dt_config,
                label_distribution_v2, -1, &best_condition_v2, &cache, &rnd)
                .value(),
            SplitSearchResult::kBetterSplitFound);

  EXPECT_EQ(best_condition_v2.condition().type_case(),
            proto::Condition::kContainsBitmapConditionFieldNumber);
  // The expected element map is "000111".
  EXPECT_EQ(best_condition_v2.condition()
                .contains_bitmap_condition()
                .elements_bitmap(),
            "\x07");
  EXPECT_EQ(best_condition_v2.num_training_examples_without_weight(), 8);
  EXPECT_EQ(best_condition_v2.num_pos_training_examples_without_weight(), 4);
  if constexpr (TestFixture::kWeighted) {
    EXPECT_EQ(best_condition_v2.num_training_examples_with_weight(), 36);
    EXPECT_EQ(best_condition_v2.num_pos_training_examples_with_weight(), 10);
    EXPECT_EQ(best_condition_v2.na_value(), false);
    // Same split as unweighted, score verified with numpy.
    EXPECT_NEAR(best_condition_v2.split_score(), 19.4188, 0.0001);
  } else {
    EXPECT_EQ(best_condition_v2.num_training_examples_with_weight(), 8);
    EXPECT_EQ(best_condition_v2.num_pos_training_examples_with_weight(), 4);
    EXPECT_EQ(best_condition_v2.na_value(), false);
    // R>   var(c(1,2,3,4,11,12,13,14)) - (var(c(1,2,3,4)) * (4/8) +
    // var(c(11,12,13,14)) * (4/8)) = 25
    // With "var" the variance (not the sampling variance).
    EXPECT_NEAR(best_condition_v2.split_score(), 25., 0.0001);
  }
}

TEST(FindBestSplitTest,
     FindBestCategoricalSetSplitCartForRegressionMaxIterations) {
  std::vector<UnsignedExampleIdx> selected = {0, 1, 2, 3, 4, 5, 6, 7};
  // The global optimal split separates the first 4 examples from the remaining
  // ones.
  std::vector<float> labels = {1, 3, 4, 2, 13, 12, 11, 14};

  // The attribute values. The greedy forward algorithm first adds attribute
  // values 0, then 1 and finally 2. This test stops after adding attribute
  // value 1 since max_iterations=2.
  dataset::VerticalDataset::CategoricalSetColumn attributes;

  // Will end up in the positive set.
  attributes.AddVector({0});
  attributes.AddVector({1, 3});
  attributes.AddVector({2, 4});
  attributes.AddVector({0, 1, 4});
  // Will end up in the negative set.
  attributes.AddVector({3});
  attributes.AddVector({4});
  attributes.AddVector({3, 5});
  attributes.AddVector({4, 5});

  int num_attribute_classes = 6;
  int min_num_obs = 1;

  // Compute the label distribution.
  utils::NormalDistributionDouble label_distribution;
  for (const auto example_idx : selected) {
    label_distribution.Add(labels[example_idx]);
  }

  utils::RandomEngine rnd(1234);
  proto::NodeCondition best_condition;
  SplitterPerThreadCache cache;
  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.mutable_categorical_set_greedy_forward()->set_sampling(1.f);
  dt_config.mutable_categorical_set_greedy_forward()->set_max_selected_items(2);

  EXPECT_EQ(
      FindSplitLabelRegressionFeatureCategoricalSetGreedyForward<false>(
          selected, {}, attributes, labels, num_attribute_classes, min_num_obs,
          dt_config, label_distribution, -1, &best_condition, &cache, &rnd)
          .value(),
      SplitSearchResult::kBetterSplitFound);

  EXPECT_EQ(best_condition.condition().type_case(),
            proto::Condition::kContainsBitmapConditionFieldNumber);
  // The expected element map is "000011".
  EXPECT_EQ(
      best_condition.condition().contains_bitmap_condition().elements_bitmap(),
      "\x03");
  EXPECT_EQ(best_condition.num_training_examples_without_weight(), 8);
  EXPECT_EQ(best_condition.num_pos_training_examples_without_weight(), 3);
  EXPECT_EQ(best_condition.num_training_examples_with_weight(), 8);
  EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 3);
  EXPECT_EQ(best_condition.na_value(), false);
  // R>   var(c(1,2,3,4,11,12,13,14)) - (var(c(1,2,3)) * (3/8) +
  // var(c(4,11,12,13,14)) * (5/8)) = 18.15
  // With "var" the variance (not the sampling variance).
  EXPECT_NEAR(best_condition.split_score(), 18.15, 0.0001);
}

TEST(DecisionTree, MaskItemsForCategoricalForSetGreedySelection) {
  utils::RandomEngine random;

  proto::DecisionTreeTrainingConfig dt_config;
  int32_t num_attribute_classes = 5;
  std::vector<UnsignedExampleIdx> selected_examples = {0, 1, 2, 3, 4};
  std::vector<int64_t> count_examples_without_weights_by_attribute_class = {
      0,  // Pure
      5,  // Pure
      1,  // Candidate
      2,  // Candidate
      3   // Candidate
  };

  dt_config.mutable_categorical_set_greedy_forward()->set_sampling(1.f);
  {
    std::vector<bool> candidate_attributes_bitmap(num_attribute_classes, true);
    std::vector<int> candidate_attributes_list;
    internal::
        MaskPureSampledOrPrunedAttributeValuesForCategoricalSetGreedySelection(
            dt_config, num_attribute_classes, selected_examples,
            count_examples_without_weights_by_attribute_class,
            &candidate_attributes_bitmap, &candidate_attributes_list, &random);
    // All the candidate items are selected.
    EXPECT_EQ(candidate_attributes_bitmap,
              std::vector<bool>({false, false, true, true, true}));
    EXPECT_EQ(candidate_attributes_list, std::vector<int>({2, 3, 4}));
  }

  dt_config.mutable_categorical_set_greedy_forward()->set_sampling(0.f);
  {
    std::vector<bool> candidate_attributes_bitmap(num_attribute_classes, true);
    std::vector<int> candidate_attributes_list;
    internal::
        MaskPureSampledOrPrunedAttributeValuesForCategoricalSetGreedySelection(
            dt_config, num_attribute_classes, selected_examples,
            count_examples_without_weights_by_attribute_class,
            &candidate_attributes_bitmap, &candidate_attributes_list, &random);
    // None of the items are selected.
    EXPECT_EQ(candidate_attributes_bitmap,
              std::vector<bool>({false, false, false, false, false}));
    EXPECT_EQ(candidate_attributes_list, std::vector<int>());
  }

  dt_config.mutable_categorical_set_greedy_forward()->set_sampling(1.f);
  dt_config.mutable_categorical_set_greedy_forward()->set_max_num_items(
      4);  // The first 4 items.
  {
    std::vector<bool> candidate_attributes_bitmap(num_attribute_classes, true);
    std::vector<int> candidate_attributes_list;
    internal::
        MaskPureSampledOrPrunedAttributeValuesForCategoricalSetGreedySelection(
            dt_config, num_attribute_classes, selected_examples,
            count_examples_without_weights_by_attribute_class,
            &candidate_attributes_bitmap, &candidate_attributes_list, &random);
    // The last candidate item is not selected.
    EXPECT_EQ(candidate_attributes_bitmap,
              std::vector<bool>({false, false, true, true, false}));
    EXPECT_EQ(candidate_attributes_list, std::vector<int>({2, 3}));
  }

  dt_config.mutable_categorical_set_greedy_forward()->set_max_num_items(-1);
  dt_config.mutable_categorical_set_greedy_forward()->set_min_item_frequency(
      2);  // Item present in at least 2 examples and not-present in at least 2
  // examples.
  {
    std::vector<bool> candidate_attributes_bitmap(num_attribute_classes, true);
    std::vector<int> candidate_attributes_list;
    internal::
        MaskPureSampledOrPrunedAttributeValuesForCategoricalSetGreedySelection(
            dt_config, num_attribute_classes, selected_examples,
            count_examples_without_weights_by_attribute_class,
            &candidate_attributes_bitmap, &candidate_attributes_list, &random);
    EXPECT_EQ(candidate_attributes_bitmap,
              std::vector<bool>({false, false, false, true, true}));
    EXPECT_EQ(candidate_attributes_list, std::vector<int>({3, 4}));
  }
}

TEST(DecisionTree, GenHistogramBins) {
  const std::vector<float> attributes = {0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 10};
  const float min_value = 0;
  const float max_value = 10;
  const int num_bins = 1000;

  utils::RandomEngine random;
  const auto bins_random =
      internal::GenHistogramBins(proto::NumericalSplit::HISTOGRAM_RANDOM,
                                 num_bins, attributes, min_value, max_value,
                                 &random)
          .value();
  const auto bins_equal_width =
      internal::GenHistogramBins(proto::NumericalSplit::HISTOGRAM_EQUAL_WIDTH,
                                 num_bins, attributes, min_value, max_value,
                                 &random)
          .value();

  for (const auto& bins : {
           bins_random,
           bins_equal_width
       }) {
    EXPECT_EQ(bins.size(), num_bins);
    EXPECT_GE(*std::min_element(bins.begin(), bins.end()), min_value);
    EXPECT_LE(*std::max_element(bins.begin(), bins.end()), max_value);
  }

  // Near the middle.
  EXPECT_NEAR(bins_random[num_bins / 2], 5.f, 0.5f);
  // Near the middle.
  EXPECT_NEAR(bins_equal_width[num_bins / 2], 5.f, 0.5f);
}

TEST(DecisionTree, FindBestConditionConcurrentManager_NoFeatures) {
  dataset::VerticalDataset dataset;
  utils::RandomEngine random(1234);
  std::vector<UnsignedExampleIdx> selected_examples;
  std::vector<float> weights;
  model::proto::TrainingConfig config;
  model::proto::TrainingConfigLinking config_link;
  proto::DecisionTreeTrainingConfig dt_config;
  proto::Node parent;
  InternalTrainConfig internal_config;
  const int num_threads = 2;
  FakeLabelStats label_stats;
  PerThreadCache cache;

  proto::NodeCondition best_condition;

  auto split_finder_processor = std::make_unique<SplitterFinderStreamProcessor>(
      "SplitFinder", num_threads,
      FakeFindBestConditionConcurrentConsumerMultiplicative);
  split_finder_processor->StartWorkers();
  internal_config.split_finder_processor = split_finder_processor.get();

  // Test case: Features are valid and scores are based on feature id, but
  // current best node has a high score.
  random.seed(1234);
  best_condition.set_split_score(1000.f);

  bool result = FindBestConditionConcurrentManager(
                    dataset, selected_examples, weights, config, config_link,
                    dt_config, parent, internal_config, label_stats, {},
                    &best_condition, &random, &cache)
                    .value();

  EXPECT_FALSE(result);
}

TEST(DecisionTree, FindBestConditionConcurrentManager_AlwaysInvalid) {
  dataset::VerticalDataset dataset;
  utils::RandomEngine random(1234);
  std::vector<UnsignedExampleIdx> selected_examples;
  std::vector<float> weights;
  model::proto::TrainingConfig config;
  model::proto::TrainingConfigLinking config_link;
  for (int i = 0; i < 20; i++) {
    config_link.add_features(i);
  }
  proto::DecisionTreeTrainingConfig dt_config;
  proto::Node parent;
  InternalTrainConfig internal_config;
  const int num_threads = 2;
  FakeLabelStats label_stats;
  PerThreadCache cache;

  proto::NodeCondition best_condition;

  auto split_finder_processor = std::make_unique<SplitterFinderStreamProcessor>(
      "SplitFinder", num_threads,
      FakeFindBestConditionConcurrentConsumerAlwaysInvalid);
  split_finder_processor->StartWorkers();
  internal_config.split_finder_processor = split_finder_processor.get();

  // Test case: All features are invalid.
  best_condition.set_split_score(0.f);
  bool result = FindBestConditionConcurrentManager(
                    dataset, selected_examples, weights, config, config_link,
                    dt_config, parent, internal_config, label_stats, {},
                    &best_condition, &random, &cache)
                    .value();

  EXPECT_EQ(cache.splitter_cache_list.size(), 2);
  EXPECT_EQ(cache.durable_response_list.size(), 20);
  EXPECT_FALSE(result);
}

TEST(DecisionTree, FindBestConditionConcurrentManager_Multiplicative) {
  dataset::VerticalDataset dataset;
  utils::RandomEngine random(1234);
  std::vector<UnsignedExampleIdx> selected_examples;
  std::vector<float> weights;
  model::proto::TrainingConfig config;
  model::proto::TrainingConfigLinking config_link;
  for (int i = 0; i < 20; i++) {
    config_link.add_features(i);
  }
  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.set_num_candidate_attributes(-1);
  proto::Node parent;
  InternalTrainConfig internal_config;
  const int num_threads = 2;
  FakeLabelStats label_stats;
  PerThreadCache cache;

  proto::NodeCondition best_condition;

  auto split_finder_processor = std::make_unique<SplitterFinderStreamProcessor>(
      "SplitFinder", num_threads,
      FakeFindBestConditionConcurrentConsumerMultiplicative);
  split_finder_processor->StartWorkers();
  internal_config.split_finder_processor = split_finder_processor.get();

  // Test case: Features are valid and scores are based on feature id, but
  // current best node has a high score.
  random.seed(1234);
  best_condition.set_split_score(1000.f);
  bool result = FindBestConditionConcurrentManager(
                    dataset, selected_examples, weights, config, config_link,
                    dt_config, parent, internal_config, label_stats, {},
                    &best_condition, &random, &cache)
                    .value();

  EXPECT_FALSE(result);

  // Test case: Features are valid and scores are based on feature id.
  random.seed(1234);
  best_condition.set_split_score(0.f);
  result = FindBestConditionConcurrentManager(
               dataset, selected_examples, weights, config, config_link,
               dt_config, parent, internal_config, label_stats, {},
               &best_condition, &random, &cache)
               .value();

  EXPECT_TRUE(result);

  EXPECT_NEAR(best_condition.split_score(), 190.f, 0.001);
}

TEST(DecisionTree, FindBestConditionConcurrentManager_Alternate) {
  dataset::VerticalDataset dataset;
  utils::RandomEngine random(1234);
  std::vector<UnsignedExampleIdx> selected_examples;
  std::vector<float> weights;
  model::proto::TrainingConfig config;
  model::proto::TrainingConfigLinking config_link;
  for (int i = 0; i < 20; i++) {
    config_link.add_features(i);
  }
  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.set_num_candidate_attributes(-1);
  proto::Node parent;
  InternalTrainConfig internal_config;
  const int num_threads = 2;
  FakeLabelStats label_stats;
  PerThreadCache cache;

  proto::NodeCondition best_condition;

  auto split_finder_processor = std::make_unique<SplitterFinderStreamProcessor>(
      "SplitFinder", num_threads,
      FakeFindBestConditionConcurrentConsumerAlternate);
  split_finder_processor->StartWorkers();
  internal_config.split_finder_processor = split_finder_processor.get();

  // Test case: Features alternate between valid and invalid.
  random.seed(1234);
  best_condition.set_split_score(0.f);
  bool result = FindBestConditionConcurrentManager(
                    dataset, selected_examples, weights, config, config_link,
                    dt_config, parent, internal_config, label_stats, {},
                    &best_condition, &random, &cache)
                    .value();

  EXPECT_TRUE(result);
  EXPECT_NEAR(best_condition.split_score(), 190.f, 0.001);
}

TEST(DecisionTree, FindBestConditionConcurrentManagerScaled) {
  dataset::VerticalDataset dataset;
  utils::RandomEngine random(4321);
  std::vector<UnsignedExampleIdx> selected_examples;
  std::vector<float> weights;
  model::proto::TrainingConfig config;
  model::proto::TrainingConfigLinking config_link;
  for (int i = 0; i < 100; i++) {
    config_link.add_features(i);
  }
  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.set_num_candidate_attributes(-1);
  proto::Node parent;
  InternalTrainConfig internal_config;
  const int num_threads = 10;
  FakeLabelStats label_stats{};
  PerThreadCache cache;

  proto::NodeCondition best_condition;

  auto split_finder_processor = std::make_unique<SplitterFinderStreamProcessor>(
      "SplitFinder", num_threads,
      FakeFindBestConditionConcurrentConsumerAlternate);
  split_finder_processor->StartWorkers();
  internal_config.split_finder_processor = split_finder_processor.get();

  // Test case: Features alternate between valid and invalid, and processed in
  // reverse order.
  best_condition.set_split_score(1000.f);
  bool result = FindBestConditionConcurrentManager(
                    dataset, selected_examples, weights, config, config_link,
                    dt_config, parent, internal_config, label_stats, {},
                    &best_condition, &random, &cache)
                    .value();

  EXPECT_EQ(cache.splitter_cache_list.size(), 10);
  EXPECT_EQ(cache.durable_response_list.size(), 100);
  EXPECT_FALSE(result);

  random.seed(4321);
  best_condition.set_split_score(0.f);
  result = FindBestConditionConcurrentManager(
               dataset, selected_examples, weights, config, config_link,
               dt_config, parent, internal_config, label_stats, {},
               &best_condition, &random, &cache)
               .value();
  EXPECT_TRUE(result);
  EXPECT_NEAR(best_condition.split_score(), 990.f, 0.001);
}

TEST(DecisionTree, GenericHyperParameterCategorical) {
  // Ensure the parameter is defined.
  model::proto::GenericHyperParameterSpecification hparam_def;
  EXPECT_OK(GetGenericHyperParameterSpecification({}, &hparam_def));
  EXPECT_FALSE(std::find_if(hparam_def.fields().begin(),
                            hparam_def.fields().end(), [](const auto& field) {
                              return field.first == kHParamCategoricalAlgorithm;
                            }) == hparam_def.fields().end());

  model::proto::GenericHyperParameters hparams;
  auto* field = hparams.add_fields();
  field->set_name(kHParamCategoricalAlgorithm);
  field->mutable_value()->set_categorical(kCategoricalAlgorithmRandom);

  proto::DecisionTreeTrainingConfig dt_config;
  EXPECT_FALSE(dt_config.categorical().has_random());

  absl::flat_hash_set<std::string> consumed_hparams;
  utils::GenericHyperParameterConsumer generic_hyper_params(hparams);
  EXPECT_OK(
      SetHyperParameters(&consumed_hparams, &dt_config, &generic_hyper_params));
  EXPECT_TRUE(dt_config.categorical().has_random());
}

TEST(DecisionTree, GenericHyperParameterMutualExclusive) {
  // Ensure the parameter is defined.
  model::proto::GenericHyperParameterSpecification hparam_def;
  EXPECT_OK(GetGenericHyperParameterSpecification({}, &hparam_def));

  for (const auto& field : hparam_def.fields()) {
    if (field.second.has_mutual_exclusive()) {
      bool is_default = field.second.mutual_exclusive().is_default();
      const auto& other_parameters =
          field.second.mutual_exclusive().other_parameters();
      for (const auto& other_parameter : other_parameters) {
        auto other_param_it =
            std::find_if(hparam_def.fields().begin(), hparam_def.fields().end(),
                         [other_parameter](const auto& field) {
                           return other_parameter == field.first;
                         });
        EXPECT_FALSE(other_param_it == hparam_def.fields().end());
        EXPECT_THAT(
            other_param_it->second.mutual_exclusive().other_parameters(),
            testing::Contains(field.first));
        if (is_default) {
          EXPECT_FALSE(other_param_it->second.mutual_exclusive().is_default());
        }
      }
    }
  }
}

TEST(DecisionTree, FindBestNumericalDiscretizedSplitCartBase) {
  const std::vector<UnsignedExampleIdx> selected_examples = {0, 1, 2, 3};
  const std::vector<float> weights(selected_examples.size(), 1.f);

  const int num_binds = 6;
  // The best split is on the right size of the bin[1].
  std::vector<dataset::DiscretizedNumericalIndex> attributes = {0, 1, 4, 5};
  const std::vector<int32_t> labels = {0, 0, 1, 1};
  const int32_t num_label_classes = 2;

  proto::DecisionTreeTrainingConfig dt_config;
  utils::IntegerDistributionDouble label_distribution;
  label_distribution.SetNumClasses(num_label_classes);
  for (const auto example_idx : selected_examples) {
    label_distribution.Add(labels[example_idx], weights[example_idx]);
  }
  proto::NodeCondition best_condition;
  SplitterPerThreadCache cache;
  EXPECT_EQ(FindSplitLabelClassificationFeatureDiscretizedNumericalCart(
                selected_examples, weights, attributes, num_binds, labels,
                num_label_classes, /*na_replacement=*/0, /*min_num_obs=*/1,
                dt_config, label_distribution, -1, &best_condition, &cache)
                .value(),
            SplitSearchResult::kBetterSplitFound);

  // The equivalent threshold values are in [2,4]. We take the center.
  EXPECT_EQ(
      best_condition.condition().discretized_higher_condition().threshold(), 3);
  EXPECT_EQ(best_condition.num_training_examples_without_weight(), 4);
  EXPECT_EQ(best_condition.num_training_examples_with_weight(), 4);
  EXPECT_EQ(best_condition.num_pos_training_examples_without_weight(), 2);
  EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 2);
  EXPECT_EQ(best_condition.na_value(), false);
}

TEST(UpliftCategoricalLabelDistribution, Base) {
  UpliftLabelDistribution dist;

  dist.InitializeAndClearCategoricalOutcome(
      /*num_unique_values_in_treatments_column=*/3,
      /*num_unique_in_outcomes_column=*/3);

  // Empty dist.
  EXPECT_EQ(dist.num_examples(), 0);
  EXPECT_EQ(dist.MinNumExamplesPerTreatment(), 0);
  EXPECT_EQ(dist.UpliftSplitScore(
                proto::DecisionTreeTrainingConfig::Uplift::EUCLIDEAN_DISTANCE),
            0);
  EXPECT_EQ(dist.UpliftSplitScore(
                proto::DecisionTreeTrainingConfig::Uplift::KULLBACK_LEIBLER),
            0);
  EXPECT_EQ(dist.UpliftSplitScore(
                proto::DecisionTreeTrainingConfig::Uplift::CHI_SQUARED),
            0);

  dist.AddCategoricalOutcome(/*outcome_value=*/2, /*treatment_value=*/2,
                             /*weight=*/1.f);
  dist.AddCategoricalOutcome(/*outcome_value=*/2, /*treatment_value=*/2,
                             /*weight=*/1.f);
  dist.AddCategoricalOutcome(/*outcome_value=*/2, /*treatment_value=*/1,
                             /*weight=*/1.f);
  dist.AddCategoricalOutcome(/*outcome_value=*/1, /*treatment_value=*/1,
                             /*weight=*/1.f);

  EXPECT_EQ(dist.num_examples(), 4);
  EXPECT_EQ(dist.MinNumExamplesPerTreatment(), 2);
  EXPECT_EQ(dist.MeanOutcomePerTreatment(0), 0.5);
  EXPECT_EQ(dist.MeanOutcomePerTreatment(1), 1.0);
  EXPECT_EQ(dist.UpliftLeaf(), 0.5);
  EXPECT_EQ(dist.UpliftSplitScore(
                proto::DecisionTreeTrainingConfig::Uplift::EUCLIDEAN_DISTANCE),
            0.5 * 0.5);
  EXPECT_EQ(dist.UpliftSplitScore(
                proto::DecisionTreeTrainingConfig::Uplift::KULLBACK_LEIBLER),
            std::log(2));
  EXPECT_EQ(dist.UpliftSplitScore(
                proto::DecisionTreeTrainingConfig::Uplift::CHI_SQUARED),
            (1.0 - 0.5) * (1.0 - 0.5) / 0.5);

  UpliftLabelDistribution dist2;
  dist2.InitializeAndClearLike(dist);

  // Empty dist.
  EXPECT_EQ(dist2.num_examples(), 0);

  dist2.Add(dist);
  EXPECT_EQ(dist2.num_examples(), 4);
  EXPECT_EQ(dist2.MinNumExamplesPerTreatment(), 2);
  EXPECT_EQ(dist2.MeanOutcomePerTreatment(0), 0.5);
  EXPECT_EQ(dist2.MeanOutcomePerTreatment(1), 1.0);
  EXPECT_EQ(dist2.UpliftLeaf(), 0.5);
  EXPECT_EQ(dist2.UpliftSplitScore(
                proto::DecisionTreeTrainingConfig::Uplift::EUCLIDEAN_DISTANCE),
            0.5 * 0.5);
  EXPECT_EQ(dist.UpliftSplitScore(
                proto::DecisionTreeTrainingConfig::Uplift::KULLBACK_LEIBLER),
            std::log(2));
  EXPECT_EQ(dist.UpliftSplitScore(
                proto::DecisionTreeTrainingConfig::Uplift::CHI_SQUARED),
            (1.0 - 0.5) * (1.0 - 0.5) / 0.5);

  // Empty dist.
  dist2.Sub(dist);
  EXPECT_EQ(dist2.num_examples(), 0);
}

TEST(UpliftCategoricalLabelDistribution, FromToLeafProto) {
  decision_tree::proto::NodeUpliftOutput source_leaf_proto =
      PARSE_TEST_PROTO(R"pb(
        sum_weights: 4
        sum_weights_per_treatment: 2
        sum_weights_per_treatment: 2
        sum_weights_per_treatment_and_outcome: 1
        sum_weights_per_treatment_and_outcome: 2
        num_examples_per_treatment: 2
        num_examples_per_treatment: 2
      )pb");
  UpliftLabelDistribution dist;
  dist.ImportSetFromLeafProto(source_leaf_proto);

  EXPECT_EQ(dist.num_examples(), 4);
  EXPECT_EQ(dist.MinNumExamplesPerTreatment(), 2);
  EXPECT_EQ(dist.MeanOutcomePerTreatment(0), 0.5);
  EXPECT_EQ(dist.MeanOutcomePerTreatment(1), 1.0);
  EXPECT_EQ(dist.UpliftLeaf(), 0.5);
  EXPECT_EQ(dist.UpliftSplitScore(
                proto::DecisionTreeTrainingConfig::Uplift::EUCLIDEAN_DISTANCE),
            0.5 * 0.5);

  decision_tree::proto::NodeUpliftOutput extracted_leaf_proto;
  dist.ExportToLeafProto(&extracted_leaf_proto);
  decision_tree::proto::NodeUpliftOutput expected_extracted_leaf_proto =
      PARSE_TEST_PROTO(R"pb(
        # Same as before.
        sum_weights: 4
        sum_weights_per_treatment: 2
        sum_weights_per_treatment: 2
        sum_weights_per_treatment_and_outcome: 1
        sum_weights_per_treatment_and_outcome: 2
        num_examples_per_treatment: 2
        num_examples_per_treatment: 2

        # Extra field.
        treatment_effect: 0.5
      )pb");
  EXPECT_THAT(extracted_leaf_proto, EqualsProto(expected_extracted_leaf_proto));
}

TEST(DecisionTree, FindBestSplitNumericalFeatureTaskCategoricalUplift) {
  const int num_examples = 8;
  std::vector<UnsignedExampleIdx> selected_examples(num_examples);
  std::iota(selected_examples.begin(), selected_examples.end(), 0);
  const std::vector<float> weights(num_examples, 1.f);

  std::vector<float> attributes = {1, 2, 3, 4, 5, 6, 7, 8};
  const std::vector<int32_t> outcomes = {1, 1, 1, 1, 1, 2, 1, 2};
  const std::vector<int32_t> treatments = {1, 2, 1, 2, 1, 2, 1, 2};

  const int32_t num_outcome_classes = 2 + 1;
  const int32_t num_treatment_classes = 2 + 1;

  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.mutable_uplift()->set_min_examples_in_treatment(1);
  // EUCLIDEAN_DISTANCE is the only split score that handle natively the
  // distance between pure distributions.
  dt_config.mutable_uplift()->set_split_score(
      proto::DecisionTreeTrainingConfig::Uplift::EUCLIDEAN_DISTANCE);
  dt_config.mutable_internal()->set_sorting_strategy(
      proto::DecisionTreeTrainingConfig::Internal::IN_NODE);

  CategoricalUpliftLabelStats label_stats(outcomes, num_outcome_classes,
                                          treatments, num_treatment_classes);

  auto& label_dist = label_stats.label_distribution;
  label_dist.InitializeAndClearCategoricalOutcome(num_outcome_classes,
                                                  num_treatment_classes);

  for (const auto example_idx : selected_examples) {
    label_dist.AddCategoricalOutcome(
        outcomes[example_idx], treatments[example_idx], weights[example_idx]);
  }

  proto::NodeCondition best_condition;
  SplitterPerThreadCache cache;
  EXPECT_EQ(FindSplitLabelUpliftCategoricalFeatureNumericalCart(
                selected_examples, weights, attributes, label_stats,
                /*na_replacement=*/2.5,
                /*min_num_obs=*/1, dt_config, -1, {}, &best_condition, &cache)
                .value(),
            SplitSearchResult::kBetterSplitFound);

  EXPECT_EQ(best_condition.condition().higher_condition().threshold(), 4.5f);
  EXPECT_EQ(best_condition.num_training_examples_without_weight(), 8);
  EXPECT_EQ(best_condition.num_training_examples_with_weight(), 8);
  EXPECT_EQ(best_condition.num_pos_training_examples_without_weight(), 4);
  EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 4);
  EXPECT_EQ(best_condition.na_value(), false);
  EXPECT_NEAR(best_condition.split_score(), 1.f * 0.5f + 0.f * 0.5f - 0.25f,
              0.0001);
}

TEST(DecisionTree, FindBestSplitCategoricalFeatureTaskCategoricalUplift) {
  const int num_examples = 8;
  std::vector<UnsignedExampleIdx> selected_examples(num_examples);
  std::iota(selected_examples.begin(), selected_examples.end(), 0);
  const std::vector<float> weights(num_examples, 1.f);

  // The values {1,4} or {2,4} are discriminative.
  // 4 is always positive, and 3 is always negative.
  std::vector<int32_t> attributes = {1, 2, 1, 2, 3, 4, 3, 4};
  const std::vector<int32_t> treatments = {1, 2, 1, 2, 1, 2, 1, 2};
  const std::vector<int32_t> outcomes = {1, 1, 1, 1, 2, 2, 2, 2};

  const int32_t num_attribute_classes = 4 + 1;
  const int32_t num_outcome_classes = 2 + 1;
  const int32_t num_treatment_classes = 2 + 1;

  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.mutable_uplift()->set_min_examples_in_treatment(1);
  // EUCLIDEAN_DISTANCE is the only split score that handle natively the
  // distance between pure distributions.
  dt_config.mutable_uplift()->set_split_score(
      proto::DecisionTreeTrainingConfig::Uplift::EUCLIDEAN_DISTANCE);
  dt_config.mutable_internal()->set_sorting_strategy(
      proto::DecisionTreeTrainingConfig::Internal::IN_NODE);

  CategoricalUpliftLabelStats label_stats(outcomes, num_outcome_classes,
                                          treatments, num_treatment_classes);

  auto& label_dist = label_stats.label_distribution;
  label_dist.InitializeAndClearCategoricalOutcome(num_outcome_classes,
                                                  num_treatment_classes);

  for (const auto example_idx : selected_examples) {
    label_dist.AddCategoricalOutcome(
        outcomes[example_idx], treatments[example_idx], weights[example_idx]);
  }

  proto::NodeCondition best_condition;
  SplitterPerThreadCache cache;
  utils::RandomEngine random;
  EXPECT_EQ(FindSplitLabelUpliftCategoricalFeatureCategorical(
                selected_examples, weights, attributes, label_stats,
                num_attribute_classes,
                /*na_replacement=*/0,
                /*min_num_obs=*/1, dt_config, -1, {}, &best_condition, &cache,
                &random)
                .value(),
            SplitSearchResult::kBetterSplitFound);

  EXPECT_EQ(best_condition.num_training_examples_without_weight(), 8);
  EXPECT_EQ(best_condition.num_training_examples_with_weight(), 8);
  EXPECT_EQ(best_condition.num_pos_training_examples_without_weight(), 4);
  EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 4);
  // Both the splits of attribute values [neg={3,2}, pos={1,4}] and [pos={3,1},
  // neg={2,4}] are equivalent and acceptable.
  EXPECT_NEAR(best_condition.split_score(), 1.f, 0.0001);
}

// Test the splitter with the replacement of missing outcome by the parent
// outcome.
TEST(DecisionTree,
     FindBestSplitCategoricalFeatureTaskCategoricalUpliftParentImputation) {
  const int num_examples = 8;
  std::vector<UnsignedExampleIdx> selected_examples(num_examples);
  std::iota(selected_examples.begin(), selected_examples.end(), 0);
  const std::vector<float> weights(num_examples, 1.f);

  // The values  {1,4} or {2,4} are discriminative.
  // 4 is always positive, and 3 is always negative.
  std::vector<int32_t> attributes = {1, 2, 1, 2, 3, 4, 3, 4};
  const std::vector<int32_t> treatments = {1, 2, 1, 2, 1, 2, 1, 2};
  const std::vector<int32_t> outcomes = {1, 1, 1, 1, 2, 2, 2, 2};

  const int32_t num_attribute_classes = 4 + /*out-of-vocabulary*/ 1;
  const int32_t num_outcome_classes = 2 + /*out-of-vocabulary*/ 1;
  const int32_t num_treatment_classes = 2 + /*out-of-vocabulary*/ 1;

  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.mutable_uplift()->set_min_examples_in_treatment(1);
  // EUCLIDEAN_DISTANCE is the only split score that natively handles the
  // distance between pure distributions.
  dt_config.mutable_uplift()->set_split_score(
      proto::DecisionTreeTrainingConfig::Uplift::EUCLIDEAN_DISTANCE);
  dt_config.mutable_internal()->set_sorting_strategy(
      proto::DecisionTreeTrainingConfig::Internal::IN_NODE);
  dt_config.mutable_uplift()->set_empty_bucket__ordering(
      proto::DecisionTreeTrainingConfig::Uplift::PARENT_OUTCOME);

  CategoricalUpliftLabelStats label_stats(outcomes, num_outcome_classes,
                                          treatments, num_treatment_classes);

  auto& label_dist = label_stats.label_distribution;
  label_dist.InitializeAndClearCategoricalOutcome(num_outcome_classes,
                                                  num_treatment_classes);

  for (const auto example_idx : selected_examples) {
    label_dist.AddCategoricalOutcome(
        outcomes[example_idx], treatments[example_idx], weights[example_idx]);
  }

  proto::NodeCondition best_condition;
  SplitterPerThreadCache cache;
  utils::RandomEngine random;
  EXPECT_EQ(FindSplitLabelUpliftCategoricalFeatureCategorical(
                selected_examples, weights, attributes, label_stats,
                num_attribute_classes,
                /*na_replacement=*/0,
                /*min_num_obs=*/1, dt_config, -1, {}, &best_condition, &cache,
                &random)
                .value(),
            SplitSearchResult::kBetterSplitFound);

  EXPECT_EQ(best_condition.num_training_examples_without_weight(), 8);
  EXPECT_EQ(best_condition.num_training_examples_with_weight(), 8);
  EXPECT_EQ(best_condition.num_pos_training_examples_without_weight(), 4);
  EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 4);
  // Both the splits of attribute values [neg={3,2}, pos={1,4}] and [pos={3,1},
  // neg={2,4}] are equivalent and acceptable.
  EXPECT_NEAR(best_condition.split_score(), 1.f, 0.0001);
}

// Tests that the minimum number of examples per treatment constraint works.
TEST(DecisionTree, MinNumExamplePerTreatment) {
  const int num_examples = 8;
  std::vector<UnsignedExampleIdx> selected_examples(num_examples);
  std::iota(selected_examples.begin(), selected_examples.end(), 0);
  const std::vector<float> weights(num_examples, 1.f);

  // The best splits would be >=1.5 or >=3.5. However, those splits are not
  // valid as they don't satisfy a min number of examples per treatment = 2
  // constraint.
  std::vector<float> attributes = {1, 1, 2, 2, 3, 3, 4, 4};
  const std::vector<int32_t> treatments = {1, 2, 1, 2, 1, 2, 1, 2};
  const std::vector<int32_t> outcomes = {1, 2, 1, 1, 2, 2, 1, 2};

  const int32_t num_outcome_classes = 2 + 1;
  const int32_t num_treatment_classes = 2 + 1;

  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.mutable_uplift()->set_split_score(
      proto::DecisionTreeTrainingConfig::Uplift::EUCLIDEAN_DISTANCE);
  dt_config.mutable_internal()->set_sorting_strategy(
      proto::DecisionTreeTrainingConfig::Internal::IN_NODE);

  CategoricalUpliftLabelStats label_stats(outcomes, num_outcome_classes,
                                          treatments, num_treatment_classes);

  auto& label_dist = label_stats.label_distribution;
  label_dist.InitializeAndClearCategoricalOutcome(num_outcome_classes,
                                                  num_treatment_classes);

  for (const auto example_idx : selected_examples) {
    label_dist.AddCategoricalOutcome(
        outcomes[example_idx], treatments[example_idx], weights[example_idx]);
  }

  // Without constraints, a split is found.
  {
    dt_config.mutable_uplift()->set_min_examples_in_treatment(1);

    proto::NodeCondition best_condition;
    SplitterPerThreadCache cache;
    EXPECT_EQ(FindSplitLabelUpliftCategoricalFeatureNumericalCart(
                  selected_examples, weights, attributes, label_stats,
                  /*na_replacement=*/2.5,
                  /*min_num_obs=*/1, dt_config, -1, {}, &best_condition, &cache)
                  .value(),
              SplitSearchResult::kBetterSplitFound);
  }

  // With constraints, no split is found.
  {
    dt_config.mutable_uplift()->set_min_examples_in_treatment(2);

    proto::NodeCondition best_condition;
    SplitterPerThreadCache cache;
    EXPECT_EQ(FindSplitLabelUpliftCategoricalFeatureNumericalCart(
                  selected_examples, weights, attributes, label_stats,
                  /*na_replacement=*/2.5,
                  /*min_num_obs=*/1, dt_config, -1, {}, &best_condition, &cache)
                  .value(),
              SplitSearchResult::kNoBetterSplitFound);
  }
}

TEST(DecisionTree, NumPosTrainingExamplesLocalGrowth) {
  const std::string ds_typed_path =
      absl::StrCat("csv:", file::JoinPath(DatasetDir(), "adult.csv"));
  dataset::proto::DataSpecification data_spec;
  dataset::proto::DataSpecificationGuide guide;
  dataset::CreateDataSpec(ds_typed_path, false, guide, &data_spec);

  dataset::VerticalDataset train_dataset;
  ASSERT_OK(LoadVerticalDataset(ds_typed_path, data_spec, &train_dataset));

  std::vector<UnsignedExampleIdx> selected_examples(train_dataset.nrow());
  std::iota(selected_examples.begin(), selected_examples.end(), 0);

  const std::vector<float> weights(train_dataset.nrow(), 1.f);

  model::proto::TrainingConfig config;
  config.set_task(model::proto::Task::CLASSIFICATION);
  config.set_label("income");
  config.add_features(".*");

  const model::proto::DeploymentConfig deployment;

  model::proto::TrainingConfigLinking config_link;
  ASSERT_OK(
      AbstractLearner::LinkTrainingConfig(config, data_spec, &config_link));

  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.mutable_growing_strategy_local();

  utils::RandomEngine random;
  DecisionTree dt;
  ASSERT_OK(Train(train_dataset, selected_examples, config, config_link,
                  dt_config, deployment, weights, &random, &dt, {}));
  ASSERT_TRUE(dt.root().node().has_num_pos_training_examples_without_weight());
}

TEST(DecisionTree, NumPosTrainingExamplesGlobalGrowth) {
  const std::string ds_typed_path =
      absl::StrCat("csv:", file::JoinPath(DatasetDir(), "adult.csv"));
  dataset::proto::DataSpecification data_spec;
  dataset::proto::DataSpecificationGuide guide;
  dataset::CreateDataSpec(ds_typed_path, false, guide, &data_spec);

  dataset::VerticalDataset train_dataset;
  ASSERT_OK(LoadVerticalDataset(ds_typed_path, data_spec, &train_dataset));

  std::vector<UnsignedExampleIdx> selected_examples(train_dataset.nrow());
  std::iota(selected_examples.begin(), selected_examples.end(), 0);

  const std::vector<float> weights(train_dataset.nrow(), 1.f);

  model::proto::TrainingConfig config;
  config.set_task(model::proto::Task::CLASSIFICATION);
  config.set_label("income");
  config.add_features(".*");

  const model::proto::DeploymentConfig deployment;

  model::proto::TrainingConfigLinking config_link;
  ASSERT_OK(
      AbstractLearner::LinkTrainingConfig(config, data_spec, &config_link));

  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.set_internal_error_on_wrong_splitter_statistics(true);
  dt_config.mutable_growing_strategy_best_first_global();

  utils::RandomEngine random;
  DecisionTree dt;
  ASSERT_OK(Train(train_dataset, selected_examples, config, config_link,
                  dt_config, deployment, weights, &random, &dt, {}));
  ASSERT_TRUE(dt.root().node().has_num_pos_training_examples_without_weight());
}

TEST(Monotonic, FindSplitLabelHessianRegressionFeatureNumericalCart) {
  std::vector<float> weights;
  const std::vector<UnsignedExampleIdx> selected_examples{0, 1, 2, 3};
  const std::vector<float> attributes{1, 2, 3, 4};
  const std::vector<float> gradients{-10, -10, 10, 10};
  const std::vector<float> hessians{1, 1, 1, 1};

  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.mutable_internal()->set_sorting_strategy(
      proto::DecisionTreeTrainingConfig::Internal::IN_NODE);
  const double sum_gradient =
      std::accumulate(gradients.begin(), gradients.end(), 0.);
  const double sum_hessian =
      std::accumulate(hessians.begin(), hessians.end(), 0.);
  const double sum_weights = selected_examples.size();

  proto::NodeCondition best_condition;
  SplitterPerThreadCache cache;
  EXPECT_EQ(FindSplitLabelHessianRegressionFeatureNumericalCart<false>(
                selected_examples, weights, attributes, gradients, hessians, 2,
                1, dt_config, sum_gradient, sum_hessian, sum_weights, -1, {},
                {}, 0, &best_condition, &cache)
                .value(),
            SplitSearchResult::kBetterSplitFound);

  EXPECT_EQ(best_condition.condition().higher_condition().threshold(), 2.5f);
  EXPECT_EQ(best_condition.num_training_examples_without_weight(), 4);
  EXPECT_EQ(best_condition.num_pos_training_examples_without_weight(), 2);
  EXPECT_EQ(best_condition.na_value(), false);
  EXPECT_EQ(best_condition.num_training_examples_with_weight(), 4);
  EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 2);
  EXPECT_NEAR(best_condition.split_score(), (10 * 10 * 4) / 4.0,
              TEST_PRECISION);
}

TEST(Monotonic,
     FindSplitLabelHessianRegressionFeatureNumericalCartWithRangeConstraint) {
  std::vector<float> weights;
  const std::vector<UnsignedExampleIdx> selected_examples{0, 1, 2, 3};
  const std::vector<float> attributes{1, 2, 3, 4};
  const std::vector<float> gradients{-10, -10, 10, 10};
  const std::vector<float> hessians{1, 1, 1, 1};
  const NodeConstraints constraints = {
      .min_max_output = NodeConstraints::MinMax{.min = -5, .max = 5}};

  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.mutable_internal()->set_sorting_strategy(
      proto::DecisionTreeTrainingConfig::Internal::IN_NODE);
  const double sum_gradient =
      std::accumulate(gradients.begin(), gradients.end(), 0.);
  const double sum_hessian =
      std::accumulate(hessians.begin(), hessians.end(), 0.);
  const double sum_weights = selected_examples.size();

  proto::NodeCondition best_condition;
  SplitterPerThreadCache cache;
  EXPECT_EQ(FindSplitLabelHessianRegressionFeatureNumericalCart<false>(
                selected_examples, weights, attributes, gradients, hessians, 2,
                1, dt_config, sum_gradient, sum_hessian, sum_weights, -1, {},
                constraints, 0, &best_condition, &cache)
                .value(),
            SplitSearchResult::kBetterSplitFound);

  EXPECT_EQ(best_condition.condition().higher_condition().threshold(), 2.5f);
  EXPECT_EQ(best_condition.num_training_examples_without_weight(), 4);
  EXPECT_EQ(best_condition.num_pos_training_examples_without_weight(), 2);
  EXPECT_EQ(best_condition.na_value(), false);
  EXPECT_EQ(best_condition.num_training_examples_with_weight(), 4);
  EXPECT_EQ(best_condition.num_pos_training_examples_with_weight(), 2);
  EXPECT_NEAR(best_condition.split_score(), 300.0 / 4.0, TEST_PRECISION);
}

TEST(
    Monotonic,
    FindSplitLabelHessianRegressionFeatureNumericalCartWithMonotonicConstraint) {
  std::vector<float> weights;
  const std::vector<UnsignedExampleIdx> selected_examples{0, 1, 2};
  const std::vector<float> attributes{1, 2, 3};
  const std::vector<float> gradients{-1, 1, -10};
  const std::vector<float> hessians{1, 1, 1};

  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.mutable_internal()->set_sorting_strategy(
      proto::DecisionTreeTrainingConfig::Internal::IN_NODE);
  const double sum_gradient =
      std::accumulate(gradients.begin(), gradients.end(), 0.);
  const double sum_hessian =
      std::accumulate(hessians.begin(), hessians.end(), 0.);
  const double sum_weights = selected_examples.size();

  proto::NodeCondition best_condition;
  SplitterPerThreadCache cache;
  EXPECT_EQ(FindSplitLabelHessianRegressionFeatureNumericalCart<false>(
                selected_examples, weights, attributes, gradients, hessians, 2,
                1, dt_config, sum_gradient, sum_hessian, sum_weights, -1, {},
                {}, 1, &best_condition, &cache)
                .value(),
            SplitSearchResult::kInvalidAttribute);
}

TEST(Hessian,
     FindSplitLabelHessianRegressionFeatureNumericalCartMinSumHessianInLeaf) {
  std::vector<float> weights;
  const std::vector<UnsignedExampleIdx> selected_examples{0, 1, 2, 3};
  const std::vector<float> attributes{1, 2, 3, 4};
  const std::vector<float> gradients{-10, -10, 10, 10};
  const std::vector<float> hessians{1, 1, 1, 1};

  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.mutable_internal()->set_sorting_strategy(
      proto::DecisionTreeTrainingConfig::Internal::IN_NODE);
  const double sum_gradient =
      std::accumulate(gradients.begin(), gradients.end(), 0.);
  const double sum_hessian =
      std::accumulate(hessians.begin(), hessians.end(), 0.);
  const double sum_weights = selected_examples.size();

  // Split is at 2.5: Left has sum_hessian = 2, Right has sum_hessian = 2.
  {
    // min_sum_hessian_in_leaf = 1.5 <= 2.0 -> split found.
    InternalTrainConfig internal_config;
    internal_config.min_sum_hessian_in_leaf = 1.5;
    proto::NodeCondition best_condition;
    SplitterPerThreadCache cache;
    EXPECT_EQ(FindSplitLabelHessianRegressionFeatureNumericalCart<false>(
                  selected_examples, weights, attributes, gradients, hessians,
                  /*na_replacement=*/2, /*min_num_obs=*/1, dt_config,
                  sum_gradient, sum_hessian, sum_weights, -1, internal_config,
                  {}, 0, &best_condition, &cache)
                  .value(),
              SplitSearchResult::kBetterSplitFound);
  }
  {
    // min_sum_hessian_in_leaf = 2.5 > 2.0 -> split rejected.
    InternalTrainConfig internal_config;
    internal_config.min_sum_hessian_in_leaf = 2.5;
    proto::NodeCondition best_condition;
    SplitterPerThreadCache cache;
    EXPECT_EQ(FindSplitLabelHessianRegressionFeatureNumericalCart<false>(
                  selected_examples, weights, attributes, gradients, hessians,
                  /*na_replacement=*/2, /*min_num_obs=*/1, dt_config,
                  sum_gradient, sum_hessian, sum_weights, -1, internal_config,
                  {}, 0, &best_condition, &cache)
                  .value(),
              SplitSearchResult::kInvalidAttribute);
  }
}

TEST(Hessian, FindSplitLabelHessianRegressionFeatureNumericalCartWeighted) {
  // Same data as above, but with (small) example weights. The parent
  // statistics are weighted (as computed by SetLeafValueWithNewtonRaphsonStep).
  const std::vector<float> weights{0.01f, 0.01f, 0.01f, 0.01f};
  const std::vector<UnsignedExampleIdx> selected_examples{0, 1, 2, 3};
  const std::vector<float> attributes{1, 2, 3, 4};
  const std::vector<float> gradients{-10, -10, 10, 10};
  const std::vector<float> hessians{1, 1, 1, 1};

  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.mutable_internal()->set_sorting_strategy(
      proto::DecisionTreeTrainingConfig::Internal::IN_NODE);
  double sum_gradient = 0, sum_hessian = 0, sum_weights = 0;
  for (int i = 0; i < 4; i++) {
    sum_gradient += weights[i] * gradients[i];
    sum_hessian += weights[i] * hessians[i];
    sum_weights += weights[i];
  }

  {
    // Expected split at 2.5. Each child: |sum_g| = 0.2, sum_h = 0.02.
    InternalTrainConfig internal_config;
    proto::NodeCondition best_condition;
    SplitterPerThreadCache cache;
    EXPECT_EQ(FindSplitLabelHessianRegressionFeatureNumericalCart<true>(
                  selected_examples, weights, attributes, gradients, hessians,
                  /*na_replacement=*/2, /*min_num_obs=*/1, dt_config,
                  sum_gradient, sum_hessian, sum_weights, -1, internal_config,
                  {}, 0, &best_condition, &cache)
                  .value(),
              SplitSearchResult::kBetterSplitFound);
    EXPECT_EQ(best_condition.condition().higher_condition().threshold(), 2.5f);
    EXPECT_NEAR(best_condition.split_score(), (2 * 0.2 * 0.2 / 0.02) / 0.04,
                1e-3);
  }
  {
    // min_sum_hessian_in_leaf = 0.01 <= 0.02 -> split found.
    InternalTrainConfig internal_config;
    internal_config.min_sum_hessian_in_leaf = 0.01;
    proto::NodeCondition best_condition;
    SplitterPerThreadCache cache;
    EXPECT_EQ(FindSplitLabelHessianRegressionFeatureNumericalCart<true>(
                  selected_examples, weights, attributes, gradients, hessians,
                  /*na_replacement=*/2, /*min_num_obs=*/1, dt_config,
                  sum_gradient, sum_hessian, sum_weights, -1, internal_config,
                  {}, 0, &best_condition, &cache)
                  .value(),
              SplitSearchResult::kBetterSplitFound);
  }
}

TEST(Hessian,
     FindSplitLabelHessianRegressionFeatureDiscretizedNumericalCartWeighted) {
  // Non-uniform example weights. The parent statistics are weighted (as
  // computed by SetLeafValueWithNewtonRaphsonStep).
  const std::vector<float> weights{0.01f, 0.03f, 0.02f, 0.02f};
  const std::vector<UnsignedExampleIdx> selected_examples{0, 1, 2, 3};
  const std::vector<dataset::DiscretizedNumericalIndex> attributes{0, 1, 2, 3};
  const std::vector<float> gradients{-10, -10, 10, 10};
  const std::vector<float> hessians{1, 1, 1, 1};

  proto::DecisionTreeTrainingConfig dt_config;
  double sum_gradient = 0, sum_hessian = 0, sum_weights = 0;
  for (int i = 0; i < 4; i++) {
    sum_gradient += weights[i] * gradients[i];
    sum_hessian += weights[i] * hessians[i];
    sum_weights += weights[i];
  }

  // Best split between bins 1 and 2. Each child: |sum_g| = 0.4, sum_h = 0.04.
  InternalTrainConfig internal_config;
  internal_config.min_sum_hessian_in_leaf = 0.01;
  proto::NodeCondition best_condition;
  SplitterPerThreadCache cache;
  EXPECT_EQ(
      FindSplitLabelHessianRegressionFeatureDiscretizedNumericalCart<true>(
          selected_examples, weights, attributes, /*num_bins=*/4, gradients,
          hessians, /*na_replacement=*/0, /*min_num_obs=*/1, dt_config,
          sum_gradient, sum_hessian, sum_weights, -1, internal_config, {}, 0,
          &best_condition, &cache)
          .value(),
      SplitSearchResult::kBetterSplitFound);
  EXPECT_EQ(
      best_condition.condition().discretized_higher_condition().threshold(), 2);
  EXPECT_NEAR(best_condition.split_score(), (2 * 0.4 * 0.4 / 0.04) / 0.08,
              1e-3);
  EXPECT_NEAR(best_condition.num_pos_training_examples_with_weight(), 0.04,
              1e-6);
}

TEST(Hessian,
     FindSplitLabelHessianRegressionFeatureNumericalCartWithAsymmetricHessian) {
  std::vector<float> weights;
  const std::vector<UnsignedExampleIdx> selected_examples{0, 1, 2, 3};
  const std::vector<float> attributes{1, 2, 3, 4};
  const std::vector<float> gradients{-10, -10, 10, 10};
  const std::vector<float> hessians{1, 1, 5, 5};

  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.mutable_internal()->set_sorting_strategy(
      proto::DecisionTreeTrainingConfig::Internal::IN_NODE);
  const double sum_gradient =
      std::accumulate(gradients.begin(), gradients.end(), 0.);
  const double sum_hessian =
      std::accumulate(hessians.begin(), hessians.end(), 0.);
  const double sum_weights = selected_examples.size();

  // Split is at 2.5: Left has sum_hessian = 2, Right has sum_hessian = 10.
  {
    // min_sum_hessian_in_leaf = 3.0: Left violates (2 < 3.0), so split
    // rejected.
    InternalTrainConfig internal_config;
    internal_config.min_sum_hessian_in_leaf = 3.0;
    proto::NodeCondition best_condition;
    SplitterPerThreadCache cache;
    EXPECT_EQ(FindSplitLabelHessianRegressionFeatureNumericalCart<false>(
                  selected_examples, weights, attributes, gradients, hessians,
                  /*na_replacement=*/0, /*min_num_obs=*/2, dt_config,
                  sum_gradient, sum_hessian, sum_weights, -1, internal_config,
                  {}, 0, &best_condition, &cache)
                  .value(),
              SplitSearchResult::kInvalidAttribute);
  }
  {
    // min_sum_hessian_in_leaf = 2.0: Both satisfy (2 >= 2.0, 10 >= 2.0).
    InternalTrainConfig internal_config;
    internal_config.min_sum_hessian_in_leaf = 2.0;
    proto::NodeCondition best_condition;
    SplitterPerThreadCache cache;
    EXPECT_EQ(FindSplitLabelHessianRegressionFeatureNumericalCart<false>(
                  selected_examples, weights, attributes, gradients, hessians,
                  /*na_replacement=*/0, /*min_num_obs=*/2, dt_config,
                  sum_gradient, sum_hessian, sum_weights, -1, internal_config,
                  {}, 0, &best_condition, &cache)
                  .value(),
              SplitSearchResult::kBetterSplitFound);
  }
}

struct GenericHyperParameterTestDef {
  std::vector<std::string> keys;
  std::string generic_param;
  std::string dt_proto;
};
class GenericHyperParameterTest
    : public testing::TestWithParam<GenericHyperParameterTestDef> {};

TEST_P(GenericHyperParameterTest, Generic) {
  const auto& keys = GetParam().keys;
  model::proto::GenericHyperParameters generic_param =
      PARSE_TEST_PROTO(GetParam().generic_param);
  proto::DecisionTreeTrainingConfig expected_dt_proto =
      PARSE_TEST_PROTO(GetParam().dt_proto);

  // The generic hyper-parameter is defined.
  model::proto::GenericHyperParameterSpecification hparam_def;
  EXPECT_OK(GetGenericHyperParameterSpecification({}, &hparam_def));
  for (const auto& key : keys) {
    EXPECT_FALSE(
        std::find_if(hparam_def.fields().begin(), hparam_def.fields().end(),
                     [&](const auto& field) { return field.first == key; }) ==
        hparam_def.fields().end());
  }

  proto::DecisionTreeTrainingConfig dt_config;
  absl::flat_hash_set<std::string> consumed_hparams;
  utils::GenericHyperParameterConsumer consumer(generic_param);
  EXPECT_OK(SetHyperParameters(&consumed_hparams, &dt_config, &consumer));
  EXPECT_THAT(dt_config, EqualsProto(expected_dt_proto));
}

INSTANTIATE_TEST_SUITE_P(
    MhldOblique, GenericHyperParameterTest,
    testing::Values(
        GenericHyperParameterTestDef{
            {"split_axis"},
            "fields{name:'split_axis' value {categorical: 'MHLD_OBLIQUE'}}",
            "mhld_oblique_split {}"},
        GenericHyperParameterTestDef{
            {"split_axis", "mhld_oblique_max_num_attributes"},
            "fields{name:'split_axis' value {categorical: 'MHLD_OBLIQUE'}} "
            "fields{name:'mhld_oblique_max_num_attributes' value {integer: 5}}",
            "mhld_oblique_split { max_num_attributes: 5}"},
        GenericHyperParameterTestDef{
            {"split_axis", "mhld_oblique_max_num_attributes"},
            "fields{name:'split_axis' value {categorical: 'MHLD_OBLIQUE'}} "
            "fields{name:'mhld_oblique_sample_attributes' value {categorical: "
            "'true'}}",
            "mhld_oblique_split { sample_attributes: true}"}));

TEST(DecisionTree, LabelHessianNumericalBucketFillerFinalizeClamping) {
  std::vector<float> empty_gradients;
  std::vector<float> empty_hessians;
  std::vector<float> empty_weights;

  LabelHessianNumericalBucket</*weighted=*/false>::Filler filler(
      empty_gradients, empty_hessians, empty_weights, /*hessian_l1=*/0.0,
      /*hessian_l2=*/0.0);

  LabelHessianNumericalBucket</*weighted=*/false> bucket;
  bucket.content.sum_gradient = 1.0f;
  bucket.content.sum_hessian = 0.0001f;

  filler.Finalize(&bucket);

  // Expected priority:
  // clamped_hessian = max(0.0001, 0.001) = 0.001
  // priority = 1.0 / 0.001 = 1000.0
  EXPECT_NEAR(bucket.priority, 1000.0f, 1e-5f);
}

// Data for the "hessian bucket precision" tests below: one large bucket (value
// 0) and one small bucket (value 1). With float bucket sums, the hessian of the
// large bucket drifts by ~850 (relative error ~0.4%), which exceeds the total
// hessian of the small bucket (5). Since the positive side of the split is
// computed as (parent total) - (bucket sums), this used to produce a negative
// hessian for the small bucket and an inflated split score.
struct HessianBucketPrecisionData {
  static constexpr UnsignedExampleIdx kNumLarge = 2'599'950;
  static constexpr UnsignedExampleIdx kNumSmall = 50;
  static constexpr float kGradientLarge = -0.05f;
  static constexpr float kHessianLarge = 0.0736f;
  static constexpr float kGradientSmall = 0.5f;
  static constexpr float kHessianSmall = 0.1f;

  HessianBucketPrecisionData() {
    const UnsignedExampleIdx num_examples = kNumLarge + kNumSmall;
    selected_examples.resize(num_examples);
    gradients.resize(num_examples);
    hessians.resize(num_examples);
    bucket.resize(num_examples);
    for (UnsignedExampleIdx i = 0; i < num_examples; i++) {
      const bool is_large = i < kNumLarge;
      selected_examples[i] = i;
      gradients[i] = is_large ? kGradientLarge : kGradientSmall;
      hessians[i] = is_large ? kHessianLarge : kHessianSmall;
      bucket[i] = is_large ? 0 : 1;
      // The parent statistics are accumulated in double (as done by
      // SetLeafValueWithNewtonRaphsonStep).
      sum_gradient += gradients[i];
      sum_hessian += hessians[i];
    }
    sum_weights = num_examples;
  }

  // Exact per-unit-weight score of the split {large bucket} vs {small bucket}
  // (no regularization, parent score not subtracted).
  static double ExpectedScore() {
    const double g_large = kNumLarge * static_cast<double>(kGradientLarge);
    const double h_large = kNumLarge * static_cast<double>(kHessianLarge);
    const double g_small = kNumSmall * static_cast<double>(kGradientSmall);
    const double h_small = kNumSmall * static_cast<double>(kHessianSmall);
    return (g_large * g_large / h_large + g_small * g_small / h_small) /
           static_cast<double>(kNumLarge + kNumSmall);
  }

  std::vector<UnsignedExampleIdx> selected_examples;
  std::vector<float> gradients;
  std::vector<float> hessians;
  std::vector<int> bucket;
  double sum_gradient = 0;
  double sum_hessian = 0;
  double sum_weights = 0;
};

TEST(Hessian, DiscretizedNumericalLargeBucketPrecision) {
  const HessianBucketPrecisionData data;
  const std::vector<dataset::DiscretizedNumericalIndex> attributes(
      data.bucket.begin(), data.bucket.end());
  const std::vector<float> weights;

  proto::DecisionTreeTrainingConfig dt_config;
  InternalTrainConfig internal_config;
  proto::NodeCondition best_condition;
  SplitterPerThreadCache cache;
  EXPECT_EQ(
      FindSplitLabelHessianRegressionFeatureDiscretizedNumericalCart<false>(
          data.selected_examples, weights, attributes, /*num_bins=*/2,
          data.gradients, data.hessians, /*na_replacement=*/0,
          /*min_num_obs=*/1, dt_config, data.sum_gradient, data.sum_hessian,
          data.sum_weights, -1, internal_config, {}, 0, &best_condition, &cache)
          .value(),
      SplitSearchResult::kBetterSplitFound);
  EXPECT_EQ(
      best_condition.condition().discretized_higher_condition().threshold(), 1);
  EXPECT_EQ(best_condition.num_pos_training_examples_without_weight(),
            int64_t{HessianBucketPrecisionData::kNumSmall});
  // ~0.034015. With float bucket sums, the score was ~3846.
  EXPECT_NEAR(best_condition.split_score(),
              HessianBucketPrecisionData::ExpectedScore(), 1e-7);
}

TEST(Hessian, CategoricalLargeBucketPrecision) {
  const HessianBucketPrecisionData data;
  const std::vector<int32_t> attributes(data.bucket.begin(), data.bucket.end());
  const std::vector<float> weights;

  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.mutable_categorical()->mutable_cart();
  InternalTrainConfig internal_config;
  proto::NodeCondition best_condition;
  SplitterPerThreadCache cache;
  utils::RandomEngine random;
  EXPECT_EQ(FindSplitLabelHessianRegressionFeatureCategorical<false>(
                data.selected_examples, weights, attributes, data.gradients,
                data.hessians, /*num_attribute_classes=*/2,
                /*na_replacement=*/0, /*min_num_obs=*/1, dt_config,
                data.sum_gradient, data.sum_hessian, data.sum_weights, -1,
                internal_config, {}, &best_condition, &cache, &random)
                .value(),
            SplitSearchResult::kBetterSplitFound);
  EXPECT_EQ(best_condition.num_pos_training_examples_without_weight(),
            int64_t{HessianBucketPrecisionData::kNumSmall});
  // ~0.034015. With float bucket sums, the score was ~3846.
  EXPECT_NEAR(best_condition.split_score(),
              HessianBucketPrecisionData::ExpectedScore(), 1e-7);
}

TEST(Hessian, DiscretizedNumericalRejectsChildWithZeroHessian) {
  // Bins 2 and 3 have zero hessian. Any split isolating them in the positive
  // branch would have a non-positive child hessian and is rejected (otherwise
  // its score would be computed with the clamped denominator and be inflated).
  const std::vector<float> weights;
  const std::vector<UnsignedExampleIdx> selected_examples{0, 1, 2, 3};
  const std::vector<dataset::DiscretizedNumericalIndex> attributes{0, 1, 2, 3};
  const std::vector<float> gradients{-10, 10, 10, 10};
  const std::vector<float> hessians{1, 1, 0, 0};

  proto::DecisionTreeTrainingConfig dt_config;
  const double sum_gradient =
      std::accumulate(gradients.begin(), gradients.end(), 0.);
  const double sum_hessian =
      std::accumulate(hessians.begin(), hessians.end(), 0.);
  const double sum_weights = selected_examples.size();

  InternalTrainConfig internal_config;
  proto::NodeCondition best_condition;
  SplitterPerThreadCache cache;
  EXPECT_EQ(
      FindSplitLabelHessianRegressionFeatureDiscretizedNumericalCart<false>(
          selected_examples, weights, attributes, /*num_bins=*/4, gradients,
          hessians, /*na_replacement=*/0, /*min_num_obs=*/1, dt_config,
          sum_gradient, sum_hessian, sum_weights, -1, internal_config, {}, 0,
          &best_condition, &cache)
          .value(),
      SplitSearchResult::kBetterSplitFound);
  // Only the split between bins 0 and 1 is valid: neg = {g:-10, h:1}, pos =
  // {g:30, h:1}.
  EXPECT_EQ(
      best_condition.condition().discretized_higher_condition().threshold(), 1);
  EXPECT_NEAR(best_condition.split_score(), (10 * 10 / 1. + 30 * 30 / 1.) / 4.,
              1e-3);
}

TEST(Hessian, NormalizeScoreMatchesVarianceOnUnitHessianWeighted) {
  const std::vector<float> weights{1.f, 3.f, 2.f, 4.f};
  const std::vector<UnsignedExampleIdx> selected_examples{0, 1, 2, 3};
  const std::vector<float> attributes{1.f, 2.f, 3.f, 4.f};
  const std::vector<float> gradients{-4.f, -2.f, 3.f, 7.f};
  const std::vector<float> hessians{1.f, 1.f, 1.f, 1.f};

  double sum_gradient = 0;
  double sum_hessian = 0;
  double sum_weights = 0;
  utils::NormalDistributionDouble label_dist;
  for (int i = 0; i < 4; ++i) {
    sum_gradient += weights[i] * gradients[i];
    sum_hessian += weights[i] * hessians[i];
    sum_weights += weights[i];
    label_dist.Add(gradients[i], weights[i]);
  }

  proto::DecisionTreeTrainingConfig dt_config;
  dt_config.mutable_internal()->set_sorting_strategy(
      proto::DecisionTreeTrainingConfig::Internal::IN_NODE);
  dt_config.mutable_internal()->set_hessian_split_score_subtract_parent(true);

  proto::NodeCondition hessian_condition;
  proto::NodeCondition variance_condition;
  SplitterPerThreadCache cache;
  EXPECT_EQ(FindSplitLabelHessianRegressionFeatureNumericalCart<true>(
                selected_examples, weights, attributes, gradients, hessians,
                /*na_replacement=*/0.f, /*min_num_obs=*/1, dt_config,
                sum_gradient, sum_hessian, sum_weights, /*attribute_idx=*/0, {},
                {}, /*monotonic_direction=*/0, &hessian_condition, &cache)
                .value(),
            SplitSearchResult::kBetterSplitFound);
  EXPECT_EQ(FindSplitLabelRegressionFeatureNumericalCart<true>(
                selected_examples, weights, attributes, gradients,
                /*na_replacement=*/0.f, /*min_num_obs=*/1, dt_config,
                label_dist, /*attribute_idx=*/0, {}, &variance_condition,
                &cache)
                .value(),
            SplitSearchResult::kBetterSplitFound);
  EXPECT_EQ(hessian_condition.condition().higher_condition().threshold(),
            variance_condition.condition().higher_condition().threshold());
  EXPECT_NEAR(hessian_condition.split_score(), variance_condition.split_score(),
              1e-5);
}

TEST(Hessian, NormalizeScoreMinimumScoreAndZeroWeights) {
  // Constant gradients have zero gain; both subtract_parent=false and
  // subtract_parent=true must reject splits regardless of weight scale.
  const std::vector<UnsignedExampleIdx> selected_examples{0, 1, 2, 3};
  const std::vector<float> attributes{1.f, 2.f, 3.f, 4.f};
  const std::vector<dataset::DiscretizedNumericalIndex> disc_attributes{0, 1, 2,
                                                                        3};
  const std::vector<float> gradients{5.f, 5.f, 5.f, 5.f};
  const std::vector<float> hessians{1.f, 1.f, 1.f, 1.f};

  for (const float w : {0.0625f, 10.f, 0.f}) {
    const std::vector<float> weights(4, w);
    const double sum_weights = 4.0 * w;
    const double sum_gradient = 20.0 * w;
    const double sum_hessian = 4.0 * w;
    for (const bool subtract_parent : {false, true}) {
      proto::DecisionTreeTrainingConfig dt_config;
      dt_config.mutable_internal()->set_sorting_strategy(
          proto::DecisionTreeTrainingConfig::Internal::IN_NODE);
      dt_config.mutable_internal()->set_hessian_split_score_subtract_parent(
          subtract_parent);

      proto::NodeCondition num_condition;
      SplitterPerThreadCache cache;
      const auto num_result =
          FindSplitLabelHessianRegressionFeatureNumericalCart<true>(
              selected_examples, weights, attributes, gradients, hessians,
              /*na_replacement=*/0.f, /*min_num_obs=*/1, dt_config,
              sum_gradient, sum_hessian, sum_weights, /*attribute_idx=*/0, {},
              {}, /*monotonic_direction=*/0, &num_condition, &cache);
      ASSERT_OK(num_result);
      EXPECT_NE(*num_result, SplitSearchResult::kBetterSplitFound)
          << "w=" << w << " subtract_parent=" << subtract_parent;

      proto::NodeCondition disc_condition;
      const auto disc_result =
          FindSplitLabelHessianRegressionFeatureDiscretizedNumericalCart<true>(
              selected_examples, weights, disc_attributes, /*num_bins=*/4,
              gradients, hessians, /*na_replacement=*/0, /*min_num_obs=*/1,
              dt_config, sum_gradient, sum_hessian, sum_weights,
              /*attribute_idx=*/0, {}, {}, /*monotonic_direction=*/0,
              &disc_condition, &cache);
      ASSERT_OK(disc_result);
      EXPECT_NE(*disc_result, SplitSearchResult::kBetterSplitFound)
          << "w=" << w << " subtract_parent=" << subtract_parent;
    }
  }
}

TEST(DecisionTreeUtils, NumTrialsForRandomCategoricalSplit) {
  proto::Categorical::Random config;
  config.set_num_trial_exponent(0.0f);
  config.set_max_num_trials(5000);
  // Default num_trial_offset is 32 -> 32 + 2^0 = 33.
  EXPECT_EQ(NumTrialsForRandomCategoricalSplit(config)(2), 33);

  config.set_num_trial_offset(10.0f);
  config.set_num_trial_exponent(2.0f);
  EXPECT_EQ(NumTrialsForRandomCategoricalSplit(config)(4), 26);

  config.set_max_num_trials(20);
  EXPECT_EQ(NumTrialsForRandomCategoricalSplit(config)(4), 20);
}

}  // namespace
}  // namespace decision_tree
}  // namespace model
}  // namespace yggdrasil_decision_forests

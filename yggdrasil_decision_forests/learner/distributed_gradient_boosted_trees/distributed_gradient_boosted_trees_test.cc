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

#include "yggdrasil_decision_forests/learner/distributed_gradient_boosted_trees/distributed_gradient_boosted_trees.h"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/debugging/leak_check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/substitute.h"
#include "absl/types/span.h"
#include "yggdrasil_decision_forests/dataset/data_spec.h"
#include "yggdrasil_decision_forests/dataset/data_spec.pb.h"
#include "yggdrasil_decision_forests/dataset/data_spec_inference.h"
#include "yggdrasil_decision_forests/learner/abstract_learner.pb.h"
#include "yggdrasil_decision_forests/learner/distributed_gradient_boosted_trees/common.h"
#include "yggdrasil_decision_forests/learner/distributed_gradient_boosted_trees/worker.pb.h"
#include "yggdrasil_decision_forests/learner/gradient_boosted_trees/gradient_boosted_trees.pb.h"
#include "yggdrasil_decision_forests/learner/gradient_boosted_trees/loss/loss_interface.h"
#include "yggdrasil_decision_forests/learner/gradient_boosted_trees/loss/loss_library.h"
#include "yggdrasil_decision_forests/learner/learner_library.h"
#include "yggdrasil_decision_forests/metric/metric.h"
#include "yggdrasil_decision_forests/model/gradient_boosted_trees/gradient_boosted_trees.h"
#include "yggdrasil_decision_forests/model/gradient_boosted_trees/gradient_boosted_trees.pb.h"
#include "yggdrasil_decision_forests/utils/filesystem.h"
#include "yggdrasil_decision_forests/utils/logging.h"
#include "yggdrasil_decision_forests/utils/snapshot.h"
#include "yggdrasil_decision_forests/utils/status_macros.h"
#include "yggdrasil_decision_forests/utils/test.h"
#include "yggdrasil_decision_forests/utils/test_utils.h"

namespace yggdrasil_decision_forests {
namespace model {
namespace distributed_gradient_boosted_trees {
namespace {

using test::EqualsProto;
using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::Not;
using ::testing::status::StatusIs;

class DatasetAdult : public utils::TrainAndTestTester {
 public:
  void SetNumWorkers(const int num_workers) {
    *deployment_config_.mutable_distribute() =
        PARSE_TEST_PROTO(absl::Substitute(
            R"pb(
              implementation_key: "MULTI_THREAD"
              [yggdrasil_decision_forests.distribute.proto.multi_thread] {
                num_workers: $0
              }
            )pb",
            num_workers));
  }

 private:
  void SetUp() override {
    train_config_ = PARSE_TEST_PROTO(R"pb(
      learner: "DISTRIBUTED_GRADIENT_BOOSTED_TREES"
      task: CLASSIFICATION
      label: "income"
      [yggdrasil_decision_forests.model.distributed_gradient_boosted_trees.proto
           .distributed_gradient_boosted_trees_config] {
        checkpoint_interval_trees: 50
        worker_logs: false
        # With 10 total workers, 2 are used for evaluation.
        ratio_evaluation_workers: 0.2
        gbt { export_logs_during_training_in_trees: 30 }
      }
    )pb");

    dataset_filename_ = "adult_train.csv";
    dataset_test_filename_ = "adult_test.csv";
    preferred_format_type = "csv";
    pass_training_dataset_as_path_ = true;
    num_shards_ = 20;

    deployment_config_.set_cache_path(
        file::JoinPath(test::TmpDirectory(), "working_directory"));

    SetNumWorkers(5);
  }
};

// Train and test a model on the adult dataset (with various number of workers).
TEST_F(DatasetAdult, Base_1worker) {
  SetNumWorkers(1);
  TrainAndEvaluateModel();
  // Note: This result does not take early stopping into account.
  EXPECT_NEAR(metric::Accuracy(evaluation_), 0.8748, 0.01);
  EXPECT_NEAR(metric::LogLoss(evaluation_), 0.2765, 0.04);
}

TEST_F(DatasetAdult, Base_2workers) {
  SetNumWorkers(2);
  TrainAndEvaluateModel();
  // Note: This result does not take early stopping into account.
  EXPECT_NEAR(metric::Accuracy(evaluation_), 0.8748, 0.01);
  EXPECT_NEAR(metric::LogLoss(evaluation_), 0.2765, 0.04);
}

TEST_F(DatasetAdult, BinaryFocalLoss) {
  auto* gbt_config = train_config_.MutableExtension(
      gradient_boosted_trees::proto::gradient_boosted_trees_config);
  gbt_config->set_num_trees(1);
  gbt_config->mutable_decision_tree()->set_max_depth(4);
  gbt_config->set_shrinkage(0.1f);
  gbt_config->set_validation_set_ratio(0.0);
  gbt_config->set_loss(gradient_boosted_trees::proto::BINARY_FOCAL_LOSS);
  TrainAndEvaluateModel();

  LOG(INFO) << train_config_;
  LOG(INFO) << model_->DescriptionAndStatistics(true);

  EXPECT_NEAR(metric::Accuracy(evaluation_), 0.866, 0.01);
  EXPECT_NEAR(metric::LogLoss(evaluation_), 0.27, 0.01);
}

TEST_F(DatasetAdult, Base_5workers) {
  SetNumWorkers(5);
  TrainAndEvaluateModel();
  // Note: This result does not take early stopping into account.
  EXPECT_NEAR(metric::Accuracy(evaluation_), 0.8748, 0.01);
  EXPECT_NEAR(metric::LogLoss(evaluation_), 0.2765, 0.04);
}

// Train and test a model on the adult dataset with workers continuously
// failing and requiring checkpoint restoration.
TEST_F(DatasetAdult, BaseWithFailure) {
  auto* spe_config = train_config_.MutableExtension(
      distributed_gradient_boosted_trees::proto::
          distributed_gradient_boosted_trees_config);
  spe_config->mutable_internal()->set_simulate_worker_failure(true);
  spe_config->set_checkpoint_interval_trees(5);
  TrainAndEvaluateModel();
  // Note: This result does not take early stopping into account.
  EXPECT_NEAR(metric::Accuracy(evaluation_), 0.8748, 0.01);
  EXPECT_NEAR(metric::LogLoss(evaluation_), 0.2765, 0.04);
}

TEST_F(DatasetAdult, CheckpointFailureTrigger) {
#if (defined(ADDRESS_SANITIZER) || defined(THREAD_SANITIZER) || \
     defined(MEMORY_SANITIZER))
  GTEST_SKIP() << "Skipping death tests in sanitized builds";
#endif
  SetNumWorkers(10);
  auto* spe_config = train_config_.MutableExtension(
      distributed_gradient_boosted_trees::proto::
          distributed_gradient_boosted_trees_config);
  spe_config->mutable_gbt()->set_num_trees(30);
  spe_config->mutable_internal()->set_simulate_worker_failure(true);
  spe_config->set_checkpoint_interval_trees(5);
  TrainAndEvaluateModel();
  // Note: This result does not take early stopping into account.
  EXPECT_NEAR(metric::Accuracy(evaluation_), 0.8748, 0.01);
  EXPECT_NEAR(metric::LogLoss(evaluation_), 0.2765, 0.04);
}

TEST_F(DatasetAdult, MaxKeptSnapshots) {
  SetNumWorkers(2);
  deployment_config_.set_try_resume_training(true);
  deployment_config_.set_max_kept_snapshots(2);
  auto* spe_config = train_config_.MutableExtension(
      distributed_gradient_boosted_trees::proto::
          distributed_gradient_boosted_trees_config);
  spe_config->mutable_gbt()->set_num_trees(20);
  spe_config->set_checkpoint_interval_trees(5);
  TrainAndEvaluateModel();

  const std::string checkpoint_root =
      file::JoinPath(deployment_config_.cache_path(), kFileNameCheckPoint);
  const std::string snapshot_dir =
      file::JoinPath(checkpoint_root, kFileNameSnapshot);
  ASSERT_OK_AND_ASSIGN(const std::deque<int> snapshots,
                       utils::GetSnapshots(snapshot_dir));
  EXPECT_THAT(snapshots, ElementsAre(15, 20));

  for (const int removed_iter : {0, 5, 10}) {
    ASSERT_OK_AND_ASSIGN(const bool exists,
                         file::FileExists(file::JoinPath(
                             checkpoint_root, absl::StrCat(removed_iter))));
    EXPECT_FALSE(exists) << "Expected checkpoint/" << removed_iter
                         << " to be removed.";
  }
  for (const int kept_iter : {15, 20}) {
    ASSERT_OK_AND_ASSIGN(const bool exists,
                         file::FileExists(file::JoinPath(
                             checkpoint_root, absl::StrCat(kept_iter))));
    EXPECT_TRUE(exists) << "Expected checkpoint/" << kept_iter
                        << " to be kept.";
  }
}

// Simulates a manager interrupted (e.g. preempted) while creating the
// checkpoint of iteration 10: The checkpoint directory is written (including
// the immutable prediction shards renamed by the manager) but the snapshot
// record, written last, is missing. When the training is resumed, the training
// restarts from the checkpoint of iteration 5 and creates the checkpoint of
// iteration 10 again.
TEST_F(DatasetAdult, ResumeTrainingWithIncompleteCheckpoint) {
  SetNumWorkers(2);
  // Use a dedicated working directory so the training does not resume from
  // the checkpoints of another test.
  deployment_config_.set_cache_path(file::JoinPath(
      test::TmpDirectory(), "resume_training_with_incomplete_checkpoint"));
  deployment_config_.set_try_resume_training(true);
  auto* spe_config = train_config_.MutableExtension(
      distributed_gradient_boosted_trees::proto::
          distributed_gradient_boosted_trees_config);
  spe_config->mutable_gbt()->set_num_trees(10);
  spe_config->set_checkpoint_interval_trees(5);
  TrainAndEvaluateModel();
  // Description of the model, including its trees. Ignores the node format,
  // only set in the models restored from a checkpoint.
  const auto model_description = [&]() -> std::string {
    auto* gbt_model =
        dynamic_cast<gradient_boosted_trees::GradientBoostedTreesModel*>(
            model_.get());
    CHECK(gbt_model != nullptr);
    gbt_model->set_node_format(std::nullopt);
    return gbt_model->DescriptionAndStatistics(/*full_definition=*/true);
  };
  const std::string expected_model = model_description();

  const std::string checkpoint_root =
      file::JoinPath(deployment_config_.cache_path(), kFileNameCheckPoint);
  const std::string snapshot_dir =
      file::JoinPath(checkpoint_root, kFileNameSnapshot);
  ASSERT_OK_AND_ASSIGN(std::deque<int> snapshots,
                       utils::GetSnapshots(snapshot_dir));
  ASSERT_THAT(snapshots, ElementsAre(0, 5, 10));

  // Make the checkpoint of iteration 10 incomplete by removing its snapshot
  // record (see "AddSnapshot" in utils/snapshot.cc). Also add a file left by
  // the interrupted manager.
  ASSERT_OK(file::RecursivelyDelete(file::JoinPath(snapshot_dir, "snapshot_10"),
                                    file::Defaults()));
  const std::string leftover_path =
      file::JoinPath(checkpoint_root, "10", "leftover");
  ASSERT_OK(file::SetContent(leftover_path, "leftover"));
  ASSERT_OK_AND_ASSIGN(snapshots, utils::GetSnapshots(snapshot_dir));
  ASSERT_THAT(snapshots, ElementsAre(0, 5));

  // Resume the training. The checkpoint of iteration 10 is created again.
  TrainAndEvaluateModel();
  EXPECT_EQ(model_description(), expected_model);
  ASSERT_OK_AND_ASSIGN(snapshots, utils::GetSnapshots(snapshot_dir));
  EXPECT_THAT(snapshots, ElementsAre(0, 5, 10));
  ASSERT_OK_AND_ASSIGN(const bool leftover_exists,
                       file::FileExists(leftover_path));
  EXPECT_FALSE(leftover_exists);
}

// Train and test a model on the adult dataset with workers continuously
// failing and requiring checkpoint restoration for both the training and
// validation workers.
TEST_F(DatasetAdult, BaseWithFailureAndManualValidation) {
  auto* spe_config = train_config_.MutableExtension(
      distributed_gradient_boosted_trees::proto::
          distributed_gradient_boosted_trees_config);
  spe_config->mutable_internal()->set_simulate_worker_failure(true);
  spe_config->set_checkpoint_interval_trees(5);
  pass_validation_dataset_ = true;
  TrainAndEvaluateModel();
  // Note: This result does not take early stopping into account.
  EXPECT_NEAR(metric::Accuracy(evaluation_), 0.8748, 0.012);
  EXPECT_NEAR(metric::LogLoss(evaluation_), 0.2765, 0.04);
}

// Train and test a model on the adult dataset with aggressive (64 unique
// values) forced discretization of the numerical features.
TEST_F(DatasetAdult, ForceNumericalDiscretization) {
  auto* spe_config = train_config_.MutableExtension(
      distributed_gradient_boosted_trees::proto::
          distributed_gradient_boosted_trees_config);
  spe_config->mutable_create_cache()->set_force_numerical_discretization(true);
  spe_config->mutable_create_cache()
      ->set_max_unique_values_for_discretized_numerical(16);
  TrainAndEvaluateModel();
  // Note: This result does not take early stopping into account.
  EXPECT_NEAR(metric::Accuracy(evaluation_), 0.8748, 0.01);
  EXPECT_NEAR(metric::LogLoss(evaluation_), 0.2765, 0.04);
}

// Train and test a model on the adult dataset.
TEST_F(DatasetAdult, Weighted) {
  train_config_.mutable_weight_definition()->set_attribute("hours_per_week");
  train_config_.mutable_weight_definition()->mutable_numerical();

  eval_options_.mutable_weights()->set_attribute("hours_per_week");
  eval_options_.mutable_weights()->mutable_numerical();

  TrainAndEvaluateModel();
  // Note: This result does not take early stopping into account.
  EXPECT_NEAR(metric::Accuracy(evaluation_), 0.857905, 0.01);
  EXPECT_NEAR(metric::LogLoss(evaluation_), 0.2765, 0.04);
}

// Train and test a model on the adult dataset.
TEST_F(DatasetAdult, AttributeSampling) {
  auto* spe_config = train_config_.MutableExtension(
      distributed_gradient_boosted_trees::proto::
          distributed_gradient_boosted_trees_config);
  spe_config->mutable_gbt()
      ->mutable_decision_tree()
      ->set_num_candidate_attributes(4);
  TrainAndEvaluateModel();
  // Note: This result does not take early stopping into account.
  EXPECT_NEAR(metric::Accuracy(evaluation_), 0.8748, 0.01);
  EXPECT_NEAR(metric::LogLoss(evaluation_), 0.2765, 0.04);
}

TEST_F(DatasetAdult, ManualValidation) {
  SetNumWorkers(10);
  pass_validation_dataset_ = true;
  TrainAndEvaluateModel();
  EXPECT_GT(metric::Accuracy(evaluation_), 0.863);
  EXPECT_NEAR(metric::LogLoss(evaluation_), 0.2765, 0.04);

  auto* gbt_model =
      dynamic_cast<const gradient_boosted_trees::GradientBoostedTreesModel*>(
          model_.get());

  // Note: With early stopping, the non-distributed implementation of GBT has a
  // validation loss of 0.57404.
  EXPECT_NEAR(gbt_model->validation_loss(), 0.2890, 0.02);
  // (currently) There is not any early stopping.
  EXPECT_EQ(gbt_model->training_logs().number_of_trees_in_final_model(), 300);
  // (currently) There is one evaluation for each iteration.
  EXPECT_EQ(gbt_model->training_logs().entries_size(), 300);
}

// Makes sure the exact same tree structure is learned by the distributed and
// classical algorithms. Note: We remove the features "education_num" as it is a
// duplication of "education" (i.e. same split scores) and can lead to different
// models.
TEST_F(DatasetAdult, CompareWithClassicalAlgorithm) {
  // Classical algorithm.
  train_config_ = PARSE_TEST_PROTO(R"pb(
    learner: "GRADIENT_BOOSTED_TREES"
    task: CLASSIFICATION
    label: "income"
    features: "^(?!.*education).*$"
    [yggdrasil_decision_forests.model.gradient_boosted_trees.proto
         .gradient_boosted_trees_config] {
      num_trees: 3
      validation_set_ratio: 0.0
      decision_tree { max_depth: 3 }
    }
  )pb");
  LOG(INFO) << "Training classical algorithm";
  TrainAndEvaluateModel();
  // Note: The description includes a details of the tree structure.
  auto* gbt_model =
      dynamic_cast<gradient_boosted_trees::GradientBoostedTreesModel*>(
          model_.get());
  gbt_model->mutable_training_logs()->Clear();
  const auto description_classical = model_->DescriptionAndStatistics(true);

  // Distributed algorithm.
  train_config_ = PARSE_TEST_PROTO(R"pb(
    learner: "DISTRIBUTED_GRADIENT_BOOSTED_TREES"
    task: CLASSIFICATION
    label: "income"
    features: "^(?!.*education).*$"
    [yggdrasil_decision_forests.model.distributed_gradient_boosted_trees.proto
         .distributed_gradient_boosted_trees_config] {
      worker_logs: false
      gbt {
        num_trees: 3
        decision_tree { max_depth: 3 }
      }
      create_cache {
        # Disable the discretization of numerical features.
        #
        # Enabling this feature leads to a one difference between the two
        # models: A threshold value of 5095.5 vs 5119.0 for the attribute
        # "capital_gain" in one of the nodes. The score and statistics of those
        # nodes are the same.
        #
        # The difference is dues to the classical algorithm applying a mean
        # in the feature domain while the distributed algorithm makes a mean
        # in the bucket domain.
        max_unique_values_for_discretized_numerical: 0
      }
    }
  )pb");
  LOG(INFO) << "Training distributed algorithm";
  TrainAndEvaluateModel();
  // Note: The description includes a details of the tree structure.
  auto* distributed_gbt_model =
      dynamic_cast<gradient_boosted_trees::GradientBoostedTreesModel*>(
          model_.get());
  distributed_gbt_model->mutable_training_logs()->Clear();
  const auto description_distributed = model_->DescriptionAndStatistics(true);

  // Remove the early stopping information from the description as early
  // stopping is not implemented in the distributed algorithm.
  const std::string clean_description_classical = absl::StrReplaceAll(
      description_classical, {{"Early stopping triggered: false\n", ""}});
  const std::string clean_description_distributed = absl::StrReplaceAll(
      description_distributed, {{"Early stopping triggered: NOT_SET\n", ""}});

  EXPECT_EQ(clean_description_classical, clean_description_distributed);
}

// The load balancer continuously change the worker<->feature mapping.
TEST_F(DatasetAdult, ContinuousRebalancing) {
  auto* spe_config = train_config_.MutableExtension(
      distributed_gradient_boosted_trees::proto::
          distributed_gradient_boosted_trees_config);
  spe_config->mutable_load_balancer()
      ->mutable_internal()
      ->set_random_dynamic_balancing(true);
  TrainAndEvaluateModel();
  // Note: This result does not take early stopping into account.
  EXPECT_NEAR(metric::Accuracy(evaluation_), 0.8748, 0.01);
  EXPECT_NEAR(metric::LogLoss(evaluation_), 0.2765, 0.04);
}

TEST_F(DatasetAdult, RandomCategoricalSplitsDeterministicAcrossWorkers) {
  auto* spe_config = train_config_.MutableExtension(
      distributed_gradient_boosted_trees::proto::
          distributed_gradient_boosted_trees_config);
  spe_config->mutable_gbt()->set_num_trees(10);
  auto* random_cat = spe_config->mutable_gbt()
                         ->mutable_decision_tree()
                         ->mutable_categorical()
                         ->mutable_random();
  random_cat->set_max_num_trials(64);

  auto train_and_describe = [&](int num_workers, bool dynamic_rebalance) {
    SetNumWorkers(num_workers);
    spe_config->mutable_load_balancer()
        ->mutable_internal()
        ->set_random_dynamic_balancing(dynamic_rebalance);
    TrainAndEvaluateModel();
    auto* gbt_model =
        dynamic_cast<gradient_boosted_trees::GradientBoostedTreesModel*>(
            model_.get());
    CHECK(gbt_model != nullptr);
    gbt_model->mutable_training_logs()->Clear();
    return model_->DescriptionAndStatistics(/*full_definition=*/true);
  };

  const std::string desc_1w = train_and_describe(/*num_workers=*/1, false);
  EXPECT_GT(metric::Accuracy(evaluation_), 0.84);
  const std::string desc_2w = train_and_describe(/*num_workers=*/2, false);
  const std::string desc_5w = train_and_describe(/*num_workers=*/5, false);
  const std::string desc_rebalance =
      train_and_describe(/*num_workers=*/5, true);

  EXPECT_EQ(desc_1w, desc_2w);
  EXPECT_EQ(desc_1w, desc_5w);
  EXPECT_EQ(desc_1w, desc_rebalance);

  // Verify changing random_seed changes RANDOM categorical split selection.
  spe_config->mutable_gbt()->set_num_trees(3);
  random_cat->set_num_trial_offset(0.0f);
  random_cat->set_num_trial_exponent(0.0f);
  random_cat->set_max_num_trials(1);
  train_config_.set_random_seed(1111);
  const std::string desc_seed_1 = train_and_describe(/*num_workers=*/2, false);
  train_config_.set_random_seed(2222);
  const std::string desc_seed_2 = train_and_describe(/*num_workers=*/2, false);
  EXPECT_NE(desc_seed_1, desc_seed_2);
}

TEST(DistributedGradientBoostedTreesTest,
     CategoricalAlgorithmHyperParameterSpecExcludesOneHot) {
  model::proto::TrainingConfig train_config;
  train_config.set_learner("DISTRIBUTED_GRADIENT_BOOSTED_TREES");
  train_config.set_label("label");
  ASSERT_OK_AND_ASSIGN(const auto learner, model::GetLearner(train_config));
  ASSERT_OK_AND_ASSIGN(const auto hparam_spec,
                       learner->GetGenericHyperParameterSpecification());

  ASSERT_TRUE(hparam_spec.fields().contains("categorical_algorithm"));
  const auto& possible_values = hparam_spec.fields()
                                    .at("categorical_algorithm")
                                    .categorical()
                                    .possible_values();
  EXPECT_THAT(possible_values,
              ::testing::UnorderedElementsAre("CART", "RANDOM"));
  EXPECT_TRUE(
      hparam_spec.fields().contains("categorical_random_num_trial_exponent"));
  EXPECT_TRUE(
      hparam_spec.fields().contains("categorical_random_max_num_trials"));
}

TEST_F(DatasetAdult, UnlimitedMaxDepth) {
  auto* spe_config = train_config_.MutableExtension(
      distributed_gradient_boosted_trees::proto::
          distributed_gradient_boosted_trees_config);
  spe_config->mutable_gbt()->set_num_trees(10);
  spe_config->mutable_gbt()->mutable_decision_tree()->set_max_depth(-1);
  spe_config->mutable_gbt()->mutable_decision_tree()->set_min_examples(200);
  TrainAndEvaluateModel();
  auto* gbt_model =
      dynamic_cast<const gradient_boosted_trees::GradientBoostedTreesModel*>(
          model_.get());
  ASSERT_NE(gbt_model, nullptr);
  ASSERT_EQ(gbt_model->NumTrees(), 10);
  // max_depth=-1 must actually grow trees beyond a single root node.
  EXPECT_GT(gbt_model->decision_trees()[0]->NumNodes(), 3);
  EXPECT_GT(metric::Accuracy(evaluation_), 0.84);

  // max_depth=1 must produce root-only trees (0 split layers).
  spe_config->mutable_gbt()->set_num_trees(2);
  spe_config->mutable_gbt()->mutable_decision_tree()->set_max_depth(1);
  TrainAndEvaluateModel();
  auto* gbt_model_depth_1 =
      dynamic_cast<const gradient_boosted_trees::GradientBoostedTreesModel*>(
          model_.get());
  ASSERT_NE(gbt_model_depth_1, nullptr);
  ASSERT_EQ(gbt_model_depth_1->NumTrees(), 2);
  EXPECT_EQ(gbt_model_depth_1->decision_trees()[0]->NumNodes(), 1);
}

TEST_F(DatasetAdult, TotalMaxNumNodesAndFinalization) {
  deployment_config_.set_cache_path(
      file::JoinPath(test::TmpDirectory(), "total_max_num_nodes"));
  deployment_config_.set_try_resume_training(true);
  pass_validation_dataset_ = true;
  auto* spe_config = train_config_.MutableExtension(
      distributed_gradient_boosted_trees::proto::
          distributed_gradient_boosted_trees_config);
  spe_config->mutable_gbt()->set_num_trees(20);
  spe_config->mutable_gbt()->set_total_max_num_nodes(100);
  TrainAndEvaluateModel();
  auto* gbt_model =
      dynamic_cast<const gradient_boosted_trees::GradientBoostedTreesModel*>(
          model_.get());
  ASSERT_NE(gbt_model, nullptr);
  EXPECT_LE(gbt_model->NumNodes(), 100);
  EXPECT_GT(gbt_model->NumTrees(), 0);
  EXPECT_LT(gbt_model->NumTrees(), 20);
  // Structural variable importances and leaf indices are precomputed.
  EXPECT_FALSE(gbt_model->precomputed_variable_importances().empty());
  std::vector<int32_t> leaves(gbt_model->NumTrees(), -1);
  ASSERT_OK(
      gbt_model->PredictGetLeaves(test_dataset_, 0, absl::MakeSpan(leaves)));
  for (const int32_t leaf_idx : leaves) {
    EXPECT_GE(leaf_idx, 0);
  }
  ASSERT_GT(gbt_model->training_logs().entries_size(), 0);
  EXPECT_TRUE(gbt_model->training_logs().entries(0).has_time());
  EXPECT_GE(gbt_model->training_logs().entries(0).time(), 0.f);
  // Final training log entry and model validation loss are backfilled even when
  // stopping early on total_max_num_nodes.
  const auto& last_entry = gbt_model->training_logs().entries(
      gbt_model->training_logs().entries_size() - 1);
  EXPECT_TRUE(last_entry.has_validation_loss());
  EXPECT_FALSE(last_entry.validation_secondary_metrics().empty());
  EXPECT_FALSE(std::isnan(gbt_model->validation_loss()));
  EXPECT_FLOAT_EQ(gbt_model->validation_loss(), last_entry.validation_loss());
  // Stopping on total_max_num_nodes must not persist a post-loop checkpoint
  // whose worker predictions include partial updates from the aborted tree.
  const std::string snapshot_dir = file::JoinPath(
      deployment_config_.cache_path(), kFileNameCheckPoint, kFileNameSnapshot);
  ASSERT_OK_AND_ASSIGN(const std::deque<int> snapshots,
                       utils::GetSnapshots(snapshot_dir));
  EXPECT_THAT(snapshots, ElementsAre(0));
}

TEST_F(DatasetAdult, StopTrainingTrigger) {
  auto* spe_config = train_config_.MutableExtension(
      distributed_gradient_boosted_trees::proto::
          distributed_gradient_boosted_trees_config);
  spe_config->mutable_gbt()->set_num_trees(10);
  const std::string dataset_path = absl::StrCat(
      "csv:", file::JoinPath(EffectiveDatasetRootDirectory(),
                             dataset_filename_));
  dataset::CreateDataSpec(dataset_path, false, {}, &dataspec_);
  ASSERT_OK_AND_ASSIGN(
      auto learner, model::GetLearner(train_config_, deployment_config_));
  std::atomic<bool> stop_trigger{true};
  learner->set_stop_training_trigger(&stop_trigger);
  ASSERT_OK_AND_ASSIGN(auto mdl,
                       learner->TrainWithStatus(dataset_path, dataspec_));
  auto* gbt_model =
      dynamic_cast<const gradient_boosted_trees::GradientBoostedTreesModel*>(
          mdl.get());
  ASSERT_NE(gbt_model, nullptr);
  EXPECT_EQ(gbt_model->NumTrees(), 0);
}

TEST_F(DatasetAdult, CompareWithClassicalAlgorithmHessianGain) {
  // Classical algorithm with Hessian gain and regularization.
  train_config_ = PARSE_TEST_PROTO(R"pb(
    learner: "GRADIENT_BOOSTED_TREES"
    task: CLASSIFICATION
    label: "income"
    features: "^(?!.*education).*$"
    [yggdrasil_decision_forests.model.gradient_boosted_trees.proto
         .gradient_boosted_trees_config] {
      num_trees: 3
      validation_set_ratio: 0.0
      use_hessian_gain: true
      l1_regularization: 0.5
      l2_regularization: 1.5
      l2_regularization_categorical: 2.5
      min_sum_hessian_in_leaf: 5.0
      decision_tree { max_depth: 3 }
    }
  )pb");
  TrainAndEvaluateModel();
  auto* gbt_model =
      dynamic_cast<gradient_boosted_trees::GradientBoostedTreesModel*>(
          model_.get());
  gbt_model->mutable_training_logs()->Clear();
  const auto description_classical = model_->DescriptionAndStatistics(true);

  // Distributed algorithm with identical Hessian gain and regularization.
  train_config_ = PARSE_TEST_PROTO(R"pb(
    learner: "DISTRIBUTED_GRADIENT_BOOSTED_TREES"
    task: CLASSIFICATION
    label: "income"
    features: "^(?!.*education).*$"
    [yggdrasil_decision_forests.model.distributed_gradient_boosted_trees.proto
         .distributed_gradient_boosted_trees_config] {
      worker_logs: false
      gbt {
        num_trees: 3
        use_hessian_gain: true
        l1_regularization: 0.5
        l2_regularization: 1.5
        l2_regularization_categorical: 2.5
        min_sum_hessian_in_leaf: 5.0
        decision_tree { max_depth: 3 }
      }
      create_cache { max_unique_values_for_discretized_numerical: 0 }
    }
  )pb");
  TrainAndEvaluateModel();
  auto* distributed_gbt_model =
      dynamic_cast<gradient_boosted_trees::GradientBoostedTreesModel*>(
          model_.get());
  distributed_gbt_model->mutable_training_logs()->Clear();
  const auto description_distributed = model_->DescriptionAndStatistics(true);

  const std::string clean_description_classical = absl::StrReplaceAll(
      description_classical, {{"Early stopping triggered: false\n", ""}});
  const std::string clean_description_distributed = absl::StrReplaceAll(
      description_distributed, {{"Early stopping triggered: NOT_SET\n", ""}});
  EXPECT_EQ(clean_description_classical, clean_description_distributed);
}

TEST_F(DatasetAdult, HessianGainDiscretizedNumerical) {
  auto* spe_config = train_config_.MutableExtension(
      distributed_gradient_boosted_trees::proto::
          distributed_gradient_boosted_trees_config);
  spe_config->mutable_gbt()->set_num_trees(10);
  spe_config->mutable_gbt()->set_use_hessian_gain(true);
  spe_config->mutable_gbt()->set_l2_regularization(1.0);
  spe_config->mutable_gbt()->set_min_sum_hessian_in_leaf(2.0);
  spe_config->mutable_create_cache()->set_force_numerical_discretization(true);
  spe_config->mutable_create_cache()
      ->set_max_unique_values_for_discretized_numerical(32);
  TrainAndEvaluateModel();
  EXPECT_GT(metric::Accuracy(evaluation_), 0.84);
}

TEST(DistributedLearnerSpec, PredefinedHyperParameterSpaceAndWiredParams) {
  model::proto::TrainingConfig config;
  config.set_learner("DISTRIBUTED_GRADIENT_BOOSTED_TREES");
  config.set_label("label");
  ASSERT_OK_AND_ASSIGN(auto learner, model::GetLearner(config));
  ASSERT_OK_AND_ASSIGN(const auto spec,
                       learner->GetGenericHyperParameterSpecification());
  EXPECT_TRUE(spec.fields().contains("categorical_algorithm"));
  EXPECT_TRUE(spec.fields().contains("l1_regularization"));
  EXPECT_TRUE(spec.fields().contains("l2_regularization"));
  EXPECT_TRUE(spec.fields().contains("l2_categorical_regularization"));
  EXPECT_TRUE(spec.fields().contains("min_sum_hessian_in_leaf"));
  EXPECT_TRUE(spec.fields().contains("ndcg_truncation"));
  EXPECT_TRUE(spec.fields().contains("cross_entropy_ndcg_truncation"));
  EXPECT_TRUE(spec.fields().contains("lambda_loss"));
  EXPECT_TRUE(spec.fields().contains("multinomial_initial_class_priors"));
  EXPECT_TRUE(spec.fields().contains("total_max_num_nodes"));
  EXPECT_TRUE(spec.fields().contains("in_split_min_examples_check"));
  EXPECT_TRUE(spec.fields().contains("keep_non_leaf_label_distribution"));
  ASSERT_OK_AND_ASSIGN(const auto space,
                       learner->PredefinedHyperParameterSpace());
  EXPECT_GE(space.fields_size(), 5);
}

class DatasetIris : public utils::TrainAndTestTester {
  void SetUp() override {
    train_config_ = PARSE_TEST_PROTO(R"pb(
      learner: "DISTRIBUTED_GRADIENT_BOOSTED_TREES"
      task: CLASSIFICATION
      label: "class"
      [yggdrasil_decision_forests.model.distributed_gradient_boosted_trees.proto
           .distributed_gradient_boosted_trees_config] { worker_logs: false }
    )pb");

    deployment_config_ = PARSE_TEST_PROTO(R"pb(
      distribute {
        implementation_key: "MULTI_THREAD"
        [yggdrasil_decision_forests.distribute.proto.multi_thread] {
          num_workers: 5
        }
      }
    )pb");

    dataset_filename_ = "iris.csv";
    preferred_format_type = "csv";
    pass_training_dataset_as_path_ = true;
    num_shards_ = 20;

    deployment_config_.set_cache_path(
        file::JoinPath(test::TmpDirectory(), "working_directory"));
  }
};

// Train and test a model on the adult dataset.
TEST_F(DatasetIris, Base) {
  TrainAndEvaluateModel();
  // Note: This result does not take early stopping into account.
  EXPECT_NEAR(metric::Accuracy(evaluation_), 0.9733, 0.02);
  EXPECT_NEAR(metric::LogLoss(evaluation_), 0.2762, 0.042);
  // Note: R RandomForest has an OOB accuracy of 0.9467.
}

class DatasetDna : public utils::TrainAndTestTester {
  void SetUp() override {
    train_config_ = PARSE_TEST_PROTO(R"pb(
      learner: "DISTRIBUTED_GRADIENT_BOOSTED_TREES"
      task: CLASSIFICATION
      label: "LABEL"
      [yggdrasil_decision_forests.model.distributed_gradient_boosted_trees.proto
           .distributed_gradient_boosted_trees_config] { worker_logs: false }
    )pb");

    deployment_config_ = PARSE_TEST_PROTO(R"pb(
      distribute {
        implementation_key: "MULTI_THREAD"
        [yggdrasil_decision_forests.distribute.proto.multi_thread] {
          num_workers: 5
        }
      }
    )pb");

    dataset_filename_ = "dna.csv";
    preferred_format_type = "csv";
    pass_training_dataset_as_path_ = true;
    num_shards_ = 20;

    deployment_config_.set_cache_path(
        file::JoinPath(test::TmpDirectory(), "working_directory"));
  }
};

// Train and test a model on the adult dataset.
TEST_F(DatasetDna, Base) {
  TrainAndEvaluateModel();
  // Note: This result does not take early stopping into account.
  EXPECT_NEAR(metric::Accuracy(evaluation_), 0.95291, 0.02);
  EXPECT_NEAR(metric::LogLoss(evaluation_), 0.27166, 0.04);
  // Note: R RandomForest has an OOB accuracy of 0.909.
}

class DatasetAbalone : public utils::TrainAndTestTester {
  void SetUp() override {
    train_config_ = PARSE_TEST_PROTO(R"pb(
      learner: "DISTRIBUTED_GRADIENT_BOOSTED_TREES"
      task: REGRESSION
      label: "Rings"
      [yggdrasil_decision_forests.model.distributed_gradient_boosted_trees.proto
           .distributed_gradient_boosted_trees_config] { worker_logs: false }
    )pb");

    deployment_config_ = PARSE_TEST_PROTO(R"pb(
      distribute {
        implementation_key: "MULTI_THREAD"
        [yggdrasil_decision_forests.distribute.proto.multi_thread] {
          num_workers: 5
        }
      }
    )pb");

    dataset_filename_ = "abalone.csv";
    preferred_format_type = "csv";
    pass_training_dataset_as_path_ = true;
    num_shards_ = 20;

    deployment_config_.set_cache_path(
        file::JoinPath(test::TmpDirectory(), "working_directory"));
  }
};

// Train and test a model on the adult dataset.
TEST_F(DatasetAbalone, Base) {
  TrainAndEvaluateModel();
  // Note: This result does not take early stopping into account.
  EXPECT_NEAR(metric::RMSE(evaluation_), 2.205387, 0.01);
}

TEST(ProtoIO, Base) {
  const decision_tree::proto::Node node_1 = PARSE_TEST_PROTO(R"pb(
    num_pos_training_examples_without_weight: 5
  )pb");
  const decision_tree::proto::Node node_2 = PARSE_TEST_PROTO(R"pb(
    num_pos_training_examples_without_weight: 10
  )pb");

  proto::WorkerRequest::EndIter::Tree dst;
  EndIterTreeProtoWriter writer(&dst);
  EXPECT_OK(writer.Write(node_1));
  EXPECT_OK(writer.Write(node_2));

  decision_tree::proto::Node read_node;
  EndIterTreeProtoReader reader(dst);
  EXPECT_TRUE(reader.Next(&read_node).value());
  EXPECT_THAT(read_node, EqualsProto(node_1));
  EXPECT_TRUE(reader.Next(&read_node).value());
  EXPECT_THAT(read_node, EqualsProto(node_2));
  EXPECT_FALSE(reader.Next(&read_node).value());
}

// Test training on 2.2B examples (i.e. more than 2^31). The test will fail if
// YDF is compiled with 32-bits example index.
//
// This test is disabled in presubmit as it requires a large amount of disk
// (~100GB) and RAM. The test takes ~15 minutes to run on a workstation. You can
// make the test run fast / require less resource by reducing the number of
// examples.
//
// The test can be run manually as follow:
//
// bazel test -c opt --test_strategy=local --test_output=streamed --test_ \
// arg=--alsologtostderr --copt=-mfma --copt=-mavx2 \
// --define=ydf_example_idx_num_bits=64 \
// //yggdrasil_decision_forests/learner/distributed_gradient_boosted_trees:distributed_gradient_boosted_trees_test\
// --test_filter=LargeDataset.Base --test_timeout=1000000
//
// This test creates a large amount of data in the
// "/tmp/ydf_large_distributed_test" directory. Executing the test multiple time
// will re-use this data possibly skipping some of the computation (e.g.,
// creation of the synthetic dataset, creation of the dataset cache, training of
// the model) and run significantly faster.
//
// This test can be run on a large (but still smaller than 2B examples) dataset
// by decreasing the "num_shards" value.
TEST(DISABLED_LargeDataset, Base) {
  absl::LeakCheckDisabler disabler;

  // Create a large csv dataset.
  const size_t num_shards = 110;
  const size_t num_examples_per_shards = 20000000;  // 20M examples per shard.
  CHECK_GT(num_shards * num_examples_per_shards, size_t(1) << 31);

  const auto tmp_dir = "/tmp/ydf_large_distributed_test";

  const auto ds_dir = file::JoinPath(tmp_dir, "ds");
  const auto ds_path = file::JoinPath(ds_dir, absl::StrCat("ds@", num_shards));
  std::vector<std::string> shard_paths;
  file::GenerateShardedFilenames(ds_path, &shard_paths);
  if (file::FileExists(shard_paths.back()).value()) {
    LOG(INFO) << "Dataset already present";
  } else {
    LOG(INFO) << "Create dataset: " << ds_path;
    CHECK_OK(file::RecursivelyCreateDir(ds_dir, file::Defaults()));

    const auto create_shard = [&](const int shard_idx) {
      LOG(INFO) << "Write shard " << shard_idx << " of " << num_shards;
      const auto& path = shard_paths[shard_idx];
      auto writer = file::OpenOutputFile(path).value();
      std::minstd_rand0 rnd(shard_idx);
      std::uniform_real_distribution<float> unif_dist;
      CHECK_OK(writer->Write("f1,f2,l\n"));
      std::string buffer;
      for (int example_idx = 0; example_idx < num_examples_per_shards;
           example_idx++) {
        const float f1 = unif_dist(rnd);
        const float f2 = unif_dist(rnd);
        const float l = unif_dist(rnd);
        buffer.clear();
        // Note: f1 will be discretized, hence faster to train than f2.
        absl::StrAppendFormat(&buffer, "%.3f,%f,%.3f\n", f1, f2, l);
        CHECK_OK(writer->Write(buffer));
      }
      CHECK_OK(writer->Close());
    };

    {
      ThreadPool pool(
          /*num_threads=*/5, {.name_prefix = std::string("create_dataset")});
      for (int shard_idx = 0; shard_idx < num_shards; shard_idx++) {
        pool.Schedule([shard_idx, create_shard]() { create_shard(shard_idx); });
      }
    }
  }

  LOG(INFO) << "Create dataspec";
  const auto dataspec =
      dataset::CreateDataSpec(absl::StrCat("csv:", shard_paths.front()))
          .value();
  std::string dataspec_report = dataset::PrintHumanReadable(dataspec);
  LOG(INFO) << "Dataspec:\n" << dataspec_report;

  LOG(INFO) << "Train model";
  model::proto::TrainingConfig train_config = PARSE_TEST_PROTO(R"pb(
    learner: "DISTRIBUTED_GRADIENT_BOOSTED_TREES"
    task: REGRESSION
    label: "l"
    [yggdrasil_decision_forests.model.distributed_gradient_boosted_trees.proto
         .distributed_gradient_boosted_trees_config] {
      checkpoint_interval_trees: 10
      worker_logs: true
      gbt { export_logs_during_training_in_trees: 10 num_trees: 2 }
      create_cache {
        # Significantly speed-up training of f2 feature.
        force_numerical_discretization: true
      }
    }
  )pb");

  model::proto::DeploymentConfig deploy_config =
      PARSE_TEST_PROTO(absl::Substitute(
          R"pb(
            num_threads: 4
            num_io_threads: 4
            try_resume_training: true
            cache_path: "$0"
            distribute {
              implementation_key: "MULTI_THREAD"
              [yggdrasil_decision_forests.distribute.proto.multi_thread] {
                num_workers: 2
              }
            }
          )pb",
          file::JoinPath(tmp_dir, "cache")));

  const auto learner = model::GetLearner(train_config, deploy_config,
                                         file::JoinPath(tmp_dir, "logs"))
                           .value();
  auto model =
      learner->TrainWithStatus(absl::StrCat("csv:", ds_path), dataspec).value();

  LOG(INFO) << "Model trained";
  LOG(INFO) << model->DescriptionAndStatistics(true);
}

class DatasetSyntheticRanking : public utils::TrainAndTestTester {
  void SetUp() override {
    auto* hash_column = guide_.add_column_guides();
    hash_column->set_column_name_pattern("^GROUP$");
    hash_column->set_type(dataset::proto::ColumnType::HASH);

    train_config_ = PARSE_TEST_PROTO(R"pb(
      learner: "DISTRIBUTED_GRADIENT_BOOSTED_TREES"
      task: RANKING
      label: "LABEL"
      ranking_group: "GROUP"
      [yggdrasil_decision_forests.model.distributed_gradient_boosted_trees.proto
           .distributed_gradient_boosted_trees_config] { worker_logs: false }
    )pb");

    deployment_config_ = PARSE_TEST_PROTO(R"pb(
      distribute {
        implementation_key: "MULTI_THREAD"
        [yggdrasil_decision_forests.distribute.proto.multi_thread] {
          num_workers: 5
        }
      }
    )pb");

    dataset_filename_ = "synthetic_ranking_train.csv";
    dataset_test_filename_ = "synthetic_ranking_test.csv";
    pass_validation_dataset_ = true;
    preferred_format_type = "csv";
    pass_training_dataset_as_path_ = true;
    num_shards_ = 20;

    deployment_config_.set_cache_path(
        file::JoinPath(test::TmpDirectory(), "working_directory"));
  }
};

// Train and test a model on the synthetic ranking dataset.
TEST_F(DatasetSyntheticRanking, Base) {
  TrainAndEvaluateModel();
  YDF_TEST_METRIC(metric::NDCG(evaluation_), 0.7018, 0.0258, 0.7058);
}

TEST_F(DatasetSyntheticRanking, ResumeTrainingFromCheckpoint) {
  // Use 8 workers so prediction checkpoints are split into multiple shards.
  *deployment_config_.mutable_distribute() = PARSE_TEST_PROTO(R"pb(
    implementation_key: "MULTI_THREAD"
    [yggdrasil_decision_forests.distribute.proto.multi_thread] {
      num_workers: 8
    }
  )pb");
  deployment_config_.set_cache_path(file::JoinPath(
      test::TmpDirectory(), "resume_ranking_training_from_checkpoint"));
  deployment_config_.set_try_resume_training(true);
  auto* spe_config = train_config_.MutableExtension(
      distributed_gradient_boosted_trees::proto::
          distributed_gradient_boosted_trees_config);
  spe_config->mutable_gbt()->set_num_trees(10);
  spe_config->set_checkpoint_interval_trees(5);
  TrainAndEvaluateModel();
  const double expected_ndcg = metric::NDCG(evaluation_);

  const std::string checkpoint_root =
      file::JoinPath(deployment_config_.cache_path(), kFileNameCheckPoint);
  const std::string snapshot_dir =
      file::JoinPath(checkpoint_root, kFileNameSnapshot);
  ASSERT_OK_AND_ASSIGN(std::deque<int> snapshots,
                       utils::GetSnapshots(snapshot_dir));
  ASSERT_THAT(snapshots, ElementsAre(0, 5, 10));

  // Verify checkpoint metadata records num_examples and prediction shards
  // contain all training predictions (previously 0 bytes for Task::RANKING).
  proto::Checkpoint checkpoint_5;
  ASSERT_OK(file::GetBinaryProto(
      file::JoinPath(checkpoint_root, "5", "checkpoint"), &checkpoint_5,
      file::Defaults()));
  EXPECT_EQ(checkpoint_5.label_statistics().num_examples(),
            train_dataset_.nrow());
  EXPECT_EQ(checkpoint_5.num_shards(), 2);

  std::vector<std::string> prediction_shards;
  ASSERT_OK(file::Match(file::JoinPath(checkpoint_root, "5", "predictions*"),
                        &prediction_shards, file::Defaults()));
  ASSERT_EQ(prediction_shards.size(), 2);
  size_t total_prediction_bytes = 0;
  for (const auto& shard : prediction_shards) {
    ASSERT_OK_AND_ASSIGN(const std::string content, file::GetContent(shard));
    EXPECT_GT(content.size(), 0);
    total_prediction_bytes += content.size();
  }
  EXPECT_EQ(total_prediction_bytes, train_dataset_.nrow() * sizeof(float));

  // Remove the final snapshot so resuming reloads the checkpoint at iteration 5
  // (including the sharded training predictions) and trains iterations 5..9.
  ASSERT_OK(file::RecursivelyDelete(file::JoinPath(snapshot_dir, "snapshot_10"),
                                    file::Defaults()));
  ASSERT_OK_AND_ASSIGN(snapshots, utils::GetSnapshots(snapshot_dir));
  ASSERT_THAT(snapshots, ElementsAre(0, 5));

  TrainAndEvaluateModel();
  auto* gbt_model =
      dynamic_cast<const gradient_boosted_trees::GradientBoostedTreesModel*>(
          model_.get());
  ASSERT_NE(gbt_model, nullptr);
  EXPECT_EQ(gbt_model->NumTrees(), 10);
  ASSERT_OK_AND_ASSIGN(snapshots, utils::GetSnapshots(snapshot_dir));
  EXPECT_THAT(snapshots, ElementsAre(0, 5, 10));
  // LambdaMART breaks prediction ties with the manager's RNG, which resets on
  // manager restart, so compare quality rather than exact tree structure.
  EXPECT_NEAR(metric::NDCG(evaluation_), expected_ndcg, 0.02);
}

TEST_F(DatasetSyntheticRanking, BaseWithFailure) {
  *deployment_config_.mutable_distribute() = PARSE_TEST_PROTO(R"pb(
    implementation_key: "MULTI_THREAD"
    [yggdrasil_decision_forests.distribute.proto.multi_thread] {
      num_workers: 8
    }
  )pb");
  auto* spe_config = train_config_.MutableExtension(
      distributed_gradient_boosted_trees::proto::
          distributed_gradient_boosted_trees_config);
  spe_config->mutable_gbt()->set_num_trees(20);
  spe_config->set_checkpoint_interval_trees(5);
  spe_config->mutable_internal()->set_simulate_worker_failure(true);
  TrainAndEvaluateModel();
  EXPECT_GT(metric::NDCG(evaluation_), 0.6);
}

TEST_F(DatasetSyntheticRanking, RestoreCheckpointFailsOnTruncatedPredictions) {
  *deployment_config_.mutable_distribute() = PARSE_TEST_PROTO(R"pb(
    implementation_key: "MULTI_THREAD"
    [yggdrasil_decision_forests.distribute.proto.multi_thread] {
      num_workers: 8
    }
  )pb");
  deployment_config_.set_cache_path(file::JoinPath(
      test::TmpDirectory(), "restore_checkpoint_fails_on_truncated_preds"));
  deployment_config_.set_try_resume_training(true);
  pass_validation_dataset_ = false;
  auto* spe_config = train_config_.MutableExtension(
      distributed_gradient_boosted_trees::proto::
          distributed_gradient_boosted_trees_config);
  spe_config->mutable_gbt()->set_num_trees(10);
  spe_config->set_checkpoint_interval_trees(5);
  TrainAndEvaluateModel();

  const std::string checkpoint_root =
      file::JoinPath(deployment_config_.cache_path(), kFileNameCheckPoint);
  const std::string snapshot_dir =
      file::JoinPath(checkpoint_root, kFileNameSnapshot);
  ASSERT_OK(file::RecursivelyDelete(file::JoinPath(snapshot_dir, "snapshot_10"),
                                    file::Defaults()));

  std::vector<std::string> prediction_shards;
  ASSERT_OK(file::Match(file::JoinPath(checkpoint_root, "5", "predictions*"),
                        &prediction_shards, file::Defaults()));
  ASSERT_FALSE(prediction_shards.empty());
  for (const auto& shard : prediction_shards) {
    ASSERT_OK(file::SetContent(shard, ""));
  }

  ASSERT_OK_AND_ASSIGN(
      auto learner, model::GetLearner(train_config_, deployment_config_));
  const std::string dataset_path = absl::StrCat(
      "csv:", file::JoinPath(EffectiveDatasetRootDirectory(),
                             dataset_filename_));
  EXPECT_THAT(
      learner->TrainWithStatus(dataset_path, dataspec_),
      StatusIs(absl::StatusCode::kInternal,
               HasSubstr("Invalid number of training predictions")));
}

TEST(CheckConfiguration, SuccessIfNoDiscretization) {
  dataset::proto::DataSpecification data_spec;
  data_spec = PARSE_TEST_PROTO(R"pb(
    columns { type: NUMERICAL name: "num" }
    columns { type: CATEGORICAL name: "cat" }
    columns { type: HASH name: "hash" }
    columns { type: CATEGORICAL_SET name: "catset" }
  )pb");
  model::proto::DeploymentConfig deployment_config;
  deployment_config.set_cache_path(
      file::JoinPath(test::TmpDirectory(), "working_directory"));
  proto::DistributedGradientBoostedTreesTrainingConfig spe_config;
  EXPECT_OK(
      internal::CheckConfiguration(deployment_config, data_spec, spe_config));
}

TEST(CheckConfiguration, FailsIfMinSumHessianWithoutHessianGain) {
  dataset::proto::DataSpecification data_spec = PARSE_TEST_PROTO(R"pb(
    columns { type: NUMERICAL name: "num" }
  )pb");
  model::proto::DeploymentConfig deployment_config;
  deployment_config.set_cache_path(
      file::JoinPath(test::TmpDirectory(), "working_directory"));
  proto::DistributedGradientBoostedTreesTrainingConfig spe_config;
  spe_config.mutable_gbt()->set_use_hessian_gain(false);
  spe_config.mutable_gbt()->set_min_sum_hessian_in_leaf(1.0);
  EXPECT_THAT(
      internal::CheckConfiguration(deployment_config, data_spec, spe_config),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("min_sum_hessian_in_leaf")));

  spe_config.mutable_gbt()->set_use_hessian_gain(true);
  EXPECT_OK(
      internal::CheckConfiguration(deployment_config, data_spec, spe_config));

  spe_config.mutable_gbt()->set_min_sum_hessian_in_leaf(-1.0);
  EXPECT_THAT(
      internal::CheckConfiguration(deployment_config, data_spec, spe_config),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("non-negative")));
}

TEST(CheckConfiguration, FailsIfRankingWithSquaredError) {
  dataset::proto::DataSpecification data_spec = PARSE_TEST_PROTO(R"pb(
    columns { type: NUMERICAL name: "num" }
  )pb");
  model::proto::DeploymentConfig deployment_config;
  deployment_config.set_cache_path(
      file::JoinPath(test::TmpDirectory(), "working_directory"));
  proto::DistributedGradientBoostedTreesTrainingConfig spe_config;
  spe_config.mutable_gbt()->set_loss(
      gradient_boosted_trees::proto::Loss::SQUARED_ERROR);

  model::proto::TrainingConfig ranking_config;
  ranking_config.set_task(model::proto::Task::RANKING);
  EXPECT_THAT(
      internal::CheckConfiguration(deployment_config, data_spec, spe_config,
                                   ranking_config),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("SQUARED_ERROR")));

  model::proto::TrainingConfig regression_config;
  regression_config.set_task(model::proto::Task::REGRESSION);
  EXPECT_OK(internal::CheckConfiguration(deployment_config, data_spec,
                                         spe_config, regression_config));

  spe_config.mutable_gbt()->set_loss(
      gradient_boosted_trees::proto::Loss::LAMBDA_MART_NDCG5);
  EXPECT_OK(internal::CheckConfiguration(deployment_config, data_spec,
                                         spe_config, ranking_config));
}

TEST(CheckConfiguration, FailsIfDiscretization) {
  dataset::proto::DataSpecification data_spec;
  data_spec = PARSE_TEST_PROTO(R"pb(
    columns { type: NUMERICAL name: "classic_numerical" }
    columns { type: DISCRETIZED_NUMERICAL name: "discnum1" }
    columns { type: DISCRETIZED_NUMERICAL name: "discnum2" }
    columns { type: CATEGORICAL name: "categorical" }
  )pb");
  model::proto::DeploymentConfig deployment_config;
  deployment_config.set_cache_path(
      file::JoinPath(test::TmpDirectory(), "working_directory"));
  proto::DistributedGradientBoostedTreesTrainingConfig spe_config;
  const auto check_configuration_result =
      internal::CheckConfiguration(deployment_config, data_spec, spe_config);
  EXPECT_THAT(check_configuration_result,
              StatusIs(absl::StatusCode::kInvalidArgument,
                       AllOf(HasSubstr("discnum1"), HasSubstr("discnum2"),
                             Not(HasSubstr("classic_numerical")),
                             Not(HasSubstr("categorical")))));
}

// A ranking group. All the items of the group have the same weight.
struct ToyRankingGroup {
  uint64_t group;
  float weight;
  std::vector<float> labels;
  std::vector<float> predictions;
};

// Ranking groups with different sizes and weights.
std::vector<ToyRankingGroup> ToyRankingGroups() {
  return {
      {0, 1.f, {3, 2, 1, 0, 0, 1}, {0.1, 0.5, 0.3, 0.9, 0.2, 0.4}},
      {1, 3.f, {1, 0}, {0.8, 0.1}},
      {2, 0.5f, {2, 0, 1}, {0.2, 0.6, 0.4}},
      {3, 2.f, {4, 1, 0, 2}, {0.7, 0.3, 0.5, 0.1}},
      // Group with zero weight.
      {4, 0.f, {1, 0}, {0.0, 0.9}},
  };
}

// Evaluates "loss" on a set of ranking groups, similarly to an evaluation
// worker.
absl::StatusOr<proto::Evaluation> EvaluateRankingGroups(
    const gradient_boosted_trees::AbstractLoss& loss,
    const absl::Span<const ToyRankingGroup> groups) {
  std::vector<float> labels;
  std::vector<float> predictions;
  std::vector<float> weights;
  std::vector<uint64_t> group_values;
  for (const auto& group : groups) {
    for (size_t item_idx = 0; item_idx < group.labels.size(); item_idx++) {
      labels.push_back(group.labels[item_idx]);
      predictions.push_back(group.predictions[item_idx]);
      weights.push_back(group.weight);
      group_values.push_back(group.group);
    }
  }
  ASSIGN_OR_RETURN(const auto cache,
                   loss.CreateRankingLossCache(labels, group_values));
  ASSIGN_OR_RETURN(const auto loss_results,
                   loss.Loss(labels, predictions, weights, cache.get(),
                             /*thread_pool=*/nullptr));
  ASSIGN_OR_RETURN(const auto* ranking_indices, cache->ranking_indices());

  proto::Evaluation evaluation;
  evaluation.set_iter_idx(0);
  evaluation.set_loss(loss_results.loss);
  *evaluation.mutable_metrics() = {loss_results.secondary_metrics.begin(),
                                   loss_results.secondary_metrics.end()};
  evaluation.set_sum_weights(
      std::accumulate(weights.begin(), weights.end(), 0.0));
  evaluation.set_num_examples(labels.size());
  evaluation.set_sum_group_weights(
      ranking_indices->SumTopGroupWeights(weights));
  return evaluation;
}

absl::StatusOr<std::unique_ptr<gradient_boosted_trees::AbstractLoss>>
CreateRankingLoss(const gradient_boosted_trees::proto::Loss loss,
                  const dataset::proto::Column& label_column) {
  gradient_boosted_trees::proto::GradientBoostedTreesTrainingConfig gbt_config;
  gbt_config.mutable_lambda_mart_ndcg()->set_ndcg_truncation(5);
  return gradient_boosted_trees::CreateLoss(loss, model::proto::Task::RANKING,
                                            label_column, gbt_config, {});
}

TEST(PartialEvaluationAggregator, ExampleWeighted) {
  const proto::Evaluation partial_1 = PARSE_TEST_PROTO(
      R"pb(
        loss: 1 metrics: 2 sum_weights: 1 num_examples: 1 iter_idx: 0
      )pb");
  const proto::Evaluation partial_2 = PARSE_TEST_PROTO(
      R"pb(
        loss: 5 metrics: 6 sum_weights: 3 num_examples: 2 iter_idx: 0
      )pb");
  internal::PartialEvaluationAggregator aggregator(
      2, gradient_boosted_trees::MetricAveraging::kExample, {});
  ASSERT_OK(aggregator.AddPartial(partial_1));
  ASSERT_OK(aggregator.AddPartial(partial_2));
  ASSERT_OK_AND_ASSIGN(const proto::Evaluation aggregated,
                       aggregator.GetAggregated(0));
  const proto::Evaluation expected = PARSE_TEST_PROTO(
      R"pb(
        loss: 4 metrics: 5 sum_weights: 4 num_examples: 3 iter_idx: 0
      )pb");
  EXPECT_THAT(aggregated, EqualsProto(expected));
}

// The NDCG of the union of partial evaluations, each on a different subset of
// groups, is equal to the NDCG on all the groups.
TEST(PartialEvaluationAggregator, RankingNDCGIsWeightedByGroup) {
  dataset::proto::Column label_column;
  label_column.set_type(dataset::proto::ColumnType::NUMERICAL);
  ASSERT_OK_AND_ASSIGN(
      const auto loss,
      CreateRankingLoss(gradient_boosted_trees::proto::LAMBDA_MART_NDCG,
                        label_column));
  const std::vector<ToyRankingGroup> groups = ToyRankingGroups();
  const absl::Span<const ToyRankingGroup> all_groups = groups;
  ASSERT_OK_AND_ASSIGN(const proto::Evaluation expected,
                       EvaluateRankingGroups(*loss, all_groups));
  EXPECT_DOUBLE_EQ(expected.sum_group_weights(), 1. + 3. + 0.5 + 2.);

  // Note: The last partial evaluation only contains a zero weight group and
  // its NDCG is undefined.
  const std::vector<absl::Span<const ToyRankingGroup>> parts = {
      all_groups.subspan(0, 1), all_groups.subspan(1, 2),
      all_groups.subspan(3, 1), all_groups.subspan(4, 1)};
  std::vector<proto::Evaluation> partials;
  for (const auto& part : parts) {
    ASSERT_OK_AND_ASSIGN(proto::Evaluation partial,
                         EvaluateRankingGroups(*loss, part));
    partials.push_back(std::move(partial));
  }

  internal::PartialEvaluationAggregator aggregator(
      partials.size(), loss->LossAveraging(),
      loss->SecondaryMetricAveragings());
  for (const auto& partial : partials) {
    ASSERT_OK(aggregator.AddPartial(partial));
  }
  ASSERT_OK_AND_ASSIGN(const proto::Evaluation aggregated,
                       aggregator.GetAggregated(0));
  EXPECT_NEAR(aggregated.loss(), expected.loss(), 1e-5);
  ASSERT_EQ(aggregated.metrics_size(), 1);
  EXPECT_NEAR(aggregated.metrics(0), expected.metrics(0), 1e-5);
  EXPECT_DOUBLE_EQ(aggregated.sum_weights(), expected.sum_weights());
  EXPECT_DOUBLE_EQ(aggregated.sum_group_weights(),
                   expected.sum_group_weights());
  EXPECT_EQ(aggregated.num_examples(), expected.num_examples());

  // Weighting the partial NDCGs by the sum of example weights is biased.
  internal::PartialEvaluationAggregator example_aggregator(
      3, gradient_boosted_trees::MetricAveraging::kExample, {});
  for (int partial_idx = 0; partial_idx < 3; partial_idx++) {
    ASSERT_OK(example_aggregator.AddPartial(partials[partial_idx]));
  }
  ASSERT_OK_AND_ASSIGN(const proto::Evaluation example_aggregated,
                       example_aggregator.GetAggregated(0));
  EXPECT_GT(std::abs(example_aggregated.metrics(0) - expected.metrics(0)),
            0.01);
}

// With the squared error loss, the RMSE and MSE are averaged over the examples
// while the NDCG is averaged over the groups.
TEST(PartialEvaluationAggregator, RankingSquaredErrorMixesWeightings) {
  dataset::proto::Column label_column;
  label_column.set_type(dataset::proto::ColumnType::NUMERICAL);
  ASSERT_OK_AND_ASSIGN(
      const auto loss,
      CreateRankingLoss(gradient_boosted_trees::proto::SQUARED_ERROR,
                        label_column));
  const std::vector<ToyRankingGroup> groups = ToyRankingGroups();
  const absl::Span<const ToyRankingGroup> all_groups = groups;
  ASSERT_OK_AND_ASSIGN(const proto::Evaluation expected,
                       EvaluateRankingGroups(*loss, all_groups));

  internal::PartialEvaluationAggregator aggregator(
      2, loss->LossAveraging(), loss->SecondaryMetricAveragings());
  for (const auto& part : {all_groups.subspan(0, 1), all_groups.subspan(1)}) {
    ASSERT_OK_AND_ASSIGN(const proto::Evaluation partial,
                         EvaluateRankingGroups(*loss, part));
    ASSERT_OK(aggregator.AddPartial(partial));
  }
  ASSERT_OK_AND_ASSIGN(const proto::Evaluation aggregated,
                       aggregator.GetAggregated(0));
  // Metrics: rmse, mse, NDCG@5.
  ASSERT_EQ(aggregated.metrics_size(), 3);
  EXPECT_NEAR(aggregated.metrics(1), expected.metrics(1), 1e-5);
  EXPECT_NEAR(aggregated.metrics(2), expected.metrics(2), 1e-5);
}

}  // namespace
}  // namespace distributed_gradient_boosted_trees
}  // namespace model
}  // namespace yggdrasil_decision_forests

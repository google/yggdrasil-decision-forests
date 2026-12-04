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

#include "yggdrasil_decision_forests/model/gradient_boosted_trees/gradient_boosted_trees.h"

#include <cmath>
#include <memory>
#include <string>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "yggdrasil_decision_forests/dataset/data_spec.h"
#include "yggdrasil_decision_forests/dataset/data_spec.pb.h"
#include "yggdrasil_decision_forests/dataset/vertical_dataset.h"
#include "yggdrasil_decision_forests/dataset/vertical_dataset_io.h"
#include "yggdrasil_decision_forests/metric/metric.pb.h"
#include "yggdrasil_decision_forests/model/abstract_model.h"
#include "yggdrasil_decision_forests/model/abstract_model.pb.h"
#include "yggdrasil_decision_forests/model/gradient_boosted_trees/gradient_boosted_trees.pb.h"
#include "yggdrasil_decision_forests/model/model_library.h"
#include "yggdrasil_decision_forests/utils/filesystem.h"
#include "yggdrasil_decision_forests/utils/test.h"

namespace yggdrasil_decision_forests {
namespace model {
namespace gradient_boosted_trees {
namespace {

std::string TestDataDir() {
  return file::JoinPath(test::DataRootDirectory(),
                        "yggdrasil_decision_forests/test_data");
}

TEST(GradientBoostedTrees, SaveAndLoadModelWithoutPrefix) {
  std::unique_ptr<model::AbstractModel> original_model;
  // TODO: Simplify this test by having it use a toy model.
  EXPECT_OK(model::LoadModel(
      file::JoinPath(TestDataDir(), "model", "adult_binary_class_gbdt"),
      &original_model));
  std::string model_path =
      file::JoinPath(test::TmpDirectory(), "saved_model_without_prefix");
  EXPECT_OK(SaveModel(model_path, original_model.get(), {}));

  std::unique_ptr<model::AbstractModel> loaded_model;
  EXPECT_OK(LoadModel(model_path, &loaded_model, {}));
  EXPECT_EQ(original_model->DescriptionAndStatistics(/*full_definition=*/true),
            loaded_model->DescriptionAndStatistics(/*full_definition=*/true));
}

TEST(GradientBoostedTrees, SaveAndLoadModelWithPrefix) {
  std::string saved_model_path =
      file::JoinPath(test::TmpDirectory(), "saved_models_with_prefixes");
  std::unique_ptr<model::AbstractModel> original_model_1;
  EXPECT_OK(model::LoadModel(
      file::JoinPath(TestDataDir(), "model", "adult_binary_class_gbdt"),
      &original_model_1));
  EXPECT_OK(SaveModel(saved_model_path, original_model_1.get(),
                      {/*file_prefix=*/"prefix_1_"}));

  std::unique_ptr<model::AbstractModel> original_model_2;
  EXPECT_OK(model::LoadModel(
      file::JoinPath(TestDataDir(), "model", "adult_binary_class_gbdt_32cat"),
      &original_model_2));
  EXPECT_OK(SaveModel(saved_model_path, original_model_2.get(),
                      {/*file_prefix=*/"prefix_2_"}));

  std::unique_ptr<model::AbstractModel> loaded_model_1;
  EXPECT_OK(LoadModel(saved_model_path, &loaded_model_1,
                      {/*file_prefix=*/"prefix_1_"}));
  EXPECT_EQ(
      original_model_1->DescriptionAndStatistics(/*full_definition=*/true),
      loaded_model_1->DescriptionAndStatistics(/*full_definition=*/true));

  std::unique_ptr<model::AbstractModel> loaded_model_2;
  EXPECT_OK(LoadModel(saved_model_path, &loaded_model_2,
                      {/*file_prefix=*/"prefix_2_"}));
  EXPECT_EQ(
      original_model_2->DescriptionAndStatistics(/*full_definition=*/true),
      loaded_model_2->DescriptionAndStatistics(/*full_definition=*/true));
}

TEST(GradientBoostedTrees, SaveAndLoadModelWithAutodetectedPrefix) {
  std::unique_ptr<model::AbstractModel> original_model;
  // TODO: Simplify this test by having it use the toy model
  // defined above.
  EXPECT_OK(model::LoadModel(
      file::JoinPath(TestDataDir(), "model", "adult_binary_class_gbdt"),
      &original_model));
  std::string model_path =
      file::JoinPath(test::TmpDirectory(), "saved_model_with_auto_prefix");
  EXPECT_OK(SaveModel(model_path, original_model.get(),
                      {/*.file_prefix =*/"prefix_1_"}));

  std::unique_ptr<model::AbstractModel> loaded_model;
  EXPECT_OK(LoadModel(model_path, &loaded_model, {}));
  EXPECT_EQ(original_model->DescriptionAndStatistics(/*full_definition=*/true),
            loaded_model->DescriptionAndStatistics(/*full_definition=*/true));
}

TEST(GradientBoostedTrees,
     FailingPrefixDetectionForMultipleModelsPerDirectory) {
  std::unique_ptr<model::AbstractModel> original_model;
  EXPECT_OK(model::LoadModel(
      file::JoinPath(TestDataDir(), "model", "adult_binary_class_gbdt"),
      &original_model));
  std::string model_path =
      file::JoinPath(test::TmpDirectory(), "saved_model_with_auto_prefix");
  ASSERT_OK(SaveModel(model_path, original_model.get(),
                      {/*.file_prefix =*/"prefix_1_"}));
  ASSERT_OK(SaveModel(model_path, original_model.get(),
                      {/*.file_prefix =*/"prefix_2_"}));

  std::unique_ptr<model::AbstractModel> loaded_model;
  EXPECT_THAT(LoadModel(model_path, &loaded_model, {}),
              test::StatusIs(absl::StatusCode::kFailedPrecondition));

  std::unique_ptr<model::AbstractModel> loaded_model_1;
  EXPECT_OK(LoadModel(model_path, &loaded_model_1,
                      /*io_options*/ {/*file_prefix=*/"prefix_1_"}));
  std::unique_ptr<model::AbstractModel> loaded_model_2;
  EXPECT_OK(LoadModel(model_path, &loaded_model_2,
                      /*io_options*/ {/*file_prefix=*/"prefix_2_"}));
}

TEST(GradientBoostedTrees, WeightedMeanAbsLeafValue) {
  decision_tree::DecisionTree tree;
  tree.CreateRoot();
  tree.mutable_root()->CreateChildren();
  tree.mutable_root()->mutable_node()->mutable_condition()->set_attribute(0);
  tree.mutable_root()
      ->mutable_node()
      ->mutable_condition()
      ->mutable_condition()
      ->mutable_higher_condition()
      ->set_threshold(1);
  auto* pos = tree.mutable_root()
                  ->mutable_pos_child()
                  ->mutable_node()
                  ->mutable_regressor();
  pos->set_top_value(1);
  pos->set_sum_weights(1);
  auto* neg = tree.mutable_root()
                  ->mutable_neg_child()
                  ->mutable_node()
                  ->mutable_regressor();
  neg->set_top_value(-0.5);
  neg->set_sum_weights(2);

  EXPECT_NEAR(internal::WeightedMeanAbsLeafValue(tree),
              (1. * 1. + 0.5 * 2.) / 3., 0.000001);
}

TEST(GradientBoostedTrees, CompareModel) {
  std::unique_ptr<model::AbstractModel> model1;
  std::unique_ptr<model::AbstractModel> model2;

  EXPECT_OK(model::LoadModel(
      file::JoinPath(TestDataDir(), "model", "adult_binary_class_gbdt"),
      &model1));
  EXPECT_OK(model::LoadModel(
      file::JoinPath(TestDataDir(), "model", "adult_binary_class_gbdt_32cat"),
      &model2));
  EXPECT_THAT(model1->DebugCompare(*model2),
              ::testing::ContainsRegex("Dataspecs don't match"));
}

TEST(GradientBoostedTrees, Serialize) {
  std::unique_ptr<model::AbstractModel> original_model;
  EXPECT_OK(model::LoadModel(
      file::JoinPath(TestDataDir(), "model", "adult_binary_class_gbdt"),
      &original_model));

  ASSERT_OK_AND_ASSIGN(const std::string serialized_model,
                       SerializeModel(*original_model));
  ASSERT_OK_AND_ASSIGN(const auto loaded_model,
                       DeserializeModel(serialized_model));

  EXPECT_EQ(original_model->DebugCompare(*loaded_model), "");
}

TEST(GradientBoostedTrees, EarlyStoppingNotSetWhenSavedModelDoesNotHaveIt) {
  std::unique_ptr<model::AbstractModel> original_model;
  EXPECT_OK(model::LoadModel(
      file::JoinPath(TestDataDir(), "model", "adult_binary_class_gbdt"),
      &original_model));
  auto* gbt_model =
      dynamic_cast<model::gradient_boosted_trees::GradientBoostedTreesModel*>(
          original_model.get());
  EXPECT_FALSE(gbt_model->early_stopping_triggered().has_value());
}

TEST(GradientBoostedTrees, EarlyStoppingNotSetAtInitialization) {
  GradientBoostedTreesModel model;
  EXPECT_FALSE(model.early_stopping_triggered().has_value());
  EXPECT_THAT(model.DescriptionAndStatistics(),
              testing::HasSubstr("Early stopping triggered: NOT_SET"));
}

TEST(GradientBoostedTrees, EarlyStoppingNotSetIfModelNotTrained) {
  GradientBoostedTreesModel model;

  EXPECT_FALSE(model.early_stopping_triggered().has_value());

  model.set_task(model::proto::CLASSIFICATION);
  model.set_loss(proto::Loss::BINOMIAL_LOG_LIKELIHOOD, {});
  dataset::AddColumn("label", dataset::proto::ColumnType::CATEGORICAL,
                     model.mutable_data_spec());
  model.set_label_col_idx(0);
  model.mutable_initial_predictions()->push_back(0);
  model.set_num_trees_per_iter(1);

  std::string model_path =
      file::JoinPath(test::TmpDirectory(), "saved_model_not_trained");
  EXPECT_OK(SaveModel(model_path, &model, {}));

  std::unique_ptr<model::AbstractModel> loaded_model;
  EXPECT_OK(LoadModel(model_path, &loaded_model, {}));
  auto* gbt_model =
      dynamic_cast<GradientBoostedTreesModel*>(loaded_model.get());

  EXPECT_FALSE(gbt_model->early_stopping_triggered().has_value());
}

TEST(GradientBoostedTrees, NDCGTruncationLegacyModel) {
  std::unique_ptr<model::AbstractModel> model;
  EXPECT_OK(model::LoadModel(
      file::JoinPath(TestDataDir(), "model", "synthetic_ranking_gbdt"),
      &model));
  const auto* gbt_model = dynamic_cast<
      const model::gradient_boosted_trees::GradientBoostedTreesModel*>(
      model.get());
  ASSERT_EQ(gbt_model->loss(), proto::LAMBDA_MART_NDCG5);
  std::string description = gbt_model->DescriptionAndStatistics();
  EXPECT_THAT(description, testing::HasSubstr("LAMBDA_MART_NDCG5@5"));
}

TEST(GradientBoostedTrees, XENDCGTruncation) {
  std::unique_ptr<model::AbstractModel> model;
  EXPECT_OK(model::LoadModel(
      file::JoinPath(TestDataDir(), "model", "synthetic_ranking_gbdt_xe_ndcg"),
      &model));
  const auto* gbt_model = dynamic_cast<
      const model::gradient_boosted_trees::GradientBoostedTreesModel*>(
      model.get());
  ASSERT_EQ(gbt_model->loss(), proto::XE_NDCG_MART);
  std::string description = gbt_model->DescriptionAndStatistics();
  EXPECT_THAT(description, testing::HasSubstr("XE_NDCG_MART@5"));
}

TEST(GradientBoostedTrees, NDCGTruncationNonRankingModel) {
  std::unique_ptr<model::AbstractModel> model;
  EXPECT_OK(model::LoadModel(
      file::JoinPath(TestDataDir(), "model", "adult_binary_class_gbdt"),
      &model));
  const auto* gbt_model = dynamic_cast<
      const model::gradient_boosted_trees::GradientBoostedTreesModel*>(
      model.get());
  ASSERT_EQ(gbt_model->loss(), proto::BINOMIAL_LOG_LIKELIHOOD);
  std::string description = gbt_model->DescriptionAndStatistics();
  EXPECT_THAT(description, testing::HasSubstr("BINOMIAL_LOG_LIKELIHOOD\n"));
}

TEST(GradientBoostedTrees, PoissonLossWithClassificationTaskOnExample) {
  GradientBoostedTreesModel model;
  model.set_loss(proto::Loss::POISSON, {});
  model.set_task(model::proto::CLASSIFICATION);
  dataset::AddColumn("label", dataset::proto::ColumnType::CATEGORICAL,
                     model.mutable_data_spec());
  model.set_label_col_idx(0);
  model.mutable_initial_predictions()->push_back(0);
  // Note: We don't validate the model on purpose.

  // TODO: Make "Predict" return a status.
  dataset::proto::Example example;
  model::proto::Prediction prediction;
  EXPECT_DEATH(model.Predict(example, &prediction),
               "Only regression is supported with poison loss");
}

TEST(GradientBoostedTrees, PoissonLossWithClassificationTaskOnDataset) {
  GradientBoostedTreesModel model;
  model.set_loss(proto::Loss::POISSON, {});
  model.set_task(model::proto::CLASSIFICATION);
  dataset::AddColumn("label", dataset::proto::ColumnType::CATEGORICAL,
                     model.mutable_data_spec());
  model.set_label_col_idx(0);
  model.mutable_initial_predictions()->push_back(0);
  // Note: We don't validate the model on purpose.

  dataset::VerticalDataset dataset;
  dataset.set_data_spec(model.data_spec());
  EXPECT_OK(dataset.CreateColumnsFromDataspec());

  // TODO: Make "Predict" return a status.
  model::proto::Prediction prediction;
  EXPECT_DEATH(model.Predict(dataset, 0, &prediction),
               "Only regression is supported with poison loss");
}

TEST(GradientBoostedTrees, ValidatePoissonLossWithRankingTaskFails) {
  GradientBoostedTreesModel model;
  model.set_loss(proto::Loss::POISSON, {});
  model.set_task(model::proto::RANKING);
  dataset::AddColumn("label", dataset::proto::ColumnType::NUMERICAL,
                     model.mutable_data_spec());
  dataset::AddColumn("group", dataset::proto::ColumnType::HASH,
                     model.mutable_data_spec());
  model.set_label_col_idx(0);
  model.set_ranking_group_col(1);
  model.mutable_initial_predictions()->push_back(0);
  model.set_num_trees_per_iter(1);

  EXPECT_THAT(model.Validate(),
              test::StatusIs(absl::StatusCode::kInvalidArgument,
                             "only compatible with the REGRESSION task"));
}

TEST(GradientBoostedTrees, GetLossName) {
  GradientBoostedTreesModel model;

  // Default loss
  EXPECT_EQ(model.GetLossName(), "DEFAULT");

  // Loss without configuration
  model.set_loss(proto::Loss::BINOMIAL_LOG_LIKELIHOOD, {});
  EXPECT_EQ(model.GetLossName(), "BINOMIAL_LOG_LIKELIHOOD");

  // Loss with configuration
  proto::LossConfiguration loss_config;
  loss_config.mutable_lambda_mart_ndcg()->set_ndcg_truncation(5);
  model.set_loss(proto::Loss::LAMBDA_MART_NDCG5, loss_config);
  EXPECT_EQ(model.GetLossName(), "LAMBDA_MART_NDCG5@5");

  loss_config.mutable_lambda_mart_ndcg()->set_ndcg_truncation(10);
  model.set_loss(proto::Loss::LAMBDA_MART_NDCG5, loss_config);
  EXPECT_EQ(model.GetLossName(), "LAMBDA_MART_NDCG5@10");

  model.set_loss(proto::Loss::XE_NDCG_MART, loss_config);
  EXPECT_EQ(model.GetLossName(), "XE_NDCG_MART@10");
}

TEST(GradientBoostedTrees, TrainingLogToEvaluationResultsRmse) {
  const float kRmseValue = 2.0f;
  proto::TrainingLogs training_logs;
  training_logs.add_secondary_metric_names("rmse");
  proto::TrainingLogs::Entry entry;
  entry.set_validation_loss(kRmseValue);
  entry.add_validation_secondary_metrics(kRmseValue);
  model::proto::Task task = model::proto::Task::REGRESSION;
  dataset::proto::Column label_col_spec;
  proto::LossConfiguration loss_config;

  const auto evaluation = internal::TrainingLogToEvaluationResults(
      entry, training_logs, task, label_col_spec, loss_config, "SQUARED_ERROR",
      internal::TrainingLogEvaluationSet::kValidation);

  ASSERT_TRUE(evaluation.has_regression());
  ASSERT_TRUE(evaluation.regression().has_sum_square_error());
  EXPECT_EQ(evaluation.count_predictions(), 1.f);
  EXPECT_FLOAT_EQ(evaluation.regression().sum_square_error(),
                  kRmseValue * kRmseValue);

  const float recovered_rmse =
      std::sqrt(evaluation.regression().sum_square_error() /
                evaluation.count_predictions());
  EXPECT_FLOAT_EQ(recovered_rmse, kRmseValue);
}

class OutputLogitsTest : public testing::TestWithParam<bool> {};

TEST_P(OutputLogitsTest, OutputLogitsBinaryClassification) {
  const bool use_predict_on_example = GetParam();
  std::unique_ptr<model::AbstractModel> model;
  EXPECT_OK(model::LoadModel(
      file::JoinPath(TestDataDir(), "model", "adult_binary_class_gbdt"),
      &model));
  auto* gbt_model =
      dynamic_cast<model::gradient_boosted_trees::GradientBoostedTreesModel*>(
          model.get());
  ASSERT_EQ(gbt_model->loss(), proto::BINOMIAL_LOG_LIKELIHOOD);

  dataset::VerticalDataset dataset;
  EXPECT_OK(dataset::LoadVerticalDataset(
      absl::StrCat("csv:",
                   file::JoinPath(TestDataDir(), "dataset", "adult_test.csv")),
      gbt_model->data_spec(), &dataset));

  for (int i = 0; i < 100 && i < dataset.nrow(); ++i) {
    gbt_model->set_output_logits(false);
    model::proto::Prediction prediction_proba;
    if (use_predict_on_example) {
      dataset::proto::Example example;
      dataset.ExtractExample(i, &example);
      gbt_model->Predict(example, &prediction_proba);
    } else {
      gbt_model->Predict(dataset, i, &prediction_proba);
    }
    EXPECT_FALSE(prediction_proba.classification().has_logits());

    gbt_model->set_output_logits(true);
    model::proto::Prediction prediction_logit;
    gbt_model->Predict(dataset, i, &prediction_logit);
    EXPECT_TRUE(prediction_logit.classification().has_logits());
    EXPECT_TRUE(prediction_logit.classification().has_distribution());

    const float proba =
        prediction_proba.classification().distribution().counts(2);
    const float logit = prediction_logit.classification().logits().counts(2);

    EXPECT_EQ(proba,
              prediction_logit.classification().distribution().counts(2));
    EXPECT_NEAR(proba, 1.f / (1.f + std::exp(-logit)), 0.0001f);
  }
}

TEST_P(OutputLogitsTest, OutputLogitsMultiClassClassification) {
  const bool use_predict_on_example = GetParam();
  std::unique_ptr<model::AbstractModel> model;
  EXPECT_OK(model::LoadModel(
      file::JoinPath(TestDataDir(), "model", "iris_multi_class_gbdt"), &model));
  auto* gbt_model =
      dynamic_cast<model::gradient_boosted_trees::GradientBoostedTreesModel*>(
          model.get());
  ASSERT_EQ(gbt_model->loss(), proto::MULTINOMIAL_LOG_LIKELIHOOD);

  dataset::VerticalDataset dataset;
  EXPECT_OK(dataset::LoadVerticalDataset(
      absl::StrCat("csv:",
                   file::JoinPath(TestDataDir(), "dataset", "iris.csv")),
      gbt_model->data_spec(), &dataset));

  for (int i = 0; i < 100 && i < dataset.nrow(); ++i) {
    gbt_model->set_output_logits(false);
    model::proto::Prediction prediction_proba;
    if (use_predict_on_example) {
      dataset::proto::Example example;
      dataset.ExtractExample(i, &example);
      gbt_model->Predict(example, &prediction_proba);
    } else {
      gbt_model->Predict(dataset, i, &prediction_proba);
    }
    EXPECT_FALSE(prediction_proba.classification().has_logits());

    gbt_model->set_output_logits(true);
    model::proto::Prediction prediction_logit;
    gbt_model->Predict(dataset, i, &prediction_logit);
    EXPECT_TRUE(prediction_logit.classification().has_logits());
    EXPECT_TRUE(prediction_logit.classification().has_distribution());

    float sum_exp_logits = 0;
    for (int j = 1;
         j < prediction_logit.classification().logits().counts_size(); ++j) {
      sum_exp_logits +=
          std::exp(prediction_logit.classification().logits().counts(j));
    }

    for (int j = 1;
         j < prediction_logit.classification().distribution().counts_size();
         ++j) {
      const float proba =
          prediction_proba.classification().distribution().counts(j);
      const float logit = prediction_logit.classification().logits().counts(j);
      EXPECT_EQ(proba,
                prediction_logit.classification().distribution().counts(j));
      EXPECT_NEAR(proba, std::exp(logit) / sum_exp_logits, 0.0001f);
    }
  }
}

INSTANTIATE_TEST_SUITE_P(UseExamplePredict, OutputLogitsTest, testing::Bool());

}  // namespace
}  // namespace gradient_boosted_trees
}  // namespace model
}  // namespace yggdrasil_decision_forests

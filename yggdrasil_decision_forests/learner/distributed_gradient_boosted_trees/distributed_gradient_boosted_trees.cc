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

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "yggdrasil_decision_forests/dataset/data_spec.pb.h"
#include "yggdrasil_decision_forests/dataset/formats.h"
#include "yggdrasil_decision_forests/dataset/vertical_dataset.h"
#include "yggdrasil_decision_forests/learner/abstract_learner.h"
#include "yggdrasil_decision_forests/learner/decision_tree/generic_parameters.h"
#include "yggdrasil_decision_forests/learner/decision_tree/label.h"
#include "yggdrasil_decision_forests/learner/distributed_decision_tree/dataset_cache/column_cache.h"
#include "yggdrasil_decision_forests/learner/distributed_decision_tree/dataset_cache/dataset_cache.h"
#include "yggdrasil_decision_forests/learner/distributed_decision_tree/load_balancer/load_balancer.h"
#include "yggdrasil_decision_forests/learner/distributed_decision_tree/splitter.h"
#include "yggdrasil_decision_forests/learner/distributed_decision_tree/training.h"
#include "yggdrasil_decision_forests/learner/distributed_gradient_boosted_trees/common.h"
#include "yggdrasil_decision_forests/learner/distributed_gradient_boosted_trees/worker.pb.h"
#include "yggdrasil_decision_forests/learner/gradient_boosted_trees/gradient_boosted_trees.h"
#include "yggdrasil_decision_forests/learner/gradient_boosted_trees/loss/loss_interface.h"
#include "yggdrasil_decision_forests/learner/gradient_boosted_trees/loss/loss_library.h"
#include "yggdrasil_decision_forests/learner/gradient_boosted_trees/loss/loss_utils.h"
#include "yggdrasil_decision_forests/model/abstract_model.h"
#include "yggdrasil_decision_forests/model/decision_tree/decision_tree.h"
#include "yggdrasil_decision_forests/model/gradient_boosted_trees/gradient_boosted_trees.h"
#include "yggdrasil_decision_forests/utils/distribute/core.h"
#include "yggdrasil_decision_forests/utils/filesystem.h"
#include "yggdrasil_decision_forests/utils/hyper_parameters.h"
#include "yggdrasil_decision_forests/utils/logging.h"
#include "yggdrasil_decision_forests/utils/random.h"
#include "yggdrasil_decision_forests/utils/sharded_io.h"
#include "yggdrasil_decision_forests/utils/snapshot.h"
#include "yggdrasil_decision_forests/utils/status_macros.h"
#include "yggdrasil_decision_forests/utils/uid.h"

namespace yggdrasil_decision_forests {
namespace model {
namespace distributed_gradient_boosted_trees {

model::proto::LearnerCapabilities
DistributedGradientBoostedTreesLearner::Capabilities() const {
  model::proto::LearnerCapabilities capabilities;
  capabilities.set_resume_training(true);
  capabilities.set_support_partial_cache_dataset_format(true);
  capabilities.set_support_validation_dataset(true);
  capabilities.set_support_max_training_duration(true);
  return capabilities;
}

absl::StatusOr<std::unique_ptr<AbstractModel>>
DistributedGradientBoostedTreesLearner::TrainWithStatusImpl(
    const dataset::VerticalDataset& train_dataset,
    std::optional<std::reference_wrapper<const dataset::VerticalDataset>>
        valid_dataset) const {
  return absl::InvalidArgumentError(
      "The Distributed Gradient Boosted Tree learner does not support training "
      "from in-memory datasets (i.e. VerticalDataset in Yggdrasil Decision "
      "Forests, (non distributed) Dataset in TensorFlow Decision Forests). If "
      "your dataset is small, use the (non distributed) Gradient Boosted Tree "
      "learner (i.e. GRADIENT_BOOSTED_TREES with Yggdrasil Decision Forests, "
      "GradientBoostedTreesModel in TensorFlow Decision Forests). If your "
      "dataset is large, provide the dataset as a path (Yggdrasil Decision "
      "Forests) or use a TF Distribution Strategy (TensorFlow Decision "
      "Forests).");
}

absl::Status DistributedGradientBoostedTreesLearner::SetHyperParametersImpl(
    utils::GenericHyperParameterConsumer* generic_hyper_params) {
  RETURN_IF_ERROR(
      AbstractLearner::SetHyperParametersImpl(generic_hyper_params));
  auto* dgbt_config = training_config_.MutableExtension(
      distributed_gradient_boosted_trees::proto::
          distributed_gradient_boosted_trees_config);
  RETURN_IF_ERROR(gradient_boosted_trees::internal::SetHyperParameters(
      generic_hyper_params, dgbt_config->mutable_gbt()));

  {
    const auto hparam = generic_hyper_params->Get(
        kHParamMaxUniqueValuesForDiscretizedNumerical);
    if (hparam.has_value()) {
      dgbt_config->mutable_create_cache()
          ->set_max_unique_values_for_discretized_numerical(
              hparam.value().value().integer());
    }
  }

  {
    const auto hparam = generic_hyper_params->Get(kHParamWorkerLogs);
    if (hparam.has_value()) {
      dgbt_config->set_worker_logs(hparam.value().value().categorical() ==
                                   "true");
    }
  }

  {
    const auto hparam =
        generic_hyper_params->Get(kHParamForceNumericalDiscretization);
    if (hparam.has_value()) {
      dgbt_config->mutable_create_cache()->set_force_numerical_discretization(
          hparam.value().value().categorical() == "true");
    }
  }

  return absl::OkStatus();
}

absl::StatusOr<model::proto::GenericHyperParameterSpecification>
DistributedGradientBoostedTreesLearner::GetGenericHyperParameterSpecification()
    const {
  ASSIGN_OR_RETURN(auto hparam_def,
                   AbstractLearner::GetGenericHyperParameterSpecification());

  hparam_def.mutable_documentation()->set_description(
      "Exact distributed version of the Gradient Boosted Tree learning "
      "algorithm. See the documentation of the non-distributed Gradient "
      "Boosted Tree learning algorithm for an introduction to GBTs.");

  model::proto::TrainingConfig config;

  using GBTL = gradient_boosted_trees::GradientBoostedTreesLearner;
  GBTL gbt_learner(config);
  ASSIGN_OR_RETURN(const auto gbt_params,
                   gbt_learner.GetGenericHyperParameterSpecification());

  // Extract a subset of supported non-distributed GBT parameters.
  for (const auto& supported_field : {
           GBTL::kHParamNumTrees,
           GBTL::kHParamShrinkage,
           GBTL::kHParamUseHessianGain,
           GBTL::kHParamL1Regularization,
           GBTL::kHParamL2Regularization,
           GBTL::kHParamL2CategoricalRegularization,
           GBTL::kHParamMinSumHessianInLeaf,
           GBTL::kHParamApplyLinkFunction,
           GBTL::kHParamLoss,
           GBTL::kHParamFocalLossAlpha,
           GBTL::kHParamFocalLossGamma,
           GBTL::kHParamNDCGTruncation,
           GBTL::kHParamXENDCGTruncation,
           GBTL::kHParamLambdaLoss,
           GBTL::kHParamMultinomialInitializeClassPriors,
           GBTL::kHParamTotalMaxNumNodes,
           decision_tree::kHParamMaxDepth,
           decision_tree::kHParamMinExamples,
           decision_tree::kHParamInSplitMinExampleCheck,
           decision_tree::kHParamKeepNonLeafLabelDistribution,
           decision_tree::kHParamNumCandidateAttributes,
           decision_tree::kHParamNumCandidateAttributesRatio,
           decision_tree::kHParamCategoricalAlgorithm,
           decision_tree::kHParamRandomCategoricalNumTrialExponent,
           decision_tree::kHParamRandomCategoricalMaxNumTrials,
       }) {
    const auto src_field = gbt_params.fields().find(supported_field);
    if (src_field == gbt_params.fields().end()) {
      return absl::InternalError(
          absl::StrCat("Could not find field ", supported_field));
    }
    hparam_def.mutable_fields()->operator[](supported_field) =
        src_field->second;
  }

  // ONE_HOT categorical splits are not supported for regression weak learners.
  {
    auto& categorical_param =
        *hparam_def.mutable_fields()
             ->at(decision_tree::kHParamCategoricalAlgorithm)
             .mutable_categorical();
    std::vector<std::string> filtered_values;
    for (const auto& value : categorical_param.possible_values()) {
      if (value != decision_tree::kCategoricalAlgorithmOneHot) {
        filtered_values.push_back(value);
      }
    }
    *categorical_param.mutable_possible_values() = {filtered_values.begin(),
                                                    filtered_values.end()};
  }

  const auto& dgbt_config =
      config.GetExtension(distributed_gradient_boosted_trees::proto::
                              distributed_gradient_boosted_trees_config);

  const auto proto_path =
      "learner/distributed_gradient_boosted_trees/"
      "distributed_gradient_boosted_trees.proto";

  {
    auto& param = hparam_def.mutable_fields()->operator[](kHParamWorkerLogs);
    param.mutable_categorical()->set_default_value(
        dgbt_config.worker_logs() ? "true" : "false");
    param.mutable_categorical()->add_possible_values("true");
    param.mutable_categorical()->add_possible_values("false");
    param.mutable_documentation()->set_proto_path(proto_path);
    param.mutable_documentation()->set_description(
        R"(If true, workers will print training logs.)");
  }

  {
    auto& param = hparam_def.mutable_fields()->operator[](
        kHParamForceNumericalDiscretization);
    param.mutable_categorical()->set_default_value(
        dgbt_config.create_cache().force_numerical_discretization() ? "true"
                                                                    : "false");
    param.mutable_categorical()->add_possible_values("true");
    param.mutable_categorical()->add_possible_values("false");
    param.mutable_documentation()->set_proto_path(proto_path);
    param.mutable_documentation()->set_description(
        R"(If false, only the numerical column safisfying "max_unique_values_for_discretized_numerical" will be discretized. If true, all the numerical columns will be discretized. Columns with more than "max_unique_values_for_discretized_numerical" unique values will be approximated with "max_unique_values_for_discretized_numerical" bins. This parameter will impact the model training.)");
  }

  {
    auto& param = hparam_def.mutable_fields()->operator[](
        kHParamMaxUniqueValuesForDiscretizedNumerical);
    param.mutable_integer()->set_minimum(1);
    param.mutable_integer()->set_default_value(
        dgbt_config.create_cache()
            .max_unique_values_for_discretized_numerical());
    param.mutable_documentation()->set_proto_path(proto_path);
    param.mutable_documentation()->set_description(
        R"(Maximum number of unique value of a numerical feature to allow its pre-discretization. In case of large datasets, discretized numerical features with a small number of unique values are more efficient to learn than classical / non-discretized numerical features. This parameter does not impact the final model. However, it can speed-up or slown the training.)");
  }

  return hparam_def;
}

absl::StatusOr<model::proto::HyperParameterSpace>
DistributedGradientBoostedTreesLearner::PredefinedHyperParameterSpace() const {
  using GBTL = gradient_boosted_trees::GradientBoostedTreesLearner;
  model::proto::HyperParameterSpace space;

  decision_tree::PredefinedHyperParameterCategoricalSpace(&space);

  {
    auto* field = space.add_fields();
    field->set_name(decision_tree::kHParamMaxDepth);
    auto* cands = field->mutable_discrete_candidates();
    cands->add_possible_values()->set_integer(3);
    cands->add_possible_values()->set_integer(4);
    cands->add_possible_values()->set_integer(6);
    cands->add_possible_values()->set_integer(8);
  }

  {
    auto* field = space.add_fields();
    field->set_name(GBTL::kHParamShrinkage);
    auto* cands = field->mutable_discrete_candidates();
    cands->add_possible_values()->set_real(0.02);
    cands->add_possible_values()->set_real(0.05);
    cands->add_possible_values()->set_real(0.10);
  }

  {
    auto* field = space.add_fields();
    field->set_name(decision_tree::kHParamMinExamples);
    auto* cands = field->mutable_discrete_candidates();
    cands->add_possible_values()->set_integer(5);
    cands->add_possible_values()->set_integer(7);
    cands->add_possible_values()->set_integer(10);
    cands->add_possible_values()->set_integer(20);
  }

  {
    auto* field = space.add_fields();
    field->set_name(decision_tree::kHParamNumCandidateAttributesRatio);
    auto* cands = field->mutable_discrete_candidates();
    cands->add_possible_values()->set_real(0.2);
    cands->add_possible_values()->set_real(0.5);
    cands->add_possible_values()->set_real(0.9);
    cands->add_possible_values()->set_real(1.0);
  }

  {
    auto* field = space.add_fields();
    field->set_name(GBTL::kHParamUseHessianGain);
    auto* cands = field->mutable_discrete_candidates();
    cands->add_possible_values()->set_categorical("true");
    cands->add_possible_values()->set_categorical("false");
  }

  return space;
}

absl::StatusOr<std::unique_ptr<AbstractModel>>
DistributedGradientBoostedTreesLearner::TrainWithStatusImpl(
    const absl::string_view typed_path,
    const dataset::proto::DataSpecification& data_spec,
    const std::optional<std::string>& typed_valid_path) const {
  internal::Monitoring monitoring;

  // Extract and check the configuration.
  auto config = training_config();
  model::proto::TrainingConfigLinking config_link;
  RETURN_IF_ERROR(
      AbstractLearner::LinkTrainingConfig(config, data_spec, &config_link));
  auto& spe_config = *config.MutableExtension(
      proto::distributed_gradient_boosted_trees_config);
  RETURN_IF_ERROR(internal::SetDefaultHyperParameters(config, config_link,
                                                      data_spec, &spe_config));
  RETURN_IF_ERROR(
      internal::CheckConfiguration(deployment_, data_spec, spe_config, config));

  // Working directory.
  auto work_directory = deployment().cache_path();
  if (!deployment().try_resume_training()) {
    work_directory = file::JoinPath(
        work_directory, absl::StrCat(std::random_device{}(), "_",
                                     absl::ToUnixMicros(absl::Now())));
  }
  auto updated_deployment = deployment();
  updated_deployment.mutable_distribute()->set_working_directory(
      work_directory);

  // Detect if the training dataset is a stored in the dataset cache format
  // directly, or if the conversion should be done first.
  std::string train_path, train_prefix;
  ASSIGN_OR_RETURN(std::tie(train_prefix, train_path),
                   dataset::SplitTypeAndPath(typed_path));

  std::string dataset_cache_path =
      file::JoinPath(work_directory, kFileNameDatasetCache);
  if (train_prefix == dataset::FORMAT_PARTIAL_DATASET_CACHE) {
    // The dataset is stored in the partially cache format.
    monitoring.BeginDatasetCacheCreation();
    RETURN_IF_ERROR(internal::CreateDatasetCacheFromPartialDatasetCache(
        updated_deployment, train_path, dataset_cache_path, config_link,
        spe_config, data_spec));

    // TODO: Delete the partial dataset cache.
  } else {
    // The dataset is stored in a generic format.

    // Create / resume the creation of the dataset cache.
    monitoring.BeginDatasetCacheCreation();
    RETURN_IF_ERROR(internal::CreateDatasetCache(
        updated_deployment, dataset_cache_path, config_link, spe_config,
        typed_path, data_spec));
  }

  if (typed_valid_path.has_value()) {
    // TODO: Support for validation dataset in cache format.
  }

  // Train the model.
  monitoring.BeginTraining();
  ASSIGN_OR_RETURN(
      auto model,
      internal::TrainWithCache(
          updated_deployment, config, config_link, spe_config,
          dataset_cache_path, typed_valid_path, work_directory, data_spec,
          log_directory(), &monitoring, stop_training_trigger_));
  return std::move(model);
}

namespace internal {
using ::yggdrasil_decision_forests::model::gradient_boosted_trees::
    GradientBoostedTreesModel;

absl::Status SetDefaultHyperParameters(
    const model::proto::TrainingConfig& config,
    const model::proto::TrainingConfigLinking& config_link,
    const dataset::proto::DataSpecification& data_spec,
    proto::DistributedGradientBoostedTreesTrainingConfig* const spe_config) {
  RETURN_IF_ERROR(gradient_boosted_trees::internal::SetDefaultHyperParameters(
      spe_config->mutable_gbt()));

  // TODO: Call "SetDefaultHyperParameters" of GBT.

  // Select the loss function.
  if (spe_config->mutable_gbt()->loss() ==
      gradient_boosted_trees::proto::Loss::DEFAULT) {
    ASSIGN_OR_RETURN(
        const auto default_loss,
        gradient_boosted_trees::internal::DefaultLoss(
            config.task(), data_spec.columns(config_link.label())));
    spe_config->mutable_gbt()->set_loss(default_loss);
    LOG(INFO) << "Default loss set to "
              << gradient_boosted_trees::proto::Loss_Name(
                     spe_config->mutable_gbt()->loss());
  }

  return absl::OkStatus();
}

absl::Status CheckConfiguration(
    const model::proto::DeploymentConfig& deployment,
    const dataset::proto::DataSpecification& data_spec,
    const proto::DistributedGradientBoostedTreesTrainingConfig& spe_config,
    const model::proto::TrainingConfig& config) {
  if (deployment.cache_path().empty()) {
    return absl::InvalidArgumentError(
        "deployment.cache_path is empty. Please provide a cache directory with "
        "ensemble distributed training.");
  }
  if (!deployment.distribute().working_directory().empty()) {
    return absl::InvalidArgumentError(
        "deployment.distribute.working_directory should be empty. Use "
        "deployment.cache_path to specify the cache directory.");
  }
  if (config.task() == model::proto::Task::RANKING &&
      spe_config.gbt().loss() ==
          gradient_boosted_trees::proto::Loss::SQUARED_ERROR) {
    return absl::InvalidArgumentError(
        "SQUARED_ERROR loss is not supported for RANKING in "
        "DistributedGradientBoostedTreesLearner.");
  }
  if (spe_config.gbt().min_sum_hessian_in_leaf() > 0 &&
      !spe_config.gbt().use_hessian_gain()) {
    return absl::InvalidArgumentError(
        "min_sum_hessian_in_leaf is only supported with use_hessian_gain=true.");
  }
  if (spe_config.gbt().min_sum_hessian_in_leaf() < 0) {
    return absl::InvalidArgumentError(
        "min_sum_hessian_in_leaf must be non-negative.");
  }
  // Catch columns of type DISCRETIZED_NUMERICAL.
  std::vector<std::string> discretized_numerical_columns;
  for (const auto& column : data_spec.columns()) {
    if (column.type() == dataset::proto::DISCRETIZED_NUMERICAL) {
      discretized_numerical_columns.push_back(column.name());
    }
  }
  if (!discretized_numerical_columns.empty()) {
    const auto columns_str = absl::StrJoin(discretized_numerical_columns, ", ");
    return absl::InvalidArgumentError(absl::Substitute(
        "The semantic of columns $0 is DISCRETIZED_NUMERICAL semantic (In "
        "Python, this might be done thought the `features=` or "
        "`discretize_numerical_columns=` constructor argument).\nThe "
        "Distributed Gradient Boosted Trees learner does not support "
        "DISCRETIZED_NUMERICAL features. Make the feature NUMERICAL.\nTo train "
        "a model with numerical discretization (this is often much faster),  "
        "set the hyper-parameter `force_numerical_discretization=true`.",
        columns_str));
  }
  return absl::OkStatus();
}

absl::Status CreateDatasetCacheFromPartialDatasetCache(
    const model::proto::DeploymentConfig& deployment,
    absl::string_view partial_cache_path, absl::string_view final_cache_path,
    const model::proto::TrainingConfigLinking& config_link,
    const proto::DistributedGradientBoostedTreesTrainingConfig& spe_config,
    const dataset::proto::DataSpecification& data_spec) {
  auto create_cache_config = spe_config.create_cache();
  create_cache_config.set_label_column_idx(config_link.label());
  if (config_link.has_ranking_group() && config_link.ranking_group() >= 0) {
    create_cache_config.set_group_column_idx(config_link.ranking_group());
  }
  if (config_link.has_weight_definition()) {
    if (!config_link.weight_definition().has_numerical()) {
      return absl::InvalidArgumentError(
          "Only the weighting with a numerical column is supported");
    }
    create_cache_config.set_weight_column_idx(
        config_link.weight_definition().attribute_idx());
  }

  return distributed_decision_tree::dataset_cache::
      CreateDatasetCacheFromPartialDatasetCache(
          data_spec, partial_cache_path, final_cache_path, create_cache_config,
          deployment.distribute(), /*delete_source_file=*/true);
}

absl::Status CreateDatasetCache(
    const model::proto::DeploymentConfig& deployment,
    const absl::string_view cache_path,
    const model::proto::TrainingConfigLinking& config_link,
    const proto::DistributedGradientBoostedTreesTrainingConfig& spe_config,
    const absl::string_view typed_path,
    const dataset::proto::DataSpecification& data_spec) {
  auto create_cache_config = spe_config.create_cache();
  create_cache_config.set_label_column_idx(config_link.label());
  if (config_link.has_ranking_group() && config_link.ranking_group() >= 0) {
    create_cache_config.set_group_column_idx(config_link.ranking_group());
  }
  if (config_link.has_weight_definition()) {
    if (!config_link.weight_definition().has_numerical()) {
      return absl::InvalidArgumentError(
          "Only the weighting with a numerical column is supported");
    }
    create_cache_config.set_weight_column_idx(
        config_link.weight_definition().attribute_idx());
  }
  std::vector<int> columns{config_link.features().begin(),
                           config_link.features().end()};
  RETURN_IF_ERROR(distributed_decision_tree::dataset_cache::
                      CreateDatasetCacheFromShardedFiles(
                          typed_path, data_spec, &columns, cache_path,
                          create_cache_config, deployment.distribute()));
  return absl::OkStatus();
}

namespace {

// Flushes any pending asynchronous validation evaluations on evaluation workers
// without writing checkpoint files.
absl::Status EmitFlushPendingValidation(
    distribute::AbstractManager* distribute,
    const distributed_decision_tree::LoadBalancer* load_balancer,
    PartialEvaluationAggregator* validation_aggregator) {
  int num_requests = 0;
  for (int worker_idx = load_balancer->NumWorkers();
       worker_idx < distribute->NumWorkers(); worker_idx++) {
    proto::WorkerRequest generic_request;
    generic_request.mutable_create_evaluation_checkpoint();
    RETURN_IF_ERROR(
        distribute->AsynchronousProtoRequest(generic_request, worker_idx));
    num_requests++;
  }

  for (int answer_idx = 0; answer_idx < num_requests; answer_idx++) {
    ASSIGN_OR_RETURN(
        const auto generic_result,
        distribute->NextAsynchronousProtoAnswer<proto::WorkerResult>());
    if (generic_result.request_restart_iter()) {
      RETURN_IF_ERROR(
          SkipAsyncAnswers(num_requests - answer_idx - 1, distribute));
      return absl::DataLossError(
          "Impossible to flush pending validation evaluation because an "
          "evaluation worker is not available.");
    }
    if (!generic_result.has_create_evaluation_checkpoint()) {
      return absl::InternalError(
          "Unexpected answer. Expecting CreateEvaluationCheckpoint");
    }
    for (const auto& validation :
         generic_result.create_evaluation_checkpoint().validations()) {
      RETURN_IF_ERROR(validation_aggregator->AddPartial(validation));
    }
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<
    std::unique_ptr<gradient_boosted_trees::GradientBoostedTreesModel>>
TrainWithCache(
    const model::proto::DeploymentConfig& deployment,
    const model::proto::TrainingConfig& config,
    const model::proto::TrainingConfigLinking& config_link,
    const proto::DistributedGradientBoostedTreesTrainingConfig& spe_config,
    const absl::string_view cache_path,
    const std::optional<std::string>& typed_valid_path,
    const absl::string_view work_directory,
    const dataset::proto::DataSpecification& data_spec,
    const absl::string_view& log_directory, internal::Monitoring* monitoring,
    std::atomic<bool>* stop_training_trigger) {
  RETURN_IF_ERROR(InitializeDirectoryStructure(work_directory));

  // Loss to optimize.
  ASSIGN_OR_RETURN(const auto loss, gradient_boosted_trees::CreateLoss(
                                        spe_config.gbt().loss(), config.task(),
                                        data_spec.columns(config_link.label()),
                                        spe_config.gbt(), config_link));

  // Allocate each feature to a worker.
  ASSIGN_OR_RETURN(
      const auto cache_metadata,
      distributed_decision_tree::dataset_cache::LoadCacheMetadata(cache_path));
  std::vector<int> input_features = {config_link.features().begin(),
                                     config_link.features().end()};
  ASSIGN_OR_RETURN(const auto num_all_workers,
                   distribute::NumWorkers(deployment.distribute()));

  // Determine the number of each worker type.
  int num_train_workers, num_eval_workers;
  std::vector<ValidationDataset> validation_dataset_per_worker;
  if (typed_valid_path.has_value()) {
    RETURN_IF_ERROR(DivideWorkers(num_all_workers,
                                  spe_config.ratio_evaluation_workers(),
                                  &num_train_workers, &num_eval_workers));

    // Split the validation dataset among the evaluation workers.
    ASSIGN_OR_RETURN(
        validation_dataset_per_worker,
        DivideValidationDataset(typed_valid_path.value(), num_eval_workers));
    LOG(INFO) << "Of the " << num_all_workers << " workers, use "
              << num_train_workers << " for training and " << num_eval_workers
              << " for evaluation";
  } else {
    num_train_workers = num_all_workers;
    num_eval_workers = 0;
  }

  // Accumulator of validation loss and metrics.
  PartialEvaluationAggregator validation_aggregator(
      num_eval_workers, loss->LossAveraging(),
      loss->SecondaryMetricAveragings());

  ASSIGN_OR_RETURN(auto load_balancer,
                   distributed_decision_tree::LoadBalancer::Create(
                       input_features, num_train_workers, cache_metadata,
                       spe_config.load_balancer()));

  // Initializer the distribute manager.
  ASSIGN_OR_RETURN(auto distribute_manager,
                   InitializeDistributionManager(
                       deployment, config, config_link, spe_config, cache_path,
                       work_directory, data_spec, validation_dataset_per_worker,
                       load_balancer));

  // Warn the workers that the training will start.
  RETURN_IF_ERROR(
      EmitStartTraining(distribute_manager.get(), monitoring, &load_balancer));

  utils::RandomEngine random(config.random_seed());

  // Initializer or restore the model.
  int iter_idx = 0;
  std::unique_ptr<gradient_boosted_trees::GradientBoostedTreesModel> model;
  decision_tree::proto::LabelStatistics label_statistics;

  // Minimum iter index for the creation of a new checkpoint.
  int minimum_iter_for_new_checkpoint = -1;

  auto last_checkpoint_idx =
      utils::GetGreatestSnapshot(SnapshotDirectory(work_directory));
  if (last_checkpoint_idx.ok()) {
    // Restoring the model from the checkpoint.
    iter_idx = last_checkpoint_idx.value();
    LOG(INFO) << "Resume training from iteration #" << iter_idx;
    minimum_iter_for_new_checkpoint = iter_idx + 1;
    proto::Checkpoint checkpoint_metadata;
    RETURN_IF_ERROR(RestoreManagerCheckpoint(
        last_checkpoint_idx.value(), work_directory, &model, &label_statistics,
        &checkpoint_metadata, &validation_aggregator));
    model->set_data_spec(data_spec);
    InitializeModelWithAbstractTrainingConfig(config, config_link, model.get());
    RETURN_IF_ERROR(EmitRestoreCheckpoint(
        last_checkpoint_idx.value(), checkpoint_metadata.num_shards(),
        model->num_trees_per_iter(), work_directory, distribute_manager.get(),
        monitoring, &load_balancer));
  } else {
    // Initializing a new model.
    ASSIGN_OR_RETURN(model, InitializeModel(config, config_link, spe_config,
                                            data_spec, *loss));
    // TODO: Send a ping to all the workers to make sure they all start
    // loading the dataset cache immediately (instead of waiting the first
    // request).

    LOG(INFO) << "Asking one worker for the initial label statistics";
    ASSIGN_OR_RETURN(label_statistics,
                     EmitGetLabelStatistics(distribute_manager.get(),
                                            monitoring, &load_balancer));
    LOG(INFO) << "Training dataset label statistics:\n"
              << label_statistics.DebugString();

    ASSIGN_OR_RETURN(const auto initial_predictions,
                     loss->InitialPredictions(label_statistics));
    model->set_initial_predictions(initial_predictions);
    model->set_num_trees_per_iter(initial_predictions.size());

    RETURN_IF_ERROR(EmitSetInitialPredictions(label_statistics,
                                              distribute_manager.get(),
                                              monitoring, &load_balancer));
  }

  // Name of the evaluated metrics.
  const auto metric_names = loss->SecondaryMetricNames();

  // The weak learners are predicting the loss's gradient.
  auto weak_learner_train_config = config;
  weak_learner_train_config.set_task(model::proto::Task::REGRESSION);

  const auto set_leaf_functor =
      [gbt_config = spe_config.gbt()](
          const decision_tree::proto::LabelStatistics& label_stats,
          decision_tree::proto::Node* leaf) {
        return gradient_boosted_trees::SetLeafValueWithNewtonRaphsonStep(
            gbt_config, label_stats, leaf);
      };

  Evaluation training_evaluation;
  auto time_last_checkpoint = absl::Now();
  const auto begin_training = absl::Now();

  bool stopped_by_total_max_num_nodes = false;
  LOG(INFO) << "Start tree training";
  for (; iter_idx < spe_config.gbt().num_trees(); iter_idx++) {
    if (stop_training_trigger != nullptr && *stop_training_trigger) {
      LOG(INFO) << "Training interrupted per request.";
      break;
    }

    // Create a checkpoint.
    if (iter_idx >= minimum_iter_for_new_checkpoint &&
        ShouldCreateCheckpoint(iter_idx, time_last_checkpoint, spe_config) &&
        (!last_checkpoint_idx.ok() || iter_idx > last_checkpoint_idx.value())) {
      time_last_checkpoint = absl::Now();
      last_checkpoint_idx = iter_idx;
      RETURN_IF_ERROR(CreateCheckpoint(
          iter_idx, *model, work_directory, deployment.max_kept_snapshots(),
          label_statistics, distribute_manager.get(), monitoring,
          &load_balancer, &validation_aggregator));
    }

    bool reached_total_max_num_nodes = false;
    const auto iter_status = RunIteration(
        iter_idx, config_link, spe_config, weak_learner_train_config,
        set_leaf_functor, &load_balancer, data_spec, metric_names,
        input_features, log_directory, begin_training, model.get(),
        &training_evaluation, distribute_manager.get(), &random, monitoring,
        &validation_aggregator, &reached_total_max_num_nodes);
    if (!iter_status.ok()) {
      LOG(WARNING) << "Iteration issue: " << iter_status.message();
    }

    if (absl::IsDataLoss(iter_status)) {
      // A worker was restarted and is missing data.
      LOG(WARNING) << "Re-synchronizing the workers";

      auto resync_iter_idx_status =
          utils::GetGreatestSnapshot(SnapshotDirectory(work_directory));
      if (!resync_iter_idx_status.ok()) {
        LOG(WARNING) << "No existing snapshot. Restart training from start.";
        // TODO: Restart training without rebooting the trainer.
        return absl::CancelledError(
            "A worker was restarted before any checkpoint was done.");
      }
      auto resync_iter_idx = resync_iter_idx_status.value();

      iter_idx = resync_iter_idx;
      proto::Checkpoint checkpoint_metadata;
      RETURN_IF_ERROR(RestoreManagerCheckpoint(
          resync_iter_idx, work_directory, &model, &label_statistics,
          &checkpoint_metadata, &validation_aggregator));
      model->set_data_spec(data_spec);
      InitializeModelWithAbstractTrainingConfig(config, config_link,
                                                model.get());
      RETURN_IF_ERROR(EmitRestoreCheckpoint(
          resync_iter_idx, checkpoint_metadata.num_shards(),
          model->num_trees_per_iter(), work_directory, distribute_manager.get(),
          monitoring, &load_balancer));

      minimum_iter_for_new_checkpoint = iter_idx + 1;
      // Restart this iteration.
      iter_idx--;
      continue;
    } else if (!iter_status.ok()) {
      return absl::Status(iter_status);
    }

    if (reached_total_max_num_nodes) {
      LOG(INFO) << "Model has reached total_max_num_nodes ("
                << spe_config.gbt().total_max_num_nodes()
                << "), stopping training.";
      stopped_by_total_max_num_nodes = true;
      break;
    }

    if (config.has_maximum_training_duration_seconds() &&
        (absl::Now() - begin_training) >
            absl::Seconds(config.maximum_training_duration_seconds())) {
      LOG(INFO) << "Stop training because the maximum training duration"
                << absl::Seconds(config.maximum_training_duration_seconds())
                << "s has been reached.";
      break;
    }
  }

  if (stopped_by_total_max_num_nodes) {
    // Do not write a training-worker checkpoint because EmitShareSplits in the
    // aborted iteration may have partially updated worker predictions_. Still
    // flush any pending evaluation from iteration iter_idx - 1.
    if (validation_aggregator.Active() && iter_idx > 0 &&
        (!last_checkpoint_idx.ok() || iter_idx > last_checkpoint_idx.value())) {
      RETURN_IF_ERROR(EmitFlushPendingValidation(
          distribute_manager.get(), &load_balancer, &validation_aggregator));
    }
  } else if (!last_checkpoint_idx.ok() ||
             iter_idx > last_checkpoint_idx.value()) {
    // Create the final checkpoint
    RETURN_IF_ERROR(CreateCheckpoint(
        iter_idx, *model, work_directory, deployment.max_kept_snapshots(),
        label_statistics, distribute_manager.get(), monitoring, &load_balancer,
        &validation_aggregator));
  }

  // Display the final training logs.
  std::optional<proto::Evaluation> previous_validation_evaluation;
  if (validation_aggregator.Active() && iter_idx > 0) {
    ASSIGN_OR_RETURN(previous_validation_evaluation,
                     validation_aggregator.GetAggregated(iter_idx - 1));
  }
  LOG(INFO) << "Training done. Final model: "
            << TrainingLog(*model, training_evaluation,
                           previous_validation_evaluation, spe_config,
                           metric_names, monitoring, load_balancer);

  // Finalize the model with the assumption that all the trees are used i.e. not
  // early stopping.
  if (model->training_logs().entries_size() > 0) {
    auto& last_entry = *model->mutable_training_logs()->mutable_entries(
        model->training_logs().entries_size() - 1);
    if (previous_validation_evaluation.has_value() &&
        !last_entry.has_validation_loss() &&
        last_entry.number_of_trees() == iter_idx) {
      last_entry.set_validation_loss(previous_validation_evaluation->loss());
      *last_entry.mutable_validation_secondary_metrics() = {
          previous_validation_evaluation->metrics().begin(),
          previous_validation_evaluation->metrics().end()};
    }
    if (last_entry.has_validation_loss()) {
      model->set_validation_loss(last_entry.validation_loss());
    }
  }
  model->mutable_training_logs()->set_number_of_trees_in_final_model(
      model->NumTrees() / model->num_trees_per_iter());

  // Precompute structural variable importances and leaf indices.
  RETURN_IF_ERROR(model->PrecomputeVariableImportances(
      model->AvailableStructuralVariableImportances()));
  decision_tree::SetLeafIndices(model->mutable_decision_trees());

  // Export training logs.
  if (!log_directory.empty()) {
    RETURN_IF_ERROR(gradient_boosted_trees::internal::ExportTrainingLogs(
        model->training_logs(), log_directory));
  }

  // Stop the workers.
  RETURN_IF_ERROR(distribute_manager->Done());
  return std::move(model);
}

absl::Status SkipAsyncAnswers(int num_skip,
                              distribute::AbstractManager* distribute_manager) {
  for (int i = 0; i < num_skip; i++) {
    RETURN_IF_ERROR(distribute_manager->NextAsynchronousAnswer().status());
  }
  return absl::OkStatus();
}

std::string TrainingLog(
    const gradient_boosted_trees::GradientBoostedTreesModel& model,
    const Evaluation& training_evaluation,
    const std::optional<proto::Evaluation>& previous_validation_evaliation,
    const proto::DistributedGradientBoostedTreesTrainingConfig& spe_config,
    const std::vector<std::string>& metric_names,
    internal::Monitoring* monitoring,
    const distributed_decision_tree::LoadBalancer& load_balancer) {
  // Progression.
  auto log = absl::Substitute(
      "num-trees:$0/$1",
      model.decision_trees().size() / model.num_trees_per_iter(),
      spe_config.gbt().num_trees());

  // Validation metrics.
  if (previous_validation_evaliation.has_value()) {
    absl::StrAppendFormat(&log, " valid-loss:%f",
                          previous_validation_evaliation.value().loss());
    for (int metric_idx = 0;
         metric_idx < previous_validation_evaliation.value().metrics_size();
         metric_idx++) {
      absl::StrAppendFormat(
          &log, " valid-%s:%f", metric_names[metric_idx],
          previous_validation_evaliation.value().metrics(metric_idx));
    }
  }

  // Training metrics.
  absl::StrAppendFormat(&log, " train-loss:%f", training_evaluation.loss);
  for (int metric_idx = 0; metric_idx < training_evaluation.metrics.size();
       metric_idx++) {
    absl::StrAppendFormat(&log, " train-%s:%f", metric_names[metric_idx],
                          training_evaluation.metrics[metric_idx]);
  }

  // Computation resource monitor.
  absl::StrAppend(&log, " ", monitoring->InlineLogs());

  // Load balancer.
  absl::StrAppend(&log, "\nBalancer: ", load_balancer.Info(false));
  return log;
}

absl::Status RunIteration(
    const int iter_idx, const model::proto::TrainingConfigLinking& config_link,
    const proto::DistributedGradientBoostedTreesTrainingConfig& spe_config,
    const model::proto::TrainingConfig& weak_learner_train_config,
    const decision_tree::SetLeafValueFromLabelStatsFunctor& set_leaf_functor,
    distributed_decision_tree::LoadBalancer* load_balancer,
    const dataset::proto::DataSpecification& data_spec,
    const std::vector<std::string>& metric_names,
    const std::vector<int>& features, const absl::string_view& log_directory,
    const absl::Time begin_training,
    gradient_boosted_trees::GradientBoostedTreesModel* model,
    Evaluation* training_evaluation,
    distribute::AbstractManager* distribute_manager, utils::RandomEngine* rnd,
    internal::Monitoring* monitoring,
    PartialEvaluationAggregator* validation_aggregator,
    bool* reached_total_max_num_nodes) {
  monitoring->NewIter();
  ASSIGN_OR_RETURN(const auto weak_learner_label_statistics,
                   EmitStartNewIter(iter_idx, (*rnd)(), distribute_manager,
                                    monitoring, load_balancer));

  WeakModels weak_models(model->num_trees_per_iter());
  for (int weak_model_idx = 0; weak_model_idx < weak_models.size();
       weak_model_idx++) {
    auto& weak_model = weak_models[weak_model_idx];
    ASSIGN_OR_RETURN(
        weak_model.tree_builder,
        distributed_decision_tree::TreeBuilder::Create(
            weak_learner_train_config, config_link,
            spe_config.gbt().decision_tree(),
            distributed_decision_tree::LabelAccessorType::kAutomatic,
            set_leaf_functor));

    RETURN_IF_ERROR(weak_model.tree_builder->SetRootValue(
        weak_learner_label_statistics[weak_model_idx]));
  }

  // Each layer increases the depth of the trees by one. The trees cannot be
  // deeper than "kMaxTreeDepth". max_depth=-1 means unlimited depth (capped at
  // kMaxTreeDepth).
  const int max_depth = spe_config.gbt().decision_tree().max_depth();
  const int requested_num_layers =
      (max_depth < 0) ? decision_tree::kMaxTreeDepth
                      : std::max(0, max_depth - 1);
  if (max_depth >= 0 && requested_num_layers > decision_tree::kMaxTreeDepth) {
    LOG_FIRST_N(WARNING, 1)
        << "[This message is only shown once] max_depth=" << max_depth
        << " exceeds the maximum supported tree depth ("
        << decision_tree::kMaxTreeDepth
        << "). The trees will not be grown further than this depth.";
  }
  const int max_num_layers =
      std::min(requested_num_layers, decision_tree::kMaxTreeDepth);

  for (int layer_idx = 0; layer_idx < max_num_layers; layer_idx++) {
    ASSIGN_OR_RETURN(
        const auto splits_per_weak_models,
        EmitFindSplits(spe_config, features, weak_models, distribute_manager,
                       rnd, monitoring, load_balancer));

    // Check if there is at least one open node.
    bool has_open_node = false;
    for (const auto& split_per_node : splits_per_weak_models) {
      if (NumValidSplits(split_per_node) > 0) {
        has_open_node = true;
        break;
      }
    }
    if (!has_open_node) {
      break;
    }

    // Update the tree structure and update the label statistics.
    for (int weak_model_idx = 0; weak_model_idx < weak_models.size();
         weak_model_idx++) {
      auto& weak_model = weak_models[weak_model_idx];
      RETURN_IF_ERROR(
          weak_model.tree_builder
              ->ApplySplitToTree(splits_per_weak_models[weak_model_idx])
              .status());
    }

    // Request for the workers to evaluate the splits.
    RETURN_IF_ERROR(EmitEvaluateSplits(splits_per_weak_models,
                                       distribute_manager, rnd, monitoring,
                                       load_balancer));

    // Request for the workers to share the evaluation results,
    // update the tree structures, example->node mapping and label
    // statistics
    RETURN_IF_ERROR(EmitShareSplits(splits_per_weak_models, distribute_manager,
                                    monitoring, load_balancer));
  }

  for (auto& weak_model : weak_models) {
    weak_model.tree_builder->FinalizeOpenNodesAsLeaves();
  }

  // Check total_max_num_nodes before appending the new trees.
  if (spe_config.gbt().has_total_max_num_nodes() &&
      spe_config.gbt().total_max_num_nodes() >= 0) {
    int64_t new_nodes = 0;
    for (const auto& weak_model : weak_models) {
      new_nodes += weak_model.tree_builder->tree().NumNodes();
    }
    if (model->NumNodes() + new_nodes >
        spe_config.gbt().total_max_num_nodes()) {
      if (reached_total_max_num_nodes != nullptr) {
        *reached_total_max_num_nodes = true;
      }
      return absl::OkStatus();
    }
  }

  const bool is_last_iteration = iter_idx == spe_config.gbt().num_trees() - 1;

  RETURN_IF_ERROR(EmitEndIter(
      iter_idx, is_last_iteration, weak_models, distribute_manager,
      training_evaluation, monitoring, load_balancer, validation_aggregator));

  // Move the new trees in the model.
  for (int weak_model_idx = 0; weak_model_idx < weak_models.size();
       weak_model_idx++) {
    auto& weak_model = weak_models[weak_model_idx];
    model->mutable_decision_trees()->push_back(
        std::make_unique<decision_tree::DecisionTree>(
            std::move(*weak_model.tree_builder->mutable_tree())));
  }

  // TODO: Early stopping.

  // Note: The validation evaluation is asynchronous and is generally (unless a
  // checkpoint was just made, or this is the last iteration) late by one
  // iteration.
  std::optional<proto::Evaluation> validation_evaluation;
  if (validation_aggregator->Active() && iter_idx > 0) {
    ASSIGN_OR_RETURN(validation_evaluation,
                     validation_aggregator->GetAggregated(iter_idx - 1));
    auto& previous_log = *model->mutable_training_logs()->mutable_entries(
        model->training_logs().entries_size() - 1);
    previous_log.set_validation_loss(validation_evaluation.value().loss());
    *previous_log.mutable_validation_secondary_metrics() = {
        validation_evaluation.value().metrics().begin(),
        validation_evaluation.value().metrics().end()};
  }

  // Display training logs.
  if (monitoring->ShouldDisplayLogs()) {
    LOG(INFO) << TrainingLog(*model, *training_evaluation,
                             validation_evaluation, spe_config, metric_names,
                             monitoring, *load_balancer);
  }

  // Record training logs.
  auto* log_entry = model->mutable_training_logs()->mutable_entries()->Add();
  log_entry->set_number_of_trees(iter_idx + 1);
  log_entry->set_training_loss(training_evaluation->loss);
  log_entry->set_time(absl::ToDoubleSeconds(absl::Now() - begin_training));
  *log_entry->mutable_training_secondary_metrics() = {
      training_evaluation->metrics.begin(), training_evaluation->metrics.end()};
  log_entry->mutable_validation_secondary_metrics()->Resize(
      model->training_logs().secondary_metric_names_size(), 0);

  if (validation_aggregator->Active() && is_last_iteration) {
    // In the last iteration, the last validation is done synchronously.
    ASSIGN_OR_RETURN(const auto validation_evaluation,
                     validation_aggregator->GetAggregated(iter_idx));
    log_entry->set_validation_loss(validation_evaluation.loss());
    *log_entry->mutable_validation_secondary_metrics() = {
        validation_evaluation.metrics().begin(),
        validation_evaluation.metrics().end()};
  }

  // Export training logs.
  if (!log_directory.empty() &&
      spe_config.gbt().export_logs_during_training_in_trees() > 0 &&
      ((iter_idx + 1) %
       spe_config.gbt().export_logs_during_training_in_trees()) == 0) {
    const auto begin = absl::Now();
    RETURN_IF_ERROR(gradient_boosted_trees::internal::ExportTrainingLogs(
        model->training_logs(), log_directory));
    LOG(INFO) << "Training logs exported in " << (absl::Now() - begin);
  }

  return absl::OkStatus();
}

absl::StatusOr<
    std::unique_ptr<gradient_boosted_trees::GradientBoostedTreesModel>>
InitializeModel(
    const model::proto::TrainingConfig& config,
    const model::proto::TrainingConfigLinking& config_link,
    const proto::DistributedGradientBoostedTreesTrainingConfig& spe_config,
    const dataset::proto::DataSpecification& data_spec,
    const gradient_boosted_trees::AbstractLoss& loss) {
  auto model =
      std::make_unique<gradient_boosted_trees::GradientBoostedTreesModel>();
  model->set_data_spec(data_spec);
  model->set_loss(spe_config.gbt().loss(),
                  gradient_boosted_trees::GradientBoostedTreesLearner::
                      BuildLossConfiguration(spe_config.gbt()));
  InitializeModelWithAbstractTrainingConfig(config, config_link, model.get());

  const auto secondary_metric_names = loss.SecondaryMetricNames();
  *model->mutable_training_logs()->mutable_secondary_metric_names() = {
      secondary_metric_names.begin(), secondary_metric_names.end()};

  if (model->task() == model::proto::Task::CLASSIFICATION &&
      !spe_config.gbt().apply_link_function()) {
    // The model output might not be a probability.
    model->set_classification_outputs_probabilities(false);
  }
  model->set_output_logits(!spe_config.gbt().apply_link_function());

  return std::move(model);
}

absl::Status InitializeDirectoryStructure(
    const absl::string_view work_directory) {
  // Create the directory structure.
  RETURN_IF_ERROR(file::RecursivelyCreateDir(work_directory, file::Defaults()));
  RETURN_IF_ERROR(file::RecursivelyCreateDir(
      file::JoinPath(work_directory, kFileNameCheckPoint, kFileNameSnapshot),
      file::Defaults()));
  RETURN_IF_ERROR(file::RecursivelyCreateDir(
      file::JoinPath(work_directory, kFileNameTmp), file::Defaults()));
  return absl::OkStatus();
}

absl::Status RemoveIncompleteCheckpoint(const absl::string_view work_directory,
                                        const int iter_idx) {
  // The snapshot directory does not exist before the first checkpoint, and
  // "file::Match" fails on a missing directory on some file systems (e.g. the
  // default file system).
  const auto snapshot_directory = SnapshotDirectory(work_directory);
  ASSIGN_OR_RETURN(const bool has_snapshots,
                   file::FileExists(snapshot_directory));
  std::deque<int> snapshots;
  if (has_snapshots) {
    ASSIGN_OR_RETURN(snapshots, utils::GetSnapshots(snapshot_directory));
  }
  if (std::find(snapshots.begin(), snapshots.end(), iter_idx) !=
      snapshots.end()) {
    return absl::InternalError(absl::StrCat("The checkpoint of iteration ",
                                            iter_idx, " already exists"));
  }
  const auto checkpoint_dir = file::JoinPath(
      work_directory, kFileNameCheckPoint, absl::StrCat(iter_idx));
  ASSIGN_OR_RETURN(const bool exists, file::FileExists(checkpoint_dir));
  if (!exists) {
    return absl::OkStatus();
  }
  LOG(WARNING) << "Remove the incomplete checkpoint directory "
               << checkpoint_dir;
  const absl::Status status =
      file::RecursivelyDelete(checkpoint_dir, file::Defaults());
  if (!status.ok()) {
    // Not an error: The files of the checkpoint are replaced when the
    // checkpoint is created again.
    LOG(WARNING) << "Cannot remove the incomplete checkpoint directory "
                 << checkpoint_dir << ": " << status.message();
  }
  return absl::OkStatus();
}

namespace {

// Renames the file "from" to "to". Replaces "to" if it already exists (e.g.
// left by an incomplete checkpoint). "file::Rename" does not overwrite files on
// all file systems.
absl::Status RenameAndReplace(const absl::string_view from,
                              const absl::string_view to) {
  ASSIGN_OR_RETURN(const bool exists, file::FileExists(to));
  if (exists) {
    RETURN_IF_ERROR(file::RecursivelyDelete(to, file::Defaults()));
  }
  return file::Rename(from, to, file::Defaults());
}

}  // namespace

absl::Status CreateCheckpoint(
    const int iter_idx,
    const gradient_boosted_trees::GradientBoostedTreesModel& model,
    const absl::string_view work_directory, const int max_kept_snapshots,
    const decision_tree::proto::LabelStatistics& label_statistics,
    distribute::AbstractManager* distribute_manager,
    internal::Monitoring* monitoring,
    distributed_decision_tree::LoadBalancer* load_balancer,
    PartialEvaluationAggregator* validation_aggregator) {
  monitoring->BeginStage(internal::Monitoring::kCreateCheckpoint);
  LOG(INFO) << "Start creating checkpoint for iteration " << iter_idx;
  const auto begin_create_checkpoint = absl::Now();

  proto::Checkpoint checkpoint;
  *checkpoint.mutable_label_statistics() = label_statistics;
  // Number of workers participating in the creation of the checkpoint.
  // A larger value reduces the cost of per worker, but increase the overhead
  // cost as well the chance to send a request to an interrupted worker.
  checkpoint.set_num_shards(std::max(1, distribute_manager->NumWorkers() / 4));

  const auto checkpoint_dir = file::JoinPath(
      work_directory, kFileNameCheckPoint, absl::StrCat(iter_idx));
  RETURN_IF_ERROR(RemoveIncompleteCheckpoint(work_directory, iter_idx));
  RETURN_IF_ERROR(file::RecursivelyCreateDir(checkpoint_dir, file::Defaults()));

  // Save the worker-side checkpoint content.
  // Also retrieve the "validation_aggregator" with any pending evaluation on
  // the validation dataset.
  RETURN_IF_ERROR(EmitCreateCheckpoint(
      iter_idx, label_statistics.num_examples(), checkpoint.num_shards(),
      work_directory, distribute_manager, monitoring, load_balancer,
      validation_aggregator));
  RETURN_IF_ERROR(validation_aggregator->Export(
      checkpoint.mutable_validation_aggregator()));

  // Save the model structure.
  RETURN_IF_ERROR(model.Save(file::JoinPath(checkpoint_dir, "model"),
                             /*io_options=*/{/*file_prefix=*/""}));

  RETURN_IF_ERROR(
      file::SetBinaryProto(file::JoinPath(checkpoint_dir, "checkpoint"),
                           checkpoint, file::Defaults()));

  // Record the snapshot. This marks the checkpoint as complete, and must be
  // done after the checkpoint content is written.
  const auto snapshot_directory = SnapshotDirectory(work_directory);
  RETURN_IF_ERROR(utils::AddSnapshot(snapshot_directory, iter_idx));

  // Remove old snapshots and their checkpoint directories.
  absl::StatusOr<std::deque<int>> snapshots =
      utils::GetSnapshots(snapshot_directory);
  if (snapshots.ok()) {
    const std::vector<int> snapshots_to_remove = utils::RemoveOldSnapshots(
        snapshot_directory, std::max(1, max_kept_snapshots), *snapshots);
    for (const int old_iter_idx : snapshots_to_remove) {
      LOG(INFO) << "Remove checkpoint at iteration " << old_iter_idx;
      const auto old_checkpoint_dir = file::JoinPath(
          work_directory, kFileNameCheckPoint, absl::StrCat(old_iter_idx));
      const absl::Status status =
          file::RecursivelyDelete(old_checkpoint_dir, file::Defaults());
      if (!status.ok()) {
        LOG(WARNING) << "Cannot remove checkpoint directory "
                     << old_checkpoint_dir << ": " << status.message();
      }
    }
  }

  LOG(INFO) << "Checkpoint created in " << absl::Now() - begin_create_checkpoint
            << " for iteration " << iter_idx;
  monitoring->EndStage(internal::Monitoring::kCreateCheckpoint);
  return absl::OkStatus();
}

absl::Status RestoreManagerCheckpoint(
    int iter_idx, absl::string_view work_directory,
    std::unique_ptr<gradient_boosted_trees::GradientBoostedTreesModel>* model,
    decision_tree::proto::LabelStatistics* label_statistics,
    proto::Checkpoint* checkpoint,
    PartialEvaluationAggregator* validation_aggregator) {
  LOG(INFO) << "Restoring model from checkpoint at iteration " << iter_idx;
  const auto checkpoint_dir = file::JoinPath(
      work_directory, kFileNameCheckPoint, absl::StrCat(iter_idx));
  RETURN_IF_ERROR(
      file::GetBinaryProto(file::JoinPath(checkpoint_dir, "checkpoint"),
                           checkpoint, file::Defaults()));
  *label_statistics = checkpoint->label_statistics();
  *model =
      std::make_unique<gradient_boosted_trees::GradientBoostedTreesModel>();
  RETURN_IF_ERROR(model->get()->Load(file::JoinPath(checkpoint_dir, "model"),
                                     /*io_options=*/{/*file_prefix=*/""}));

  RETURN_IF_ERROR(
      validation_aggregator->Import(checkpoint->validation_aggregator()));
  return absl::OkStatus();
}

bool ShouldCreateCheckpoint(
    int iter_idx, const absl::Time& time_last_checkpoint,
    const proto::DistributedGradientBoostedTreesTrainingConfig& spe_config) {
  if (iter_idx == 0) {
    return true;
  }

  if (spe_config.checkpoint_interval_trees() >= 0 &&
      (iter_idx % spe_config.checkpoint_interval_trees()) == 0) {
    return true;
  }

  if (spe_config.checkpoint_interval_seconds() >= 0 &&
      (absl::Now() - time_last_checkpoint >=
       absl::Seconds(spe_config.checkpoint_interval_seconds()))) {
    return true;
  }

  return false;
}

absl::StatusOr<std::unique_ptr<distribute::AbstractManager>>
InitializeDistributionManager(
    const model::proto::DeploymentConfig& deployment,
    const model::proto::TrainingConfig& config,
    const model::proto::TrainingConfigLinking& config_link,
    const proto::DistributedGradientBoostedTreesTrainingConfig& spe_config,
    absl::string_view cache_path, absl::string_view work_directory,
    const dataset::proto::DataSpecification& data_spec,
    const std::vector<ValidationDataset>& validation_dataset_per_worker,
    const distributed_decision_tree::LoadBalancer& load_balancer) {
  proto::WorkerWelcome welcome;
  welcome.set_work_directory(std::string(work_directory));
  welcome.set_cache_path(std::string(cache_path));
  *welcome.mutable_train_config() = config;
  *welcome.mutable_train_config_linking() = config_link;
  *welcome.mutable_deployment_config() = deployment;
  *welcome.mutable_dataspec() = data_spec;
  welcome.set_num_train_workers(load_balancer.NumWorkers());
  *welcome.mutable_validation_dataset_per_worker() = {
      validation_dataset_per_worker.begin(),
      validation_dataset_per_worker.end()};

  // Copy "load_balancer" to "welcome.feature_ownership()".
  const auto feature_ownership = load_balancer.FeaturesPerWorkers();
  welcome.mutable_owned_features()->Reserve(feature_ownership.size());
  for (const auto& src : feature_ownership) {
    auto* dst = welcome.mutable_owned_features()->Add();
    *dst->mutable_features() = {src.begin(), src.end()};
  }

  return distribute::CreateManager(
      deployment.distribute(),
      /*worker_name=*/"DISTRIBUTED_GRADIENT_BOOSTED_TREES",
      /*welcome_blob=*/welcome.SerializeAsString(),
      // Number of evaluation split sharing at the same time.
      /*parallel_execution_per_worker=*/10);
}

absl::StatusOr<decision_tree::proto::LabelStatistics> EmitGetLabelStatistics(
    distribute::AbstractManager* distribute, internal::Monitoring* monitoring,
    distributed_decision_tree::LoadBalancer* load_balancer) {
  monitoring->BeginStage(internal::Monitoring::kGetLabelStatistics);
  proto::WorkerRequest generic_request;
  // The request has not payload.
  generic_request.mutable_get_label_statistics();

  // Select one worker at random.
  ASSIGN_OR_RETURN(
      auto generic_answer,
      distribute->BlockingProtoRequest<proto::WorkerResult>(generic_request));
  if (!generic_answer.has_get_label_statistics()) {
    return absl::InternalError(
        "Unexpected answer. Expecting GetLabelStatistics");
  }
  monitoring->EndStage(internal::Monitoring::kGetLabelStatistics);
  return std::move(*(generic_answer.mutable_get_label_statistics()
                         ->mutable_label_statistics()));
}

absl::Status EmitSetInitialPredictions(
    const decision_tree::proto::LabelStatistics& label_statistics,
    distribute::AbstractManager* distribute, internal::Monitoring* monitoring,
    distributed_decision_tree::LoadBalancer* load_balancer) {
  monitoring->BeginStage(internal::Monitoring::kSetInitialPredictions);
  proto::WorkerRequest generic_request;
  auto& request = *generic_request.mutable_set_initial_predictions();
  *request.mutable_label_statistics() = label_statistics;

  // TODO: Implement multicast operations.
  for (int worker_idx = 0; worker_idx < distribute->NumWorkers();
       worker_idx++) {
    RETURN_IF_ERROR(
        distribute->AsynchronousProtoRequest(generic_request, worker_idx));
  }

  // TODO: No need for an answer.
  for (int reply_idx = 0; reply_idx < distribute->NumWorkers(); reply_idx++) {
    ASSIGN_OR_RETURN(
        const auto generic_result,
        distribute->NextAsynchronousProtoAnswer<proto::WorkerResult>());
    if (!generic_result.has_set_initial_predictions()) {
      return absl::InternalError(
          "Unexpected answer. Expecting SetInitialPredictions");
    }
  }
  monitoring->EndStage(internal::Monitoring::kSetInitialPredictions);
  return absl::OkStatus();
}

absl::StatusOr<std::vector<decision_tree::proto::LabelStatistics>>
EmitStartNewIter(const int iter_idx,
                 const utils::RandomEngine::result_type seed,
                 distribute::AbstractManager* distribute,
                 internal::Monitoring* monitoring,
                 distributed_decision_tree::LoadBalancer* load_balancer) {
  monitoring->BeginStage(internal::Monitoring::kStartNewIter);
  std::vector<decision_tree::proto::LabelStatistics> root_label_statistics;

  proto::WorkerRequest generic_request;
  auto& request = *generic_request.mutable_start_new_iter();
  request.set_iter_idx(iter_idx);
  request.set_iter_uid(utils::GenUniqueId());
  request.set_seed(seed);

  // TODO: Implement multicast operations.
  for (int worker_idx = 0; worker_idx < load_balancer->NumWorkers();
       worker_idx++) {
    RETURN_IF_ERROR(
        distribute->AsynchronousProtoRequest(generic_request, worker_idx));
  }

  // TODO: No need for an answer.
  for (int reply_idx = 0; reply_idx < load_balancer->NumWorkers();
       reply_idx++) {
    ASSIGN_OR_RETURN(
        const auto generic_result,
        distribute->NextAsynchronousProtoAnswer<proto::WorkerResult>());

    if (generic_result.request_restart_iter()) {
      RETURN_IF_ERROR(SkipAsyncAnswers(
          load_balancer->NumWorkers() - reply_idx - 1, distribute));
      return absl::DataLossError("");
    }
    if (!generic_result.has_start_new_iter()) {
      return absl::InternalError("Unexpected answer. Expecting StartNewIter.");
    }
    const auto& result = generic_result.start_new_iter();

    if (root_label_statistics.empty()) {
      root_label_statistics = {result.label_statistics().begin(),
                               result.label_statistics().end()};
    }
  }
  monitoring->EndStage(internal::Monitoring::kStartNewIter);
  return root_label_statistics;
}

absl::StatusOr<std::vector<distributed_decision_tree::SplitPerOpenNode>>
EmitFindSplits(
    const proto::DistributedGradientBoostedTreesTrainingConfig& spe_config,
    const std::vector<int>& features, const WeakModels& weak_models,
    distribute::AbstractManager* distribute, utils::RandomEngine* rnd,
    internal::Monitoring* monitoring,
    distributed_decision_tree::LoadBalancer* load_balancer) {
  monitoring->BeginStage(internal::Monitoring::kFindSplits);
  const auto begin = absl::Now();

  FeaturesPerWorkerWeakModelAndNode sampled_features;
  RETURN_IF_ERROR(SampleInputFeatures(spe_config, load_balancer->NumWorkers(),
                                      features, *load_balancer, weak_models,
                                      &sampled_features, rnd));

  // During of the self reported work duration for each worker. Does take into
  // account network communication or worker restarts.
  std::vector<distributed_decision_tree::LoadBalancer::Measure>
      runtime_per_workers;
  runtime_per_workers.resize(load_balancer->NumWorkers());

  std::vector<std::vector<int>> feature_per_workers;
  if (load_balancer->is_dynamic_balancing_active()) {
    feature_per_workers = load_balancer->FeaturesPerWorkers();
  }

  // Send the requests.
  int num_requests = 0;
  for (int worker_idx = 0; worker_idx < load_balancer->NumWorkers();
       worker_idx++) {
    proto::WorkerRequest generic_request;
    auto& request = *generic_request.mutable_find_splits();

    int num_selected_features;
    RETURN_IF_ERROR(ExactSampledFeaturesForWorker(
        sampled_features, worker_idx, &request, &num_selected_features));

    runtime_per_workers[worker_idx].num_features = num_selected_features;

    // Load balancing updates.
    RETURN_IF_ERROR(
        SetLoadBalancingRequest(worker_idx, load_balancer, &generic_request));

    // TODO: Only ask for splits is num_selected_features>0. Note: The
    // worker's code for FindSplit is responsible to clear the local split
    // evaluation.

    RETURN_IF_ERROR(
        distribute->AsynchronousProtoRequest(generic_request, worker_idx));
    num_requests++;
  }

  // Allocates the merged split objects.
  std::vector<distributed_decision_tree::SplitPerOpenNode>
      splits_per_weak_models(weak_models.size());
  for (int weak_model_idx = 0; weak_model_idx < weak_models.size();
       weak_model_idx++) {
    splits_per_weak_models[weak_model_idx].resize(
        weak_models[weak_model_idx].tree_builder->num_open_nodes());
  }

  // Parse the replies.

  // Number of workers doing pre-loading work.
  int num_worker_preloading = 0;

  for (int reply_idx = 0; reply_idx < num_requests; reply_idx++) {
    ASSIGN_OR_RETURN(
        const auto generic_result,
        distribute->NextAsynchronousProtoAnswer<proto::WorkerResult>());
    if (generic_result.request_restart_iter()) {
      RETURN_IF_ERROR(
          SkipAsyncAnswers(num_requests - reply_idx - 1, distribute));
      return absl::DataLossError("");
    }
    monitoring->FindSplitWorkerReplyTime(generic_result.worker_idx(),
                                         absl::Now() - begin);

    runtime_per_workers[generic_result.worker_idx()].time =
        generic_result.runtime_seconds();

    if (!generic_result.has_find_splits()) {
      return absl::InternalError("Unexpected answer. Expecting FindSplits");
    }
    const auto& result = generic_result.find_splits();
    if (result.split_per_weak_model_size() != weak_models.size()) {
      return absl::InternalError("Unexpected number of weak model splits");
    }

    // Load balancing updates.
    if (generic_result.preloading_work_in_progress()) {
      num_worker_preloading++;
    }

    for (int weak_model_idx = 0; weak_model_idx < weak_models.size();
         weak_model_idx++) {
      distributed_decision_tree::SplitPerOpenNode worker_splits;
      ConvertFromProto(result.split_per_weak_model(weak_model_idx),
                       &worker_splits);

      RETURN_IF_ERROR(distributed_decision_tree::MergeBestSplits(
          worker_splits, &splits_per_weak_models[weak_model_idx]));
    }
  }

  ASSIGN_OR_RETURN(
      const auto new_balancing,
      load_balancer->AddWorkDurationMeasurement(runtime_per_workers));

  if (num_worker_preloading == 0 && !new_balancing &&
      load_balancer->HasPendingOrder()) {
    LOG(INFO) << "Apply load balancer pending order.";
    RETURN_IF_ERROR(load_balancer->ApplyPendingOrder());
  }

  monitoring->EndStage(internal::Monitoring::kFindSplits);

  return splits_per_weak_models;
}

absl::Status EmitEvaluateSplits(
    const std::vector<distributed_decision_tree::SplitPerOpenNode>&
        splits_per_weak_models,
    distribute::AbstractManager* distribute, utils::RandomEngine* rnd,
    internal::Monitoring* monitoring,
    distributed_decision_tree::LoadBalancer* load_balancer) {
  monitoring->BeginStage(internal::Monitoring::kEvaluateSplits);

  proto::WorkerRequest generic_request;
  auto& request = *generic_request.mutable_evaluate_splits();
  for (const auto& splits : splits_per_weak_models) {
    distributed_decision_tree::ConvertToProto(
        splits, request.add_split_per_weak_model());
  }

  // TODO: Implement multicast operations.
  for (int worker_idx = 0; worker_idx < load_balancer->NumWorkers();
       worker_idx++) {
    RETURN_IF_ERROR(
        distribute->AsynchronousProtoRequest(generic_request, worker_idx));
  }

  for (int reply_idx = 0; reply_idx < load_balancer->NumWorkers();
       reply_idx++) {
    ASSIGN_OR_RETURN(
        const auto generic_result,
        distribute->NextAsynchronousProtoAnswer<proto::WorkerResult>());
    if (generic_result.request_restart_iter()) {
      RETURN_IF_ERROR(SkipAsyncAnswers(
          load_balancer->NumWorkers() - reply_idx - 1, distribute));
      return absl::DataLossError("");
    }
    if (!generic_result.has_evaluate_splits()) {
      return absl::InternalError("Unexpected answer. Expecting EvaluateSplits");
    }
  }

  monitoring->EndStage(internal::Monitoring::kEvaluateSplits);
  return absl::OkStatus();
}

absl::Status EmitShareSplits(
    const std::vector<distributed_decision_tree::SplitPerOpenNode>&
        splits_per_weak_models,
    distribute::AbstractManager* distribute, internal::Monitoring* monitoring,
    distributed_decision_tree::LoadBalancer* load_balancer) {
  monitoring->BeginStage(internal::Monitoring::kShareSplits);

  ASSIGN_OR_RETURN(const auto active_features,
                   ActiveFeatures(splits_per_weak_models));

  std::vector<int> active_feature_idxs;
  active_feature_idxs.reserve(active_features.size());
  for (const auto& active_feature : active_features) {
    active_feature_idxs.push_back(active_feature.first);
  }

  ASSIGN_OR_RETURN(auto plan,
                   load_balancer->MakeSplitSharingPlan(active_feature_idxs));

  RETURN_IF_ERROR(SetSplitsInPlan(active_features, &plan));

  for (const auto& round : plan.rounds()) {
    // Send requests.
    for (const auto& request : round.requests()) {
      proto::WorkerRequest generic_request;
      auto& share_split_request = *generic_request.mutable_share_splits();
      *share_split_request.mutable_request() = request.second;

      RETURN_IF_ERROR(
          distribute->AsynchronousProtoRequest(generic_request, request.first));
    }

    // Wait for the answer.
    for (int reply_idx = 0; reply_idx < round.requests_size(); reply_idx++) {
      ASSIGN_OR_RETURN(
          const auto generic_result,
          distribute->NextAsynchronousProtoAnswer<proto::WorkerResult>());
      if (generic_result.request_restart_iter()) {
        RETURN_IF_ERROR(SkipAsyncAnswers(round.requests_size() - reply_idx - 1,
                                         distribute));
        return absl::DataLossError(
            "Worker requested to restart the iteration.");
      }
      if (!generic_result.has_share_splits()) {
        return absl::InternalError("Unexpected answer. Expecting ShareSplits");
      }
    }
  }

  monitoring->EndStage(internal::Monitoring::kShareSplits);
  return absl::OkStatus();
}

absl::Status EmitEndIter(int iter_idx, bool is_last_iteration,
                         const WeakModels& weak_models,
                         distribute::AbstractManager* distribute,
                         std::optional<Evaluation*> training_evaluation,
                         internal::Monitoring* monitoring,
                         distributed_decision_tree::LoadBalancer* load_balancer,
                         PartialEvaluationAggregator* validation_aggregator) {
  monitoring->BeginStage(internal::Monitoring::kEndIter);

  // Request for the trainer workers.
  proto::WorkerRequest generic_trainer_request;
  auto& trainer_request = *generic_trainer_request.mutable_end_iter();
  trainer_request.set_iter_idx(iter_idx);

  // Request for the evaluation workers.
  proto::WorkerRequest generic_evaluator_request;
  auto& evaluator_request = *generic_evaluator_request.mutable_end_iter();
  evaluator_request.set_iter_idx(iter_idx);
  evaluator_request.set_synchronous_validation(is_last_iteration);
  for (const auto& weak_model : weak_models) {
    // Copy the new tree.
    // TODO: Serialize the tree only one time instead of for each worker.
    EndIterTreeProtoWriter stream(evaluator_request.add_new_trees());
    RETURN_IF_ERROR(weak_model.tree_builder->tree().WriteNodes(&stream));
  }

  // TODO: Implement multicast operations.
  for (int worker_idx = 0; worker_idx < distribute->NumWorkers();
       worker_idx++) {
    if (worker_idx < load_balancer->NumWorkers()) {
      if (training_evaluation.has_value()) {
        // The first worker is in charge of computing the training loss.
        trainer_request.set_compute_training_loss(worker_idx == 0);
      }
      RETURN_IF_ERROR(distribute->AsynchronousProtoRequest(
          generic_trainer_request, worker_idx));
    } else {
      RETURN_IF_ERROR(distribute->AsynchronousProtoRequest(
          generic_evaluator_request, worker_idx));
    }
  }

  // TODO: No need for an answer.
  for (int reply_idx = 0; reply_idx < distribute->NumWorkers(); reply_idx++) {
    ASSIGN_OR_RETURN(
        const auto generic_result,
        distribute->NextAsynchronousProtoAnswer<proto::WorkerResult>());
    if (generic_result.request_restart_iter()) {
      RETURN_IF_ERROR(SkipAsyncAnswers(distribute->NumWorkers() - reply_idx - 1,
                                       distribute));
      return absl::DataLossError("");
    }
    if (!generic_result.has_end_iter()) {
      return absl::InternalError("Unexpected answer. Expecting EndIter");
    }

    const auto& result = generic_result.end_iter();
    if (result.has_training()) {
      // Get the training loss value.
      if (!training_evaluation.has_value()) {
        return absl::InternalError("Receiving a non requested loss");
      }

      training_evaluation.value()->loss = result.training().loss();
      training_evaluation.value()->metrics = {
          result.training().metrics().begin(),
          result.training().metrics().end()};
    }

    for (const auto& validation : result.validations()) {
      // Get the validation evaluation of the previous or current iteration.
      RETURN_IF_ERROR(validation_aggregator->AddPartial(validation));
    }
  }

  monitoring->EndStage(internal::Monitoring::kEndIter);
  return absl::OkStatus();
}

absl::Status EmitRestoreCheckpoint(
    const int iter_idx, const int num_shards, const int num_weak_models,
    const absl::string_view work_directory,
    distribute::AbstractManager* distribute, internal::Monitoring* monitoring,
    distributed_decision_tree::LoadBalancer* load_balancer) {
  monitoring->BeginStage(internal::Monitoring::kRestoreCheckpoint);

  proto::WorkerRequest generic_request;
  auto& request = *generic_request.mutable_restore_checkpoint();
  request.set_iter_idx(iter_idx);
  request.set_num_shards(num_shards);
  request.set_num_weak_models(num_weak_models);
  request.set_checkpoint_dir(file::JoinPath(work_directory, kFileNameCheckPoint,
                                            absl::StrCat(iter_idx)));

  // TODO: Implement multicast operations.
  for (int worker_idx = 0; worker_idx < distribute->NumWorkers();
       worker_idx++) {
    RETURN_IF_ERROR(
        distribute->AsynchronousProtoRequest(generic_request, worker_idx));
  }

  // TODO: No need for an answer.
  for (int reply_idx = 0; reply_idx < distribute->NumWorkers(); reply_idx++) {
    ASSIGN_OR_RETURN(
        const auto generic_result,
        distribute->NextAsynchronousProtoAnswer<proto::WorkerResult>());
    if (!generic_result.has_restore_checkpoint()) {
      return absl::InternalError(
          "Unexpected answer. Expecting RestoreManagerCheckpoint. Got " +
          generic_result.DebugString());
    }
  }
  monitoring->EndStage(internal::Monitoring::kRestoreCheckpoint);
  return absl::OkStatus();
}

absl::Status EmitCreateCheckpoint(
    const int iter_idx, const size_t num_examples, const int num_shards,
    const absl::string_view work_directory,
    distribute::AbstractManager* distribute, internal::Monitoring* monitoring,
    distributed_decision_tree::LoadBalancer* load_balancer,
    PartialEvaluationAggregator* validation_aggregator) {
  const auto checkpoint_dir = file::JoinPath(
      work_directory, kFileNameCheckPoint, absl::StrCat(iter_idx));

  const int max_retries = 3 * num_shards;
  int retries = 0;

  // Examples contained in the "shard_idx" shard of a checkpoint.
  const auto shard_idx_to_example_idx_range =
      [&](const int shard_idx) -> std::pair<size_t, size_t> {
    const auto num_example_per_shard =
        (num_examples + num_shards - 1) / num_shards;
    return {std::min(num_examples, shard_idx * num_example_per_shard),
            std::min(num_examples, (shard_idx + 1) * num_example_per_shard)};
  };

  const auto build_create_checkpoint_request =
      [&](const int shard_idx, const int worker_idx) -> proto::WorkerRequest {
    proto::WorkerRequest generic_request;
    auto& request = *generic_request.mutable_create_checkpoint();
    const auto example_range = shard_idx_to_example_idx_range(shard_idx);
    request.set_begin_example_idx(example_range.first);
    request.set_end_example_idx(example_range.second);
    request.set_shard_idx(shard_idx);
    // Note: For CreateCheckpoint, generic_request.request_id() is set
    // exactly to shard_idx. If request_id and shard_idx are ever decoupled
    // in the future, maintain an explicit map of request_id -> shard_idx.
    generic_request.set_request_id(shard_idx);
    return generic_request;
  };

  // Send the checkpoint request to a subset of the training workers.
  int num_requests = 0;
  for (int shard_idx = 0; shard_idx < num_shards; shard_idx++) {
    const int worker_idx = shard_idx % load_balancer->NumWorkers();
    proto::WorkerRequest request =
        build_create_checkpoint_request(shard_idx, worker_idx);
    RETURN_IF_ERROR(distribute->AsynchronousProtoRequest(request, worker_idx));
    num_requests++;
  }

  // Send the checkpoint request to all the evaluation workers.
  //
  // Note: Exceptionnaly, we are sending two different types of requests at the
  // same time to make the checkpoint creation more efficient.
  for (int worker_idx = load_balancer->NumWorkers();
       worker_idx < distribute->NumWorkers(); worker_idx++) {
    proto::WorkerRequest generic_request;
    auto& request = *generic_request.mutable_create_evaluation_checkpoint();
    request.set_checkpoint_dir(checkpoint_dir);
    RETURN_IF_ERROR(
        distribute->AsynchronousProtoRequest(generic_request, worker_idx));
    num_requests++;
  }

  for (int answer_idx = 0; answer_idx < num_requests; answer_idx++) {
    ASSIGN_OR_RETURN(
        const auto generic_result,
        distribute->NextAsynchronousProtoAnswer<proto::WorkerResult>());

    STATUS_CHECK(generic_result.has_worker_idx());
    const bool is_training_worker =
        generic_result.worker_idx() < load_balancer->NumWorkers();

    if (generic_result.request_restart_iter()) {
      if (!is_training_worker) {
        // Evaluation worker. Just fail.
        return absl::DataLossError(
            absl::Substitute("Impossible to create a checkpoint for iter #$0 "
                             "because an evaluation worker is not available.",
                             iter_idx));
      } else {
        // Training worker. Try another worker.

        const int new_worker_idx =
            (generic_result.worker_idx() + 1) % load_balancer->NumWorkers();
        // The worker was restarted and it misses the data required to create
        // the checkpoint. Resend the request to another worker.
        LOG(WARNING) << "Worker #" << generic_result.worker_idx()
                     << " does not have the right data to create the "
                        "checkpoint. Trying worker #"
                     << new_worker_idx << " instead";

        retries++;
        if (retries > max_retries) {
          return absl::DataLossError(
              absl::Substitute("Impossible to create a checkpoint for iter #$0 "
                               "because none of the workers are available.",
                               iter_idx));
        }

        // Send the request to another worker.
        STATUS_CHECK(generic_result.has_request_id());
        const int failed_shard_idx = generic_result.request_id();
        proto::WorkerRequest request =
            build_create_checkpoint_request(failed_shard_idx, new_worker_idx);
        RETURN_IF_ERROR(
            distribute->AsynchronousProtoRequest(request, new_worker_idx));
        answer_idx--;
        continue;
      }
    }

    if (is_training_worker) {
      if (!generic_result.has_create_checkpoint()) {
        return absl::InternalError(
            "Unexpected answer. Expecting CreateCheckpoint");
      }
      const auto& result = generic_result.create_checkpoint();
      STATUS_CHECK(result.has_path());
      STATUS_CHECK(result.has_shard_idx());
      RETURN_IF_ERROR(RenameAndReplace(
          result.path(),
          file::JoinPath(
              checkpoint_dir,
              distributed_decision_tree::dataset_cache::ShardFilename(
                  "predictions", result.shard_idx(), num_shards))));
    } else {
      if (!generic_result.has_create_evaluation_checkpoint()) {
        return absl::InternalError(
            "Unexpected answer. Expecting CreateEvaluationCheckpoint");
      }
      const auto& result = generic_result.create_evaluation_checkpoint();
      for (const auto& validation : result.validations()) {
        // Get the validation evaluation of the previous or current iteration.
        RETURN_IF_ERROR(validation_aggregator->AddPartial(validation));
      }
    }
  }
  return absl::OkStatus();
}

absl::Status EmitStartTraining(
    distribute::AbstractManager* distribute, internal::Monitoring* monitoring,
    distributed_decision_tree::LoadBalancer* load_balancer) {
  monitoring->BeginStage(internal::Monitoring::kStartTraining);
  const auto begin = absl::Now();

  proto::WorkerRequest generic_request;
  generic_request.mutable_start_training();

  // TODO: Implement multicast operations.
  for (int worker_idx = 0; worker_idx < load_balancer->NumWorkers();
       worker_idx++) {
    RETURN_IF_ERROR(
        distribute->AsynchronousProtoRequest(generic_request, worker_idx));
  }

  for (int reply_idx = 0; reply_idx < load_balancer->NumWorkers();
       reply_idx++) {
    ASSIGN_OR_RETURN(
        const auto generic_result,
        distribute->NextAsynchronousProtoAnswer<proto::WorkerResult>());
    if (!generic_result.has_start_training()) {
      return absl::InternalError(
          "Unexpected answer. Expecting StartTraining. Got " +
          generic_result.DebugString());
    }

    const auto& result = generic_result.start_training();
    load_balancer->AddFeatureLoadingDurationMeasurement(
        result.feature_loading_time_seconds());

    // Most of the time is used for the workers to load the dataset.
    LOG_EVERY_N_SEC(INFO, 60)
        << "\tLoading dataset in workers " << (reply_idx + 1) << " / "
        << load_balancer->NumWorkers() << " [duration: " << absl::Now() - begin
        << "]";
  }
  LOG(INFO) << "All workers ready to train in " << absl::Now() - begin;

  monitoring->EndStage(internal::Monitoring::kStartTraining);

  return absl::OkStatus();
}

absl::Status SetLoadBalancingRequest(
    const int worker, distributed_decision_tree::LoadBalancer* load_balancer,
    proto::WorkerRequest* generic_request) {
  if (load_balancer->is_dynamic_balancing_active()) {
    const auto& features = load_balancer->FeaturesPerWorker(worker);
    *generic_request->mutable_owned_features()->mutable_features() = {
        features.begin(), features.end()};

    if (load_balancer->HasPendingOrder()) {
      const auto& src_order = load_balancer->PendingOrderPerWorker(worker);
      auto dst_order = generic_request->mutable_future_owned_features();
      *dst_order->mutable_load_features() = {src_order.load_features.begin(),
                                             src_order.load_features.end()};
      *dst_order->mutable_unload_features() = {
          src_order.unload_features.begin(), src_order.unload_features.end()};
    }
  }

  return absl::OkStatus();
}

absl::Status SampleInputFeatures(
    const proto::DistributedGradientBoostedTreesTrainingConfig& spe_config,
    const int num_workers, const std::vector<int>& features,
    const distributed_decision_tree::LoadBalancer& load_balancer,
    const WeakModels& weak_models, FeaturesPerWorkerWeakModelAndNode* samples,
    utils::RandomEngine* rnd) {
  const auto& dt_config = spe_config.gbt().decision_tree();

  // How many features to select for each split.
  int num_sampled_features = features.size();
  if (dt_config.has_num_candidate_attributes() &&
      dt_config.num_candidate_attributes() > 0) {
    // Note: Default behavior (num_candidate_attributes=0) is to select all the
    // features.
    num_sampled_features = dt_config.num_candidate_attributes();
  } else if (dt_config.has_num_candidate_attributes_ratio() &&
             dt_config.num_candidate_attributes_ratio() > 0) {
    num_sampled_features = static_cast<int>(std::ceil(
        dt_config.num_candidate_attributes_ratio() * features.size()));
  }

  // Allocate output structure.
  samples->resize(num_workers);
  for (auto& per_worker : *samples) {
    per_worker.resize(weak_models.size());
    for (int weak_model_idx = 0; weak_model_idx < weak_models.size();
         weak_model_idx++) {
      const auto& weak_model = weak_models[weak_model_idx];
      auto& per_weak_model = per_worker[weak_model_idx];
      per_weak_model.resize(weak_model.tree_builder->num_open_nodes());
    }
  }

  // Sample for each weak learner and open node.
  std::vector<int> sampled_features;
  for (int weak_model_idx = 0; weak_model_idx < weak_models.size();
       weak_model_idx++) {
    const auto& weak_model = weak_models[weak_model_idx];
    for (int node_idx = 0; node_idx < weak_model.tree_builder->num_open_nodes();
         node_idx++) {
      // Sample
      RETURN_IF_ERROR(SampleFeatures(features, num_sampled_features,
                                     &sampled_features, rnd));

      // Export the sample for each worker.
      for (const auto feature : sampled_features) {
        if (spe_config.internal().duplicate_computation_on_all_workers()) {
          for (int worker_idx = 0; worker_idx < num_workers; worker_idx++) {
            (*samples)[worker_idx][weak_model_idx][node_idx].push_back(feature);
          }
        } else {
          // Select worker with load balancer.
          ASSIGN_OR_RETURN(const auto worker_idx,
                           load_balancer.FeatureOwner(feature));
          (*samples)[worker_idx][weak_model_idx][node_idx].push_back(feature);
        }
      }
    }
  }

  return absl::OkStatus();
}

absl::Status SampleFeatures(const std::vector<int>& features,
                            int num_sampled_features,
                            std::vector<int>* sampled_features,
                            utils::RandomEngine* rnd) {
  DCHECK_GE(num_sampled_features, 0);
  if (num_sampled_features > features.size()) {
    return absl::InternalError(
        absl::Substitute("Cannot sample $0 features from $1",
                         num_sampled_features, features.size()));
  } else if (num_sampled_features == features.size()) {
    *sampled_features = features;
    return absl::OkStatus();
  }

  // TODO: Use std::sample when available.
  *sampled_features = features;
  std::shuffle(sampled_features->begin(), sampled_features->end(), *rnd);
  sampled_features->resize(num_sampled_features);

  return absl::OkStatus();
}

absl::Status ExactSampledFeaturesForWorker(
    const FeaturesPerWorkerWeakModelAndNode& sampled_features,
    const int worker_idx, proto::WorkerRequest::FindSplits* request,
    int* num_selected_features) {
  const auto& src_per_weak_model = sampled_features[worker_idx];
  request->mutable_features_per_weak_models()->Clear();
  request->mutable_features_per_weak_models()->Reserve(
      src_per_weak_model.size());

  // TODO: implement if internal.duplicate.
  absl::flat_hash_set<int> selected_features;

  for (int weak_model_idx = 0; weak_model_idx < src_per_weak_model.size();
       weak_model_idx++) {
    const auto& src_per_node = src_per_weak_model[weak_model_idx];
    auto* request_features_per_node =
        request->add_features_per_weak_models()->mutable_features_per_node();
    request_features_per_node->Reserve(src_per_node.size());
    for (int node_idx = 0; node_idx < src_per_node.size(); node_idx++) {
      const auto& features = src_per_node[node_idx];
      *request_features_per_node->Add()->mutable_features() = {features.begin(),
                                                               features.end()};
      selected_features.insert(features.begin(), features.end());
    }
  }
  *num_selected_features = selected_features.size();
  return absl::OkStatus();
}

absl::StatusOr<ActiveFeaturesMap> ActiveFeatures(
    const std::vector<distributed_decision_tree::SplitPerOpenNode>&
        splits_per_weak_models) {
  ActiveFeaturesMap active_features;
  for (int weak_model_idx = 0; weak_model_idx < splits_per_weak_models.size();
       weak_model_idx++) {
    const auto& splits = splits_per_weak_models[weak_model_idx];
    for (int split_idx = 0; split_idx < splits.size(); split_idx++) {
      const auto& split = splits[split_idx];
      if (!IsSplitValid(split)) {
        continue;
      }
      const auto feature = split.condition.attribute();
      active_features[feature].splits.push_back(
          {/*weak_model_idx=*/weak_model_idx,
           /*split_idx=*/split_idx});
    }
  }
  return active_features;
}

void Monitoring::BeginTraining() {}

void Monitoring::BeginDatasetCacheCreation() {}

bool Monitoring::ShouldDisplayLogs() {
  const auto now = absl::Now();
  if (!logs_already_displayed_) {
    logs_already_displayed_ = true;
    last_display_logs_ = now;
    return true;
  }
  if (now - last_display_logs_ >= absl::Seconds(30)) {
    last_display_logs_ = now;
    return true;
  }
  return false;
}

void Monitoring::BeginStage(Monitoring::Stages stage) {
  if (current_stage_ != -1) {
    LOG(WARNING) << "Starting stage " << StageName(stage)
                 << " before the previous stage "
                 << StageName(static_cast<Monitoring::Stages>(current_stage_))
                 << " was marked as completed.";
    return;
  }
  current_stage_ = stage;
  begin_current_stage_ = absl::Now();

  if (verbose_) {
    LOG(INFO) << "Starting stage " << StageName(stage);
  }
}

void Monitoring::EndStage(Monitoring::Stages stage) {
  DCHECK_GE(current_stage_, 0);
  if (current_stage_ < 0) {
    LOG(WARNING) << "Invalid BeginStage > EndStage. stage=" << stage;
    return;
  }
  const auto duration_current_stage = absl::Now() - begin_current_stage_;
  stage_stats_[stage].count++;
  stage_stats_[stage].sum_duration += duration_current_stage;

  if (stage == kFindSplits && !last_min_split_reply_times_.empty()) {
    std::sort(last_min_split_reply_times_.begin(),
              last_min_split_reply_times_.end(),
              [](const auto& a, const auto b) { return a.second < b.second; });
    const auto median =
        last_min_split_reply_times_[last_min_split_reply_times_.size() / 2]
            .second;

    last_min_split_reply_time_ = last_min_split_reply_times_.front().second;
    last_max_split_reply_time_ = last_min_split_reply_times_.back().second;
    last_fastest_worker_idx_ = last_min_split_reply_times_.front().first;
    last_slowest_worker_idx_ = last_min_split_reply_times_.back().first;

    sum_min_split_reply_time_ += last_min_split_reply_times_.front().second;
    sum_max_split_reply_time_ += last_min_split_reply_times_.back().second;

    sum_median_split_reply_time_ += median;
    last_median_split_reply_time_ = median;

    last_min_split_reply_times_.clear();
    count_reply_times_++;
  }

  if (verbose_) {
    LOG(INFO) << "Finishing stage " << StageName(stage) << " in "
              << duration_current_stage;
  }
  current_stage_ = -1;
}

void Monitoring::NewIter() {
  begin_current_iter_ = absl::Now();
  if (num_iters_ == 0) {
    time_first_iter_ = begin_current_iter_;
  }
  num_iters_++;
}

void Monitoring::FindSplitWorkerReplyTime(int worker_idx,
                                          absl::Duration delay) {
  if (verbose_) {
    LOG(INFO) << "\tWorker #" << worker_idx << " replied to FindSplits in "
              << delay;
  }
  last_min_split_reply_times_.push_back({worker_idx, delay});
}

absl::string_view Monitoring::StageName(Monitoring::Stages stage) {
  switch (stage) {
    case Monitoring::kGetLabelStatistics:
      return "GetLabelStatistics";
    case Monitoring::kSetInitialPredictions:
      return "SetInitialPredictions";
    case Monitoring::kStartNewIter:
      return "StartNewIter";
    case Monitoring::kFindSplits:
      return "FindSplits";
    case Monitoring::kEvaluateSplits:
      return "EvaluateSplits";
    case Monitoring::kShareSplits:
      return "ShareSplits";
    case Monitoring::kEndIter:
      return "EndIter";
    case Monitoring::kRestoreCheckpoint:
      return "RestoreCheckpoint";
    case Monitoring::kCreateCheckpoint:
      return "CreateCheckpoint";
    case Monitoring::kStartTraining:
      return "StartTraining";
    case Monitoring::kNumStages:
      return "NumStages";
  }
  return "UNKNOWN";
}

std::string Monitoring::InlineLogs() {
  std::string logs;
  if (num_iters_ > 0) {
    const auto now = absl::Now();
    const auto time_per_iters = (now - time_first_iter_) / num_iters_;
    absl::SubstituteAndAppend(&logs, "time-per-iter-{avg,last}:$0 $1",
                              FormatDuration(time_per_iters),
                              FormatDuration(now - begin_current_iter_));
  }
  absl::SubstituteAndAppend(&logs, " last-{min,median,max}-split-time:$0 $1 $2",
                            FormatDuration(last_min_split_reply_time_),
                            FormatDuration(last_median_split_reply_time_),
                            FormatDuration(last_max_split_reply_time_));
  absl::SubstituteAndAppend(&logs, " last-{slowest,fastest}-worker:$0 $1",
                            last_slowest_worker_idx_, last_fastest_worker_idx_);

  if (count_reply_times_ > 0) {
    absl::SubstituteAndAppend(
        &logs, " mean-{min,median,max}-split-time:$0 $1 $2",
        FormatDuration(sum_min_split_reply_time_ / count_reply_times_),
        FormatDuration(sum_median_split_reply_time_ / count_reply_times_),
        FormatDuration(sum_max_split_reply_time_ / count_reply_times_));
  }

  for (int stage_idx = 0; stage_idx < kNumStages; stage_idx++) {
    const auto& stage_stat = stage_stats_[stage_idx];
    if (stage_stat.count > 0) {
      absl::SubstituteAndAppend(
          &logs, "\n\t\t$0: avg:$1 count:$2",
          Monitoring::StageName(static_cast<Stages>(stage_idx)),
          FormatDuration(stage_stat.sum_duration / stage_stat.count),
          stage_stat.count);
    }
  }

  return logs;
}

absl::Status SetSplitsInPlan(
    const ActiveFeaturesMap& active_features,
    distributed_decision_tree::proto::SplitSharingPlan* plan) {
  for (auto& round : *plan->mutable_rounds()) {
    for (auto& request : *round.mutable_requests()) {
      for (auto& item : *request.second.mutable_items()) {
        for (const auto feature : item.features()) {
          const auto it_src_splits = active_features.find(feature);
          if (it_src_splits == active_features.end()) {
            return absl::InternalError("Missing split data");
          }
          for (const auto& src_split : it_src_splits->second.splits) {
            auto* dst_split = item.add_splits();
            dst_split->set_weak_model_idx(src_split.weak_model_idx);
            dst_split->set_split_idx(src_split.split_idx);
          }
        }
      }
    }
  }
  return absl::OkStatus();
}

absl::Status DivideWorkers(const int num_all_workers,
                           const float ratio_evaluation_workers,
                           int* num_train_workers, int* num_eval_workers) {
  *num_eval_workers =
      std::max<int>(1, ratio_evaluation_workers * num_all_workers);
  *num_train_workers = num_all_workers - *num_eval_workers;
  if (*num_train_workers == 0) {
    return absl::InvalidArgumentError(
        "Not enough workers for both training and evaluation.");
  }
  return absl::OkStatus();
}

absl::StatusOr<std::vector<ValidationDataset>> DivideValidationDataset(
    const absl::string_view typed_path, const int num_workers) {
  DCHECK_GT(num_workers, 0);

  // List the files.
  std::vector<std::string> shards;
  std::string type;
  std::string non_typed_path;
  ASSIGN_OR_RETURN(std::tie(type, non_typed_path),
                   dataset::SplitTypeAndPath(typed_path));
  RETURN_IF_ERROR(utils::ExpandInputShards(non_typed_path, &shards));

  // List the files for each workers.
  std::vector<std::vector<std::string>> shards_per_worker(num_workers);
  for (int shard_idx = 0; shard_idx < shards.size(); shard_idx++) {
    const int worker_idx = shard_idx % num_workers;
    shards_per_worker[worker_idx].push_back(shards[shard_idx]);
  }

  // Compile the files into a single comma separated path.
  std::vector<ValidationDataset> dataset_per_worker(num_workers);
  for (int worker_idx = 0; worker_idx < num_workers; worker_idx++) {
    if (!shards_per_worker[worker_idx].empty()) {
      dataset_per_worker[worker_idx] = absl::StrCat(
          type, ":", absl::StrJoin(shards_per_worker[worker_idx], ","));
    }
  }

  return dataset_per_worker;
}

absl::Status PartialEvaluationAggregator::AddPartial(
    const proto::Evaluation& evaluation) {
  auto& item = (*data_.mutable_items())[evaluation.iter_idx()];

  if (item.num_fragments() == 0) {
    // Record the evaluation.
    *item.mutable_evaluation() = evaluation;
  } else {
    // Merges two metrics weighted by "sum_weights" (for values averaged over
    // the examples) or by "sum_group_weights" (for values averaged over the
    // ranking groups e.g. NDCG).
    const auto merge_metric =
        [&](const float previous_value, const float new_value,
            const gradient_boosted_trees::MetricAveraging averaging)
        -> absl::StatusOr<float> {
      if (averaging == gradient_boosted_trees::MetricAveraging::kExample) {
        return (previous_value * item.evaluation().sum_weights() +
                new_value * evaluation.sum_weights()) /
               (item.evaluation().sum_weights() + evaluation.sum_weights());
      }
      if (!item.evaluation().has_sum_group_weights() ||
          !evaluation.has_sum_group_weights()) {
        return absl::InvalidArgumentError("Missing sum of group weights.");
      }
      const double previous_weight = item.evaluation().sum_group_weights();
      const double new_weight = evaluation.sum_group_weights();
      // The per-group metrics of a partial evaluation without groups (or with
      // only zero weight groups) are undefined.
      if (new_weight == 0) {
        return previous_value;
      }
      if (previous_weight == 0) {
        return new_value;
      }
      return (previous_value * previous_weight + new_value * new_weight) /
             (previous_weight + new_weight);
    };

    // Merge the loss and metrics.
    ASSIGN_OR_RETURN(const float merged_loss,
                     merge_metric(item.evaluation().loss(), evaluation.loss(),
                                  loss_averaging_));
    item.mutable_evaluation()->set_loss(merged_loss);
    if (item.mutable_evaluation()->metrics_size() !=
        evaluation.metrics_size()) {
      return absl::InvalidArgumentError("Unexpected number of metric values.");
    }
    for (int metric_idx = 0; metric_idx < evaluation.metrics_size();
         metric_idx++) {
      const auto averaging =
          metric_idx < static_cast<int>(metric_averagings_.size())
              ? metric_averagings_[metric_idx]
              : gradient_boosted_trees::MetricAveraging::kExample;
      ASSIGN_OR_RETURN(const float merged_metric,
                       merge_metric(item.evaluation().metrics(metric_idx),
                                    evaluation.metrics(metric_idx), averaging));
      item.mutable_evaluation()->set_metrics(metric_idx, merged_metric);
    }

    // Add the example count and weights.
    item.mutable_evaluation()->set_sum_weights(item.evaluation().sum_weights() +
                                               evaluation.sum_weights());
    item.mutable_evaluation()->set_num_examples(
        item.evaluation().num_examples() + evaluation.num_examples());
    if (evaluation.has_sum_group_weights()) {
      item.mutable_evaluation()->set_sum_group_weights(
          item.evaluation().sum_group_weights() +
          evaluation.sum_group_weights());
    }
  }

  item.set_num_fragments(item.num_fragments() + 1);
  if (item.num_fragments() > data_.num_fragments()) {
    return absl::InvalidArgumentError(
        "Too many fragments received for a given iter_idx");
  }

  return absl::OkStatus();
}

absl::StatusOr<proto::Evaluation> PartialEvaluationAggregator::GetAggregated(
    const int iter_idx) const {
  const auto it = data_.items().find(iter_idx);
  if (it == data_.items().end()) {
    return absl::NotFoundError("");
  }
  if (it->second.num_fragments() != data_.num_fragments()) {
    return absl::InvalidArgumentError("Incomplete evaluation");
  }
  return it->second.evaluation();
}

absl::Status PartialEvaluationAggregator::Export(
    proto::PartialEvaluationAggregator* proto) {
  *proto = data_;
  return absl::OkStatus();
}

absl::Status PartialEvaluationAggregator::Import(
    const proto::PartialEvaluationAggregator& proto) {
  data_ = proto;
  return absl::OkStatus();
}

}  // namespace internal
}  // namespace distributed_gradient_boosted_trees
}  // namespace model
}  // namespace yggdrasil_decision_forests

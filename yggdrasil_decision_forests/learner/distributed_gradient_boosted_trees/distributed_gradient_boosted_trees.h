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

// Implementation of Gradient Boosted Trees learning algorithm using distributed
// training. Unless stated otherwise, the output model is the same as it would
// be if trained with the (non distributed) GradientBoostedTreesLearner.
//
// This algorithm is an extension of https://arxiv.org/abs/1804.06755
//
// DistributedGradientBoostedTreesLearner might only support a subset of the
// features (e.g. hyper-parameters) proposed in GradientBoostedTreesLearner. In
// this case, an error message will be raised during the
// DistributedGradientBoostedTreesLearner object construction.
//
// DistributedGradientBoostedTreesLearner only support training from a dataset
// path (i.e. training on in-memory dataset is not allowed).
//
// At the start of the training, the dataset is divided by columns and shards
// and then indexed.
//
// The learning algorithm support worker and manager interruption.
//
// Internal remarks
//   - The workers are divided into training and evaluation workers. The first
//     worker indices are used for training workers while the last indices are
//     used for evaluation workers.
//
#ifndef YGGDRASIL_DECISION_FORESTS_LEARNER_DISTRIBUTED_GRADIENT_BOOSTED_TREES_DISTRIBUTED_GRADIENT_BOOSTED_TREES_H_
#define YGGDRASIL_DECISION_FORESTS_LEARNER_DISTRIBUTED_GRADIENT_BOOSTED_TREES_DISTRIBUTED_GRADIENT_BOOSTED_TREES_H_

#include <cstddef>
#include <functional>
#include <atomic>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "yggdrasil_decision_forests/dataset/data_spec.pb.h"
#include "yggdrasil_decision_forests/dataset/types.h"
#include "yggdrasil_decision_forests/dataset/vertical_dataset.h"
#include "yggdrasil_decision_forests/learner/abstract_learner.h"
#include "yggdrasil_decision_forests/learner/abstract_learner.pb.h"
#include "yggdrasil_decision_forests/learner/decision_tree/training.h"
#include "yggdrasil_decision_forests/learner/distributed_decision_tree/load_balancer/load_balancer.h"
#include "yggdrasil_decision_forests/learner/distributed_decision_tree/splitter.h"
#include "yggdrasil_decision_forests/learner/distributed_decision_tree/training.h"
#include "yggdrasil_decision_forests/learner/distributed_gradient_boosted_trees/distributed_gradient_boosted_trees.pb.h"
#include "yggdrasil_decision_forests/learner/distributed_gradient_boosted_trees/worker.pb.h"
#include "yggdrasil_decision_forests/learner/gradient_boosted_trees/loss/loss_interface.h"
#include "yggdrasil_decision_forests/learner/gradient_boosted_trees/loss/loss_library.h"
#include "yggdrasil_decision_forests/model/abstract_model.h"
#include "yggdrasil_decision_forests/model/gradient_boosted_trees/gradient_boosted_trees.h"
#include "yggdrasil_decision_forests/utils/distribute/core.h"
#include "yggdrasil_decision_forests/utils/hyper_parameters.h"
#include "yggdrasil_decision_forests/utils/random.h"

namespace yggdrasil_decision_forests {
namespace model {
namespace distributed_gradient_boosted_trees {

class DistributedGradientBoostedTreesLearner : public AbstractLearner {
 public:
  explicit DistributedGradientBoostedTreesLearner(
      const model::proto::TrainingConfig& training_config)
      : AbstractLearner(training_config) {}

  static constexpr char kRegisteredName[] =
      "DISTRIBUTED_GRADIENT_BOOSTED_TREES";

  static constexpr char kHParamWorkerLogs[] = "worker_logs";
  static constexpr char kHParamMaxUniqueValuesForDiscretizedNumerical[] =
      "max_unique_values_for_discretized_numerical";
  static constexpr char kHParamForceNumericalDiscretization[] =
      "force_numerical_discretization";

  absl::StatusOr<std::unique_ptr<AbstractModel>> TrainWithStatusImpl(
      const dataset::VerticalDataset& train_dataset,
      std::optional<std::reference_wrapper<const dataset::VerticalDataset>>
          valid_dataset) const override;

  absl::StatusOr<std::unique_ptr<AbstractModel>> TrainWithStatusImpl(
      absl::string_view typed_path,
      const dataset::proto::DataSpecification& data_spec,
      const std::optional<std::string>& typed_valid_path) const override;

  absl::Status SetHyperParametersImpl(
      utils::GenericHyperParameterConsumer* generic_hyper_params) override;

  absl::StatusOr<model::proto::GenericHyperParameterSpecification>
  GetGenericHyperParameterSpecification() const override;

  absl::StatusOr<model::proto::HyperParameterSpace>
  PredefinedHyperParameterSpace() const override;

  model::proto::LearnerCapabilities Capabilities() const override;
};

REGISTER_AbstractLearner(
    DistributedGradientBoostedTreesLearner,
    DistributedGradientBoostedTreesLearner::kRegisteredName);

namespace internal {

// For the manager, a validation dataset is simply dataset's path.
typedef std::string ValidationDataset;

// One weak model being constructed.
struct WeakModel {
  std::unique_ptr<distributed_decision_tree::TreeBuilder> tree_builder;
};

// List of weak models being build.
typedef std::vector<WeakModel> WeakModels;

// List of worker indices.
typedef std::vector<int> WorkerIdxs;

// Map worker idx -> features.
typedef absl::flat_hash_map<int, std::vector<std::vector<int>>>
    WorkersToFeaturesMap;

// Loss and metric values. The metrics are controlled by the loss
// implementation.
struct Evaluation {
  float loss = std::numeric_limits<float>::quiet_NaN();
  std::vector<float> metrics;
};

// Monitoring of training resources.
//
// Used to measure and display the time each stage last.
class Monitoring {
 public:
  // Those stage names match the stage name in worker.proto.
  enum Stages {
    kGetLabelStatistics,
    kSetInitialPredictions,
    kStartNewIter,
    kFindSplits,
    kEvaluateSplits,
    kShareSplits,
    kEndIter,
    kRestoreCheckpoint,
    kCreateCheckpoint,
    kStartTraining,
    kNumStages
  };

  void BeginTraining();
  void BeginDatasetCacheCreation();
  bool ShouldDisplayLogs();
  std::string InlineLogs();
  void BeginStage(Stages stage);
  void EndStage(Stages stage);
  void NewIter();
  void FindSplitWorkerReplyTime(int worker_idx, absl::Duration delay);
  absl::string_view StageName(Stages stage);

 private:
  // Index of the current stage. -1 if not stage is enabled.
  int current_stage_ = -1;

  // Starting time of the current stage.
  absl::Time begin_current_stage_;

  bool logs_already_displayed_ = false;

  // Last time the logs were displayed.
  absl::Time last_display_logs_;

  bool verbose_ = false;

  // Worker index and work duration of the last split stage.
  std::vector<std::pair<int, absl::Duration>> last_min_split_reply_times_;

  absl::Duration last_min_split_reply_time_;
  absl::Duration last_median_split_reply_time_;
  absl::Duration last_max_split_reply_time_;
  int last_fastest_worker_idx_ = -1;
  int last_slowest_worker_idx_ = -1;

  absl::Duration sum_min_split_reply_time_;
  absl::Duration sum_median_split_reply_time_;
  absl::Duration sum_max_split_reply_time_;
  int count_reply_times_ = 0;

  struct StageStats {
    absl::Duration sum_duration;
    size_t count{0};
  };

  // Statistics for each of the stages.
  StageStats stage_stats_[kNumStages];

  // Number of ran iterations so far.
  int num_iters_ = 0;

  // Starting time of the first iteration i.e. ~ start of the training.
  absl::Time time_first_iter_;
  absl::Time begin_current_iter_;
};

// Aggregates partial evaluations (evaluation of the weak models trained in a
// single iteration and on a subset of a dataset). Used to compute the
// validation loss and metrics from the evaluation worker output.
class PartialEvaluationAggregator {
 public:
  // num_fragments: Number of partial evaluations required to form a complete
  //   evaluation. If 0, the aggregator is not "active".
  // loss_averaging: Averaging unit of the loss (see "AbstractLoss").
  // metric_averagings: Averaging unit of each metric (see
  //   "AbstractLoss::SecondaryMetricAveragings"). Metrics without an averaging
  //   unit are averaged over the examples.
  //
  // Values averaged over the ranking groups (e.g. NDCG) are combined weighted
  // by "sum_group_weights".
  explicit PartialEvaluationAggregator(
      const int num_fragments,
      const gradient_boosted_trees::MetricAveraging loss_averaging,
      std::vector<gradient_boosted_trees::MetricAveraging> metric_averagings)
      : loss_averaging_(loss_averaging),
        metric_averagings_(std::move(metric_averagings)) {
    data_.set_num_fragments(num_fragments);
  }

  // Adds a partial evaluation.
  absl::Status AddPartial(const proto::Evaluation& evaluation);

  // Retrieves a full evaluation. Fails if the evaluation cannot be fulled build
  // i.e. if there are less than "num_fragments" evaluations with the requested
  // "iter_idx".
  absl::StatusOr<proto::Evaluation> GetAggregated(const int iter_idx) const;

  // The aggregator can receive evaluations.
  bool Active() const { return data_.num_fragments() > 0; }

  absl::Status Export(proto::PartialEvaluationAggregator* proto);

  absl::Status Import(const proto::PartialEvaluationAggregator& proto);

 private:
  proto::PartialEvaluationAggregator data_;
  gradient_boosted_trees::MetricAveraging loss_averaging_;
  std::vector<gradient_boosted_trees::MetricAveraging> metric_averagings_;
};

absl::Status SetDefaultHyperParameters(
    const model::proto::TrainingConfig& config,
    const model::proto::TrainingConfigLinking& config_link,
    const dataset::proto::DataSpecification& data_spec,
    proto::DistributedGradientBoostedTreesTrainingConfig* spe_config);

absl::Status CheckConfiguration(
    const model::proto::DeploymentConfig& deployment,
    const dataset::proto::DataSpecification& data_spec,
    const proto::DistributedGradientBoostedTreesTrainingConfig& spe_config,
    const model::proto::TrainingConfig& config = {});

// Create the dataset cache (i.e. indexed dataset values) from a generic dataset
// path.
absl::Status CreateDatasetCache(
    const model::proto::DeploymentConfig& deployment,
    absl::string_view cache_path,
    const model::proto::TrainingConfigLinking& config_link,
    const proto::DistributedGradientBoostedTreesTrainingConfig& spe_config,
    absl::string_view typed_path,
    const dataset::proto::DataSpecification& data_spec);

// Finalize the creation of a dataset cache from a partial dataset cache.
absl::Status CreateDatasetCacheFromPartialDatasetCache(
    const model::proto::DeploymentConfig& deployment,
    absl::string_view partial_cache_path, absl::string_view final_cache_path,
    const model::proto::TrainingConfigLinking& config_link,
    const proto::DistributedGradientBoostedTreesTrainingConfig& spe_config,
    const dataset::proto::DataSpecification& data_spec);

// Initialize the model for training.
absl::StatusOr<
    std::unique_ptr<gradient_boosted_trees::GradientBoostedTreesModel>>
InitializeModel(
    const model::proto::TrainingConfig& config,
    const model::proto::TrainingConfigLinking& config_link,
    const proto::DistributedGradientBoostedTreesTrainingConfig& spe_config,
    const dataset::proto::DataSpecification& data_spec,
    const gradient_boosted_trees::AbstractLoss& loss);

// Train the model from a dataset cache.
absl::StatusOr<
    std::unique_ptr<gradient_boosted_trees::GradientBoostedTreesModel>>
TrainWithCache(
    const model::proto::DeploymentConfig& deployment,
    const model::proto::TrainingConfig& config,
    const model::proto::TrainingConfigLinking& config_link,
    const proto::DistributedGradientBoostedTreesTrainingConfig& spe_config,
    absl::string_view cache_path,
    const std::optional<std::string>& typed_valid_path,
    absl::string_view work_directory,
    const dataset::proto::DataSpecification& data_spec,
    const absl::string_view& log_directory, internal::Monitoring* monitoring,
    std::atomic<bool>* stop_training_trigger = nullptr);

// Run a single iteration of training.
absl::Status RunIteration(
    int iter_idx, const model::proto::TrainingConfigLinking& config_link,
    const proto::DistributedGradientBoostedTreesTrainingConfig& spe_config,
    const model::proto::TrainingConfig& weak_learner_train_config,
    const decision_tree::SetLeafValueFromLabelStatsFunctor& set_leaf_functor,
    distributed_decision_tree::LoadBalancer* load_balancer,
    const dataset::proto::DataSpecification& data_spec,
    const std::vector<std::string>& metric_names,
    const std::vector<int>& features, const absl::string_view& log_directory,
    absl::Time begin_training,
    gradient_boosted_trees::GradientBoostedTreesModel* model,
    Evaluation* training_evaluation,
    distribute::AbstractManager* distribute_manager, utils::RandomEngine* rnd,
    internal::Monitoring* monitoring,
    PartialEvaluationAggregator* validation_aggregator,
    bool* reached_total_max_num_nodes = nullptr);

// Skips the next "num_skip" asynchronous answers from the manager.
absl::Status SkipAsyncAnswers(int num_skip,
                              distribute::AbstractManager* distribute_manager);

// If true, a checkpoint should be created as soon as possible.
bool ShouldCreateCheckpoint(
    int iter_idx, const absl::Time& time_last_checkpoint,
    const proto::DistributedGradientBoostedTreesTrainingConfig& spe_config);

// Restores the content of a checkpoint.
absl::Status RestoreManagerCheckpoint(
    int iter_idx, absl::string_view work_directory,
    std::unique_ptr<gradient_boosted_trees::GradientBoostedTreesModel>* model,
    decision_tree::proto::LabelStatistics* label_statistics,
    proto::Checkpoint* checkpoint,
    PartialEvaluationAggregator* validation_aggregator);

// Removes the directory of the checkpoint of iteration "iter_idx", if any. A
// checkpoint is complete once its snapshot record is written, which is done
// last (see `CreateCheckpoint`). A checkpoint directory without snapshot record
// is incomplete. Fails if the checkpoint is complete.
absl::Status RemoveIncompleteCheckpoint(absl::string_view work_directory,
                                        int iter_idx);

// Creates a checkpoint of the model.
absl::Status CreateCheckpoint(
    int iter_idx,
    const gradient_boosted_trees::GradientBoostedTreesModel& model,
    absl::string_view work_directory, int max_kept_snapshots,
    const decision_tree::proto::LabelStatistics& label_statistics,
    distribute::AbstractManager* distribute_manager,
    internal::Monitoring* monitoring,
    distributed_decision_tree::LoadBalancer* load_balancer,
    PartialEvaluationAggregator* validation_aggregator);

// Console line showing the progress of training.
std::string TrainingLog(
    const gradient_boosted_trees::GradientBoostedTreesModel& model,
    const Evaluation& training_evaluation,
    const std::optional<proto::Evaluation>& previous_validation_evaliation,
    const proto::DistributedGradientBoostedTreesTrainingConfig& spe_config,
    const std::vector<std::string>& metric_names,
    internal::Monitoring* monitoring,
    const distributed_decision_tree::LoadBalancer& load_balancer);

absl::Status InitializeDirectoryStructure(absl::string_view work_directory);

absl::StatusOr<std::unique_ptr<distribute::AbstractManager>>
InitializeDistributionManager(
    const model::proto::DeploymentConfig& deployment,
    const model::proto::TrainingConfig& config,
    const model::proto::TrainingConfigLinking& config_link,
    const proto::DistributedGradientBoostedTreesTrainingConfig& spe_config,
    absl::string_view cache_path, absl::string_view work_directory,
    const dataset::proto::DataSpecification& data_spec,
    const std::vector<ValidationDataset>& validation_dataset_per_worker,
    const distributed_decision_tree::LoadBalancer& load_balancer);

// The following "Emit{stage_name}" function are calling the workers with the
// {stage_name} work. All these functions are blocking. See "worker.proto" for
// the definition of the stages.

absl::StatusOr<decision_tree::proto::LabelStatistics> EmitGetLabelStatistics(
    distribute::AbstractManager* distribute, internal::Monitoring* monitoring,
    distributed_decision_tree::LoadBalancer* load_balancer);

absl::Status EmitSetInitialPredictions(
    const decision_tree::proto::LabelStatistics& label_statistics,
    distribute::AbstractManager* distribute, internal::Monitoring* monitoring,
    distributed_decision_tree::LoadBalancer* load_balancer);

absl::StatusOr<std::vector<decision_tree::proto::LabelStatistics>>
EmitStartNewIter(int iter_idx, utils::RandomEngine::result_type seed,
                 distribute::AbstractManager* distribute,
                 internal::Monitoring* monitoring,
                 distributed_decision_tree::LoadBalancer* load_balancer);

absl::StatusOr<std::vector<distributed_decision_tree::SplitPerOpenNode>>
EmitFindSplits(
    const proto::DistributedGradientBoostedTreesTrainingConfig& spe_config,
    const std::vector<int>& features, const WeakModels& weak_models,
    distribute::AbstractManager* distribute, utils::RandomEngine* rnd,
    internal::Monitoring* monitoring,
    distributed_decision_tree::LoadBalancer* load_balancer);

// Returns the list of workers that owns the split evaluation data.
absl::Status EmitEvaluateSplits(
    const std::vector<distributed_decision_tree::SplitPerOpenNode>&
        splits_per_weak_models,
    distribute::AbstractManager* distribute, utils::RandomEngine* rnd,
    internal::Monitoring* monitoring,
    distributed_decision_tree::LoadBalancer* load_balancer);

absl::Status EmitShareSplits(
    const std::vector<distributed_decision_tree::SplitPerOpenNode>&
        splits_per_weak_models,
    distribute::AbstractManager* distribute, internal::Monitoring* monitoring,
    distributed_decision_tree::LoadBalancer* load_balancer);

absl::Status EmitEndIter(int iter_idx, bool is_last_iteration,
                         const WeakModels& weak_models,
                         distribute::AbstractManager* distribute,
                         std::optional<Evaluation*> training_evaluation,
                         internal::Monitoring* monitoring,
                         distributed_decision_tree::LoadBalancer* load_balancer,
                         PartialEvaluationAggregator* validation_aggregator);

absl::Status EmitRestoreCheckpoint(
    int iter_idx, int num_shards, int num_weak_models,
    const absl::string_view work_directory,
    distribute::AbstractManager* distribute, internal::Monitoring* monitoring,
    distributed_decision_tree::LoadBalancer* load_balancer);

absl::Status EmitCreateCheckpoint(
    int iter_idx, size_t num_examples, int num_shards,
    absl::string_view work_directory, distribute::AbstractManager* distribute,
    internal::Monitoring* monitoring,
    distributed_decision_tree::LoadBalancer* load_balancer,
    PartialEvaluationAggregator* validation_aggregator);

absl::Status EmitStartTraining(
    distribute::AbstractManager* distribute, internal::Monitoring* monitoring,
    distributed_decision_tree::LoadBalancer* load_balancer);

// Sets the load-balancing fields of in a worker request/result.
// The load balancing fields are only necessary for worker tasks that require
// access to the feature data.
absl::Status SetLoadBalancingRequest(
    int worker, distributed_decision_tree::LoadBalancer* load_balancer,
    proto::WorkerRequest* generic_request);

// Computes the list of active workers (i.e. workers having a job to do) and the
// features they have to check. Returns a mapping worker_idx -> weak_model_idx
// -> split_idx.
absl::StatusOr<WorkersToFeaturesMap> BuildActiveWorkers(
    const std::vector<distributed_decision_tree::SplitPerOpenNode>&
        splits_per_weak_models,
    const distributed_decision_tree::LoadBalancer& load_balancer,
    utils::RandomEngine* rnd);

// Lists the features used in a set of splits.
struct ActiveFeature {
  struct Item {
    int weak_model_idx;
    int split_idx;
  };
  std::vector<Item> splits;
};
typedef absl::flat_hash_map<int, ActiveFeature> ActiveFeaturesMap;
absl::StatusOr<ActiveFeaturesMap> ActiveFeatures(
    const std::vector<distributed_decision_tree::SplitPerOpenNode>&
        splits_per_weak_models);

// Sets the "weak learner" and "split idx" fields in a plan from the "feature"
// field.
absl::Status SetSplitsInPlan(
    const ActiveFeaturesMap& active_features,
    distributed_decision_tree::proto::SplitSharingPlan* plan);

// Samples the input features to send to a worker/weak model/node.
typedef std::vector<std::vector<std::vector<std::vector<int>>>>
    FeaturesPerWorkerWeakModelAndNode;
absl::Status SampleInputFeatures(
    const proto::DistributedGradientBoostedTreesTrainingConfig& spe_config,
    int num_workers, const std::vector<int>& features,
    const distributed_decision_tree::LoadBalancer& load_balancer,
    const WeakModels& weak_models, FeaturesPerWorkerWeakModelAndNode* samples,
    utils::RandomEngine* rnd);

// Randomly selects "num_sampled_features" features from "features".
absl::Status SampleFeatures(const std::vector<int>& features,
                            int num_sampled_features,
                            std::vector<int>* sampled_features,
                            utils::RandomEngine* rnd);

// Extracts the sampled features for a specific worker.
absl::Status ExactSampledFeaturesForWorker(
    const FeaturesPerWorkerWeakModelAndNode& sampled_features, int worker_idx,
    proto::WorkerRequest::FindSplits* request, int* num_selected_features);

// Determines the number of workers per type.
absl::Status DivideWorkers(int num_all_workers,
                           const float ratio_evaluation_workers,
                           int* num_train_workers, int* num_eval_workers);

// Splits the validation dataset among the evaluation workers.
absl::StatusOr<std::vector<ValidationDataset>> DivideValidationDataset(
    const absl::string_view typed_path, const int num_workers);

}  // namespace internal

}  // namespace distributed_gradient_boosted_trees
}  // namespace model
}  // namespace yggdrasil_decision_forests

#endif  // YGGDRASIL_DECISION_FORESTS_LEARNER_DISTRIBUTED_GRADIENT_BOOSTED_TREES_DISTRIBUTED_GRADIENT_BOOSTED_TREES_H_

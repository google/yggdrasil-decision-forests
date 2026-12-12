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

#include "yggdrasil_decision_forests/learner/distributed_decision_tree/dataset_cache/dataset_cache_reader.h"

#include <stdint.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <iterator>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/log.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "yggdrasil_decision_forests/dataset/data_spec.pb.h"
#include "yggdrasil_decision_forests/dataset/types.h"
#include "yggdrasil_decision_forests/learner/distributed_decision_tree/dataset_cache/column_cache.h"
#include "yggdrasil_decision_forests/learner/distributed_decision_tree/dataset_cache/dataset_cache.h"
#include "yggdrasil_decision_forests/learner/distributed_decision_tree/dataset_cache/dataset_cache_common.h"
#include "yggdrasil_decision_forests/utils/concurrency.h"
#include "yggdrasil_decision_forests/utils/filesystem.h"
#include "yggdrasil_decision_forests/utils/logging.h"
#include "yggdrasil_decision_forests/utils/status_macros.h"
#include "yggdrasil_decision_forests/utils/synchronization_primitives.h"

namespace yggdrasil_decision_forests {
namespace model {
namespace distributed_decision_tree {
namespace dataset_cache {

std::string DatasetCacheReader::MetadataInformation() const {
  auto report = MetaDataReport(meta_data(), features_);
  absl::SubstituteAndAppend(&report, "Number of loaded columns: $0\n",
                            features_.size());
  return report;
}

absl::StatusOr<std::unique_ptr<DatasetCacheReader>> DatasetCacheReader::Create(
    absl::string_view path, const proto::DatasetCacheReaderOptions& options) {
  const auto begin = absl::Now();
  auto cache = absl::WrapUnique(new DatasetCacheReader(path, options));
  RETURN_IF_ERROR(file::GetBinaryProto(file::JoinPath(path, kFilenameMetaData),
                                       &cache->meta_data_, file::Defaults()));

  // List the features available to the reader.
  if (options.features().empty()) {
    if (options.load_all_features()) {
      // Make all the features available.
      cache->features_.resize(cache->meta_data_.columns_size());
      std::iota(cache->features_.begin(), cache->features_.end(), 0);
    }
  } else {
    if (options.load_all_features()) {
      return absl::InvalidArgumentError(
          "Not allowed configuration: \"features\" is not empty and "
          "\"load_all_features\" is true.");
    }
    cache->features_ = {options.features().begin(), options.features().end()};
  }
  std::sort(cache->features_.begin(), cache->features_.end());
  LOG(INFO) << "Create dataset cache reader on " << cache->features_.size()
            << " / " << cache->meta_data_.columns_size() << " feature(s) and "
            << cache->meta_data_.num_examples() << " example(s)";

  RETURN_IF_ERROR(dataset::CheckNumExamples(cache->meta_data_.num_examples()));

  if (cache->meta_data_.has_weight_column_idx()) {
    // Load the weight values.
    LOG(INFO) << "Loading weights in memory";
    cache->weights_.reserve(cache->meta_data_.num_examples());
    RETURN_IF_ERROR(ShardedFloatColumnReader::ReadAndAppend(
        file::JoinPath(path, kFilenameRaw,
                       absl::StrCat(kFilenameColumn,
                                    cache->meta_data_.weight_column_idx()),
                       kFilenameShardNoUnderscore),
        /*begin_shard_idx=*/0,
        /*end_shard_idx=*/cache->meta_data_.num_shards_in_feature_cache(),
        &cache->weights_));
  }

  if (cache->meta_data_.has_label_column_idx()) {
    LOG(INFO) << "Loading labels in memory";

    const auto label_column_idx = cache->meta_data_.label_column_idx();
    const auto& label_column_metadata =
        cache->meta_data_.columns(label_column_idx);
    switch (label_column_metadata.type_case()) {
      case proto::CacheMetadata_Column::kCategorical: {
        // Load the categorical label values.
        std::vector<ClassificationLabelType> data;
        data.reserve(cache->meta_data_.num_examples());
        RETURN_IF_ERROR(
            ShardedIntegerColumnReader<ClassificationLabelType>::ReadAndAppend(
                file::JoinPath(path, kFilenameRaw,
                               absl::StrCat(kFilenameColumn, label_column_idx),
                               kFilenameShardNoUnderscore),
                /*max_value=*/
                label_column_metadata.categorical().num_values(),
                /*begin_shard_idx=*/0,
                /*end_shard_idx=*/
                cache->meta_data_.num_shards_in_feature_cache(), &data));
        cache->classification_labels_.own(std::move(data));
      } break;

      case proto::CacheMetadata_Column::kNumerical: {
        // Load the numerical label values.
        std::vector<float> data;
        data.reserve(cache->meta_data_.num_examples());
        RETURN_IF_ERROR(ShardedFloatColumnReader::ReadAndAppend(
            file::JoinPath(path, kFilenameRaw,
                           absl::StrCat(kFilenameColumn, label_column_idx),
                           kFilenameShardNoUnderscore),
            /*begin_shard_idx=*/0,
            /*end_shard_idx=*/
            cache->meta_data_.num_shards_in_feature_cache(), &data));
        cache->regression_labels_.own(std::move(data));
      } break;

      case proto::CacheMetadata_Column::kBoolean:
        return absl::InvalidArgumentError("Boolean label not supported.");

      case proto::CacheMetadata_Column::kHash:
        return absl::InvalidArgumentError("Hash label not supported.");

      case proto::CacheMetadata_Column::TYPE_NOT_SET:
        return absl::InvalidArgumentError("Label type not set");
    }
  }

  if (cache->meta_data_.has_group_column_idx()) {
    LOG(INFO) << "Loading ranking group in memory";
    const auto group_column_idx = cache->meta_data_.group_column_idx();
    const auto& group_column_metadata =
        cache->meta_data_.columns(group_column_idx);
    uint64_t max_group_value = 0;
    switch (group_column_metadata.type_case()) {
      case proto::CacheMetadata_Column::kHash:
        max_group_value = kMaxValueHashType;
        break;
      case proto::CacheMetadata_Column::kCategorical:
        max_group_value = group_column_metadata.categorical().num_values();
        break;
      default:
        return absl::InvalidArgumentError(
            "Group column must be of type HASH or CATEGORICAL.");
    }

    std::vector<RankingGroupType> data;
    data.reserve(cache->meta_data_.num_examples());
    RETURN_IF_ERROR(ShardedIntegerColumnReader<RankingGroupType>::ReadAndAppend(
        file::JoinPath(path, kFilenameRaw,
                       absl::StrCat(kFilenameColumn, group_column_idx),
                       kFilenameShardNoUnderscore),
        /*max_value=*/
        max_group_value,
        /*begin_shard_idx=*/0,
        /*end_shard_idx=*/
        cache->meta_data_.num_shards_in_feature_cache(), &data));
    cache->ranking_groups_.own(std::move(data));
  }

  if (options.load_cache_in_memory()) {
    RETURN_IF_ERROR(cache->InitializeAndLoadInMemoryCache());
  }

  LOG(INFO) << "Dataset cache meta-data:\n" << cache->MetadataInformation();
  LOG(INFO) << "Dataset cache reader created in " << absl::Now() - begin;
  return cache;
}

absl::Status DatasetCacheReader::release_ranking_groups() {
  if (ranking_groups_.empty()) {
    return absl::InvalidArgumentError("Ranking groups are not available");
  }
  ranking_groups_.release();
  return absl::OkStatus();
}

absl::Status DatasetCacheReader::NonBlockingLoadingFeatures(
    const std::vector<int>& load_features, const int num_threads) {
  if (!options_.load_cache_in_memory()) {
    return absl::OkStatus();
  }

  if (IsNonBlockingLoadingInProgress()) {
    return absl::InternalError(
        "Non-blocking feature loading already in progress.");
  }
  utils::concurrency::MutexLock lock(non_blocking_.status_mutex);
  non_blocking_.is_running = true;
  non_blocking_.status = {};  // Clear status
  non_blocking_.load_features = load_features;

  non_blocking_.loading_thread =
      std::make_unique<utils::concurrency::Thread>([this, num_threads]() {
        const auto begin = absl::Now();

        {
          utils::concurrency::ThreadPool pool(
              std::min<int>(non_blocking_.load_features.size(), num_threads),
              {.name_prefix = std::string("LoadFeatures")});
          for (const int column_idx : non_blocking_.load_features) {
            pool.Schedule([&, column_idx]() {
              if (has_feature(column_idx)) {
                LOG(INFO) << "Did not load feature " << column_idx
                          << " since it has already been loaded.";
                return;
              }
              {
                utils::concurrency::MutexLock l(non_blocking_.status_mutex);
                if (!non_blocking_.status.ok()) {
                  return;
                }
              }
              size_t column_memory_usage;
              const auto status =
                  LoadInMemoryCacheColumn(column_idx, &column_memory_usage);
              utils::concurrency::MutexLock l(non_blocking_.status_mutex);
              non_blocking_.status.Update(status);
            });
          }
        }  // Join on "pool".

        LOG(INFO) << "Non-blocking feature update done in "
                  << (absl::Now() - begin);
        DCHECK(non_blocking_.is_running);
        non_blocking_.is_running = false;
      });

  return absl::OkStatus();
}

bool DatasetCacheReader::IsNonBlockingLoadingInProgress() {
  return non_blocking_.loading_thread != nullptr;
}

const std::vector<int>&
DatasetCacheReader::NonBlockingLoadingInProgressLoadedFeatures() const {
  return non_blocking_.load_features;
}

absl::StatusOr<bool> DatasetCacheReader::CheckAndUpdateNonBlockingLoading() {
  utils::concurrency::MutexLock lock(non_blocking_.status_mutex);
  if (non_blocking_.is_running) {
    // Still running.
    return true;
  }
  if (non_blocking_.loading_thread == nullptr) {
    // Not running.
    return false;
  }
  LOG(INFO) << "Non-blocking work done. Making the new features available";

  // Wait for the loading thread.
  non_blocking_.loading_thread->Join();
  non_blocking_.loading_thread.reset();

  // Propagate the loading thread error (if any).
  if (!non_blocking_.status.ok()) {
    LOG(INFO) << "Error in non-blocking loading: "
              << non_blocking_.status.message();
    return absl::Status(non_blocking_.status);
  }

  // Update the meta-data. After this, the changes are visible to the user.
  RETURN_IF_ERROR(ApplyLoadingAndUnloadingFeaturesToMetadata(
      non_blocking_.load_features, {}));
  non_blocking_.load_features.clear();
  return false;
}

absl::Status DatasetCacheReader::LoadingAndUnloadingFeatures(
    const std::vector<int>& load_features,
    const std::vector<int>& unload_features) {
  if (IsNonBlockingLoadingInProgress()) {
    return absl::InternalError(
        "Non-blocking feature loading already in progress.");
  }

  LOG(INFO) << "Loading " << load_features.size() << " and unloading "
            << unload_features.size() << " feature(s)";

  if (options_.load_cache_in_memory()) {
    const auto begin = absl::Now();

    for (const int column_idx : unload_features) {
      RETURN_IF_ERROR(UnloadInMemoryCacheColumn(column_idx));
    }

    if (!load_features.empty()) {
      absl::Status worker_status;
      {
        utils::concurrency::Mutex mutex_worker_status;
        utils::concurrency::ThreadPool pool(
            std::min<int>(load_features.size(), 20),
            {.name_prefix = std::string("LoadFeatures")});

        for (const int column_idx : load_features) {
          pool.Schedule([&, column_idx]() {
            {
              utils::concurrency::MutexLock l(mutex_worker_status);
              if (!worker_status.ok()) {
                return;
              }
            }
            size_t column_memory_usage;
            const auto status =
                LoadInMemoryCacheColumn(column_idx, &column_memory_usage);
            utils::concurrency::MutexLock l(mutex_worker_status);
            worker_status.Update(status);
          });
        }
      }
      RETURN_IF_ERROR(worker_status);
    }

    LOG(INFO) << "Update loaded features in " << (absl::Now() - begin);
  }

  return ApplyLoadingAndUnloadingFeaturesToMetadata(load_features,
                                                    unload_features);
}

absl::Status DatasetCacheReader::ApplyLoadingAndUnloadingFeaturesToMetadata(
    const std::vector<int>& load_features,
    const std::vector<int>& unload_features) {
  std::vector<int> new_features;
  new_features.reserve(features_.size() + load_features.size() -
                       unload_features.size());
  std::set_difference(features_.begin(), features_.end(),
                      unload_features.begin(), unload_features.end(),
                      std::back_inserter(new_features));
  new_features.insert(new_features.end(), load_features.begin(),
                      load_features.end());
  std::sort(new_features.begin(), new_features.end());
  if (new_features.size() !=
      features_.size() + load_features.size() - unload_features.size()) {
    return absl::InternalError(absl::Substitute(
        "Unexpected number of features after load/unload features ($0) + "
        "load_features ($1) unload_features ($2) != new_features ($3)",
        features_.size(), load_features.size(), unload_features.size(),
        new_features.size()));
  }
  features_ = new_features;
  return absl::OkStatus();
}

bool DatasetCacheReader::has_feature(const int feature) const {
  const auto it = std::lower_bound(features_.begin(), features_.end(), feature);
  return (it != features_.end()) && (*it == feature);
}

absl::Status DatasetCacheReader::UnloadInMemoryCacheColumn(
    const int column_idx) {
  const auto& column = meta_data().columns(column_idx);
  switch (column.type_case()) {
    case proto::CacheMetadata_Column::kCategorical:
      STATUS_CHECK(in_memory_cache_.inorder_categorical_columns_[column_idx] !=
                   nullptr);
      in_memory_cache_.inorder_categorical_columns_[column_idx].reset();
      break;

    case proto::CacheMetadata_Column::kNumerical:
      if (column.numerical().discretized()) {
        STATUS_CHECK(in_memory_cache_
                         .inorder_discretized_numerical_columns_[column_idx] !=
                     nullptr);
        STATUS_CHECK(
            !in_memory_cache_
                 .boundaries_of_discretized_numerical_columns_[column_idx]
                 .empty());
      } else {
        STATUS_CHECK(in_memory_cache_.inorder_numerical_columns_[column_idx] !=
                     nullptr);
        STATUS_CHECK(
            in_memory_cache_
                .presorted_numerical_example_idx_columns_[column_idx] !=
            nullptr);
        STATUS_CHECK(
            in_memory_cache_
                .presorted_numerical_unique_values_columns_[column_idx] !=
            nullptr);
      }

      in_memory_cache_.inorder_numerical_columns_[column_idx].reset();
      in_memory_cache_.presorted_numerical_example_idx_columns_[column_idx]
          .reset();
      in_memory_cache_.presorted_numerical_unique_values_columns_[column_idx]
          .reset();
      in_memory_cache_.inorder_discretized_numerical_columns_[column_idx]
          .reset();
      in_memory_cache_.boundaries_of_discretized_numerical_columns_[column_idx]
          .clear();
      break;

    case proto::CacheMetadata_Column::kBoolean:
      STATUS_CHECK(in_memory_cache_.inorder_boolean_columns_[column_idx] !=
                   nullptr);
      in_memory_cache_.inorder_boolean_columns_[column_idx].reset();
      break;

    case proto::CacheMetadata_Column::kHash:
      STATUS_CHECK(in_memory_cache_.inorder_hash_columns_[column_idx] !=
                   nullptr);
      in_memory_cache_.inorder_hash_columns_[column_idx].reset();
      break;

    case proto::CacheMetadata_Column::TYPE_NOT_SET:
      break;
  }
  return absl::OkStatus();
}

absl::Status DatasetCacheReader::LoadInMemoryCacheColumn(int column_idx,
                                                         size_t* memory_usage) {
  *memory_usage = 0;
  const auto& column = meta_data().columns(column_idx);
  switch (column.type_case()) {
    case proto::CacheMetadata_Column::kCategorical: {
      auto& dst = in_memory_cache_.inorder_categorical_columns_[column_idx];
      STATUS_CHECK(dst == nullptr);
      dst = std::make_unique<
          InMemoryIntegerColumnReaderFactory<CategoricalType>>();
      const auto max_value =
          meta_data_.columns(column_idx).categorical().num_values();
      RETURN_IF_ERROR(
          dst->Load(file::JoinPath(path_, kFilenameRaw,
                                   absl::StrCat(kFilenameColumn, column_idx),
                                   kFilenameShardNoUnderscore),
                    /*max_value=*/
                    max_value,
                    /*max_num_values=*/options_.reading_buffer(),
                    /*begin_shard_idx=*/0,
                    /*end_shard_idx=*/meta_data_.num_shards_in_feature_cache(),
                    /*reserve=*/meta_data_.num_examples()));
      *memory_usage += dst->MemoryUsage();
    } break;

    case proto::CacheMetadata_Column::kNumerical: {
      auto& dst_in_order =
          in_memory_cache_.inorder_numerical_columns_[column_idx];
      auto& dst_presorted_example_idxs =
          in_memory_cache_.presorted_numerical_example_idx_columns_[column_idx];
      auto& dst_presorted_unique_values =
          in_memory_cache_
              .presorted_numerical_unique_values_columns_[column_idx];
      auto& dst_discretized_values =
          in_memory_cache_.inorder_discretized_numerical_columns_[column_idx];
      auto& dst_discretized_boundaries =
          in_memory_cache_
              .boundaries_of_discretized_numerical_columns_[column_idx];

      STATUS_CHECK(dst_in_order == nullptr);
      STATUS_CHECK(dst_presorted_example_idxs == nullptr);
      STATUS_CHECK(dst_presorted_unique_values == nullptr);
      STATUS_CHECK(dst_discretized_values == nullptr);
      STATUS_CHECK(dst_discretized_boundaries.empty());

      if (column.numerical().discretized()) {
        dst_discretized_values =
            std::make_unique<InMemoryIntegerColumnReaderFactory<
                DiscretizedIndexedNumericalType>>();
        RETURN_IF_ERROR(dst_discretized_values->Load(
            file::JoinPath(path_, kFilenameIndexed,
                           absl::StrCat(kFilenameColumn, column_idx),
                           kFilenameDiscretizedValuesNoUnderscore),
            /*max_value=*/column.numerical().num_discretized_values(),
            /*max_num_values=*/options_.reading_buffer(),
            /*begin_shard_idx=*/0,
            /*end_shard_idx=*/column.numerical().num_discretized_shards(),
            /*reserve=*/meta_data_.num_examples()));
        *memory_usage += dst_discretized_values->MemoryUsage();

        dst_discretized_boundaries.reserve(
            column.numerical().num_discretized_values() - 1);
        RETURN_IF_ERROR(ShardedFloatColumnReader::ReadAndAppend(
            file::JoinPath(path_, kFilenameIndexed,
                           absl::StrCat(kFilenameColumn, column_idx),
                           kFilenameBoundaryValueNoUnderscore),
            /*begin_shard_idx=*/0,
            /*end_shard_idx=*/1, &dst_discretized_boundaries));
        *memory_usage += dst_discretized_boundaries.size() * sizeof(float);
      } else {
        // Raw numerical value.
        dst_in_order = std::make_unique<InMemoryFloatColumnReaderFactory>();
        RETURN_IF_ERROR(dst_in_order->Load(
            file::JoinPath(path_, kFilenameRaw,
                           absl::StrCat(kFilenameColumn, column_idx),
                           kFilenameShardNoUnderscore),
            /*max_num_values=*/options_.reading_buffer(),
            /*begin_shard_idx=*/0,
            /*end_shard_idx=*/meta_data_.num_shards_in_feature_cache(),
            /*reserve=*/meta_data_.num_examples()));
        *memory_usage += dst_in_order->MemoryUsage();

        dst_presorted_example_idxs = std::make_unique<
            InMemoryIntegerColumnReaderFactory<ExampleIdxType>>();
        RETURN_IF_ERROR(dst_presorted_example_idxs->Load(
            file::JoinPath(path_, kFilenameIndexed,
                           absl::StrCat(kFilenameColumn, column_idx),
                           kFilenameExampleIdxNoUnderscore),
            /*max_value=*/MaxValueWithDeltaBit(meta_data_.num_examples()),
            /*max_num_values=*/options_.reading_buffer(),
            /*begin_shard_idx=*/0,
            /*end_shard_idx=*/meta_data_.num_shards_in_index_cache(),
            /*reserve=*/meta_data_.num_examples()));
        *memory_usage += dst_presorted_example_idxs->MemoryUsage();

        dst_presorted_unique_values =
            std::make_unique<InMemoryFloatColumnReaderFactory>();

        RETURN_IF_ERROR(dst_presorted_unique_values->Load(
            file::JoinPath(path_, kFilenameIndexed,
                           absl::StrCat(kFilenameColumn, column_idx),
                           kFilenameDeltaValueNoUnderscore),
            /*max_num_values=*/options_.reading_buffer(),
            /*begin_shard_idx=*/0,
            /*end_shard_idx=*/1,
            /*reserve=*/column.numerical().num_unique_values()));
        *memory_usage += dst_presorted_unique_values->MemoryUsage();
      }
    } break;

    case proto::CacheMetadata_Column::kBoolean: {
      auto& dst = in_memory_cache_.inorder_boolean_columns_[column_idx];
      STATUS_CHECK(dst == nullptr);

      dst = std::make_unique<InMemoryIntegerColumnReaderFactory<BooleanType>>();
      RETURN_IF_ERROR(
          dst->Load(file::JoinPath(path_, kFilenameRaw,
                                   absl::StrCat(kFilenameColumn, column_idx),
                                   kFilenameShardNoUnderscore),
                    /*max_value=*/2,
                    /*max_num_values=*/options_.reading_buffer(),
                    /*begin_shard_idx=*/0,
                    /*end_shard_idx=*/meta_data_.num_shards_in_feature_cache(),
                    /*reserve=*/meta_data_.num_examples()));
      *memory_usage += dst->MemoryUsage();
    } break;

    case proto::CacheMetadata_Column::kHash: {
      auto& dst = in_memory_cache_.inorder_hash_columns_[column_idx];
      STATUS_CHECK(dst == nullptr);

      dst = std::make_unique<InMemoryIntegerColumnReaderFactory<HashType>>();
      RETURN_IF_ERROR(
          dst->Load(file::JoinPath(path_, kFilenameRaw,
                                   absl::StrCat(kFilenameColumn, column_idx),
                                   kFilenameShardNoUnderscore),
                    /*max_value=*/kMaxValueHashType,
                    /*max_num_values=*/options_.reading_buffer(),
                    /*begin_shard_idx=*/0,
                    /*end_shard_idx=*/meta_data_.num_shards_in_feature_cache(),
                    /*reserve=*/meta_data_.num_examples()));
      *memory_usage += dst->MemoryUsage();
    } break;

    case proto::CacheMetadata_Column::TYPE_NOT_SET:
      break;
  }
  return absl::OkStatus();
}

absl::Status DatasetCacheReader::InitializeAndLoadInMemoryCache() {
  LOG(INFO) << "Loading features in memory";

  const auto num_columns = meta_data().columns_size();
  in_memory_cache_.inorder_categorical_columns_.resize(num_columns);
  in_memory_cache_.inorder_numerical_columns_.resize(num_columns);
  in_memory_cache_.presorted_numerical_example_idx_columns_.resize(num_columns);
  in_memory_cache_.presorted_numerical_unique_values_columns_.resize(
      num_columns);
  in_memory_cache_.inorder_boolean_columns_.resize(num_columns);
  in_memory_cache_.inorder_discretized_numerical_columns_.resize(num_columns);
  in_memory_cache_.boundaries_of_discretized_numerical_columns_.resize(
      num_columns);
  in_memory_cache_.inorder_hash_columns_.resize(num_columns);

  const auto begin = absl::Now();
  std::atomic<size_t> memory_usage{0};

  absl::Status worker_status;
  {
    utils::concurrency::Mutex mutex_worker_status;
    utils::concurrency::ThreadPool pool(
        20, {.name_prefix = std::string("LoadFeatures")});
    for (const int column_idx : features_) {
      pool.Schedule([&, column_idx]() {
        {
          utils::concurrency::MutexLock l(mutex_worker_status);
          if (!worker_status.ok()) {
            return;
          }
        }
        size_t column_memory_usage;
        const auto status =
            LoadInMemoryCacheColumn(column_idx, &column_memory_usage);
        memory_usage += column_memory_usage;
        utils::concurrency::MutexLock l(mutex_worker_status);
        worker_status.Update(status);
      });
    }
  }
  RETURN_IF_ERROR(worker_status);

  load_in_memory_duration_ = absl::Now() - begin;
  LOG(INFO) << "Features loaded in memory in " << load_in_memory_duration_
            << " for " << (memory_usage / (1024 * 1024)) << " MB";
  return absl::OkStatus();
}

uint64_t DatasetCacheReader::num_examples() const {
  return meta_data_.num_examples();
}

int DatasetCacheReader::delta_bit_idx() const {
  DCHECK(meta_data_.has_delta_bit_idx());
  return meta_data_.delta_bit_idx();
}

absl::Span<const ClassificationLabelType>
DatasetCacheReader::categorical_labels() const {
  return classification_labels_.values();
}

absl::Span<const RegressionLabelType> DatasetCacheReader::regression_labels()
    const {
  return regression_labels_.values();
}

absl::Span<const RankingLabelType> DatasetCacheReader::ranking_labels() const {
  return regression_labels_.values();
}

absl::Span<const RankingGroupType> DatasetCacheReader::ranking_groups() const {
  return ranking_groups_.values();
}

const std::vector<float>& DatasetCacheReader::weights() const {
  return weights_;
}

absl::StatusOr<std::unique_ptr<AbstractIntegerColumnIterator<ExampleIdxType>>>
DatasetCacheReader::PresortedNumericalFeatureExampleIterator(
    int column_idx) const {
  if (!meta_data().columns(column_idx).has_numerical()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Column ", column_idx, " is not numerical"));
  }

  if (options_.load_cache_in_memory()) {
    if (in_memory_cache_.presorted_numerical_example_idx_columns_[column_idx] ==
        nullptr) {
      return absl::InvalidArgumentError(
          absl::StrCat("Column ", column_idx, " is not available"));
    }

    return in_memory_cache_
        .presorted_numerical_example_idx_columns_[column_idx]
        ->CreateIterator();
  }

  auto reader = std::make_unique<ShardedIntegerColumnReader<ExampleIdxType>>();
  RETURN_IF_ERROR(reader->Open(
      file::JoinPath(path_, kFilenameIndexed,
                     absl::StrCat(kFilenameColumn, column_idx),
                     kFilenameExampleIdxNoUnderscore),
      /*max_value=*/MaxValueWithDeltaBit(meta_data_.num_examples()),
      /*max_num_values=*/options_.reading_buffer(),
      /*begin_shard_idx=*/0,
      /*end_shard_idx=*/meta_data_.num_shards_in_index_cache()));
  return reader;
}

absl::StatusOr<std::unique_ptr<AbstractFloatColumnIterator>>
DatasetCacheReader::PresortedNumericalFeatureValueIterator(
    int column_idx) const {
  if (!meta_data().columns(column_idx).has_numerical()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Column ", column_idx, " is not numerical"));
  }

  if (options_.load_cache_in_memory()) {
    if (in_memory_cache_
            .presorted_numerical_unique_values_columns_[column_idx] ==
        nullptr) {
      return absl::InvalidArgumentError(
          absl::StrCat("Column ", column_idx, " is not available"));
    }
    return in_memory_cache_
        .presorted_numerical_unique_values_columns_[column_idx]
        ->CreateIterator();
  }

  auto reader = std::make_unique<ShardedFloatColumnReader>();
  RETURN_IF_ERROR(
      reader->Open(file::JoinPath(path_, kFilenameIndexed,
                                  absl::StrCat(kFilenameColumn, column_idx),
                                  kFilenameDeltaValueNoUnderscore),
                   /*max_num_values=*/options_.reading_buffer(),
                   /*begin_shard_idx=*/0,
                   /*end_shard_idx=*/1));
  return reader;
}

absl::StatusOr<std::unique_ptr<AbstractFloatColumnIterator>>
DatasetCacheReader::InOrderNumericalFeatureValueIterator(int column_idx) const {
  if (!meta_data().columns(column_idx).has_numerical()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Column ", column_idx, " is not numerical"));
  }

  if (options_.load_cache_in_memory()) {
    if (in_memory_cache_.inorder_numerical_columns_[column_idx] == nullptr) {
      return absl::InvalidArgumentError(
          absl::StrCat("Column ", column_idx, " is not available"));
    }
    return in_memory_cache_.inorder_numerical_columns_[column_idx]
        ->CreateIterator();
  }

  auto reader = std::make_unique<ShardedFloatColumnReader>();
  RETURN_IF_ERROR(
      reader->Open(file::JoinPath(path_, kFilenameRaw,
                                  absl::StrCat(kFilenameColumn, column_idx),
                                  kFilenameShardNoUnderscore),
                   /*max_num_values=*/options_.reading_buffer(),
                   /*begin_shard_idx=*/0,
                   /*end_shard_idx=*/meta_data_.num_shards_in_feature_cache()));
  return reader;
}

absl::StatusOr<std::unique_ptr<AbstractIntegerColumnIterator<CategoricalType>>>
DatasetCacheReader::InOrderCategoricalFeatureValueIterator(
    int column_idx) const {
  if (!meta_data().columns(column_idx).has_categorical()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Column ", column_idx, " is not categorical"));
  }

  if (options_.load_cache_in_memory()) {
    if (in_memory_cache_.inorder_categorical_columns_[column_idx] == nullptr) {
      return absl::InvalidArgumentError(
          absl::StrCat("Column ", column_idx, " is not available"));
    }

    return in_memory_cache_.inorder_categorical_columns_[column_idx]
        ->CreateIterator();
  }

  auto reader = std::make_unique<ShardedIntegerColumnReader<CategoricalType>>();
  RETURN_IF_ERROR(reader->Open(
      file::JoinPath(path_, kFilenameRaw,
                     absl::StrCat(kFilenameColumn, column_idx),
                     kFilenameShardNoUnderscore),
      /*max_value=*/meta_data_.columns(column_idx).categorical().num_values(),
      /*max_num_values=*/options_.reading_buffer(),
      /*begin_shard_idx=*/0,
      /*end_shard_idx=*/meta_data_.num_shards_in_feature_cache()));
  return reader;
}

absl::StatusOr<std::unique_ptr<AbstractIntegerColumnIterator<HashType>>>
DatasetCacheReader::InOrderHashFeatureValueIterator(int column_idx) const {
  if (!meta_data().columns(column_idx).has_hash()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Column ", column_idx, " is not hash"));
  }

  if (options_.load_cache_in_memory()) {
    if (in_memory_cache_.inorder_hash_columns_[column_idx] == nullptr) {
      return absl::InvalidArgumentError(
          absl::StrCat("Column ", column_idx, " is not available"));
    }

    return in_memory_cache_.inorder_hash_columns_[column_idx]->CreateIterator();
  }

  auto reader = std::make_unique<ShardedIntegerColumnReader<HashType>>();
  RETURN_IF_ERROR(
      reader->Open(file::JoinPath(path_, kFilenameRaw,
                                  absl::StrCat(kFilenameColumn, column_idx),
                                  kFilenameShardNoUnderscore),
                   /*max_value=*/kMaxValueHashType,
                   /*max_num_values=*/options_.reading_buffer(),
                   /*begin_shard_idx=*/0,
                   /*end_shard_idx=*/meta_data_.num_shards_in_feature_cache()));
  return reader;
}

absl::StatusOr<std::unique_ptr<AbstractIntegerColumnIterator<BooleanType>>>
DatasetCacheReader::InOrderBooleanFeatureValueIterator(int column_idx) const {
  if (!meta_data().columns(column_idx).has_boolean()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Column ", column_idx, " is not boolean"));
  }

  if (options_.load_cache_in_memory()) {
    if (in_memory_cache_.inorder_boolean_columns_[column_idx] == nullptr) {
      return absl::InvalidArgumentError(
          absl::StrCat("Column ", column_idx, " is not available"));
    }

    return in_memory_cache_.inorder_boolean_columns_[column_idx]
        ->CreateIterator();
  }

  auto reader = std::make_unique<ShardedIntegerColumnReader<BooleanType>>();
  RETURN_IF_ERROR(
      reader->Open(file::JoinPath(path_, kFilenameRaw,
                                  absl::StrCat(kFilenameColumn, column_idx),
                                  kFilenameShardNoUnderscore),
                   /*max_value=*/2,
                   /*max_num_values=*/options_.reading_buffer(),
                   /*begin_shard_idx=*/0,
                   /*end_shard_idx=*/meta_data_.num_shards_in_feature_cache()));
  return reader;
}

absl::StatusOr<std::unique_ptr<
    AbstractIntegerColumnIterator<DiscretizedIndexedNumericalType>>>
DatasetCacheReader::InOrderDiscretizedNumericalFeatureValueIterator(
    int column_idx) const {
  if (!meta_data().columns(column_idx).has_numerical()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Column ", column_idx, " is not numerical"));
  }

  if (!meta_data().columns(column_idx).numerical().discretized()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Column ", column_idx, " is not discretized"));
  }

  if (options_.load_cache_in_memory()) {
    if (in_memory_cache_.inorder_discretized_numerical_columns_[column_idx] ==
        nullptr) {
      return absl::InvalidArgumentError(
          absl::StrCat("Column ", column_idx, " is not available"));
    }

    return in_memory_cache_.inorder_discretized_numerical_columns_[column_idx]
        ->CreateIterator();
  }

  auto reader = std::make_unique<
      ShardedIntegerColumnReader<DiscretizedIndexedNumericalType>>();
  RETURN_IF_ERROR(reader->Open(
      file::JoinPath(path_, kFilenameIndexed,
                     absl::StrCat(kFilenameColumn, column_idx),
                     kFilenameDiscretizedValuesNoUnderscore),
      /*max_value=*/
      meta_data_.columns(column_idx).numerical().num_discretized_values(),
      /*max_num_values=*/options_.reading_buffer(),
      /*begin_shard_idx=*/0,
      /*end_shard_idx=*/
      meta_data().columns(column_idx).numerical().num_discretized_shards()));
  return reader;
}

absl::StatusOr<std::unique_ptr<
    AbstractIntegerColumnIterator<DiscretizedIndexedNumericalType>>>
DatasetCacheReader::InOrderDiscretizedNumericalFeatureValueIterator(
    int column_idx, size_t begin_idx, size_t end_idx) const {
  if (!meta_data().columns(column_idx).has_numerical()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Column ", column_idx, " is not numerical"));
  }

  if (!meta_data().columns(column_idx).numerical().discretized()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Column ", column_idx, " is not discretized"));
  }

  if (options_.load_cache_in_memory()) {
    if (in_memory_cache_.inorder_discretized_numerical_columns_[column_idx] ==
        nullptr) {
      return absl::InvalidArgumentError(
          absl::StrCat("Column ", column_idx, " is not available"));
    }

    return in_memory_cache_.inorder_discretized_numerical_columns_[column_idx]
        ->CreateIterator(begin_idx, end_idx);
  }

  return absl::InvalidArgumentError(
      "InOrderDiscretizedNumericalFeatureValueIterator does not support "
      "begin/end index without in-memory caching");
}

const std::vector<float>&
DatasetCacheReader::DiscretizedNumericalFeatureBoundaries(
    int column_idx) const {
  return in_memory_cache_
      .boundaries_of_discretized_numerical_columns_[column_idx];
}

}  // namespace dataset_cache
}  // namespace distributed_decision_tree
}  // namespace model
namespace dataset {

using model::distributed_decision_tree::dataset_cache::kFilenameMetaDataPostfix;
using model::distributed_decision_tree::dataset_cache::kFilenamePartialMetaData;
using model::distributed_decision_tree::dataset_cache::PartialRawColumnFilePath;
using model::distributed_decision_tree::dataset_cache::proto::
    PartialColumnShardMetadata;
using model::distributed_decision_tree::dataset_cache::proto::
    PartialDatasetMetadata;

absl::Status PartialDatasetCacheDataSpecCreator::InferColumnsAndTypes(
    const std::vector<std::string>& paths,
    const proto::DataSpecificationGuide& guide,
    proto::DataSpecification* data_spec) {
  if (paths.size() != 1) {
    return absl::InvalidArgumentError(
        "The inference of dataspec on a partial dataset cache requires  "
        "exactly one file path");
  }
  const auto& cache_path = paths.front();

  PartialDatasetMetadata partial_meta_data;
  RETURN_IF_ERROR(
      file::GetBinaryProto(file::JoinPath(cache_path, kFilenamePartialMetaData),
                           &partial_meta_data, file::Defaults()));

  for (int col_idx = 0; col_idx < partial_meta_data.column_names_size();
       col_idx++) {
    const auto col_name = partial_meta_data.column_names(col_idx);

    // Load the column+shard meta-data.
    PartialColumnShardMetadata shard_meta_data;
    RETURN_IF_ERROR(file::GetBinaryProto(
        absl::StrCat(
            PartialRawColumnFilePath(cache_path, col_idx, /*shard_idx=*/0),
            kFilenameMetaDataPostfix),
        &shard_meta_data, file::Defaults()));

    // Create the column name and type.
    proto::Column* column = data_spec->add_columns();
    column->set_name(col_name);
    switch (shard_meta_data.type_case()) {
      case PartialColumnShardMetadata::kNumerical:
        column->set_type(dataset::proto::ColumnType::NUMERICAL);
        break;
      case PartialColumnShardMetadata::kCategorical:
        column->set_type(dataset::proto::ColumnType::CATEGORICAL);
        column->mutable_categorical()->set_is_already_integerized(
            shard_meta_data.categorical().has_number_of_unique_values());
        break;
      case PartialColumnShardMetadata::TYPE_NOT_SET:
        break;
    }
  }
  return absl::OkStatus();
}

absl::Status
PartialDatasetCacheDataSpecCreator::ComputeColumnStatisticsColumnAndShard(
    const int col_idx, const PartialColumnShardMetadata& shard_meta_data,
    proto::DataSpecification* data_spec,
    proto::DataSpecificationAccumulator* accumulator) {
  proto::Column* column = data_spec->mutable_columns(col_idx);
  auto* col_accumulator = accumulator->mutable_columns(col_idx);

  if (col_idx == 0) {
    // We only count the number of examples in the first columns.
    data_spec->set_created_num_rows(data_spec->created_num_rows() +
                                    shard_meta_data.num_examples());
  }
  column->set_count_nas(column->count_nas() +
                        shard_meta_data.num_missing_examples());

  switch (shard_meta_data.type_case()) {
    case PartialColumnShardMetadata::kNumerical:
      col_accumulator->set_kahan_sum(
          col_accumulator->kahan_sum() +
          shard_meta_data.numerical().mean() *
              (shard_meta_data.num_examples() -
               shard_meta_data.num_missing_examples()));

      if (!col_accumulator->has_min_value() ||
          shard_meta_data.numerical().min() < col_accumulator->min_value()) {
        col_accumulator->set_min_value(shard_meta_data.numerical().min());
      }

      if (!col_accumulator->has_max_value() ||
          shard_meta_data.numerical().max() > col_accumulator->max_value()) {
        col_accumulator->set_max_value(shard_meta_data.numerical().max());
      }
      break;

    case PartialColumnShardMetadata::kCategorical: {
      const auto& src_categorical = shard_meta_data.categorical();
      auto* dst_categorical = column->mutable_categorical();

      if (dst_categorical->is_already_integerized()) {
        // Maximum value of "number_of_unique_values" seen in all the shards.
        dst_categorical->set_number_of_unique_values(
            std::max(dst_categorical->number_of_unique_values(),
                     src_categorical.number_of_unique_values()));
      } else {
        for (const auto& src_item : src_categorical.items()) {
          auto it_dst = dst_categorical->mutable_items()->find(src_item.first);
          if (it_dst == dst_categorical->items().end()) {
            // A new item.
            (*dst_categorical->mutable_items())[src_item.first].set_count(
                src_item.second.count());
          } else {
            // Increase the count of the known item.
            it_dst->second.set_count(it_dst->second.count() +
                                     src_item.second.count());
          }
        }
      }
    } break;

    case PartialColumnShardMetadata::TYPE_NOT_SET:
      break;
  }
  return absl::OkStatus();
}

absl::Status PartialDatasetCacheDataSpecCreator::ComputeColumnStatistics(
    const std::vector<std::string>& paths,
    const proto::DataSpecificationGuide& guide,
    proto::DataSpecification* data_spec,
    proto::DataSpecificationAccumulator* accumulator) {
  if (paths.size() != 1) {
    return absl::InvalidArgumentError("Path should have exactly one element");
  }
  const auto& cache_path = paths.front();

  PartialDatasetMetadata partial_meta_data;
  RETURN_IF_ERROR(
      file::GetBinaryProto(file::JoinPath(cache_path, kFilenamePartialMetaData),
                           &partial_meta_data, file::Defaults()));

  std::vector<int64_t> num_examples_per_columns(data_spec->columns_size(), 0);
  absl::Status thread_status;
  utils::concurrency::Mutex mutex_data;
  {
    utils::concurrency::ThreadPool thread_pool(
        /*num_threads=*/20, {.name_prefix = std::string("InferDataspec")});
    for (int col_idx = 0; col_idx < data_spec->columns_size(); col_idx++) {
      for (int shard_idx = 0; shard_idx < partial_meta_data.num_shards();
           shard_idx++) {
        const auto shard_meta_data_path = absl::StrCat(
            PartialRawColumnFilePath(cache_path, col_idx, shard_idx),
            kFilenameMetaDataPostfix);
        thread_pool.Schedule([shard_meta_data_path, &mutex_data, accumulator,
                              data_spec, col_idx, &num_examples_per_columns,
                              &thread_status]() {
          PartialColumnShardMetadata shard_meta_data;
          const auto status_get_binary = file::GetBinaryProto(
              shard_meta_data_path, &shard_meta_data, file::Defaults());

          utils::concurrency::MutexLock l(mutex_data);
          thread_status.Update(status_get_binary);
          if (!thread_status.ok()) {
            return;
          }
          num_examples_per_columns[col_idx] += shard_meta_data.num_examples();
          thread_status.Update(ComputeColumnStatisticsColumnAndShard(
              col_idx, shard_meta_data, data_spec, accumulator));
        });
      }
    }
  }

  RETURN_IF_ERROR(thread_status);

  if (!num_examples_per_columns.empty()) {
    for (int col_idx = 0; col_idx < num_examples_per_columns.size();
         col_idx++) {
      if (num_examples_per_columns[col_idx] !=
          num_examples_per_columns.front()) {
        LOG(FATAL) << "Invalid partial dataset cache: The different columns do "
                      "not have the same number of examples.";
      }
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<int64_t> PartialDatasetCacheDataSpecCreator::CountExamples(
    absl::string_view path) {
  return absl::UnimplementedError("CountExamples not implemented");
}

}  // namespace dataset
}  // namespace yggdrasil_decision_forests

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

#include "yggdrasil_decision_forests/learner/distributed_decision_tree/dataset_cache/dataset_cache.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "yggdrasil_decision_forests/dataset/data_spec.h"
#include "yggdrasil_decision_forests/dataset/data_spec_inference.h"
#include "yggdrasil_decision_forests/dataset/vertical_dataset.h"
#include "yggdrasil_decision_forests/dataset/vertical_dataset_io.h"
#include "yggdrasil_decision_forests/learner/distributed_decision_tree/dataset_cache/column_cache.h"
#include "yggdrasil_decision_forests/learner/distributed_decision_tree/dataset_cache/dataset_cache.pb.h"
#include "yggdrasil_decision_forests/learner/distributed_decision_tree/dataset_cache/dataset_cache_common.h"
#include "yggdrasil_decision_forests/learner/distributed_decision_tree/dataset_cache/dataset_cache_reader.h"
#include "yggdrasil_decision_forests/utils/distribute/implementations/multi_thread/multi_thread.pb.h"
#include "yggdrasil_decision_forests/utils/filesystem.h"
#include "yggdrasil_decision_forests/utils/test.h"
#include "yggdrasil_decision_forests/utils/test_utils.h"

namespace yggdrasil_decision_forests {
namespace model {
namespace distributed_decision_tree {
namespace dataset_cache {
namespace {

using test::EqualsProto;
using testing::ElementsAre;
using testing::ElementsAreArray;

class End2End : public ::testing::Test {
 public:
  void SetUp() override {
    // Prepare the dataspec.
    const auto dataset_path = absl::StrCat(
        "csv:",
        file::JoinPath(test::DataRootDirectory(),
                       "yggdrasil_decision_forests/test_data/"
                       "dataset/adult_train.csv"));
    dataset::CreateDataSpec(dataset_path, false, {}, &data_spec_);

    // Shard the dataset.
    CHECK_OK(LoadVerticalDataset(dataset_path, data_spec_, &dataset_));
    const auto sharded_dataset_path = absl::StrCat(
        "csv:", file::JoinPath(test::TmpDirectory(), "sharded_dataset.csv@20"));
    CHECK_OK(
        SaveVerticalDataset(dataset_, sharded_dataset_path,
                            /*num_records_by_shard=*/dataset_.nrow() / 20));

    // Multi-threads distribution.
    distribute::proto::Config distribute_config;
    distribute_config.set_implementation_key("MULTI_THREAD");

    proto::CreateDatasetCacheConfig config;

    // The "age" column will not be discretized (72 unique values), while the
    // "education_num" will be (15 unique values).
    config.set_max_unique_values_for_discretized_numerical(32);
    int32_t label_column_idx;
    CHECK_OK(dataset::GetSingleColumnIdxFromName("income", data_spec_,
                                                 &label_column_idx));
    config.set_label_column_idx(label_column_idx);

    cache_path_ = file::JoinPath(test::TmpDirectory(), "cache");

    EXPECT_OK(CreateDatasetCacheFromShardedFiles(sharded_dataset_path,
                                                 data_spec_, {}, cache_path_,
                                                 config, distribute_config));

    // Try to generate the cache again. Will be instantaneous as the cache is
    // already there.
    EXPECT_OK(CreateDatasetCacheFromShardedFiles(sharded_dataset_path,
                                                 data_spec_, {}, cache_path_,
                                                 config, distribute_config));

    meta_data_ = LoadCacheMetadata(cache_path_).value();
  }

  dataset::proto::DataSpecification data_spec_;
  std::string cache_path_;
  proto::CacheMetadata meta_data_;
  dataset::VerticalDataset dataset_;
};

// Check an in order numerical column.
TEST_F(End2End, NumericalInOrder) {
  ShardedFloatColumnReader reader;
  CHECK_OK(reader.Open(
      file::JoinPath(cache_path_, kFilenameRaw,
                     absl::StrCat(kFilenameColumn, 0),  // "age" column.
                     kFilenameShardNoUnderscore),
      /*max_num_values=*/1000,
      /*begin_shard_idx=*/0,
      /*end_shard_idx=*/meta_data_.num_shards_in_feature_cache()));

  const auto& ground_truth_values =
      dataset_
          .ColumnWithCastWithStatus<dataset::VerticalDataset::NumericalColumn>(
              0)
          .value()
          ->values();

  size_t num_examples = 0;
  double sum = 0;
  while (true) {
    CHECK_OK(reader.Next());
    const auto values = reader.Values();
    if (values.empty()) {
      break;
    }
    for (const float value : values) {
      EXPECT_EQ(value, ground_truth_values[num_examples]);
      sum += value;
      num_examples++;
    }
  }
  CHECK_OK(reader.Close());
  EXPECT_EQ(num_examples, 22792);
  EXPECT_NEAR(sum / num_examples, data_spec_.columns(0).numerical().mean(),
              0.001);
}

// Check an in order categorical column.
TEST_F(End2End, CategoricalInOrder) {
  EXPECT_EQ(data_spec_.columns(1).categorical().number_of_unique_values(),
            meta_data_.columns(1).categorical().num_values());
  const auto column_spec = data_spec_.columns(1);
  ShardedIntegerColumnReader<int32_t> reader;
  CHECK_OK(reader.Open(
      file::JoinPath(cache_path_, kFilenameRaw,
                     absl::StrCat(kFilenameColumn, 1),  // "workclass" column.
                     kFilenameShardNoUnderscore),
      /*max_value=*/
      meta_data_.columns(1).categorical().num_values(),
      /*max_num_values=*/1000,
      /*begin_shard_idx=*/0,
      /*end_shard_idx=*/meta_data_.num_shards_in_feature_cache()));

  const auto& ground_truth_values =
      dataset_
          .ColumnWithCastWithStatus<
              dataset::VerticalDataset::CategoricalColumn>(1)
          .value()
          ->values();

  size_t num_examples = 0;
  absl::flat_hash_map<int, int> histogram;
  while (true) {
    CHECK_OK(reader.Next());
    const auto values = reader.Values();
    if (values.empty()) {
      break;
    }
    for (const int32_t value : values) {
      // Note: Missing values are replaced in the cache creation.
      if (ground_truth_values[num_examples] != -1) {
        EXPECT_EQ(value, ground_truth_values[num_examples]);
      }
      histogram[value] += 1;
      num_examples++;
    }
  }

  LOG(INFO) << "Histogram:";
  for (auto x : histogram) {
    LOG(INFO) << "\t" << x.first << " : " << x.second;
  }

  CHECK_OK(reader.Close());
  EXPECT_EQ(num_examples, 22792);
  EXPECT_EQ(histogram.size(), meta_data_.columns(1).categorical().num_values());
  EXPECT_EQ(histogram[0], 3);
  EXPECT_EQ(histogram[1], 15879 + 1257 /*missing*/);
  EXPECT_EQ(histogram[2], 1777);
}

// A categorical column with exactly 128 or 32,768 values is at the boundary of
// the 1/2-byte and 2/4-byte integer encodings. The cache writer and the readers
// must use the same encoding.
TEST(CategoricalIntegerWidth, ValueCountAtEncodingBoundary) {
  for (const int num_values : {128, 32768}) {
    SCOPED_TRACE(num_values);
    std::string csv = "c,label\n";
    dataset::proto::DataSpecificationGuide guide;
    auto* column_guide = guide.add_column_guides();
    column_guide->set_column_name_pattern("^c$");
    column_guide->set_type(dataset::proto::CATEGORICAL);
    int num_examples = 0;
    if (num_values == 128) {
      // 127 items, each frequent enough to be in the dictionary (plus <OOD>).
      const int num_items = num_values - 1;
      num_examples = num_items * 10;
      for (int i = 0; i < num_examples; i++) {
        absl::StrAppend(&csv, "v", (i * 37) % num_items, ",", i % 3, "\n");
      }
    } else {
      // Integerized categorical with max value 32,767 (32,768 unique values).
      column_guide->mutable_categorial()->set_is_already_integerized(true);
      const std::vector<int> sample_values = {0,   1,     127,          128,
                                              255, 32766, num_values - 1};
      num_examples = sample_values.size() * 10;
      for (int i = 0; i < num_examples; i++) {
        absl::StrAppend(&csv, sample_values[i % sample_values.size()], ",",
                        i % 3, "\n");
      }
    }
    const std::string csv_path = file::JoinPath(
        test::TmpDirectory(), absl::StrCat("width_", num_values, ".csv"));
    CHECK_OK(file::SetContent(csv_path, csv));
    dataset::proto::DataSpecification data_spec;
    dataset::CreateDataSpec(absl::StrCat("csv:", csv_path), false, guide,
                            &data_spec);
    ASSERT_EQ(data_spec.columns(0).categorical().number_of_unique_values(),
              num_values);
    dataset::VerticalDataset dataset;
    CHECK_OK(LoadVerticalDataset(absl::StrCat("csv:", csv_path), data_spec,
                                 &dataset));
    const std::string sharded_path = absl::StrCat(
        "csv:", file::JoinPath(test::TmpDirectory(),
                               absl::StrCat("width_", num_values, ".csv@3")));
    CHECK_OK(
        SaveVerticalDataset(dataset, sharded_path,
                            /*num_records_by_shard=*/num_examples / 3 + 1));

    proto::CreateDatasetCacheConfig config;
    config.set_label_column_idx(1);
    distribute::proto::Config distribute_config;
    distribute_config.set_implementation_key("MULTI_THREAD");
    const std::string cache_path = file::JoinPath(
        test::TmpDirectory(), absl::StrCat("width_cache_", num_values));
    ASSERT_OK(CreateDatasetCacheFromShardedFiles(sharded_path, data_spec,
                                                 nullptr, cache_path, config,
                                                 distribute_config));

    const auto& expected =
        dataset.ColumnWithCast<dataset::VerticalDataset::CategoricalColumn>(0)
            ->values();
    for (const bool in_memory : {true, false}) {
      SCOPED_TRACE(in_memory);
      proto::DatasetCacheReaderOptions options;
      options.add_features(0);
      options.set_load_all_features(false);
      options.set_load_cache_in_memory(in_memory);
      const auto reader = DatasetCacheReader::Create(cache_path, options);
      ASSERT_OK(reader.status());
      auto iter_or = (*reader)->InOrderCategoricalFeatureValueIterator(0);
      ASSERT_OK(iter_or.status());
      auto& iter = *iter_or;
      std::vector<int32_t> values;
      while (true) {
        ASSERT_OK(iter->Next());
        const auto chunk = iter->Values();
        if (chunk.empty()) break;
        values.insert(values.end(), chunk.begin(), chunk.end());
      }
      ASSERT_OK(iter->Close());
      EXPECT_THAT(values, ElementsAreArray(expected));
    }
  }
}

// Check an sorted numerical categorical column.
TEST_F(End2End, SortedNumericalColumn) {
  const auto column_spec = data_spec_.columns(0);

  // List the delta values.
  ShardedFloatColumnReader delta_reader;
  CHECK_OK(delta_reader.Open(file::JoinPath(cache_path_, kFilenameIndexed,
                                            absl::StrCat(kFilenameColumn, 0),
                                            kFilenameDeltaValueNoUnderscore),
                             /*max_num_values=*/1000, 0, 1));

  std::vector<float> delta_values;
  float last_value = column_spec.numerical().min_value() - 1;
  while (true) {
    CHECK_OK(delta_reader.Next());
    const auto values = delta_reader.Values();
    if (values.empty()) {
      break;
    }
    for (const float value : values) {
      // The value are stored in strict increasing order.
      EXPECT_LT(last_value, value);
      delta_values.push_back(value);
      last_value = value;
    }
  }

  // List the example indices.
  ShardedIntegerColumnReader<int64_t> example_idx_reader;
  CHECK_OK(example_idx_reader.Open(
      file::JoinPath(cache_path_, kFilenameIndexed,
                     absl::StrCat(kFilenameColumn, 0),  // "age" column.
                     kFilenameExampleIdxNoUnderscore),
      /*max_value=*/MaxValueWithDeltaBit(meta_data_.num_examples()),
      /*max_num_values=*/1000,
      /*begin_shard_idx=*/0,
      /*end_shard_idx=*/meta_data_.num_shards_in_index_cache()));

  // Grab and sort the values of the feature.
  auto ground_truth_values =
      dataset_
          .ColumnWithCastWithStatus<dataset::VerticalDataset::NumericalColumn>(
              0)
          .value()
          ->values();
  for (auto& value : ground_truth_values) {
    if (std::isnan(value)) {
      value = column_spec.numerical().mean();
    }
  }
  auto sorted_ground_truth_values = ground_truth_values;
  std::sort(sorted_ground_truth_values.begin(),
            sorted_ground_truth_values.end());

  const auto mask_delta_bit = MaskDeltaBit(meta_data_.num_examples());
  const auto mask_example_idx = MaskExampleIdx(meta_data_.num_examples());

  int num_delta_bit_idx = 0;
  size_t num_examples = 0;
  while (true) {
    CHECK_OK(example_idx_reader.Next());
    const auto values = example_idx_reader.Values();
    if (values.empty()) {
      break;
    }
    for (const int64_t value : values) {
      const auto example_idx = value & mask_example_idx;
      EXPECT_EQ(ground_truth_values[example_idx],
                sorted_ground_truth_values[num_examples]);
      if (value & mask_delta_bit) {
        num_delta_bit_idx++;
      }
      EXPECT_EQ(delta_values[num_delta_bit_idx],
                ground_truth_values[example_idx]);
      num_examples++;
    }
  }

  CHECK_OK(example_idx_reader.Close());
  CHECK_OK(delta_reader.Close());

  EXPECT_EQ(num_examples, 22792);
  EXPECT_EQ(delta_values.size(), 73);
}

// Check an in order numerical column.
TEST_F(End2End, NumericalInOrderDiscretized) {
  ShardedFloatColumnReader reader;
  CHECK_OK(reader.Open(
      file::JoinPath(
          cache_path_, kFilenameRaw,
          absl::StrCat(kFilenameColumn, 4),  // "education_num" column.
          kFilenameShardNoUnderscore),
      /*max_num_values=*/1000,
      /*begin_shard_idx=*/0,
      /*end_shard_idx=*/meta_data_.num_shards_in_feature_cache()));

  const auto& ground_truth_values =
      dataset_
          .ColumnWithCastWithStatus<dataset::VerticalDataset::NumericalColumn>(
              4)
          .value()
          ->values();

  size_t num_examples = 0;
  double sum = 0;
  while (true) {
    CHECK_OK(reader.Next());
    const auto values = reader.Values();
    if (values.empty()) {
      break;
    }
    for (const float value : values) {
      EXPECT_EQ(value, ground_truth_values[num_examples]);
      sum += value;
      num_examples++;
    }
  }
  CHECK_OK(reader.Close());
  EXPECT_EQ(num_examples, 22792);
}

// Helper to create or resume an adult dataset cache (22,792 examples, 20 csv
// shards).
struct AdultCacheCreation {
  std::string sharded_dataset_path;
  dataset::proto::DataSpecification data_spec;
  proto::CreateDatasetCacheConfig config;
  distribute::proto::Config distribute_config;
  std::string cache_path;

  // Creates the cache, or resumes its creation.
  absl::Status Run() const {
    return CreateDatasetCacheFromShardedFiles(sharded_dataset_path, data_spec,
                                              /*columns=*/nullptr, cache_path,
                                              config, distribute_config);
  }

  std::string SortedColumnMetadataPath(const int column_idx) const {
    return file::JoinPath(IndexedColumnPath(cache_path, column_idx),
                          kFilenamePresortedMetaData);
  }

  std::string DonePath() const {
    return file::JoinPath(cache_path, kFilenameDone);
  }
};

AdultCacheCreation PrepareAdultCacheCreation(const absl::string_view name) {
  AdultCacheCreation creation;
  const auto dataset_path = absl::StrCat(
      "csv:", file::JoinPath(test::DataRootDirectory(),
                             "yggdrasil_decision_forests/test_data/"
                             "dataset/adult_train.csv"));
  dataset::CreateDataSpec(dataset_path, false, {}, &creation.data_spec);
  dataset::VerticalDataset dataset;
  CHECK_OK(LoadVerticalDataset(dataset_path, creation.data_spec, &dataset));
  creation.sharded_dataset_path = absl::StrCat(
      "csv:",
      file::JoinPath(test::TmpDirectory(), absl::StrCat(name, ".csv@20")));
  CHECK_OK(SaveVerticalDataset(dataset, creation.sharded_dataset_path,
                               /*num_records_by_shard=*/dataset.nrow() / 20));
  creation.distribute_config.set_implementation_key("MULTI_THREAD");
  int32_t label_column_idx;
  CHECK_OK(dataset::GetSingleColumnIdxFromName("income", creation.data_spec,
                                               &label_column_idx));
  creation.config.set_label_column_idx(label_column_idx);
  creation.cache_path =
      file::JoinPath(test::TmpDirectory(), absl::StrCat(name, "_cache"));
  return creation;
}

// Verifies that missing or corrupted job results are recomputed on resume and
// leftover temporary files are cleaned up.
TEST(ResumeDatasetCacheCreation, InvalidJobResults) {
  const auto creation = PrepareAdultCacheCreation("resume_invalid");
  ASSERT_OK(creation.Run());
  ASSERT_OK_AND_ASSIGN(const auto expected_meta_data,
                       LoadCacheMetadata(creation.cache_path));
  ASSERT_EQ(expected_meta_data.num_examples(), 22792);
  const int num_shards = expected_meta_data.num_shards_in_feature_cache();
  ASSERT_GT(num_shards, 2);
  // The "fnlwgt" numerical column is pre-sorted (i.e. not discretized).
  const int fnlwgt = 2;
  ASSERT_FALSE(expected_meta_data.columns(fnlwgt).numerical().discretized());
  // The temporary directory is deleted at the end of the creation.
  const auto tmp_directory = file::JoinPath(creation.cache_path, kFilenameTmp);
  ASSERT_OK_AND_ASSIGN(bool tmp_exists, file::FileExists(tmp_directory));
  EXPECT_FALSE(tmp_exists);

  // Simulate the files left by a preempted manager: a partially written result
  // (a temporary file, and no result), and corrupted results.
  const auto missing_shard_metadata_path =
      ShardMetadataPath(creation.cache_path, /*shard_idx=*/1, num_shards);
  ASSERT_OK(
      file::RecursivelyDelete(missing_shard_metadata_path, file::Defaults()));
  ASSERT_OK(file::RecursivelyCreateDir(tmp_directory, file::Defaults()));
  ASSERT_OK(file::SetContent(file::JoinPath(tmp_directory, "partial"), ""));
  const auto corrupted_shard_metadata_path =
      ShardMetadataPath(creation.cache_path, /*shard_idx=*/2, num_shards);
  ASSERT_OK(file::SetContent(corrupted_shard_metadata_path, ""));
  ASSERT_OK(file::SetContent(creation.SortedColumnMetadataPath(fnlwgt), ""));
  ASSERT_OK(file::RecursivelyDelete(creation.DonePath(), file::Defaults()));

  ASSERT_OK(creation.Run());

  ASSERT_OK_AND_ASSIGN(const auto meta_data,
                       LoadCacheMetadata(creation.cache_path));
  EXPECT_THAT(meta_data, EqualsProto(expected_meta_data));
  for (const auto& path :
       {missing_shard_metadata_path, corrupted_shard_metadata_path}) {
    proto::ShardMetadata shard_metadata;
    ASSERT_OK(file::GetBinaryProto(path, &shard_metadata, file::Defaults()));
    EXPECT_GT(shard_metadata.num_examples(), 0) << path;
  }
  proto::SortedColumnMetadata sorted_metadata;
  ASSERT_OK(file::GetBinaryProto(creation.SortedColumnMetadataPath(fnlwgt),
                                 &sorted_metadata, file::Defaults()));
  EXPECT_THAT(sorted_metadata.metadata(),
              EqualsProto(expected_meta_data.columns(fnlwgt).numerical()));
  ASSERT_OK_AND_ASSIGN(tmp_exists, file::FileExists(tmp_directory));
  EXPECT_FALSE(tmp_exists);

  // The cache is readable.
  ASSERT_OK_AND_ASSIGN(const auto reader,
                       DatasetCacheReader::Create(creation.cache_path, {}));
  EXPECT_EQ(reader->num_examples(), 22792);
  ASSERT_OK_AND_ASSIGN(
      auto iter, reader->PresortedNumericalFeatureExampleIterator(fnlwgt));
  size_t num_examples = 0;
  while (true) {
    ASSERT_OK(iter->Next());
    if (iter->Values().empty()) {
      break;
    }
    num_examples += iter->Values().size();
  }
  ASSERT_OK(iter->Close());
  EXPECT_EQ(num_examples, 22792);
}

// Verifies that RenameOrDeleteIfExists keeps an existing destination file and
// deletes the source file.
TEST(ResumeDatasetCacheCreation, RenameOrDeleteIfExists) {
  const auto directory =
      file::JoinPath(test::TmpDirectory(), "resume_existing_job_result");
  ASSERT_OK(file::RecursivelyCreateDir(directory, file::Defaults()));
  const auto dst = file::JoinPath(directory, "result");
  const auto src = file::JoinPath(directory, "temp");

  ASSERT_OK(file::SetContent(src, "first"));
  ASSERT_OK(internal::RenameOrDeleteIfExists(src, dst));
  ASSERT_OK(file::SetContent(src, "second"));
  ASSERT_OK(internal::RenameOrDeleteIfExists(src, dst));

  ASSERT_OK_AND_ASSIGN(const bool src_exists, file::FileExists(src));
  EXPECT_FALSE(src_exists);
  ASSERT_OK_AND_ASSIGN(const std::string content, file::GetContent(dst));
  EXPECT_EQ(content, "first");
}

// Verifies that mismatched shard example counts fail instead of corrupting the
// sorted column or writing out of bounds.
TEST(ResumeDatasetCacheCreation, WrongNumberOfExamples) {
  for (const int delta : {-1, 1}) {
    SCOPED_TRACE(delta);
    const auto creation = PrepareAdultCacheCreation(absl::StrCat(
        "resume_wrong_num_examples_", delta < 0 ? "minus" : "plus"));
    ASSERT_OK(creation.Run());
    ASSERT_OK_AND_ASSIGN(const auto meta_data,
                         LoadCacheMetadata(creation.cache_path));

    const auto shard_metadata_path =
        ShardMetadataPath(creation.cache_path, /*shard_idx=*/1,
                          meta_data.num_shards_in_feature_cache());
    proto::ShardMetadata shard_metadata;
    ASSERT_OK(file::GetBinaryProto(shard_metadata_path, &shard_metadata,
                                   file::Defaults()));
    shard_metadata.set_num_examples(shard_metadata.num_examples() + delta);
    ASSERT_OK(file::SetBinaryProto(shard_metadata_path, shard_metadata,
                                   file::Defaults()));
    // Sort the "age" column again.
    ASSERT_OK(file::RecursivelyDelete(creation.SortedColumnMetadataPath(0),
                                      file::Defaults()));
    ASSERT_OK(file::RecursivelyDelete(creation.DonePath(), file::Defaults()));

    EXPECT_THAT(creation.Run(), test::StatusIs(absl::StatusCode::kInternal,
                                               "expected examples"));
  }
}

class TestCreateDatasetCacheFromPartialDatasetCache : public ::testing::Test {
 public:
  void SetUp() override {
    const auto partial_dataset_cache = CreatePartialCache();

    // Create the dataspec from the partial dataspec.
    dataset::CreateDataSpec(
        absl::StrCat("partial_dataset_cache:", partial_dataset_cache), false,
        {}, &data_spec_);

    // Convert the partial cache into a (final) cache.

    // Multi-threads distribution.
    distribute::proto::Config distribute_config;
    distribute_config.set_implementation_key("MULTI_THREAD");

    proto::CreateDatasetCacheConfig config;

    cache_path_ = file::JoinPath(test::TmpDirectory(),
                                 "cache_from_partial_dataset_cache");
    EXPECT_OK(CreateDatasetCacheFromPartialDatasetCache(
        data_spec_, partial_dataset_cache, cache_path_, config,
        distribute_config, /*delete_source_file=*/true));

    // Try to generate the cache again. Will be instantaneous as the cache is
    // already there.
    EXPECT_OK(CreateDatasetCacheFromPartialDatasetCache(
        data_spec_, partial_dataset_cache, cache_path_, config,
        distribute_config, /*delete_source_file=*/true));

    meta_data_ = LoadCacheMetadata(cache_path_).value();
  }

  void WriteFloatValues(absl::string_view path,
                        absl::Span<const float> values) {
    FloatColumnWriter writer;
    CHECK_OK(writer.Open(path));
    CHECK_OK(writer.WriteValues(values));
    CHECK_OK(writer.Close());
  }

  void WriteInt32Values(absl::string_view path,
                        absl::Span<const int32_t> values) {
    IntegerColumnWriter writer;
    CHECK_OK(writer.Open(path, std::numeric_limits<int32_t>::max()));
    CHECK_OK(writer.WriteValues(values));
    CHECK_OK(writer.Close());
  }

  std::string CreatePartialCache() {
    // Create a partial cache.
    const auto partial_dataset_cache =
        file::JoinPath(test::TmpDirectory(), "partial_dataset_cache");

    CreatePartialCacheFeature0(partial_dataset_cache);
    CreatePartialCacheFeature1(partial_dataset_cache);
    CreatePartialCacheFeature2(partial_dataset_cache);

    proto::PartialDatasetMetadata meta_data;
    meta_data.add_column_names("f0");
    meta_data.add_column_names("f1");
    meta_data.add_column_names("f2");
    meta_data.set_num_shards(2);
    CHECK_OK(file::SetBinaryProto(
        file::JoinPath(partial_dataset_cache, kFilenamePartialMetaData),
        meta_data, file::Defaults()));

    return partial_dataset_cache;
  }

  void CreatePartialCacheFeature0(absl::string_view partial_dataset_cache) {
    const int feature_idx = 0;

    CHECK_OK(file::RecursivelyCreateDir(
        PartialRawColumnFileDirectory(partial_dataset_cache, feature_idx),
        file::Defaults()));

    {
      WriteFloatValues(PartialRawColumnFilePath(partial_dataset_cache,
                                                feature_idx, /*shard_idx=*/0),
                       {1, 5, 2, 4, 3});

      proto::PartialColumnShardMetadata feature_shard_meta_data;
      feature_shard_meta_data.set_num_examples(5);
      feature_shard_meta_data.set_num_missing_examples(0);
      feature_shard_meta_data.mutable_numerical()->set_mean(
          (1. + 5. + 2. + 4. + 3.) / 5);

      CHECK_OK(file::SetBinaryProto(
          absl::StrCat(PartialRawColumnFilePath(partial_dataset_cache,
                                                feature_idx, /*shard_idx=*/0),
                       kFilenameMetaDataPostfix),
          feature_shard_meta_data, file::Defaults()));
    }

    {
      WriteFloatValues(PartialRawColumnFilePath(partial_dataset_cache,
                                                feature_idx, /*shard_idx=*/1),
                       {1, 2, 3, std::numeric_limits<float>::quiet_NaN(),
                        std::numeric_limits<float>::quiet_NaN()});

      proto::PartialColumnShardMetadata feature_shard_meta_data;
      feature_shard_meta_data.set_num_examples(5);
      feature_shard_meta_data.set_num_missing_examples(2);
      feature_shard_meta_data.mutable_numerical()->set_mean((1. + 2. + 3.) / 3);

      CHECK_OK(file::SetBinaryProto(
          absl::StrCat(PartialRawColumnFilePath(partial_dataset_cache,
                                                feature_idx, /*shard_idx=*/1),
                       kFilenameMetaDataPostfix),
          feature_shard_meta_data, file::Defaults()));
    }
  }

  void CreatePartialCacheFeature1(absl::string_view partial_dataset_cache) {
    const int feature_idx = 1;

    CHECK_OK(file::RecursivelyCreateDir(
        PartialRawColumnFileDirectory(partial_dataset_cache, feature_idx),
        file::Defaults()));

    {
      WriteInt32Values(
          PartialRawColumnFilePath(partial_dataset_cache, feature_idx,
                                   /*shard_idx=*/0),
          {1, 5, 2, 4, 3});

      proto::PartialColumnShardMetadata feature_shard_meta_data;
      feature_shard_meta_data.set_num_examples(5);
      feature_shard_meta_data.set_num_missing_examples(0);
      feature_shard_meta_data.mutable_categorical()
          ->set_number_of_unique_values(6);

      CHECK_OK(file::SetBinaryProto(
          absl::StrCat(PartialRawColumnFilePath(partial_dataset_cache,
                                                feature_idx, /*shard_idx=*/0),
                       kFilenameMetaDataPostfix),
          feature_shard_meta_data, file::Defaults()));
    }

    {
      WriteInt32Values(
          PartialRawColumnFilePath(partial_dataset_cache, feature_idx,
                                   /*shard_idx=*/1),
          {1, 2, 3, -1, -1});

      proto::PartialColumnShardMetadata feature_shard_meta_data;
      feature_shard_meta_data.set_num_examples(5);
      feature_shard_meta_data.set_num_missing_examples(2);
      feature_shard_meta_data.mutable_categorical()
          ->set_number_of_unique_values(4);

      CHECK_OK(file::SetBinaryProto(
          absl::StrCat(PartialRawColumnFilePath(partial_dataset_cache,
                                                feature_idx, /*shard_idx=*/1),
                       kFilenameMetaDataPostfix),
          feature_shard_meta_data, file::Defaults()));
    }
  }

  void CreatePartialCacheFeature2(absl::string_view partial_dataset_cache) {
    const int feature_idx = 2;

    CHECK_OK(file::RecursivelyCreateDir(
        PartialRawColumnFileDirectory(partial_dataset_cache, feature_idx),
        file::Defaults()));

    {
      WriteInt32Values(
          PartialRawColumnFilePath(partial_dataset_cache, feature_idx,
                                   /*shard_idx=*/0),
          {0, 1, 2, 3, 1});

      proto::PartialColumnShardMetadata feature_shard_meta_data;
      feature_shard_meta_data.set_num_examples(5);
      feature_shard_meta_data.set_num_missing_examples(0);
      auto& items =
          *feature_shard_meta_data.mutable_categorical()->mutable_items();

      {
        auto& item = items["a"];
        item.set_index(0);
        item.set_count(1);  // "a" will be pruned because too infrequent.
      }

      {
        auto& item = items["b"];
        item.set_index(1);
        item.set_count(20);
      }

      {
        auto& item = items["c"];
        item.set_index(2);
        item.set_count(30);
      }

      {
        auto& item = items["d"];
        item.set_index(3);
        item.set_count(40);
      }

      CHECK_OK(file::SetBinaryProto(
          absl::StrCat(PartialRawColumnFilePath(partial_dataset_cache,
                                                feature_idx, /*shard_idx=*/0),
                       kFilenameMetaDataPostfix),
          feature_shard_meta_data, file::Defaults()));
    }

    {
      WriteInt32Values(
          PartialRawColumnFilePath(partial_dataset_cache, feature_idx,
                                   /*shard_idx=*/1),
          {0, 1, 0, -1, -1});

      proto::PartialColumnShardMetadata feature_shard_meta_data;
      feature_shard_meta_data.set_num_examples(5);
      feature_shard_meta_data.set_num_missing_examples(2);

      auto& items =
          *feature_shard_meta_data.mutable_categorical()->mutable_items();

      {
        auto& item = items["c"];
        item.set_index(0);
        item.set_count(50);
      }

      {
        auto& item = items["d"];
        item.set_index(1);
        item.set_count(60);
      }

      CHECK_OK(file::SetBinaryProto(
          absl::StrCat(PartialRawColumnFilePath(partial_dataset_cache,
                                                feature_idx, /*shard_idx=*/1),
                       kFilenameMetaDataPostfix),
          feature_shard_meta_data, file::Defaults()));
    }
  }

  dataset::proto::DataSpecification data_spec_;
  std::string cache_path_;
  proto::CacheMetadata meta_data_;
  dataset::VerticalDataset dataset_;
};

TEST_F(TestCreateDatasetCacheFromPartialDatasetCache, Base) {
  proto::DatasetCacheReaderOptions options;
  auto reader = DatasetCacheReader::Create(cache_path_, options).value();
  EXPECT_EQ(reader->num_examples(), 10);

  const dataset::proto::DataSpecification expected_dataspec = PARSE_TEST_PROTO(
      R"pb(
        columns {
          type: NUMERICAL
          name: "f0"
          numerical {
            mean: 2.625
            min_value: 0
            max_value: 0
            standard_deviation: 0
          }
          count_nas: 2
        }
        columns {
          type: CATEGORICAL
          name: "f1"
          categorical {
            number_of_unique_values: 6
            is_already_integerized: true
          }
          count_nas: 2
        }
        columns {
          type: CATEGORICAL
          name: "f2"
          categorical {
            most_frequent_value: 1
            number_of_unique_values: 4
            is_already_integerized: false
            items {
              key: "<OOD>"
              value { index: 0 count: 1 }
            }
            items {
              key: "d"
              value { index: 1 count: 100 }
            }
            items {
              key: "c"
              value { index: 2 count: 80 }
            }
            items {
              key: "b"
              value { index: 3 count: 20 }
            }
          }
          count_nas: 2
        }
        created_num_rows: 10
      )pb");
  EXPECT_THAT(data_spec_, EqualsProto(expected_dataspec));

  const proto::CacheMetadata expected_meta_data = PARSE_TEST_PROTO(
      R"pb(
        num_examples: 10
        num_shards_in_feature_cache: 2
        num_shards_in_index_cache: 1
        delta_bit_idx: 4
        columns {
          available: true
          numerical {
            replacement_missing_value: 2.625  # mean(c(1,2,3,4,5,1,2,3))
            num_unique_values: 5
            discretized: true
            discretized_replacement_missing_value: 2
            num_discretized_shards: 1
            num_discretized_values: 6
          }
        }
        columns {
          available: true
          categorical { num_values: 6 replacement_missing_value: 0 }
        }
        columns {
          available: true
          categorical { num_values: 4 replacement_missing_value: 1 }
        }
      )pb");
  EXPECT_THAT(reader->meta_data(), EqualsProto(expected_meta_data));

  {
    auto iter =
        reader->InOrderDiscretizedNumericalFeatureValueIterator(0).value();
    CHECK_OK(iter->Next());
    // Discretized version of: 1, 5, 2, 4, 3, 1, 2, 3, 2.625, 2.625
    EXPECT_THAT(iter->Values(), ElementsAre(0, 5, 1, 4, 3, 0, 1, 3, 2, 2));
    CHECK_OK(iter->Next());
    EXPECT_TRUE(iter->Values().empty());
    CHECK_OK(iter->Close());
  }

  {
    auto iter = reader->InOrderCategoricalFeatureValueIterator(1).value();
    CHECK_OK(iter->Next());
    EXPECT_THAT(iter->Values(), ElementsAre(1, 5, 2, 4, 3, 1, 2, 3, 0, 0));
    CHECK_OK(iter->Next());
    EXPECT_TRUE(iter->Values().empty());
    CHECK_OK(iter->Close());
  }

  {
    auto iter = reader->InOrderCategoricalFeatureValueIterator(2).value();
    CHECK_OK(iter->Next());
    EXPECT_THAT(iter->Values(), ElementsAre(0, 3, 2, 1, 3, 2, 1, 2, 1, 1));
    CHECK_OK(iter->Next());
    EXPECT_TRUE(iter->Values().empty());
    CHECK_OK(iter->Close());
  }
}

}  // namespace
}  // namespace dataset_cache
}  // namespace distributed_decision_tree
}  // namespace model
}  // namespace yggdrasil_decision_forests

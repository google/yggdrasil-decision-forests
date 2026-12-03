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

#include "yggdrasil_decision_forests/dataset/data_spec.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <iterator>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "yggdrasil_decision_forests/dataset/data_spec.pb.h"
#include "yggdrasil_decision_forests/dataset/data_spec_inference.h"
#include "yggdrasil_decision_forests/dataset/example.pb.h"
#include "yggdrasil_decision_forests/dataset/types.h"
#include "yggdrasil_decision_forests/utils/filesystem.h"
#include "yggdrasil_decision_forests/utils/logging.h"
#include "yggdrasil_decision_forests/utils/test.h"

namespace yggdrasil_decision_forests {
namespace dataset {
namespace {

using test::EqualsProto;
using test::StatusIs;
using testing::ElementsAre;

std::string DatasetDir() {
  return file::JoinPath(
      test::DataRootDirectory(),
      "yggdrasil_decision_forests/test_data/dataset");
}

TEST(DataSpecUtil, PrintHumanReadable) {
  const std::string ds_typed_path =
      absl::StrCat("csv:", file::JoinPath(DatasetDir(), "adult.csv"));
  dataset::proto::DataSpecification data_spec;
  dataset::proto::DataSpecificationGuide guide;
  dataset::CreateDataSpec(ds_typed_path, false, guide, &data_spec);
  std::string readable_representation = PrintHumanReadable(data_spec, true);
  std::cout << readable_representation;
  // The ground truth has been validated using R:
  // > summary(read.csv("adult.csv"))
  std::string expected_result = R"(Number of records: 32561
Number of columns: 15

Number of columns by type:
	CATEGORICAL: 9 (60%)
	NUMERICAL: 6 (40%)

Columns:

CATEGORICAL: 9 (60%)
	3: "education" CATEGORICAL has-dict vocab-size:17 zero-ood-items most-frequent:"HS-grad" 10501 (32.2502%)
	14: "income" CATEGORICAL has-dict vocab-size:3 zero-ood-items most-frequent:"<=50K" 24720 (75.919%)
	5: "marital_status" CATEGORICAL has-dict vocab-size:8 zero-ood-items most-frequent:"Married-civ-spouse" 14976 (45.9937%)
	13: "native_country" CATEGORICAL num-nas:583 (1.79049%) has-dict vocab-size:41 num-oods:1 (0.00312715%) most-frequent:"United-States" 29170 (91.219%)
	6: "occupation" CATEGORICAL num-nas:1843 (5.66015%) has-dict vocab-size:15 zero-ood-items most-frequent:"Prof-specialty" 4140 (13.4774%)
	8: "race" CATEGORICAL has-dict vocab-size:6 zero-ood-items most-frequent:"White" 27816 (85.4274%)
	7: "relationship" CATEGORICAL has-dict vocab-size:7 zero-ood-items most-frequent:"Husband" 13193 (40.5178%)
	9: "sex" CATEGORICAL has-dict vocab-size:3 zero-ood-items most-frequent:"Male" 21790 (66.9205%)
	1: "workclass" CATEGORICAL num-nas:1836 (5.63865%) has-dict vocab-size:9 zero-ood-items most-frequent:"Private" 22696 (73.8682%)

NUMERICAL: 6 (40%)
	0: "age" NUMERICAL mean:38.5816 min:17 max:90 sd:13.6402
	10: "capital_gain" NUMERICAL mean:1077.65 min:0 max:99999 sd:7385.18
	11: "capital_loss" NUMERICAL mean:87.3038 min:0 max:4356 sd:402.954
	4: "education_num" NUMERICAL mean:10.0807 min:1 max:16 sd:2.57268
	2: "fnlwgt" NUMERICAL mean:189778 min:12285 max:1.4847e+06 sd:105548
	12: "hours_per_week" NUMERICAL mean:40.4375 min:1 max:99 sd:12.3472

Terminology:
	nas: Number of non-available (i.e. missing) values.
	ood: Out of dictionary.
	manually-defined: Attribute whose type is manually defined by the user, i.e., the type was not automatically inferred.
	tokenized: The attribute value is obtained through tokenization.
	has-dict: The attribute is attached to a string dictionary e.g. a categorical attribute stored as a string.
	vocab-size: Number of unique values.
)";
  EXPECT_EQ(readable_representation, expected_result);
}

TEST(DataSpecUtil, PrintHumanReadableWithDType) {
  dataset::proto::DataSpecification data_spec = PARSE_TEST_PROTO(
      R"pb(
        columns { name: "f1" type: NUMERICAL dtype: DTYPE_UINT8 }
        columns { name: "f2" type: NUMERICAL dtype: DTYPE_INT64 }
      )pb");
  std::string readable_representation = PrintHumanReadable(data_spec, true);
  LOG(INFO) << readable_representation;
  std::string expected_result =
      R"(Number of records: 0
Number of columns: 2

Number of columns by type:
	NUMERICAL: 2 (100%)

Columns:

NUMERICAL: 2 (100%)
	0: "f1" NUMERICAL dtype:DTYPE_UINT8
	1: "f2" NUMERICAL dtype:DTYPE_INT64

Terminology:
	nas: Number of non-available (i.e. missing) values.
	ood: Out of dictionary.
	manually-defined: Attribute whose type is manually defined by the user, i.e., the type was not automatically inferred.
	tokenized: The attribute value is obtained through tokenization.
	has-dict: The attribute is attached to a string dictionary e.g. a categorical attribute stored as a string.
	vocab-size: Number of unique values.
)";
  EXPECT_EQ(readable_representation, expected_result);
}

// Loading two numerical columns of the adult dataset as DISCRETIZED_NUMERICAL.
TEST(Dataset, DiscretizeAdult) {
  const std::string ds_typed_path =
      absl::StrCat("csv:", file::JoinPath(DatasetDir(), "adult.csv"));
  dataset::proto::DataSpecification data_spec;
  dataset::proto::DataSpecificationGuide guide = PARSE_TEST_PROTO(
      R"pb(
        column_guides {
          type: DISCRETIZED_NUMERICAL
          column_name_pattern: "age"
          discretized_numerical { maximum_num_bins: 10 }
        }
        column_guides {
          type: DISCRETIZED_NUMERICAL
          column_name_pattern: "capital_gain"
        }
        ignore_columns_without_guides: true
      )pb");
  dataset::CreateDataSpec(ds_typed_path, false, guide, &data_spec);

  std::string readable_representation = PrintHumanReadable(data_spec, true);
  LOG(INFO) << readable_representation;
  std::string expected_result = R"(Number of records: 32561
Number of columns: 2

Number of columns by type:
	DISCRETIZED_NUMERICAL: 2 (100%)

Columns:

DISCRETIZED_NUMERICAL: 2 (100%)
	0: "age" DISCRETIZED_NUMERICAL manually-defined mean:38.5816 min:17 max:90 sd:13.6402 discretized bins:10 orig-bins:73
	1: "capital_gain" DISCRETIZED_NUMERICAL manually-defined mean:1077.65 min:0 max:99999 sd:7385.18 discretized bins:104 orig-bins:119

Terminology:
	nas: Number of non-available (i.e. missing) values.
	ood: Out of dictionary.
	manually-defined: Attribute whose type is manually defined by the user, i.e., the type was not automatically inferred.
	tokenized: The attribute value is obtained through tokenization.
	has-dict: The attribute is attached to a string dictionary e.g. a categorical attribute stored as a string.
	vocab-size: Number of unique values.
)";
  EXPECT_EQ(readable_representation, expected_result);
}

// Loading of the adult dataset with all the numerical columns interpreted as
// DISCRETIZED_NUMERICAL.
TEST(Dataset, AdultAllDiscretized) {
  const std::string ds_typed_path =
      absl::StrCat("csv:", file::JoinPath(DatasetDir(), "adult.csv"));
  dataset::proto::DataSpecification data_spec;
  dataset::proto::DataSpecificationGuide guide = PARSE_TEST_PROTO(
      R"pb(
        detect_numerical_as_discretized_numerical: true
      )pb");
  dataset::CreateDataSpec(ds_typed_path, false, guide, &data_spec);
  std::string readable_representation = PrintHumanReadable(data_spec, true);
  LOG(INFO) << readable_representation;
  std::string expected_result = R"(Number of records: 32561
Number of columns: 15

Number of columns by type:
	CATEGORICAL: 9 (60%)
	DISCRETIZED_NUMERICAL: 6 (40%)

Columns:

CATEGORICAL: 9 (60%)
	3: "education" CATEGORICAL has-dict vocab-size:17 zero-ood-items most-frequent:"HS-grad" 10501 (32.2502%)
	14: "income" CATEGORICAL has-dict vocab-size:3 zero-ood-items most-frequent:"<=50K" 24720 (75.919%)
	5: "marital_status" CATEGORICAL has-dict vocab-size:8 zero-ood-items most-frequent:"Married-civ-spouse" 14976 (45.9937%)
	13: "native_country" CATEGORICAL num-nas:583 (1.79049%) has-dict vocab-size:41 num-oods:1 (0.00312715%) most-frequent:"United-States" 29170 (91.219%)
	6: "occupation" CATEGORICAL num-nas:1843 (5.66015%) has-dict vocab-size:15 zero-ood-items most-frequent:"Prof-specialty" 4140 (13.4774%)
	8: "race" CATEGORICAL has-dict vocab-size:6 zero-ood-items most-frequent:"White" 27816 (85.4274%)
	7: "relationship" CATEGORICAL has-dict vocab-size:7 zero-ood-items most-frequent:"Husband" 13193 (40.5178%)
	9: "sex" CATEGORICAL has-dict vocab-size:3 zero-ood-items most-frequent:"Male" 21790 (66.9205%)
	1: "workclass" CATEGORICAL num-nas:1836 (5.63865%) has-dict vocab-size:9 zero-ood-items most-frequent:"Private" 22696 (73.8682%)

DISCRETIZED_NUMERICAL: 6 (40%)
	0: "age" DISCRETIZED_NUMERICAL mean:38.5816 min:17 max:90 sd:13.6402 discretized bins:74 orig-bins:73
	10: "capital_gain" DISCRETIZED_NUMERICAL mean:1077.65 min:0 max:99999 sd:7385.18 discretized bins:104 orig-bins:119
	11: "capital_loss" DISCRETIZED_NUMERICAL mean:87.3038 min:0 max:4356 sd:402.954 discretized bins:72 orig-bins:92
	4: "education_num" DISCRETIZED_NUMERICAL mean:10.0807 min:1 max:16 sd:2.57268 discretized bins:19 orig-bins:16
	2: "fnlwgt" DISCRETIZED_NUMERICAL mean:189778 min:12285 max:1.4847e+06 sd:105548 discretized bins:255 orig-bins:21648
	12: "hours_per_week" DISCRETIZED_NUMERICAL mean:40.4375 min:1 max:99 sd:12.3472 discretized bins:89 orig-bins:94

Terminology:
	nas: Number of non-available (i.e. missing) values.
	ood: Out of dictionary.
	manually-defined: Attribute whose type is manually defined by the user, i.e., the type was not automatically inferred.
	tokenized: The attribute value is obtained through tokenization.
	has-dict: The attribute is attached to a string dictionary e.g. a categorical attribute stored as a string.
	vocab-size: Number of unique values.
)";
  EXPECT_EQ(readable_representation, expected_result);
}

TEST(Dataset, CsvRowToExampleBoolean) {
  const proto::DataSpecification data_spec = PARSE_TEST_PROTO(
      R"pb(
        columns { type: BOOLEAN name: "b1" }
        columns { type: BOOLEAN name: "b2" }
        columns { type: BOOLEAN name: "b3" }
        columns { type: BOOLEAN name: "b4" }
        columns { type: BOOLEAN name: "b5" }
        columns { type: BOOLEAN name: "b6" }
        columns { type: BOOLEAN name: "b7" }
        columns { type: BOOLEAN name: "b8" }
      )pb");
  const std::vector<int> col_idx_to_field_idx = {0, 1, 2, 3, 4, 5, 6, 7};
  proto::Example example;

  // Check fast paths and regular parsing.
  CHECK_OK(CsvRowToExample(
      {"1", "0", "True", "False", "true", "false", "0.75", "0.25"}, data_spec,
      col_idx_to_field_idx, &example));

  EXPECT_EQ(example.attributes_size(), 8);
  EXPECT_TRUE(example.attributes(0).boolean());
  EXPECT_FALSE(example.attributes(1).boolean());
  EXPECT_TRUE(example.attributes(2).boolean());
  EXPECT_FALSE(example.attributes(3).boolean());
  EXPECT_TRUE(example.attributes(4).boolean());
  EXPECT_FALSE(example.attributes(5).boolean());
  EXPECT_TRUE(example.attributes(6).boolean());
  EXPECT_FALSE(example.attributes(7).boolean());

  // Empty boolean is treated as missing value (attribute remains unset).
  CHECK_OK(CsvRowToExample(
      {"", "0", "True", "False", "true", "false", "0.75", "0.25"}, data_spec,
      col_idx_to_field_idx, &example));
  EXPECT_EQ(example.attributes_size(), 8);
  EXPECT_FALSE(example.attributes(0).has_boolean());

  // Unrelated text should trigger an error.
  EXPECT_THAT(CsvRowToExample({"invalid_bool", "0", "True", "False", "true",
                               "false", "0.75", "0.25"},
                              data_spec, col_idx_to_field_idx, &example),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(CsvRowToExample({"truefalse", "0", "True", "False", "true",
                               "false", "0.75", "0.25"},
                              data_spec, col_idx_to_field_idx, &example),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(Dataset, ExampleToCsvRow) {
  const proto::DataSpecification data_spec = PARSE_TEST_PROTO(
      R"pb(
        columns { type: NUMERICAL name: "a" }
        columns { type: NUMERICAL_SET name: "b" }
        columns { type: NUMERICAL_LIST name: "c" }
        columns {
          type: CATEGORICAL
          name: "d"
          categorical { is_already_integerized: true }
        }
        columns {
          type: CATEGORICAL_SET
          name: "e"
          categorical { is_already_integerized: true }
        }
        columns {
          type: CATEGORICAL_LIST
          name: "f"
          categorical { is_already_integerized: true }
        }
        columns { type: BOOLEAN name: "g" }
        columns { type: STRING name: "h" }
        columns {
          type: DISCRETIZED_NUMERICAL
          name: "i"
          discretized_numerical { boundaries: 0 boundaries: 1 boundaries: 2 }
        }
      )pb");
  const proto::Example example = PARSE_TEST_PROTO(
      R"pb(
        attributes { numerical: 0.5 }
        attributes { numerical_set: { values: 0 values: 1 } }
        attributes { numerical_list: { values: 0 values: 1 } }
        attributes { categorical: 1 }
        attributes { categorical_set: { values: 0 values: 1 } }
        attributes { categorical_list: { values: 0 values: 1 } }
        attributes { boolean: 1 }
        attributes { text: "hello" }
        attributes { discretized_numerical: 2 }
      )pb");
  std::vector<std::string> csv_fields;
  CHECK_OK(ExampleToCsvRow(example, data_spec, &csv_fields));
  EXPECT_THAT(csv_fields, ElementsAre("0.5", "0 1", "0 1", "1", "0 1", "0 1",
                                      "1", "hello", "1.5"));
}

TEST(DataSpec, MatchColumnNameToColumnIdxList) {
  std::vector<std::string> column_name_regexs{"A", "[CD]"};
  proto::DataSpecification data_spec;
  data_spec.add_columns()->set_name("A");
  data_spec.add_columns()->set_name("B");
  data_spec.add_columns()->set_name("C");
  data_spec.add_columns()->set_name("D");
  std::vector<int32_t> column_idxs;
  GetMultipleColumnIdxFromName(column_name_regexs, data_spec, &column_idxs);
  EXPECT_THAT(column_idxs, ElementsAre(0, 2, 3));
}

TEST(DataSpec, GetSingleColumnIdxFromName) {
  proto::DataSpecification data_spec;
  data_spec.add_columns()->set_name("A");
  data_spec.add_columns()->set_name("B");
  data_spec.add_columns()->set_name("C");
  data_spec.add_columns()->set_name("D");
  int32_t column_idx;
  EXPECT_FALSE(GetSingleColumnIdxFromName("[CD]", data_spec, &column_idx).ok());
  EXPECT_FALSE(GetSingleColumnIdxFromName("E", data_spec, &column_idx).ok());
  EXPECT_OK(GetSingleColumnIdxFromName("B", data_spec, &column_idx));
  EXPECT_EQ(column_idx, 1);
}

TEST(Dataset, Tokenizer) {
  std::vector<std::string> tokens;

  CHECK_OK(Tokenize("", PARSE_TEST_PROTO(R"pb()pb"), &tokens));
  EXPECT_THAT(tokens, ElementsAre());

  CHECK_OK(Tokenize("Hello world",
                    PARSE_TEST_PROTO(R"pb(splitter: REGEX_MATCH)pb"), &tokens));
  EXPECT_THAT(tokens, ElementsAre("hello", "world"));

  CHECK_OK(Tokenize("12345Little Monsters zzz",
                    PARSE_TEST_PROTO(R"pb(splitter: REGEX_MATCH)pb"), &tokens));
  EXPECT_THAT(tokens, ElementsAre("12345little", "monsters", "zzz"));

  CHECK_OK(Tokenize("Hello;the,world ",
                    PARSE_TEST_PROTO(R"pb(splitter: SEPARATOR)pb"), &tokens));
  EXPECT_THAT(tokens, ElementsAre("hello", "the", "world"));

  CHECK_OK(Tokenize("Hello;the,world ",
                    PARSE_TEST_PROTO(R"pb(splitter: SEPARATOR
                                          grouping { bigrams: true })pb"),
                    &tokens));
  EXPECT_THAT(tokens,
              ElementsAre("hello", "the", "world", "hello_the", "the_world"));

  CHECK_OK(Tokenize("Hello world",
                    PARSE_TEST_PROTO(R"pb(splitter: CHARACTER
                                          grouping { unigrams: true })pb"),
                    &tokens));
  EXPECT_EQ(tokens, std::vector<std::string>({"h", "e", "l", "l", "o", " ", "w",
                                              "o", "r", "l", "d"}));

  CHECK_OK(Tokenize("Hello world",
                    PARSE_TEST_PROTO(
                        R"pb(
                          splitter: CHARACTER
                          grouping { unigrams: false bigrams: true }
                        )pb"),
                    &tokens));
  EXPECT_THAT(tokens, ElementsAre("he", "el", "ll", "lo", "o ", " w", "wo",
                                  "or", "rl", "ld"));

  CHECK_OK(Tokenize("Hello world",
                    PARSE_TEST_PROTO(
                        R"pb(
                          splitter: CHARACTER
                          grouping { unigrams: false trigrams: true }
                        )pb"),
                    &tokens));
  EXPECT_THAT(tokens, ElementsAre("hel", "ell", "llo", "lo ", "o w", " wo",
                                  "wor", "orl", "rld"));

  CHECK_OK(
      Tokenize("Hello world",
               PARSE_TEST_PROTO(
                   R"pb(
                     splitter: CHARACTER
                     grouping { unigrams: false bigrams: true trigrams: true }
                   )pb"),
               &tokens));
  EXPECT_EQ(tokens, std::vector<std::string>({"he", "el", "ll", "lo", "o ",
                                              " w", "wo", "or", "rl", "ld",
                                              "hel", "ell", "llo", "lo ", "o w",
                                              " wo", "wor", "orl", "rld"}));

  CHECK_OK(Tokenize("Hello world;, test more words for splitting",
                    PARSE_TEST_PROTO(R"pb(splitter: NO_SPLITTING)pb"),
                    &tokens));
  EXPECT_THAT(tokens,
              ElementsAre("hello world;, test more words for splitting"));
}

TEST(DataSpecUtil, CategoricalIdxsToRepresentation) {
  const std::vector<int> elements{1, 2, 3};
  proto::Column col_spec = PARSE_TEST_PROTO(
      R"pb(
        type: CATEGORICAL
        categorical {
          most_frequent_value: 0
          number_of_unique_values: 4
          is_already_integerized: false
          items {
            key: "a"
            value { index: 0 count: 10 }
          }
          items {
            key: "b"
            value { index: 1 count: 9 }
          }
          items {
            key: "c"
            value { index: 2 count: 8 }
          }
          items {
            key: "d"
            value { index: 3 count: 7 }
          }
        }
      )pb");
  const auto representation =
      CategoricalIdxsToRepresentation(col_spec, elements, 2);
  CHECK_EQ(representation, "b, c, ...[1 left]");
}

TEST(DataSpecUtil, AddColumn) {
  proto::DataSpecification data_spec;
  AddColumn("a", proto::ColumnType::NUMERICAL, &data_spec);
  AddColumn("b", proto::ColumnType::CATEGORICAL, &data_spec);
  const proto::DataSpecification expected = PARSE_TEST_PROTO(
      R"pb(
        columns { type: NUMERICAL name: "a" }
        columns { type: CATEGORICAL name: "b" }
      )pb");
  EXPECT_THAT(data_spec, EqualsProto(expected));
}

TEST(DataSpecUtil, AddColumnTyped) {
  proto::DataSpecification data_spec;
  AddNumericalColumn("a", &data_spec);
  AddCategoricalColumn("b", {"X", "Y", "Z"}, &data_spec);
  AddBooleanColumn("c", &data_spec);
  AddCategoricalSetColumn("d", {"X", "Y", "Z"}, &data_spec);
  const proto::DataSpecification expected = PARSE_TEST_PROTO(
      R"pb(
        columns { type: NUMERICAL name: "a" }
        columns {
          type: CATEGORICAL
          name: "b"
          categorical {
            number_of_unique_values: 4
            items {
              key: "<OOD>"
              value { index: 0 }
            }
            items {
              key: "X"
              value { index: 1 }
            }
            items {
              key: "Y"
              value { index: 2 }
            }
            items {
              key: "Z"
              value { index: 3 }
            }
          }
        }
        columns { type: BOOLEAN name: "c" }
        columns {
          type: CATEGORICAL_SET
          name: "d"
          categorical {
            number_of_unique_values: 4
            items {
              key: "<OOD>"
              value { index: 0 }
            }
            items {
              key: "X"
              value { index: 1 }
            }
            items {
              key: "Y"
              value { index: 2 }
            }
            items {
              key: "Z"
              value { index: 3 }
            }
          }
        }
      )pb");
  EXPECT_THAT(data_spec, EqualsProto(expected));
}

// Conversion discretized numerical -> numerical.
TEST(DataSpec, DiscretizedNumericalToNumerical) {
  const float eps = 0.0001f;
  proto::Column col = PARSE_TEST_PROTO(
      R"pb(
        type: DISCRETIZED_NUMERICAL
        discretized_numerical { boundaries: 10 boundaries: 20 boundaries: 30 }
      )pb");

  EXPECT_TRUE(std::isnan(
      DiscretizedNumericalToNumerical(col, kDiscretizedNumericalMissingValue)
          .value()));
  EXPECT_NEAR(DiscretizedNumericalToNumerical(col, 0).value(), 9.f, eps);
  EXPECT_NEAR(DiscretizedNumericalToNumerical(col, 1).value(), 15.f, eps);
  EXPECT_NEAR(DiscretizedNumericalToNumerical(col, 2).value(), 25.f, eps);
  EXPECT_NEAR(DiscretizedNumericalToNumerical(col, 3).value(), 31.f, eps);
}

// The numerical value of a bin falls in the bin, even if there is no float
// number in between the boundaries of the bin.
TEST(DataSpec, DiscretizedNumericalToNumericalAdjacentBoundaries) {
  const float a = 1.f;
  const float b = std::nextafter(a, 2.f);
  proto::Column col;
  col.set_type(proto::ColumnType::DISCRETIZED_NUMERICAL);
  col.mutable_discretized_numerical()->add_boundaries(a);
  col.mutable_discretized_numerical()->add_boundaries(b);

  const float value = DiscretizedNumericalToNumerical(col, 1).value();
  EXPECT_EQ(value, a);
  EXPECT_EQ(NumericalToDiscretizedNumerical(col, value), 1);
}

// The numerical value of a bin with large boundaries of opposite signs is
// finite and falls in the bin.
TEST(DataSpec, DiscretizedNumericalToNumericalLargeBoundaries) {
  using Limits = std::numeric_limits<float>;
  proto::Column col;
  col.set_type(proto::ColumnType::DISCRETIZED_NUMERICAL);
  col.mutable_discretized_numerical()->add_boundaries(Limits::lowest());
  col.mutable_discretized_numerical()->add_boundaries(Limits::max());

  const float value = DiscretizedNumericalToNumerical(col, 1).value();
  EXPECT_EQ(value, 0.f);
  EXPECT_EQ(NumericalToDiscretizedNumerical(col, value), 1);
}

// Conversion numerical -> discretized numerical.
TEST(DataSpec, NumericalToDiscretizedNumerical) {
  proto::Column col = PARSE_TEST_PROTO(
      R"pb(
        type: DISCRETIZED_NUMERICAL
        discretized_numerical { boundaries: 10 boundaries: 20 boundaries: 30 }
      )pb");

  EXPECT_EQ(NumericalToDiscretizedNumerical(col, -2.f), 0);
  EXPECT_EQ(NumericalToDiscretizedNumerical(col, -1.f), 0);

  EXPECT_EQ(NumericalToDiscretizedNumerical(col, 9.f), 0);
  EXPECT_EQ(NumericalToDiscretizedNumerical(col, 10.f), 1);
  EXPECT_EQ(NumericalToDiscretizedNumerical(col, 11.f), 1);

  EXPECT_EQ(NumericalToDiscretizedNumerical(col, 19.f), 1);
  EXPECT_EQ(NumericalToDiscretizedNumerical(col, 20.f), 2);
  EXPECT_EQ(NumericalToDiscretizedNumerical(col, 21.f), 2);

  EXPECT_EQ(NumericalToDiscretizedNumerical(col, 29.f), 2);
  EXPECT_EQ(NumericalToDiscretizedNumerical(col, 30.f), 3);
  EXPECT_EQ(NumericalToDiscretizedNumerical(col, 31.f), 3);

  // Span overload matches, including empty boundaries and NaN.
  const std::vector<float> bounds = {10.f, 20.f, 30.f};
  EXPECT_EQ(NumericalToDiscretizedNumerical(bounds, 9.f), 0);
  EXPECT_EQ(NumericalToDiscretizedNumerical(bounds, 10.f), 1);
  EXPECT_EQ(NumericalToDiscretizedNumerical(bounds, 30.f), 3);
  EXPECT_EQ(NumericalToDiscretizedNumerical(
                bounds, std::numeric_limits<float>::quiet_NaN()),
            kDiscretizedNumericalMissingValue);
  const std::vector<float> empty_bounds;
  EXPECT_EQ(NumericalToDiscretizedNumerical(empty_bounds, 5.f), 0);
  EXPECT_EQ(NumericalToDiscretizedNumerical(
                empty_bounds, std::numeric_limits<float>::quiet_NaN()),
            kDiscretizedNumericalMissingValue);
}

TEST(DataSpec, NumericalToDiscretizedNumericalMatchesUpperBound) {
  const auto check_against_upper_bound = [](const std::vector<float>& bounds,
                                            float value) {
    const auto expected = static_cast<DiscretizedNumericalIndex>(std::distance(
        bounds.begin(), std::upper_bound(bounds.begin(), bounds.end(), value)));
    EXPECT_EQ(NumericalToDiscretizedNumerical(bounds, value), expected)
        << "size=" << bounds.size() << " value=" << value;
  };

  for (const size_t size :
       {size_t{0}, size_t{1}, size_t{2}, size_t{3}, size_t{4}, size_t{5},
        size_t{7}, size_t{8}, size_t{9}, size_t{15}, size_t{16}, size_t{17},
        size_t{254}, size_t{255}, size_t{256}}) {
    std::vector<float> bounds(size);
    for (size_t i = 0; i < size; ++i) {
      bounds[i] = static_cast<float>(i) * 2.f - 4.f;
    }
    check_against_upper_bound(bounds, -std::numeric_limits<float>::infinity());
    check_against_upper_bound(bounds, std::numeric_limits<float>::infinity());
    check_against_upper_bound(bounds, -0.f);
    check_against_upper_bound(bounds, 0.f);
    check_against_upper_bound(bounds, -10.f);
    for (const float b : bounds) {
      check_against_upper_bound(bounds, b - 0.5f);
      check_against_upper_bound(bounds, b);
      check_against_upper_bound(bounds, b + 0.5f);
    }
    EXPECT_EQ(NumericalToDiscretizedNumerical(
                  bounds, std::numeric_limits<float>::quiet_NaN()),
              kDiscretizedNumericalMissingValue);
  }

  // Duplicate boundaries.
  const std::vector<float> dup_bounds = {1.f, 1.f, 2.f, 2.f, 2.f, 3.f};
  for (const float v : {0.5f, 1.f, 1.5f, 2.f, 2.5f, 3.f, 3.5f}) {
    check_against_upper_bound(dup_bounds, v);
  }
}

TEST(Dataset, GenDiscretizedBoundaries) {
  std::vector<std::pair<float, SignedExampleIdx>> interval_1_5;
  for (int i = 1; i <= 5; i++) {
    interval_1_5.emplace_back(i, 1);
  }

  std::vector<std::pair<float, SignedExampleIdx>> interval_1_100;
  for (int i = 1; i <= 100; i++) {
    interval_1_100.emplace_back(i, 1);
  }

  EXPECT_THAT(GenDiscretizedBoundaries(interval_1_5,
                                       /*maximum_num_bins=*/4,
                                       /*min_obs_in_bins=*/1, {})
                  .value(),
              ElementsAre(1.5, 2.5, 3.5));

  EXPECT_THAT(GenDiscretizedBoundaries(interval_1_5,
                                       /*maximum_num_bins=*/4,
                                       /*min_obs_in_bins=*/1, {})
                  .value(),
              ElementsAre(1.5, 2.5, 3.5));

  EXPECT_THAT(GenDiscretizedBoundaries(interval_1_100,
                                       /*maximum_num_bins=*/4,
                                       /*min_obs_in_bins=*/1, {})
                  .value(),
              ElementsAre(25.5, 50.5, 75.5));

  EXPECT_THAT(GenDiscretizedBoundaries(interval_1_5,
                                       /*maximum_num_bins=*/10,
                                       /*min_obs_in_bins=*/1, {})
                  .value(),
              ElementsAre(1.5, 2.5, 3.5, 4.5));

  EXPECT_THAT(
      GenDiscretizedBoundaries(interval_1_100,
                               /*maximum_num_bins=*/10, /*min_obs_in_bins=*/1,
                               {})
          .value(),
      ElementsAre(10.5, 20.5, 30.5, 40.5, 50.5, 60.5, 70.5, 80.5, 90.5));

  EXPECT_THAT(GenDiscretizedBoundaries(interval_1_5,
                                       /*maximum_num_bins=*/1000,
                                       /*min_obs_in_bins=*/3, {})
                  .value(),
              ElementsAre(3.5));

  EXPECT_THAT(GenDiscretizedBoundaries(interval_1_100,
                                       /*maximum_num_bins=*/1000,
                                       /*min_obs_in_bins=*/15, {})
                  .value(),
              ElementsAre(15.5, 30.5, 45.5, 60.5, 75.5, 90.5));
}

TEST(Dataset, GenDiscretizedBoundariesCornerCases) {
  std::vector<std::pair<float, SignedExampleIdx>> interval_1_5;
  for (int i = 1; i <= 5; i++) {
    interval_1_5.emplace_back(i, 1);
  }

  EXPECT_THAT(GenDiscretizedBoundaries({},
                                       /*maximum_num_bins=*/10,
                                       /*min_obs_in_bins=*/1, {})
                  .value(),
              ElementsAre());

  EXPECT_THAT(GenDiscretizedBoundaries(interval_1_5,
                                       /*maximum_num_bins=*/1,
                                       /*min_obs_in_bins=*/1, {})
                  .value(),
              ElementsAre());

  EXPECT_THAT(GenDiscretizedBoundaries(interval_1_5,
                                       /*maximum_num_bins=*/1,
                                       /*min_obs_in_bins=*/1, {2.f})
                  .value(),
              ElementsAre(std::nextafter(2.f, 1.f), std::nextafter(2.f, 3.f)));

  EXPECT_THAT(GenDiscretizedBoundaries(interval_1_5,
                                       /*maximum_num_bins=*/0,
                                       /*min_obs_in_bins=*/1, {})
                  .status(),
              StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_THAT(GenDiscretizedBoundaries(interval_1_5,
                                       /*maximum_num_bins=*/-1,
                                       /*min_obs_in_bins=*/1, {})
                  .status(),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(Dataset, GenDiscretizedBoundariesSmallMaximumNumBins) {
  using Limits = std::numeric_limits<float>;
  std::vector<std::pair<float, SignedExampleIdx>> candidates;
  for (int i = -100000; i < 100000; i++) {
    candidates.emplace_back(i, 1);
  }

  for (const int maximum_num_bins : {1, 2, 3, 4}) {
    SCOPED_TRACE(maximum_num_bins);
    // Both special values are in the range of the candidates.
    EXPECT_THAT(GenDiscretizedBoundaries(candidates, maximum_num_bins,
                                         /*min_obs_in_bins=*/3, {0.f, -0.5f})
                    .value(),
                ElementsAre(std::nextafter(-0.5f, 0.f), 0.f, Limits::min()));
  }
}

TEST(Dataset, GenDiscretizedBoundariesWithSpecialValues) {
  using Limits = std::numeric_limits<float>;
  std::vector<std::pair<float, SignedExampleIdx>> interval_1_5;
  for (int i = 1; i <= 5; i++) {
    interval_1_5.emplace_back(i, 1);
  }

  std::vector<std::pair<float, SignedExampleIdx>> interval_1_100;
  for (int i = 1; i <= 100; i++) {
    interval_1_100.emplace_back(i, 1);
  }

  EXPECT_THAT(GenDiscretizedBoundaries(interval_1_5,
                                       /*maximum_num_bins=*/4 + 1,
                                       /*min_obs_in_bins=*/1, {0.f})
                  .value(),
              ElementsAre(Limits::min(), 1.5, 2.5, 3.5));

  EXPECT_THAT(GenDiscretizedBoundaries(interval_1_5,
                                       /*maximum_num_bins=*/4 + 2,
                                       /*min_obs_in_bins=*/1, {2.f})
                  .value(),
              ElementsAre(1.5, std::nextafter(2.f, 1.f),
                          std::nextafter(2.f, 3.f), 2.5, 3.5));

  EXPECT_THAT(GenDiscretizedBoundaries(interval_1_5,
                                       /*maximum_num_bins=*/4 + 2,
                                       /*min_obs_in_bins=*/1, {2.5f})
                  .value(),
              ElementsAre(1.5, std::nextafter(2.5f, 2.f),
                          std::nextafter(2.5f, 3.f), 3.5));

  EXPECT_THAT(GenDiscretizedBoundaries(interval_1_5,
                                       /*maximum_num_bins=*/4 + 1,
                                       /*min_obs_in_bins=*/1, {5.f})
                  .value(),
              ElementsAre(1.5, 2.5, 3.5, std::nextafter(5.f, 4.f)));
}

TEST(Dataset, FlushSubnormalBoundary) {
  using Limits = std::numeric_limits<float>;
  EXPECT_EQ(FlushSubnormalBoundary(Limits::denorm_min()), Limits::min());
  EXPECT_EQ(FlushSubnormalBoundary(Limits::min() / 2.f), Limits::min());
  EXPECT_EQ(FlushSubnormalBoundary(-Limits::denorm_min()), 0.f);
  EXPECT_EQ(FlushSubnormalBoundary(-Limits::min() / 2.f), 0.f);

  // Non-subnormal values are not changed.
  EXPECT_EQ(FlushSubnormalBoundary(0.f), 0.f);
  EXPECT_EQ(FlushSubnormalBoundary(Limits::min()), Limits::min());
  EXPECT_EQ(FlushSubnormalBoundary(-Limits::min()), -Limits::min());
  EXPECT_EQ(FlushSubnormalBoundary(1.5f), 1.5f);
  EXPECT_EQ(FlushSubnormalBoundary(-1.5f), -1.5f);
  EXPECT_EQ(FlushSubnormalBoundary(Limits::max()), Limits::max());
  EXPECT_EQ(FlushSubnormalBoundary(Limits::lowest()), Limits::lowest());
}

// The bin of the special value 0 is [0, FLT_MIN[ instead of
// [-denorm_min, denorm_min[. Subnormal boundaries are not safe for inference
// (see "FlushSubnormalBoundary").
TEST(Dataset, GenDiscretizedBoundariesSpecialValueZeroIsNotSubnormal) {
  using Limits = std::numeric_limits<float>;
  const std::vector<std::pair<float, SignedExampleIdx>> candidates = {
      {-2.f, 1}, {-1.f, 1}, {0.f, 1}, {1.f, 1}, {2.f, 1}};
  const auto boundaries =
      GenDiscretizedBoundaries(candidates, /*maximum_num_bins=*/10,
                               /*min_obs_in_bins=*/1, {0.f})
          .value();
  EXPECT_THAT(boundaries,
              ElementsAre(-1.5f, -0.5f, 0.f, Limits::min(), 0.5f, 1.5f));

  proto::Column col;
  col.set_type(proto::ColumnType::DISCRETIZED_NUMERICAL);
  for (const float boundary : boundaries) {
    EXPECT_NE(std::fpclassify(boundary), FP_SUBNORMAL);
    col.mutable_discretized_numerical()->add_boundaries(boundary);
  }
  // 0 is alone in its bin.
  EXPECT_EQ(NumericalToDiscretizedNumerical(col, -0.25f), 2);
  EXPECT_EQ(NumericalToDiscretizedNumerical(col, -Limits::min()), 2);
  EXPECT_EQ(NumericalToDiscretizedNumerical(col, 0.f), 3);
  EXPECT_EQ(NumericalToDiscretizedNumerical(col, -0.f), 3);
  EXPECT_EQ(NumericalToDiscretizedNumerical(col, Limits::min()), 4);
  EXPECT_EQ(NumericalToDiscretizedNumerical(col, 0.25f), 4);

  // The representative value of the bin of 0 is exactly 0 (and not a subnormal
  // value), and it maps back to the same bin.
  const float zero_bin_value = DiscretizedNumericalToNumerical(col, 3).value();
  EXPECT_EQ(zero_bin_value, 0.f);
  EXPECT_EQ(NumericalToDiscretizedNumerical(col, zero_bin_value), 3);
}

// Boundaries that become identical once flushed are deduplicated.
TEST(Dataset, GenDiscretizedBoundariesSubnormalDeduplication) {
  using Limits = std::numeric_limits<float>;
  // The mid threshold of the first two candidates is a negative subnormal, and
  // is flushed to 0 (which is also the lower boundary of the bin of 0).
  const float tiny_negative = -Limits::min();
  const std::vector<std::pair<float, SignedExampleIdx>> candidates = {
      {tiny_negative, 1}, {Limits::denorm_min(), 1}, {1.f, 1}};
  EXPECT_THAT(GenDiscretizedBoundaries(candidates, /*maximum_num_bins=*/10,
                                       /*min_obs_in_bins=*/1, {0.f})
                  .value(),
              ElementsAre(0.f, Limits::min(), 0.5f));

  // The boundaries of the bin of a positive subnormal value are both flushed
  // to FLT_MIN.
  EXPECT_THAT(
      GenDiscretizedBoundaries({{-1.f, 1}, {1.f, 1}},
                               /*maximum_num_bins=*/10,
                               /*min_obs_in_bins=*/1, {Limits::min() / 2.f})
          .value(),
      ElementsAre(0.f, Limits::min()));
}

// Adding a special value whose bucket swallows every existing boundary must not
// dereference an empty boundaries vector.
TEST(Dataset, GenDiscretizedBoundariesSpecialValueErasesAllExistingBoundaries) {
  using Limits = std::numeric_limits<float>;
  // Initial boundary is MidThreshold(-1, 1) = 0, which AddBucket(0) erases.
  EXPECT_THAT(GenDiscretizedBoundaries({{-1.f, 3}, {1.f, 3}},
                                       /*maximum_num_bins=*/10,
                                       /*min_obs_in_bins=*/3, {0.f})
                  .value(),
              ElementsAre(0.f, Limits::min()));

  // Duplicate 0 special value erases both boundaries created by the first 0.
  EXPECT_THAT(GenDiscretizedBoundaries({{0.f, 3}}, /*maximum_num_bins=*/10,
                                       /*min_obs_in_bins=*/3, {0.f, 0.f})
                  .value(),
              ElementsAre(0.f, Limits::min()));

  // Subnormal special value denorm_min has bucket [0, FLT_MIN], which erases
  // both boundaries of 0.
  EXPECT_THAT(GenDiscretizedBoundaries({{Limits::denorm_min(), 1}},
                                       /*maximum_num_bins=*/10,
                                       /*min_obs_in_bins=*/3,
                                       {0.f, Limits::denorm_min()})
                  .value(),
              ElementsAre(0.f, Limits::min()));
}

// Boundaries are finite and separate consecutive candidates, even if there is
// no float number in between the candidates, or if the candidates are large.
TEST(Dataset, GenDiscretizedBoundariesFloatCornerCases) {
  using Limits = std::numeric_limits<float>;
  const float a = 1.f;
  const float a_next = std::nextafter(a, 2.f);

  const auto check =
      [](const std::vector<std::pair<float, SignedExampleIdx>>& candidates,
         const int maximum_num_bins) {
        SCOPED_TRACE(maximum_num_bins);
        const auto boundaries =
            GenDiscretizedBoundaries(candidates, maximum_num_bins,
                                     /*min_obs_in_bins=*/1,
                                     /*special_values=*/{})
                .value();
        ASSERT_FALSE(boundaries.empty());
        proto::Column col;
        col.set_type(proto::ColumnType::DISCRETIZED_NUMERICAL);
        for (const float boundary : boundaries) {
          EXPECT_TRUE(std::isfinite(boundary));
          col.mutable_discretized_numerical()->add_boundaries(boundary);
        }
        // The first two candidates are in different bins.
        EXPECT_EQ(NumericalToDiscretizedNumerical(col, candidates[0].first), 0);
        EXPECT_EQ(NumericalToDiscretizedNumerical(col, candidates[1].first), 1);
      };

  // Lossless discretization (i.e. more bins than candidates).
  check({{a, 1}, {a_next, 1}, {2.f, 1}}, /*maximum_num_bins=*/10);
  check({{2e38f, 1}, {2.5e38f, 1}, {Limits::max(), 1}},
        /*maximum_num_bins=*/10);
  check({{Limits::lowest(), 1}, {Limits::max(), 1}}, /*maximum_num_bins=*/10);

  // Lossy discretization (i.e. less bins than candidates).
  check({{a, 1}, {a_next, 1}, {2.f, 1}}, /*maximum_num_bins=*/2);
  check({{2e38f, 1}, {2.5e38f, 1}, {Limits::max(), 1}}, /*maximum_num_bins=*/2);
}

// The total count is smaller than "min_obs_in_bins", and the special values
// consume the bin budget. Only the special values get boundaries.
TEST(Dataset, GenDiscretizedBoundariesFewObservations) {
  using Limits = std::numeric_limits<float>;
  EXPECT_THAT(GenDiscretizedBoundaries({{-1.f, 1}, {1.f, 1}},
                                       /*maximum_num_bins=*/4,
                                       /*min_obs_in_bins=*/3, {0.f, 0.5f})
                  .value(),
              ElementsAre(0.f, Limits::min(), std::nextafter(0.5f, 0.f)));

  // Effective maximum_num_bins is clamped to sum_counts / min_obs_in_bins = 2
  // (at most 1 boundary).
  EXPECT_THAT(GenDiscretizedBoundaries(
                  {{1.f, 7}, {2.f, 20}, {3.f, 1}, {4.f, 1}, {5.f, 1}},
                  /*maximum_num_bins=*/4,
                  /*min_obs_in_bins=*/15, {})
                  .value(),
              ElementsAre(1.5f));

  // Zero total observations produces no boundaries.
  EXPECT_THAT(GenDiscretizedBoundaries({{1.f, 0}, {2.f, 0}, {3.f, 0}},
                                       /*maximum_num_bins=*/2,
                                       /*min_obs_in_bins=*/1, {})
                  .value(),
              ElementsAre());
}

TEST(Dataset, GenDiscretizedBoundariesInvalidInputs) {
  // Out-of-range int64_t maximum_num_bins must not truncate to a valid int.
  EXPECT_THAT(GenDiscretizedBoundaries({{1.f, 1}, {2.f, 1}},
                                       /*maximum_num_bins=*/(int64_t{1} << 32) +
                                           10,
                                       /*min_obs_in_bins=*/1, {})
                  .status(),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Negative candidate counts are rejected.
  EXPECT_THAT(GenDiscretizedBoundaries({{1.f, -1}, {2.f, 5}},
                                       /*maximum_num_bins=*/2,
                                       /*min_obs_in_bins=*/1, {})
                  .status(),
              StatusIs(absl::StatusCode::kInvalidArgument));

#if defined(YGGDRASIL_EXAMPLE_IDX_64_BITS)
  // Overflowing sum of candidate counts is rejected.
  EXPECT_THAT(
      GenDiscretizedBoundaries(
          {{1.f, std::numeric_limits<SignedExampleIdx>::max()}, {2.f, 1}},
          /*maximum_num_bins=*/2,
          /*min_obs_in_bins=*/1, {})
          .status(),
      StatusIs(absl::StatusCode::kInvalidArgument));
#endif
}

TEST(Dataset, GenDiscretizedBoundariesLargeCounts) {
#if defined(YGGDRASIL_EXAMPLE_IDX_64_BITS)
  const SignedExampleIdx large = SignedExampleIdx{1} << 40;
#else
  // Even in 32-bit mode, sum_counts exceeds int32_t max without overflowing.
  const SignedExampleIdx large = std::numeric_limits<int32_t>::max();
#endif
  EXPECT_THAT(GenDiscretizedBoundaries({{1.f, large}, {2.f, large}, {3.f, 1}},
                                       /*maximum_num_bins=*/2,
                                       /*min_obs_in_bins=*/1, {})
                  .value(),
              ElementsAre(1.5f));
}

TEST(Dataset, UniqueCountsFromSortedValues) {
  using Counts = std::vector<std::pair<float, SignedExampleIdx>>;
  {
    ASSERT_OK_AND_ASSIGN(const auto res,
                         UniqueCountsFromSortedValues(std::vector<float>{}));
    EXPECT_EQ(res, Counts{});
  }

  {
    ASSERT_OK_AND_ASSIGN(const auto res,
                         UniqueCountsFromSortedValues(std::vector<float>{1.f}));
    EXPECT_EQ(res, (Counts{{1.f, 1}}));
  }

  {
    ASSERT_OK_AND_ASSIGN(const auto res,
                         UniqueCountsFromSortedValues(
                             std::vector<float>{1.f, 1.f, 2.f, 5.f, 5.f}));
    EXPECT_EQ(res, (Counts{{1.f, 2}, {2.f, 1}, {5.f, 2}}));
  }

  {
    // With a projection.
    const std::vector<std::pair<float, int>> values_and_idxs = {
        {10.f, 0}, {11.f, 1}, {11.f, 2}, {12.f, 3}, {12.f, 4}, {13.f, 5}};
    ASSERT_OK_AND_ASSIGN(
        const auto res,
        UniqueCountsFromSortedValues(
            values_and_idxs,
            [](const std::pair<float, int>& item) { return item.first; }));
    EXPECT_EQ(res, (Counts{{10.f, 1}, {11.f, 2}, {12.f, 2}, {13.f, 1}}));
  }
}

TEST(Dataset, BuildColIdxToFeatureLabelIdx) {
  const proto::DataSpecification data_spec = PARSE_TEST_PROTO(
      R"pb(
        columns { type: NUMERICAL name: "a" }
        columns { type: NUMERICAL name: "b" }
      )pb");
  std::vector<int> map;
  EXPECT_THAT(BuildColIdxToFeatureLabelIdx(data_spec, {"a"}, {}, &map),
              StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_THAT(BuildColIdxToFeatureLabelIdx(data_spec, {"a"},
                                           std::vector<int>{0, 1}, &map),
              StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_OK(BuildColIdxToFeatureLabelIdx(data_spec, {"a"}, std::vector<int>{0},
                                         &map));

  EXPECT_THAT(map, ElementsAre(0, -1));
}

TEST(Dataset, UnstackedColumnNamesV2) {
  EXPECT_THAT(UnstackedColumnNamesV2("a", 3),
              ElementsAre("a.0_of_3", "a.1_of_3", "a.2_of_3"));

  const auto item_30 = UnstackedColumnNamesV2("a", 30);
  EXPECT_EQ(item_30.size(), 30);
  EXPECT_EQ(item_30[0], "a.00_of_30");
  EXPECT_EQ(item_30[1], "a.01_of_30");
  EXPECT_EQ(item_30[29], "a.29_of_30");

  const auto item_300 = UnstackedColumnNamesV2("a", 300);
  EXPECT_EQ(item_300.size(), 300);
  EXPECT_EQ(item_300[0], "a.000_of_300");
  EXPECT_EQ(item_300[1], "a.001_of_300");
  EXPECT_EQ(item_300[299], "a.299_of_300");

  EXPECT_THAT(UnstackedColumnNamesV2("a", 0), ElementsAre());
}

}  // namespace
}  // namespace dataset
}  // namespace yggdrasil_decision_forests

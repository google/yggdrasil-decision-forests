# Copyright 2022 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for the Gradient Boosted trees models."""

import os
from typing import Any, Dict, Tuple

from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
import numpy.testing as npt
import numpy.typing as nptt
import pandas as pd

from ydf.dataset import dataspec
from ydf.learner import custom_loss
from ydf.learner import custom_metric
from ydf.learner import specialized_learners
from ydf.learner import tuner as tuner_lib
from ydf.model import generic_model
from ydf.model import model_lib
from ydf.model.gradient_boosted_trees_model import gradient_boosted_trees_model
from ydf.model.tree import condition as condition_lib
from ydf.model.tree import node as node_lib
from ydf.model.tree import tree as tree_lib
from ydf.model.tree import value as value_lib
from ydf.utils import test_utils

RegressionValue = value_lib.RegressionValue
Leaf = node_lib.Leaf
NonLeaf = node_lib.NonLeaf
NumericalHigherThanCondition = condition_lib.NumericalHigherThanCondition
Tree = tree_lib.Tree


def load_model(
    name: str,
    directory: str = "model",
) -> gradient_boosted_trees_model.GradientBoostedTreesModel:
  path = os.path.join(test_utils.ydf_test_data_path(), directory, name)
  return model_lib.load_model(path)


def _evaluate_binary_threshold(
    labels: nptt.NDArray[np.int32],
    predictions: nptt.NDArray[np.float32],
    weights: nptt.NDArray[np.float32],
) -> np.float32:
  predicted_positive = predictions > 0.0
  actual_positive = labels == 2
  is_correct = predicted_positive == actual_positive
  if weights.size == 0:
    return np.float32(np.sum(is_correct) / len(is_correct)) + 1.0
  else:
    weighted_correct = np.sum(weights * is_correct)
    total_weight = np.sum(weights)
    return np.float32(weighted_correct / total_weight)


def _evaluate_constant_regression_metric(
    labels: nptt.NDArray[np.float32],
    predictions: nptt.NDArray[np.float32],
    weights: nptt.NDArray[np.float32],
) -> np.float32:
  del labels, predictions, weights
  return np.float32(42.0)


def _evaluate_prediction_variance(
    labels: nptt.NDArray[Any],
    predictions: nptt.NDArray[np.float32],
    weights: nptt.NDArray[np.float32],
) -> np.float32:
  del labels, weights
  return np.float32(np.var(predictions))


_CONSTANT_REGRESSION_METRIC = custom_metric.RegressionMetric(
    name="const_metric",
    evaluation_func=_evaluate_constant_regression_metric,
)


def _evaluate_binary_threshold_no_weight_check(
    labels: nptt.NDArray[np.int32],
    predictions: nptt.NDArray[np.float32],
    weights: nptt.NDArray[np.float32],
) -> np.float32:
  predicted_positive = predictions > 0.0
  actual_positive = labels == 2
  is_correct = predicted_positive == actual_positive
  weighted_correct = np.sum(weights * is_correct)
  total_weight = np.sum(weights)
  return np.float32(weighted_correct / total_weight)


def _evaluate_multi_class_accuracy(
    labels: nptt.NDArray[np.int32],
    predictions: nptt.NDArray[np.float32],
    weights: nptt.NDArray[np.float32],
) -> np.float32:
  predicted_classes = np.argmax(predictions, axis=1) + 1
  is_correct = predicted_classes == labels

  if weights.size == 0:
    return np.float32(np.mean(is_correct))
  else:
    weighted_correct = np.sum(weights * is_correct)
    total_weight = np.sum(weights)
    return np.float32(weighted_correct / total_weight)


def _evaluate_regression_rmse(
    labels: nptt.NDArray[np.float32],
    predictions: nptt.NDArray[np.float32],
    weights: nptt.NDArray[np.float32],
) -> np.float32:
  squared_errors = (predictions - labels) ** 2
  if weights.size == 0:
    return np.float32(np.sqrt(np.mean(squared_errors)))
  else:
    weighted_mse = np.sum(weights * squared_errors) / np.sum(weights)
    return np.float32(np.sqrt(weighted_mse))


def _evaluate_regression_mean_difference(
    labels: nptt.NDArray[np.float32],
    predictions: nptt.NDArray[np.float32],
    weights: nptt.NDArray[np.float32],
) -> np.float32:
  if weights.size == 0:
    return np.float32(np.mean(predictions - labels))
  else:
    return np.float32(
        np.sum(weights * (predictions - labels)) / np.sum(weights)
    )


class GradientBoostedTreesTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()

    # This model is a classification model for pure serving.
    self.adult_binary_class_gbdt = load_model("adult_binary_class_gbdt")

    # This model is a classification model with full training logs.
    self.gbt_adult_base_with_na = load_model(
        "gbt_adult_base_with_na", directory="golden"
    )

    self.iris_multi_class_gbdt = load_model("iris_multi_class_gbdt")
    self.synthetic_ranking_gbdt = load_model("synthetic_ranking_gbdt")
    self.abalone_regression_gbdt = load_model("abalone_regression_gbdt")

  def test_training_logs(self):
    training_logs = self.gbt_adult_base_with_na.training_logs()

    self.assertLen(training_logs, 100)
    for idx, log_entry in enumerate(training_logs):
      iteration = log_entry.iteration
      evaluation = log_entry.evaluation
      training_evaluation = log_entry.training_evaluation

      self.assertEqual(iteration, idx + 1)
      self.assertIsNotNone(training_evaluation)

      if idx == 0:
        self.assertAlmostEqual(evaluation.loss, 1.0824289)  # pyrefly: ignore[no-matching-overload]
        self.assertAlmostEqual(training_evaluation.loss, 1.062329, places=6)  # pyrefly: ignore[no-matching-overload]
      elif idx == 49:
        self.assertAlmostEqual(evaluation.loss, 0.677054)  # pyrefly: ignore[no-matching-overload]
        self.assertAlmostEqual(evaluation.accuracy, 0.8434505)  # pyrefly: ignore[no-matching-overload]
        self.assertAlmostEqual(training_evaluation.loss, 0.57730037)  # pyrefly: ignore[no-matching-overload]
      elif idx == 99:
        self.assertAlmostEqual(evaluation.loss, 0.6498283)  # pyrefly: ignore[no-matching-overload]
        self.assertAlmostEqual(training_evaluation.loss, 0.5057407)  # pyrefly: ignore[no-matching-overload]
        self.assertAlmostEqual(training_evaluation.accuracy, 0.89436144)  # pyrefly: ignore[no-matching-overload]

  def test_training_logs_with_newly_trained_model(self):
    dataset = {
        "x": np.array([0, 0, 1, 1] * 20),
        "y": np.array([0, 0, 1, 1] * 20),
    }
    model = specialized_learners.GradientBoostedTreesLearner(
        label="y",
        num_trees=5,
        validation_ratio=0.5,
    ).train(dataset)

    training_logs = model.training_logs()
    self.assertLen(training_logs, 5)

    for log in training_logs:
      # Check validation evaluation
      self.assertIsNotNone(log.evaluation)
      self.assertTrue(hasattr(log.evaluation, "loss"))
      self.assertIsInstance(log.evaluation.loss, float)

      # Check training evaluation
      self.assertIsNotNone(log.training_evaluation)
      self.assertTrue(hasattr(log.training_evaluation, "loss"))

  def test_empty_training_logs(self):
    # This model has no training logs.
    training_logs = self.adult_binary_class_gbdt.training_logs()

    self.assertEmpty(training_logs)

  def test_input_feature_names(self):
    self.assertEqual(
        self.adult_binary_class_gbdt.input_feature_names(),
        [
            "age",
            "workclass",
            "fnlwgt",
            "education",
            "education_num",
            "marital_status",
            "occupation",
            "relationship",
            "race",
            "sex",
            "capital_gain",
            "capital_loss",
            "hours_per_week",
            "native_country",
        ],
    )

  def test_input_features(self):
    InputFeature = generic_model.InputFeature
    NUMERICAL = dataspec.Semantic.NUMERICAL
    CATEGORICAL = dataspec.Semantic.CATEGORICAL
    self.assertEqual(
        self.adult_binary_class_gbdt.input_features(),
        [
            InputFeature("age", NUMERICAL, 0),
            InputFeature("workclass", CATEGORICAL, 1),
            InputFeature("fnlwgt", NUMERICAL, 2),
            InputFeature("education", CATEGORICAL, 3),
            InputFeature("education_num", CATEGORICAL, 4),
            InputFeature("marital_status", CATEGORICAL, 5),
            InputFeature("occupation", CATEGORICAL, 6),
            InputFeature("relationship", CATEGORICAL, 7),
            InputFeature("race", CATEGORICAL, 8),
            InputFeature("sex", CATEGORICAL, 9),
            InputFeature("capital_gain", NUMERICAL, 10),
            InputFeature("capital_loss", NUMERICAL, 11),
            InputFeature("hours_per_week", NUMERICAL, 12),
            InputFeature("native_country", CATEGORICAL, 13),
        ],
    )

  def test_task(self):
    self.assertEqual(
        self.adult_binary_class_gbdt.task(), generic_model.Task.CLASSIFICATION
    )

  def test_label_classes(self):
    self.assertEqual(
        self.adult_binary_class_gbdt.label_classes(), ["<=50K", ">50K"]
    )

  def test_label(self):
    self.assertEqual(self.adult_binary_class_gbdt.label(), "income")

  def test_validation_loss(self):
    validation_loss = self.adult_binary_class_gbdt.validation_loss()
    self.assertAlmostEqual(validation_loss, 0.573842942, places=6)  # pyrefly: ignore[no-matching-overload]

  def test_validation_loss_if_no_validation_dataset(self):
    dataset = {"x": np.array([0, 0, 1, 1]), "y": np.array([0, 0, 0, 1])}
    model = specialized_learners.GradientBoostedTreesLearner(
        label="y", validation_ratio=0.0, num_trees=2
    ).train(dataset)
    validation_loss = model.validation_loss()
    self.assertIsNone(validation_loss)

  def test_initial_predictions(self):
    initial_predictions = self.adult_binary_class_gbdt.initial_predictions()
    np.testing.assert_allclose(initial_predictions, [-1.1630996])  # pyrefly: ignore[no-matching-overload]

  @parameterized.parameters(
      "adult_binary_class_gbdt",
      "iris_multi_class_gbdt",
      "abalone_regression_gbdt",
  )
  def test_set_initial_predictions(self, model_name):
    model = load_model(model_name)
    initial_predictions = model.initial_predictions()
    model.set_initial_predictions(initial_predictions * 2.0)  # pyrefly: ignore[unsupported-operation]
    np.testing.assert_allclose(  # pyrefly: ignore[no-matching-overload]
        initial_predictions * 2, model.initial_predictions()  # pyrefly: ignore[unsupported-operation]
    )

  def test_validation_evaluation_empty(self):
    dataset = {
        "x1": np.array([0, 0, 0, 1, 1, 1]),
        "y": np.array([0, 0, 0, 0, 1, 1]),
    }
    model = specialized_learners.GradientBoostedTreesLearner(
        label="y",
        num_trees=1,
        max_depth=4,
        min_examples=1,
        validation_ratio=0.0,
    ).train(dataset)
    self.assertIsInstance(
        model, gradient_boosted_trees_model.GradientBoostedTreesModel
    )
    validation_evaluation = model.validation_evaluation()
    self.assertIsNone(validation_evaluation)

  def test_validation_evaluation_no_training_logs(self):
    validation_evaluation = self.adult_binary_class_gbdt.validation_evaluation()
    self.assertIsNotNone(validation_evaluation)
    self.assertIsNone(validation_evaluation.accuracy)
    self.assertAlmostEqual(validation_evaluation.loss, 0.57384294)  # pyrefly: ignore[no-matching-overload]

  def test_validation_evaluation_with_content(self):
    validation_evaluation = self.gbt_adult_base_with_na.validation_evaluation()
    self.assertIsNotNone(validation_evaluation)
    self.assertAlmostEqual(validation_evaluation.accuracy, 0.8498403)  # pyrefly: ignore[no-matching-overload]

  def test_variable_importances_stored_in_model(self):
    model_path = os.path.join(
        test_utils.ydf_test_data_path(),
        "model",
        "synthetic_ranking_gbdt_numerical",
    )
    model = model_lib.load_model(model_path)
    variable_importances = model.variable_importances()
    self.assertEqual(
        variable_importances,
        {
            "NUM_NODES": [
                (355.0, "num_2"),
                (326.0, "num_0"),
                (248.0, "num_1"),
                (193.0, "num_3"),
            ],
            "INV_MEAN_MIN_DEPTH": [
                (0.54955206094026765, "num_0"),
                (0.43300866801748344, "num_2"),
                (0.21987296105251422, "num_1"),
                (0.20886402442940008, "num_3"),
            ],
            "SUM_SCORE": [
                (331.52462868355724, "num_0"),
                (297.70595154801595, "num_2"),
                (103.86176226850876, "num_1"),
                (52.43193327602421, "num_3"),
            ],
            "NUM_AS_ROOT": [
                (35.0, "num_0"),
                (12.0, "num_2"),
                (1.0, "num_3"),
            ],
        },
    )

  def test_variable_importances_not_stored_in_model(self):
    model_path = os.path.join(
        test_utils.ydf_test_data_path(),
        "model",
        "synthetic_ranking_gbdt",
    )
    model = model_lib.load_model(model_path)
    variable_importances = model.variable_importances()
    self.assertEqual(
        variable_importances,
        {
            "INV_MEAN_MIN_DEPTH": [
                (0.823529411764706, "cat_str_0"),
                (0.3409269442262373, "num_0"),
                (0.3385335413416537, "num_2"),
                (0.2407099278979479, "cat_str_1"),
                (0.16596558317399618, "num_1"),
                (0.15816326530612246, "cat_int_0"),
                (0.15645277577505406, "num_3"),
                (0.1550553769203287, "cat_int_1"),
            ],
            "NUM_AS_ROOT": [
                (11.0, "cat_str_0"),
                (2.0, "num_0"),
                (1.0, "num_2"),
            ],
            "NUM_NODES": [
                (128.0, "cat_str_1"),
                (101.0, "cat_str_0"),
                (65.0, "num_0"),
                (64.0, "num_2"),
                (26.0, "num_1"),
                (15.0, "cat_int_0"),
                (11.0, "cat_int_1"),
                (10.0, "num_3"),
            ],
            "SUM_SCORE": [
                (357.5797439698363, "cat_str_0"),
                (290.9118405326153, "num_0"),
                (225.41135752020637, "cat_str_1"),
                (183.18018738733372, "num_2"),
                (37.17157095257426, "num_1"),
                (19.275285203708336, "cat_int_0"),
                (10.371429289167281, "cat_int_1"),
                (8.130908778170124, "num_3"),
            ],
        },
    )

  def test_activation(self):
    self.assertEqual(
        self.adult_binary_class_gbdt.activation(),
        custom_loss.Activation.SIGMOID,
    )
    self.assertEqual(
        self.iris_multi_class_gbdt.activation(),
        custom_loss.Activation.SOFTMAX,
    )
    self.assertEqual(
        self.synthetic_ranking_gbdt.activation(),
        custom_loss.Activation.IDENTITY,
    )
    self.assertEqual(
        self.abalone_regression_gbdt.activation(),
        custom_loss.Activation.IDENTITY,
    )

  def test_activation_poisson(self):
    dataset = {
        "x": np.arange(200, dtype=np.float32),
        "y": (np.arange(200) % 7).astype(np.float32),
    }
    model = specialized_learners.GradientBoostedTreesLearner(
        label="y",
        task=generic_model.Task.REGRESSION,
        loss="POISSON",
        num_trees=10,
    ).train(dataset)
    assert isinstance(
        model, gradient_boosted_trees_model.GradientBoostedTreesModel
    )
    self.assertEqual(model.activation(), custom_loss.Activation.EXP)

  def test_num_trees_per_iterations(self):
    self.assertEqual(self.adult_binary_class_gbdt.num_trees_per_iteration(), 1)

  def test_early_stopping_triggered_is_none_when_field_is_not_available(self):
    self.assertIsNone(self.adult_binary_class_gbdt.early_stopping_triggered())
    self.assertIs(self.adult_binary_class_gbdt.early_stopping_triggered(), None)

  def test_early_stopping_triggered_is_false_after_training(self):
    dataset = {"x": np.array([0, 0, 1, 1]), "y": np.array([0, 0, 0, 1])}
    model = specialized_learners.GradientBoostedTreesLearner(
        label="y", validation_ratio=0.5, num_trees=2
    ).train(dataset)
    self.assertIsInstance(
        model, gradient_boosted_trees_model.GradientBoostedTreesModel
    )
    self.assertIsNotNone(model.early_stopping_triggered())
    self.assertFalse(model.early_stopping_triggered())

  def test_early_stopping_triggered_is_true_after_training_triggers_it(
      self,
  ):
    # This configuration triggers early stopping.
    dataset = {"x": np.array([0, 0, 1, 1]), "y": np.array([0, 0, 1, 1])}
    model = specialized_learners.GradientBoostedTreesLearner(
        label="y",
        validation_ratio=0.5,
        num_trees=5,
        early_stopping_num_trees_look_ahead=1,
        early_stopping_initial_iteration=1,
    ).train(dataset)
    self.assertIsInstance(
        model, gradient_boosted_trees_model.GradientBoostedTreesModel
    )
    self.assertIsNotNone(model.early_stopping_triggered())
    self.assertTrue(model.early_stopping_triggered())

  def test_custom_metrics_binary_classification_is_set_successfully(self):
    custom_accuracy = custom_metric.BinaryClassificationMetric(
        name="threshold_accuracy",
        evaluation_func=_evaluate_binary_threshold,
    )
    df = pd.DataFrame({
        "x": np.array([0, 0, 1, 1] * 25),
        "y": np.array([2, 1, 1, 2] * 25),
    })

    learner = specialized_learners.GradientBoostedTreesLearner(
        label="y",
        num_trees=1,
        max_depth=4,
        min_examples=1,
        custom_metrics=[custom_accuracy],
    )

    model = learner.train(df)
    self.assertIn(
        "threshold_accuracy", model.validation_evaluation().custom_metrics
    )
    self.assertIn(
        "threshold_accuracy",
        model.training_logs()[0].training_evaluation.custom_metrics,
    )

  def test_multiple_custom_metrics_binary_classification_are_set_successfully(
      self,
  ):
    custom_accuracy = custom_metric.BinaryClassificationMetric(
        name="threshold_accuracy",
        evaluation_func=_evaluate_binary_threshold,
    )
    custom_accuracy_2 = custom_metric.BinaryClassificationMetric(
        name="threshold_accuracy_2",
        evaluation_func=_evaluate_binary_threshold,
    )
    df = pd.DataFrame({
        "x": np.array([0, 0, 1, 1] * 25),
        "y": np.array([2, 1, 1, 2] * 25),
    })

    learner = specialized_learners.GradientBoostedTreesLearner(
        label="y",
        num_trees=1,
        max_depth=4,
        min_examples=1,
        custom_metrics=[custom_accuracy, custom_accuracy_2],
    )

    model = learner.train(df)
    self.assertIn(
        "threshold_accuracy", model.validation_evaluation().custom_metrics
    )
    self.assertIn(
        "threshold_accuracy_2", model.validation_evaluation().custom_metrics
    )
    self.assertIn(
        "threshold_accuracy",
        model.training_logs()[0].training_evaluation.custom_metrics,
    )
    self.assertIn(
        "threshold_accuracy_2",
        model.training_logs()[0].training_evaluation.custom_metrics,
    )

  def test_custom_metrics_binary_classification_errors_on_no_weights(self):
    """Tests that the custom metric raises an error and does not segfault.

    This happens because the metric expects a weight argument. But that argument
    is set to an empty array when YDF trains without weights.
    """
    custom_accuracy = custom_metric.BinaryClassificationMetric(
        name="threshold_accuracy",
        evaluation_func=_evaluate_binary_threshold_no_weight_check,
    )
    df = pd.DataFrame({
        "x": np.array([0, 0, 1, 1] * 25),
        "y": np.array([2, 1, 1, 2] * 25),
    })

    learner = specialized_learners.GradientBoostedTreesLearner(
        label="y",
        num_trees=1,
        max_depth=4,
        min_examples=1,
        custom_metrics=[custom_accuracy],
    )

    with self.assertRaisesRegex(
        RuntimeError,
        "UNKNOWN: Python function 'evaluation_func' raised: ValueError: "
        r"operands could not be broadcast together with shapes \(0,\) \(94,\)",
    ):
      learner.train(df)

  def test_custom_metrics_binary_classification_no_validation_data_is_set_successfully(
      self,
  ):
    custom_accuracy = custom_metric.BinaryClassificationMetric(
        name="threshold_accuracy",
        evaluation_func=_evaluate_binary_threshold,
    )
    df = pd.DataFrame({
        "x": np.array([0, 0, 1, 1] * 25),
        "y": np.array([2, 1, 1, 2] * 25),
    })

    learner = specialized_learners.GradientBoostedTreesLearner(
        label="y",
        num_trees=1,
        max_depth=4,
        min_examples=1,
        validation_ratio=0.0,
        custom_metrics=[custom_accuracy],
    )

    model = learner.train(df)
    self.assertIsNone(model.validation_evaluation())
    self.assertIn(
        "threshold_accuracy",
        model.training_logs()[0].training_evaluation.custom_metrics,
    )

  def test_custom_metrics_multi_classification_is_set_successfully(self):
    custom_accuracy = custom_metric.MultiClassificationMetric(
        name="threshold_accuracy",
        evaluation_func=_evaluate_multi_class_accuracy,
    )
    df = pd.DataFrame({
        "x": np.array([0, 0, 1, 1] * 25),
        "y": np.array([2, 1, 1, 3] * 25),
    })

    learner = specialized_learners.GradientBoostedTreesLearner(
        label="y",
        num_trees=1,
        max_depth=4,
        min_examples=1,
        custom_metrics=[custom_accuracy],
    )

    model = learner.train(df)
    self.assertIn(
        "threshold_accuracy", model.validation_evaluation().custom_metrics
    )
    self.assertIn(
        "threshold_accuracy",
        model.training_logs()[0].training_evaluation.custom_metrics,
    )

  def test_custom_metrics_regression_is_set_successfully(self):
    custom_rmse = custom_metric.RegressionMetric(
        name="rmse-2",
        evaluation_func=_evaluate_regression_rmse,
    )
    df = pd.DataFrame({
        "x": np.array([0, 0, 1, 1] * 25),
        "y": np.array([0.5, 1.5, 2.5, 3.5] * 25),
    })

    learner = specialized_learners.GradientBoostedTreesLearner(
        label="y",
        num_trees=1,
        max_depth=4,
        min_examples=1,
        task=generic_model.Task.REGRESSION,
        custom_metrics=[custom_rmse],
    )

    model = learner.train(df)
    self.assertIn("rmse-2", model.validation_evaluation().custom_metrics)
    self.assertIn(
        "rmse-2",
        model.training_logs()[0].training_evaluation.custom_metrics,
    )

  def test_custom_metrics_regression_non_symmetric(self):
    custom_diff = custom_metric.RegressionMetric(
        name="mean_diff",
        evaluation_func=_evaluate_regression_mean_difference,
    )
    # Train data: labels mean = 2.0
    train_df = pd.DataFrame({
        "x": np.array([0, 0, 1, 1] * 25),
        "y": np.array([0.5, 1.5, 2.5, 3.5] * 25),
    })
    # Valid data: labels mean = 10.0
    valid_df = pd.DataFrame({
        "x": np.array([0, 0, 1, 1] * 25),
        "y": np.array([8.5, 9.5, 10.5, 11.5] * 25),
    })

    learner = specialized_learners.GradientBoostedTreesLearner(
        label="y",
        num_trees=1,
        max_depth=1,
        min_examples=1,
        task=generic_model.Task.REGRESSION,
        custom_metrics=[custom_diff],
        validation_ratio=0.0,
    )

    model = learner.train(train_df, valid=valid_df)
    val_metrics = model.validation_evaluation().custom_metrics
    self.assertIn("mean_diff", val_metrics)
    val_diff = val_metrics["mean_diff"]
    self.assertLess(val_diff, 0.0, f"Expected negative diff, got {val_diff}")
    self.assertAlmostEqual(val_diff, -8.0, delta=1.0)

  @parameterized.named_parameters(
      (
          "regression_minimize",
          custom_metric.RegressionMetric,
          generic_model.Task.REGRESSION,
          [0.0, 0.0, 10.0, 10.0],
          False,
          2,
          True,
      ),
      (
          "regression_maximize",
          custom_metric.RegressionMetric,
          generic_model.Task.REGRESSION,
          [0.0, 0.0, 10.0, 10.0],
          True,
          10,
          False,
      ),
      (
          "binary_minimize",
          custom_metric.BinaryClassificationMetric,
          generic_model.Task.CLASSIFICATION,
          [0, 0, 1, 1],
          False,
          2,
          True,
      ),
      (
          "binary_maximize",
          custom_metric.BinaryClassificationMetric,
          generic_model.Task.CLASSIFICATION,
          [0, 0, 1, 1],
          True,
          10,
          False,
      ),
      (
          "multiclass_minimize",
          custom_metric.MultiClassificationMetric,
          generic_model.Task.CLASSIFICATION,
          [0, 1, 2, 2],
          False,
          6,
          True,
      ),
      (
          "multiclass_maximize",
          custom_metric.MultiClassificationMetric,
          generic_model.Task.CLASSIFICATION,
          [0, 1, 2, 2],
          True,
          30,
          False,
      ),
  )
  def test_early_stopping_custom_metric_respects_direction(
      self,
      metric_cls,
      task,
      base_labels,
      higher_is_better,
      expected_trees,
      expected_triggered,
  ):
    variance_metric = metric_cls(
        name="pred_var",
        evaluation_func=_evaluate_prediction_variance,
        higher_is_better=higher_is_better,
    )
    df = pd.DataFrame({
        "x": np.array([0.0, 1.0, 2.0, 2.0] * 25),
        "y": np.array(base_labels * 25),
    })

    model = specialized_learners.GradientBoostedTreesLearner(
        label="y",
        task=task,
        num_trees=10,
        min_examples=1,
        validation_ratio=0.2,
        early_stopping="LOSS_INCREASE",
        early_stopping_initial_iteration=1,
        early_stopping_num_trees_look_ahead=2,
        custom_metrics=[variance_metric],
        early_stopping_custom_metric="pred_var",
    ).train(df)

    self.assertEqual(model.num_trees(), expected_trees)
    self.assertEqual(model.early_stopping_triggered(), expected_triggered)

  def test_early_stopping_custom_metric_truncates_constant_metric(self):
    variance_metric = custom_metric.RegressionMetric(
        name="pred_var",
        evaluation_func=_evaluate_prediction_variance,
        higher_is_better=True,
    )
    df = pd.DataFrame({
        "x": np.array([0.0, 0.0, 1.0, 1.0] * 25),
        "y": np.array([0.5, 1.5, 2.5, 3.5] * 25),
    })

    model = specialized_learners.GradientBoostedTreesLearner(
        label="y",
        task=generic_model.Task.REGRESSION,
        num_trees=12,
        min_examples=1,
        validation_ratio=0.2,
        early_stopping_initial_iteration=3,
        early_stopping_num_trees_look_ahead=2,
        custom_metrics=[variance_metric, _CONSTANT_REGRESSION_METRIC],
        early_stopping_custom_metric="const_metric",
    ).train(df)

    self.assertEqual(model.num_trees(), 4)
    self.assertTrue(model.early_stopping_triggered())

  @parameterized.named_parameters(
      (
          "unknown_metric",
          {"early_stopping_custom_metric": "missing"},
          "does not match any registered custom metric",
      ),
      (
          "empty_metric",
          {"early_stopping_custom_metric": ""},
          "does not match any registered custom metric",
      ),
      (
          "duplicate_metric",
          {
              "custom_metrics": [
                  _CONSTANT_REGRESSION_METRIC,
                  _CONSTANT_REGRESSION_METRIC,
              ],
              "early_stopping_custom_metric": "const_metric",
          },
          'Multiple custom metrics registered with name "const_metric"',
      ),
      (
          "without_custom_metrics",
          {
              "custom_metrics": None,
              "early_stopping_custom_metric": "const_metric",
          },
          "does not match any registered custom metric",
      ),
      (
          "with_tuner",
          {
              "early_stopping_custom_metric": "const_metric",
              "tuner": tuner_lib.RandomSearchTuner(num_trials=2),
          },
          "Custom metrics are not supported for hyperparameter tuning.",
      ),
  )
  def test_early_stopping_custom_metric_invalid_config_raises_error(
      self, extra_kwargs, expected_error
  ):
    df = pd.DataFrame({
        "x": np.array([0.0, 0.0, 1.0, 1.0] * 25),
        "y": np.array([0.5, 1.5, 2.5, 3.5] * 25),
    })
    kwargs = {
        "label": "y",
        "task": generic_model.Task.REGRESSION,
        "num_trees": 5,
        "custom_metrics": [_CONSTANT_REGRESSION_METRIC],
    }
    kwargs.update(extra_kwargs)

    learner = specialized_learners.GradientBoostedTreesLearner(**kwargs)
    with self.assertRaisesRegex(ValueError, expected_error):
      learner.train(df)

  def test_set_output_logits_classification(self):
    dataset = pd.read_csv(
        os.path.join(
            test_utils.ydf_test_data_path(), "dataset", "adult_test.csv"
        ),
        nrows=10,
    )
    model = self.adult_binary_class_gbdt
    # Predictions are probabilities if output_logits=False
    model.set_output_logits(False)
    self.assertFalse(model.output_logits())
    proba_predictions = model.predict(dataset)
    self.assertEqual(proba_predictions.shape, (10,))
    npt.assert_array_less(proba_predictions, 1.001)
    npt.assert_array_less(-0.001, proba_predictions)

    # If output_logits=True, predictions are logits
    model.set_output_logits(True)
    self.assertTrue(model.output_logits())
    logit_predictions = model.predict(dataset)
    self.assertEqual(logit_predictions.shape, (10,))

    # Check relation between logits and probabilities
    def sigmoid(x):
      return 1.0 / (1.0 + np.exp(-x))

    npt.assert_allclose(
        sigmoid(logit_predictions), proba_predictions, rtol=1e-5
    )

    # Setting output_logits back to False gives probabilities
    model.set_output_logits(False)
    self.assertFalse(model.output_logits())
    proba_predictions_2 = model.predict(dataset)
    npt.assert_allclose(proba_predictions_2, proba_predictions, rtol=1e-5)

  def test_set_output_logits_poisson_regression(self):
    dataset = {
        "x": np.arange(200, dtype=np.float32),
        "y": (np.arange(200) % 7).astype(np.float32),
    }
    model = specialized_learners.GradientBoostedTreesLearner(
        label="y",
        task=generic_model.Task.REGRESSION,
        loss="POISSON",
        num_trees=10,
    ).train(dataset)
    assert isinstance(
        model, gradient_boosted_trees_model.GradientBoostedTreesModel
    )
    self.assertFalse(model.output_logits())
    rate_predictions = model.predict(dataset)
    npt.assert_array_less(0.0, rate_predictions)

    model.set_output_logits(True)
    self.assertTrue(model.output_logits())
    log_rate_predictions = model.predict(dataset)
    npt.assert_allclose(
        np.exp(log_rate_predictions), rate_predictions, rtol=1e-5
    )

    model.set_output_logits(False)
    self.assertFalse(model.output_logits())
    npt.assert_allclose(model.predict(dataset), rate_predictions, rtol=1e-5)

  def test_output_logits_poisson_without_link_function(self):
    dataset = {
        "x": np.arange(200, dtype=np.float32),
        "y": (np.arange(200) % 7).astype(np.float32),
    }
    model = specialized_learners.GradientBoostedTreesLearner(
        label="y",
        task=generic_model.Task.REGRESSION,
        loss="POISSON",
        apply_link_function=False,
        num_trees=10,
    ).train(dataset)
    assert isinstance(
        model, gradient_boosted_trees_model.GradientBoostedTreesModel
    )
    self.assertTrue(model.output_logits())

  def test_set_output_logits_regression_raises_error(self):
    model = self.abalone_regression_gbdt
    with self.assertRaisesRegex(
        ValueError, "output_logits is only supported for classification tasks"
    ):
      model.output_logits()
    with self.assertRaisesRegex(
        ValueError, "output_logits is only supported for classification tasks"
    ):
      model.set_output_logits(True)

  def test_set_output_logits_ranking_raises_error(self):
    model = self.synthetic_ranking_gbdt
    with self.assertRaisesRegex(
        ValueError, "output_logits is only supported for classification tasks"
    ):
      model.output_logits()
    with self.assertRaisesRegex(
        ValueError, "output_logits is only supported for classification tasks"
    ):
      model.set_output_logits(True)

  def test_predict_distance(self):
    dataset = pd.read_csv(
        os.path.join(
            test_utils.ydf_test_data_path(), "dataset", "adult_test.csv"
        ),
        nrows=500,
    )

    distances = self.adult_binary_class_gbdt.distance(dataset)
    logging.info("distances:\n%s", distances)
    self.assertEqual(distances.shape, (dataset.shape[0], dataset.shape[0]))

    # Find in "dataset2", the example most similar to "dataset1[0]".
    most_similar_example_idx = np.argmin(distances[0, :])
    logging.info("most_similar_example_idx: %s", most_similar_example_idx)
    logging.info("Seed example:\n%s", dataset.iloc[0])
    logging.info(
        "Most similar example:\n%s", dataset.iloc[most_similar_example_idx]
    )

    # High likelihood that the labels are the same (true in this example).
    self.assertEqual(
        dataset.iloc[most_similar_example_idx]["income"],
        dataset.iloc[0]["income"],
    )

  def test_model_inspector_get_valid_tree(self):
    self.assertEqual(self.adult_binary_class_gbdt.num_trees(), 68)
    self.assertLen(
        self.adult_binary_class_gbdt.get_all_trees(),
        self.adult_binary_class_gbdt.num_trees(),
    )

    tree = self.adult_binary_class_gbdt.get_tree(1)
    self.assertFalse(tree.root.is_leaf)
    # Validated with: external/ydf_cc/yggdrasil_decision_forests/cli:show_model
    self.assertIsNotNone(tree.root)
    assert isinstance(tree.root, node_lib.NonLeaf)
    self.assertEqual(
        tree.root.condition,
        condition_lib.CategoricalIsInCondition(
            missing=False,
            score=3275.003662109375,
            attribute=5,
            mask=[2, 3, 4, 5, 6, 7],
        ),
    )
    self.assertEqual(
        tree.root.value,
        value_lib.RegressionValue(
            value=-0.0006140652694739401, num_examples=0.0
        ),
    )

  def test_model_inspector_get_wrong_tree(self):
    with self.assertRaisesRegex(ValueError, "Invalid tree index"):
      _ = self.adult_binary_class_gbdt.get_tree(-1)
    with self.assertRaisesRegex(ValueError, "Invalid tree index"):
      _ = self.adult_binary_class_gbdt.get_tree(
          self.adult_binary_class_gbdt.num_trees()
      )

  def test_model_inspector_print_tree(self):
    tree = self.adult_binary_class_gbdt.get_tree(1)
    test_utils.golden_check_string(
        self,
        tree.pretty(self.adult_binary_class_gbdt.data_spec()),
        os.path.join(test_utils.pydf_test_data_path(), "adult_gbt_tree_0.txt"),
    )


class EditModelTest(absltest.TestCase):

  def create_model_and_dataset(
      self,
  ) -> Tuple[
      gradient_boosted_trees_model.GradientBoostedTreesModel,
      Dict[str, np.ndarray],
  ]:
    dataset = {
        "x1": np.array([0, 0, 0, 1, 1, 1]),
        "x2": np.array([1, 1, 0, 0, 1, 1]),
        "y": np.array([0, 0, 0, 0, 1, 1]),
    }
    model = specialized_learners.GradientBoostedTreesLearner(
        label="y",
        num_trees=1,
        max_depth=4,
        apply_link_function=False,
        min_examples=1,
    ).train(dataset)
    assert isinstance(
        model, gradient_boosted_trees_model.GradientBoostedTreesModel
    )
    return model, dataset

  def test_create_model_and_dataset(self):
    model, dataset = self.create_model_and_dataset()
    tree = model.get_tree(0)
    self.assertEqual(model.num_trees(), 1)
    self.assertEqual(
        tree.pretty(model.data_spec()),
        """\
'x1' >= 0.5 [score=0.11111 missing=True]
    ├─(pos)─ 'x2' >= 0.5 [score=0.22222 missing=True]
    │        ├─(pos)─ value=0.3
    │        └─(neg)─ value=-0.15 sd=4.069e-05
    └─(neg)─ value=-0.15 sd=4.069e-05
""",
    )
    bias = -0.693147
    npt.assert_almost_equal(model.initial_predictions(), [bias], decimal=4)  # pyrefly: ignore[bad-argument-type]
    npt.assert_almost_equal(
        model.predict(dataset),
        [
            bias - 0.15,
            bias - 0.15,
            bias - 0.15,
            bias - 0.15,
            bias + 0.3,
            bias + 0.3,
        ],
        decimal=4,
    )

  def test_set_tree(self):
    model, dataset = self.create_model_and_dataset()
    tree = model.get_tree(0)
    assert isinstance(tree.root, node_lib.NonLeaf)
    assert isinstance(tree.root.pos_child.pos_child, node_lib.Leaf)  # pyrefly: ignore[missing-attribute]
    assert isinstance(
        tree.root.pos_child.pos_child.value, value_lib.RegressionValue
    )
    tree.root.pos_child.pos_child.value.value = 0.1

    expected_tree_repr = """\
'x1' >= 0.5 [score=0.11111 missing=True]
    ├─(pos)─ 'x2' >= 0.5 [score=0.22222 missing=True]
    │        ├─(pos)─ value=0.1
    │        └─(neg)─ value=-0.15 sd=4.069e-05
    └─(neg)─ value=-0.15 sd=4.069e-05
"""

    self.assertEqual(tree.pretty(model.data_spec()), expected_tree_repr)
    model.set_tree(0, tree)
    self.assertEqual(model.num_trees(), 1)
    self.assertEqual(
        model.get_tree(0).pretty(model.data_spec()), expected_tree_repr
    )
    bias = -0.693147
    npt.assert_almost_equal(
        model.predict(dataset),
        [
            bias - 0.15,
            bias - 0.15,
            bias - 0.15,
            bias - 0.15,
            bias + 0.1,
            bias + 0.1,
        ],
        decimal=4,
    )

  def test_add_tree(self):
    model, dataset = self.create_model_and_dataset()

    tree = Tree(
        root=NonLeaf(
            condition=NumericalHigherThanCondition(
                missing=False, score=3.0, attribute=1, threshold=0.6
            ),
            pos_child=Leaf(value=RegressionValue(num_examples=1.0, value=2.0)),
            neg_child=Leaf(value=RegressionValue(num_examples=1.0, value=-2.0)),
        )
    )
    expected_tree_repr = """\
'x1' >= 0.6 [score=3 missing=False]
    ├─(pos)─ value=2
    └─(neg)─ value=-2
"""

    self.assertEqual(tree.pretty(model.data_spec()), expected_tree_repr)
    model.add_tree(tree)
    self.assertEqual(model.num_trees(), 2)
    self.assertEqual(
        model.get_tree(1).pretty(model.data_spec()), expected_tree_repr
    )
    bias = -0.693147
    npt.assert_almost_equal(
        model.predict(dataset),
        [
            bias - 0.15 - 2.0,
            bias - 0.15 - 2.0,
            bias - 0.15 - 2.0,
            bias - 0.15 + 2.0,
            bias + 0.3 + 2.0,
            bias + 0.3 + 2.0,
        ],
        decimal=4,
    )

  def test_remove_tree(self):
    model, dataset = self.create_model_and_dataset()
    model.remove_tree(0)
    self.assertEqual(model.num_trees(), 0)
    bias = -0.693147
    npt.assert_almost_equal(
        model.predict(dataset),
        [bias] * 6,
        decimal=4,
    )

  def test_invalid_inference(self):
    dataset = {
        "x1": np.array([0, 0, 2, 2, 1, 1]),
        "y": np.array([0, 0, 1, 1, 2, 2]),
    }
    model = specialized_learners.GradientBoostedTreesLearner(
        label="y",
        num_trees=1,
        max_depth=4,
        apply_link_function=False,
        min_examples=1,
    ).train(dataset)
    assert isinstance(
        model, gradient_boosted_trees_model.GradientBoostedTreesModel
    )
    self.assertEqual(model.num_trees(), 3)
    self.assertEqual(
        model.get_tree(0).pretty(model.data_spec()),
        """\
'x1' >= 0.5 [score=0.22222 missing=True]
    ├─(pos)─ value=-0.15 sd=4.069e-05
    └─(neg)─ value=0.3
""",
    )
    self.assertEqual(
        model.get_tree(1).pretty(model.data_spec()),
        """\
'x1' >= 1.5 [score=0.22222 missing=False]
    ├─(pos)─ value=0.3
    └─(neg)─ value=-0.15 sd=4.069e-05
""",
    )
    self.assertEqual(
        model.get_tree(2).pretty(model.data_spec()),
        """\
'x1' >= 0.5 [score=0.055556 missing=True]
    ├─(pos)─ 'x1' >= 1.5 [score=0.25 missing=False]
    │        ├─(pos)─ value=-0.15 sd=4.069e-05
    │        └─(neg)─ value=0.3
    └─(neg)─ value=-0.15 sd=4.069e-05
""",
    )

    tree = Tree(
        root=NonLeaf(
            condition=NumericalHigherThanCondition(
                missing=False, score=3.0, attribute=1, threshold=0.6
            ),
            pos_child=Leaf(value=RegressionValue(num_examples=1.0, value=2.0)),
            neg_child=Leaf(value=RegressionValue(num_examples=1.0, value=-2.0)),
        )
    )
    expected_tree_repr = """\
'x1' >= 0.6 [score=3 missing=False]
    ├─(pos)─ value=2
    └─(neg)─ value=-2
"""
    self.assertEqual(tree.pretty(model.data_spec()), expected_tree_repr)
    model.add_tree(tree)
    self.assertEqual(model.num_trees(), 4)

    with self.assertRaisesRegex(
        ValueError, "Invalid number of trees in the gradient boosted tree"
    ):
      _ = model.predict(dataset)

  def test_add_tree_to_empty_forest(self):
    dataset = {
        "x1": np.array([0, 1]),
        "x2": np.array([0, 1]),
        "x3": np.array([0, 1]),
        "y": np.array([0, 1]),
    }
    model = specialized_learners.GradientBoostedTreesLearner(
        label="y", num_trees=0
    ).train(dataset)
    assert isinstance(
        model, gradient_boosted_trees_model.GradientBoostedTreesModel
    )
    self.assertEqual(model.num_trees(), 0)
    self.assertSequenceEqual(model.input_feature_names(), ["x1", "x2", "x3"])

    tree = Tree(
        root=NonLeaf(
            condition=NumericalHigherThanCondition(
                missing=False, score=3.0, attribute=2, threshold=0.6
            ),
            pos_child=Leaf(value=RegressionValue(num_examples=1.0, value=2.0)),
            neg_child=Leaf(value=RegressionValue(num_examples=1.0, value=-2.0)),
        )
    )
    model.add_tree(tree)
    self.assertEqual(model.num_trees(), 1)
    self.assertSequenceEqual(model.input_feature_names(), ["x1", "x2", "x3"])

    model.remove_tree(0)
    self.assertEqual(model.num_trees(), 0)
    self.assertSequenceEqual(model.input_feature_names(), ["x1", "x2", "x3"])


if __name__ == "__main__":
  absltest.main()

load("@bazel_skylib//:bzl_library.bzl", "bzl_library")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("//yggdrasil_decision_forests/utils:compile.bzl", "all_proto_library", "cc_library_ydf")

package(
    default_visibility = ["//visibility:public"],
    licenses = ["notice"],
)

# Library
# =======

alias(
    name = "logging",
    actual = ":logging_default",
)

# Default logging.
cc_library_ydf(
    name = "logging_default",
    srcs = [
        "logging_default.cc",
    ],
    hdrs = [
        "logging.h",
        "logging_default.h",
    ],
    visibility = ["//visibility:private"],
    deps = [
        "@com_google_absl//absl/base:log_severity",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/flags:usage",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/log:flags",
        "@com_google_absl//absl/log:globals",
        "@com_google_absl//absl/log:initialize",
    ],
)

alias(
    name = "status_macros",
    actual = ":status_macros_default",
)

# Default macros.
cc_library_ydf(
    name = "status_macros_default",
    hdrs = [
        "status_macros.h",
        "status_macros_default.h",
    ],
    visibility = ["//visibility:private"],
    deps = [
        ":logging",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/log",
    ],
)

alias(
    name = "filesystem",
    actual = select({
        "//yggdrasil_decision_forests:use_tensorflow_io": ":filesystem_tensorflow",
        "//conditions:default": ":filesystem_default",
    }),
)

# Default filesystem.
cc_library_ydf(
    name = "filesystem_default",
    srcs = [
        "filesystem.cc",
        "filesystem_default.cc",
    ],
    hdrs = [
        "filesystem.h",
        "filesystem_default.h",
    ],
    copts = ["-fexceptions"],  # The code does not rely on exceptions.
    defines = ["YGG_FILESYSTEM_USES_DEFAULT"],
    features = ["-use_header_modules"],  # Incompatible with -fexceptions.
    linkopts = select({
        "@platforms//os:linux": ["-lstdc++fs"],  # Required for gcc<=8.
        "//yggdrasil_decision_forests:wasm_target": [],
        "//conditions:default": [],
    }),
    target_compatible_with = select({
        "//yggdrasil_decision_forests:use_tensorflow_io": ["@platforms//:incompatible"],
        "//conditions:default": [],
    }),
    visibility = ["//visibility:private"],
    deps = [
        ":bytestream",
        ":filesystem_interface",
        ":logging_default",
        ":protobuf",
        ":status_macros",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/types:optional",
    ],
)

# Linking this rule add support for GCS filenames to the "filesystem_default" filesystem.
cc_library_ydf(
    name = "filesystem_default_gcs",
    srcs = ["filesystem_default_gcs.cc"],
    deps = [
        ":bytestream",
        ":filesystem_default",
        ":filesystem_interface",
        ":logging",
        ":status_macros",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@google_cloud_cpp//:common",
        "@google_cloud_cpp//:storage",
    ],
    alwayslink = 1,
)

# TensorFlow::io based filesystem.

cc_library_ydf(
    name = "filesystem_tensorflow",
    srcs = [
        "filesystem.cc",
        "filesystem_tensorflow.cc",
    ],
    hdrs = [
        "filesystem.h",
        "filesystem_tensorflow.h",
    ],
    defines = [
        "YGG_FILESYSTEM_USES_DEFAULT",
        "YGG_FILESYSTEM_USES_TENSORFLOW",
    ],
    visibility = ["//visibility:private"],
    deps = [
        ":bytestream",
        ":filesystem_interface",
        ":filesystem_tensorflow_interface",
        ":logging",
        ":protobuf",
        ":status_macros",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
    ],
)

cc_library_ydf(
    name = "filesystem_tensorflow_interface",
    srcs = ["filesystem_tensorflow_interface.cc"],
    hdrs = ["filesystem_tensorflow_interface.h"],
    visibility = ["//visibility:private"],
    deps = [
        ":bytestream",
        ":filesystem_interface",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

cc_library_ydf(
    name = "filesystem_interface",
    hdrs = ["filesystem_interface.h"],
    visibility = ["//visibility:private"],
    deps = [
        ":bytestream",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

# Linking this rule is necessary for the "filesystem_tensorflow" filesystem to work.
cc_library_ydf(
    name = "filesystem_tensorflow_impl",
    srcs = ["filesystem_tensorflow_impl.cc"],
    copts = ["-fexceptions"],
    features = ["-use_header_modules"],  # Incompatible with -fexceptions.
    tags = ["tf_dep"],
    deps = [
        ":bytestream",
        ":compatibility",
        ":filesystem_interface",
        ":filesystem_tensorflow_interface",
        ":logging",
        ":protobuf",
        ":status_macros",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_protobuf//:protobuf",
    ] + select({
        "//yggdrasil_decision_forests:tensorflow_with_header_lib": [
            "@local_config_tf//:tensorflow",
        ],
        "//conditions:default": [
            "@tensorflow//tensorflow/core:framework",
            "@tensorflow//tensorflow/core:lib",
            "@tensorflow//tensorflow/core/platform:path",
        ],
    }),
    alwayslink = 1,
)

cc_library_ydf(
    name = "test",
    testonly = 1,
    srcs = [
        "test.cc",
    ],
    hdrs = [
        "test.h",
    ],
    deps = [
        ":filesystem",
        ":logging",
        ":uid",
        ":usage",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest",
        "@com_google_protobuf//:protobuf",
    ],
    # Ensures the static initializer disabling usage logging in tests always
    # runs, even if the test does not reference any symbol of "test.cc".
    alwayslink = 1,
)

cc_library_ydf(
    name = "sharded_io",
    srcs = [
        "sharded_io.cc",
    ],
    hdrs = [
        "sharded_io.h",
    ],
    deps = [
        ":filesystem",
        ":logging",
        ":protobuf",
        ":status_macros",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

cc_library_ydf(
    name = "sharded_io_tfrecord",
    hdrs = ["sharded_io_tfrecord.h"],
    tags = ["tf_dep"],
    deps = [
        ":sharded_io",
        ":status_macros",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ] + select({
        "//yggdrasil_decision_forests:tensorflow_with_header_lib": [
            "@local_config_tf//:tensorflow",
        ],
        "//conditions:default": [
            "@tensorflow//tensorflow/core:lib",
        ],
    }),
)

cc_library_ydf(
    name = "regex",
    srcs = [
        "regex.cc",
    ],
    hdrs = [
        "regex.h",
    ],
    deps = [
        "@com_google_absl//absl/strings",
    ],
)

cc_library_ydf(
    name = "protobuf",
    hdrs = ["protobuf.h"],
    defines = select({
        "//yggdrasil_decision_forests:ydf_protobuf_lite": [
            "YGG_PROTOBUF_LITE",
        ],
        "@platforms//cpu:wasm32": ["YGG_PROTOBUF_LITE"],
        "//conditions:default": [],
    }),
    deps = [
        ":logging",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_protobuf//:protobuf",
    ],
)

cc_library_ydf(
    name = "registration",
    srcs = [
        "registration.cc",
    ],
    hdrs = [
        "registration.h",
    ],
    deps = [
        ":synchronization_primitives",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

cc_library_ydf(
    name = "smoothed_pav_calibration_fit",
    srcs = [
        "smoothed_pav_calibration_fit.cc",
    ],
    hdrs = [
        "smoothed_pav_calibration_fit.h",
    ],
    deps = [
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

cc_library_ydf(
    name = "smoothed_pav_calibration_inference",
    srcs = [
        "smoothed_pav_calibration_inference.cc",
    ],
    hdrs = [
        "smoothed_pav_calibration_inference.h",
    ],
    deps = [
        ":smoothed_pav_calibration_fit",
        ":status_macros",
        "@com_google_absl//absl/log:check",
    ],
)

cc_library_ydf(
    name = "reliability_diagram",
    srcs = [
        "reliability_diagram.cc",
    ],
    hdrs = [
        "reliability_diagram.h",
    ],
    deps = [
        ":smoothed_pav_calibration_fit",
        "@com_google_absl//absl/status",
    ],
)

cc_library_ydf(
    name = "bytestream",
    srcs = [
        "bytestream.cc",
    ],
    hdrs = [
        "bytestream.h",
    ],
    deps = [
        ":status_macros",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:cord",
    ],
)

cc_library_ydf(
    name = "csv",
    srcs = [
        "csv.cc",
    ],
    hdrs = [
        "csv.h",
    ],
    deps = [
        ":bytestream",
        ":status_macros",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
    ],
)

cc_library_ydf(
    name = "accurate_sum",
    hdrs = [
        "accurate_sum.h",
    ],
    deps = [
    ],
)

alias(
    name = "concurrency",
    actual = ":concurrency_default",
)

# Default logging.
cc_library_ydf(
    name = "concurrency_default",
    srcs = [
        "concurrency.cc",
        "concurrency_default.cc",
    ],
    hdrs = [
        "concurrency.h",
        "concurrency_channel.h",
        "concurrency_default.h",
        "concurrency_streamprocessor.h",
    ],
    defines = ["YGG_CONCURRENCY_USES_DEFAULT"],
    visibility = ["//visibility:private"],
    deps = [
        ":logging",
        ":status_macros",
        ":synchronization_primitives",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
    ],
)

cc_library_ydf(
    name = "synchronization_primitives",
    hdrs = [
        "synchronization_primitives.h",
    ],
    defines = select({
        "//yggdrasil_decision_forests:std_synchronization_primitives": [
            "YGG_STD_MUTEX",
            "YGG_STD_BLOCKING_COUNTER_AND_NOTIFICATION",
            # When YGG_STD_MUTEX and YGG_STD_BLOCKING_COUNTER_AND_NOTIFICATION are set,
            # this build rule relies on c++17 and c++20 primitives (see the comments in
            # synchronization_primitives.h). However, this rule can effectively be compiled with
            # c++14 using a modern enough compiler with availabilities disabled (done by defining
            # _LIBCPP_DISABLE_AVAILABILITY).
            #
            # See:
            # https://releases.llvm.org/3.1/tools/clang/docs/LanguageExtensions.html#availability
            "_LIBCPP_DISABLE_AVAILABILITY",
        ],
        "//conditions:default": [],
    }),
    deps = select({
        "//yggdrasil_decision_forests:std_synchronization_primitives": [],
        "//conditions:default": ["@com_google_absl//absl/synchronization"],
    }) + [
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/time",
    ],
)

cc_library_ydf(
    name = "html",
    srcs = [
        "html.cc",
    ],
    hdrs = [
        "html.h",
    ],
    deps = [
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:cord",
        "@com_google_absl//absl/strings:str_format",
    ],
)

cc_library_ydf(
    name = "distribution",
    srcs = [
        "distribution.cc",
    ],
    hdrs = [
        "distribution.h",
    ],
    deps = [
        ":distribution_cc_proto",
        ":html",
        ":logging",
        ":status_macros",
        "//yggdrasil_decision_forests/dataset:data_spec",
        "//yggdrasil_decision_forests/dataset:data_spec_cc_proto",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
    ],
)

cc_library_ydf(
    name = "fold_generator",
    srcs = [
        "fold_generator.cc",
    ],
    hdrs = [
        "fold_generator.h",
    ],
    deps = [
        ":csv",
        ":filesystem",
        ":fold_generator_cc_proto",
        ":random",
        ":status_macros",
        "//yggdrasil_decision_forests/dataset:data_spec",
        "//yggdrasil_decision_forests/dataset:data_spec_cc_proto",
        "//yggdrasil_decision_forests/dataset:vertical_dataset",
        "//yggdrasil_decision_forests/dataset:vertical_dataset_io",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
    ],
)

cc_library_ydf(
    name = "hyper_parameters",
    srcs = [
        "hyper_parameters.cc",
    ],
    hdrs = [
        "hyper_parameters.h",
    ],
    deps = [
        ":logging",
        "//yggdrasil_decision_forests/learner:abstract_learner_cc_proto",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/meta:type_traits",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

cc_library_ydf(
    name = "bitmap",
    srcs = [
        "bitmap.cc",
    ],
    hdrs = [
        "bitmap.h",
    ],
    deps = [
        ":bitmap_cc_proto",
        ":concurrency",
        ":filesystem",
        ":logging",
        ":status_macros",
        ":synchronization_primitives",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
    ],
)

cc_library_ydf(
    name = "histogram",
    hdrs = ["histogram.h"],
    deps = [
        ":accurate_sum",
        ":logging",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
    ],
)

cc_library_ydf(
    name = "adaptive_work",
    srcs = [
        "adaptive_work.cc",
    ],
    hdrs = [
        "adaptive_work.h",
    ],
    deps = [
        ":logging",
        ":synchronization_primitives",
    ],
)

cc_library_ydf(
    name = "usage",
    hdrs = ["usage.h"],
    deps = select({
        "//conditions:default": [":usage_default"],
    }) + [
        "//yggdrasil_decision_forests/dataset:data_spec_cc_proto",
        "//yggdrasil_decision_forests/learner:abstract_learner_cc_proto",
        "//yggdrasil_decision_forests/model:abstract_model",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/time",
    ],
)

cc_library_ydf(
    name = "usage_default",
    srcs = ["usage_default.cc"],
    hdrs = ["usage.h"],
    visibility = ["//visibility:private"],
    deps = [
        "//yggdrasil_decision_forests/dataset:data_spec_cc_proto",
        "//yggdrasil_decision_forests/learner:abstract_learner_cc_proto",
        "//yggdrasil_decision_forests/model:abstract_model",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/time",
    ],
)

cc_library(
    name = "documentation_cc",
    srcs = ["documentation.cc"],
    hdrs = ["documentation.h"],
    deps = ["@com_google_absl//absl/strings"],
)

cc_library_ydf(
    name = "feature_importance",
    srcs = ["feature_importance.cc"],
    hdrs = ["feature_importance.h"],
    deps = [
        ":concurrency",
        ":random",
        ":shap",
        ":status_macros",
        ":synchronization_primitives",
        "//yggdrasil_decision_forests/dataset:data_spec_cc_proto",
        "//yggdrasil_decision_forests/dataset:example_cc_proto",
        "//yggdrasil_decision_forests/dataset:types",
        "//yggdrasil_decision_forests/dataset:vertical_dataset",
        "//yggdrasil_decision_forests/metric",
        "//yggdrasil_decision_forests/metric:metric_cc_proto",
        "//yggdrasil_decision_forests/model:abstract_model",
        "//yggdrasil_decision_forests/model:abstract_model_cc_proto",
        "//yggdrasil_decision_forests/serving:fast_engine",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library_ydf(
    name = "test_utils",
    testonly = 1,
    srcs = [
        "test_utils.cc",
    ],
    hdrs = [
        "test_utils.h",
    ],
    deps = [
        ":concurrency",
        ":csv",
        ":distribution_cc_proto",
        ":filesystem",
        ":logging",
        ":random",
        ":sharded_io",
        ":status_macros",
        ":test",
        ":uid",
        "//yggdrasil_decision_forests/dataset:all_dataset_formats",
        "//yggdrasil_decision_forests/dataset:data_spec",
        "//yggdrasil_decision_forests/dataset:data_spec_cc_proto",
        "//yggdrasil_decision_forests/dataset:data_spec_inference",
        "//yggdrasil_decision_forests/dataset:example_cc_proto",
        "//yggdrasil_decision_forests/dataset:synthetic_dataset",
        "//yggdrasil_decision_forests/dataset:synthetic_dataset_cc_proto",
        "//yggdrasil_decision_forests/dataset:vertical_dataset",
        "//yggdrasil_decision_forests/dataset:vertical_dataset_io",
        "//yggdrasil_decision_forests/dataset:weight_cc_proto",
        "//yggdrasil_decision_forests/learner:abstract_learner",
        "//yggdrasil_decision_forests/learner:abstract_learner_cc_proto",
        "//yggdrasil_decision_forests/learner:learner_library",
        "//yggdrasil_decision_forests/learner/gradient_boosted_trees",
        "//yggdrasil_decision_forests/learner/gradient_boosted_trees/loss:loss_library",
        "//yggdrasil_decision_forests/metric",
        "//yggdrasil_decision_forests/metric:metric_cc_proto",
        "//yggdrasil_decision_forests/metric:report",
        "//yggdrasil_decision_forests/model:abstract_model",
        "//yggdrasil_decision_forests/model:abstract_model_cc_proto",
        "//yggdrasil_decision_forests/model:model_engine_wrapper",
        "//yggdrasil_decision_forests/model:model_library",
        "//yggdrasil_decision_forests/model:prediction_cc_proto",
        "//yggdrasil_decision_forests/model/gradient_boosted_trees",
        "//yggdrasil_decision_forests/serving:example_set",
        "//yggdrasil_decision_forests/serving:fast_engine",
        "//yggdrasil_decision_forests/serving/decision_forest",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/random",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest",
    ],
)

cc_library_ydf(
    name = "evaluation",
    srcs = ["evaluation.cc"],
    hdrs = ["evaluation.h"],
    defines = select({
        "//yggdrasil_decision_forests:use_tensorflow_io": ["YGG_TFRECORD_PREDICTIONS"],
        "//conditions:default": [
        ],
    }),
    deps = [
        ":distribution",
        ":distribution_cc_proto",
        ":status_macros",
        "//yggdrasil_decision_forests/dataset:data_spec",
        "//yggdrasil_decision_forests/dataset:data_spec_cc_proto",
        "//yggdrasil_decision_forests/dataset:example_cc_proto",
        "//yggdrasil_decision_forests/dataset:example_writer",
        "//yggdrasil_decision_forests/dataset:formats",
        "//yggdrasil_decision_forests/model:abstract_model_cc_proto",
        "//yggdrasil_decision_forests/model:prediction_cc_proto",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:optional",
    ] + select({
        "//yggdrasil_decision_forests:use_tensorflow_io": [":sharded_io_tfrecord"],
        "//conditions:default": [],
    }),
)

cc_library_ydf(
    name = "circular_buffer",
    hdrs = ["circular_buffer.h"],
    deps = [
        ":logging",
    ],
)

cc_library_ydf(
    name = "cast",
    hdrs = ["cast.h"],
)

cc_library_ydf(
    name = "random",
    hdrs = ["random.h"],
)

alias(
    name = "endian",
    actual = ":endian_default",
)

cc_library_ydf(
    name = "endian_default",
    hdrs = [
        "endian.h",
        "endian_default.h",
    ],
    defines = ["YGG_ENDIAN_USES_DEFAULT"],
    visibility = ["//visibility:private"],
)

cc_library_ydf(
    name = "compatibility",
    hdrs = ["compatibility.h"],
    deps = [
    ],
)

cc_library_ydf(
    name = "blob_sequence",
    srcs = ["blob_sequence.cc"],
    hdrs = ["blob_sequence.h"],
    deps = [
        ":bytestream",
        ":endian",
        ":status_macros",
        ":zlib",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

cc_library_ydf(
    name = "sharded_io_blob_sequence",
    hdrs = [
        "sharded_io_blob_sequence.h",
    ],
    deps = [
        ":blob_sequence",
        ":filesystem",
        ":sharded_io",
        ":status_macros",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

cc_library_ydf(
    name = "snapshot",
    srcs = ["snapshot.cc"],
    hdrs = ["snapshot.h"],
    deps = [
        ":filesystem",
        ":status_macros",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

cc_library_ydf(
    name = "uid",
    hdrs = ["uid.h"],
    deps = [
        "@com_google_absl//absl/random",
        "@com_google_absl//absl/strings:str_format",
    ],
)

cc_library_ydf(
    name = "math",
    srcs = ["math.cc"],
    hdrs = ["math.h"],
    deps = [
        ":logging",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library_ydf(
    name = "strided_span",
    hdrs = ["strided_span.h"],
    deps = [
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library_ydf(
    name = "hash",
    hdrs = ["hash.h"],
    deps = [
        "@com_google_absl//absl/numeric:int128",
        "@com_google_absl//absl/strings",
    ] + [
        "@farmhash",
    ],
)

cc_library_ydf(
    name = "plot",
    srcs = ["plot.cc"],
    hdrs = ["plot.h"],
    deps = [
        ":histogram",
        ":html",
        ":logging",
        ":status_macros",
        ":uid",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

cc_library_ydf(
    name = "model_analysis",
    srcs = ["model_analysis.cc"],
    hdrs = ["model_analysis.h"],
    deps = [
        ":distribution",
        ":feature_importance",
        ":filesystem",
        ":html",
        ":html_content",
        ":model_analysis_cc_proto",
        ":partial_dependence_plot",
        ":partial_dependence_plot_cc_proto",
        ":plot",
        ":shap",
        ":status_macros",
        ":uid",
        "//yggdrasil_decision_forests/dataset:data_spec",
        "//yggdrasil_decision_forests/dataset:data_spec_cc_proto",
        "//yggdrasil_decision_forests/dataset:example_cc_proto",
        "//yggdrasil_decision_forests/dataset:vertical_dataset",
        "//yggdrasil_decision_forests/dataset:vertical_dataset_io",
        "//yggdrasil_decision_forests/model:abstract_model",
        "//yggdrasil_decision_forests/model:abstract_model_cc_proto",
        "//yggdrasil_decision_forests/model:describe",
        "//yggdrasil_decision_forests/model:model_engine_wrapper",
        "//yggdrasil_decision_forests/model:prediction_cc_proto",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library_ydf(
    name = "partial_dependence_plot",
    srcs = ["partial_dependence_plot.cc"],
    hdrs = ["partial_dependence_plot.h"],
    deps = [
        ":distribution",
        ":distribution_cc_proto",
        ":logging",
        ":partial_dependence_plot_cc_proto",
        ":status_macros",
        "//yggdrasil_decision_forests/dataset:data_spec",
        "//yggdrasil_decision_forests/dataset:data_spec_cc_proto",
        "//yggdrasil_decision_forests/dataset:example_cc_proto",
        "//yggdrasil_decision_forests/dataset:types",
        "//yggdrasil_decision_forests/dataset:vertical_dataset",
        "//yggdrasil_decision_forests/dataset:weight",
        "//yggdrasil_decision_forests/model:abstract_model",
        "//yggdrasil_decision_forests/model:abstract_model_cc_proto",
        "//yggdrasil_decision_forests/model:prediction_cc_proto",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/time",
    ],
)

cc_library_ydf(
    name = "html_content",
    srcs = ["html_content.cc"],
    hdrs = ["html_content.h"],
    deps = [
        ":html",
        ":uid",
        "@com_google_absl//absl/strings",
    ],
)

cc_library_ydf(
    name = "documentation",
    hdrs = ["documentation.h"],
    deps = ["@com_google_absl//absl/strings"],
)

cc_library_ydf(
    name = "own_or_borrow",
    hdrs = ["own_or_borrow.h"],
    deps = ["@com_google_absl//absl/types:span"],
)

cc_library_ydf(
    name = "zlib",
    srcs = ["zlib.cc"],
    hdrs = ["zlib.h"],
    deps = [
        ":bytestream",
        ":status_macros",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@zlib",
    ],
)

cc_library_ydf(
    name = "time",
    srcs = ["time.cc"],
    hdrs = ["time.h"],
    deps = [
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/time",
    ],
)

cc_library_ydf(
    name = "shap",
    srcs = ["shap.cc"],
    hdrs = ["shap.h"],
    deps = [
        ":status_macros",
        "//yggdrasil_decision_forests/dataset:example_cc_proto",
        "//yggdrasil_decision_forests/model:abstract_model",
        "//yggdrasil_decision_forests/model/decision_tree",
        "//yggdrasil_decision_forests/model/decision_tree:decision_forest_interface",
        "//yggdrasil_decision_forests/model/decision_tree:decision_tree_cc_proto",
        "//yggdrasil_decision_forests/model/gradient_boosted_trees",
        "//yggdrasil_decision_forests/model/random_forest",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
    ],
)

# Bzl Libraries
# =============

bzl_library(
    name = "compile_bzl",
    srcs = ["compile.bzl"],
)

# Proto
# ========

all_proto_library(
    name = "distribution_proto",
    srcs = ["distribution.proto"],
)

all_proto_library(
    name = "fold_generator_proto",
    srcs = ["fold_generator.proto"],
)

all_proto_library(
    name = "bitmap_proto",
    srcs = ["bitmap.proto"],
)

all_proto_library(
    name = "model_analysis_proto",
    srcs = ["model_analysis.proto"],
    deps = [
        ":partial_dependence_plot_proto",
        "//yggdrasil_decision_forests/dataset:data_spec_proto",
        "//yggdrasil_decision_forests/dataset:example_proto",
        "//yggdrasil_decision_forests/model:abstract_model_proto",
        "//yggdrasil_decision_forests/model:prediction_proto",
    ],
)

all_proto_library(
    name = "partial_dependence_plot_proto",
    srcs = ["partial_dependence_plot.proto"],
    deps = [
        ":distribution_proto",
        "//yggdrasil_decision_forests/dataset:example_proto",
    ],
)

# Tests
# =====

cc_test(
    name = "logging_test",
    srcs = ["logging_test.cc"],
    deps = [
        ":logging",
        "@com_google_absl//absl/log",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "sharded_io_test",
    srcs = ["sharded_io_test.cc"],
    data = [
        "//yggdrasil_decision_forests/test_data",
    ],
    deps = [
        ":filesystem",
        ":sharded_io",
        ":test",
        # "@com_google_googletest//:gtest_main",  # When fixed
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

cc_test(
    name = "regex_test",
    srcs = ["regex_test.cc"],
    deps = [
        ":regex",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "filesystem_test",
    srcs = ["filesystem_test.cc"],
    data = ["//yggdrasil_decision_forests/test_data"],
    deps = [
        ":distribution_cc_proto",
        ":filesystem",
        # "@com_google_googletest//:gtest_main",  # When fixed
        "@com_google_googletest//:gtest_main",
        ":test",
        "@com_google_absl//absl/status",
    ],
)

cc_test(
    name = "filesystem_default_gcs_test",
    srcs = ["filesystem_default_gcs_test.cc"],
    tags = [
        "manual",
        "notap",
    ],
    deps = [
        ":filesystem_default",
        ":filesystem_default_gcs",
        ":test",
        ":uid",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "protobuf_test",
    srcs = ["protobuf_test.cc"],
    deps = [
        ":distribution_cc_proto",
        ":protobuf",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "feature_importance_test",
    srcs = ["feature_importance_test.cc"],
    deps = [
        ":feature_importance",
        ":random",
        ":test",
        "//yggdrasil_decision_forests/dataset:data_spec",
        "//yggdrasil_decision_forests/dataset:data_spec_cc_proto",
        "//yggdrasil_decision_forests/dataset:vertical_dataset",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "registration_test",
    srcs = ["registration_test.cc"],
    deps = [
        ":concurrency",
        ":registration",
        ":test",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "smoothed_pav_calibration_fit_test",
    srcs = ["smoothed_pav_calibration_fit_test.cc"],
    deps = [
        ":random",
        ":smoothed_pav_calibration_fit",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "smoothed_pav_calibration_inference_test",
    srcs = ["smoothed_pav_calibration_inference_test.cc"],
    deps = [
        ":random",
        ":smoothed_pav_calibration_fit",
        ":smoothed_pav_calibration_inference",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "reliability_diagram_test",
    srcs = ["reliability_diagram_test.cc"],
    deps = [
        ":reliability_diagram",
        ":smoothed_pav_calibration_fit",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "status_macros_test",
    srcs = ["status_macros_test.cc"],
    deps = [
        ":logging",
        ":status_macros",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "endian_test",
    srcs = ["endian_test.cc"],
    deps = [
        ":endian",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "test_test",
    srcs = ["test_test.cc"],
    deps = [
        ":test",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "bytestream_test",
    srcs = ["bytestream_test.cc"],
    deps = [
        ":bytestream",
        ":test",
        # "@com_google_googletest//:gtest_main",  # When fixed
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "csv_test",
    srcs = ["csv_test.cc"],
    data = [
        "//yggdrasil_decision_forests/test_data",
    ],
    deps = [
        ":csv",
        # "@com_google_googletest//:gtest_main",  # When fixed
        "@com_google_googletest//:gtest_main",
        ":test",
        ":filesystem",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/strings",
    ],
)

cc_test(
    name = "accurate_sum_test",
    srcs = ["accurate_sum_test.cc"],
    deps = [
        ":accurate_sum",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "concurrency_test",
    srcs = ["concurrency_test.cc"],
    deps = [
        ":concurrency",
        ":test",
        # "@com_google_googletest//:gtest_main",  # When fixed
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
    ],
)

cc_test(
    name = "html_test",
    srcs = ["html_test.cc"],
    deps = [
        ":html",
        # "@com_google_googletest//:gtest_main",  # When fixed
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "distribution_test",
    size = "large",
    srcs = ["distribution_test.cc"],
    deps = [
        ":distribution",
        ":distribution_cc_proto",
        ":test",
        # "@com_google_googletest//:gtest_main",  # When fixed
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/strings",
        "//yggdrasil_decision_forests/dataset:data_spec_cc_proto",
    ],
)

cc_test(
    name = "fold_generator_test",
    srcs = ["fold_generator_test.cc"],
    data = [
        "//yggdrasil_decision_forests/test_data",
    ],
    deps = [
        ":filesystem",
        ":fold_generator",
        ":status_macros",
        ":test",
        "//yggdrasil_decision_forests/dataset:csv_example_reader",
        "//yggdrasil_decision_forests/dataset:data_spec_cc_proto",
        "//yggdrasil_decision_forests/dataset:data_spec_inference",
        "//yggdrasil_decision_forests/dataset:vertical_dataset",
        "//yggdrasil_decision_forests/dataset:vertical_dataset_io",
        "//yggdrasil_decision_forests/metric:metric_cc_proto",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "hyper_parameters_test",
    srcs = ["hyper_parameters_test.cc"],
    deps = [
        ":hyper_parameters",
        ":test",
        "//yggdrasil_decision_forests/learner:abstract_learner_cc_proto",
        "@com_google_absl//absl/status",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "bitmap_test",
    size = "large",
    srcs = ["bitmap_test.cc"],
    shard_count = 12,
    deps = [
        ":bitmap",
        ":filesystem",
        ":logging",
        ":test",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "histogram_test",
    srcs = ["histogram_test.cc"],
    deps = [
        ":histogram",
        ":logging",
        ":random",
        "@com_google_absl//absl/log",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "adaptive_work_test",
    srcs = ["adaptive_work_test.cc"],
    deps = [
        ":adaptive_work",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "evaluation_test",
    srcs = ["evaluation_test.cc"],
    defines = select({
        "//yggdrasil_decision_forests:use_tensorflow_io": ["YDF_EVAL_TFRECORD"],
        "//conditions:default": [],
    }),
    deps = [
        ":evaluation",
        ":filesystem",
        ":test",
        "//yggdrasil_decision_forests/dataset:csv_example_reader",
        "//yggdrasil_decision_forests/dataset:csv_example_writer",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ] + select({
        "//yggdrasil_decision_forests:use_tensorflow_io": [":sharded_io_tfrecord"],
        "//conditions:default": [],
    }),
)

cc_test(
    name = "circular_buffer_test",
    srcs = ["circular_buffer_test.cc"],
    deps = [
        ":circular_buffer",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "blob_sequence_test",
    srcs = ["blob_sequence_test.cc"],
    data = ["//yggdrasil_decision_forests/test_data"],
    deps = [
        ":blob_sequence",
        ":bytestream",
        ":filesystem",
        ":test",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "snapshot_test",
    srcs = ["snapshot_test.cc"],
    deps = [
        ":filesystem",
        ":snapshot",
        ":test",
        "@com_google_absl//absl/status",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "math_test",
    srcs = ["math_test.cc"],
    deps = [
        ":math",
        "@com_google_absl//absl/random",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "strided_span_test",
    srcs = ["strided_span_test.cc"],
    deps = [
        ":strided_span",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "plot_test",
    srcs = ["plot_test.cc"],
    data = ["//yggdrasil_decision_forests/test_data"],
    deps = [
        ":filesystem",
        ":plot",
        ":test",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "model_analysis_test",
    srcs = ["model_analysis_test.cc"],
    data = ["//yggdrasil_decision_forests/test_data"],
    deps = [
        ":filesystem",
        ":model_analysis",
        ":model_analysis_cc_proto",
        ":plot",
        ":test",
        "//yggdrasil_decision_forests/dataset:csv_example_reader",
        "//yggdrasil_decision_forests/dataset:data_spec",
        "//yggdrasil_decision_forests/dataset:data_spec_cc_proto",
        "//yggdrasil_decision_forests/dataset:data_spec_inference",
        "//yggdrasil_decision_forests/dataset:vertical_dataset",
        "//yggdrasil_decision_forests/dataset:vertical_dataset_io",
        "//yggdrasil_decision_forests/learner:learner_library",
        "//yggdrasil_decision_forests/learner/gradient_boosted_trees",
        "//yggdrasil_decision_forests/model:abstract_model",
        "//yggdrasil_decision_forests/model:model_library",
        "//yggdrasil_decision_forests/model:model_testing",
        "//yggdrasil_decision_forests/model/decision_tree",
        "//yggdrasil_decision_forests/model/decision_tree:builder",
        "//yggdrasil_decision_forests/model/gradient_boosted_trees",
        "//yggdrasil_decision_forests/model/isolation_forest",
        "//yggdrasil_decision_forests/model/random_forest",
        "//yggdrasil_decision_forests/serving:all_inference_engines",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "partial_dependence_plot_test",
    srcs = ["partial_dependence_plot_test.cc"],
    data = ["//yggdrasil_decision_forests/test_data"],
    deps = [
        ":partial_dependence_plot",
        ":test",
        "//yggdrasil_decision_forests/dataset:data_spec_cc_proto",
        "//yggdrasil_decision_forests/dataset:example_cc_proto",
        "//yggdrasil_decision_forests/dataset:types",
        "//yggdrasil_decision_forests/dataset:vertical_dataset",
        "//yggdrasil_decision_forests/model:abstract_model_cc_proto",
        "//yggdrasil_decision_forests/model/decision_tree",
        "//yggdrasil_decision_forests/model/decision_tree:decision_tree_cc_proto",
        "//yggdrasil_decision_forests/model/random_forest",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "html_content_test",
    srcs = ["html_content_test.cc"],
    data = ["//yggdrasil_decision_forests/test_data"],
    deps = [
        ":html_content",
        ":test",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "own_or_borrow_test",
    srcs = ["own_or_borrow_test.cc"],
    deps = [
        ":own_or_borrow",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "zlib_test",
    srcs = ["zlib_test.cc"],
    data = ["//yggdrasil_decision_forests/test_data"],
    deps = [
        ":bytestream",
        ":filesystem",
        ":logging",
        ":test",
        ":zlib",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "time_test",
    srcs = ["time_test.cc"],
    deps = [
        ":time",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "shap_test",
    srcs = ["shap_test.cc"],
    data = ["//yggdrasil_decision_forests/test_data"],
    deps = [
        ":filesystem",
        ":shap",
        ":status_macros",
        ":test",
        "//yggdrasil_decision_forests/dataset:csv_example_reader",
        "//yggdrasil_decision_forests/dataset:csv_example_writer",
        "//yggdrasil_decision_forests/dataset:data_spec_cc_proto",
        "//yggdrasil_decision_forests/dataset:data_spec_inference",
        "//yggdrasil_decision_forests/dataset:example_cc_proto",
        "//yggdrasil_decision_forests/dataset:vertical_dataset",
        "//yggdrasil_decision_forests/dataset:vertical_dataset_io",
        "//yggdrasil_decision_forests/learner:learner_library",
        "//yggdrasil_decision_forests/learner/cart",
        "//yggdrasil_decision_forests/learner/gradient_boosted_trees",
        "//yggdrasil_decision_forests/learner/gradient_boosted_trees:gradient_boosted_trees_cc_proto",
        "//yggdrasil_decision_forests/learner/isolation_forest",
        "//yggdrasil_decision_forests/learner/random_forest",
        "//yggdrasil_decision_forests/model:abstract_model",
        "//yggdrasil_decision_forests/model/decision_tree",
        "//yggdrasil_decision_forests/model/gradient_boosted_trees",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

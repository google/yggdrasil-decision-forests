# Pip package (wheel) of YDF-TF.
#
# Build the wheel with:
#   bazel build //tools:wheel

load("@rules_python//python:packaging.bzl", "py_wheel")
load("@ydf_tf_wheel_config//:config.bzl", "PACKAGE_NAME", "PYTHON_VERSIONS", "TF_VERSION", "VERSION")

package(
    default_visibility = ["//visibility:public"],
    licenses = ["notice"],
)

config_setting(
    name = "linux_x86_64",
    constraint_values = [
        "@platforms//os:linux",
        "@platforms//cpu:x86_64",
    ],
)

config_setting(
    name = "macos_arm64",
    constraint_values = [
        "@platforms//os:macos",
        "@platforms//cpu:aarch64",
    ],
)

# The wheel (bazel-bin/tools/<name>-<version>-py3-none-<platform>.whl).
#
# `ydf_tf/inference.so` links only against `libtensorflow_framework` (not
# `libpython`), so a single `py3-none-<platform>` wheel works across all
# supported Python 3 versions.
#
# Note: `py_wheel` does not check the platform tag; `tools/release.sh` verifies
# symbol compatibility, platform requirements, and runtime inference across all
# supported Python versions.
py_wheel(
    name = "wheel",
    abi = "none",
    author = "Mathieu Guillame-Bert, Richard Stotz",
    author_email = "decision-forests-contact@google.com",
    classifiers = [
        "Intended Audience :: Developers",
        "Intended Audience :: Education",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3 :: Only",
        "Topic :: Scientific/Engineering",
        "Topic :: Scientific/Engineering :: Mathematics",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development",
        "Topic :: Software Development :: Libraries",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ] + ["Programming Language :: Python :: " + v for v in PYTHON_VERSIONS],
    description_content_type = "text/markdown",
    description_file = "//:README.md",
    distribution = PACKAGE_NAME,
    extra_distinfo_files = {
        "@ydf_tf_wheel_config//:LICENSE": "licenses/LICENSE",
    },
    homepage = "https://github.com/google/yggdrasil-decision-forests",
    license = "Apache 2.0",
    platform = select(
        {
            ":linux_x86_64": "manylinux_2_27_x86_64",
            ":macos_arm64": "macosx_12_0_arm64",
        },
        no_match_error = "Unsupported platform for the YDF-TF wheel.",
    ),
    project_urls = {
        "Documentation": "https://ydf.readthedocs.io/",
        "Source": "https://github.com/google/yggdrasil-decision-forests.git",
        "Tracker": "https://github.com/google/yggdrasil-decision-forests/issues",
    },
    python_requires = ">=" + PYTHON_VERSIONS[0],
    python_tag = "py3",
    requires = [
        "tensorflow==" + TF_VERSION,
        "ydf",
    ],
    summary = "The custom op to export and serve YDF models in TensorFlow.",
    version = VERSION,
    deps = ["//ydf_tf:wheel_files"],
)

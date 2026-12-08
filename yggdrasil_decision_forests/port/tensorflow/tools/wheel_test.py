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

"""Tests the YDF-TF wheel built by Bazel (see //tools:wheel).

Run inside a clean virtual environment where the wheel has been installed
(along with TensorFlow and YDF):
  python tools/wheel_test.py --wheel /path/to/ydf_tf-*.whl
"""

import argparse
import email
import email.policy
import os
import platform
import re
import subprocess
import sys
import tempfile
import unittest
import zipfile

import numpy as np
from packaging import metadata as packaging_metadata
import tensorflow as tf
import ydf
import ydf_tf

_WHEEL_PATH = ""

_EXPECTED_PACKAGE_FILES = frozenset({
    "ydf_tf/__init__.py",
    "ydf_tf/api.py",
    "ydf_tf/inference.so",
    "ydf_tf/op.py",
    "ydf_tf/op_dynamic.py",
})

_ALLOWED_LINUX_NEEDED_LIBS = frozenset({
    "ld-linux-x86-64.so.2",
    "libc.so.6",
    "libdl.so.2",
    "libgcc_s.so.1",
    "libm.so.6",
    "libpthread.so.0",
    "librt.so.1",
    "libstdc++.so.6",
    "libtensorflow_framework.so.2",
})

_MAX_GLIBC_VERSION = (2, 27, 0)
_MAX_MACOS_MINOS = (12, 0)


def _parse_version_tuple(version_str: str, length: int = 3) -> tuple[int, ...]:
  parts = [int(p) for p in version_str.split(".")]
  while len(parts) < length:
    parts.append(0)
  return tuple(parts[:length])


class WheelTest(unittest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    if not _WHEEL_PATH:
      raise RuntimeError("--wheel must be provided")
    cls.wheel_path = _WHEEL_PATH
    with zipfile.ZipFile(cls.wheel_path) as z:
      cls.files = set(z.namelist())

  def test_content(self):
    for expected in _EXPECTED_PACKAGE_FILES:
      self.assertIn(expected, self.files)

    for f in self.files:
      top_level = f.split("/")[0]
      if top_level.endswith(".dist-info"):
        continue
      self.assertIn(
          f, _EXPECTED_PACKAGE_FILES, f"Unexpected file in wheel: {f}"
      )

    self.assertTrue(
        any(f.endswith(".dist-info/licenses/LICENSE") for f in self.files),
        "Missing LICENSE file in .dist-info/licenses/",
    )

  def test_metadata(self):
    metadata_files = [
        f for f in self.files if f.endswith(".dist-info/METADATA")
    ]
    wheel_files = [f for f in self.files if f.endswith(".dist-info/WHEEL")]
    self.assertEqual(len(metadata_files), 1)
    self.assertEqual(len(wheel_files), 1)

    with zipfile.ZipFile(self.wheel_path) as z:
      raw_metadata = z.read(metadata_files[0])
      raw_wheel = z.read(wheel_files[0])

    # Validate PEP 566 / Core Metadata when `packaging.metadata` is available.
    packaging_metadata.Metadata.from_email(raw_metadata, validate=True)

    meta = email.message_from_bytes(raw_metadata, policy=email.policy.compat32)
    self.assertIn(meta["Name"], ("ydf-tf", "ydf-tf-staging"))
    self.assertTrue(meta["Version"])
    self.assertTrue(meta["Summary"])
    self.assertIn("YDF-TF", meta.get_payload())

    requires_dist = meta.get_all("Requires-Dist", [])
    self.assertIn("ydf", requires_dist)
    tf_reqs = [r for r in requires_dist if r.startswith("tensorflow==")]
    self.assertEqual(
        len(tf_reqs), 1, f"Unexpected TF requires: {requires_dist}"
    )
    self.assertEqual(tf_reqs[0], f"tensorflow=={tf.__version__}")

    wheel_info = email.message_from_bytes(
        raw_wheel, policy=email.policy.compat32
    )
    self.assertEqual(wheel_info["Root-Is-Purelib"], "false")
    tags = wheel_info.get_all("Tag", [])
    if platform.system() == "Linux":
      self.assertEqual(tags, ["py3-none-manylinux_2_27_x86_64"])
    elif platform.system() == "Darwin":
      self.assertEqual(tags, ["py3-none-macosx_12_0_arm64"])

  def test_linux_elf_and_symbols(self):
    if platform.system() != "Linux":
      self.skipTest("Linux only")

    with tempfile.TemporaryDirectory() as tmp_dir:
      with zipfile.ZipFile(self.wheel_path) as z:
        op_lib = z.extract("ydf_tf/inference.so", tmp_dir)

      # Check DT_NEEDED shared libraries.
      dynamic_out = subprocess.run(
          ["readelf", "-d", op_lib],
          check=True,
          capture_output=True,
          text=True,
      ).stdout
      needed_libs = set(
          re.findall(
              r"\(NEEDED\)\s+Shared library:\s+\[([^\]]+)\]", dynamic_out
          )
      )
      self.assertIn("libtensorflow_framework.so.2", needed_libs)
      unexpected_libs = needed_libs - _ALLOWED_LINUX_NEEDED_LIBS
      self.assertEqual(
          unexpected_libs,
          set(),
          f"Unexpected DT_NEEDED libraries: {sorted(unexpected_libs)}",
      )

      # Check glibc symbol version requirements match manylinux_2_27.
      version_out = subprocess.run(
          ["readelf", "-V", op_lib],
          check=True,
          capture_output=True,
          text=True,
      ).stdout
      glibc_versions = set(
          re.findall(r"GLIBC_(\d+\.\d+(?:\.\d+)?)", version_out)
      )
      self.assertTrue(glibc_versions, "No GLIBC symbol versions found")
      too_new = [
          v
          for v in sorted(glibc_versions)
          if _parse_version_tuple(v, 3) > _MAX_GLIBC_VERSION
      ]
      self.assertEqual(
          too_new,
          [],
          f"inference.so requires glibc newer than 2.27: {too_new}",
      )

      # Check that libtensorflow_framework exports all Abseil, Protobuf,
      # TensorFlow, and TSL symbols imported by inference.so.
      tf_lib = os.path.join(
          os.path.dirname(tf.__file__), "libtensorflow_framework.so.2"
      )
      self.assertTrue(
          os.path.isfile(tf_lib),
          f"libtensorflow_framework.so.2 not found: {tf_lib}",
      )
      undef_out = subprocess.run(
          ["nm", "-D", "--undefined-only", op_lib],
          check=True,
          capture_output=True,
          text=True,
      ).stdout
      def_out = subprocess.run(
          ["nm", "-D", "--defined-only", tf_lib],
          check=True,
          capture_output=True,
          text=True,
      ).stdout

      undef_syms = {
          parts[1].split("@", 1)[0]
          for line in undef_out.splitlines()
          if len(parts := line.split()) >= 2
      }
      def_syms = {
          parts[2].split("@", 1)[0]
          for line in def_out.splitlines()
          if len(parts := line.split()) >= 3
      }
      diff_syms = sorted(undef_syms - def_syms)
      if diff_syms:
        demangled = subprocess.run(
            ["c++filt"],
            input="\n".join(diff_syms) + "\n",
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        missing_tf_syms = [
            line
            for line in demangled.splitlines()
            if re.search(
                r"absl::|google::protobuf::|tensorflow::|tsl::", line
            )
        ]
        self.assertEqual(
            missing_tf_syms,
            [],
            "inference.so imports symbols not exported by "
            f"{tf_lib} (check Abseil/Protobuf versions in MODULE.bazel):\n"
            + "\n".join(missing_tf_syms[:20]),
        )

  def test_macos_macho(self):
    if platform.system() != "Darwin":
      self.skipTest("macOS only")

    with tempfile.TemporaryDirectory() as tmp_dir:
      with zipfile.ZipFile(self.wheel_path) as z:
        op_lib = z.extract("ydf_tf/inference.so", tmp_dir)

      # Verify minimum macOS deployment target matches macosx_12_0_arm64.
      vtool_out = subprocess.run(
          ["vtool", "-show-build", op_lib],
          check=True,
          capture_output=True,
          text=True,
      ).stdout
      minos_match = re.search(r"\bminos\s+(\d+\.\d+)", vtool_out)
      self.assertIsNotNone(
          minos_match, f"Could not find minos in:\n{vtool_out}"
      )
      self.assertLessEqual(
          _parse_version_tuple(minos_match.group(1), 2),
          _MAX_MACOS_MINOS,
          f"minos {minos_match.group(1)} exceeds 12.0:\n{vtool_out}",
      )

      # Verify linked dylibs contain only system libs and TF framework.
      otool_out = subprocess.run(
          ["otool", "-L", op_lib],
          check=True,
          capture_output=True,
          text=True,
      ).stdout
      linked_libs = []
      for line in otool_out.splitlines()[1:]:
        lib = line.strip().split(" ", 1)[0]
        if lib and not lib.endswith("inference.so"):
          linked_libs.append(lib)
      self.assertTrue(
          any(
              lib.startswith("@rpath/libtensorflow_framework")
              for lib in linked_libs
          ),
          f"Missing @rpath/libtensorflow_framework in otool -L:\n{otool_out}",
      )
      bad_libs = [
          lib
          for lib in linked_libs
          if not (
              lib.startswith("/usr/lib/")
              or lib.startswith("/System/Library/")
              or lib.startswith("@rpath/libtensorflow_framework")
          )
      ]
      self.assertEqual(
          bad_libs,
          [],
          f"Unexpected linked libraries in inference.so: {bad_libs}",
      )

  def test_import_and_saved_model_inference(self):
    # Ensure ydf_tf is loaded from the installed wheel in the active venv, not
    # from the source tree.
    installed_path = os.path.realpath(ydf_tf.__file__)
    venv_prefix = os.path.realpath(sys.prefix)
    self.assertTrue(
        installed_path.startswith(venv_prefix + os.sep),
        f"Expected ydf_tf to be imported from {venv_prefix}, got"
        f" {installed_path}",
    )

    dataset = {
        "f1": np.array([1, 2, 3, 4] * 100, dtype=np.int64),
        "f2": np.array(["red", "blue", "blue", "red"] * 100),
        "label": np.array(["X", "Y", "X", "X"] * 100),
    }

    model = ydf.GradientBoostedTreesLearner(
        label="label", num_trees=10
    ).train(dataset)
    ydf_preds = model.predict(dataset)

    with tempfile.TemporaryDirectory() as saved_model_dir:
      model.to_tensorflow_saved_model(saved_model_dir, mode="tf")
      tf_model = tf.saved_model.load(saved_model_dir)
      tf_preds = tf_model({
          "f1": tf.constant(dataset["f1"][:10]),
          "f2": tf.constant(dataset["f2"][:10]),
      })
      np.testing.assert_allclose(
          np.squeeze(tf_preds.numpy()),
          np.squeeze(ydf_preds[:10]),
          atol=1e-5,
      )


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--wheel", required=True, help="Path to the .whl file.")
  args, remaining = parser.parse_known_args()
  global _WHEEL_PATH
  _WHEEL_PATH = os.path.abspath(args.wheel)
  unittest.main(argv=[sys.argv[0]] + remaining)


if __name__ == "__main__":
  main()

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

#include "yggdrasil_decision_forests/utils/filesystem.h"

#ifndef _WIN32
#include <sys/stat.h>
#endif

#include <cstdint>
#include <string>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status.h"
#include "yggdrasil_decision_forests/utils/distribution.pb.h"
#include "yggdrasil_decision_forests/utils/test.h"

namespace file {
namespace {

using testing::ElementsAre;
using testing::IsEmpty;
using yggdrasil_decision_forests::test::DataRootDirectory;
using yggdrasil_decision_forests::test::StatusIs;

TEST(Filesystem, JoinPath) {
  EXPECT_EQ(file::JoinPath("a", "b"), "a/b");
  EXPECT_EQ(file::JoinPath("a", "b", "c"), "a/b/c");
  EXPECT_EQ(file::JoinPath("/a", "b"), "/a/b");
}

TEST(Filesystem, GenerateShardedFilenames) {
  std::vector<std::string> shards;
  EXPECT_TRUE(GenerateShardedFilenames("b/a@3", &shards));
  EXPECT_THAT(shards, ElementsAre("b/a-00000-of-00003", "b/a-00001-of-00003",
                                  "b/a-00002-of-00003"));
}

TEST(Filesystem, GenerateShardedFilenamesGCS) {
  std::vector<std::string> shards;
  EXPECT_TRUE(GenerateShardedFilenames("gs://my_bucket/b/a@3", &shards));
  EXPECT_THAT(shards, ElementsAre("gs://my_bucket/b/a-00000-of-00003",
                                  "gs://my_bucket/b/a-00001-of-00003",
                                  "gs://my_bucket/b/a-00002-of-00003"));
}

TEST(Filesystem, Match) {
  std::vector<std::string> paths;
  EXPECT_OK(file::Match(
      file::JoinPath(DataRootDirectory(),
                     "yggdrasil_decision_forests/test_data/dataset/"
                     "toy.tfe-tfrecord*"),
      &paths, file::Defaults()));
  EXPECT_THAT(
      paths, ElementsAre(
                 file::JoinPath(
                     DataRootDirectory(),
                     "yggdrasil_decision_forests/test_data/dataset/"
                     "toy.tfe-tfrecord-00000-of-00002"),
                 file::JoinPath(
                     DataRootDirectory(),
                     "yggdrasil_decision_forests/test_data/dataset/"
                     "toy.tfe-tfrecord-00001-of-00002")));
}

TEST(Filesystem, MatchMissingDirectory) {
  std::vector<std::string> paths;
  EXPECT_OK(file::Match(
      file::JoinPath(yggdrasil_decision_forests::test::TmpDirectory(),
                     "match_missing_directory", "*"),
      &paths, file::Defaults()));
  EXPECT_THAT(paths, IsEmpty());
}

TEST(Filesystem, FileExists) {
  const auto tmp_dir = yggdrasil_decision_forests::test::TmpDirectory();
  const auto file_path = JoinPath(tmp_dir, "file_exists.txt");
  EXPECT_OK(SetContent(file_path, "hello"));
  EXPECT_TRUE(FileExists(file_path).value());
  EXPECT_FALSE(FileExists(JoinPath(tmp_dir, "file_exists_missing")).value());
}

TEST(Filesystem, FileExistsPermissionDenied) {
#ifdef _WIN32
  GTEST_SKIP() << "Requires POSIX permissions";
#else
  const auto dir = JoinPath(yggdrasil_decision_forests::test::TmpDirectory(),
                            "file_exists_permission_denied");
  EXPECT_OK(RecursivelyCreateDir(dir, Defaults()));
  EXPECT_OK(SetContent(JoinPath(dir, "file.txt"), "hello"));
  ASSERT_EQ(chmod(dir.c_str(), 0), 0);
  const auto exists = FileExists(JoinPath(dir, "file.txt"));
  ASSERT_EQ(chmod(dir.c_str(), 0700), 0);
  if (exists.ok() && *exists) {
    GTEST_SKIP() << "The permissions are not enforced (e.g. root user)";
  }
  EXPECT_THAT(exists.status(), StatusIs(absl::StatusCode::kPermissionDenied));
#endif
}

TEST(Filesystem, FileIO) {
  auto tmp_dir = yggdrasil_decision_forests::test::TmpDirectory();
  auto file_path = JoinPath(tmp_dir, "my_file.txt");
  const std::string content = "hello world";
  auto output_handle = OpenOutputFile(file_path).value();
  EXPECT_OK(output_handle->Write(content));
  EXPECT_OK(output_handle->Close());

  auto input_handle = OpenInputFile(file_path).value();
  auto read_content = input_handle->ReadAll().value();
  EXPECT_OK(input_handle->Close());
  EXPECT_EQ(content, read_content);

  // Re-open the same file.
  EXPECT_OK(input_handle->Open(file_path));
  auto read_content_again = input_handle->ReadAll().value();
  EXPECT_OK(input_handle->Close());
  EXPECT_EQ(content, read_content_again);
}

TEST(Filesystem, Override) {
  auto file_path =
      JoinPath(yggdrasil_decision_forests::test::TmpDirectory(), "file.txt");
  EXPECT_OK(SetContent(file_path, "a"));
  EXPECT_EQ(GetContent(file_path).value(), "a");

  EXPECT_OK(SetContent(file_path, "b"));
  EXPECT_EQ(GetContent(file_path).value(), "b");
}

TEST(Filesystem, AppendContent) {
  const auto file_path =
      JoinPath(yggdrasil_decision_forests::test::TmpDirectory(), "append.txt");
  // Created by the first append.
  EXPECT_OK(AppendContent(file_path, "a,b\n"));
  EXPECT_EQ(GetContent(file_path).value(), "a,b\n");
  EXPECT_OK(AppendContent(file_path, "1,2\n"));
  EXPECT_OK(AppendContent(file_path, ""));
  EXPECT_OK(AppendContent(file_path, {}));
  EXPECT_OK(AppendContent(file_path, "3,4\n"));
  EXPECT_EQ(GetContent(file_path).value(), "a,b\n1,2\n3,4\n");
  // After a full write.
  EXPECT_OK(SetContent(file_path, "c\n"));
  EXPECT_OK(AppendContent(file_path, "5\n"));
  EXPECT_EQ(GetContent(file_path).value(), "c\n5\n");
}

TEST(Filesystem, LargeContent) {
  auto file_path =
      JoinPath(yggdrasil_decision_forests::test::TmpDirectory(), "file.txt");
  std::string content(1024 * 10 + 512 + 64, 0);
  for (int i = 0; i < content.size(); i++) {
    content[i] = i % 255;
  }
  EXPECT_OK(SetContent(file_path, content));
  EXPECT_EQ(GetContent(file_path).value(), content);
}

TEST(Filesystem, ReadExactly) {
  auto tmp_dir = yggdrasil_decision_forests::test::TmpDirectory();
  auto file_path = JoinPath(tmp_dir, "my_file.txt");

  const std::string content = "01234567";  // 8 bytes
  auto output_handle = OpenOutputFile(file_path).value();
  EXPECT_OK(output_handle->Write(content));
  EXPECT_OK(output_handle->Close());

  char buffer[1024];

  {
    auto input_handle = OpenInputFile(file_path).value();
    EXPECT_TRUE(input_handle->ReadExactly(buffer, 4).value());
    EXPECT_EQ(std::memcmp(buffer, "0123", 4), 0);
    EXPECT_TRUE(input_handle->ReadExactly(buffer, 4).value());
    EXPECT_EQ(std::memcmp(buffer, "4567", 4), 0);
    EXPECT_FALSE(input_handle->ReadExactly(buffer, 4).value());
    EXPECT_OK(input_handle->Close());
  }

  {
    auto input_handle = OpenInputFile(file_path).value();
    EXPECT_FALSE(input_handle->ReadExactly(buffer, 9).ok());
    EXPECT_OK(input_handle->Close());
  }
}

TEST(Filesystem, Seek) {
  const std::string file_path = JoinPath(
      yggdrasil_decision_forests::test::TmpDirectory(), "seek_file.txt");
  // Larger than the buffers of the streams.
  std::string content(3 << 20, 0);
  for (int i = 0; i < content.size(); i++) {
    content[i] = static_cast<char>((i * 7) % 251);
  }
  EXPECT_OK(SetContent(file_path, content));

  auto input_handle = OpenInputFile(file_path).value();
  std::string buffer(16, 0);
  // Forward, backward, within the buffered data, and back to the start.
  for (const int64_t offset : {int64_t{2} << 20, int64_t{100}, int64_t{101},
                               int64_t{(3 << 20) - 16}, int64_t{0}}) {
    SCOPED_TRACE(offset);
    EXPECT_OK(input_handle->Seek(offset));
    EXPECT_TRUE(input_handle->ReadExactly(buffer.data(), 16).value());
    EXPECT_EQ(buffer, content.substr(offset, 16));
  }
  // At and after the end of the file: nothing to read.
  EXPECT_OK(input_handle->Seek(content.size()));
  EXPECT_FALSE(input_handle->ReadExactly(buffer.data(), 16).value());
  EXPECT_OK(input_handle->Seek(content.size() + 100));
  EXPECT_EQ(input_handle->ReadUpTo(buffer.data(), 16).value(), 0);
  // Back from the end of the file.
  EXPECT_OK(input_handle->Seek(10));
  EXPECT_EQ(input_handle->ReadUpTo(buffer.data(), 4).value(), 4);
  EXPECT_EQ(buffer.substr(0, 4), content.substr(10, 4));
  EXPECT_FALSE(input_handle->Seek(-1).ok());
  EXPECT_OK(input_handle->Close());
}

TEST(Filesystem, FileIOHelper) {
  auto tmp_dir = yggdrasil_decision_forests::test::TmpDirectory();
  auto file_path = JoinPath(tmp_dir, "my_file.txt");
  const std::string content = "hello world";
  EXPECT_OK(SetContent(file_path, content));
  auto read_content = GetContent(file_path).value();
  EXPECT_EQ(content, read_content);
}

TEST(Filesystem, ProtoIO) {
  auto tmp_dir = yggdrasil_decision_forests::test::TmpDirectory();
  auto file_path = JoinPath(tmp_dir, "my_file.txt");
  yggdrasil_decision_forests::utils::proto::IntegerDistributionInt64 m1, m2;
  m1.set_sum(5);
  EXPECT_OK(SetBinaryProto(file_path, m1, file::Defaults()));
  EXPECT_OK(GetBinaryProto(file_path, &m2, file::Defaults()));
  EXPECT_EQ(m2.sum(), 5);
}

TEST(Filesystem, RecursivelyCreateDir) {
  auto tmp_dir = yggdrasil_decision_forests::test::TmpDirectory();
  EXPECT_OK(RecursivelyCreateDir(JoinPath(tmp_dir, "a", "b", "c"), Defaults()));
  EXPECT_OK(SetContent(JoinPath(tmp_dir, "a", "b", "c", "d.txt"), "hello"));
}

TEST(Filesystem, RecursivelyDelete) {
  const auto tmp_dir = yggdrasil_decision_forests::test::TmpDirectory();
  // A non-empty directory with a sub-directory.
  const auto dir = JoinPath(tmp_dir, "recursively_delete");
  EXPECT_OK(RecursivelyCreateDir(JoinPath(dir, "a", "b"), Defaults()));
  EXPECT_OK(SetContent(JoinPath(dir, "file.txt"), "hello"));
  EXPECT_OK(SetContent(JoinPath(dir, "a", "b", "file.txt"), "hello"));
  EXPECT_OK(RecursivelyDelete(dir, Defaults()));
  EXPECT_FALSE(FileExists(dir).value());

  // A file.
  const auto file_path = JoinPath(tmp_dir, "recursively_delete.txt");
  EXPECT_OK(SetContent(file_path, "hello"));
  EXPECT_OK(RecursivelyDelete(file_path, Defaults()));
  EXPECT_FALSE(FileExists(file_path).value());

  // A missing path.
  EXPECT_THAT(RecursivelyDelete(file_path, Defaults()),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(Filesystem, Rename) {
  auto tmp_dir = yggdrasil_decision_forests::test::TmpDirectory();
  auto file_a = JoinPath(tmp_dir, "a.txt");
  auto file_b = JoinPath(tmp_dir, "b.txt");
  const std::string content = "hello world";
  EXPECT_OK(SetContent(file_a, content));
  EXPECT_OK(Rename(file_a, file_b, Defaults()));
  auto read_content = GetContent(file_b).value();
  EXPECT_EQ(content, read_content);
}

TEST(Filesystem, RenameDoesNotReplace) {
  const auto tmp_dir = yggdrasil_decision_forests::test::TmpDirectory();
  const auto file_a = JoinPath(tmp_dir, "rename_a.txt");
  const auto file_b = JoinPath(tmp_dir, "rename_b.txt");
  EXPECT_OK(SetContent(file_a, "a"));
  EXPECT_OK(SetContent(file_b, "b"));
  EXPECT_THAT(Rename(file_a, file_b, Defaults()),
              StatusIs(absl::StatusCode::kAlreadyExists));
  EXPECT_EQ(GetContent(file_a).value(), "a");
  EXPECT_EQ(GetContent(file_b).value(), "b");
}

TEST(Filesystem, Basename) {
  EXPECT_EQ(GetBasename("file"), "file");
  EXPECT_EQ(GetBasename("file.txt"), "file.txt");
  EXPECT_EQ(GetBasename(""), "");
  EXPECT_EQ(GetBasename(file::JoinPath("dir", "file")), "file");
  EXPECT_EQ(GetBasename(file::JoinPath("dir", "file.txt")), "file.txt");
  std::string dir_with_subdir = file::JoinPath("dir", "subdir");
  EXPECT_EQ(GetBasename(file::JoinPath(dir_with_subdir, "file")), "file");
  EXPECT_EQ(GetBasename(file::JoinPath(dir_with_subdir, "file.txt")),
            "file.txt");
  EXPECT_EQ(GetBasename("gs://my_bucket/file.txt"), "file.txt");
  EXPECT_EQ(GetBasename("gs://my_bucket/dir/dir/file.txt"), "file.txt");
}

TEST(Filesystem, Dirname) {
  EXPECT_EQ(GetDirname("file"), "");
  EXPECT_EQ(GetDirname("file.txt"), "");
  EXPECT_EQ(GetDirname(""), "");
  EXPECT_EQ(GetDirname(file::JoinPath("dir", "file")), "dir");
  EXPECT_EQ(GetDirname(file::JoinPath("a", "b", "file")),
            file::JoinPath("a", "b"));
  EXPECT_EQ(GetDirname("gs://my_bucket/file.txt"), "gs://my_bucket");
  EXPECT_EQ(GetDirname("gs://my_bucket/dir/dir/file.txt"),
            "gs://my_bucket/dir/dir");
}

}  // namespace
}  // namespace file

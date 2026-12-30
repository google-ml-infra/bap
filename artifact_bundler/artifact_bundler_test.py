# Copyright 2026 Google LLC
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

"""Tests for the Artifact Bundler library."""

import json
import logging
import sys
from pathlib import Path
from unittest import mock
import pytest
from protovalidate import ValidationError
from artifact_bundler import artifact_bundler_lib
from bap_proto import benchmark_job_pb2
from bap_proto.common import environment_config_pb2


# --- Helper Functions ---


def create_shard(
  root_dir: Path, shard_name: str, filename: str, content: dict | list | str
) -> Path:
  """Creates a shard directory and a file within it.

  Args:
      root_dir: The root directory to create the shard in.
      shard_name: The name of the shard directory.
      filename: The name of the file to create.
      content: The content to write (dict/list for JSON, str for text).

  Returns:
      The path to the created shard directory.
  """
  shard_path = root_dir / shard_name
  shard_path.mkdir(parents=True, exist_ok=True)
  file_path = shard_path / filename

  if isinstance(content, (dict, list)):
    with open(file_path, "w") as f:
      json.dump(content, f)
  else:
    file_path.write_text(content)

  return shard_path


# --- Tests for Matrix Parsing & Validation ---


@mock.patch("artifact_bundler.artifact_bundler_lib.validate")
def test_parse_matrix_success(_mock_validate, tmp_path: Path):
  """Test parsing a valid matrix JSON file."""
  matrix_data = [
    {
      "benchmark_name": "bert",
      "config_id": "bert-gpu",
      "environment_config": {
        "id": "gpu",
        "runner_label": "linux-gpu",
        "container_image": "gcr.io/gpu-image",
      },
    },
    {
      "benchmark_name": "resnet",
      "config_id": "resnet-tpu",
      "environment_config": {
        "id": "tpu",
        "runner_label": "linux-tpu",
        "container_image": "gcr.io/tpu-image",
      },
      "ab_test_group": "BASELINE",
    },
  ]
  p = tmp_path / "matrix.json"
  p.write_text(json.dumps(matrix_data))

  jobs = artifact_bundler_lib._parse_and_validate_matrix(p)

  assert len(jobs) == 2
  assert jobs[0].benchmark_name == "bert"
  assert jobs[0].environment_config.id == "gpu"
  assert jobs[1].benchmark_name == "resnet"
  assert jobs[1].environment_config.id == "tpu"
  assert benchmark_job_pb2.AbTestGroup.Name(jobs[1].ab_test_group) == "BASELINE"


def test_parse_matrix_invalid_json(tmp_path: Path):
  """Test that malformed JSON raises a ValueError."""
  p = tmp_path / "matrix.json"
  p.write_text("{ incomplete json")

  with pytest.raises(ValueError, match="Failed to parse JSON"):
    artifact_bundler_lib._parse_and_validate_matrix(p)


def test_parse_matrix_missing_file(tmp_path: Path):
  """Test that a missing matrix file raises a FileNotFoundError."""
  p = tmp_path / "non_existent.json"

  with pytest.raises(FileNotFoundError, match="matrix.json missing"):
    artifact_bundler_lib._parse_and_validate_matrix(p)


@mock.patch("artifact_bundler.artifact_bundler_lib.validate")
def test_parse_matrix_validation_error(mock_validate, tmp_path: Path):
  """Test that protovalidate errors are caught and raised as ValueError."""
  # Mock validate to raise a ValidationError
  mock_validate.side_effect = ValidationError("Mocked error msg", [])

  p = tmp_path / "matrix.json"
  p.write_text(json.dumps([{"benchmark_name": "bad_job"}]))

  with pytest.raises(ValueError, match="Validation failed"):
    artifact_bundler_lib._parse_and_validate_matrix(p)


def test_parse_matrix_empty_list(tmp_path: Path):
  """Test that an empty JSON list returns no jobs."""
  p = tmp_path / "matrix.json"
  p.write_text("[]")

  assert artifact_bundler_lib._parse_and_validate_matrix(p) == []


@pytest.mark.parametrize(
  "invalid_payload",
  [
    {},
    "not-a-list",
    42,
    True,
    None,
  ],
)
def test_parse_matrix_non_list_json(tmp_path: Path, invalid_payload):
  """Test that non-list JSON root values raise a ValueError."""
  p = tmp_path / "matrix.json"
  p.write_text(json.dumps(invalid_payload))

  with pytest.raises(ValueError, match="expected a JSON list"):
    artifact_bundler_lib._parse_and_validate_matrix(p)


@pytest.mark.parametrize("invalid_entry", [123, "bad", None, ["nested"]])
def test_parse_matrix_non_object_entry(tmp_path: Path, invalid_entry):
  """Test that non-object entries in the matrix list raise a ValueError."""
  p = tmp_path / "matrix.json"
  p.write_text(json.dumps([invalid_entry]))

  with pytest.raises(ValueError, match="must be a JSON object"):
    artifact_bundler_lib._parse_and_validate_matrix(p)


def test_parse_matrix_real_validation_success(tmp_path: Path):
  """Test parsing and real protovalidate checks on a complete BenchmarkJob."""
  matrix_data = [
    {
      "config_id": "gemm_h100",
      "workflow_type": "PRESUBMIT",
      "benchmark_name": "gemm",
      "description": "Matrix multiply microbenchmark",
      "owner": "perf-team",
      "workload": {"action": "./ml_actions/actions/workload_executors/bazel"},
      "environment_config": {
        "id": "h100",
        "runner_label": "linux-gpu",
        "container_image": "gcr.io/testing/gpu-container",
      },
      "ab_test_group": "COLOCATED",
      "baseline_ref": "main",
      "experiment_ref": "feature",
    }
  ]
  p = tmp_path / "matrix.json"
  p.write_text(json.dumps(matrix_data))

  jobs = artifact_bundler_lib._parse_and_validate_matrix(p)

  assert len(jobs) == 1
  assert jobs[0].config_id == "gemm_h100"
  assert jobs[0].ab_test_group == benchmark_job_pb2.AbTestGroup.COLOCATED


def test_parse_matrix_real_validation_error(tmp_path: Path):
  """Test that real protovalidate failures raise ValueError with details."""
  p = tmp_path / "matrix.json"
  p.write_text(json.dumps([{"benchmark_name": "bad_job"}]))

  with pytest.raises(ValueError, match="Validation failed for matrix entry #0"):
    artifact_bundler_lib._parse_and_validate_matrix(p)


# --- Tests for Root Artifacts ---


def test_move_root_artifacts_success(tmp_path: Path):
  """Test moving matrix and report files successfully."""
  raw_dir = tmp_path / "raw"
  final_dir = tmp_path / "final"
  final_dir.mkdir()
  job_id = "123"

  # Setup artifacts
  create_shard(raw_dir, f"shard-matrix-{job_id}", "matrix.json", {})
  create_shard(raw_dir, f"shard-ab-report-{job_id}", "benchmark_report.md", "# Report")

  artifact_bundler_lib.move_root_artifacts(raw_dir, final_dir, job_id)

  assert (final_dir / "matrix.json").exists()
  assert (final_dir / "benchmark_report.md").exists()


def test_move_root_artifacts_missing_matrix(tmp_path: Path):
  """Test that missing matrix shard raises FileNotFoundError."""
  raw_dir = tmp_path / "raw"
  raw_dir.mkdir()
  final_dir = tmp_path / "final"
  job_id = "123"

  # Missing matrix shard completely
  with pytest.raises(FileNotFoundError, match="Matrix artifact"):
    artifact_bundler_lib.move_root_artifacts(raw_dir, final_dir, job_id)


def test_move_root_artifacts_missing_report(tmp_path: Path, caplog):
  """Test that missing report is optional and handled gracefully."""
  raw_dir = tmp_path / "raw"
  final_dir = tmp_path / "final"
  final_dir.mkdir()
  job_id = "123"

  # Only create matrix
  create_shard(raw_dir, f"shard-matrix-{job_id}", "matrix.json", {})

  with caplog.at_level(logging.INFO):
    artifact_bundler_lib.move_root_artifacts(raw_dir, final_dir, job_id)

  assert (final_dir / "matrix.json").exists()
  assert not (final_dir / "benchmark_report.md").exists()

  assert "No report artifact found" in caplog.text


def test_move_root_artifacts_missing_matrix_file_in_shard(tmp_path: Path):
  """Test that an existing matrix shard without matrix.json raises FileNotFoundError."""
  raw_dir = tmp_path / "raw"
  final_dir = tmp_path / "final"
  job_id = "123"

  (raw_dir / f"shard-matrix-{job_id}").mkdir(parents=True)

  with pytest.raises(FileNotFoundError, match="matrix.json"):
    artifact_bundler_lib.move_root_artifacts(raw_dir, final_dir, job_id)


def test_move_root_artifacts_glob_chars_in_job_id(tmp_path: Path):
  """Test that glob metacharacters in job_id are treated literally."""
  raw_dir = tmp_path / "raw"
  final_dir = tmp_path / "final"
  job_id = "run-*?[1]"

  create_shard(raw_dir, f"shard-matrix-{job_id}", "matrix.json", [{"id": "target"}])
  create_shard(
    raw_dir, f"shard-ab-report-{job_id}", "benchmark_report.md", "# Target Report"
  )
  # Decoys that would match glob pattern 'run-*?[1]' if globbing were used
  decoy_matrix = create_shard(
    raw_dir, "shard-matrix-run-X1", "matrix.json", [{"id": "decoy"}]
  )
  decoy_report = create_shard(
    raw_dir, "shard-ab-report-run-X1", "benchmark_report.md", "# Decoy Report"
  )

  artifact_bundler_lib.move_root_artifacts(raw_dir, final_dir, job_id)

  assert json.loads((final_dir / "matrix.json").read_text()) == [{"id": "target"}]
  assert (final_dir / "benchmark_report.md").read_text() == "# Target Report"
  assert (decoy_matrix / "matrix.json").exists()
  assert (decoy_report / "benchmark_report.md").exists()


def test_move_root_artifacts_glob_wildcard_does_not_match_other_job(tmp_path: Path):
  """Test that job_id='*' does not match unrelated shard directories."""
  raw_dir = tmp_path / "raw"
  final_dir = tmp_path / "final"

  create_shard(raw_dir, "shard-matrix-123", "matrix.json", [])

  with pytest.raises(FileNotFoundError, match="Matrix artifact"):
    artifact_bundler_lib.move_root_artifacts(raw_dir, final_dir, "*")


def test_move_root_artifacts_path_traversal_job_id(tmp_path: Path):
  """Test that path traversal in job_id is rejected."""
  raw_dir = tmp_path / "raw"
  raw_dir.mkdir()
  final_dir = tmp_path / "final"

  with pytest.raises(ValueError, match="resolves outside"):
    artifact_bundler_lib.move_root_artifacts(raw_dir, final_dir, "x/../../escape")


# --- Tests for Benchmark Processing ---


@mock.patch("artifact_bundler.artifact_bundler_lib._parse_and_validate_matrix")
def test_process_benchmarks_standard(mock_parse, tmp_path: Path):
  """Test processing a standard single-run benchmark."""
  raw_dir = tmp_path / "raw"
  final_dir = tmp_path / "final"
  job_id = "123"

  # Mock matrix return
  job = benchmark_job_pb2.BenchmarkJob(
    benchmark_name="bert",
    config_id="bert-gpu",
    environment_config=environment_config_pb2.EnvironmentConfig(
      id="gpu", runner_label="linux-gpu", container_image="gcr.io/testing/gpu-container"
    ),
  )
  mock_parse.return_value = [job]

  # Create temp artifact files
  suffix = f"bert-gpu-{job_id}"
  create_shard(raw_dir, f"shard-workload-artifacts-{suffix}", "log.txt", "logs")
  create_shard(
    raw_dir, f"shard-benchmark-result-{suffix}", "benchmark_result.json", {"score": 99}
  )

  artifact_bundler_lib.process_benchmarks(raw_dir, final_dir, job_id)

  target_dir = final_dir / "bert" / "gpu" / "single_run"
  assert target_dir.exists()
  assert (target_dir / "benchmark_result.json").exists()
  assert (target_dir / "workload_artifacts" / "log.txt").exists()


@mock.patch("artifact_bundler.artifact_bundler_lib._parse_and_validate_matrix")
def test_process_benchmarks_ab_mode(mock_parse, tmp_path: Path):
  """Test processing an A/B benchmark (experiment group)."""
  raw_dir = tmp_path / "raw"
  final_dir = tmp_path / "final"
  job_id = "123"

  # Mock matrix return
  job = benchmark_job_pb2.BenchmarkJob(
    benchmark_name="resnet",
    config_id="resnet-tpu",
    environment_config=environment_config_pb2.EnvironmentConfig(
      id="tpu", runner_label="linux-tpu", container_image="gcr.io/testing/tpu-container"
    ),
    ab_test_group="EXPERIMENT",
  )
  mock_parse.return_value = [job]

  # Create temp artifact files
  suffix = f"resnet-tpu-EXPERIMENT-{job_id}"
  create_shard(
    raw_dir, f"shard-benchmark-result-{suffix}", "benchmark_result.json", {"score": 100}
  )

  artifact_bundler_lib.process_benchmarks(raw_dir, final_dir, job_id)

  target_dir = final_dir / "resnet" / "tpu" / "EXPERIMENT"
  assert target_dir.exists()
  assert (target_dir / "benchmark_result.json").exists()


@mock.patch("artifact_bundler.artifact_bundler_lib._parse_and_validate_matrix")
def test_process_benchmarks_colocated_mode(mock_parse, tmp_path: Path):
  """Test processing a COLOCATED A/B job bundles both BASELINE and EXPERIMENT shards."""
  raw_dir = tmp_path / "raw"
  final_dir = tmp_path / "final"
  job_id = "123"

  job = benchmark_job_pb2.BenchmarkJob(
    benchmark_name="gemm",
    config_id="gemm-h100",
    environment_config=environment_config_pb2.EnvironmentConfig(
      id="h100",
      runner_label="linux-gpu",
      container_image="gcr.io/testing/gpu-container",
    ),
    ab_test_group=benchmark_job_pb2.AbTestGroup.COLOCATED,
  )
  mock_parse.return_value = [job]

  base_suffix = f"gemm-h100-BASELINE-{job_id}"
  exp_suffix = f"gemm-h100-EXPERIMENT-{job_id}"
  create_shard(
    raw_dir,
    f"shard-benchmark-result-{base_suffix}",
    "benchmark_result.json",
    {"score": 10},
  )
  create_shard(
    raw_dir, f"shard-workload-artifacts-{base_suffix}", "baseline.log", "base logs"
  )
  create_shard(
    raw_dir,
    f"shard-benchmark-result-{exp_suffix}",
    "benchmark_result.json",
    {"score": 12},
  )
  create_shard(
    raw_dir, f"shard-workload-artifacts-{exp_suffix}", "experiment.log", "exp logs"
  )

  artifact_bundler_lib.process_benchmarks(raw_dir, final_dir, job_id)

  base_dir = final_dir / "gemm" / "h100" / "BASELINE"
  exp_dir = final_dir / "gemm" / "h100" / "EXPERIMENT"
  assert json.loads((base_dir / "benchmark_result.json").read_text()) == {"score": 10}
  assert (base_dir / "workload_artifacts" / "baseline.log").read_text() == "base logs"
  assert json.loads((exp_dir / "benchmark_result.json").read_text()) == {"score": 12}
  assert (exp_dir / "workload_artifacts" / "experiment.log").read_text() == "exp logs"
  assert not (final_dir / "gemm" / "h100" / "COLOCATED").exists()


@mock.patch("artifact_bundler.artifact_bundler_lib._parse_and_validate_matrix")
def test_process_benchmarks_colocated_partial_shards(mock_parse, tmp_path: Path):
  """Test COLOCATED bundling succeeds even if one group's shards are absent."""
  raw_dir = tmp_path / "raw"
  final_dir = tmp_path / "final"
  job_id = "123"

  job = benchmark_job_pb2.BenchmarkJob(
    benchmark_name="gemm",
    config_id="gemm-h100",
    environment_config=environment_config_pb2.EnvironmentConfig(
      id="h100",
      runner_label="linux-gpu",
      container_image="gcr.io/testing/gpu-container",
    ),
    ab_test_group=benchmark_job_pb2.AbTestGroup.COLOCATED,
  )
  mock_parse.return_value = [job]

  exp_suffix = f"gemm-h100-EXPERIMENT-{job_id}"
  create_shard(
    raw_dir,
    f"shard-benchmark-result-{exp_suffix}",
    "benchmark_result.json",
    {"score": 12},
  )

  artifact_bundler_lib.process_benchmarks(raw_dir, final_dir, job_id)

  assert (final_dir / "gemm" / "h100" / "BASELINE").is_dir()
  assert not (
    final_dir / "gemm" / "h100" / "BASELINE" / "benchmark_result.json"
  ).exists()
  assert json.loads(
    (final_dir / "gemm" / "h100" / "EXPERIMENT" / "benchmark_result.json").read_text()
  ) == {"score": 12}


@mock.patch("artifact_bundler.artifact_bundler_lib._parse_and_validate_matrix")
def test_process_benchmarks_glob_chars_in_job_id(mock_parse, tmp_path: Path):
  """Test process_benchmarks treats glob metacharacters in job_id literally."""
  raw_dir = tmp_path / "raw"
  final_dir = tmp_path / "final"
  job_id = "run-*?[1]"

  job = benchmark_job_pb2.BenchmarkJob(
    benchmark_name="bert",
    config_id="bert-gpu",
    environment_config=environment_config_pb2.EnvironmentConfig(
      id="gpu",
      runner_label="linux-gpu",
      container_image="gcr.io/testing/gpu-container",
    ),
  )
  mock_parse.return_value = [job]

  create_shard(
    raw_dir,
    f"shard-benchmark-result-bert-gpu-{job_id}",
    "benchmark_result.json",
    {"score": 77},
  )
  decoy = create_shard(
    raw_dir,
    "shard-benchmark-result-bert-gpu-run-X1",
    "benchmark_result.json",
    {"score": 0},
  )

  artifact_bundler_lib.process_benchmarks(raw_dir, final_dir, job_id)

  assert json.loads(
    (final_dir / "bert" / "gpu" / "single_run" / "benchmark_result.json").read_text()
  ) == {"score": 77}
  assert (decoy / "benchmark_result.json").exists()


@pytest.mark.parametrize(
  "benchmark_name,env_id",
  [
    ("../../evil", "gpu"),
    ("/tmp/evil", "gpu"),
    ("bert", "../../../evil"),
    ("bert", "/tmp/evil"),
    ("..", "gpu"),
  ],
)
@mock.patch("artifact_bundler.artifact_bundler_lib._parse_and_validate_matrix")
def test_process_benchmarks_rejects_path_traversal(
  mock_parse, tmp_path: Path, benchmark_name: str, env_id: str
):
  """Test that dest_dir resolving outside final_dir raises ValueError."""
  raw_dir = tmp_path / "raw"
  raw_dir.mkdir()
  final_dir = tmp_path / "final"
  final_dir.mkdir()
  job_id = "123"

  job = benchmark_job_pb2.BenchmarkJob(
    benchmark_name=benchmark_name,
    config_id="bert-gpu",
    environment_config=environment_config_pb2.EnvironmentConfig(
      id=env_id,
      runner_label="linux-gpu",
      container_image="gcr.io/testing/gpu-container",
    ),
  )
  mock_parse.return_value = [job]

  with pytest.raises(ValueError, match="resolves outside"):
    artifact_bundler_lib.process_benchmarks(raw_dir, final_dir, job_id)

  assert not (tmp_path / "evil").exists()


def test_end_to_end_bundling_colocated_and_standard(tmp_path: Path):
  """Test full move_root_artifacts + process_benchmarks flow without mocks."""
  raw_dir = tmp_path / "raw"
  final_dir = tmp_path / "final"
  final_dir.mkdir()
  job_id = "e2e-[1]*"

  matrix_data = [
    {
      "config_id": "bert_cpu",
      "workflow_type": "POSTSUBMIT",
      "benchmark_name": "bert",
      "description": "BERT benchmark",
      "owner": "ml-team",
      "workload": {"action": "./ml_actions/actions/workload_executors/python"},
      "environment_config": {
        "id": "cpu",
        "runner_label": "linux-cpu",
        "container_image": "gcr.io/testing/cpu-container",
      },
    },
    {
      "config_id": "gemm_h100",
      "workflow_type": "PRESUBMIT",
      "benchmark_name": "gemm",
      "description": "GEMM colocated A/B benchmark",
      "owner": "ml-team",
      "workload": {"action": "./ml_actions/actions/workload_executors/bazel"},
      "environment_config": {
        "id": "h100",
        "runner_label": "linux-gpu",
        "container_image": "gcr.io/testing/gpu-container",
      },
      "ab_test_group": "COLOCATED",
      "baseline_ref": "main",
      "experiment_ref": "pr-branch",
    },
  ]

  create_shard(raw_dir, f"shard-matrix-{job_id}", "matrix.json", matrix_data)
  create_shard(
    raw_dir, f"shard-ab-report-{job_id}", "benchmark_report.md", "# A/B Report"
  )
  create_shard(
    raw_dir,
    f"shard-benchmark-result-bert_cpu-{job_id}",
    "benchmark_result.json",
    {"status": "ok"},
  )
  create_shard(
    raw_dir,
    f"shard-benchmark-result-gemm_h100-BASELINE-{job_id}",
    "benchmark_result.json",
    {"latency": 10.0},
  )
  create_shard(
    raw_dir,
    f"shard-workload-artifacts-gemm_h100-BASELINE-{job_id}",
    "trace.json",
    "{}",
  )
  create_shard(
    raw_dir,
    f"shard-benchmark-result-gemm_h100-EXPERIMENT-{job_id}",
    "benchmark_result.json",
    {"latency": 9.5},
  )
  create_shard(
    raw_dir,
    f"shard-workload-artifacts-gemm_h100-EXPERIMENT-{job_id}",
    "trace.json",
    "{}",
  )

  artifact_bundler_lib.move_root_artifacts(raw_dir, final_dir, job_id)
  artifact_bundler_lib.process_benchmarks(raw_dir, final_dir, job_id)

  assert (final_dir / "matrix.json").is_file()
  assert (final_dir / "benchmark_report.md").read_text() == "# A/B Report"
  assert json.loads(
    (final_dir / "bert" / "cpu" / "single_run" / "benchmark_result.json").read_text()
  ) == {"status": "ok"}
  assert json.loads(
    (final_dir / "gemm" / "h100" / "BASELINE" / "benchmark_result.json").read_text()
  ) == {"latency": 10.0}
  assert (
    final_dir / "gemm" / "h100" / "BASELINE" / "workload_artifacts" / "trace.json"
  ).is_file()
  assert json.loads(
    (final_dir / "gemm" / "h100" / "EXPERIMENT" / "benchmark_result.json").read_text()
  ) == {"latency": 9.5}
  assert (
    final_dir / "gemm" / "h100" / "EXPERIMENT" / "workload_artifacts" / "trace.json"
  ).is_file()


if __name__ == "__main__":
  sys.exit(pytest.main(sys.argv))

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

"""Tests for the A/B Analyzer library."""

import json
from pathlib import Path
from collections.abc import Mapping
import sys
from unittest.mock import patch
import pytest
from google.protobuf import json_format
from google.protobuf import wrappers_pb2
from ab_analyzer import ab_analyzer
from ab_analyzer import ab_analyzer_lib
from bap_proto import benchmark_job_pb2
from bap_proto import benchmark_result_pb2
from bap_proto.common import metric_pb2
from bap_proto.common import run_status_pb2

# --- Helper Functions ---


def make_result(
  config_id: str,
  metrics_dict: Mapping[str, Mapping[metric_pb2.Stat, float]],
  commit_sha: str = "",
  run_status: run_status_pb2.RunStatus | None = None,
) -> benchmark_result_pb2.BenchmarkResult:
  """Creates a BenchmarkResult proto from a dictionary of metrics.

  Args:
      config_id: The configuration ID for the benchmark result.
      metrics_dict: A nested mapping of {metric_name: {stat_enum: value}}.
      commit_sha: Optional commit SHA to include in the result.
      run_status: Optional RunStatus enum value for the result.

  Returns:
      A populated BenchmarkResult protobuf.
  """
  res = benchmark_result_pb2.BenchmarkResult(config_id=config_id)
  if commit_sha:
    res.commit_sha = commit_sha
  if run_status is not None:
    res.run_status = run_status
  for name, stats in metrics_dict.items():
    for stat_enum, val in stats.items():
      res.stats.append(
        benchmark_result_pb2.ComputedStat(
          metric_name=name, stat=stat_enum, value=wrappers_pb2.DoubleValue(value=val)
        )
      )
  return res


def make_job_with_spec(
  config_id: str,
  metric_spec: metric_pb2.MetricSpec,
  stat: metric_pb2.Stat,
  threshold: float | None = None,
  direction: metric_pb2.ImprovementDirection | None = None,
  ab_test_group: benchmark_job_pb2.AbTestGroup | None = None,
):
  """Creates a BenchmarkJob proto with specific threshold config.

  Args:
      config_id: The unique identifier for the benchmark job.
      metric_spec: The MetricSpec proto (with name or pattern set).
      stat: The statistic to track (e.g., metric_pb2.Stat.MEAN).
      threshold: Optional regression threshold (e.g., 0.05 for 5%).
      direction: Optional improvement direction (e.g., SMALLER_IS_BETTER).
      ab_test_group: Optional A/B test group for the job.

  Returns:
      A BenchmarkJob protobuf configured with the specified metric and comparison specs.
  """
  job = benchmark_job_pb2.BenchmarkJob(config_id=config_id)
  if ab_test_group is not None:
    job.ab_test_group = ab_test_group

  # Create StatSpec
  stat_spec = metric_pb2.StatSpec(stat=stat)
  if threshold is not None or direction is not None:
    comp = metric_pb2.ComparisonSpec()
    if threshold is not None:
      comp.threshold.value = threshold
    if direction is not None:
      comp.improvement_direction = direction
    stat_spec.comparison.CopyFrom(comp)

  spec = metric_pb2.MetricSpec()
  spec.CopyFrom(metric_spec)
  if not spec.unit:
    spec.unit = "ms"
  spec.stats.append(stat_spec)

  job.metrics.append(spec)
  return job


# --- Tests for File Loading ---


def test_load_results_parsing(tmp_path: Path, subtests) -> None:
  """Tests that directory names are correctly parsed into Config ID and Mode."""

  # Case 1: Happy path
  # Config: BERT-LARGE, Mode: BASELINE, JobID: 123
  dir1 = tmp_path / "shard-benchmark-result-BERT-LARGE-BASELINE-123"
  dir1.mkdir()
  p1 = dir1 / "benchmark_result.json"
  p1.write_text(json.dumps({"benchmark_name": "BERT-LARGE"}))

  # Case 2: Config ID contains the word "BASELINE"
  # Config: MY-BASELINE-MODEL, Mode: EXPERIMENT, JobID: abc
  dir2 = tmp_path / "shard-benchmark-result-MY-BASELINE-MODEL-EXPERIMENT-abc"
  dir2.mkdir()
  p2 = dir2 / "benchmark_result.json"
  p2.write_text(json.dumps({"benchmark_name": "MY-BASELINE-MODEL"}))

  # Run the loader
  results = ab_analyzer_lib.load_results(tmp_path)

  # Verify case 1
  with subtests.test(msg="BERT-LARGE"):
    assert "BERT-LARGE" in results
    assert benchmark_job_pb2.AbTestGroup.BASELINE in results["BERT-LARGE"]

  # Verify case 2
  with subtests.test(msg="MY-BASELINE-MODEL"):
    assert "MY-BASELINE-MODEL" in results
    assert benchmark_job_pb2.AbTestGroup.EXPERIMENT in results["MY-BASELINE-MODEL"]
    assert benchmark_job_pb2.AbTestGroup.BASELINE not in results["MY-BASELINE-MODEL"]


# --- Tests for Comparison Config Logic ---


def test_get_comparison_config_defaults():
  """Test fallback to defaults when config is missing."""
  matrix = {}
  threshold, direction = ab_analyzer_lib._get_comparison_config(
    matrix, "foo", "bar", metric_pb2.Stat.MEAN
  )

  assert threshold == 0.05
  assert direction == metric_pb2.ImprovementDirection.LESS


def test_get_comparison_config_specific():
  """Test retrieving specific thresholds from matrix map."""
  job = make_job_with_spec(
    "my_model",
    metric_pb2.MetricSpec(name="accuracy"),
    metric_pb2.Stat.MEAN,
    threshold=0.01,
    direction=metric_pb2.ImprovementDirection.GREATER,
  )
  matrix = {"my_model": job}

  threshold, direction = ab_analyzer_lib._get_comparison_config(
    matrix, "my_model", "accuracy", metric_pb2.Stat.MEAN
  )

  assert threshold == 0.01
  assert direction == metric_pb2.ImprovementDirection.GREATER


def test_get_comparison_config_pattern():
  """Test retrieving thresholds when MetricSpec uses a regex pattern."""
  job = make_job_with_spec(
    "my_model",
    metric_pb2.MetricSpec(pattern=r"torch_tpu/.*/throughput"),
    metric_pb2.Stat.MEDIAN,
    threshold=0.10,
    direction=metric_pb2.ImprovementDirection.GREATER,
  )
  matrix = {"my_model": job}

  threshold, direction = ab_analyzer_lib._get_comparison_config(
    matrix, "my_model", "torch_tpu/resnet50/throughput", metric_pb2.Stat.MEDIAN
  )

  assert threshold == 0.10
  assert direction == metric_pb2.ImprovementDirection.GREATER


# --- Tests for Report Generation ---


def test_generate_report_pass():
  """Test a clean pass case (LESS is better, value decreased)."""
  # Baseline=100, Experiment=99 (1% improvement)
  base = make_result("test", {"latency": {metric_pb2.Stat.MEAN: 100.0}}, "sha1")
  exp = make_result("test", {"latency": {metric_pb2.Stat.MEAN: 99.0}}, "sha2")

  results = {
    "test": {
      benchmark_job_pb2.AbTestGroup.BASELINE: base,
      benchmark_job_pb2.AbTestGroup.EXPERIMENT: exp,
    }
  }
  matrix = {}  # Defaults: 5% threshold, LESS

  report, success = ab_analyzer_lib.generate_report(
    results, matrix, "http://repo", "TestFlow"
  )

  assert success
  assert "PASS" in report
  assert "**Global Status:** 🟢 PASS" in report


def test_generate_report_fail_latency():
  """Test regression in latency (LESS is better, value increased > 5%)."""
  # Baseline=100, Experiment=110 (10% regression)
  base = make_result("test", {"latency": {metric_pb2.Stat.P99: 100.0}}, "sha1")
  exp = make_result("test", {"latency": {metric_pb2.Stat.P99: 110.0}}, "sha2")

  results = {
    "test": {
      benchmark_job_pb2.AbTestGroup.BASELINE: base,
      benchmark_job_pb2.AbTestGroup.EXPERIMENT: exp,
    }
  }
  matrix = {}  # Defaults: 5% threshold, LESS

  report, success = ab_analyzer_lib.generate_report(
    results, matrix, "http://repo", "TestFlow"
  )

  assert not success
  assert "REGRESSION" in report
  assert "**Global Status:** 🔴 FAIL" in report


def test_generate_report_fail_accuracy():
  """Test regression in accuracy (GREATER is better, value decreased)."""
  # Baseline=0.90, Experiment=0.80
  base = make_result("test", {"accuracy": {metric_pb2.Stat.MEAN: 0.90}}, "sha1")
  exp = make_result("test", {"accuracy": {metric_pb2.Stat.MEAN: 0.80}}, "sha2")

  results = {
    "test": {
      benchmark_job_pb2.AbTestGroup.BASELINE: base,
      benchmark_job_pb2.AbTestGroup.EXPERIMENT: exp,
    }
  }
  job = make_job_with_spec(
    "test",
    metric_pb2.MetricSpec(name="accuracy"),
    metric_pb2.Stat.MEAN,
    direction=metric_pb2.ImprovementDirection.GREATER,
  )
  matrix = {"test": job}

  report, success = ab_analyzer_lib.generate_report(
    results, matrix, "http://repo", "TestFlow"
  )

  assert not success
  assert "REGRESSION" in report


def test_generate_report_undetermined():
  """Test the zero-baseline edge case (Undetermined)."""
  # Baseline=0, Experiment=1
  base = make_result("test", {"errors": {metric_pb2.Stat.MEAN: 0.0}}, "sha1")
  exp = make_result("test", {"errors": {metric_pb2.Stat.MEAN: 1.0}}, "sha2")

  results = {
    "test": {
      benchmark_job_pb2.AbTestGroup.BASELINE: base,
      benchmark_job_pb2.AbTestGroup.EXPERIMENT: exp,
    }
  }
  matrix = {}

  report, success = ab_analyzer_lib.generate_report(
    results, matrix, "http://repo", "TestFlow"
  )

  # Should warn but not fail
  assert success
  assert "UNDETERMINED" in report
  assert "∞" in report


def test_missing_experiment_fails():
  """Test that missing experiment data causes a global FAIL."""
  base = make_result("broken_exp", {"latency": {metric_pb2.Stat.MEAN: 100.0}}, "sha1")
  results = {
    "broken_exp": {
      benchmark_job_pb2.AbTestGroup.BASELINE: base
      # Missing experiment
    }
  }

  report, success = ab_analyzer_lib.generate_report(
    results, {}, "http://repo", "TestFlow"
  )

  assert not success
  assert "FAILED (Experiment Missing)" in report
  assert "**Global Status:** 🔴 FAIL" in report


def test_missing_baseline_warns():
  """Test that missing baseline data causes a PASS with warning."""
  exp = make_result("broken_base", {"latency": {metric_pb2.Stat.MEAN: 100.0}}, "sha2")
  results = {
    "broken_base": {
      # Missing baseline
      benchmark_job_pb2.AbTestGroup.EXPERIMENT: exp
    }
  }

  report, success = ab_analyzer_lib.generate_report(
    results, {}, "http://repo", "TestFlow"
  )

  assert success
  assert "Incomplete (Baseline Missing)" in report
  assert "**Global Status:** 🟢 PASS" in report


def test_missing_experiment_stat():
  """Test that a metric present in baseline but missing from experiment is shown as MISSING."""
  base = make_result("model_a", {"latency": {metric_pb2.Stat.MEAN: 100.0}})
  exp = make_result("model_a", {})  # latency is missing in experiment
  results = {
    "model_a": {
      benchmark_job_pb2.AbTestGroup.BASELINE: base,
      benchmark_job_pb2.AbTestGroup.EXPERIMENT: exp,
    }
  }

  report, success = ab_analyzer_lib.generate_report(
    results, {}, "http://repo", "TestFlow"
  )

  assert not success
  assert "🔴 MISSING" in report


def test_generate_report_renders_units():
  """Test that units from ComputedStat are rendered with the baseline and experiment values."""
  base = benchmark_result_pb2.BenchmarkResult(
    config_id="test",
    stats=[
      benchmark_result_pb2.ComputedStat(
        metric_name="latency",
        stat=metric_pb2.Stat.MEAN,
        value=wrappers_pb2.DoubleValue(value=100.0),
        unit="ms",
      )
    ],
  )
  exp = benchmark_result_pb2.BenchmarkResult(
    config_id="test",
    stats=[
      benchmark_result_pb2.ComputedStat(
        metric_name="latency",
        stat=metric_pb2.Stat.MEAN,
        value=wrappers_pb2.DoubleValue(value=95.0),
        unit="ms",
      )
    ],
  )
  results = {
    "test": {
      benchmark_job_pb2.AbTestGroup.BASELINE: base,
      benchmark_job_pb2.AbTestGroup.EXPERIMENT: exp,
    }
  }

  report, success = ab_analyzer_lib.generate_report(
    results, {}, "http://repo", "TestFlow"
  )

  assert success
  assert "100.0000 ms" in report
  assert "95.0000 ms" in report
  assert "latency <small>(MEAN)</small>" in report


def test_generate_report_pattern_metric():
  """Test that pattern-matched metrics use their configured threshold and direction."""
  base = make_result(
    "test",
    {"torch_tpu/resnet50/throughput": {metric_pb2.Stat.MEAN: 100.0}},
    "sha1",
  )
  exp = make_result(
    "test",
    {"torch_tpu/resnet50/throughput": {metric_pb2.Stat.MEAN: 95.0}},
    "sha2",
  )
  results = {
    "test": {
      benchmark_job_pb2.AbTestGroup.BASELINE: base,
      benchmark_job_pb2.AbTestGroup.EXPERIMENT: exp,
    }
  }
  job = make_job_with_spec(
    "test",
    metric_pb2.MetricSpec(pattern=r"torch_tpu/.*/throughput"),
    metric_pb2.Stat.MEAN,
    threshold=0.02,
    direction=metric_pb2.ImprovementDirection.GREATER,
  )
  matrix = {"test": job}

  report, success = ab_analyzer_lib.generate_report(
    results, matrix, "http://repo", "TestFlow"
  )

  assert not success
  assert "2%" in report
  assert "REGRESSION" in report


def test_load_results_ignores_unprefixed_and_empty_config_dirs(tmp_path: Path) -> None:
  """Tests that directories lacking the shard-benchmark-result- prefix are skipped."""
  # Non-result artifact directory whose name still contains -BASELINE-
  other_dir = tmp_path / "shard-workload-artifacts-BERT-BASELINE-123"
  other_dir.mkdir()
  (other_dir / "benchmark_result.json").write_text(json.dumps({"config_id": "BERT"}))

  # Short directory name shorter than prefix
  short_dir = tmp_path / "foo-EXPERIMENT-123"
  short_dir.mkdir()
  (short_dir / "benchmark_result.json").write_text(json.dumps({"config_id": "foo"}))

  # Empty config_id after prefix
  empty_cfg_dir = tmp_path / "shard-benchmark-result--BASELINE-123"
  empty_cfg_dir.mkdir()
  (empty_cfg_dir / "benchmark_result.json").write_text(json.dumps({"config_id": ""}))

  # Valid directory
  valid_dir = tmp_path / "shard-benchmark-result-BERT-BASELINE-123"
  valid_dir.mkdir()
  (valid_dir / "benchmark_result.json").write_text(json.dumps({"config_id": "BERT"}))

  results = ab_analyzer_lib.load_results(tmp_path)

  assert list(results.keys()) == ["BERT"]
  assert benchmark_job_pb2.AbTestGroup.BASELINE in results["BERT"]


@pytest.mark.parametrize(
  "base_val, exp_val, direction, threshold, expected_reg, expected_delta",
  [
    # GREATER is better (e.g. negative log-likelihood / score): -100 -> -110 is worse
    (
      -100.0,
      -110.0,
      metric_pb2.ImprovementDirection.GREATER,
      0.05,
      True,
      "-10.00%",
    ),
    # GREATER is better: -100 -> -90 is better
    (
      -100.0,
      -90.0,
      metric_pb2.ImprovementDirection.GREATER,
      0.05,
      False,
      "+10.00%",
    ),
    # GREATER is better: -100 -> -104 is within 5% threshold
    (
      -100.0,
      -104.0,
      metric_pb2.ImprovementDirection.GREATER,
      0.05,
      False,
      "-4.00%",
    ),
    # LESS is better: -100 -> -90 is larger (worse)
    (
      -100.0,
      -90.0,
      metric_pb2.ImprovementDirection.LESS,
      0.05,
      True,
      "+10.00%",
    ),
    # LESS is better: -100 -> -110 is smaller (better)
    (
      -100.0,
      -110.0,
      metric_pb2.ImprovementDirection.LESS,
      0.05,
      False,
      "-10.00%",
    ),
  ],
)
def test_generate_report_negative_baseline(
  base_val: float,
  exp_val: float,
  direction: metric_pb2.ImprovementDirection,
  threshold: float,
  expected_reg: bool,
  expected_delta: str,
) -> None:
  """Tests that negative baselines preserve directional delta and regression checks."""
  base = make_result("neg_test", {"score": {metric_pb2.Stat.MEAN: base_val}}, "sha1")
  exp = make_result("neg_test", {"score": {metric_pb2.Stat.MEAN: exp_val}}, "sha2")
  results = {
    "neg_test": {
      benchmark_job_pb2.AbTestGroup.BASELINE: base,
      benchmark_job_pb2.AbTestGroup.EXPERIMENT: exp,
    }
  }
  job = make_job_with_spec(
    "neg_test",
    metric_pb2.MetricSpec(name="score"),
    metric_pb2.Stat.MEAN,
    threshold=threshold,
    direction=direction,
  )

  report, success = ab_analyzer_lib.generate_report(
    results, {"neg_test": job}, "http://repo", "TestFlow"
  )

  assert success is (not expected_reg)
  assert expected_delta in report
  if expected_reg:
    assert "🔴 REGRESSION" in report
  else:
    assert "🟢 PASS" in report


def test_generate_report_missing_matrix_configs_fail() -> None:
  """Tests that configs in matrix_map missing all results fail the report."""
  job_missing = benchmark_job_pb2.BenchmarkJob(config_id="missing_both")
  job_ok = benchmark_job_pb2.BenchmarkJob(config_id="passing_job")

  base = make_result("passing_job", {"latency": {metric_pb2.Stat.MEAN: 100.0}}, "sha1")
  exp = make_result("passing_job", {"latency": {metric_pb2.Stat.MEAN: 100.0}}, "sha2")
  results = {
    "passing_job": {
      benchmark_job_pb2.AbTestGroup.BASELINE: base,
      benchmark_job_pb2.AbTestGroup.EXPERIMENT: exp,
    }
  }
  matrix = {"missing_both": job_missing, "passing_job": job_ok}

  report, success = ab_analyzer_lib.generate_report(
    results, matrix, "http://repo", "TestFlow"
  )

  assert not success
  assert "### missing_both: FAILED (Results Missing)" in report
  assert "### passing_job" in report
  assert "**Global Status:** 🔴 FAIL" in report


def test_generate_report_all_results_missing_with_matrix() -> None:
  """Tests that empty results with non-empty matrix writes failure report instead of raising."""
  matrix = {
    "bench_a": benchmark_job_pb2.BenchmarkJob(config_id="bench_a"),
    "bench_b": benchmark_job_pb2.BenchmarkJob(config_id="bench_b"),
  }

  report, success = ab_analyzer_lib.generate_report(
    {}, matrix, "http://repo", "TestFlow"
  )

  assert not success
  assert "### bench_a: FAILED (Results Missing)" in report
  assert "### bench_b: FAILED (Results Missing)" in report
  assert "**Global Status:** 🔴 FAIL" in report


def test_generate_report_empty_results_and_empty_matrix_raises() -> None:
  """Tests that ValueError is raised when both results and matrix_map are empty."""
  with pytest.raises(ValueError, match="No A/B benchmark results found."):
    ab_analyzer_lib.generate_report({}, {}, "http://repo", "TestFlow")


@pytest.mark.parametrize(
  "exp_status, expected_success",
  [
    (run_status_pb2.RunStatus.FAILURE, False),
    (run_status_pb2.RunStatus.SUCCESS, True),
    (run_status_pb2.RunStatus.RUN_STATUS_UNSPECIFIED, True),
  ],
)
def test_generate_report_experiment_run_status(
  exp_status: run_status_pb2.RunStatus, expected_success: bool
) -> None:
  """Tests that experiment run_status FAILURE fails even with passing partial metrics."""
  base = make_result(
    "test",
    {"latency": {metric_pb2.Stat.MEAN: 100.0}},
    "sha1",
    run_status=run_status_pb2.RunStatus.SUCCESS,
  )
  exp = make_result(
    "test",
    {"latency": {metric_pb2.Stat.MEAN: 100.0}},
    "sha2",
    run_status=exp_status,
  )
  results = {
    "test": {
      benchmark_job_pb2.AbTestGroup.BASELINE: base,
      benchmark_job_pb2.AbTestGroup.EXPERIMENT: exp,
    }
  }

  report, success = ab_analyzer_lib.generate_report(
    results, {}, "http://repo", "TestFlow"
  )

  assert success is expected_success
  if expected_success:
    assert "**Global Status:** 🟢 PASS" in report
  else:
    assert "FAILED (Experiment Run Failed)" in report
    assert "**Global Status:** 🔴 FAIL" in report


def test_generate_report_experiment_failure_with_missing_baseline() -> None:
  """Tests that failed experiment still fails even if baseline is also missing."""
  exp = make_result("test", {}, "sha2", run_status=run_status_pb2.RunStatus.FAILURE)
  results = {"test": {benchmark_job_pb2.AbTestGroup.EXPERIMENT: exp}}

  report, success = ab_analyzer_lib.generate_report(
    results, {}, "http://repo", "TestFlow"
  )

  assert not success
  assert "FAILED (Experiment Run Failed)" in report
  assert "**Global Status:** 🔴 FAIL" in report


def test_generate_report_baseline_run_status_failure_warns() -> None:
  """Tests that failed baseline run_status produces Incomplete warning without failing."""
  base = make_result("test", {}, "sha1", run_status=run_status_pb2.RunStatus.FAILURE)
  exp = make_result(
    "test",
    {"latency": {metric_pb2.Stat.MEAN: 100.0}},
    "sha2",
    run_status=run_status_pb2.RunStatus.SUCCESS,
  )
  results = {
    "test": {
      benchmark_job_pb2.AbTestGroup.BASELINE: base,
      benchmark_job_pb2.AbTestGroup.EXPERIMENT: exp,
    }
  }

  report, success = ab_analyzer_lib.generate_report(
    results, {}, "http://repo", "TestFlow"
  )

  assert success
  assert "Incomplete (Baseline Run Failed)" in report
  assert "**Global Status:** 🟢 PASS" in report


def _write_result_artifact(
  results_dir: Path,
  config_id: str,
  group: str,
  result: benchmark_result_pb2.BenchmarkResult,
  job_id: str = "job1",
) -> None:
  """Writes a BenchmarkResult JSON artifact under results_dir."""
  artifact_dir = results_dir / f"shard-benchmark-result-{config_id}-{group}-{job_id}"
  artifact_dir.mkdir(parents=True, exist_ok=True)
  (artifact_dir / "benchmark_result.json").write_text(json_format.MessageToJson(result))


def test_main_colocated_uses_configured_threshold_and_direction(
  tmp_path: Path,
) -> None:
  """Tests ab_analyzer.main populates matrix_map for COLOCATED jobs."""
  colocated_job = make_job_with_spec(
    "colocated_bench",
    metric_pb2.MetricSpec(name="throughput"),
    metric_pb2.Stat.MEAN,
    threshold=0.02,
    direction=metric_pb2.ImprovementDirection.GREATER,
    ab_test_group=benchmark_job_pb2.AbTestGroup.COLOCATED,
  )
  matrix_json = json.dumps([
    json_format.MessageToDict(colocated_job, preserving_proto_field_name=True)
  ])

  results_dir = tmp_path / "results"
  results_dir.mkdir()
  # 3% throughput drop: passes default 5%/LESS, but fails configured 2%/GREATER
  _write_result_artifact(
    results_dir,
    "colocated_bench",
    "BASELINE",
    make_result(
      "colocated_bench",
      {"throughput": {metric_pb2.Stat.MEAN: 100.0}},
      "sha1",
      run_status=run_status_pb2.RunStatus.SUCCESS,
    ),
  )
  _write_result_artifact(
    results_dir,
    "colocated_bench",
    "EXPERIMENT",
    make_result(
      "colocated_bench",
      {"throughput": {metric_pb2.Stat.MEAN: 97.0}},
      "sha2",
      run_status=run_status_pb2.RunStatus.SUCCESS,
    ),
  )

  output_file = tmp_path / "report.md"
  with patch.object(
    sys,
    "argv",
    [
      "ab_analyzer",
      "--matrix_json",
      matrix_json,
      "--results_dir",
      str(results_dir),
      "--output_file",
      str(output_file),
      "--repo_url",
      "https://github.com/org/repo",
      "--workflow_name",
      "TestWorkflow",
    ],
  ):
    with pytest.raises(SystemExit) as exc_info:
      ab_analyzer.main()

  assert exc_info.value.code == 1
  report = output_file.read_text()
  assert "2%" in report
  assert "🔴 REGRESSION" in report
  assert "**Global Status:** 🔴 FAIL" in report


def test_main_colocated_pass(tmp_path: Path) -> None:
  """Tests ab_analyzer.main succeeds and writes report when COLOCATED metrics pass."""
  colocated_job = make_job_with_spec(
    "colocated_bench",
    metric_pb2.MetricSpec(name="throughput"),
    metric_pb2.Stat.MEAN,
    threshold=0.02,
    direction=metric_pb2.ImprovementDirection.GREATER,
    ab_test_group=benchmark_job_pb2.AbTestGroup.COLOCATED,
  )
  matrix_json = json.dumps([
    json_format.MessageToDict(colocated_job, preserving_proto_field_name=True)
  ])

  results_dir = tmp_path / "results"
  results_dir.mkdir()
  _write_result_artifact(
    results_dir,
    "colocated_bench",
    "BASELINE",
    make_result(
      "colocated_bench",
      {"throughput": {metric_pb2.Stat.MEAN: 100.0}},
      "sha1",
      run_status=run_status_pb2.RunStatus.SUCCESS,
    ),
  )
  _write_result_artifact(
    results_dir,
    "colocated_bench",
    "EXPERIMENT",
    make_result(
      "colocated_bench",
      {"throughput": {metric_pb2.Stat.MEAN: 105.0}},
      "sha2",
      run_status=run_status_pb2.RunStatus.SUCCESS,
    ),
  )

  output_file = tmp_path / "report.md"
  with patch.object(
    sys,
    "argv",
    [
      "ab_analyzer",
      "--matrix_json",
      matrix_json,
      "--results_dir",
      str(results_dir),
      "--output_file",
      str(output_file),
      "--repo_url",
      "https://github.com/org/repo",
      "--workflow_name",
      "TestWorkflow",
    ],
  ):
    ab_analyzer.main()

  report = output_file.read_text()
  assert "2%" in report
  assert "+5.00%" in report
  assert "**Global Status:** 🟢 PASS" in report


def test_main_writes_report_when_all_jobs_missing_results(tmp_path: Path) -> None:
  """Tests ab_analyzer.main still writes report and exits 1 if all jobs emitted no artifacts."""
  base_job = benchmark_job_pb2.BenchmarkJob(
    config_id="parallel_bench",
    ab_test_group=benchmark_job_pb2.AbTestGroup.BASELINE,
  )
  exp_job = benchmark_job_pb2.BenchmarkJob(
    config_id="parallel_bench",
    ab_test_group=benchmark_job_pb2.AbTestGroup.EXPERIMENT,
  )
  colocated_job = benchmark_job_pb2.BenchmarkJob(
    config_id="colocated_bench",
    ab_test_group=benchmark_job_pb2.AbTestGroup.COLOCATED,
  )
  matrix_json = json.dumps([
    json_format.MessageToDict(j, preserving_proto_field_name=True)
    for j in (base_job, exp_job, colocated_job)
  ])

  results_dir = tmp_path / "empty_results"
  results_dir.mkdir()
  output_file = tmp_path / "report.md"

  with patch.object(
    sys,
    "argv",
    [
      "ab_analyzer",
      "--matrix_json",
      matrix_json,
      "--results_dir",
      str(results_dir),
      "--output_file",
      str(output_file),
      "--repo_url",
      "https://github.com/org/repo",
      "--workflow_name",
      "TestWorkflow",
    ],
  ):
    with pytest.raises(SystemExit) as exc_info:
      ab_analyzer.main()

  assert exc_info.value.code == 1
  report = output_file.read_text()
  assert "### parallel_bench: FAILED (Results Missing)" in report
  assert "### colocated_bench: FAILED (Results Missing)" in report
  assert "**Global Status:** 🔴 FAIL" in report


if __name__ == "__main__":
  sys.exit(pytest.main(sys.argv))

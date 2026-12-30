# Copyright 2025 Google LLC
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

"""Tests for the static threshold analyzer library."""

import logging
import sys
from unittest.mock import patch
import pytest
from google.protobuf import json_format
from google.protobuf import timestamp_pb2
from bap_proto import benchmark_job_pb2
from bap_proto import benchmark_result_pb2
from bap_proto.common import metric_pb2
from bap_proto.common import run_status_pb2
from static_threshold_analyzer import static_threshold_analyzer
from static_threshold_analyzer.static_threshold_analyzer_lib import (
  Evaluation,
  StaticAnalyzer,
)

# --- Helper Functions ---


def _create_metric_specs(
  stats: list[metric_pb2.StatSpec],
) -> list[metric_pb2.MetricSpec]:
  """Helper to build a simple MetricSpecs list."""
  return [
    metric_pb2.MetricSpec(
      name="wall_time",
      unit="ms",
      stats=stats,
    )
  ]


def _create_benchmark_result(
  computed_stats: list[benchmark_result_pb2.ComputedStat],
  config_id: str = "test_config_id",
  run_status: run_status_pb2.RunStatus = run_status_pb2.RunStatus.RUN_STATUS_UNSPECIFIED,
) -> benchmark_result_pb2.BenchmarkResult:
  """Helper to build a simple BenchmarkResult."""
  ts = timestamp_pb2.Timestamp()
  ts.GetCurrentTime()
  return benchmark_result_pb2.BenchmarkResult(
    config_id=config_id,
    commit_sha="test_sha",
    run_timestamp=ts,
    stats=computed_stats,
    github_run_id=12345,
    run_status=run_status,
  )


def _create_computed_stat(
  name: str, stat: metric_pb2.Stat, value: float
) -> benchmark_result_pb2.ComputedStat:
  """Helper to build a single ComputedStat."""
  return benchmark_result_pb2.ComputedStat(
    metric_name=name,
    stat=stat,
    value={"value": value},
    unit="ms",
  )


# --- Tests for Regression Logic ---


@pytest.mark.parametrize(
  "current_value, direction, should_regress",
  [
    # --- LESS is better (e.g., latency) ---
    (111.0, metric_pb2.ImprovementDirection.LESS, True),
    (109.0, metric_pb2.ImprovementDirection.LESS, False),
    (90.0, metric_pb2.ImprovementDirection.LESS, False),
    # --- GREATER is better (e.g., throughput) ---
    (89.0, metric_pb2.ImprovementDirection.GREATER, True),
    (91.0, metric_pb2.ImprovementDirection.GREATER, False),
    (110.0, metric_pb2.ImprovementDirection.GREATER, False),
    # --- No direction ---
    (
      111.0,
      metric_pb2.ImprovementDirection.IMPROVEMENT_DIRECTION_UNSPECIFIED,
      True,
    ),
    (
      89.0,
      metric_pb2.ImprovementDirection.IMPROVEMENT_DIRECTION_UNSPECIFIED,
      True,
    ),
    (
      109.0,
      metric_pb2.ImprovementDirection.IMPROVEMENT_DIRECTION_UNSPECIFIED,
      False,
    ),
    (
      91.0,
      metric_pb2.ImprovementDirection.IMPROVEMENT_DIRECTION_UNSPECIFIED,
      False,
    ),
  ],
)
def test_is_regression_logic(current_value, direction, should_regress):
  """Verifies that the core _is_regression logic is correct."""
  # Test against a baseline of 100 with a 10% threshold
  metric_specs = [
    metric_pb2.MetricSpec(
      name="wall_time",
      unit="ms",
      stats=[
        metric_pb2.StatSpec(
          stat=metric_pb2.Stat.MEAN,
          comparison=metric_pb2.ComparisonSpec(
            baseline={"value": 100.0},
            threshold={"value": 0.1},
            improvement_direction=direction,
          ),
        )
      ],
    )
  ]

  result = _create_benchmark_result(
    computed_stats=[
      _create_computed_stat("wall_time", metric_pb2.Stat.MEAN, current_value)
    ]
  )

  analyzer = StaticAnalyzer(metric_specs)
  analyzer.run_analysis(result)

  assert (len(analyzer.regressions) == 1) == should_regress


def test_no_comparison_spec_is_skipped():
  """Tests that a stat with no comparison block is skipped."""
  metric_specs = _create_metric_specs(
    stats=[metric_pb2.StatSpec(stat=metric_pb2.Stat.MEAN)]  # No comparison
  )
  result = _create_benchmark_result(
    computed_stats=[_create_computed_stat("wall_time", metric_pb2.Stat.MEAN, 150.0)]
  )

  analyzer = StaticAnalyzer(metric_specs)
  analyzer.run_analysis(result)

  assert len(analyzer.regressions) == 0
  assert len(analyzer.evaluations) == 1
  assert not analyzer.evaluations[0]["has_comparison"]


def test_stat_not_found_in_result(caplog):
  """Tests that a stat in the specs but not in the result is skipped."""
  metric_specs = _create_metric_specs(
    stats=[
      metric_pb2.StatSpec(
        stat=metric_pb2.Stat.MEAN,  # This is missing from the result
        comparison=metric_pb2.ComparisonSpec(
          baseline={"value": 100.0},
          threshold={"value": 0.1},
          improvement_direction=metric_pb2.ImprovementDirection.LESS,
        ),
      )
    ]
  )
  result = _create_benchmark_result(
    computed_stats=[
      _create_computed_stat("wall_time", metric_pb2.Stat.P99, 150.0)
    ]  # Only P99
  )

  analyzer = StaticAnalyzer(metric_specs)
  with caplog.at_level(logging.WARNING):
    analyzer.run_analysis(result)

  assert len(analyzer.regressions) == 0
  assert (
    "Skipping check for wall_time (MEAN): Computed statistic not found" in caplog.text
  )


def test_run_analysis_regex_pattern():
  """Tests that a pattern spec evaluates thresholds against all matching concrete metrics."""
  metric_specs = [
    metric_pb2.MetricSpec(
      pattern="torch_tpu/.*/step_time",
      unit="s",
      stats=[
        metric_pb2.StatSpec(
          stat=metric_pb2.Stat.MEAN,
          comparison=metric_pb2.ComparisonSpec(
            baseline={"value": 10.0},
            threshold={"value": 0.1},  # 10% tolerance (max 11.0 before regression)
            improvement_direction=metric_pb2.ImprovementDirection.LESS,
          ),
        )
      ],
    )
  ]

  # Create a result with two matching metrics. One passes, one fails.
  result = _create_benchmark_result(
    computed_stats=[
      _create_computed_stat(
        "torch_tpu/llama/step_time", metric_pb2.Stat.MEAN, 12.0
      ),  # Regresses! (12 > 11)
      _create_computed_stat(
        "torch_tpu/gemma/step_time", metric_pb2.Stat.MEAN, 10.5
      ),  # Passes! (10.5 <= 11)
      _create_computed_stat(
        "unrelated/step_time", metric_pb2.Stat.MEAN, 20.0
      ),  # Ignored (doesn't match pattern)
    ]
  )

  analyzer = StaticAnalyzer(metric_specs)
  analyzer.run_analysis(result)

  # Only llama should be in the regressions list
  assert len(analyzer.regressions) == 1
  assert analyzer.regressions[0]["metric"] == "torch_tpu/llama/step_time"
  assert analyzer.regressions[0]["current"] == 12.0


# --- Tests for Reporting Logic ---


def test_generate_report_section_success():
  """Tests that a successful run returns formatted markdown and success=True."""
  metric_specs = _create_metric_specs(
    stats=[
      metric_pb2.StatSpec(
        stat=metric_pb2.Stat.MEAN,
        comparison=metric_pb2.ComparisonSpec(
          baseline={"value": 100.0},
          threshold={"value": 0.1},
          improvement_direction=metric_pb2.ImprovementDirection.LESS,
        ),
      )
    ]
  )
  result = _create_benchmark_result(
    computed_stats=[_create_computed_stat("wall_time", metric_pb2.Stat.MEAN, 105.0)]
  )

  analyzer = StaticAnalyzer(metric_specs)
  analyzer.run_analysis(result)
  report_md, success = analyzer.generate_report_section("test_config")

  assert success
  assert "### test_config" in report_md
  assert "wall_time <small>(MEAN)</small>" in report_md
  assert "105.0000 ms" in report_md
  assert "100.0000 ms" in report_md
  assert "🟢 PASS" in report_md


def test_generate_report_section_failure():
  """Tests that a regressed run returns formatted markdown and success=False."""
  metric_specs = _create_metric_specs(
    stats=[
      metric_pb2.StatSpec(
        stat=metric_pb2.Stat.MEAN,
        comparison=metric_pb2.ComparisonSpec(
          baseline={"value": 100.0},
          threshold={"value": 0.1},
          improvement_direction=metric_pb2.ImprovementDirection.LESS,
        ),
      )
    ]
  )
  result = _create_benchmark_result(
    computed_stats=[_create_computed_stat("wall_time", metric_pb2.Stat.MEAN, 150.0)]
  )

  analyzer = StaticAnalyzer(metric_specs)
  analyzer.run_analysis(result)
  report_md, success = analyzer.generate_report_section("test_config")

  assert not success
  assert "### test_config" in report_md
  assert "wall_time <small>(MEAN)</small>" in report_md
  assert "150.0000 ms" in report_md
  assert "100.0000 ms" in report_md
  assert "🔴 REGRESSION" in report_md


def test_generate_report_section_info_row():
  """Tests that metrics without a comparison block generate an INFO row and success=True."""
  metric_specs = _create_metric_specs(
    stats=[metric_pb2.StatSpec(stat=metric_pb2.Stat.MEAN)]
  )
  result = _create_benchmark_result(
    computed_stats=[_create_computed_stat("wall_time", metric_pb2.Stat.MEAN, 150.0)]
  )

  analyzer = StaticAnalyzer(metric_specs)
  analyzer.run_analysis(result)
  report_md, success = analyzer.generate_report_section("test_config")

  assert success
  assert "### test_config" in report_md
  assert "wall_time <small>(MEAN)</small>" in report_md
  assert "150.0000 ms" in report_md
  assert "ℹ️ INFO" in report_md


def test_main_empty_matrix_json(tmp_path):
  """Tests that passing an empty string for matrix_json raises ValueError."""
  output_file = tmp_path / "report.md"
  with patch.object(
    sys,
    "argv",
    [
      "prog",
      "--matrix_json",
      "",
      "--results_dir",
      str(tmp_path),
      "--output_file",
      str(output_file),
      "--workflow_name",
      "TestFlow",
    ],
  ):
    with pytest.raises(ValueError, match="matrix_json argument cannot be empty."):
      static_threshold_analyzer.main()


def test_main_missing_result_fails(tmp_path):
  """Tests that a config in matrix_json missing from results_dir causes global FAIL."""
  job = benchmark_job_pb2.BenchmarkJob(config_id="missing_job")
  matrix_json = f"[{json_format.MessageToJson(job)}]"
  output_file = tmp_path / "report.md"

  with patch.object(
    sys,
    "argv",
    [
      "prog",
      "--matrix_json",
      matrix_json,
      "--results_dir",
      str(tmp_path),
      "--output_file",
      str(output_file),
      "--workflow_name",
      "TestFlow",
    ],
  ):
    with pytest.raises(SystemExit) as exc_info:
      static_threshold_analyzer.main()
    assert exc_info.value.code == 1
    report = output_file.read_text()
    assert "### missing_job" in report
    assert "No benchmark results found" in report
    assert "**Global Status:** 🔴 FAIL" in report


@pytest.mark.parametrize(
  "current_value, direction, should_regress",
  [
    # Baseline = -100.0, threshold = 0.1 (tolerance = 10.0)
    # --- LESS is better (regression if > -90.0) ---
    (-89.0, metric_pb2.ImprovementDirection.LESS, True),
    (-90.0, metric_pb2.ImprovementDirection.LESS, False),
    (-95.0, metric_pb2.ImprovementDirection.LESS, False),
    (-115.0, metric_pb2.ImprovementDirection.LESS, False),
    # --- GREATER is better (regression if < -110.0) ---
    (-111.0, metric_pb2.ImprovementDirection.GREATER, True),
    (-110.0, metric_pb2.ImprovementDirection.GREATER, False),
    (-105.0, metric_pb2.ImprovementDirection.GREATER, False),
    (-85.0, metric_pb2.ImprovementDirection.GREATER, False),
    # --- No direction (regression if outside [-110.0, -90.0]) ---
    (
      -89.0,
      metric_pb2.ImprovementDirection.IMPROVEMENT_DIRECTION_UNSPECIFIED,
      True,
    ),
    (
      -111.0,
      metric_pb2.ImprovementDirection.IMPROVEMENT_DIRECTION_UNSPECIFIED,
      True,
    ),
    (
      -91.0,
      metric_pb2.ImprovementDirection.IMPROVEMENT_DIRECTION_UNSPECIFIED,
      False,
    ),
    (
      -109.0,
      metric_pb2.ImprovementDirection.IMPROVEMENT_DIRECTION_UNSPECIFIED,
      False,
    ),
  ],
)
def test_is_regression_negative_baseline(current_value, direction, should_regress):
  """Verifies _is_regression handles negative baselines correctly across all directions."""
  metric_specs = _create_metric_specs(
    stats=[
      metric_pb2.StatSpec(
        stat=metric_pb2.Stat.MEAN,
        comparison=metric_pb2.ComparisonSpec(
          baseline={"value": -100.0},
          threshold={"value": 0.1},
          improvement_direction=direction,
        ),
      )
    ]
  )
  result = _create_benchmark_result(
    computed_stats=[
      _create_computed_stat("wall_time", metric_pb2.Stat.MEAN, current_value)
    ]
  )

  analyzer = StaticAnalyzer(metric_specs)
  analyzer.run_analysis(result)

  assert (len(analyzer.regressions) == 1) == should_regress


def test_evaluation_typeddict_fields():
  """Verifies Evaluation TypedDict includes has_comparison and nullable baseline/threshold."""
  expected_keys = {
    "config_id",
    "metric",
    "stat",
    "current",
    "baseline",
    "threshold",
    "unit",
    "is_regression",
    "has_comparison",
  }
  assert set(Evaluation.__annotations__.keys()) == expected_keys
  assert Evaluation.__annotations__["baseline"] == (float | None)
  assert Evaluation.__annotations__["threshold"] == (float | None)
  assert Evaluation.__annotations__["has_comparison"] is bool

  metric_specs = _create_metric_specs(
    stats=[metric_pb2.StatSpec(stat=metric_pb2.Stat.MEAN)]
  )
  result = _create_benchmark_result(
    computed_stats=[_create_computed_stat("wall_time", metric_pb2.Stat.MEAN, 42.0)]
  )
  analyzer = StaticAnalyzer(metric_specs)
  analyzer.run_analysis(result)

  evaluation = analyzer.evaluations[0]
  assert set(evaluation.keys()) == expected_keys
  assert evaluation["baseline"] is None
  assert evaluation["threshold"] is None
  assert evaluation["has_comparison"] is False


def test_generate_report_section_run_status_failure_with_partial_stats():
  """Tests that run_status == FAILURE fails the section even if partial stats pass."""
  metric_specs = _create_metric_specs(
    stats=[
      metric_pb2.StatSpec(
        stat=metric_pb2.Stat.MEAN,
        comparison=metric_pb2.ComparisonSpec(
          baseline={"value": 100.0},
          threshold={"value": 0.1},
          improvement_direction=metric_pb2.ImprovementDirection.LESS,
        ),
      )
    ]
  )
  result = _create_benchmark_result(
    computed_stats=[_create_computed_stat("wall_time", metric_pb2.Stat.MEAN, 105.0)],
    run_status=run_status_pb2.RunStatus.FAILURE,
  )

  analyzer = StaticAnalyzer(metric_specs)
  analyzer.run_analysis(result)
  report_md, success = analyzer.generate_report_section("test_config")

  assert not success
  assert len(analyzer.regressions) == 0
  assert "### test_config" in report_md
  assert "Workload Failed" in report_md
  assert "run_status: FAILURE" in report_md
  assert "105.0000 ms" in report_md


def test_generate_report_section_run_status_failure_empty_stats():
  """Tests that run_status == FAILURE with no stats omits empty table and fails."""
  metric_specs = _create_metric_specs(
    stats=[
      metric_pb2.StatSpec(
        stat=metric_pb2.Stat.MEAN,
        comparison=metric_pb2.ComparisonSpec(
          baseline={"value": 100.0},
          threshold={"value": 0.1},
          improvement_direction=metric_pb2.ImprovementDirection.LESS,
        ),
      )
    ]
  )
  result = _create_benchmark_result(
    computed_stats=[],
    run_status=run_status_pb2.RunStatus.FAILURE,
  )

  analyzer = StaticAnalyzer(metric_specs)
  analyzer.run_analysis(result)
  report_md, success = analyzer.generate_report_section("test_config")

  assert not success
  assert "### test_config" in report_md
  assert "Workload Failed" in report_md
  assert "run_status: FAILURE" in report_md
  assert "| Metric" not in report_md


@pytest.mark.parametrize(
  "status",
  [
    run_status_pb2.RunStatus.RUN_STATUS_UNSPECIFIED,
    run_status_pb2.RunStatus.SUCCESS,
  ],
)
def test_generate_report_section_non_failure_statuses_pass(status):
  """Tests that RUN_STATUS_UNSPECIFIED and SUCCESS preserve normal passing behavior."""
  metric_specs = _create_metric_specs(
    stats=[
      metric_pb2.StatSpec(
        stat=metric_pb2.Stat.MEAN,
        comparison=metric_pb2.ComparisonSpec(
          baseline={"value": 100.0},
          threshold={"value": 0.1},
          improvement_direction=metric_pb2.ImprovementDirection.LESS,
        ),
      )
    ]
  )
  result = _create_benchmark_result(
    computed_stats=[_create_computed_stat("wall_time", metric_pb2.Stat.MEAN, 105.0)],
    run_status=status,
  )

  analyzer = StaticAnalyzer(metric_specs)
  analyzer.run_analysis(result)
  report_md, success = analyzer.generate_report_section("test_config")

  assert success
  assert "Workload Failed" not in report_md
  assert "🟢 PASS" in report_md


def _run_main_with_result(
  tmp_path,
  config_id: str,
  run_status: run_status_pb2.RunStatus,
  current_value: float,
  output_subpath: str,
) -> tuple[str, int | None]:
  """Writes a BenchmarkResult JSON and runs static_threshold_analyzer.main()."""
  metric_specs = _create_metric_specs(
    stats=[
      metric_pb2.StatSpec(
        stat=metric_pb2.Stat.MEAN,
        comparison=metric_pb2.ComparisonSpec(
          baseline={"value": 100.0},
          threshold={"value": 0.1},
          improvement_direction=metric_pb2.ImprovementDirection.LESS,
        ),
      )
    ]
  )
  job = benchmark_job_pb2.BenchmarkJob(config_id=config_id, metrics=metric_specs)
  matrix_json = f"[{json_format.MessageToJson(job)}]"

  results_dir = tmp_path / "results"
  shard_dir = results_dir / f"shard-{config_id}"
  shard_dir.mkdir(parents=True)
  result = _create_benchmark_result(
    computed_stats=[
      _create_computed_stat("wall_time", metric_pb2.Stat.MEAN, current_value)
    ],
    config_id=config_id,
    run_status=run_status,
  )
  (shard_dir / "benchmark_result.json").write_text(json_format.MessageToJson(result))

  output_file = tmp_path / output_subpath
  exit_code = None
  with patch.object(
    sys,
    "argv",
    [
      "prog",
      "--matrix_json",
      matrix_json,
      "--results_dir",
      str(results_dir),
      "--output_file",
      str(output_file),
      "--workflow_name",
      "TestFlow",
    ],
  ):
    try:
      static_threshold_analyzer.main()
    except SystemExit as exc_info:
      exit_code = exc_info.code

  assert output_file.exists()
  return output_file.read_text(), exit_code


def test_main_run_status_failure_fails_and_creates_parent_dir(tmp_path):
  """Tests that main() fails on run_status == FAILURE and creates output parent dirs."""
  report, exit_code = _run_main_with_result(
    tmp_path=tmp_path,
    config_id="crashed_job",
    run_status=run_status_pb2.RunStatus.FAILURE,
    current_value=105.0,
    output_subpath="nested/dir/report.md",
  )

  assert exit_code == 1
  assert "### crashed_job" in report
  assert "Workload Failed" in report
  assert "run_status: FAILURE" in report
  assert "**Global Status:** 🔴 FAIL" in report


def test_main_run_status_success_passes_and_creates_parent_dir(tmp_path):
  """Tests that main() succeeds on run_status == SUCCESS and creates parent dirs."""
  report, exit_code = _run_main_with_result(
    tmp_path=tmp_path,
    config_id="passing_job",
    run_status=run_status_pb2.RunStatus.SUCCESS,
    current_value=105.0,
    output_subpath="nested/reports/report.md",
  )

  assert exit_code is None
  assert "### passing_job" in report
  assert "🟢 PASS" in report
  assert "**Global Status:** 🟢 PASS" in report


if __name__ == "__main__":
  sys.exit(pytest.main(sys.argv))

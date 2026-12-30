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

"""Tests for the TensorBoard parser library."""

import json
import logging
import sys
from unittest import mock
from google.protobuf import json_format
import numpy as np
import pytest
from tensorboard.backend.event_processing.event_accumulator import (
  ScalarEvent,
  TensorEvent,
)
from tensorboard.compat.proto import types_pb2
from tensorboard.util import tensor_util
from bap_proto import benchmark_result_pb2
from bap_proto.common import metric_pb2
from tb_parser import tb_parser
from tb_parser import tb_parser_lib

# --- Helper Functions ---


def _create_metric_specs(
  name: str, unit: str, stats: list[int]
) -> list[metric_pb2.MetricSpec]:
  """Helper to create a MetricSpecs list for a single metric."""
  return [
    metric_pb2.MetricSpec(
      name=name,
      unit=unit,
      stats=[metric_pb2.StatSpec(stat=stat) for stat in stats],
    )
  ]


def _create_fake_tensor_event(value: float) -> TensorEvent:
  """Creates a fake TensorEvent (V2), mocking the object returned by EventAccumulator."""
  return TensorEvent(
    wall_time=0.0,
    step=0,
    tensor_proto=tensor_util.make_tensor_proto(value, dtype=types_pb2.DT_FLOAT),
  )


def _create_fake_scalar_event(value: float) -> ScalarEvent:
  """Creates a fake ScalarEvent (V1), mocking the object returned by EventAccumulator."""
  return ScalarEvent(wall_time=0.0, step=0, value=value)


# --- Pytest Fixtures ---


@pytest.fixture
def mock_event_accumulator():
  """Mocks the EventAccumulator and its methods."""
  with mock.patch("tb_parser.tb_parser_lib.EventAccumulator") as mock_accumulator_cls:
    mock_accumulator = mock_accumulator_cls.return_value
    mock_accumulator.Reload.return_value = None
    mock_accumulator.Tags.return_value = {"tensors": [], "scalars": []}
    mock_accumulator.Tensors.return_value = []
    mock_accumulator.Scalars.return_value = []
    yield mock_accumulator


# --- Tests ---


def test_parse_and_compute_success_v2_tensors(mock_event_accumulator):
  """Tests parsing logic for V2 (TensorFlow) logs."""
  specs = _create_metric_specs(
    name="wall_time",
    unit="ms",
    stats=[metric_pb2.Stat.MEAN],
  )

  mock_event_accumulator.Tags.return_value = {"tensors": ["wall_time"], "scalars": []}
  mock_event_accumulator.Tensors.return_value = [
    _create_fake_tensor_event(10.0),
    _create_fake_tensor_event(20.0),
    _create_fake_tensor_event(30.0),
  ]

  parser = tb_parser_lib.TensorBoardParser(specs)
  results = parser.parse_and_compute("fake_log_dir")

  assert len(results) == 1
  mean_stat = results[0]

  assert mean_stat.metric_name == "wall_time"
  assert mean_stat.value.value == 20.0  # Mean of (10, 20, 30).


def test_parse_and_compute_success_v1_scalars(mock_event_accumulator):
  """Tests parsing logic for V1 (tensorboardX/Legacy) logs."""
  specs = _create_metric_specs(
    name="wall_time",
    unit="ms",
    stats=[metric_pb2.Stat.MEAN],
  )

  mock_event_accumulator.Tags.return_value = {"tensors": [], "scalars": ["wall_time"]}
  mock_event_accumulator.Scalars.return_value = [
    _create_fake_scalar_event(10.0),
    _create_fake_scalar_event(20.0),
    _create_fake_scalar_event(30.0),
  ]

  parser = tb_parser_lib.TensorBoardParser(specs)
  results = parser.parse_and_compute("fake_log_dir")

  assert len(results) == 1
  mean_stat = results[0]

  assert mean_stat.metric_name == "wall_time"
  assert mean_stat.value.value == 20.0  # Mean of (10, 20, 30).


@pytest.mark.parametrize(
  "stat_enum, stat_name, expected_value",
  [
    (metric_pb2.Stat.MEAN, "MEAN", 3.0),
    (metric_pb2.Stat.MEDIAN, "MEDIAN", 3.0),
    (metric_pb2.Stat.P90, "P90", 4.6),
    (metric_pb2.Stat.P95, "P95", 4.8),
    (metric_pb2.Stat.P99, "P99", 4.96),
    (metric_pb2.Stat.STDDEV, "STDDEV", round(np.std(np.array([1, 2, 3, 4, 5])), 4)),
    (metric_pb2.Stat.LAST_VALUE, "LAST_VALUE", 5.0),
  ],
)
def test_all_stats_computed_correctly(
  mock_event_accumulator, stat_enum, stat_name, expected_value
):
  """Verifies that every statistic in the STAT_FN_MAP is computed correctly."""
  specs = _create_metric_specs("test_metric", "units", [stat_enum])

  # Create a simple [1, 2, 3, 4, 5] data vector (using V2 tensors for this test).
  fake_data = [_create_fake_tensor_event(float(i)) for i in range(1, 6)]
  mock_event_accumulator.Tags.return_value = {"tensors": ["test_metric"], "scalars": []}
  mock_event_accumulator.Tensors.return_value = fake_data

  parser = tb_parser_lib.TensorBoardParser(specs)
  results = parser.parse_and_compute("fake_log_dir")

  assert len(results) == 1
  stat_result = results[0]
  assert stat_result.stat == stat_enum
  assert stat_result.metric_name == "test_metric"
  assert pytest.approx(stat_result.value.value) == expected_value


def test_read_metrics_handles_io_error(mock_event_accumulator, caplog):
  """Tests that the script exits if EventAccumulator.Reload() fails."""
  mock_event_accumulator.Reload.side_effect = Exception("Fake I/O error")

  parser = tb_parser_lib.TensorBoardParser([])
  with caplog.at_level(logging.ERROR), pytest.raises(SystemExit):
    parser._read_tensorboard_metrics("log_dir_with_io_error")

  assert "EventAccumulator failed to load logs" in caplog.text
  assert "Fake I/O error" in caplog.text


def test_parse_and_compute_skips_missing_metric(mock_event_accumulator, caplog):
  """Tests that a metric in the specs but not the logs is skipped."""
  # Manifest asks for metric_a and metric_b.
  specs = _create_metric_specs("metric_a", "ms", [metric_pb2.Stat.MEAN])
  specs.append(
    metric_pb2.MetricSpec(
      name="metric_b",
      unit="ms",
      stats=[metric_pb2.StatSpec(stat=metric_pb2.Stat.MEAN)],
    )
  )

  # Logs only contain data for metric_a (V2).
  mock_event_accumulator.Tags.return_value = {"tensors": ["metric_a"], "scalars": []}
  mock_event_accumulator.Tensors.return_value = [_create_fake_tensor_event(10.0)]

  parser = tb_parser_lib.TensorBoardParser(specs)
  with caplog.at_level(logging.WARNING):
    results = parser.parse_and_compute("fake_log_dir")

  # The parser should successfully compute stats for metric_a.
  assert len(results) == 1
  assert results[0].metric_name == "metric_a"

  # It should also log a clear warning for the missing metric_b.
  assert "Metric 'metric_b' not found in logs." in caplog.text


def test_parse_and_compute_empty_metrics(mock_event_accumulator):
  """Tests that an empty metric specs list safely returns an empty result list."""
  mock_event_accumulator.Tags.return_value = {
    "tensors": ["random_stuff"],
    "scalars": [],
  }

  # Initialize parser with an empty list.
  parser = tb_parser_lib.TensorBoardParser([])
  results = parser.parse_and_compute("fake_log_dir")

  # It should bypass the loops and cleanly return an empty list.
  assert results == []
  assert len(results) == 0


def test_parse_and_compute_regex_expansion(mock_event_accumulator):
  """Verifies one pattern spec can match and expand into multiple results."""
  specs = [
    metric_pb2.MetricSpec(
      pattern="torch_tpu/.*/step_time",
      unit="s",
      stats=[metric_pb2.StatSpec(stat=metric_pb2.Stat.MEAN)],
    )
  ]

  tag1, tag2 = "torch_tpu/llama/step_time", "torch_tpu/gemma/step_time"
  mock_event_accumulator.Tags.return_value = {"tensors": [tag1, tag2], "scalars": []}
  mock_event_accumulator.Tensors.return_value = [_create_fake_tensor_event(10.0)]

  parser = tb_parser_lib.TensorBoardParser(specs)
  results = parser.parse_and_compute("fake_dir")

  # Assert that we correctly expanded into two distinct results
  assert len(results) == 2
  names = {r.metric_name for r in results}
  assert names == {tag1, tag2}

  # Verify both concrete tags successfully processed the value
  assert results[0].value.value == 10.0
  assert results[1].value.value == 10.0


def test_parse_and_compute_missing_logs_allowed(mock_event_accumulator, caplog):
  """Tests that missing or invalid logs return empty results when allow_missing_logs=True."""
  mock_event_accumulator.Reload.side_effect = Exception("No logs found")
  specs = _create_metric_specs("wall_time", "ms", [metric_pb2.Stat.MEAN])
  parser = tb_parser_lib.TensorBoardParser(specs)
  with caplog.at_level(logging.WARNING):
    results = parser.parse_and_compute("fake_dir", allow_missing_logs=True)
  assert results == []
  assert "Failed to load logs" in caplog.text


def test_parse_and_compute_empty_data_vector_skipped(mock_event_accumulator, caplog):
  """Tests that empty event vectors are skipped cleanly without IndexError."""
  specs = _create_metric_specs(
    "wall_time",
    "ms",
    [metric_pb2.Stat.MEAN, metric_pb2.Stat.P99, metric_pb2.Stat.LAST_VALUE],
  )
  mock_event_accumulator.Tags.return_value = {"tensors": ["wall_time"], "scalars": []}
  mock_event_accumulator.Tensors.return_value = []

  parser = tb_parser_lib.TensorBoardParser(specs)
  with caplog.at_level(logging.WARNING):
    results = parser.parse_and_compute("fake_dir")

  assert results == []
  assert "Metric 'wall_time' has no data points. Skipping." in caplog.text


def test_parse_and_compute_skips_unknown_stat(mock_event_accumulator, caplog):
  """Tests that unknown statistics are skipped with a warning."""
  specs = _create_metric_specs(
    "wall_time",
    "ms",
    [metric_pb2.Stat.STAT_UNSPECIFIED, metric_pb2.Stat.MEAN],
  )
  mock_event_accumulator.Tags.return_value = {"tensors": ["wall_time"], "scalars": []}
  mock_event_accumulator.Tensors.return_value = [_create_fake_tensor_event(15.0)]

  parser = tb_parser_lib.TensorBoardParser(specs)
  with caplog.at_level(logging.WARNING):
    results = parser.parse_and_compute("fake_dir")

  assert len(results) == 1
  assert results[0].stat == metric_pb2.Stat.MEAN
  assert results[0].value.value == 15.0
  assert "Unknown statistic STAT_UNSPECIFIED. Skipping." in caplog.text


@pytest.mark.parametrize("pattern_first", [True, False])
def test_parse_and_compute_deduplicates_exact_and_pattern(
  mock_event_accumulator, caplog, pattern_first
):
  """Tests deduplication across exact and pattern specs, preferring exact `name`."""
  pattern_spec = metric_pb2.MetricSpec(
    pattern="torch_tpu/.*/step_time",
    unit="s",
    stats=[
      metric_pb2.StatSpec(stat=metric_pb2.Stat.MEAN),
      metric_pb2.StatSpec(stat=metric_pb2.Stat.P99),
    ],
  )
  exact_spec = metric_pb2.MetricSpec(
    name="torch_tpu/llama/step_time",
    unit="ms",
    stats=[metric_pb2.StatSpec(stat=metric_pb2.Stat.MEAN)],
  )
  specs = [pattern_spec, exact_spec] if pattern_first else [exact_spec, pattern_spec]

  llama_tag = "torch_tpu/llama/step_time"
  gemma_tag = "torch_tpu/gemma/step_time"
  mock_event_accumulator.Tags.return_value = {
    "tensors": [llama_tag, gemma_tag],
    "scalars": [],
  }
  mock_event_accumulator.Tensors.side_effect = lambda tag: (
    [_create_fake_tensor_event(10.0)]
    if tag == llama_tag
    else [_create_fake_tensor_event(20.0)]
  )

  parser = tb_parser_lib.TensorBoardParser(specs)
  with caplog.at_level(logging.WARNING):
    results = parser.parse_and_compute("fake_dir")

  assert len(results) == 4
  by_key = {(r.metric_name, r.stat): r for r in results}
  assert len(by_key) == 4

  # Exact spec takes precedence for (llama_tag, MEAN), using unit="ms".
  assert by_key[(llama_tag, metric_pb2.Stat.MEAN)].unit == "ms"
  assert by_key[(llama_tag, metric_pb2.Stat.MEAN)].value.value == 10.0
  # Pattern spec still supplies stats not covered by exact spec.
  assert by_key[(llama_tag, metric_pb2.Stat.P99)].unit == "s"
  assert by_key[(gemma_tag, metric_pb2.Stat.MEAN)].unit == "s"
  assert by_key[(gemma_tag, metric_pb2.Stat.P99)].unit == "s"
  assert "Duplicate statistic (torch_tpu/llama/step_time, MEAN)" in caplog.text


def test_parse_and_compute_deduplicates_repeated_patterns_and_stats(
  mock_event_accumulator, caplog
):
  """Tests deduplication across repeated stats in a spec and overlapping patterns."""
  specs = [
    metric_pb2.MetricSpec(
      pattern="train/.*",
      unit="ms",
      stats=[
        metric_pb2.StatSpec(stat=metric_pb2.Stat.MEAN),
        metric_pb2.StatSpec(stat=metric_pb2.Stat.MEAN),
      ],
    ),
    metric_pb2.MetricSpec(
      pattern=".*/loss",
      unit="s",
      stats=[metric_pb2.StatSpec(stat=metric_pb2.Stat.MEAN)],
    ),
  ]
  mock_event_accumulator.Tags.return_value = {
    "tensors": [],
    "scalars": ["train/loss"],
  }
  mock_event_accumulator.Scalars.return_value = [_create_fake_scalar_event(2.5)]

  parser = tb_parser_lib.TensorBoardParser(specs)
  with caplog.at_level(logging.WARNING):
    results = parser.parse_and_compute("fake_dir")

  assert len(results) == 1
  assert results[0].metric_name == "train/loss"
  assert results[0].unit == "ms"
  assert "Duplicate statistic (train/loss, MEAN)" in caplog.text


def test_parse_and_compute_skips_unparseable_tag(mock_event_accumulator, caplog):
  """Tests that a failing tag warns and does not prevent other tags from parsing."""
  specs = [
    metric_pb2.MetricSpec(
      name="bad_tag",
      unit="ms",
      stats=[metric_pb2.StatSpec(stat=metric_pb2.Stat.MEAN)],
    ),
    metric_pb2.MetricSpec(
      name="good_tag",
      unit="ms",
      stats=[metric_pb2.StatSpec(stat=metric_pb2.Stat.MEAN)],
    ),
  ]
  mock_event_accumulator.Tags.return_value = {
    "tensors": ["bad_tag", "good_tag"],
    "scalars": [],
  }

  def _tensors_side_effect(tag):
    if tag == "bad_tag":
      raise ValueError("corrupt tensor proto")
    return [_create_fake_tensor_event(42.0)]

  mock_event_accumulator.Tensors.side_effect = _tensors_side_effect

  parser = tb_parser_lib.TensorBoardParser(specs)
  with caplog.at_level(logging.WARNING):
    results = parser.parse_and_compute("fake_dir")

  assert len(results) == 1
  assert results[0].metric_name == "good_tag"
  assert "Failed to parse metric 'bad_tag'" in caplog.text


# --- CLI & Metadata Tests (tb_parser.py) ---


def _build_cli_argv(
  output_file: str,
  tblog_dir: str = "/tmp/logs",
  metric_specs_json: str | None = None,
  github_run_id: str = "12345",
  config_id: str = "cfg_1",
  static_metadata_json: str = "{}",
  custom_metadata_json: str = "{}",
  workload_metadata_dir: str | None = None,
) -> list[str]:
  """Builds argv list for invoking tb_parser.main()."""
  if metric_specs_json is None:
    metric_specs_json = json.dumps([
      {"name": "wall_time", "unit": "ms", "stats": [{"stat": "MEAN"}]}
    ])
  argv = [
    "tb_parser",
    "--metric_specs_json",
    metric_specs_json,
    "--tblog_dir",
    tblog_dir,
    "--output_file",
    output_file,
    "--config_id",
    config_id,
    "--benchmark_name",
    "resnet50",
    "--environment_config_id",
    "n4_16",
    "--commit_sha",
    "deadbeef",
    "--github_run_id",
    github_run_id,
    "--workflow_type",
    "PRESUBMIT",
    "--runner_label",
    "linux-x86-n4-16",
    "--branch",
    "main",
    "--run_url",
    "https://github.com/google-ml-infra/bap/actions/runs/12345",
    "--static_metadata_json",
    static_metadata_json,
    "--custom_metadata_json",
    custom_metadata_json,
  ]
  if workload_metadata_dir is not None:
    argv.extend(["--workload_metadata_dir", workload_metadata_dir])
  return argv


def test_load_dynamic_metadata_sorted_and_coerced(tmp_path, caplog):
  """Verifies dynamic metadata files are sorted deterministically and coerced."""
  (tmp_path / "02_second.json").write_text(
    json.dumps({"shared": "from_02", "count": 42, "fp16": False})
  )
  (tmp_path / "01_first.json").write_text(json.dumps({"shared": "from_01", "lr": 0.01}))
  (tmp_path / "10_last.json").write_text(json.dumps({"shared": "from_10"}))
  (tmp_path / "not_a_dict.json").write_text(json.dumps(["a", "b"]))
  (tmp_path / "invalid.json").write_text("{broken json")
  (tmp_path / "ignored.txt").write_text(json.dumps({"ignored": "yes"}))
  (tmp_path / "subdir.json").mkdir()

  with caplog.at_level(logging.WARNING):
    merged = tb_parser._load_dynamic_metadata(str(tmp_path))

  assert merged == {
    "shared": "from_10",
    "lr": "0.01",
    "count": "42",
    "fp16": "False",
  }
  assert "Skipping not_a_dict.json as it is not a JSON object." in caplog.text
  assert "Failed to parse metadata file invalid.json" in caplog.text


def test_load_dynamic_metadata_missing_dir(tmp_path):
  """Tests that None or nonexistent metadata dirs return an empty dict."""
  assert tb_parser._load_dynamic_metadata(None) == {}
  assert tb_parser._load_dynamic_metadata("") == {}
  assert tb_parser._load_dynamic_metadata(str(tmp_path / "missing")) == {}


def test_coerce_and_parse_metadata_json(caplog):
  """Verifies metadata key/value string coercion and non-object JSON handling."""
  assert tb_parser._coerce_metadata({1: 32, "flag": True}) == {
    "1": "32",
    "flag": "True",
  }
  assert tb_parser._parse_metadata_json("", "static_metadata_json") == {}
  assert tb_parser._parse_metadata_json("null", "static_metadata_json") == {}
  assert tb_parser._parse_metadata_json(
    '{"batch_size": 32, "fp16": true, "extra": {"k": 1}}',
    "custom_metadata_json",
  ) == {
    "batch_size": "32",
    "fp16": "True",
    "extra": "{'k': 1}",
  }

  with caplog.at_level(logging.WARNING):
    assert tb_parser._parse_metadata_json("[1, 2]", "custom_metadata_json") == {}
    assert tb_parser._parse_metadata_json("false", "static_metadata_json") == {}
  assert "custom_metadata_json is not a JSON object" in caplog.text
  assert "static_metadata_json is not a JSON object" in caplog.text


def test_main_creates_parent_dir_and_merges_nonstring_metadata(
  tmp_path, mock_event_accumulator
):
  """End-to-end CLI test for parent dir creation, metadata coercion, and precedence."""
  mock_event_accumulator.Tags.return_value = {"tensors": [], "scalars": ["wall_time"]}
  mock_event_accumulator.Scalars.return_value = [
    _create_fake_scalar_event(10.0),
    _create_fake_scalar_event(20.0),
    _create_fake_scalar_event(30.0),
  ]

  metadata_dir = tmp_path / "dynamic_meta"
  metadata_dir.mkdir()
  (metadata_dir / "01_a.json").write_text(
    json.dumps({"shared": "dyn_a", "dyn_order": "a"})
  )
  (metadata_dir / "02_b.json").write_text(json.dumps({"dyn_order": "b", "dyn_int": 99}))

  output_file = tmp_path / "nested" / "subdir" / "benchmark_result.json"
  argv = _build_cli_argv(
    output_file=str(output_file),
    tblog_dir=str(tmp_path),
    static_metadata_json=json.dumps({
      "batch_size": 64,
      "shared": "static",
      "static_only": 1,
    }),
    custom_metadata_json=json.dumps({
      "fp16": True,
      "shared": "custom",
      "custom_only": 2.5,
    }),
    workload_metadata_dir=str(metadata_dir),
  )

  with mock.patch.object(sys, "argv", argv):
    tb_parser.main()

  assert output_file.is_file()
  parsed_result = benchmark_result_pb2.BenchmarkResult()
  json_format.Parse(output_file.read_text(), parsed_result)

  assert parsed_result.config_id == "cfg_1"
  assert parsed_result.github_run_id == 12345
  assert len(parsed_result.stats) == 1
  assert parsed_result.stats[0].metric_name == "wall_time"
  assert parsed_result.stats[0].value.value == 20.0
  assert dict(parsed_result.metadata) == {
    "batch_size": "64",
    "static_only": "1",
    "fp16": "True",
    "custom_only": "2.5",
    "shared": "dyn_a",
    "dyn_order": "b",
    "dyn_int": "99",
  }


@pytest.mark.parametrize(
  "bad_run_id",
  ["abc", "", "0", "-42", "12.5", "9223372036854775808"],
)
def test_main_invalid_github_run_id_exits_1(tmp_path, caplog, bad_run_id):
  """Tests that invalid --github_run_id values log a clear error and exit 1."""
  output_file = tmp_path / "result.json"
  argv = _build_cli_argv(output_file=str(output_file), github_run_id=bad_run_id)

  with (
    caplog.at_level(logging.ERROR),
    mock.patch.object(sys, "argv", argv),
    pytest.raises(SystemExit) as exc_info,
  ):
    tb_parser.main()

  assert exc_info.value.code == 1
  assert "Invalid --github_run_id" in caplog.text
  assert not output_file.exists()


def test_main_invalid_metadata_json_exits_1(tmp_path, mock_event_accumulator, caplog):
  """Tests that malformed metadata JSON exits with code 1."""
  output_file = tmp_path / "result.json"
  argv = _build_cli_argv(
    output_file=str(output_file),
    custom_metadata_json="{not-valid-json",
  )

  with (
    caplog.at_level(logging.ERROR),
    mock.patch.object(sys, "argv", argv),
    pytest.raises(SystemExit) as exc_info,
  ):
    tb_parser.main()

  assert exc_info.value.code == 1
  assert "Error parsing metadata JSON" in caplog.text


def test_main_invalid_metric_specs_json_exits_1(tmp_path, caplog):
  """Tests that malformed --metric_specs_json exits with code 1."""
  output_file = tmp_path / "result.json"
  argv = _build_cli_argv(
    output_file=str(output_file),
    metric_specs_json="{bad",
  )

  with (
    caplog.at_level(logging.ERROR),
    mock.patch.object(sys, "argv", argv),
    pytest.raises(SystemExit) as exc_info,
  ):
    tb_parser.main()

  assert exc_info.value.code == 1
  assert "Failed to parse metric_specs_json" in caplog.text


def test_main_validation_error_exits_1(tmp_path, mock_event_accumulator, caplog):
  """Tests that BenchmarkResult protovalidate violations exit with code 1."""
  output_file = tmp_path / "result.json"
  argv = _build_cli_argv(output_file=str(output_file), config_id="")

  with (
    caplog.at_level(logging.ERROR),
    mock.patch.object(sys, "argv", argv),
    pytest.raises(SystemExit) as exc_info,
  ):
    tb_parser.main()

  assert exc_info.value.code == 1
  assert "Internal validation of BenchmarkResult failed" in caplog.text


def test_main_write_error_exits_1(tmp_path, mock_event_accumulator, caplog):
  """Tests that failing to write the output artifact exits with code 1."""
  argv = _build_cli_argv(output_file=str(tmp_path))

  with (
    caplog.at_level(logging.ERROR),
    mock.patch.object(sys, "argv", argv),
    pytest.raises(SystemExit) as exc_info,
  ):
    tb_parser.main()

  assert exc_info.value.code == 1
  assert "Error writing result artifact" in caplog.text


if __name__ == "__main__":
  sys.exit(pytest.main(sys.argv))

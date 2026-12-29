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

"""Script to extract statistics from TensorFlow event files and produce a BenchmarkResult JSON artifact."""

import argparse
from collections.abc import Mapping
import json
import logging
import os
from pathlib import Path
import sys
from google.protobuf import json_format, timestamp_pb2
from utils import logging_config
from utils import metric_parser
from tb_parser import tb_parser_lib
from bap_proto import benchmark_result_pb2
from protovalidate import validate, ValidationError

logger = logging.getLogger(__name__)

_MAX_INT64 = (1 << 63) - 1


def _format_validation_error(violation) -> str:
  """Formats a single protovalidate violation into a human-readable string."""
  field_path_str = ".".join(
    f"{elem.field_name}[{elem.index}]" if elem.index else elem.field_name
    for elem in violation.proto.field.elements
  )
  return f"  - Field: {field_path_str}\n    Error: {violation.proto.message}"


def _coerce_metadata(data: Mapping[object, object]) -> dict[str, str]:
  """Coerces metadata keys and values to strings for proto map<string, string>."""
  return {str(k): str(v) for k, v in data.items()}


def _parse_metadata_json(raw_json: str | None, source_name: str) -> dict[str, str]:
  """Parses a JSON metadata object string and coerces keys/values to strings."""
  if not raw_json or not raw_json.strip():
    return {}

  data = json.loads(raw_json)
  if data is None:
    return {}
  if not isinstance(data, dict):
    logger.warning("%s is not a JSON object: %s", source_name, raw_json)
    return {}
  return _coerce_metadata(data)


def _parse_github_run_id(raw_run_id: str) -> int:
  """Parses and validates --github_run_id as a positive 64-bit integer."""
  if isinstance(raw_run_id, bool):
    raise ValueError(
      f"Invalid --github_run_id '{raw_run_id}': must be a positive integer."
    )
  try:
    run_id = int(raw_run_id)
  except (TypeError, ValueError) as e:
    raise ValueError(
      f"Invalid --github_run_id '{raw_run_id}': must be a positive integer."
    ) from e

  if run_id <= 0 or run_id > _MAX_INT64:
    raise ValueError(
      f"Invalid --github_run_id '{raw_run_id}': must be a positive 64-bit integer."
    )
  return run_id


def _load_dynamic_metadata(metadata_dir: str | None) -> dict[str, str]:
  """Loads and merges all JSON metadata files from the specified directory."""
  merged_metadata: dict[str, str] = {}
  if not metadata_dir or not os.path.isdir(metadata_dir):
    return merged_metadata

  for filename in sorted(os.listdir(metadata_dir)):
    if not filename.endswith(".json"):
      continue
    file_path = os.path.join(metadata_dir, filename)
    if not os.path.isfile(file_path):
      continue
    try:
      with open(file_path, "r") as f:
        data = json.load(f)
        if isinstance(data, dict):
          # Ensure keys and values are strings as per proto map<string, string>.
          merged_metadata.update(_coerce_metadata(data))
        else:
          logger.warning("Skipping %s as it is not a JSON object.", filename)
    except Exception as e:
      logger.warning("Failed to parse metadata file %s: %s", filename, e)

  return merged_metadata


def main():
  logging_config.setup_logging()
  parser = argparse.ArgumentParser(description="Parse TensorBoard logs.")
  parser.add_argument(
    "--metric_specs_json", required=True, help="JSON list of MetricSpecs."
  )
  parser.add_argument("--tblog_dir", required=True)
  parser.add_argument(
    "--output_file", required=True, help="Full path to write the JSON benchmark result."
  )
  parser.add_argument("--config_id", required=True)
  parser.add_argument("--benchmark_name", required=True)
  parser.add_argument("--environment_config_id", required=True)
  parser.add_argument("--commit_sha", required=True)
  parser.add_argument("--github_run_id", required=True)
  parser.add_argument("--workflow_type", required=True, help="e.g. PRESUBMIT")
  parser.add_argument("--runner_label", required=True, help="e.g. linux-x86-n4-16")
  parser.add_argument("--branch", required=True, help="e.g. main")
  parser.add_argument("--run_url", required=True, help="GitHub Actions Run URL")
  parser.add_argument(
    "--static_metadata_json",
    required=False,
    default="{}",
    help="JSON map of static metadata from the registry.",
  )
  parser.add_argument(
    "--custom_metadata_json",
    required=False,
    default="{}",
    help="JSON map of custom metadata from the workflow input.",
  )
  parser.add_argument(
    "--workload_metadata_dir",
    required=False,
    help="Directory containing dynamic metadata JSON files from the workload.",
  )
  parser.add_argument(
    "--run_status",
    required=False,
    default="SUCCESS",
    help="Run status of the workload (e.g. SUCCESS or FAILURE).",
  )

  args = parser.parse_args()

  try:
    github_run_id = _parse_github_run_id(args.github_run_id)
  except ValueError as e:
    logger.error("%s", e)
    sys.exit(1)

  try:
    metric_specs = metric_parser.parse_metric_specs_from_json(args.metric_specs_json)
  except ValueError as e:
    logger.error("%s", e)
    sys.exit(1)

  tb_parser = tb_parser_lib.TensorBoardParser(metric_specs)
  allow_missing_logs = args.run_status != "SUCCESS"
  computed_stats = tb_parser.parse_and_compute(
    args.tblog_dir, allow_missing_logs=allow_missing_logs
  )

  # Merge metadata with the following priority (highest to lowest):
  # 1. Dynamic metadata (emitted by workload at runtime)
  # 2. Custom metadata (supplied via workflow input)
  # 3. Static metadata (declared in the benchmark registry)
  try:
    final_metadata = _parse_metadata_json(
      args.static_metadata_json, "static_metadata_json"
    )
    custom_metadata = _parse_metadata_json(
      args.custom_metadata_json, "custom_metadata_json"
    )
    final_metadata.update(custom_metadata)
  except json.JSONDecodeError as e:
    logger.error("Error parsing metadata JSON: %s", e)
    sys.exit(1)

  dynamic_metadata = _load_dynamic_metadata(args.workload_metadata_dir)
  final_metadata.update(dynamic_metadata)

  ts = timestamp_pb2.Timestamp()
  ts.GetCurrentTime()

  # Create BenchmarkResult message
  result = benchmark_result_pb2.BenchmarkResult(
    config_id=args.config_id,
    benchmark_name=args.benchmark_name,
    environment_config_id=args.environment_config_id,
    commit_sha=args.commit_sha,
    run_timestamp=ts,
    stats=computed_stats,
    github_run_id=github_run_id,
    workflow_type=args.workflow_type,
    run_status=args.run_status,
    runner_label=args.runner_label,
    branch=args.branch,
    run_url=args.run_url,
    metadata=final_metadata,
  )

  try:
    validate(result)
  except ValidationError as e:
    error_messages = "\n".join(_format_validation_error(v) for v in e.violations)
    logger.error(
      "Internal validation of BenchmarkResult failed:\n%s",
      error_messages,
    )
    sys.exit(1)

  # Create benchmark result artifact file
  output_path = Path(args.output_file)
  try:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
      f.write(json_format.MessageToJson(result))
    logger.info(
      "Successfully parsed TensorBoard logs and created %s.", args.output_file
    )
  except Exception as e:
    logger.error(
      "Error writing result artifact to '%s': %s",
      args.output_file,
      e,
    )
    sys.exit(1)


if __name__ == "__main__":
  main()

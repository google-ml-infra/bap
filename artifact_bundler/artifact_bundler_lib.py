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

"""
Artifact Bundler Library

This library provides logic to collect individual artifacts produced by parallel
benchmark runs and bundle them into a single, structured directory tree.
"""

import json
import logging
import shutil
from pathlib import Path
from typing import Sequence

from google.protobuf import json_format
from protovalidate import validate, ValidationError
from buf.validate.validate_pb2 import Violation
from bap_proto import benchmark_job_pb2

logger = logging.getLogger(__name__)


def _format_validation_error(violation: Violation) -> str:
  """Formats a single protovalidate violation into a human-readable string.

  Args:
      violation: A violation object from protovalidate.

  Returns:
      A formatted string describing the field and the error.
  """
  field_path_str = ".".join(
    f"{elem.field_name}[{elem.index}]" if elem.index else elem.field_name
    for elem in violation.proto.field.elements
  )
  return f"  - Field: {field_path_str}\n    Error: {violation.proto.message}"


def _resolve_within(base_dir: Path, target_path: Path) -> Path:
  """Resolves target_path and ensures it remains strictly inside base_dir.

  Args:
      base_dir: The enclosing root directory.
      target_path: The candidate path to resolve and validate.

  Returns:
      The resolved target path.

  Raises:
      ValueError: If target_path resolves outside base_dir or equal to it.
  """
  resolved_base = base_dir.resolve()
  resolved_target = target_path.resolve()
  if (
    not resolved_target.is_relative_to(resolved_base)
    or resolved_target == resolved_base
  ):
    raise ValueError(
      f"Path '{target_path}' resolves outside base directory '{base_dir}'."
    )
  return resolved_target


def _parse_and_validate_matrix(
  matrix_path: Path,
) -> Sequence[benchmark_job_pb2.BenchmarkJob]:
  """Parses matrix.json into a sequence of validated BenchmarkJob protos.

  Args:
      matrix_path: Path to the matrix.json file.

  Returns:
      A sequence of validated BenchmarkJob objects.

  Raises:
      FileNotFoundError: If the matrix.json file is missing.
      ValueError: If JSON parsing, Proto parsing, or Proto validation fails.
  """
  if not matrix_path.is_file():
    raise FileNotFoundError(f"matrix.json missing from bundle at {matrix_path}")

  try:
    with open(matrix_path, "r") as f:
      raw_data = json.load(f)
  except json.JSONDecodeError as e:
    raise ValueError(f"Failed to parse JSON from {matrix_path}: {e}") from e

  if not isinstance(raw_data, list):
    raise ValueError(
      f"Invalid matrix format in {matrix_path}: expected a JSON list, "
      f"got {type(raw_data).__name__}."
    )

  validated_jobs = []

  logger.info("Validating %d matrix entries.", len(raw_data))
  for i, item in enumerate(raw_data):
    if not isinstance(item, dict):
      raise ValueError(
        f"Matrix entry #{i} must be a JSON object, got {type(item).__name__}."
      )

    try:
      # Parse
      job = benchmark_job_pb2.BenchmarkJob()
      json_format.ParseDict(item, job, ignore_unknown_fields=True)

      # Validate
      validate(job)
      validated_jobs.append(job)

    except json_format.ParseError as e:
      raise ValueError(
        f"Matrix entry #{i} is not a valid BenchmarkJob proto: {e}"
      ) from e
    except ValidationError as e:
      error_msg = "\n".join(_format_validation_error(v) for v in e.violations)
      raise ValueError(f"Validation failed for matrix entry #{i}:\n{error_msg}") from e

  return validated_jobs


def move_root_artifacts(raw_dir: Path, final_dir: Path, job_id: str) -> None:
  """Locates and moves top-level artifacts (matrix, report) to the bundle root.

  Args:
      raw_dir: The directory containing the downloaded artifact folders.
      final_dir: The destination directory for the bundle.
      job_id: The top-level job ID.

  Raises:
      FileNotFoundError: If the matrix artifact shard or matrix.json is missing.
      ValueError: If job_id produces a shard path outside raw_dir.
  """
  # Move matrix JSON using direct lookup (avoid glob interpretation of job_id)
  matrix_dir = _resolve_within(raw_dir, raw_dir / f"shard-matrix-{job_id}")
  if not matrix_dir.is_dir():
    raise FileNotFoundError(
      f"Matrix artifact 'shard-matrix-{job_id}' not found in {raw_dir}"
    )

  src_matrix = matrix_dir / "matrix.json"
  if not src_matrix.is_file():
    raise FileNotFoundError(f"Matrix artifact 'matrix.json' not found in {matrix_dir}")

  final_dir.mkdir(parents=True, exist_ok=True)
  dest_matrix = final_dir / "matrix.json"
  shutil.move(str(src_matrix), str(dest_matrix))
  logger.info("Created %s", dest_matrix)

  # Move report (if exists)
  report_dir = _resolve_within(raw_dir, raw_dir / f"shard-ab-report-{job_id}")
  if not report_dir.is_dir():
    logger.info("No report artifact found.")
    return

  src_report = report_dir / "benchmark_report.md"
  if not src_report.is_file():
    logger.info("No report artifact found in %s.", report_dir)
    return

  dest_report = final_dir / "benchmark_report.md"
  shutil.move(str(src_report), str(dest_report))
  logger.info("Created %s", dest_report)


def _get_job_group_targets(
  job: benchmark_job_pb2.BenchmarkJob, job_id: str
) -> list[tuple[str, str]]:
  """Returns (destination_group_dir, shard_artifact_suffix) pairs for a job.

  In COLOCATED A/B mode, one BenchmarkJob produces two pairs of shards suffixed
  with -BASELINE and -EXPERIMENT, which are bundled under BASELINE/ and
  EXPERIMENT/ respectively.
  """
  if job.ab_test_group == benchmark_job_pb2.AbTestGroup.COLOCATED:
    groups = (
      benchmark_job_pb2.AbTestGroup.Name(benchmark_job_pb2.AbTestGroup.BASELINE),
      benchmark_job_pb2.AbTestGroup.Name(benchmark_job_pb2.AbTestGroup.EXPERIMENT),
    )
    return [(group, f"{job.config_id}-{group}-{job_id}") for group in groups]

  if job.ab_test_group:
    group = benchmark_job_pb2.AbTestGroup.Name(job.ab_test_group)
    return [(group, f"{job.config_id}-{group}-{job_id}")]

  return [("single_run", f"{job.config_id}-{job_id}")]


def process_benchmarks(raw_dir: Path, final_dir: Path, job_id: str) -> None:
  """Reads the matrix and moves benchmark-specific artifacts into their hierarchy.

  Args:
      raw_dir: The directory containing the downloaded artifact folders.
      final_dir: The destination directory.
      job_id: The top-level job ID.

  Raises:
      ValueError: If any destination or shard path resolves outside its base directory.
  """
  # Parse and validate matrix
  jobs = _parse_and_validate_matrix(final_dir / "matrix.json")

  # Validate all target and source paths before creating directories or moving files.
  plan: list[tuple[Path, Path, Path]] = []
  for job in jobs:
    for group, artifact_suffix in _get_job_group_targets(job, job_id):
      # Structure: <benchmark_name>/<environment_config_id>/<group|single_run>/
      dest_dir = _resolve_within(
        final_dir,
        final_dir / job.benchmark_name / job.environment_config.id / group,
      )
      res_dir = _resolve_within(
        raw_dir, raw_dir / f"shard-benchmark-result-{artifact_suffix}"
      )
      art_src = _resolve_within(
        raw_dir, raw_dir / f"shard-workload-artifacts-{artifact_suffix}"
      )
      plan.append((dest_dir, res_dir / "benchmark_result.json", art_src))

  # Organize artifacts
  for dest_dir, res_src, art_src in plan:
    dest_dir.mkdir(parents=True, exist_ok=True)

    # Move benchmark result
    dest_res = dest_dir / "benchmark_result.json"
    if res_src.is_file():
      shutil.move(str(res_src), str(dest_res))
      logger.info("Created %s", dest_res)

    # Move workload artifacts
    dest_art = dest_dir / "workload_artifacts"
    if art_src.is_dir():
      shutil.move(str(art_src), str(dest_art))
      logger.info("Created %s", dest_art)

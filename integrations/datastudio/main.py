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

"""Cloud Function for ingesting benchmark results into BigQuery.

Environment Variables:
    - DATASET_ID: Required. The BigQuery dataset ID where benchmark results are written
      (into `<project_id>.<dataset_id>.raw_benchmark_results`). Must not contain hyphens.
      (e.g., via Terraform, `gcloud functions deploy --set-env-vars`, or container env vars).
    - TEAM_GITHUB_REPO: Required. The repository name in 'org/repo' format (e.g. 'google-ml-infra/bap').
      Used to filter incoming Pub/Sub events so only matching messages are ingested.
    - PROJECT_ID: Optional. GCP project ID for BigQuery. If not set, defaults to the project ID
      associated with the BigQuery client service account / application default credentials.
    - PORT: Optional. HTTP port used by Functions Framework (defaults to "8080").

    Environment variables are injected into this script during deployment via terraform
"""

import base64
import binascii
from collections.abc import Mapping
import functools
import logging
import os
from cloudevents.http import CloudEvent
import functions_framework
from google.cloud import bigquery
from google.protobuf import json_format
from protovalidate import ValidationError, Validator

from bap_proto import benchmark_result_pb2
from bap_proto.common import workflow_type_pb2
from utils import logging_config

logging_config.setup_logging()
logger = logging.getLogger(__name__)


def get_dataset_id() -> str:
  """Retrieves and validates the BigQuery dataset ID from environment variables.

  Returns:
      The BigQuery dataset ID string.

  Raises:
      ValueError: If DATASET_ID environment variable is missing or contains hyphens.
  """
  dataset_id = os.environ.get("DATASET_ID")
  if not dataset_id:
    raise ValueError("DATASET_ID env variable is required")
  if "-" in dataset_id:
    raise ValueError("dataset_id must not contain hyphens (-)")
  return dataset_id


def get_team_github_repo() -> str:
  """Retrieves and validates the GitHub repository name from environment variables.

  Returns:
      The repository string in 'org/repo' format.

  Raises:
      ValueError: If TEAM_GITHUB_REPO environment variable is missing or not in
          'org/repo' format.
  """
  repo = os.environ.get("TEAM_GITHUB_REPO")
  if not repo:
    raise ValueError("TEAM_GITHUB_REPO environment variable is required")
  parts = repo.split("/")
  if len(parts) != 2 or not all(parts) or any(ch.isspace() for ch in repo):
    raise ValueError("team_github_repo must be in format org/repo")
  return repo


def get_project_id() -> str | None:
  """Retrieves the GCP project ID from environment variables if set.

  Returns:
      The GCP project ID string, or None if not set.
  """
  # bq client selects the project id from default credentials if not provided.
  return os.environ.get("PROJECT_ID") or None


@functools.cache
def get_bq_client() -> bigquery.Client:
  """Returns a cached BigQuery client instance.

  Returns:
      A bigquery.Client instance.
  """
  return bigquery.Client(project=get_project_id())


@functools.cache
def get_validator() -> Validator:
  """Returns a cached Protovalidate Validator instance.

  Returns:
      A protovalidate.Validator instance.
  """
  return Validator()


@functions_framework.cloud_event
def subscribe(cloud_event: CloudEvent) -> None:
  """Triggered from a message on a Cloud Pub/Sub topic via Eventarc or Push.

  Args:
      cloud_event (cloudevents.http.CloudEvent): The CloudEvent payload.

  Raises:
      ValueError: If the event data is missing, base64 decoding fails, JSON payload is
          invalid, proto parsing fails, or validation fails.
      RuntimeError: If inserting rows into BigQuery encounters errors.
  """
  event_data = cloud_event.data
  if not isinstance(event_data, Mapping):
    raise ValueError("No data in event")

  message = event_data.get("message")
  if not isinstance(message, Mapping) or "data" not in message:
    raise ValueError("No data in event")

  raw_data = message["data"]
  if not isinstance(raw_data, (str, bytes)):
    raise ValueError("No data in event")

  github_repo = get_team_github_repo()
  attributes = message.get("attributes")
  if attributes is not None and not isinstance(attributes, Mapping):
    raise ValueError("Event message attributes must be a mapping")
  repo_attr = (attributes or {}).get("repo")
  if repo_attr != github_repo:
    logger.warning(
      "Discarding message: repo attribute '%s' does not match TEAM_GITHUB_REPO '%s'",
      repo_attr,
      github_repo,
    )
    return

  try:
    decoded_bytes = base64.b64decode(raw_data, validate=True)
  except (binascii.Error, ValueError) as e:
    raise ValueError(f"Failed to base64 decode pubsub message: {e}") from e

  try:
    pubsub_message = decoded_bytes.decode("utf-8")
  except UnicodeDecodeError as e:
    raise ValueError(f"Failed to decode or parse pubsub message: {e}") from e

  bm_result = benchmark_result_pb2.BenchmarkResult()
  try:
    json_format.Parse(pubsub_message, bm_result, ignore_unknown_fields=True)
  except json_format.ParseError as e:
    raise ValueError(f"Failed to parse BenchmarkResult proto: {e}") from e

  try:
    get_validator().validate(bm_result)
  except ValidationError as e:
    raise ValueError(f"Validation failed: {e}") from e

  dataset_id = get_dataset_id()

  bq_client = get_bq_client()
  project_id = get_project_id() or bq_client.project
  if not project_id:
    raise ValueError("GCP project ID could not be determined")
  table_id = f"{project_id}.{dataset_id}.raw_benchmark_results"

  row_to_insert = {
    "run_timestamp": bm_result.run_timestamp.ToJsonString(),
    "benchmark_name": bm_result.benchmark_name,
    "environment_config_id": bm_result.environment_config_id,
    "workflow_type": workflow_type_pb2.WorkflowType.Name(bm_result.workflow_type),
    "github_repo": github_repo,
    "branch": bm_result.branch,
    "payload": pubsub_message,
  }

  errors = bq_client.insert_rows_json(table_id, [row_to_insert])
  if errors:
    raise RuntimeError(f"Encountered errors while inserting rows: {errors}")
  else:
    logger.info("Successfully inserted row into %s", table_id)


if __name__ == "__main__":
  from functions_framework._cli import _cli

  _cli(
    args=[
      "--target=subscribe",
      "--source=" + __file__,
      "--host=0.0.0.0",
      "--port=" + os.environ.get("PORT", "8080"),
    ]
  )

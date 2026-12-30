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

"""Tests for the Data Studio integration Cloud Function."""

import base64
import json
import sys
from unittest.mock import MagicMock, patch
import pytest

from integrations.datastudio import main


@pytest.fixture(autouse=True)
def set_team_github_repo_env(monkeypatch):
  """Sets default TEAM_GITHUB_REPO environment variable for tests."""
  monkeypatch.setenv("TEAM_GITHUB_REPO", "org/repo")


@pytest.fixture(autouse=True)
def clear_caches():
  """Clears cached BigQuery client and validator state around each test."""
  main.get_bq_client.cache_clear()
  main.get_validator.cache_clear()
  yield
  main.get_bq_client.cache_clear()
  main.get_validator.cache_clear()


def test_get_dataset_id(monkeypatch):
  """Tests successfully getting dataset ID from environment."""
  monkeypatch.setenv("DATASET_ID", "my_dataset")
  assert main.get_dataset_id() == "my_dataset"


def test_get_dataset_id_with_hyphen(monkeypatch):
  """Tests that dataset ID containing hyphens raises ValueError."""
  monkeypatch.setenv("DATASET_ID", "my-dataset")
  with pytest.raises(ValueError, match="dataset_id must not contain hyphens"):
    main.get_dataset_id()


def test_get_dataset_id_missing(monkeypatch):
  """Tests that missing dataset ID raises ValueError."""
  monkeypatch.delenv("DATASET_ID", raising=False)
  with pytest.raises(ValueError, match="DATASET_ID env variable is required"):
    main.get_dataset_id()


def test_get_team_github_repo(monkeypatch):
  """Tests successfully getting GitHub repo from environment."""
  monkeypatch.setenv("TEAM_GITHUB_REPO", "org/repo")
  assert main.get_team_github_repo() == "org/repo"


def test_get_team_github_repo_missing(monkeypatch):
  """Tests that missing TEAM_GITHUB_REPO raises ValueError."""
  monkeypatch.delenv("TEAM_GITHUB_REPO", raising=False)
  with pytest.raises(
    ValueError, match="TEAM_GITHUB_REPO environment variable is required"
  ):
    main.get_team_github_repo()


def test_get_team_github_repo_invalid_format_1(monkeypatch):
  """Tests that TEAM_GITHUB_REPO without slash raises ValueError."""
  monkeypatch.setenv("TEAM_GITHUB_REPO", "org_repo")
  with pytest.raises(ValueError, match="team_github_repo must be in format org/repo"):
    main.get_team_github_repo()


def test_get_team_github_repo_invalid_format_2(monkeypatch):
  """Tests that TEAM_GITHUB_REPO with extra slashes raises ValueError."""
  monkeypatch.setenv("TEAM_GITHUB_REPO", "org/repo/extra")
  with pytest.raises(ValueError, match="team_github_repo must be in format org/repo"):
    main.get_team_github_repo()


@pytest.mark.parametrize(
  "invalid_repo",
  [
    "/",
    "org/",
    "/repo",
    " org/repo",
    "org/repo ",
    "org /repo",
    "org/ repo",
    "org/\trepo",
    "   ",
  ],
)
def test_get_team_github_repo_invalid_segments_or_whitespace(monkeypatch, invalid_repo):
  """Tests that empty segments or whitespace in TEAM_GITHUB_REPO raise ValueError."""
  monkeypatch.setenv("TEAM_GITHUB_REPO", invalid_repo)
  with pytest.raises(ValueError, match="team_github_repo must be in format org/repo"):
    main.get_team_github_repo()


def test_get_project_id(monkeypatch):
  """Tests retrieving project ID from environment."""
  monkeypatch.setenv("PROJECT_ID", "my-project")
  assert main.get_project_id() == "my-project"


def test_get_project_id_unset_or_empty(monkeypatch):
  """Tests get_project_id returns None when unset or empty."""
  monkeypatch.delenv("PROJECT_ID", raising=False)
  assert main.get_project_id() is None
  monkeypatch.setenv("PROJECT_ID", "")
  assert main.get_project_id() is None


@patch("integrations.datastudio.main.bigquery.Client")
def test_get_bq_client(mock_bq_client, monkeypatch):
  """Tests BigQuery client creation, caching, and cache clearing."""
  monkeypatch.delenv("PROJECT_ID", raising=False)
  main.get_bq_client.cache_clear()
  client = main.get_bq_client()
  mock_bq_client.assert_called_once_with(project=None)
  assert client == mock_bq_client.return_value

  # Test caching
  client2 = main.get_bq_client()
  assert client2 == client
  mock_bq_client.assert_called_once_with(project=None)

  # Test cache_clear triggers fresh instantiation
  main.get_bq_client.cache_clear()
  main.get_bq_client()
  assert mock_bq_client.call_count == 2


@patch("integrations.datastudio.main.bigquery.Client")
def test_get_bq_client_with_project_id(mock_bq_client, monkeypatch):
  """Tests that get_bq_client forwards PROJECT_ID to bigquery.Client."""
  monkeypatch.setenv("PROJECT_ID", "configured-project")
  main.get_bq_client.cache_clear()
  client = main.get_bq_client()
  mock_bq_client.assert_called_once_with(project="configured-project")
  assert client == mock_bq_client.return_value


@patch("integrations.datastudio.main.Validator")
def test_get_validator(mock_validator):
  """Tests validator creation, caching, and cache clearing."""
  main.get_validator.cache_clear()
  validator = main.get_validator()
  mock_validator.assert_called_once()
  assert validator == mock_validator.return_value

  # Test caching
  validator2 = main.get_validator()
  assert validator2 == validator
  mock_validator.assert_called_once()

  # Test cache_clear triggers fresh instantiation
  main.get_validator.cache_clear()
  main.get_validator()
  assert mock_validator.call_count == 2


def test_subscribe_missing_data():
  """Tests subscribe function when event data is missing."""
  cloud_event = MagicMock()
  cloud_event.data = {}
  with pytest.raises(ValueError, match="No data in event"):
    main.subscribe(cloud_event)


@pytest.mark.parametrize(
  "event_data",
  [
    None,
    "not-a-mapping",
    ["not-a-mapping"],
    {"message": None},
    {"message": "not-a-mapping"},
    {"message": {}},
    {"message": {"data": None}},
    {"message": {"data": 123}},
  ],
)
def test_subscribe_invalid_event_data_structure(event_data):
  """Tests subscribe raises ValueError for non-mapping or missing event data."""
  cloud_event = MagicMock()
  cloud_event.data = event_data
  with pytest.raises(ValueError, match="No data in event"):
    main.subscribe(cloud_event)


@pytest.mark.parametrize(
  "bad_b64",
  [
    "invalid-base64-!@#",
    "YWJj!===",
    "abc$defg",
    "aGVs!bG8=",
    "YWJjé",
  ],
)
def test_subscribe_invalid_base64(bad_b64):
  """Tests subscribe rejects invalid base64 characters strictly."""
  cloud_event = MagicMock()
  cloud_event.data = {"message": {"data": bad_b64, "attributes": {"repo": "org/repo"}}}
  with pytest.raises(ValueError, match="Failed to base64 decode pubsub message"):
    main.subscribe(cloud_event)


def test_subscribe_invalid_utf8():
  """Tests subscribe raises ValueError when decoded bytes are not valid UTF-8."""
  invalid_utf8_b64 = base64.b64encode(b"\xff\xfe").decode("utf-8")
  cloud_event = MagicMock()
  cloud_event.data = {
    "message": {"data": invalid_utf8_b64, "attributes": {"repo": "org/repo"}}
  }
  with pytest.raises(ValueError, match="Failed to decode or parse pubsub message"):
    main.subscribe(cloud_event)


def test_subscribe_invalid_json():
  """Tests subscribe function with invalid JSON payload."""
  invalid_json_b64 = base64.b64encode(b"not json").decode("utf-8")
  cloud_event = MagicMock()
  cloud_event.data = {
    "message": {"data": invalid_json_b64, "attributes": {"repo": "org/repo"}}
  }
  with pytest.raises(ValueError, match="Failed to parse BenchmarkResult proto"):
    main.subscribe(cloud_event)


@patch("integrations.datastudio.main.json_format.Parse")
def test_subscribe_proto_parse_error(mock_parse):
  """Tests subscribe function when BenchmarkResult proto parsing fails."""
  valid_json_b64 = base64.b64encode(b'{"some": "data"}').decode("utf-8")
  cloud_event = MagicMock()
  cloud_event.data = {
    "message": {"data": valid_json_b64, "attributes": {"repo": "org/repo"}}
  }
  mock_parse.side_effect = main.json_format.ParseError("parse error")

  with pytest.raises(ValueError, match="Failed to parse BenchmarkResult proto"):
    main.subscribe(cloud_event)


@patch("integrations.datastudio.main.json_format.Parse")
@patch("integrations.datastudio.main.get_validator")
def test_subscribe_validation_error(mock_get_validator, mock_parse):
  """Tests subscribe function when BenchmarkResult validation fails."""
  valid_json_b64 = base64.b64encode(b'{"some": "data"}').decode("utf-8")
  cloud_event = MagicMock()
  cloud_event.data = {
    "message": {"data": valid_json_b64, "attributes": {"repo": "org/repo"}}
  }

  mock_validator = MagicMock()
  mock_validator.validate.side_effect = main.ValidationError(
    msg="validation error", violations=[]
  )
  mock_get_validator.return_value = mock_validator

  with pytest.raises(ValueError, match="Validation failed"):
    main.subscribe(cloud_event)


@patch("integrations.datastudio.main.logger")
@patch("integrations.datastudio.main.json_format.Parse")
@patch("integrations.datastudio.main.get_validator")
@patch("integrations.datastudio.main.get_team_github_repo")
@patch("integrations.datastudio.main.get_dataset_id")
@patch("integrations.datastudio.main.get_project_id")
@patch("integrations.datastudio.main.get_bq_client")
@patch("integrations.datastudio.main.benchmark_result_pb2.BenchmarkResult")
def test_subscribe_success(
  mock_benchmark_result,
  mock_get_bq_client,
  mock_get_project_id,
  mock_get_dataset_id,
  mock_get_team_github_repo,
  mock_get_validator,
  mock_parse,
  mock_logger,
):
  """Tests successful processing and insertion into BigQuery."""
  payload_str = '{"some": "data"}'
  valid_json_b64 = base64.b64encode(payload_str.encode("utf-8")).decode("utf-8")
  cloud_event = MagicMock()
  cloud_event.data = {
    "message": {"data": valid_json_b64, "attributes": {"repo": "my-org/my-repo"}}
  }

  mock_get_team_github_repo.return_value = "my-org/my-repo"
  mock_get_dataset_id.return_value = "my_dataset"
  mock_get_project_id.return_value = "my_project"

  mock_bq_client = MagicMock()
  mock_bq_client.insert_rows_json.return_value = []
  mock_get_bq_client.return_value = mock_bq_client

  mock_bm_result = MagicMock()
  mock_bm_result.run_timestamp.ToJsonString.return_value = "2023-01-01T00:00:00Z"
  mock_bm_result.benchmark_name = "test_bench"
  mock_bm_result.environment_config_id = "env-123"
  mock_bm_result.workflow_type = 1
  mock_bm_result.branch = "main"

  with patch(
    "integrations.datastudio.main.workflow_type_pb2.WorkflowType.Name",
    return_value="CONTINUOUS",
  ):
    mock_benchmark_result.return_value = mock_bm_result

    main.subscribe(cloud_event)

    mock_bq_client.insert_rows_json.assert_called_once()
    table_id, rows = mock_bq_client.insert_rows_json.call_args[0]

    assert table_id == "my_project.my_dataset.raw_benchmark_results"
    assert len(rows) == 1
    assert rows[0]["run_timestamp"] == "2023-01-01T00:00:00Z"
    assert rows[0]["benchmark_name"] == "test_bench"
    assert rows[0]["github_repo"] == "my-org/my-repo"
    assert rows[0]["workflow_type"] == "CONTINUOUS"
    assert rows[0]["payload"] == payload_str

    mock_logger.info.assert_called_once()
    assert "Successfully inserted row" in mock_logger.info.call_args[0][0]


@patch("integrations.datastudio.main.json_format.Parse")
@patch("integrations.datastudio.main.get_validator")
@patch("integrations.datastudio.main.get_team_github_repo")
@patch("integrations.datastudio.main.get_bq_client")
@patch("integrations.datastudio.main.benchmark_result_pb2.BenchmarkResult")
def test_subscribe_bq_insert_error(
  mock_benchmark_result,
  mock_get_bq_client,
  mock_get_team_github_repo,
  mock_get_validator,
  mock_parse,
):
  """Tests subscribe function handling BigQuery insertion row errors."""
  payload_str = '{"some": "data"}'
  valid_json_b64 = base64.b64encode(payload_str.encode("utf-8")).decode("utf-8")
  cloud_event = MagicMock()
  cloud_event.data = {
    "message": {"data": valid_json_b64, "attributes": {"repo": "org/repo"}}
  }

  mock_get_team_github_repo.return_value = "org/repo"

  mock_bq_client = MagicMock()
  mock_bq_client.insert_rows_json.return_value = [
    {"index": 0, "errors": [{"reason": "invalid"}]}
  ]
  mock_get_bq_client.return_value = mock_bq_client

  with patch("integrations.datastudio.main.get_project_id", return_value="proj"):
    with patch("integrations.datastudio.main.get_dataset_id", return_value="ds"):
      with patch(
        "integrations.datastudio.main.workflow_type_pb2.WorkflowType.Name",
        return_value="PR",
      ):
        with pytest.raises(
          RuntimeError, match="Encountered errors while inserting rows"
        ):
          main.subscribe(cloud_event)


@patch("integrations.datastudio.main.json_format.Parse")
@patch("integrations.datastudio.main.get_validator")
@patch("integrations.datastudio.main.get_team_github_repo")
@patch("integrations.datastudio.main.get_bq_client")
@patch("integrations.datastudio.main.benchmark_result_pb2.BenchmarkResult")
def test_subscribe_bq_insert_exception(
  mock_benchmark_result,
  mock_get_bq_client,
  mock_get_team_github_repo,
  mock_get_validator,
  mock_parse,
):
  """Tests subscribe function handling BigQuery insertion exception."""
  payload_str = '{"some": "data"}'
  valid_json_b64 = base64.b64encode(payload_str.encode("utf-8")).decode("utf-8")
  cloud_event = MagicMock()
  cloud_event.data = {
    "message": {"data": valid_json_b64, "attributes": {"repo": "org/repo"}}
  }

  mock_get_team_github_repo.return_value = "org/repo"

  mock_bq_client = MagicMock()
  mock_bq_client.insert_rows_json.side_effect = Exception("bq error")
  mock_get_bq_client.return_value = mock_bq_client

  with patch("integrations.datastudio.main.get_project_id", return_value="proj"):
    with patch("integrations.datastudio.main.get_dataset_id", return_value="ds"):
      with patch(
        "integrations.datastudio.main.workflow_type_pb2.WorkflowType.Name",
        return_value="PR",
      ):
        with pytest.raises(Exception, match="bq error"):
          main.subscribe(cloud_event)


@patch("integrations.datastudio.main.logger")
def test_subscribe_discard_different_repo(mock_logger):
  """Tests discarding messages when repo attribute does not match target repo."""
  payload_str = '{"some": "data"}'
  valid_json_b64 = base64.b64encode(payload_str.encode("utf-8")).decode("utf-8")
  cloud_event = MagicMock()
  cloud_event.data = {
    "message": {
      "data": valid_json_b64,
      "attributes": {"repo": "different/repo"},
    }
  }

  main.subscribe(cloud_event)
  mock_logger.warning.assert_called_once()
  assert "Discarding message" in mock_logger.warning.call_args[0][0]


@patch("integrations.datastudio.main.logger")
def test_subscribe_discard_missing_repo(mock_logger):
  """Tests discarding messages when repo attribute is missing."""
  payload_str = '{"some": "data"}'
  valid_json_b64 = base64.b64encode(payload_str.encode("utf-8")).decode("utf-8")
  cloud_event = MagicMock()
  cloud_event.data = {"message": {"data": valid_json_b64}}

  main.subscribe(cloud_event)
  mock_logger.warning.assert_called_once()
  assert "Discarding message" in mock_logger.warning.call_args[0][0]


@patch("integrations.datastudio.main.get_bq_client")
@patch("integrations.datastudio.main.logger")
def test_subscribe_discard_null_attributes(mock_logger, mock_get_bq_client):
  """Tests discarding messages safely when attributes is explicitly None."""
  payload_str = '{"some": "data"}'
  valid_json_b64 = base64.b64encode(payload_str.encode("utf-8")).decode("utf-8")
  cloud_event = MagicMock()
  cloud_event.data = {"message": {"data": valid_json_b64, "attributes": None}}

  main.subscribe(cloud_event)
  mock_logger.warning.assert_called_once()
  assert "Discarding message" in mock_logger.warning.call_args[0][0]
  mock_get_bq_client.assert_not_called()


def test_subscribe_non_mapping_attributes():
  """Tests subscribe raises ValueError when attributes is not a mapping."""
  valid_json_b64 = base64.b64encode(b"{}").decode("utf-8")
  cloud_event = MagicMock()
  cloud_event.data = {"message": {"data": valid_json_b64, "attributes": ["org/repo"]}}

  with pytest.raises(ValueError, match="Event message attributes must be a mapping"):
    main.subscribe(cloud_event)


def _make_benchmark_cloud_event(
  extra_fields: dict | None = None, repo: str = "google-ml-infra/bap"
) -> tuple[MagicMock, str]:
  """Builds a CloudEvent containing a valid JSON-encoded BenchmarkResult."""
  payload: dict = {
    "configId": "cfg-1",
    "commitSha": "abc1234",
    "runTimestamp": "2026-01-01T00:00:00Z",
    "githubRunId": "42",
    "runnerLabel": "linux-x86-n4-16",
    "branch": "main",
    "runUrl": "https://github.com/google-ml-infra/bap/actions/runs/42",
    "workflowType": "POSTSUBMIT",
    "benchmarkName": "my_benchmark",
    "environmentConfigId": "env-1",
  }
  if extra_fields:
    payload.update(extra_fields)
  payload_str = json.dumps(payload)
  encoded = base64.b64encode(payload_str.encode("utf-8")).decode("utf-8")
  cloud_event = MagicMock()
  cloud_event.data = {"message": {"data": encoded, "attributes": {"repo": repo}}}
  return cloud_event, payload_str


@patch("integrations.datastudio.main.bigquery.Client")
def test_subscribe_ignores_unknown_proto_fields(mock_bq_client_cls, monkeypatch):
  """Tests real proto parsing/validation tolerates unknown forward-compatible fields."""
  monkeypatch.setenv("TEAM_GITHUB_REPO", "google-ml-infra/bap")
  monkeypatch.setenv("DATASET_ID", "bap_dataset")
  monkeypatch.setenv("PROJECT_ID", "bap-project")

  mock_bq_client = MagicMock()
  mock_bq_client.insert_rows_json.return_value = []
  mock_bq_client_cls.return_value = mock_bq_client

  cloud_event, payload_str = _make_benchmark_cloud_event(
    extra_fields={
      "unknownFutureField": "future-value",
      "unknownNestedObject": {"nestedKey": 123},
    }
  )

  main.subscribe(cloud_event)

  mock_bq_client_cls.assert_called_once_with(project="bap-project")
  mock_bq_client.insert_rows_json.assert_called_once()
  table_id, rows = mock_bq_client.insert_rows_json.call_args[0]
  assert table_id == "bap-project.bap_dataset.raw_benchmark_results"
  assert len(rows) == 1
  assert rows[0]["benchmark_name"] == "my_benchmark"
  assert rows[0]["environment_config_id"] == "env-1"
  assert rows[0]["workflow_type"] == "POSTSUBMIT"
  assert rows[0]["github_repo"] == "google-ml-infra/bap"
  assert rows[0]["branch"] == "main"
  assert rows[0]["payload"] == payload_str


@patch("integrations.datastudio.main.bigquery.Client")
def test_subscribe_falls_back_to_bq_client_project_when_unset(
  mock_bq_client_cls, monkeypatch
):
  """Tests subscribe falls back to bq_client.project when PROJECT_ID is unset."""
  monkeypatch.setenv("TEAM_GITHUB_REPO", "google-ml-infra/bap")
  monkeypatch.setenv("DATASET_ID", "bap_dataset")
  monkeypatch.delenv("PROJECT_ID", raising=False)

  mock_bq_client = MagicMock()
  mock_bq_client.project = "adc-default-project"
  mock_bq_client.insert_rows_json.return_value = []
  mock_bq_client_cls.return_value = mock_bq_client

  cloud_event, _ = _make_benchmark_cloud_event()

  main.subscribe(cloud_event)

  mock_bq_client_cls.assert_called_once_with(project=None)
  table_id, _ = mock_bq_client.insert_rows_json.call_args[0]
  assert table_id == "adc-default-project.bap_dataset.raw_benchmark_results"


@patch("integrations.datastudio.main.bigquery.Client")
def test_subscribe_missing_project_id_everywhere_raises(
  mock_bq_client_cls, monkeypatch
):
  """Tests subscribe raises ValueError if PROJECT_ID and client.project are None."""
  monkeypatch.setenv("TEAM_GITHUB_REPO", "google-ml-infra/bap")
  monkeypatch.setenv("DATASET_ID", "bap_dataset")
  monkeypatch.delenv("PROJECT_ID", raising=False)

  mock_bq_client = MagicMock()
  mock_bq_client.project = None
  mock_bq_client_cls.return_value = mock_bq_client

  cloud_event, _ = _make_benchmark_cloud_event()

  with pytest.raises(ValueError, match="GCP project ID could not be determined"):
    main.subscribe(cloud_event)
  mock_bq_client.insert_rows_json.assert_not_called()


if __name__ == "__main__":
  sys.exit(pytest.main(sys.argv))

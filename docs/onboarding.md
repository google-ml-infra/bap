# Onboarding Guide: BAP (Benchmarking Automation Platform)

## Quick Links

-   [GitHub Repository](https://github.com/google-ml-infra/bap)
-   [Reusable Workflow](https://github.com/google-ml-infra/bap/blob/main/.github/workflows/run-benchmarks.yaml)

### Schema Definitions

-   [benchmark_registry.proto](https://github.com/google-ml-infra/bap/blob/main/bap_proto/benchmark_registry.proto)
-   [benchmark_result.proto](https://github.com/google-ml-infra/bap/blob/main/bap_proto/benchmark_result.proto)

## Overview

This guide provides instructions to run benchmarks on BAP (Benchmarking Automation Platform). BAP is GitHub-native and makes use of GitHub Actions to administer benchmarks.

The system is designed to execute any GitHub Action as a workload (e.g., standard Python scripts, Bazel targets, or custom user-defined actions), provided it adheres to the metric reporting contract.

The system follows two simple contracts:

1. **Input**: A benchmark registry (e.g., benchmark_registry.pbtxt) defining the workload action and its inputs, along with environment requirements and other metadata.
2. **Output**: Metric data written to TensorFlow event files and arbitrary files written to the workload artifacts directory.

Our platform handles the following:

- Provisioning the correct GitHub Actions runners, including K8s multi-host JobSets (e.g., multi-node TPUs).
- Converting defined benchmarks and environment requirements into GitHub Actions jobs.
- Securely executing the specified workload action.
- TensorFlow event file parsing and statistic computation.
- Static threshold analysis and regression detection.
- A/B testing and regression detection.
- Publishing results to Google Cloud Pub/Sub for downstream consumption.
- Bundling all benchmark results, benchmark report, and workload artifacts into a single GitHub Actions artifact per top-level job.

## Create a workflow file

First, in your own repository, create a new workflow file in `.github/workflows/` for running benchmarks.

```yaml
name: Run presubmit benchmarks

on:
  pull_request:
    paths:
      - './**'

permissions:
  contents: read
  pull-requests: write # Required for posting benchmark PR comments

jobs:
  run_benchmarks:
    uses: google-ml-infra/bap/.github/workflows/run_benchmarks.yml@<commit | branch | tag>
    with:
      registry_file: "./my_registry.pbtxt"
      bap_ref: <commit | branch | tag>
      publish_metrics: true
```

### Required permissions

`contents: read` and `pull-requests: write` permissions are required in the caller workflow.

### Workflow Inputs

The reusable workflow supports the following inputs:

| Input | Required | Default | Description |
| :--- | :--- | :--- | :--- |
| `registry_file` | **Yes** | - | Path to the `.pbtxt` benchmark registry file relative to the repository root. |
| `benchmark_filter` | No | `""` | Regex to filter by benchmark name (e.g. `resnet.*`). |
| `environment_filter` | No | `""` | Regex to filter by environment configuration ID (e.g. `a100.*`). |
| `tag_filter` | No | `""` | Space-separated list of tags. Benchmarks and/or environment configs must match at least one (e.g. `gpu`). |
| `bap_ref` | No | `main` | The branch, tag, or SHA of google-ml-infra/bap to use. For production, use the same stable tag or SHA that's used to pin the reusable workflow file version (e.g. "v1.5.0" for "google-ml-infra/bap/.github/workflows/run-benchmarks.yaml@v1.5.0"). |
| `job_id` | No | Random | A unique identifier for the top-level job (e.g. `e2e-test`). Used to namespace artifacts. If empty, a random ID is generated. |
| `ab_mode` | No | `false` | If `true`, runs A/B comparison (baseline vs experiment) and generates an A/B report. |
| `experiment_ref` | No | Current SHA / PR head | The git ref (SHA, branch, tag) of the user repository to benchmark, or the candidate ref in A/B mode. Defaults to current commit/branch. Useful when invoking against a specific commit. |
| `baseline_ref` | No | PR Base or main | Git ref for the baseline in A/B mode. Defaults to PR base or main. |
| `post_pr_comment` | No | `false` | If `true`, posts the benchmark report as a sticky comment on the PR. |
| `publish_metrics` | No | `false` | If `true`, publishes benchmark results to Google Cloud Pub/Sub. |
| `pub_sub_gcp_project_id` | No | `ml-oss-benchmarking-production` | GCP project ID for Pub/Sub. |
| `pub_sub_gcp_topic_id` | No | `public-results-prod` | Pub/Sub topic ID to publish results to. |
| `runner` | No | `linux-x86-n4-16` | The runner label to use for standard jobs. |
| `custom_env_vars` | No | `""` | Multi-line string of environment variables to inject into the runner environment (formatted like a `.env` file). |
| `custom_metadata` | No | `{}` | JSON string of metadata to append to the benchmark result. Overwrites static metadata from the registry but is overwritten by dynamic metadata from the workload. |
| `halt_for_connection` | No | `false` | If `true`, halts the benchmark runner before workload execution and waits for a remote debugging connection. |

### Workflow Secrets

The reusable workflow supports the following optional secrets (passed via the `secrets:` block on the caller job):

| Secret | Required | Description |
| :--- | :--- | :--- |
| `HF_TOKEN` | No | Hugging Face token to inject as `HF_TOKEN` into the runner environment. |

### Workflow Outputs

The reusable workflow exposes the following outputs which can be used by downstream jobs in your caller workflow:

| Output | Description |
| :--- | :--- |
| `job_id` | The unique identifier for the top-level job. Useful for locating artifacts. |

### Workflow Type Inference

The [workflow type](https://github.com/google-ml-infra/bap/blob/main/bap_proto/common/workflow_type.proto) for a benchmark run is automatically inferred based on the GitHub event that triggered the workflow. This value is attached to the generated benchmark results as metadata, allowing downstream consumers (e.g., dashboards, Pub/Sub pipelines) to correctly categorize the data.

| GitHub Event | BAP Workflow Type |
| :--- | :--- |
| `pull_request`, `pull_request_target`, `merge_group` | `PRESUBMIT` |
| `push`, `release` | `POSTSUBMIT` |
| `schedule` | `SCHEDULED` |
| `workflow_dispatch`, `repository_dispatch`, and all other events | `MANUAL` |

## Create benchmark registry

Next, create a benchmark registry file (.pbtxt) based on the [benchmark_registry.proto](https://github.com/google-ml-infra/bap/blob/main/bap_proto/benchmark_registry.proto) schema. This file defines what code to run and how to run it.

### Defining workloads

The registry uses a flexible schema where you define a workload by specifying an Action to execute and a map of inputs to pass to that action.

We provide standard workload executors for Python and Bazel, but you are fully empowered to define your own custom action in your repository and reference it here.

#### Workload inputs

You can define base inputs in the `workload.action_inputs` block of the benchmark registry and environment-specific overrides or extensions in the `environment_configs.workload_action_inuts` block.

For our standard executors, we support "extension" inputs (suffixed with `_hw`) that allow you to append flags instead of overwriting them.

Note: The platform performs a simple dictionary merge on inputs. If a key in `environment_configs.workload_action_inputs` matches a key in the base `workload.action_inputs`, the value from `environment_configs.workload_action_inputs` will completely overwrite the base value. For best practice, if you are creating your own custom action and want to support appending values (like adding extra flags instead of replacing them), you should define distinct input keys in your action definition (e.g., flags and flags_hw). Your action's script is then responsible for concatenating them.

#### Python Executor

- Local reference: `./ml_actions/./actions/workload_executors/python`
- Remote reference: `google-ml-infra/bap/./actions/workload_executors/python@<commit-sha>`

| Input | Required | Description |
| :--- | :--- | :--- |
| `python_version` | **Yes** | Python version to use (e.g. 3.10). |
| `script_path` | **Yes** | Path to the benchmark script, relative to the repo root. |
| `project_path` | No | Path to the project directory, relative to repo root. Defaults to `.`. |
| `extras` | No | Base comma-separated list of extras. |
| `extras_hw` | No | Comma-separated list of hardware-specific extras. This list is appended to extras. |
| `runtime_flags` | No |  Base runtime flags to pass to the benchmark script. |
| `runtime_flags_hw` | No |  Hardware-specific runtime flags, appended to runtime_flags. |
| `teardown` | No | If `"true"`, deletes the isolated virtual environment (`.venv`) created for the run. |

#### Bazel Executor

- Local reference: `./ml_actions/./actions/workload_executors/bazel`
- Remote reference: `google-ml-infra/bap/./actions/workload_executors/bazel@<commit-sha>`

| Input | Required | Description |
| :--- | :--- | :--- |
| `target` | **Yes** | The Bazel target to run (e.g. //benchmarks:my_test). |
| `bazel_run_flags` | No | Base flags to pass to the bazel run command. |
| `bazel_run_flags_hw` | No | Base flags to pass to the bazel run command. |
| `runtime_flags` | No | Base runtime flags passed to the binary.
| `runtime_flags_hw` | No | Hardware-specific runtime flags, appended to runtime_flags. |
| `teardown` | No | If `"true"`, runs `bazel clean --expunge` at the end of the run to reclaim the entire output base (including caches and external repos). |

**Note for Multi-Host Workloads**: If your benchmark runs in a multi-host distributed environment (e.g., multi-node TPU K8s JobSets), Bazel strips out Kubernetes networking variables by default. You must explicitly pass these variables into the sandbox so your script can read them. Add `--action_env=JOB_COMPLETION_INDEX` to your `bazel_run_flags` to expose the pod rank, along with any other custom distributed coordination variables (e.g., `--action_env=JAX_COORDINATOR_ADDRESS`).

#### Custom Executor

If you define your own custom GitHub Action to execute workloads, you can reference it either locally (from your repository) or remotely:

1. **Local Action (in your repository)**:
   - Prefix the path with `./user_repo/` relative to your repository root (e.g., `./user_repo/.github/actions/my_custom_executor`), as BAP checks out your repository under `user_repo`.
   - Local actions starting with `./` do not require organization allowlisting or SHA pinning.
2. **Remote Action (`<org>/<repo>/<path>@<sha>`)**:
   - **SHA Pinning**: Remote actions must be pinned to a full 40-character commit SHA or a `sha256:` digest (e.g., `my-org/my-repo/actions/my_executor@0123456789abcdef0123456789abcdef01234567`). Branch names and tags (such as `@main` or `@v1`) are rejected by registry security validation.
   - **Trusted Organization Allowlist**: The GitHub organization (`<org>`) must be present in BAP's [`security_policy.json`](https://github.com/google-ml-infra/bap/blob/main/validate_registry/security_policy.json) `trusted_orgs` allowlist. To add your organization, please [submit a trusted organization request](https://github.com/google-ml-infra/bap/issues/new?template=trusted-org-request.md) or open a pull request updating `validate_registry/security_policy.json`.

### Defining metrics

A key part of the registry is defining metrics. You must specify the `metrics.name` field, which must exactly match the tag name used in the TensorFlow event files generated by your benchmark script.

Within the metrics block, you specify the statistics (stats) to be calculated (e.g., MEAN, P99) and can optionally configure static threshold analysis using the comparison block.

### Example 1: Bazel workload

This example uses the standard Bazel executor.

```proto
benchmarks {
  name: "my_bazel_benchmark"
  description: "Runs a simple Bazel target."
  owner: "my-team"

  workload {
    # Point to the standard Bazel executor
    action: "./ml_actions/./actions/workload_executors/bazel"

    action_inputs { key: "target" value: "//my_project:my_benchmark_binary" }

    # Base runtime flags
    action_inputs { key: "runtime_flags" value: "--model_name=resnet" }
  }

  environment_configs {
    id: "cpu_standard"
    runner_label: "linux-x86-n4-16"
    container_image: "us-docker.pkg.dev/my-project/images/cpu-test:latest"

    # Environment-specific build flags
    workload_action_inputs { key: "bazel_run_flags_hw" value: "--config=linux_cpu_opt" }

    # Environment-specific runtime flags
    workload_action_inputs { key: "runtime_flags_hw" value: "--precision=fp32" }
  }

  metrics {
    # REQUIRED: Must match the TensorBoard tag name (e.g., 'wall_time' in the log)
    name: "wall_time"
    unit: "ms"

    stats {
      stat: MEAN
      comparison: {
        # Configures threshold analysis.
        # For static analysis: compares against baseline.value.
        # For A/B testing: compares experiment vs baseline using threshold %.
        baseline { value: 100.0 }
        threshold { value: 0.1 } # 10% tolerance
        improvement_direction: LESS
      }
    }

    stats {
      stat: P99
    }
  }
}
```

### Example 2: Python workload

This example uses the standard Python executor. It defines base dependencies (`test`) and appends environment-specific dependencies (`cuda`) and flags (`--use_gpu`) for the GPU config.

```proto
benchmarks {
  name: "my_python_benchmark"
  description: "Runs a Python script."
  owner: "my-team"

  workload {
    # Point to the standard Python executor using the local path
    action: "./ml_actions/./actions/workload_executors/python"

    # Base inputs
    action_inputs { key: "script_path" value: "./scripts/run_pallas.py" }
    action_inputs { key: "python_version" value: "3.11" }
    action_inputs { key: "project_path" value: "." }

    # Base extras (e.g. pip install .[test])
    action_inputs { key: "extras" value: "test" }

    # Base flags
    action_inputs { key: "runtime_flags" value: "--model_name=my_kernel" }
  }

  environment_configs {
    id: "gpu_l4"
    runner_label: "linux-x86-a4-224-l4-gpu"
    container_image: "us-docker.pkg.dev/my-project/images/gpu-test:latest"

    # Environment extensions (merged into the inputs above)
    # Appends 'cuda' -> pip install .[test,cuda]
    workload_action_inputs { key: "extras_hw" value: "cuda" }

    # Appends flag -> python script.py ... --use_gpu
    workload_action_inputs { key: "runtime_flags_hw" value: "--use_gpu" }
  }

  metrics {
    # REQUIRED: Must match the TensorBoard tag name
    name: "throughput"
    unit: "samples/sec"

    stats {
      stat: MEAN
      comparison: {
        baseline { value: 5000.0 }
        threshold { value: 0.05 }
        improvement_direction: GREATER
      }
    }

    stats {
      stat: MIN
    }
  }
}
```

## Output Metrics and Artifacts

Your benchmark script will need to log metrics using TensorFlow event files to integrate with the platform.

The reusable workflow injects three standard environment variables into your workload's execution environment to handle outputs:

| Variable | Required | Description |
| :--- | :---  | :--- |
| `TENSORBOARD_OUTPUT_DIR` | **Yes** | Directory where TensorFlow event files must be written for metric parsing. |
| `WORKLOAD_ARTIFACTS_DIR` | No | Directory where arbitrary files (e.g., logits, images, debug logs) can be written. |
| `WORKLOAD_METADATA_DIR` | No | Directory where JSON files containing dynamic metadata (e.g., software versions, hardware IDs) can be written. |

### Multi-Host (Distributed) Workloads

If your benchmark executes in a multi-host K8s environment (e.g., TPU multi-node JobSets), the underlying infrastructure runs your workload script simultaneously across all worker pods in the topology.

BAP **only reads output from the coordinator pod (Pod 0 / Rank 0)** and automatically syncs its output directories back to the central runner. To prevent redundant operations, **we strongly encourage restricting all file I/O to Pod 0** rather than writing metrics or artifacts to disk from other worker pods.

Example using JAX:

```python
import jax
import os

# Ensure only the coordinator executes I/O operations
if jax.process_index() == 0:
  # Write TensorBoard logs to TENSORBOARD_OUTPUT_DIR
  # Write artifacts to WORKLOAD_ARTIFACTS_DIR
  pass
```

### Logging Metrics (TensorBoard)

The platform parses both V1 (Scalar) and V2 (Tensor) event formats. You can use any standard writer library:

- [TensorFlow](https://pypi.org/project/tensorflow/)(`tf.summary`): Writes V2 Tensor events.
- [tensorboardX](https://pypi.org/project/tensorboardX/): Writes V1 Scalar events (Ideal for PyTorch users).
- [TensorBoard](https://pypi.org/project/tensorboard/): Writes V1 Scalar events (Lightweight, no TensorFlow dependency).

#### Option 1: Using TensorFlow (V2)

Standard approach if your workload already uses TensorFlow.

```python
import tensorflow as tf
import os
import sys
import numpy as np

# Get the output directory from the platform.
tblog_dir = os.environ.get("TENSORBOARD_OUTPUT_DIR")

if not tblog_dir:
  print("Error: TENSORBOARD_OUTPUT_DIR env var not set.", file=sys.stderr)
  sys.exit(1)

fake_data = np.array([101.2, 100.5, 102.1, 99.8, 101.5])

try:
  # Uses the V2 'tensor' bucket
  writer = tf.summary.create_file_writer(tblog_dir)
  with writer.as_default():
    for i, value in enumerate(fake_data):
      # The tag "wall_time" MUST match the "name" in your MetricSpec.
      tf.summary.scalar("wall_time", value, step=i)

  writer.flush()
  writer.close()
  print("Successfully wrote metrics.")

except Exception as e:
  print(f"Error writing TensorBoard logs: {e}", file=sys.stderr)
  sys.exit(1)
```

#### Option 2: Using tensorboardX (V1)

Recommended for PyTorch users or lightweight scripts avoiding a heavy TensorFlow installation.

```python
import os
import sys
from tensorboardX import SummaryWriter

tblog_dir = os.environ.get("TENSORBOARD_OUTPUT_DIR")

if not tblog_dir:
  print("Error: TENSORBOARD_OUTPUT_DIR env var not set.", file=sys.stderr)
  sys.exit(1)

fake_data = [101.2, 100.5, 102.1, 99.8, 101.5]

try:
  # Uses the V1 'simple_value' bucket
  writer = SummaryWriter(log_dir=tblog_dir)

  for i, value in enumerate(fake_data):
    # The tag "wall_time" MUST match the "name" in your MetricSpec.
    writer.add_scalar("wall_time", value, global_step=i)

  writer.close()
  print("Successfully wrote metrics.")

except Exception as e:
  print(f"Error writing TensorBoard logs: {e}", file=sys.stderr)
  sys.exit(1)
```

#### Option 3: Using TensorBoard (V1)

Recommended if you want zero heavy dependencies (no tensorflow and no torch). This uses the low-level protobufs directly.

```python
import os
import sys
import time
from tensorboard.compat.proto import event_pb2, summary_pb2
from tensorboard.summary.writer.event_file_writer import EventFileWriter

tblog_dir = os.environ.get("TENSORBOARD_OUTPUT_DIR")
if not tblog_dir:
  sys.exit("Error: TENSORBOARD_OUTPUT_DIR env var not set.")

fake_data = [101.2, 100.5, 102.1, 99.8, 101.5]

try:
  # Manually writes V1 'simple_value' events
  writer = EventFileWriter(tblog_dir)

  for i, value in enumerate(fake_data):
    event = event_pb2.Event(
      step=i,
      wall_time=time.time(),
      summary=summary_pb2.Summary(
        # The tag "wall_time" MUST match the "name" in your MetricSpec.
        value=[summary_pb2.Summary.Value(tag="wall_time", simple_value=value)]
      ),
    )
    writer.add_event(event)

  writer.close()
  print("Successfully wrote metrics.")

except Exception as e:
  print(f"Error writing TensorBoard logs: {e}", file=sys.stderr)
  sys.exit(1)
```

### Saving Workload Artifacts

If your workload produces files other than metrics (e.g., raw logits, images, or custom JSON logs), you can save them to `WORKLOAD_ARTIFACTS_DIR`.

Any file written to this directory is automatically collected by the platform. At the end of the workflow run, all metrics, reports, and workload artifacts are consolidated into a single download.

```python
import os
import numpy as np

artifact_dir = os.environ.get("WORKLOAD_ARTIFACTS_DIR")

if artifact_dir:
  # Write arbitrary files
  with open(os.path.join(artifact_dir, "logits.npy"), "wb") as f:
    np.save(f, my_logits)
```

### Saving Dynamic Metadata

If your workload wants to record extra information that should be attached to the final `BenchmarkResult` (e.g., driver versions, specific hardware properties detected at runtime), save them as JSON files in `WORKLOAD_METADATA_DIR`.

The platform will automatically parse all JSON objects in this directory and merge them into the result's metadata map.

#### Merging Priority

If the same metadata key is provided by multiple sources, the platform resolves conflicts using the following priority (highest to lowest):

1.  **Dynamic Metadata**: Discovered by the workload script at runtime (e.g., hardware IDs).
2.  **Workflow Input**: Supplied via the `custom_metadata` input when triggering the GitHub Action.
3.  **Static Metadata**: Declared in the benchmark registry (`.pbtxt` file).

```python
import os
import json

metadata_dir = os.environ.get("WORKLOAD_METADATA_DIR")

if metadata_dir:
  # Values must be strings as per the BenchmarkResult schema
  metadata = {"cuda_version": "12.2", "driver_version": "535.100"}
  with open(os.path.join(metadata_dir, "workload_info.json"), "w") as f:
    json.dump(metadata, f)
```

## Automated Analysis & Reporting

Every benchmark workflow run automatically executes a centralized analysis job (`analyze_results`) after all workloads complete:

1. **Static Threshold Analysis (`ab_mode: false`)**: Evaluates each metric's computed statistic against the static `baseline` and `threshold` tolerances defined in your registry (`.pbtxt`).
2. **A/B Comparison (`ab_mode: true`)**: Evaluates delta percentages between live experiment and baseline runs against your `threshold` tolerances.

In both modes, the platform generates a unified Markdown report (`benchmark_report.md`) with a structured comparison table (`Metric`, `Current/Experiment`, `Baseline`, `Threshold`, and `Status`).

### GitHub Actions Step Summary

The generated report table is automatically published to the GitHub Actions Job Summary (`GITHUB_STEP_SUMMARY`), providing immediate visibility into benchmark performance directly in the workflow run UI.

### Sticky PR Comments

If you set `post_pr_comment: true` when calling the workflow on pull requests, BAP posts or updates a "sticky" comment on the PR summarizing your benchmark results:

- **Universal Support**: Works for both standard static threshold analysis (`ab_mode: false`) and A/B comparison (`ab_mode: true`).
- **Sticky Behavior**: Automatically updates the existing comment on subsequent pushes to keep PR discussions clean.
- **Run History**: Maintains a collapsible audit log of previous workflow runs inside the comment so you can track performance changes across iterations.
- **Multiple Jobs in One Workflow**: If your workflow calls `run-benchmarks.yaml` multiple times and enables `post_pr_comment: true`, you must explicitly specify a unique `job_id` for each call (`with: job_id: "my_job"`). Otherwise, calls without `job_id` share the default workflow marker and will overwrite each other's comments.

## A/B Testing Configuration

BAP supports native A/B testing, allowing you to detect performance regressions on pull requests by dynamically comparing your PR branch against a base reference before merging.

### How it works

When `ab_mode: true` is set, the workflow automatically orchestrates the following:

1.  **Baseline Run**: Checks out the base ref (e.g., `main`) and runs the benchmarks.
2.  **Experiment Run**: Checks out your experiment ref (e.g. PR branch) and runs the same benchmarks.
3.  **Analysis & Report**: Dynamically computes metric deltas between experiment and baseline runs, formatting the comparison into `benchmark_report.md` for summary display and optional PR commenting.

### Enabling A/B Testing

Set `ab_mode: true` in your workflow file. You can also specify a custom baseline and/or experiment ref if needed.

```yaml
jobs:
  run_benchmarks:
    uses: google-ml-infra/bap/.github/workflows/run-benchmarks.yml@main
    with:
      registry_file: "./my_registry.pbtxt"
      ab_mode: true # Enable A/B testing
```

### A/B Colocated Mode

By default, BAP's A/B mode generates parallel jobs that run the baseline and experiment workloads on separate physical machines. While effective for canceling out temporal datacenter noise, this can introduce cross-machine hardware variance that may wash out the regression signal for extreme microbenchmarks with sub-1% margins (e.g., bare-metal memory transfers).

To mitigate this, you can enable **A/B Colocated mode**, which runs both workloads sequentially on the exact same physical host.

#### Enabling Colocated Mode

To enable this for a specific benchmark, set `ab_strategy: COLOCATED` in your benchmark registry (`.pbtxt`):

```proto
benchmarks {
  name: "high_precision_microbenchmark"
  # ...
  ab_strategy: COLOCATED
}
```

When this strategy is used, the platform will provision a single runner and execute the baseline followed by the experiment. Results will still be reported and compared as usual in the sticky PR comment.

### Workload Teardown

When using A/B Colocated mode, internal state from the baseline run (e.g., warm Bazel daemons or Python virtual environments) might bleed into the experiment run and skew metrics.

To facilitate a "cold start" for each run, BAP **defaults `teardown: "true"`** in the `action_inputs` when `ab_strategy: COLOCATED` is used. However, state cleanup is ultimately the responsibility of the workload executor.

You can also explicitly enable or disable it for any benchmark by adding it to your `workload_action_inputs`:

```proto
benchmarks {
  name: "high_precision_microbenchmark"
  # ...
  environment_configs {
    id: "tpu_host"
    # Force teardown (or set to 'false' to opt-out in Colocated mode)
    workload_action_inputs { key: "teardown" value: "true" }
  }
}
```

## Artifact Bundling

To prevent the GitHub Actions workflow run from being cluttered with dozens of artifacts from individual benchmark jobs, BAP automatically merges the results from the parallel matrix into a single, unified GitHub Actions artifact per top-level job named `artifacts-<job_id>`.

Note: The individual intermediate artifacts generated during the matrix run are ephemeral and automatically cleaned up by the platform.

### Directory Structure

When downloaded and extracted, the bundle provides a clean, navigable directory tree containing the original matrix definition, the generated report (if applicable), and all benchmark results and custom workload artifacts organized by environment:

```text
artifacts-<job_id>/
├── matrix.json
├── benchmark_report.md
└── <benchmark_name>/
    └── <environment_config_id>/
        ├── single_run/ # (or BASELINE / EXPERIMENT if ab_mode: true)
        │   ├── benchmark_result.json
        │   └── workload_artifacts/
        │       └── <your_custom_files>
```

## Testing / Ad-hoc Runs

We recommend configuring your workflow to support manual triggers via `workflow_dispatch`. This allows you to test configuration changes on a feature branch without merging, or to perform ad-hoc benchmark runs on demand.

### Configure the trigger

Ensure your workflow file includes `workflow_dispatch:` in the `on:` section.

```yaml
on:
  workflow_dispatch:
```

### Push to a remote branch

```bash
git checkout -b my-feature-branch
git add .
git commit -m "Test new benchmark config"
git push origin my-feature-branch
```

### Trigger the workflow

You can run the workflow against your branch using the GitHub Web UI or the CLI.

- [GitHub UI](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/manually-run-a-workflow)
- [GitHub CLI](https://cli.github.com/manual/gh_workflow_run)

## Remote CI Debugging

BAP natively integrates [ML CI Connection](https://github.com/google-ml-infra/actions/tree/main/ci_connection) and exposes the `halt_for_connection` workflow input. When triggered, the workflow halts right before workload execution, so you can remotely connect to the runner for interactive debugging.

## Data Consumption (Pub/Sub)

After the benchmark completes and metrics are parsed, the platform serializes the data and will optionally publish it to Google Cloud Pub/Sub. This allows you to build custom dashboards, alerting systems, or historical archives by subscribing to the result stream.

### Enabling Publication

To enable publishing, you must set `publish_metrics: true` in your workflow file inputs. By default, this is disabled.

### Data Format

The message payload is a JSON-serialized BenchmarkResult protocol buffer (UTF-8 encoded).

Schema Definition: [benchmark_result.proto](https://github.com/google-ml-infra/bap/blob/main/bap_proto/benchmark_result.proto)

### Requesting a Subscription

To consume data for your repository, you must be onboarded as a consumer. Our platform manages the subscription resources to ensure reliability (Dead Letter Queues, retention policies, etc.).

To onboard, please [submit a subscription request](https://github.com/google-ml-infra/bap/issues/new?template=pub-sub-subscription-request.md) using our issue template.

1. **Repository Name**: The full repository name including the owner/organization (e.g., google/jax).

2. **Principal**: The service account email that will consume the data (e.g., my-dashboard-sa@my-project.iam.gserviceaccount.com).

3. **Data Sensitivity**: All benchmarks run via this platform are published to a single shared public topic. We will configure a filter on your repository name so you only receive your own data. **Note:** If your data cannot be made public (e.g., private repo, restricted results), please specify in the issue that you require a private topic.

### Connecting to your Subscription

Once your onboarding is processed, the platform team will provide you with a **Subscription ID**.

If you are using the public topic, the details will be:

- **GCP Project:** `ml-oss-benchmarking-production`
- **Topic ID:** `public-results-prod`

You can then configure your client to listen to this subscription using the standard [Google Cloud Pub/Sub libraries](https://docs.cloud.google.com/pubsub/docs/reference/libraries).

**Security Note**: Consumers are strongly encouraged to validate incoming messages before processing them. The [BenchmarkResult](https://github.com/google-ml-infra/bap/blob/main/bap_proto/benchmark_result.proto) protocol buffer definition is compatible with [protovalidate](https://github.com/bufbuild/protovalidate), allowing for robust constraints checking.

## Data Studio Dashboards

BAP supports public Data Studio dashboards for visualizing and tracking your repository's benchmark results over time.

### Prerequisites

Ensure your workflow is configured to publish benchmark results. 

### Requesting a Dashboard

To set up a Data Studio dashboard for your repository, please [submit a dashboard request](https://github.com/google-ml-infra/bap/issues/new?template=data-studio-dashboard-request.md) using our issue template.

1. **Repository Name**: The full repository name including the owner/organization (e.g., google/jax).

2. **BigQuery Dataset Name**: The desired BigQuery dataset name for storing benchmark results. Must not contain hyphens (e.g., `jax_benchmark_results`).

3. **Data Sensitivity**: Dashboards are public by default. **Note:** If your data cannot be made public (e.g., private repo, restricted results), please specify in the issue that you require a private dashboard.


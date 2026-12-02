#!/bin/bash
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

# Script to install Python workload deps.
#
# Environment variables:
#
# GITHUB_WORKSPACE (REQUIRED): Default working directory on the runner.
# PROJECT_PATH (REQUIRED): Path to the project directory, relative to repo root.
# EXTRAS (OPTIONAL): Base comma-separated list of extras.
# EXTRAS_HW (OPTIONAL): Comma-separated list of hardware-specific extras. This list is appended to extras.
# GITHUB_OUTPUT (OPTIONAL): Path to the GitHub Actions step output file; receives `nvcc_bin` if pip-installed ptxas is found.

set -euo pipefail

UV_PIP_FLAGS=(
  "--quiet"
)

USER_REPO="$GITHUB_WORKSPACE/user_repo"
PROJECT_DIR="$USER_REPO/$PROJECT_PATH"

cd "$PROJECT_DIR" || exit 1
echo "Searching for dependency files in $PROJECT_DIR."

get_combined_extras() {
  local extras=()

  if [[ -n "${EXTRAS:-}" ]]; then
    extras+=("$EXTRAS")
  fi

  if [[ -n "${EXTRAS_HW:-}" ]]; then
    extras+=("$EXTRAS_HW")
  fi

  echo "$(IFS=,; echo "${extras[*]}")"
}

if [[ -f "requirements.lock" ]]; then
  echo "Found requirements.lock, installing from lock file."
  uv pip install "${UV_PIP_FLAGS[@]}" -r requirements.lock

elif [[ -f "pyproject.toml" ]]; then
  COMBINED_EXTRAS="$(get_combined_extras)"
  echo "Found pyproject.toml, installing from source."

  if [[ -n "$COMBINED_EXTRAS" ]]; then
      echo "Installing pip extras: [$COMBINED_EXTRAS]"
      uv pip install "${UV_PIP_FLAGS[@]}" ".[$COMBINED_EXTRAS]"
  else
      uv pip install "${UV_PIP_FLAGS[@]}" .
  fi

elif [[ -f "requirements.txt" ]]; then
  echo "Found requirements.txt, installing."
  uv pip install "${UV_PIP_FLAGS[@]}" -r requirements.txt

else
  echo "No dependency file was found in $PROJECT_DIR."
fi

# Summary
echo "----------------------------------------------------------------"
echo "Installed Dependencies:"
uv pip list --format=columns
echo "----------------------------------------------------------------"

# XLA uses the first ptxas it finds on PATH before checking the ptxas that pip
# installs (e.g. nvidia-cuda-nvcc), without comparing versions. Container images
# often put an older CUDA toolkit's bin/ on PATH, causing ptxas to fail on newer
# PTX versions emitted by pip-installed packages (e.g. Triton, cuEquivariance).
# Export pip's ptxas directory via GITHUB_OUTPUT so the benchmark step can
# prepend it to PATH without mutating PATH for unrelated job steps.
nvcc_bin=$(python3 - <<'EOF'
import os
import re
import sys

if sys.path and sys.path[0] == "":
  sys.path.pop(0)

try:
  import nvidia
except ImportError:
  pass
else:
  candidates = []
  for root in getattr(nvidia, "__path__", ()):
    if not os.path.isdir(root):
      continue
    for entry in os.listdir(root):
      if m := re.fullmatch(r"cu(\d+)", entry):
        priority = (1, int(m.group(1)))
      elif entry == "cuda_nvcc":
        priority = (0, 0)
      else:
        continue
      path = os.path.join(root, entry, "bin")
      ptxas = os.path.join(path, "ptxas")
      if os.path.isfile(ptxas) and os.access(ptxas, os.X_OK):
        candidates.append((priority, path))
  if candidates:
    candidates.sort(key=lambda item: item[0], reverse=True)
    print(candidates[0][1])
EOF
)
if [[ -n "${nvcc_bin}" ]]; then
  if ptxas_version=$("${nvcc_bin}/ptxas" --version | sed -n '/release/p'); then
    echo "Using pip-installed ptxas from ${nvcc_bin}: ${ptxas_version}"
    if [[ -n "${GITHUB_OUTPUT:-}" ]]; then
      echo "nvcc_bin=${nvcc_bin}" >> "${GITHUB_OUTPUT}"
    fi
  else
    echo "Warning: Found pip-installed ptxas at ${nvcc_bin}, but failed to run --version; leaving PATH unchanged." >&2
  fi
fi

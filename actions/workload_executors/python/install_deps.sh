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
# Prepend pip's ptxas directory to GITHUB_PATH so subsequent steps use it first.
nvcc_bin=$(python3 - <<'EOF'
import os
import re

try:
  import nvidia
except ImportError:
  pass
else:
  for root in nvidia.__path__:
    if not os.path.isdir(root):
      continue
    entries = os.listdir(root)
    cu_dirs = sorted(
        (d for d in entries if re.fullmatch(r"cu\d+", d)),
        key=lambda d: int(d[2:]),
        reverse=True,
    )
    for subdir in (*cu_dirs, "cuda_nvcc"):
      path = os.path.join(root, subdir, "bin")
      if os.access(os.path.join(path, "ptxas"), os.X_OK):
        print(path)
        raise SystemExit(0)
EOF
)
if [[ -n "${nvcc_bin}" ]]; then
  echo "Using pip-installed ptxas from ${nvcc_bin}:" \
    "$("${nvcc_bin}/ptxas" --version | sed -n '/release/p')"
  if [[ -n "${GITHUB_PATH:-}" ]]; then
    echo "${nvcc_bin}" >> "${GITHUB_PATH}"
  fi
fi

#!/bin/bash

# Copyright (c) 2025-2026 SandAI. All Rights Reserved.
# 
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# 
#     http://www.apache.org/licenses/LICENSE-2.0
# 
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

set -euo pipefail

if [[ "${VALIDATION_CACHE_TRUSTED:-false}" == true ]]; then
    if [[ "${CI_WORKSPACE_ROOT:-}" != /* || ! -d "$CI_WORKSPACE_ROOT" ]]; then
        echo "::error::Set CI_WORKSPACE_ROOT to the existing absolute shared storage directory" >&2
        exit 1
    fi
    shared_root=$(realpath -e -- "$CI_WORKSPACE_ROOT")
    shared_parent=$(dirname -- "$shared_root")
    mounted_target=$(findmnt -T "$shared_root" -n -o TARGET 2>/dev/null || true)
    if [[ "$mounted_target" == / || ( "$mounted_target" != "$shared_root" && "$mounted_target" != "$shared_parent" ) ]]; then
        echo "::error::Shared CI storage must be mounted at CI_WORKSPACE_ROOT or its parent" >&2
        exit 1
    fi
    cache_storage=shared
else
    # TODO: Route fork PRs to a dedicated task-runner label whose task spec
    # does not mount shared storage. Until then, ci-internal reviewer approval
    # is the security boundary and normal CI artifacts remain runner-local.
    expected_root=${RUNNER_TEMP:?RUNNER_TEMP is required}/magi-attention-ci
    if [[ "${CI_WORKSPACE_ROOT:-}" != "$expected_root" ]]; then
        echo "::error::Untrusted CI must use runner-local storage" >&2
        exit 1
    fi
    cache_storage=runner-local
fi
mkdir -p "$CI_WORKSPACE_ROOT"
probe=$(mktemp "$CI_WORKSPACE_ROOT/.magi-attention-write-probe.XXXXXX")
trap 'rm -f "$probe"' EXIT

printf 'runner=%s platform=%s job=%s sha=%s utc=%s\n' \
    "${RUNNER_NAME:-unknown}" "${TASK_CI_PLATFORM:-unknown}" \
    "${GITHUB_JOB:-unknown}" "${GITHUB_SHA:-unknown}" "$(date -u +%FT%TZ)"
printf 'cache_storage=%s\n' "$cache_storage"
declared_base_tag=$(tr -d '[:space:]' < .github/configs/base_image_tag.txt)
python .github/scripts/ci_platforms.py profile "${TASK_CI_PLATFORM:?TASK_CI_PLATFORM is required}" >/dev/null
printf 'declared_base_tag=%s\n' "$declared_base_tag"
# This optional environment report is not a trusted image/digest attestation.
printf 'runtime_reported_base_tag=%s\n' "${MAGI_BASE_IMAGE_TAG:-<unset>}"
if [[ -n "${MAGI_BASE_IMAGE_TAG:-}" && "$MAGI_BASE_IMAGE_TAG" != "$declared_base_tag" ]]; then
    echo "::error::Runtime-reported base tag $MAGI_BASE_IMAGE_TAG does not match declared $declared_base_tag" >&2
    exit 1
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
python - <<'PY'
import sys
import torch

print(
    f"Python={sys.version.split()[0]} Torch={torch.__version__} "
    f"CUDA={torch.version.cuda} GPUs={torch.cuda.device_count()}"
)
assert torch.cuda.is_available(), "Task runner has no usable CUDA device"
PY

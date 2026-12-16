#!/usr/bin/env bash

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

docs_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
html=$(realpath -m "${1:-$docs_dir/build/html}")
trees=$(realpath -m "${2:-$docs_dir/build/doctrees}")
cd "$docs_dir"
for lang in en zh_CN; do
    dest="$html"
    if [[ "$lang" == zh_CN ]]; then dest="$html/zh_CN"; fi
    DOCS_LANGUAGE="$lang" "${PYTHON:-python3}" -m sphinx -b html -d "$trees/$lang" source "$dest"
done

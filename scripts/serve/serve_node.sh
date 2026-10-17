#!/bin/bash
# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

# Container entry for one node of the multi-node vLLM engine. pipeline_env_exec.sh runs this inside the container.
#
# Usage (set up by serve_orchestrator.py): pipeline_env_exec.sh "bash serve_node.sh <repo_dir> <overlay> <plan.json>"
#
# pipeline_env_activate.sh gives the CUDA forward-compat path and the Slingshot NCCL stack and plugin. It also
# puts the repo's src and Megatron-LM on PYTHONPATH and appends the NeMo overlay; the vLLM overlay replaces all of
# that, because it must come before the image's own packages (transformers 5.10 against the image's 5.3).
set -euo pipefail
repo_dir="$1"
overlay="$2"
plan="$3"
cd "$repo_dir"
source "$repo_dir/pipeline_env_activate.sh" || exit 1
export PYTHONPATH="$overlay"
exec python3 "$(dirname "${BASH_SOURCE[0]}")/serve_node.py" "$plan"

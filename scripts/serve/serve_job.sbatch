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

#SBATCH --job-name=vllm-serve
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --open-mode=append
#SBATCH --signal=B:TERM@120

# One serve job holds one multi-node vLLM engine for a whole sweep.
#
# Submit with serve_submit.py, which takes the node count, walltime, job name and log directory from the configuration:
#   python3 scripts/serve/serve_submit.py configs/serve/<config>.yaml
# It runs this script as
#   isambard_sbatch --nodes=N --time=T --job-name=serve-<name> --output=<log_dir>/%x-%j.out \
#       serve_job.sbatch <python> <scripts dir> <config>
# <python> is the interpreter that submitted (PyYAML and the standard library are all it needs); <scripts dir> is
# this directory, passed because SLURM runs a spooled copy of this file. The job runs on the first node and starts
# the engine with srun; see serve_orchestrator.py.
set -euo pipefail
python="$1"
scripts_dir="$2"
config="$3"
exec "$python" "$scripts_dir/serve_orchestrator.py" "$config"

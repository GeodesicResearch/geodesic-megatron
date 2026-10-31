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

"""The file of token ids that ``extract_base_zero_emb_ids.py`` writes and the screening tools read.

One home for the reader, standard library only, so that ``filter_zero_emb_docs.py`` (which tokenizes text) and
``scan_token_ids.py`` (which scans token streams, and needs numpy and Megatron) read the file alike without either one
importing the other's dependencies.
"""

from __future__ import annotations

from pathlib import Path


def read_token_ids(path: Path) -> frozenset[int]:
    """The token ids in ``path``, one integer per line, blank lines ignored; an empty file is refused."""
    ids = frozenset(int(line) for line in path.read_text().splitlines() if line.strip())
    if not ids:
        raise ValueError(f"{path}: no token ids")
    return ids

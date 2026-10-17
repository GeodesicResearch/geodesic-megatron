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

"""Importing the repo's scripts that live outside a package, from a test."""

from __future__ import annotations

import sys
from pathlib import Path


def importable(directory: Path) -> None:
    """Put `directory` on `sys.path` once, for modules the repo ships outside a package.

    The guard only keeps the entry from being added again on every call. The directory still sits
    at position 0 for the rest of an xdist worker's session, so a module in it shadows any
    same-named top-level module for every test file that follows in that worker; modules loaded
    this way need names no installed package uses.
    """
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

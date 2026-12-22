# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import os

from .kvstore import KVStore
from .utils.hash import generate_block_hashs
from .utils.logger import setup_root_logger


def get_include() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc", "include")


__all__ = ["KVStore", "generate_block_hashs", "get_include", "setup_root_logger"]

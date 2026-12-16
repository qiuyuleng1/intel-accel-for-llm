#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Tests of Record.has_and_touch(). Run inside the dev container from the repo root:

    python3 tests/hotpath_refine_dev/test_record_has_and_touch.py [-v]

RECORD_TEST_DIR selects where the SQLite files are created (default: the system temp directory).
"""

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

from iaxl.torch_ext import Record

LABEL = "kv"

SUBMIT_IN_ANOTHER_PROCESS = """
import sys
from iaxl.torch_ext import Record
record = Record(sys.argv[1], False)
record.submit(sys.argv[2], sys.argv[3:])
record.sync()
record.shutdown()
"""


def make_hashes(prefix: str, count: int) -> list[str]:
    hashes = []
    for index in range(count):
        hashes.append(hashlib.sha256(f"{prefix}:{index}".encode()).hexdigest())
    return hashes


class TestRecordHasAndTouch(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="record_", dir=os.environ.get("RECORD_TEST_DIR"))
        self.db_path = os.path.join(self.test_dir, "chunks.db")
        self.record = Record(self.db_path, True)

    def tearDown(self):
        self.record.shutdown()
        shutil.rmtree(self.test_dir)

    def submit_older_then_newer(self) -> tuple[list[str], list[str]]:
        older = make_hashes("older", 1)
        newer = make_hashes("newer", 1)
        self.record.submit(LABEL, older)
        self.record.sync()
        self.record.submit(LABEL, newer)
        self.record.sync()
        return older, newer

    def least_recently_used_group_key(self) -> str:
        group_keys, _ = self.record.evict(0.0, time.time() + 60, 1)
        self.assertEqual(len(group_keys), 1)
        return group_keys[0]

    def test_result_matches_has(self):
        stored = make_hashes("stored", 3)
        missing = make_hashes("missing", 2)
        self.record.submit(LABEL, stored)
        self.record.sync()
        queried = [stored[0], missing[0], stored[1], missing[1], stored[2]]
        expected = [True, False, True, False, True]
        self.assertEqual(self.record.has(LABEL, queried), expected)
        self.assertEqual(self.record.has_and_touch(LABEL, queried), expected)

    def test_has_leaves_the_access_order_alone(self):
        older, _ = self.submit_older_then_newer()
        self.assertEqual(self.record.has(LABEL, older), [True])
        self.assertEqual(self.least_recently_used_group_key(), f"{LABEL}:{older[0]}")

    def test_touched_chunk_becomes_the_most_recently_used(self):
        older, newer = self.submit_older_then_newer()
        self.assertEqual(self.record.has_and_touch(LABEL, older), [True])
        self.record.sync()
        self.assertEqual(self.least_recently_used_group_key(), f"{LABEL}:{newer[0]}")

    def test_missing_chunks_are_neither_touched_nor_created(self):
        missing = make_hashes("missing", 4)
        self.assertEqual(self.record.has_and_touch(LABEL, missing), [False] * len(missing))
        self.assertEqual(self.record.pending_count, 0)
        self.assertEqual(self.record.has(LABEL, missing), [False] * len(missing))

    def test_sees_a_submit_that_was_not_synced(self):
        first = make_hashes("unsynced_first", 20000)
        self.record.submit(LABEL, first)
        self.assertEqual(self.record.has_and_touch(LABEL, first).count(True), len(first))

        second = make_hashes("unsynced_second", 20000)
        self.record.submit(LABEL, second)
        self.assertEqual(self.record.has(LABEL, second).count(True), len(second))

    def test_has_does_not_wait_for_a_touch(self):
        hashes = make_hashes("touched", 20000)
        self.record.submit(LABEL, hashes)
        self.record.sync()
        self.assertEqual(self.record.pending_count, 0)

        self.assertEqual(self.record.has_and_touch(LABEL, hashes).count(True), len(hashes))
        self.assertEqual(self.record.pending_count, 1)
        self.assertEqual(self.record.has(LABEL, hashes).count(True), len(hashes))
        self.assertEqual(self.record.pending_count, 1)

        self.record.sync()
        self.assertEqual(self.record.pending_count, 0)

    def test_sees_chunks_submitted_by_another_process(self):
        hashes = make_hashes("another_process", 100)
        self.assertEqual(self.record.has_and_touch(LABEL, hashes), [False] * len(hashes))
        subprocess.run(
            [sys.executable, "-c", SUBMIT_IN_ANOTHER_PROCESS, self.db_path, LABEL, *hashes],
            check=True,
        )
        self.assertEqual(self.record.has_and_touch(LABEL, hashes), [True] * len(hashes))


if __name__ == "__main__":
    unittest.main()

import hashlib
import logging
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from dataclasses import dataclass, field
from typing import Any, Optional

from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.outputs import KVConnectorOutput

from kvshrink.async_load_config import (
    AsyncLoadLayerConfig,
    LoadBudgetConfig,
    build_load_budget_config,
    load_load_budget_config_from_env,
)
from kvshrink.kvshrink_connector import (
    Group,
    KVShrinkConnector,
    KVShrinkConnectorMetadata,
    LOAD_PRIORITY_P0,
    LOAD_PRIORITY_P1,
    LOAD_PRIORITY_P2,
    P1ReqState,
    RequestMetadata,
)
from iaxl.remote_pool.kvstore_remote import KVStoreRemote


@dataclass
class FakeBlockHash:
    raw: bytes

    def hex(self) -> str:
        return self.raw.hex()


@dataclass
class FakeRequest:
    request_id: str
    num_tokens: int
    block_hashes: list[FakeBlockHash]
    shared_prefix_boundary: int = 0


@dataclass
class FakeKVCacheBlocks:
    groups: tuple[list[int], ...]

    def get_block_ids(self) -> tuple[list[int], ...]:
        return self.groups


@dataclass
class FakeNewReqData:
    req_id: str
    block_ids: tuple[list[int], ...]
    num_computed_tokens: int


@dataclass
class FakeCachedReqData:
    req_ids: list[str] = field(default_factory=list)
    resumed_req_ids: set[str] = field(default_factory=set)
    new_block_ids: list[Optional[tuple[list[int], ...]]] = field(default_factory=list)
    num_computed_tokens: list[int] = field(default_factory=list)


@dataclass
class FakeSchedulerOutput:
    num_scheduled_tokens: dict[str, int] = field(default_factory=dict)
    scheduled_new_reqs: list[FakeNewReqData] = field(default_factory=list)
    scheduled_cached_reqs: FakeCachedReqData = field(
        default_factory=FakeCachedReqData
    )
    has_sync_kv_loads: bool = False


@dataclass
class FakeForwardContext:
    attn_metadata: Any = None


@dataclass
class FakeSpec:
    page_size_bytes: int
    block_size: int = 16
    dcp_sharded: bool = False


@dataclass
class StoreGetCall:
    block_indices: list[int]
    block_hashs: list[str]
    layer_names: Optional[list[str]]
    description: str
    label: Optional[str]
    priorities: Optional[dict[str, int]]
    bundle_id: int
    xfer_priority: int


class FakeBlockPool:
    def __init__(self, usage: float = 0.0) -> None:
        self.usage = usage

    def get_usage(self) -> float:
        return self.usage


class FakeKVStore:
    def __init__(self) -> None:
        self.hit_blocks_by_prefix: dict[str, int] = {}
        self.mamba_hit_blocks_by_prefix: dict[str, int] = {}
        self.has_calls: list[tuple[Optional[str], int]] = []
        self.get_calls: list[StoreGetCall] = []
        self.set_priority_calls: list[tuple[list[int], int]] = []
        self.sort_calls: list[int] = []
        self.drain_calls: list[bool] = []
        self.reclaim_calls = 0
        self.fake_staging_free_ratio: Optional[float] = 1.0
        self.fake_staging_free_after_reclaim: Optional[float] = None
        self.fake_has_pending_puts = False
        self.ready_reqs: set[str] = set()
        self.ready_layers_by_req: dict[str, set[str]] = {}

    def has(
        self,
        block_hashes: list[str],
        label: Optional[str] = None,
        truncate: bool = True,
    ) -> list[bool]:
        self.has_calls.append((label, len(block_hashes)))
        if not block_hashes:
            return []
        key = block_hashes[0]
        if label == "mamba":
            hit_count = self.mamba_hit_blocks_by_prefix.get(key, 0)
        else:
            hit_count = self.hit_blocks_by_prefix.get(key, 0)
        results: list[bool] = []
        for index in range(len(block_hashes)):
            results.append(index < hit_count)
        return results

    def get(
        self,
        block_indices: list[int],
        block_hashs: list[str],
        layer_names: Optional[list[str]] = None,
        description: str = "",
        label: Optional[str] = None,
        priorities: Optional[dict[str, int]] = None,
        bundle_id: int = 0,
        xfer_priority: int = 0,
    ) -> dict[str, Any]:
        copied_priorities = None if priorities is None else dict(priorities)
        copied_layers = None if layer_names is None else list(layer_names)
        self.get_calls.append(
            StoreGetCall(
                block_indices=list(block_indices),
                block_hashs=list(block_hashs),
                layer_names=copied_layers,
                description=description,
                label=label,
                priorities=copied_priorities,
                bundle_id=bundle_id,
                xfer_priority=xfer_priority,
            )
        )
        names = copied_layers if copied_layers is not None else ["0"]
        tasks: dict[str, Any] = {}
        for name in names:
            tasks[name] = {"req_id": description, "layer": name}
        return tasks

    def get_wait(
        self,
        get_results: dict[str, Any],
        layer_names: Optional[list[str]] = None,
        wait: bool = True,
    ) -> bool:
        keys = layer_names if layer_names is not None else list(get_results.keys())
        for key in keys:
            task = get_results[key]
            req_id = task["req_id"]
            if req_id in self.ready_reqs:
                continue
            ready_layers = self.ready_layers_by_req.get(req_id, set())
            if key not in ready_layers:
                return False
        return True

    def put_wait(
        self,
        put_results: dict[str, Any],
        layer_names: Optional[list[str]] = None,
        wait: bool = True,
    ) -> bool:
        return True

    def set_bundles_priority(self, bundle_ids: list[int], priority: int) -> int:
        self.set_priority_calls.append((list(bundle_ids), priority))
        return len(bundle_ids)

    def sort_priority_level(self, priority: int) -> None:
        self.sort_calls.append(priority)

    def set_low_priority_drain(self, enabled: bool) -> None:
        self.drain_calls.append(enabled)

    def reclaim_completed_puts(self) -> None:
        self.reclaim_calls += 1
        if self.fake_staging_free_after_reclaim is not None:
            self.fake_staging_free_ratio = self.fake_staging_free_after_reclaim

    def staging_free_ratio(self) -> Optional[float]:
        return self.fake_staging_free_ratio

    def has_pending_puts(self) -> bool:
        return self.fake_has_pending_puts


class CaptureLogHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def make_request(req_id: str, num_tokens: int, block_size: int = 16) -> FakeRequest:
    num_blocks = (num_tokens - 1) // block_size
    hashes: list[FakeBlockHash] = []
    for index in range(num_blocks):
        digest = hashlib.sha256(f"{req_id}:{index}".encode("utf-8")).digest()
        hashes.append(FakeBlockHash(digest))
    return FakeRequest(
        request_id=req_id,
        num_tokens=num_tokens,
        block_hashes=hashes,
    )


def make_blocks(num_blocks: int, num_groups: int = 1) -> FakeKVCacheBlocks:
    groups: list[list[int]] = []
    for group_index in range(num_groups):
        ids: list[int] = []
        for block_index in range(num_blocks):
            ids.append(group_index * 100000 + block_index + 1)
        groups.append(ids)
    return FakeKVCacheBlocks(tuple(groups))


def make_connector(
    load_token_budget: int,
    prefetch_token_budget: int,
    compute_token_budget: int = 8192,
    has_mamba: bool = False,
    num_layers: int = 64,
    block_size: int = 16,
    async_config: Optional[AsyncLoadLayerConfig] = None,
    load_budget_mode: Optional[str] = None,
    sync_load_max_reqs: int = 0,
    async_load_max_reqs: int = 0,
    early_start_layers: int = -1,
    async_scheduling: bool = True,
) -> tuple[KVShrinkConnector, FakeKVStore]:
    connector = object.__new__(KVShrinkConnector)
    store = FakeKVStore()
    connector.kvstore = store
    connector.block_size = block_size
    connector.num_layers = num_layers
    connector.has_mamba = has_mamba
    connector.num_groups = 2 if has_mamba else 1
    connector.num_hookless_layers = 2 if has_mamba else 0
    connector._hookless_group_layers = {1: ["2", "3"]} if has_mamba else {}
    connector._hooked_layer_group = {}
    connector.vllm_device = "cuda"
    if load_budget_mode is None:
        if sync_load_max_reqs > 0:
            resolved_mode = "req_concurrency"
        elif load_token_budget > 0:
            resolved_mode = "token_budget"
        else:
            resolved_mode = "off"
    else:
        resolved_mode = load_budget_mode
    connector.load_budget_mode = resolved_mode
    connector.load_token_budget = load_token_budget
    connector.sync_load_max_reqs = sync_load_max_reqs
    connector.async_load_max_reqs = async_load_max_reqs
    connector.early_start_layers = early_start_layers
    connector.prefetch_token_budget = prefetch_token_budget
    connector.compute_token_budget = compute_token_budget
    connector._put_drain_low_free_ratio = 0.20
    connector._put_drain_high_free_ratio = 0.40
    connector._load_budget_config = LoadBudgetConfig(
        mode=resolved_mode,
        load_token_budget=load_token_budget,
        prefetch_budget_ratio=2.0,
        sync_load_max_reqs=sync_load_max_reqs,
        async_load_max_reqs=async_load_max_reqs,
        early_start_layers=early_start_layers,
    )
    connector._async_load_layer_config = async_config
    if has_mamba:
        connector.groups = {
            0: Group(is_mamba=False, layer_names=["0", "1"], label=None),
            1: Group(is_mamba=True, layer_names=["2", "3"], label="mamba"),
        }
        connector._layer_names = ["2", "3", "0", "1"]
    else:
        attn_layers: list[str] = []
        for index in range(num_layers):
            attn_layers.append(str(index))
        connector.groups = {
            0: Group(is_mamba=False, layer_names=attn_layers, label=None),
        }
        connector._layer_names = list(attn_layers)
    connector._layer_key = {}
    for layer_name in connector._layer_names:
        connector._layer_key[layer_name] = layer_name
    connector._last_layer_name = connector._layer_names[-1]
    connector._req_states = {}
    connector._p1_states = {}
    connector._sched_step = 0
    connector._async_scheduling = async_scheduling
    connector._step_p0_load_tokens = 0
    connector._step_p0_load_reqs = 0
    connector._step_compute_tokens = 0
    connector._step_prefill_admitted = {}
    connector._prefill_remaining = {}
    connector._pending_decisions = {}
    connector._known_hit_tokens = {}
    connector._step_blocked = False
    connector._finished_before_free = set()
    connector._gpu_block_pool = None
    connector._finished_unfreed_blocks = {}
    connector._gpu_kv_drain_puts = False
    connector._staging_drain_puts = False
    connector._last_gpu_drain_puts = False
    connector._reqs_to_load = RequestMetadata()
    connector._reqs_to_save = RequestMetadata()
    connector._current_get_tasks = None
    connector._current_put_tasks = {}
    connector._deferred_finished_req_ids = set()
    connector._promote_requested = set()
    connector._pending_load_tasks = {}
    connector._pending_load_layers = {}
    connector._early_promoted_tasks = {}
    connector._active_promoted_tasks = {}
    connector._load_bundle_ids = {}
    connector._next_load_bundle_id = 1
    connector._connector_metadata = None
    return connector, store


def register_hit(
    store: FakeKVStore,
    request: FakeRequest,
    hit_tokens: int,
    block_size: int = 16,
    mamba_hit_tokens: Optional[int] = None,
) -> None:
    if not request.block_hashes:
        return
    first_hash = request.block_hashes[0].hex()
    store.hit_blocks_by_prefix[first_hash] = hit_tokens // block_size
    if mamba_hit_tokens is not None:
        store.mamba_hit_blocks_by_prefix[first_hash] = mamba_hit_tokens // block_size


class TestSubstep1ConfigAndBudget(unittest.TestCase):
    def test_build_load_budget_config_validation(self) -> None:
        cfg_off = build_load_budget_config(0, 2.0, 0, 0, 0)
        self.assertEqual(cfg_off.mode, "off")
        self.assertEqual(cfg_off.load_token_budget, 0)
        self.assertEqual(cfg_off.prefetch_budget_ratio, 2.0)

        handler = CaptureLogHandler()
        cfg_logger = logging.getLogger("kvshrink.async_load_config")
        cfg_logger.addHandler(handler)
        try:
            cfg_on = build_load_budget_config(65536, 0.0, 0, 0, 0)
            cfg_capped = build_load_budget_config(65536, 2.0, 1, 0, 0)
            cfg_req = build_load_budget_config(0, 2.0, 0, 2, 4)
        finally:
            cfg_logger.removeHandler(handler)
        self.assertEqual(cfg_on.mode, "token_budget")
        self.assertEqual(cfg_on.load_token_budget, 65536)
        self.assertEqual(cfg_on.prefetch_budget_ratio, 0.0)
        self.assertEqual(cfg_capped.mode, "token_budget_capped")
        self.assertEqual(cfg_req.mode, "req_concurrency")
        self.assertEqual(cfg_req.sync_load_max_reqs, 2)
        self.assertEqual(cfg_req.async_load_max_reqs, 4)
        found_warning = False
        for message in handler.messages:
            if "Ignoring KVSHRINK_VLLM_KV_ASYNC_LOAD_*" in message:
                found_warning = True
        self.assertTrue(found_warning)

        with self.assertRaises(ValueError):
            build_load_budget_config(-1, 2.0, 0, 0, 0)
        with self.assertRaises(ValueError):
            build_load_budget_config(65536, -0.1, 0, 0, 0)
        with self.assertRaises(ValueError):
            build_load_budget_config(65536, math.nan, 0, 0, 0)
        with self.assertRaises(ValueError):
            build_load_budget_config(65536, math.inf, 0, 0, 0)
        with self.assertRaises(ValueError):
            build_load_budget_config(65536, 2.0, 2, 0, 0)
        with self.assertRaises(ValueError):
            build_load_budget_config(0, 2.0, 1, 0, 0)
        with self.assertRaises(ValueError):
            build_load_budget_config(0, 2.0, 0, -1, 0)
        with self.assertRaises(ValueError):
            build_load_budget_config(0, 2.0, 0, 1, -1)
        with self.assertRaises(ValueError):
            build_load_budget_config(0, 2.0, 0, 0, 2)
        with self.assertRaises(ValueError):
            build_load_budget_config(65536, 2.0, 0, 2, 4)

    def test_load_load_budget_config_from_env(self) -> None:
        valid = load_load_budget_config_from_env(
            {
                "KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET": "65536",
                "KVSHRINK_VLLM_KV_PREFETCH_BUDGET_RATIO": "1.5",
                "KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET_PROMOTE_CAP": "1",
                "KVSHRINK_VLLM_KV_SYNC_LOAD_MAX_REQS": "0",
                "KVSHRINK_VLLM_KV_ASYNC_LOAD_MAX_REQS": "0",
            }
        )
        self.assertEqual(valid.mode, "token_budget_capped")
        self.assertEqual(valid.load_token_budget, 65536)
        self.assertEqual(valid.prefetch_budget_ratio, 1.5)

        valid_req = load_load_budget_config_from_env(
            {
                "KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET": "0",
                "KVSHRINK_VLLM_KV_PREFETCH_BUDGET_RATIO": "2.0",
                "KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET_PROMOTE_CAP": "0",
                "KVSHRINK_VLLM_KV_SYNC_LOAD_MAX_REQS": "2",
                "KVSHRINK_VLLM_KV_ASYNC_LOAD_MAX_REQS": "4",
            }
        )
        self.assertEqual(valid_req.mode, "req_concurrency")
        self.assertEqual(valid_req.sync_load_max_reqs, 2)
        self.assertEqual(valid_req.async_load_max_reqs, 4)

        with self.assertRaises(ValueError):
            load_load_budget_config_from_env({})
        with self.assertRaises(ValueError):
            load_load_budget_config_from_env(
                {
                    "KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET": "",
                    "KVSHRINK_VLLM_KV_PREFETCH_BUDGET_RATIO": "2.0",
                    "KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET_PROMOTE_CAP": "0",
                    "KVSHRINK_VLLM_KV_SYNC_LOAD_MAX_REQS": "0",
                    "KVSHRINK_VLLM_KV_ASYNC_LOAD_MAX_REQS": "0",
                }
            )
        with self.assertRaises(ValueError):
            load_load_budget_config_from_env(
                {
                    "KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET": "abc",
                    "KVSHRINK_VLLM_KV_PREFETCH_BUDGET_RATIO": "2.0",
                    "KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET_PROMOTE_CAP": "0",
                    "KVSHRINK_VLLM_KV_SYNC_LOAD_MAX_REQS": "0",
                    "KVSHRINK_VLLM_KV_ASYNC_LOAD_MAX_REQS": "0",
                }
            )
        with self.assertRaises(ValueError):
            load_load_budget_config_from_env(
                {
                    "KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET": "65536",
                    "KVSHRINK_VLLM_KV_PREFETCH_BUDGET_RATIO": "bad",
                    "KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET_PROMOTE_CAP": "0",
                    "KVSHRINK_VLLM_KV_SYNC_LOAD_MAX_REQS": "0",
                    "KVSHRINK_VLLM_KV_ASYNC_LOAD_MAX_REQS": "0",
                }
            )

    def test_budget_formula_6000d_l20_uniform_mamba_draft(self) -> None:
        from iaxl.envs import envs as iaxl_envs

        old_staging = iaxl_envs.IAXL_STAGING_POOL_SIZE_GB
        old_shuffle = iaxl_envs.IAXL_KV_DATA_SHUFFLE
        old_trunc = iaxl_envs.IAXL_KV_LOSSY_TRUNC
        old_slot_kb = os.environ.get("IAXL_STAGING_SLOT_SIZE_KB")
        try:
            iaxl_envs.IAXL_STAGING_POOL_SIZE_GB = 8
            iaxl_envs.IAXL_KV_DATA_SHUFFLE = False
            iaxl_envs.IAXL_KV_LOSSY_TRUNC = 0
            os.environ["IAXL_STAGING_SLOT_SIZE_KB"] = "16"

            layer_names_64: list[str] = []
            for index in range(64):
                layer_names_64.append(f"model.layers.{index}.self_attn.attn")

            connector, _ = make_connector(
                load_token_budget=65536,
                prefetch_token_budget=0,
                compute_token_budget=8192,
                num_layers=64,
                block_size=16,
            )
            connector.groups = {
                0: Group(is_mamba=False, layer_names=layer_names_64, label=None),
            }
            connector.kv_cache_config = KVCacheConfig(
                num_blocks=1000,
                kv_cache_tensors=[],
                kv_cache_groups=[
                    KVCacheGroupSpec(
                        layer_names=layer_names_64,
                        kv_cache_spec=FakeSpec(page_size_bytes=8192, block_size=16),
                    )
                ],
            )
            self.assertEqual(connector._compute_bytes_per_block_per_rank(), 1048576)
            self.assertEqual(connector._compute_prefetch_token_budget(), 32768)

            os.environ["IAXL_STAGING_SLOT_SIZE_KB"] = "8"
            self.assertEqual(connector._compute_bytes_per_block_per_rank(), 524288)
            self.assertEqual(connector._compute_prefetch_token_budget(), 131072)

            connector._load_budget_config = LoadBudgetConfig(
                mode="token_budget",
                load_token_budget=65536,
                prefetch_budget_ratio=0.0,
                sync_load_max_reqs=0,
                async_load_max_reqs=0,
            )
            self.assertEqual(connector._compute_prefetch_token_budget(), 0)

            os.environ["IAXL_STAGING_SLOT_SIZE_KB"] = "16"
            connector_l20, _ = make_connector(
                load_token_budget=32768,
                prefetch_token_budget=0,
                compute_token_budget=2048,
                num_layers=64,
                block_size=16,
            )
            connector_l20.groups = {
                0: Group(is_mamba=False, layer_names=layer_names_64, label=None),
            }
            connector_l20.kv_cache_config = KVCacheConfig(
                num_blocks=1000,
                kv_cache_tensors=[],
                kv_cache_groups=[
                    KVCacheGroupSpec(
                        layer_names=layer_names_64,
                        kv_cache_spec=FakeSpec(page_size_bytes=16384, block_size=16),
                    )
                ],
            )
            self.assertEqual(
                connector_l20._compute_bytes_per_block_per_rank(), 1048576
            )
            self.assertEqual(connector_l20._compute_prefetch_token_budget(), 65536)

            uniform_specs: dict[str, Any] = {}
            uniform_names: list[str] = []
            for index in range(4):
                name = f"model.layers.{index}.self_attn.attn"
                uniform_names.append(name)
                uniform_specs[name] = FakeSpec(page_size_bytes=8192, block_size=16)
            mamba_spec = object.__new__(MambaSpec)
            mamba_name = "model.layers.4.mamba"
            draft_name = "model.layers.5.self_attn.attn"
            connector_hybrid, _ = make_connector(
                load_token_budget=65536,
                prefetch_token_budget=0,
                compute_token_budget=8192,
                num_layers=5,
                block_size=16,
            )
            connector_hybrid.groups = {
                0: Group(
                    is_mamba=False,
                    layer_names=uniform_names + [draft_name],
                    label=None,
                ),
                1: Group(
                    is_mamba=True,
                    layer_names=[mamba_name],
                    label="mamba",
                ),
            }
            connector_hybrid.kv_cache_config = KVCacheConfig(
                num_blocks=1000,
                kv_cache_tensors=[],
                kv_cache_groups=[
                    KVCacheGroupSpec(
                        layer_names=uniform_names + [draft_name],
                        kv_cache_spec=UniformTypeKVCacheSpecs(
                            block_size=16,
                            kv_cache_specs=uniform_specs,
                        ),
                    ),
                    KVCacheGroupSpec(
                        layer_names=[mamba_name],
                        kv_cache_spec=mamba_spec,
                    ),
                ],
            )
            self.assertEqual(
                connector_hybrid._compute_bytes_per_block_per_rank(), 65536
            )

            iaxl_envs.IAXL_STAGING_POOL_SIZE_GB = 2
            connector._load_budget_config = LoadBudgetConfig(
                mode="token_budget",
                load_token_budget=65536,
                prefetch_budget_ratio=2.0,
                sync_load_max_reqs=0,
                async_load_max_reqs=0,
            )
            self.assertEqual(connector._compute_prefetch_token_budget(), 0)

            connector.vllm_device = "cpu"
            self.assertEqual(connector._compute_prefetch_token_budget(), 131072)
        finally:
            iaxl_envs.IAXL_STAGING_POOL_SIZE_GB = old_staging
            iaxl_envs.IAXL_KV_DATA_SHUFFLE = old_shuffle
            iaxl_envs.IAXL_KV_LOSSY_TRUNC = old_trunc
            if old_slot_kb is None:
                os.environ.pop("IAXL_STAGING_SLOT_SIZE_KB", None)
            else:
                os.environ["IAXL_STAGING_SLOT_SIZE_KB"] = old_slot_kb


class TestSubstep2SchedulerStateMachine(unittest.TestCase):
    def test_legacy_path_unchanged_when_budget_zero(self) -> None:
        legacy_cfg = AsyncLoadLayerConfig(
            enabled=True,
            dynamic=True,
            dynamic_rules=((0, 3, 0), (4, None, 8)),
        )
        connector, store = make_connector(
            load_token_budget=0,
            prefetch_token_budget=0,
            num_layers=4,
            async_config=legacy_cfg,
        )
        req = make_request("legacy-1", 4096)
        register_hit(store, req, 4080)
        tokens, is_async = connector.get_num_new_matched_tokens(req, 0)
        self.assertEqual(tokens, 4080)
        self.assertFalse(is_async)
        self.assertIn("legacy-1", connector._req_states)
        connector.update_state_after_alloc(req, make_blocks(256), 4080)
        self.assertIn("legacy-1", connector._reqs_to_load.requests)
        self.assertFalse(connector._reqs_to_load.requests["legacy-1"].is_async)

        meta = KVShrinkConnectorMetadata(
            reqs_to_load=connector._reqs_to_load,
            reqs_to_save=RequestMetadata(),
            scheduled_req_ids={"legacy-1"},
        )
        connector.bind_connector_metadata(meta)
        connector.start_load_kv(FakeForwardContext(attn_metadata=object()))
        self.assertIsNotNone(connector._current_get_tasks)
        self.assertEqual(len(store.get_calls), 1)
        self.assertEqual(store.get_calls[0].layer_names, ["0", "1", "2", "3"])
        store.ready_reqs.add("")
        for layer_name in ("0", "1", "2", "3"):
            connector.wait_for_layer_load(layer_name)
        self.assertIsNone(connector._current_get_tasks)

        disabled_cfg = AsyncLoadLayerConfig(enabled=False)
        attn_conn, attn_store = make_connector(
            load_token_budget=0,
            prefetch_token_budget=0,
            async_config=disabled_cfg,
        )
        attn_req = make_request("sync-disabled", 4096)
        register_hit(attn_store, attn_req, 4080)
        self.assertEqual(
            attn_conn.get_num_new_matched_tokens(attn_req, 0),
            (4080, False),
        )

        mamba_conn, mamba_store = make_connector(
            load_token_budget=0,
            prefetch_token_budget=0,
            has_mamba=True,
            num_layers=4,
            async_config=disabled_cfg,
        )
        mamba_req = make_request("mamba-disabled", 4096)
        register_hit(mamba_store, mamba_req, 4080, mamba_hit_tokens=4080)
        self.assertEqual(
            mamba_conn.get_num_new_matched_tokens(mamba_req, 0),
            (4080, True),
        )
        self.assertEqual(mamba_conn._req_states["mamba-disabled"].async_load_layers, 0)

    def test_burst_16_requests_three_tiers_and_logging(self) -> None:
        connector, store = make_connector(
            load_token_budget=65536,
            prefetch_token_budget=131072,
            compute_token_budget=8192,
        )
        handler = CaptureLogHandler()
        conn_logger = logging.getLogger("kvshrink.kvshrink_connector")
        conn_logger.addHandler(handler)
        try:
            admitted_sync: list[str] = []
            admitted_p1: list[str] = []
            rejected: list[str] = []
            for index in range(16):
                req_id = f"R{index + 1}"
                req = make_request(req_id, 32001)
                register_hit(store, req, 32000)
                tokens, is_async = connector.get_num_new_matched_tokens(req, 0)
                if tokens is None:
                    rejected.append(req_id)
                else:
                    connector.update_state_after_alloc(
                        req, make_blocks(2001), tokens
                    )
                    if is_async:
                        admitted_p1.append(req_id)
                    else:
                        admitted_sync.append(req_id)
        finally:
            conn_logger.removeHandler(handler)

        self.assertEqual(admitted_sync, ["R1", "R2"])
        self.assertEqual(admitted_p1, ["R3", "R4", "R5", "R6"])
        self.assertEqual(len(rejected), 10)
        for req_id in rejected:
            self.assertNotIn(req_id, connector._req_states)

        hit_log_count = 0
        for message in handler.messages:
            if "get_num_new_matched_tokens, req-" in message:
                hit_log_count += 1
                for req_id in rejected:
                    self.assertNotIn(f"req-{req_id},", message)
        self.assertEqual(hit_log_count, 6)

    def test_no_queue_jumping_and_cached_lookup_on_almost_full_window(self) -> None:
        connector, store = make_connector(
            load_token_budget=65536,
            prefetch_token_budget=131072,
            compute_token_budget=8192,
        )
        r1 = make_request("R1", 30401)
        r2 = make_request("R2", 30401)
        register_hit(store, r1, 30400)
        register_hit(store, r2, 30400)
        for req in (r1, r2):
            tokens, is_async = connector.get_num_new_matched_tokens(req, 0)
            self.assertEqual((tokens, is_async), (30400, False))
            connector.update_state_after_alloc(req, make_blocks(1901), tokens)

        p1_reqs: list[FakeRequest] = []
        for index in range(3, 7):
            req = make_request(f"R{index}", 30401)
            register_hit(store, req, 30400)
            p1_reqs.append(req)
            tokens, is_async = connector.get_num_new_matched_tokens(req, 0)
            self.assertEqual((tokens, is_async), (30400, True))
            connector.update_state_after_alloc(req, make_blocks(1901), tokens)

        r7 = make_request("R7", 30401)
        r8_small = make_request("R8", 4001)
        register_hit(store, r7, 30400)
        register_hit(store, r8_small, 4000)

        self.assertEqual(connector.get_num_new_matched_tokens(r7, 0), (None, False))
        self.assertEqual(
            connector.get_num_new_matched_tokens(r8_small, 0), (None, False)
        )
        self.assertIn("R7", connector._known_hit_tokens)
        self.assertIn("R8", connector._known_hit_tokens)

        connector.build_connector_meta(
            FakeSchedulerOutput(num_scheduled_tokens={"R1": 1, "R2": 1})
        )

        has_count_before = len(store.has_calls)
        self.assertEqual(connector.get_num_new_matched_tokens(r7, 0), (None, False))
        self.assertEqual(
            connector.get_num_new_matched_tokens(r8_small, 0), (None, False)
        )
        self.assertEqual(len(store.has_calls), has_count_before)

        connector.build_connector_meta(
            FakeSchedulerOutput(num_scheduled_tokens={"R1": 1, "R2": 1})
        )

        connector.update_connector_output(
            KVConnectorOutput(finished_recving={"R3"})
        )
        connector.update_state_after_alloc(p1_reqs[0], make_blocks(1901), 0)
        has_before_admit = len(store.has_calls)
        tokens_r7, async_r7 = connector.get_num_new_matched_tokens(r7, 0)
        self.assertEqual(len(store.has_calls), has_before_admit + 1)
        self.assertEqual((tokens_r7, async_r7), (30400, True))

    def test_80pct_hit_compute_gate_and_3a_promotion(self) -> None:
        connector, store = make_connector(
            load_token_budget=65536,
            prefetch_token_budget=131072,
            compute_token_budget=8192,
            async_scheduling=False,
        )
        reqs: list[FakeRequest] = []
        for index in range(1, 8):
            req = make_request(f"R{index}", 32000)
            register_hit(store, req, 25600)
            reqs.append(req)

        decisions: list[tuple[Optional[int], bool]] = []
        for req in reqs:
            tokens, is_async = connector.get_num_new_matched_tokens(req, 0)
            decisions.append((tokens, is_async))
            if tokens is not None:
                connector.update_state_after_alloc(req, make_blocks(2000), tokens)

        self.assertEqual(decisions[0], (25600, False))
        for index in range(1, 6):
            self.assertEqual(decisions[index], (25600, True))
        self.assertEqual(decisions[6], (None, False))

        meta0 = connector.build_connector_meta(
            FakeSchedulerOutput(num_scheduled_tokens={"R1": 6400})
        )
        self.assertEqual(meta0.reqs_to_promote, ["R2"])
        self.assertEqual(connector._p1_states["R2"].stage, "PROMOTING")
        self.assertEqual(connector._prefill_remaining, {})

        meta1 = connector.build_connector_meta(
            FakeSchedulerOutput(num_scheduled_tokens={"R1": 1})
        )
        self.assertEqual(meta1.reqs_to_promote, [])

        connector.update_connector_output(
            KVConnectorOutput(finished_recving={"R2"})
        )
        self.assertEqual(connector._p1_states["R2"].stage, "READY_FOR_FORWARD")

        connector.update_state_after_alloc(reqs[1], make_blocks(2000), 0)
        self.assertEqual(connector._p1_states["R2"].stage, "SCHEDULED_THIS_STEP")
        meta2 = connector.build_connector_meta(
            FakeSchedulerOutput(num_scheduled_tokens={"R1": 1, "R2": 6400})
        )
        self.assertNotIn("R2", connector._p1_states)
        self.assertEqual(meta2.reqs_to_promote, ["R3"])

    def test_no_double_compute_subtraction_in_same_step(self) -> None:
        connector, store = make_connector(
            load_token_budget=65536,
            prefetch_token_budget=131072,
            compute_token_budget=8192,
        )
        r1 = make_request("R1", 19000)
        r2 = make_request("R2", 20000)
        register_hit(store, r1, 16000)
        register_hit(store, r2, 16000)

        t1, a1 = connector.get_num_new_matched_tokens(r1, 0)
        self.assertEqual((t1, a1), (16000, False))
        connector.update_state_after_alloc(r1, make_blocks(1200), t1)

        t2, a2 = connector.get_num_new_matched_tokens(r2, 0)
        self.assertEqual((t2, a2), (16000, False))

    def test_allocate_slots_failure_leaves_no_leak(self) -> None:
        connector, store = make_connector(
            load_token_budget=65536,
            prefetch_token_budget=131072,
            compute_token_budget=8192,
        )
        r1 = make_request("R1", 32001)
        register_hit(store, r1, 32000)
        self.assertEqual(connector.get_num_new_matched_tokens(r1, 0), (32000, False))
        connector.build_connector_meta(FakeSchedulerOutput())
        self.assertEqual(connector._req_states, {})
        self.assertEqual(connector._p1_states, {})
        self.assertEqual(connector._pending_decisions, {})
        self.assertEqual(connector._step_p0_load_tokens, 0)

    def test_mamba_fallback_when_prefetch_budget_zero(self) -> None:
        connector, store = make_connector(
            load_token_budget=65536,
            prefetch_token_budget=0,
            compute_token_budget=8192,
            has_mamba=True,
        )
        r1 = make_request("M1", 32001)
        r2 = make_request("M2", 32001)
        register_hit(store, r1, 32000, mamba_hit_tokens=32000)
        register_hit(store, r2, 32000, mamba_hit_tokens=32000)

        t1, a1 = connector.get_num_new_matched_tokens(r1, 0)
        self.assertEqual((t1, a1), (32000, True))
        connector.update_state_after_alloc(r1, make_blocks(2001, num_groups=2), t1)

        t2, a2 = connector.get_num_new_matched_tokens(r2, 0)
        self.assertEqual((t2, a2), (None, False))

    def test_cold_request_passes_when_step_blocked_and_cleanup(self) -> None:
        connector, store = make_connector(
            load_token_budget=65536,
            prefetch_token_budget=131072,
            compute_token_budget=8192,
        )
        connector._step_blocked = True
        cold = make_request("COLD", 4096)
        self.assertEqual(connector.get_num_new_matched_tokens(cold, 0), (0, False))
        connector.update_state_after_alloc(cold, make_blocks(256), 0)
        self.assertIn("COLD", connector._req_states)

        connector._p1_states["COLD"] = P1ReqState(0, 4096, "PREFETCHING")
        connector._known_hit_tokens["COLD"] = 1024
        connector._prefill_remaining["COLD"] = 4096
        connector._step_prefill_admitted["COLD"] = 4096
        delay, extra = connector.request_finished(cold, [])
        self.assertTrue(delay)
        self.assertIsNone(extra)
        self.assertNotIn("COLD", connector._req_states)
        self.assertNotIn("COLD", connector._p1_states)
        self.assertNotIn("COLD", connector._pending_decisions)
        self.assertNotIn("COLD", connector._known_hit_tokens)
        self.assertNotIn("COLD", connector._prefill_remaining)
        self.assertNotIn("COLD", connector._step_prefill_admitted)


class TestSubstep3AbortRace(unittest.TestCase):
    def _verify_scheduler_abort_filter(self, load_token_budget: int) -> None:
        connector, _ = make_connector(
            load_token_budget=load_token_budget,
            prefetch_token_budget=131072 if load_token_budget > 0 else 0,
        )
        r3 = make_request("R3", 1024)
        connector.request_finished(r3, [])
        self.assertIn("R3", connector._finished_before_free)

        out1 = KVConnectorOutput(finished_recving={"R3", "R4"})
        connector.update_connector_output(out1)
        self.assertEqual(out1.finished_recving, {"R4"})
        self.assertIn("R3", connector._finished_before_free)

        out2 = KVConnectorOutput(finished_sending={"R3"})
        connector.update_connector_output(out2)
        self.assertNotIn("R3", connector._finished_before_free)

    def test_scheduler_abort_filter_both_paths(self) -> None:
        self._verify_scheduler_abort_filter(0)
        self._verify_scheduler_abort_filter(65536)

    def _verify_worker_abort_order(self, load_token_budget: int) -> None:
        connector, store = make_connector(
            load_token_budget=load_token_budget,
            prefetch_token_budget=131072 if load_token_budget > 0 else 0,
        )
        connector._pending_load_tasks["R3"] = {
            "0": {"req_id": "R3", "layer": "0"},
            "1": {"req_id": "R3", "layer": "1"},
        }
        connector._pending_load_layers["R3"] = -1 if load_token_budget > 0 else 1
        connector._promote_requested.add("R3")
        store.ready_layers_by_req["R3"] = {"0"}

        completed1, recving1 = connector.get_finished({"R3"})
        self.assertIsNone(recving1)
        self.assertIsNone(completed1)
        self.assertNotIn("R3", connector._promote_requested)

        store.ready_reqs.add("R3")
        completed2, recving2 = connector.get_finished(set())
        self.assertIsNone(recving2)
        self.assertEqual(completed2, {"R3"})
        self.assertNotIn("R3", connector._pending_load_tasks)

    def test_worker_abort_order_both_paths(self) -> None:
        self._verify_worker_abort_order(0)
        self._verify_worker_abort_order(65536)


class TestSubstep4XferPriority(unittest.TestCase):
    def test_kvstore_remote_rejects_nonzero_xfer_priority(self) -> None:
        remote = object.__new__(KVStoreRemote)
        calls: list[Any] = []

        def fake_xfer(*args: Any, **kwargs: Any) -> dict[str, Any]:
            calls.append((args, kwargs))
            return {}

        remote._xfer = fake_xfer
        remote.get([1], ["aa"], xfer_priority=0)
        self.assertEqual(len(calls), 1)
        with self.assertRaises(NotImplementedError):
            remote.get([1], ["aa"], xfer_priority=1)

    def test_kvflow_cuda_roundtrip_with_xfer_priority(self) -> None:
        base_dir = "/_data" if os.path.isdir("/_data") else os.getcwd()
        temp_dir = tempfile.mkdtemp(prefix="phase2_xfer_ut_", dir=base_dir)
        script = (
            "import os, torch\n"
            "from iaxl.kvflow import KVFlow\n"
            "assert torch.cuda.is_available(), 'CUDA required'\n"
            "kv0 = torch.randn((8, 2, 16, 64), dtype=torch.bfloat16, device='cuda:0')\n"
            "kv1 = torch.randn((8, 2, 16, 64), dtype=torch.bfloat16, device='cuda:0')\n"
            "ref0 = kv0[:4].clone()\n"
            "ref1 = kv1[:4].clone()\n"
            "flow = KVFlow(persist_dir='ut_xfer', cache_size_gb=1.0, rank=0, "
            "kv_caches={'0': kv0, '1': kv1})\n"
            "try:\n"
            "    labels = ['b0', 'b1', 'b2', 'b3']\n"
            "    put_tasks = flow.put('kv', ['0', '1'], [0, 1, 2, 3], labels, 'put')\n"
            "    assert flow.put_wait(put_tasks)\n"
            "    for xfer_pri in (0, 1):\n"
            "        kv0[:4].zero_()\n"
            "        kv1[:4].zero_()\n"
            "        torch.cuda.synchronize()\n"
            "        get_tasks = flow.get('kv', ['0', '1'], [0, 1, 2, 3], labels, 'get', "
            "priorities={'0': xfer_pri, '1': xfer_pri}, xfer_priority=xfer_pri)\n"
            "        assert flow.get_wait(get_tasks)\n"
            "        torch.cuda.synchronize()\n"
            "        assert torch.equal(kv0[:4], ref0), f'mismatch layer 0 pri={xfer_pri}'\n"
            "        assert torch.equal(kv1[:4], ref1), f'mismatch layer 1 pri={xfer_pri}'\n"
            "    for bad_pri in (-1, 4):\n"
            "        raised = False\n"
            "        try:\n"
            "            flow.get('kv', ['0'], [0], ['b0'], 'bad', xfer_priority=bad_pri)\n"
            "        except ValueError:\n"
            "            raised = True\n"
            "        assert raised, f'expected ValueError for xfer_priority={bad_pri}'\n"
            "finally:\n"
            "    flow.stop()\n"
            "print('XFER_PRIORITY_CUDA_OK')\n"
        )
        env = dict(os.environ)
        env["IAXL_CACHE_DIR"] = temp_dir
        env["IAXL_KV_COMPRESSION"] = "0"
        env["IAXL_QAT_ZIP_ENABLE"] = "0"
        env["IAXL_IAA_ZIP_ENABLE"] = "0"
        env["IAXL_CPU_ZIP_ENABLE"] = "0"
        env["IAXL_DSA_GD_ENABLE"] = "0"
        env["IAXL_STAGING_POOL_SIZE_GB"] = "1"
        try:
            proc = subprocess.run(
                [sys.executable, "-c", script],
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"stdout={proc.stdout}\nstderr={proc.stderr}",
            )
            self.assertIn("XFER_PRIORITY_CUDA_OK", proc.stdout)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


class TestSubstep5WorkerPromoteAndMambaOrder(unittest.TestCase):
    def test_mamba_groups_submitted_first_and_promote_gating(self) -> None:
        connector, store = make_connector(
            load_token_budget=65536,
            prefetch_token_budget=131072,
            has_mamba=True,
            num_layers=4,
        )
        reqs_to_load = RequestMetadata()
        reqs_to_load.add_request(
            "M1",
            ([1, 2], [0, 10]),
            ["h0", "h1"],
            is_async=True,
            async_load_layers=-1,
        )
        meta1 = KVShrinkConnectorMetadata(
            reqs_to_load=reqs_to_load,
            reqs_to_save=RequestMetadata(),
            scheduled_req_ids=set(),
            reqs_to_promote=[],
        )
        connector.bind_connector_metadata(meta1)
        connector.start_load_kv(FakeForwardContext(attn_metadata=object()))

        self.assertEqual(len(store.get_calls), 2)
        self.assertEqual(store.get_calls[0].label, "mamba")
        self.assertEqual(store.get_calls[0].layer_names, ["2", "3"])
        self.assertEqual(store.get_calls[0].xfer_priority, LOAD_PRIORITY_P1)
        self.assertEqual(store.get_calls[1].label, None)
        self.assertEqual(store.get_calls[1].layer_names, ["0", "1"])
        self.assertEqual(store.get_calls[1].xfer_priority, LOAD_PRIORITY_P1)
        self.assertEqual(store.set_priority_calls, [])

        store.ready_reqs.add("M1")
        completed0, recving0 = connector.get_finished(set())
        self.assertIsNone(completed0)
        self.assertIsNone(recving0)

        meta2 = KVShrinkConnectorMetadata(
            reqs_to_load=RequestMetadata(),
            reqs_to_save=RequestMetadata(),
            scheduled_req_ids=set(),
            reqs_to_promote=["M1", "LATE_DONE"],
        )
        connector._deferred_finished_req_ids.add("LATE_DONE")
        connector.bind_connector_metadata(meta2)
        connector.start_load_kv(FakeForwardContext(attn_metadata=object()))
        self.assertIn("M1", connector._promote_requested)
        self.assertNotIn("LATE_DONE", connector._promote_requested)

        completed1, recving1 = connector.get_finished(set())
        self.assertEqual(completed1, {"LATE_DONE"})
        self.assertEqual(recving1, {"M1"})
class TestThreeSchedulingModes(unittest.TestCase):
    def test_token_budget_capped_limits_95pct_promote_and_blocks_extra_sync(
        self,
    ) -> None:
        connector, store = make_connector(
            load_token_budget=65536,
            prefetch_token_budget=131072,
            compute_token_budget=8192,
            load_budget_mode="token_budget_capped",
        )
        reqs: list[FakeRequest] = []
        for index in range(1, 8):
            req = make_request(f"R{index}", 32000)
            register_hit(store, req, 30400)
            reqs.append(req)

        decisions: list[tuple[Optional[int], bool]] = []
        for req in reqs:
            tokens, is_async = connector.get_num_new_matched_tokens(req, 0)
            decisions.append((tokens, is_async))
            if tokens is not None:
                connector.update_state_after_alloc(req, make_blocks(2000), tokens)

        self.assertEqual(decisions[0], (30400, False))
        self.assertEqual(decisions[1], (30400, False))
        for index in range(2, 6):
            self.assertEqual(decisions[index], (30400, True))
        self.assertEqual(decisions[6], (None, False))

        meta0 = connector.build_connector_meta(
            FakeSchedulerOutput(num_scheduled_tokens={"R1": 1600, "R2": 1600})
        )
        self.assertEqual(meta0.reqs_to_promote, ["R3", "R4"])

        connector_1x, store_1x = make_connector(
            load_token_budget=65536,
            prefetch_token_budget=65536,
            compute_token_budget=8192,
            load_budget_mode="token_budget_capped",
        )
        reqs_1x: list[FakeRequest] = []
        for index in range(1, 6):
            req = make_request(f"Q{index}", 32000)
            register_hit(store_1x, req, 30400)
            reqs_1x.append(req)
        for index in range(4):
            tokens, _ = connector_1x.get_num_new_matched_tokens(reqs_1x[index], 0)
            assert tokens is not None
            connector_1x.update_state_after_alloc(
                reqs_1x[index], make_blocks(2000), tokens
            )
        meta_1x = connector_1x.build_connector_meta(
            FakeSchedulerOutput(num_scheduled_tokens={"Q1": 1600, "Q2": 1600})
        )
        self.assertEqual(meta_1x.reqs_to_promote, ["Q3", "Q4"])

        connector_1x.update_connector_output(
            KVConnectorOutput(finished_recving={"Q3", "Q4"})
        )
        connector_1x.update_state_after_alloc(reqs_1x[2], make_blocks(2000), 0)
        connector_1x.update_state_after_alloc(reqs_1x[3], make_blocks(2000), 0)
        self.assertEqual(connector_1x._step_p0_load_tokens, 60800)
        self.assertEqual(connector_1x._step_p0_load_reqs, 2)

        t5, a5 = connector_1x.get_num_new_matched_tokens(reqs_1x[4], 0)
        self.assertEqual((t5, a5), (30400, True))

    def test_req_concurrency_mode_admission_promote_and_worker(self) -> None:
        connector, store = make_connector(
            load_token_budget=0,
            prefetch_token_budget=0,
            compute_token_budget=8192,
            load_budget_mode="req_concurrency",
            sync_load_max_reqs=2,
            async_load_max_reqs=4,
        )
        reqs: list[FakeRequest] = []
        for index in range(1, 8):
            req = make_request(f"C{index}", 32000)
            register_hit(store, req, 30400)
            reqs.append(req)

        decisions: list[tuple[Optional[int], bool]] = []
        for req in reqs:
            tokens, is_async = connector.get_num_new_matched_tokens(req, 0)
            decisions.append((tokens, is_async))
            if tokens is not None:
                connector.update_state_after_alloc(req, make_blocks(2000), tokens)

        self.assertEqual(decisions[0], (30400, False))
        self.assertEqual(decisions[1], (30400, False))
        for index in range(2, 6):
            self.assertEqual(decisions[index], (30400, True))
        self.assertEqual(decisions[6], (None, False))

        meta0 = connector.build_connector_meta(
            FakeSchedulerOutput(num_scheduled_tokens={"C1": 1600, "C2": 1600})
        )
        self.assertEqual(meta0.reqs_to_promote, ["C3", "C4"])

        worker, worker_store = make_connector(
            load_token_budget=0,
            prefetch_token_budget=0,
            compute_token_budget=8192,
            load_budget_mode="req_concurrency",
            sync_load_max_reqs=2,
            async_load_max_reqs=4,
            num_layers=4,
        )
        worker.bind_connector_metadata(meta0)
        worker.start_load_kv(FakeForwardContext(attn_metadata=object()))
        self.assertEqual(len(worker_store.get_calls), 5)
        self.assertEqual(worker_store.get_calls[0].xfer_priority, 0)
        for index in range(1, 5):
            self.assertEqual(
                worker_store.get_calls[index].xfer_priority, LOAD_PRIORITY_P1
            )
        self.assertEqual(worker._promote_requested, {"C3", "C4"})

        worker_store.ready_reqs.update({"C3", "C4", "C5", "C6"})
        completed, recving = worker.get_finished(set())
        self.assertIsNone(completed)
        self.assertEqual(recving, {"C3", "C4"})

    def test_req_concurrency_80pct_compute_gate_and_no_extra_sync(self) -> None:
        connector, store = make_connector(
            load_token_budget=0,
            prefetch_token_budget=0,
            compute_token_budget=8192,
            load_budget_mode="req_concurrency",
            sync_load_max_reqs=2,
            async_load_max_reqs=2,
        )
        reqs: list[FakeRequest] = []
        for index in range(1, 5):
            req = make_request(f"H{index}", 32000)
            register_hit(store, req, 25600)
            reqs.append(req)

        t1, a1 = connector.get_num_new_matched_tokens(reqs[0], 0)
        self.assertEqual((t1, a1), (25600, False))
        connector.update_state_after_alloc(reqs[0], make_blocks(2000), t1)

        t2, a2 = connector.get_num_new_matched_tokens(reqs[1], 0)
        self.assertEqual((t2, a2), (25600, True))
        connector.update_state_after_alloc(reqs[1], make_blocks(2000), t2)

        t3, a3 = connector.get_num_new_matched_tokens(reqs[2], 0)
        self.assertEqual((t3, a3), (25600, True))
        connector.update_state_after_alloc(reqs[2], make_blocks(2000), t3)

        t4, a4 = connector.get_num_new_matched_tokens(reqs[3], 0)
        self.assertEqual((t4, a4), (None, False))

        meta = connector.build_connector_meta(
            FakeSchedulerOutput(num_scheduled_tokens={"H1": 6400})
        )
        self.assertEqual(meta.reqs_to_promote, ["H2"])

    def test_req_concurrency_sync_only_and_mamba_fallback(self) -> None:
        connector, store = make_connector(
            load_token_budget=0,
            prefetch_token_budget=0,
            compute_token_budget=8192,
            load_budget_mode="req_concurrency",
            sync_load_max_reqs=2,
            async_load_max_reqs=0,
        )
        for index in range(1, 4):
            req = make_request(f"S{index}", 32000)
            register_hit(store, req, 30400)
            tokens, is_async = connector.get_num_new_matched_tokens(req, 0)
            if index <= 2:
                self.assertEqual((tokens, is_async), (30400, False))
                connector.update_state_after_alloc(req, make_blocks(2000), tokens)
            else:
                self.assertEqual((tokens, is_async), (None, False))

        mamba_conn, mamba_store = make_connector(
            load_token_budget=0,
            prefetch_token_budget=0,
            compute_token_budget=8192,
            has_mamba=True,
            load_budget_mode="req_concurrency",
            sync_load_max_reqs=2,
            async_load_max_reqs=0,
        )
        m1 = make_request("MM1", 32001)
        m2 = make_request("MM2", 32001)
        register_hit(mamba_store, m1, 32000, mamba_hit_tokens=32000)
        register_hit(mamba_store, m2, 32000, mamba_hit_tokens=32000)
        t1, a1 = mamba_conn.get_num_new_matched_tokens(m1, 0)
        self.assertEqual((t1, a1), (32000, True))
        mamba_conn.update_state_after_alloc(m1, make_blocks(2001, num_groups=2), t1)
        self.assertEqual(mamba_conn.get_num_new_matched_tokens(m2, 0), (None, False))



        completed2, recving2 = connector.get_finished(set())
        self.assertIsNone(completed2)
        self.assertIsNone(recving2)

    def test_early_start_layers_config_validation(self) -> None:
        cfg_default = build_load_budget_config(65536, 2.0, 1)
        self.assertEqual(cfg_default.early_start_layers, -1)

        cfg_valid = build_load_budget_config(
            65536, 2.0, 1, early_start_layers=16, num_layers=64
        )
        self.assertEqual(cfg_valid.mode, "token_budget_capped")
        self.assertEqual(cfg_valid.early_start_layers, 16)

        cfg_req = build_load_budget_config(
            0,
            2.0,
            0,
            sync_load_max_reqs=2,
            async_load_max_reqs=4,
            early_start_layers=8,
            num_layers=64,
        )
        self.assertEqual(cfg_req.mode, "req_concurrency")
        self.assertEqual(cfg_req.early_start_layers, 8)

        with self.assertRaises(ValueError):
            build_load_budget_config(0, 2.0, 0, early_start_layers=16, num_layers=64)
        with self.assertRaises(ValueError):
            build_load_budget_config(65536, 0.0, 1, early_start_layers=16, num_layers=64)
        with self.assertRaises(ValueError):
            build_load_budget_config(
                0,
                2.0,
                0,
                sync_load_max_reqs=2,
                async_load_max_reqs=0,
                early_start_layers=8,
                num_layers=64,
            )
        with self.assertRaises(ValueError):
            build_load_budget_config(65536, 2.0, 1, early_start_layers=0, num_layers=64)
        with self.assertRaises(ValueError):
            build_load_budget_config(65536, 2.0, 1, early_start_layers=-2, num_layers=64)
        with self.assertRaises(ValueError):
            build_load_budget_config(65536, 2.0, 1, early_start_layers=64, num_layers=64)

        env_valid = {
            "KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET": "65536",
            "KVSHRINK_VLLM_KV_PREFETCH_BUDGET_RATIO": "2.0",
            "KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET_PROMOTE_CAP": "1",
            "KVSHRINK_VLLM_KV_SYNC_LOAD_MAX_REQS": "0",
            "KVSHRINK_VLLM_KV_ASYNC_LOAD_MAX_REQS": "0",
            "KVSHRINK_VLLM_KV_EARLY_START_LAYERS": "16",
        }
        parsed = load_load_budget_config_from_env(env_valid, num_layers=64)
        self.assertEqual(parsed.early_start_layers, 16)

        env_bad = dict(env_valid)
        env_bad["KVSHRINK_VLLM_KV_EARLY_START_LAYERS"] = "abc"
        with self.assertRaises(ValueError):
            load_load_budget_config_from_env(env_bad, num_layers=64)

    def test_bounded_early_start_worker_promote_raise_p0_and_abort(self) -> None:
        connector, store = make_connector(
            load_token_budget=32768,
            prefetch_token_budget=65536,
            compute_token_budget=8192,
            num_layers=6,
            load_budget_mode="token_budget_capped",
            early_start_layers=2,
        )
        r1 = make_request("E1", 32000)
        r2 = make_request("E2", 32000)
        r3 = make_request("E3", 32000)
        register_hit(store, r1, 30400)
        register_hit(store, r2, 30400)
        register_hit(store, r3, 30400)

        t1, a1 = connector.get_num_new_matched_tokens(r1, 0)
        self.assertEqual((t1, a1), (30400, False))
        connector.update_state_after_alloc(r1, make_blocks(2000), t1)

        t2, a2 = connector.get_num_new_matched_tokens(r2, 0)
        self.assertEqual((t2, a2), (30400, True))
        connector.update_state_after_alloc(r2, make_blocks(2000), t2)

        t3, a3 = connector.get_num_new_matched_tokens(r3, 0)
        self.assertEqual((t3, a3), (30400, True))
        connector.update_state_after_alloc(r3, make_blocks(2000), t3)

        meta1 = connector.build_connector_meta(
            FakeSchedulerOutput(num_scheduled_tokens={"E1": 1600})
        )
        self.assertEqual(meta1.reqs_to_promote, ["E2"])
        self.assertEqual(meta1.reqs_to_load.requests["E2"].async_load_layers, 2)
        self.assertEqual(meta1.reqs_to_load.requests["E3"].async_load_layers, 2)

        connector.bind_connector_metadata(meta1)
        connector.start_load_kv(FakeForwardContext(attn_metadata=object()))

        get_by_req = {}
        for call in store.get_calls:
            get_by_req[call.description] = call
        self.assertEqual(
            get_by_req["E2"].priorities,
            {
                "0": LOAD_PRIORITY_P1,
                "1": LOAD_PRIORITY_P1,
                "2": LOAD_PRIORITY_P2,
                "3": LOAD_PRIORITY_P2,
                "4": LOAD_PRIORITY_P2,
                "5": LOAD_PRIORITY_P2,
            },
        )
        self.assertEqual(get_by_req["E2"].xfer_priority, LOAD_PRIORITY_P1)
        self.assertGreater(get_by_req["E2"].bundle_id, 0)
        self.assertGreater(get_by_req["E3"].bundle_id, get_by_req["E2"].bundle_id)
        e2_bundle_id = get_by_req["E2"].bundle_id

        store.ready_layers_by_req["E2"] = {"0", "1"}
        store.ready_layers_by_req["E3"] = {"0", "1"}

        _, finished_recving = connector.get_finished(set())
        self.assertEqual(finished_recving, {"E2"})
        self.assertIn("E2", connector._early_promoted_tasks)
        self.assertIn("E3", connector._pending_load_tasks)

        meta2 = KVShrinkConnectorMetadata(
            reqs_to_load=RequestMetadata(),
            reqs_to_save=RequestMetadata(),
        )
        meta2.scheduled_req_ids.add("E2")
        meta2.reqs_to_promote.append("E3")
        connector.bind_connector_metadata(meta2)
        connector.start_load_kv(FakeForwardContext(attn_metadata=object()))

        self.assertIn("E2", connector._active_promoted_tasks)
        self.assertNotIn("E2", connector._early_promoted_tasks)
        self.assertEqual(store.set_priority_calls, [([e2_bundle_id], LOAD_PRIORITY_P0)])
        self.assertEqual(store.sort_calls, [LOAD_PRIORITY_P0])

        for layer_index in range(6):
            store.ready_layers_by_req["E2"].add(str(layer_index))
            connector.wait_for_layer_load(str(layer_index))
        self.assertEqual(connector._active_promoted_tasks, {})

        _, finished_recving_e3 = connector.get_finished(set())
        self.assertEqual(finished_recving_e3, {"E3"})
        self.assertIn("E3", connector._early_promoted_tasks)

        finished_sending, recving_abort_1 = connector.get_finished({"E3"})
        self.assertIsNone(finished_sending)
        self.assertIsNone(recving_abort_1)
        self.assertIn("E3", connector._deferred_finished_req_ids)

        store.ready_reqs.add("E3")
        finished_sending_2, _ = connector.get_finished(set())
        self.assertEqual(finished_sending_2, {"E3"})
        self.assertNotIn("E3", connector._early_promoted_tasks)
        self.assertNotIn("E3", connector._load_bundle_ids)

    def test_bounded_early_start_mamba_hookless_prefix(self) -> None:
        connector, store = make_connector(
            load_token_budget=0,
            prefetch_token_budget=0,
            compute_token_budget=8192,
            has_mamba=True,
            num_layers=4,
            load_budget_mode="req_concurrency",
            sync_load_max_reqs=1,
            async_load_max_reqs=1,
            early_start_layers=1,
        )
        m1 = make_request("ME1", 32001)
        register_hit(store, m1, 32000, mamba_hit_tokens=32000)

        t1, a1 = connector.get_num_new_matched_tokens(m1, 0)
        self.assertEqual((t1, a1), (32000, True))
        connector.update_state_after_alloc(m1, make_blocks(2001, num_groups=2), t1)

        meta = connector.build_connector_meta(FakeSchedulerOutput(num_scheduled_tokens={}))
        self.assertEqual(meta.reqs_to_promote, ["ME1"])

        connector.bind_connector_metadata(meta)
        connector.start_load_kv(FakeForwardContext(attn_metadata=None))

        self.assertEqual(connector._pending_load_layers["ME1"], 3)
        self.assertEqual(
            store.get_calls[0].priorities,
            {
                "2": LOAD_PRIORITY_P1,
                "3": LOAD_PRIORITY_P1,
                "0": LOAD_PRIORITY_P1,
                "1": LOAD_PRIORITY_P2,
            },
        )
        store.ready_layers_by_req["ME1"] = {"2", "3", "0"}
        _, finished_recving = connector.get_finished(set())
        self.assertEqual(finished_recving, {"ME1"})
        self.assertIn("ME1", connector._early_promoted_tasks)

    def test_async_scheduling_two_step_promote_and_backpressure(self) -> None:
        connector, store = make_connector(
            load_token_budget=131072,
            prefetch_token_budget=262144,
            compute_token_budget=16384,
            has_mamba=True,
            num_layers=4,
            block_size=832,
            load_budget_mode="token_budget_capped",
            early_start_layers=1,
            async_scheduling=True,
        )
        reqs: list[FakeRequest] = []
        for index in range(1, 7):
            req = make_request(f"Q{index}", 32000, block_size=832)
            register_hit(
                store,
                req,
                24960,
                block_size=832,
                mamba_hit_tokens=24960,
            )
            reqs.append(req)
            tokens, is_async = connector.get_num_new_matched_tokens(req, 0)
            self.assertEqual((tokens, is_async), (24960, True))
            connector.update_state_after_alloc(
                req, make_blocks(39, num_groups=2), tokens
            )

        meta0 = connector.build_connector_meta(
            FakeSchedulerOutput(num_scheduled_tokens={})
        )
        self.assertEqual(meta0.reqs_to_promote, ["Q1", "Q2"])
        self.assertEqual(connector._p1_states["Q1"].promoted_step, 0)
        self.assertEqual(connector._p1_states["Q2"].promoted_step, 0)

        meta1 = connector.build_connector_meta(
            FakeSchedulerOutput(num_scheduled_tokens={})
        )
        self.assertEqual(meta1.reqs_to_promote, ["Q3", "Q4"])
        self.assertEqual(connector._p1_states["Q3"].promoted_step, 1)
        self.assertEqual(connector._p1_states["Q4"].promoted_step, 1)

        meta2 = connector.build_connector_meta(
            FakeSchedulerOutput(num_scheduled_tokens={})
        )
        self.assertEqual(meta2.reqs_to_promote, [])

        connector.update_connector_output(
            KVConnectorOutput(finished_recving={"Q1", "Q2", "Q3", "Q4"})
        )
        connector.update_state_after_alloc(reqs[0], make_blocks(39, num_groups=2), 0)
        connector.update_state_after_alloc(reqs[1], make_blocks(39, num_groups=2), 0)
        meta3 = connector.build_connector_meta(
            FakeSchedulerOutput(num_scheduled_tokens={"Q1": 7040, "Q2": 7040})
        )
        self.assertEqual(meta3.reqs_to_promote, [])

        connector.update_state_after_alloc(reqs[2], make_blocks(39, num_groups=2), 0)
        connector.update_state_after_alloc(reqs[3], make_blocks(39, num_groups=2), 0)
        meta4 = connector.build_connector_meta(
            FakeSchedulerOutput(num_scheduled_tokens={"Q3": 7040, "Q4": 7040})
        )
        self.assertEqual(meta4.reqs_to_promote, ["Q5", "Q6"])

        glm_conn, glm_store = make_connector(
            load_token_budget=131072,
            prefetch_token_budget=262144,
            compute_token_budget=16384,
            has_mamba=True,
            num_layers=4,
            block_size=2176,
            load_budget_mode="token_budget_capped",
            early_start_layers=1,
            async_scheduling=True,
        )
        for index in range(1, 3):
            req = make_request(f"G{index}", 128000, block_size=2176)
            register_hit(
                glm_store,
                req,
                119680,
                block_size=2176,
                mamba_hit_tokens=119680,
            )
            tokens, is_async = glm_conn.get_num_new_matched_tokens(req, 0)
            self.assertEqual((tokens, is_async), (119680, True))
            glm_conn.update_state_after_alloc(
                req, make_blocks(59, num_groups=2), tokens
            )
        glm_meta0 = glm_conn.build_connector_meta(
            FakeSchedulerOutput(num_scheduled_tokens={})
        )
        self.assertEqual(glm_meta0.reqs_to_promote, ["G1"])
        glm_meta1 = glm_conn.build_connector_meta(
            FakeSchedulerOutput(num_scheduled_tokens={})
        )
        self.assertEqual(glm_meta1.reqs_to_promote, ["G2"])

    def test_prefetch_only_mode_no_sync_p0_and_direct_early_start(self) -> None:
        cfg = build_load_budget_config(
            0,
            2.0,
            0,
            early_start_layers=16,
            num_layers=64,
            prefetch_token_budget=65536,
        )
        self.assertEqual(cfg.mode, "prefetch_only")
        self.assertEqual(cfg.prefetch_token_budget, 65536)
        self.assertEqual(cfg.early_start_layers, 16)

        with self.assertRaises(ValueError):
            build_load_budget_config(
                65536, 2.0, 1, prefetch_token_budget=65536
            )
        with self.assertRaises(ValueError):
            build_load_budget_config(
                0, 2.0, 0, sync_load_max_reqs=2, prefetch_token_budget=65536
            )
        with self.assertRaises(ValueError):
            build_load_budget_config(0, 2.0, 0, prefetch_token_budget=-1)

        env = {
            "KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET": "0",
            "KVSHRINK_VLLM_KV_PREFETCH_BUDGET_RATIO": "2.0",
            "KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET_PROMOTE_CAP": "0",
            "KVSHRINK_VLLM_KV_SYNC_LOAD_MAX_REQS": "0",
            "KVSHRINK_VLLM_KV_ASYNC_LOAD_MAX_REQS": "0",
            "KVSHRINK_VLLM_KV_PREFETCH_TOKEN_BUDGET": "65536",
            "KVSHRINK_VLLM_KV_EARLY_START_LAYERS": "2",
        }
        parsed = load_load_budget_config_from_env(env, num_layers=6)
        self.assertEqual(parsed.mode, "prefetch_only")
        self.assertEqual(parsed.prefetch_token_budget, 65536)

        connector, store = make_connector(
            load_token_budget=0,
            prefetch_token_budget=65536,
            compute_token_budget=16384,
            has_mamba=False,
            num_layers=6,
            load_budget_mode="prefetch_only",
            early_start_layers=2,
        )
        reqs: list[FakeRequest] = []
        for index in range(1, 5):
            req = make_request(f"P{index}", 32000)
            register_hit(store, req, 30400)
            reqs.append(req)

        t1, a1 = connector.get_num_new_matched_tokens(reqs[0], 0)
        self.assertEqual((t1, a1), (30400, True))
        connector.update_state_after_alloc(reqs[0], make_blocks(2000), t1)

        t2, a2 = connector.get_num_new_matched_tokens(reqs[1], 0)
        self.assertEqual((t2, a2), (30400, True))
        connector.update_state_after_alloc(reqs[1], make_blocks(2000), t2)

        t3, a3 = connector.get_num_new_matched_tokens(reqs[2], 0)
        self.assertEqual((t3, a3), (None, False))

        meta0 = connector.build_connector_meta(
            FakeSchedulerOutput(num_scheduled_tokens={})
        )
        self.assertEqual(meta0.reqs_to_promote, [])

        connector.bind_connector_metadata(meta0)
        connector.start_load_kv(FakeForwardContext(attn_metadata=None))
        store.ready_layers_by_req["P1"] = {"0", "1"}
        completed0, recving0 = connector.get_finished(set())
        self.assertIsNone(completed0)
        self.assertEqual(recving0, {"P1"})
        self.assertIn("P1", connector._early_promoted_tasks)

        connector.update_connector_output(
            KVConnectorOutput(finished_recving={"P1"})
        )
        connector.update_state_after_alloc(reqs[0], make_blocks(2000), 0)

        t3_next, a3_next = connector.get_num_new_matched_tokens(reqs[2], 0)
        self.assertEqual((t3_next, a3_next), (30400, True))
        connector.update_state_after_alloc(reqs[2], make_blocks(2000), t3_next)

        meta1 = connector.build_connector_meta(
            FakeSchedulerOutput(num_scheduled_tokens={"P1": 1600})
        )
        self.assertEqual(meta1.reqs_to_promote, [])
        self.assertNotIn("P1", connector._p1_states)

        p1_bundle_id = connector._load_bundle_ids["P1"]
        connector.bind_connector_metadata(meta1)
        connector.start_load_kv(FakeForwardContext(attn_metadata=object()))
        self.assertIn("P1", connector._active_promoted_tasks)
        self.assertEqual(
            store.set_priority_calls, [([p1_bundle_id], LOAD_PRIORITY_P0)]
        )
        self.assertEqual(store.sort_calls, [LOAD_PRIORITY_P0])

    def test_gpu_kv_and_staging_free_ratio_put_drain_hysteresis(self) -> None:
        sched_conn, _ = make_connector(
            load_token_budget=65536,
            prefetch_token_budget=131072,
            compute_token_budget=16384,
            load_budget_mode="token_budget_capped",
            early_start_layers=2,
        )
        pool = FakeBlockPool(usage=0.85)
        sched_conn.bind_gpu_block_pool(pool)

        meta_running_only = sched_conn.build_connector_meta(
            FakeSchedulerOutput(num_scheduled_tokens={})
        )
        self.assertFalse(meta_running_only.drain_puts)

        req_a = make_request("D1", 1024)
        sched_conn.request_finished_all_groups(req_a, ([1, 2, 0], [2, 3]))
        self.assertEqual(sched_conn._finished_unfreed_blocks["D1"], 3)

        meta_trigger = sched_conn.build_connector_meta(
            FakeSchedulerOutput(num_scheduled_tokens={})
        )
        self.assertTrue(meta_trigger.drain_puts)

        pool.usage = 0.70
        meta_hold = sched_conn.build_connector_meta(
            FakeSchedulerOutput(num_scheduled_tokens={})
        )
        self.assertTrue(meta_hold.drain_puts)

        pool.usage = 0.60
        meta_clear_ratio = sched_conn.build_connector_meta(
            FakeSchedulerOutput(num_scheduled_tokens={})
        )
        self.assertFalse(meta_clear_ratio.drain_puts)

        pool.usage = 0.85
        meta_retrigger = sched_conn.build_connector_meta(
            FakeSchedulerOutput(num_scheduled_tokens={})
        )
        self.assertTrue(meta_retrigger.drain_puts)

        sched_conn.update_connector_output(
            KVConnectorOutput(finished_sending={"D1"})
        )
        self.assertNotIn("D1", sched_conn._finished_unfreed_blocks)
        meta_clear_unfreed = sched_conn.build_connector_meta(
            FakeSchedulerOutput(num_scheduled_tokens={})
        )
        self.assertFalse(meta_clear_unfreed.drain_puts)

        worker_conn, worker_store = make_connector(
            load_token_budget=65536,
            prefetch_token_budget=131072,
            compute_token_budget=16384,
            load_budget_mode="token_budget_capped",
            early_start_layers=2,
            num_layers=4,
        )
        worker_store.fake_staging_free_ratio = 0.15
        worker_store.fake_staging_free_after_reclaim = 0.35
        worker_store.fake_has_pending_puts = True
        worker_conn.bind_connector_metadata(
            KVShrinkConnectorMetadata(
                reqs_to_load=RequestMetadata(),
                reqs_to_save=RequestMetadata(),
                drain_puts=False,
            )
        )
        worker_conn.start_load_kv(FakeForwardContext(attn_metadata=None))
        self.assertEqual(worker_store.reclaim_calls, 1)
        self.assertEqual(worker_store.drain_calls[-1], False)

        worker_store.fake_staging_free_ratio = 0.15
        worker_store.fake_staging_free_after_reclaim = 0.18
        worker_conn.bind_connector_metadata(
            KVShrinkConnectorMetadata(
                reqs_to_load=RequestMetadata(),
                reqs_to_save=RequestMetadata(),
                drain_puts=False,
            )
        )
        worker_conn.start_load_kv(FakeForwardContext(attn_metadata=None))
        self.assertEqual(worker_store.reclaim_calls, 2)
        self.assertEqual(worker_store.drain_calls[-1], True)

        worker_store.fake_staging_free_ratio = 0.30
        worker_store.fake_staging_free_after_reclaim = 0.30
        worker_conn.get_finished(set())
        self.assertEqual(worker_store.reclaim_calls, 3)
        self.assertEqual(worker_store.drain_calls[-1], True)

        worker_store.fake_staging_free_ratio = 0.30
        worker_store.fake_staging_free_after_reclaim = 0.45
        worker_conn.get_finished(set())
        self.assertEqual(worker_store.reclaim_calls, 4)
        self.assertEqual(worker_store.drain_calls[-1], False)

        worker_store.fake_staging_free_ratio = 0.80
        worker_store.fake_has_pending_puts = False
        worker_conn.bind_connector_metadata(
            KVShrinkConnectorMetadata(
                reqs_to_load=RequestMetadata(),
                reqs_to_save=RequestMetadata(),
                drain_puts=True,
            )
        )
        worker_conn.start_load_kv(FakeForwardContext(attn_metadata=None))
        self.assertEqual(worker_store.drain_calls[-1], True)


if __name__ == "__main__":
    unittest.main()

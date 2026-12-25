# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import logging
import os
import sys
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

import torch
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.distributed.parallel_state import (
    get_tensor_model_parallel_rank,
    model_parallel_is_initialized,
)
import vllm.envs as envs
from vllm.model_executor.models.utils import extract_layer_index
from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    MambaSpec,
    UniformTypeKVCacheSpecs,
    group_kernel_blocks,
)

if TYPE_CHECKING:
    from vllm.forward_context import ForwardContext
    from vllm.v1.attention.backend import AttentionMetadata
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request

from iaxl import KVStore, setup_root_logger
from iaxl.envs import envs as iaxl_envs
from iaxl.utils.affinity import bind_cpu_affinity, bind_intel_accel

from .async_load_config import (
    load_async_load_layer_config_from_env,
    load_load_budget_config_from_env,
)

setup_root_logger(show_pid_tid=False)
logger = logging.getLogger(__name__)

ReqId = str

# OMP-Main TaskQueue levels: P0 loads a forward waits on, P1 first N layers, P2 remaining layers.
LOAD_PRIORITY_P0 = 0
LOAD_PRIORITY_P1 = 1
LOAD_PRIORITY_P2 = 2

@dataclass
class ReqMeta:
    # One block table per KV cache group, aligned with block_hashes; 0 marks
    # a block that is not transferred for that group.
    block_ids: tuple[list[int], ...] = ()
    block_hashes: list[str] = field(default_factory=list)
    is_async: bool = False
    async_load_layers: int = -1

    def for_group(self, group_idx: int) -> tuple[list[int], list[str]]:
        pairs = [
            (block_id, block_hash)
            for block_id, block_hash in zip(
                self.block_ids[group_idx], self.block_hashes
            )
            if block_id != 0
        ]
        return [p[0] for p in pairs], [p[1] for p in pairs]


@dataclass
class ReqState:
    num_computed_tokens: int = 0
    existence_cache: list[bool] = field(default_factory=list)
    mamba_existence_cache: list[bool] = field(default_factory=list)
    block_hashes: list[str] = field(default_factory=list)
    # Worker-side block tables per group, mirrored from the scheduler output.
    block_ids: list[list[int]] = field(default_factory=list)
    is_async: bool = False
    async_load_layers: int = -1


@dataclass
class RequestMetadata:
    requests: dict[ReqId, ReqMeta] = field(default_factory=dict)

    def add_request(
        self,
        req_id: ReqId,
        block_ids: tuple[list[int], ...],
        block_hashes: list[str],
        is_async: bool = False,
        async_load_layers: int = -1,
    ) -> None:
        self.requests[req_id] = ReqMeta(
            block_ids,
            block_hashes,
            is_async,
            async_load_layers,
        )


def per_layer_hooked_classes() -> frozenset[type]:
    """Classes whose attention forward already carries the per-layer hook."""
    from vllm.model_executor.layers.attention.attention import Attention
    from vllm.model_executor.layers.attention.mla_attention import MLAAttention

    classes = {Attention, MLAAttention}
    for module_name, class_name in (
        ("vllm.models.qwen4_exp.nvidia.qsa", "Qwen4ExpQSAAttention"),
        ("vllm.models.kimi_k3.nvidia.mla", "MultiHeadLatentAttention"),
    ):
        module = sys.modules.get(module_name)
        cls = getattr(module, class_name, None)
        if cls is not None:
            classes.add(cls)
    return frozenset(classes)


def _hookless_layer_names(
    vllm_config: VllmConfig, kv_caches: dict[str, torch.Tensor]
) -> set[str]:
    """Return cache names whose class is not in the per-layer hook allowlist."""
    from vllm.config.vllm import get_layers_from_vllm_config
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase

    layers = get_layers_from_vllm_config(vllm_config, AttentionLayerBase)
    hooked_classes = per_layer_hooked_classes()
    return {
        name
        for name in kv_caches
        if name not in layers or type(layers[name]) not in hooked_classes
    }


@dataclass
class Group:
    """One KV cache group; its position in ``connector.groups`` is the group id."""

    is_mamba: bool
    layer_names: list[str]
    # KVStore namespace: attention keeps the store default "kv", mamba its own.
    label: Optional[str]


@dataclass
class PendingDecision:
    req_state: ReqState
    ext_tokens: int
    is_async: bool
    uncached_tokens: int


@dataclass
class P1ReqState:
    ext_tokens: int
    uncached_tokens: int
    stage: str
    promoted_step: int = -1


@dataclass
class KVShrinkConnectorMetadata(KVConnectorMetadata):
    reqs_to_load: RequestMetadata
    reqs_to_save: RequestMetadata
    scheduled_req_ids: set[ReqId] = field(default_factory=set)
    reqs_to_promote: list[ReqId] = field(default_factory=list)
    drain_puts: bool = False


class KVShrinkConnector(KVConnectorBase_V1, SupportsHMA):
    @classmethod
    def requires_piecewise_for_cudagraph(
        cls, extra_config: dict[str, Any]
    ) -> bool:
        return True

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig | None = None,
    ) -> None:
        super().__init__(
            vllm_config=vllm_config,
            role=role,
            kv_cache_config=kv_cache_config,
        )
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.model_config = vllm_config.model_config
        # (is_mamba, layer_names) per KV cache group; all groups share one
        # block size, which is the enlarged one on hybrid models. Groups that
        # are not transferable keep their id but carry no layers.
        self.num_groups = len(kv_cache_config.kv_cache_groups)
        self.groups: dict[int, Group] = {}
        for group_id, kv_group in enumerate(kv_cache_config.kv_cache_groups):
            spec = kv_group.kv_cache_spec
            if isinstance(spec, UniformTypeKVCacheSpecs):
                spec = next(iter(spec.kv_cache_specs.values()))
            is_mamba = isinstance(spec, MambaSpec)
            if not (kv_group.enable_kv_transfer and kv_group.kv_cache_spec.prefix_cacheable):
                continue
            self.groups[group_id] = Group(
                is_mamba=is_mamba,
                layer_names=list(kv_group.layer_names),
                label="mamba" if is_mamba else None,
            )
        self.has_mamba = any(group.is_mamba for group in self.groups.values())
        if self.has_mamba and vllm_config.cache_config.mamba_cache_mode != "align":
            raise ValueError(
                "KVShrinkConnector on hybrid models requires "
                "mamba_cache_mode='align', got "
                f"{vllm_config.cache_config.mamba_cache_mode!r}"
            )
        block_sizes = {
            kv_cache_config.kv_cache_groups[group_id].kv_cache_spec.block_size
            for group_id in self.groups
        }
        assert len(block_sizes) == 1, block_sizes
        self.block_size = block_sizes.pop()
        logger.info(
            "KVShrinkConnector(%s): block_size=%d, has_mamba=%s, "
            "mamba_cache_mode=%r, prefix caching=%s",
            role.name,
            self.block_size,
            self.has_mamba,
            vllm_config.cache_config.mamba_cache_mode,
            vllm_config.cache_config.enable_prefix_caching,
        )
        self.tp_size = vllm_config.parallel_config.tensor_parallel_size
        self.num_layers = self.model_config.get_num_layers(
            vllm_config.parallel_config
        )
        self.vllm_device = vllm_config.device_config.device_type
        parallel_config = vllm_config.parallel_config
        # data_parallel_index, not data_parallel_rank (vLLM resets the latter
        # to 0 for dense models).
        self.dp_rank = parallel_config.data_parallel_index
        if self.model_config.is_moe:
            self.dp_size = parallel_config.data_parallel_size
        else:
            self.dp_size = int(os.environ.get("DP_SIZE", "1"))
            logger.warning(
                "Dense model: reading DP size from the DP_SIZE env var (%d) "
                "because vLLM resets data_parallel_size to 1 for dense models.",
                self.dp_size,
            )
        self.tp_rank = (
            get_tensor_model_parallel_rank()
            if model_parallel_is_initialized()
            else 0
        )
        # Globally-unique worker index / total worker count: KVStore/CPU/port identity.
        self.global_rank = self.dp_rank * self.tp_size + self.tp_rank
        self.global_size = self.dp_size * self.tp_size

        self._req_states: dict[ReqId, ReqState] = {}
        self._p1_states: dict[ReqId, P1ReqState] = {}
        self._sched_step = 0
        self._async_scheduling = bool(
            vllm_config.scheduler_config.async_scheduling
        )
        self._step_p0_load_tokens = 0
        self._step_p0_load_reqs = 0
        self._step_compute_tokens = 0
        self._step_prefill_admitted: dict[ReqId, int] = {}
        self._prefill_remaining: dict[ReqId, int] = {}
        self._pending_decisions: dict[ReqId, PendingDecision] = {}
        self._known_hit_tokens: dict[ReqId, int] = {}
        self._step_blocked = False
        self._finished_before_free: set[ReqId] = set()
        self._gpu_block_pool: Any = None
        self._finished_unfreed_blocks: dict[ReqId, int] = {}
        self._gpu_kv_drain_puts = False
        self._staging_drain_puts = False
        self._last_gpu_drain_puts = False
        self._reqs_to_load = RequestMetadata()
        self._reqs_to_save = RequestMetadata()
        self._current_get_tasks: Optional[dict[str, Any]] = None
        self._current_put_tasks: dict[ReqId, list[dict[str, Any]]] = {}
        self._deferred_finished_req_ids: set[ReqId] = set()
        self._promote_requested: set[ReqId] = set()
        self._last_layer_name: Optional[str] = None
        # vLLM layer name -> KVStore key: the transformer layer index, plus an
        # ordinal when one layer owns several caches.
        self._layer_key: dict[str, str] = {}
        self._hooked_layer_group: dict[str, int] = {}
        self._hookless_group_layers: dict[int, list[str]] = {}
        self.num_hookless_layers = 0
        # Ordered worker-side KVStore keys (populated in register_kv_caches),
        # used to select the first N layers for async early-start.
        self._layer_names: list[str] = []
        # Async load bookkeeping (worker side).
        # Per-request tasks still loading across scheduler steps.
        self._pending_load_tasks: dict[ReqId, dict[str, Any]] = {}
        # Early-start layer count selected for each pending async request.
        self._pending_load_layers: dict[ReqId, int] = {}
        # Tasks early-promoted (first N layers done) whose remaining layers are
        # waited on-demand in wait_for_layer_load during the prefill forward.
        self._early_promoted_tasks: dict[ReqId, dict[str, Any]] = {}
        # Early-promoted tasks active for the current forward pass.
        self._active_promoted_tasks: dict[ReqId, dict[str, Any]] = {}
        # TaskQueue bundle id of each async request's remaining layers until they are raised.
        self._load_bundle_ids: dict[ReqId, int] = {}
        # 0 means no bundle in the TaskQueue.
        self._next_load_bundle_id = 1

        self._load_budget_config = load_load_budget_config_from_env(
            num_layers=self.num_layers,
        )
        self.load_budget_mode = self._load_budget_config.mode
        self.load_token_budget = self._load_budget_config.load_token_budget
        self.sync_load_max_reqs = self._load_budget_config.sync_load_max_reqs
        self.async_load_max_reqs = self._load_budget_config.async_load_max_reqs
        self.early_start_layers = self._load_budget_config.early_start_layers
        self._put_drain_low_free_ratio = (
            self._load_budget_config.put_drain_low_free_ratio
        )
        self._put_drain_high_free_ratio = min(
            1.0, self._put_drain_low_free_ratio * 2.0
        )
        self.compute_token_budget = (
            vllm_config.scheduler_config.max_num_batched_tokens
        )
        if self.load_budget_mode == "off":
            self._async_load_layer_config = load_async_load_layer_config_from_env(
                num_layers=self.num_layers,
            )
            self.prefetch_token_budget = 0
        elif self.load_budget_mode == "req_concurrency":
            self._async_load_layer_config = None
            self.prefetch_token_budget = 0
        else:
            self._async_load_layer_config = None
            self.prefetch_token_budget = self._compute_prefetch_token_budget()

        if role == KVConnectorRole.SCHEDULER:
            _, hash_block_size = resolve_kv_cache_block_sizes(
                kv_cache_config, vllm_config
            )
            if hash_block_size != self.block_size:
                raise ValueError(
                    "KVShrinkConnector needs one vLLM block hash per "
                    f"{self.block_size} tokens, got hash_block_size={hash_block_size}"
                )
            hash_algo = vllm_config.cache_config.prefix_caching_hash_algo
            if (
                hash_algo in ("xxhash", "xxhash_cbor")
                and os.getenv("PYTHONHASHSEED") is None
            ):
                raise ValueError(
                    f"KVShrinkConnector with prefix_caching_hash_algo={hash_algo!r} "
                    "requires PYTHONHASHSEED, otherwise block hashes differ "
                    "between processes"
                )
            # Scheduler store reads its DP group's tp0; offset mgmt ports by DP
            # group so DP schedulers on one host don't clash.
            iaxl_envs.IAXL_API_CONTROLLER_PORT += self.dp_rank
            iaxl_envs.IAXL_API_WORKER_BASE_PORT += self.dp_rank * self.tp_size
            self.kvstore: Optional[KVStore] = KVStore(
                model_name=os.path.basename(self.model_config.model),
                layer_names=[str(index) for index in range(self.num_layers)],
                rank=self.dp_rank * self.tp_size,
                tp_size=self.tp_size,
            )
        else:
            self.kvstore = None
            if not iaxl_envs.IAXL_RDMA_ENABLE:  # compression/DSA run on the daemon node
                self._bind_cpu_affinity()
                self._bind_intel_accel()

    def _compute_bytes_per_block_per_rank(self) -> int:
        slot_kb_text = os.getenv("IAXL_STAGING_SLOT_SIZE_KB", "16")
        try:
            slot_kb = int(slot_kb_text)
        except ValueError as error:
            raise ValueError(
                f"IAXL_STAGING_SLOT_SIZE_KB must be an integer, got {slot_kb_text!r}"
            ) from error
        if slot_kb <= 0:
            raise ValueError(
                f"IAXL_STAGING_SLOT_SIZE_KB must be > 0, got {slot_kb}"
            )
        slot_bytes = slot_kb * 1024

        total_page_bytes = 0
        for group_id, group in self.groups.items():
            if group.is_mamba:
                continue
            kv_group = self.kv_cache_config.kv_cache_groups[group_id]
            group_spec = kv_group.kv_cache_spec
            per_layer_specs: dict[str, Any] = {}
            if isinstance(group_spec, UniformTypeKVCacheSpecs):
                per_layer_specs = group_spec.kv_cache_specs
            for layer_name in group.layer_names:
                if extract_layer_index(layer_name) >= self.num_layers:
                    continue
                layer_spec = per_layer_specs.get(layer_name, group_spec)
                if isinstance(layer_spec, MambaSpec):
                    continue
                page_bytes = layer_spec.page_size_bytes
                slots_per_page = (page_bytes + slot_bytes - 1) // slot_bytes
                total_page_bytes += slots_per_page * slot_bytes
        if total_page_bytes <= 0:
            raise ValueError(
                f"Invalid total Attention page_size_bytes: {total_page_bytes}"
            )
        return total_page_bytes

    def _compute_prefetch_token_budget(self) -> int:
        if self.load_budget_mode == "prefetch_only":
            raw_prefetch_budget = self._load_budget_config.prefetch_token_budget
        else:
            raw_prefetch_budget = int(
                self.load_token_budget * self._load_budget_config.prefetch_budget_ratio
            )
        is_cpu_in_place = self.vllm_device == "cpu" and not (
            iaxl_envs.IAXL_KV_DATA_SHUFFLE or iaxl_envs.IAXL_KV_LOSSY_TRUNC
        )
        if is_cpu_in_place:
            return raw_prefetch_budget
        staging_bytes = iaxl_envs.IAXL_STAGING_POOL_SIZE_GB * (1024**3)
        bytes_per_block = self._compute_bytes_per_block_per_rank()
        staging_tokens = (staging_bytes * self.block_size) // bytes_per_block
        save_reserve_tokens = 4 * self.compute_token_budget
        if self.load_budget_mode == "prefetch_only":
            max_prefetch_tokens = max(
                0, (staging_tokens - save_reserve_tokens) // 2
            )
        else:
            max_prefetch_tokens = max(
                0, staging_tokens - self.load_token_budget - save_reserve_tokens
            )
        return min(raw_prefetch_budget, max_prefetch_tokens)

    def _bind_cpu_affinity(self) -> None:
        spec = os.getenv("KVSHRINK_CPU_OMP_THREADS_BIND")
        if spec:
            cpus = spec.split("|")
            if len(cpus) <= self.global_rank:
                raise ValueError(
                    f"KVSHRINK_CPU_OMP_THREADS_BIND has {len(cpus)} entries, "
                    f"but rank is {self.global_rank}"
                )
            os.environ["IAXL_CPU_OMP_THREADS_BIND"] = cpus[self.global_rank]
            logger.info(
                "Bound rank %d: IAXL_CPU_OMP_THREADS_BIND=%s",
                self.global_rank,
                cpus[self.global_rank],
            )
        if self.vllm_device == "cpu":  # vLLM's CPU worker binds itself
            return
        bind_cpu_affinity(
            self.global_rank, self.global_size, envs.VLLM_CPU_OMP_THREADS_BIND
        )

    def _bind_intel_accel(self) -> None:
        bind_intel_accel(self.global_rank)

    def _store(self) -> KVStore:
        if self.kvstore is None:
            raise RuntimeError("KVStore has not been initialized")
        return self.kvstore

    def _current_block_ids(
        self, scheduler_output: SchedulerOutput, req_id: str
    ) -> list[list[int]]:
        # Copy the current snapshot so later CoW moves cannot change it. A
        # cached request in vLLM 0.29 can be absent from the snapshot when
        # it has neither new blocks nor a boundary offload. vLLM 0.33
        # includes every scheduled request.
        state = scheduler_output.kv_connector_block_state
        if hasattr(state, "get_block_ids"):
            block_ids = state.get_block_ids(req_id)
        else:
            block_ids = state.block_ids.get(req_id)
        if block_ids is None:
            block_ids = self._req_states[req_id].block_ids
        return [list(ids) for ids in block_ids]

    @staticmethod
    def _boundary_offloads(scheduler_output: SchedulerOutput, req_id: str):
        return list(
            scheduler_output.kv_connector_block_state.boundary_state_offloads.get(
                req_id, []
            )
        )

    ############################################################
    # Scheduler Side Methods
    ############################################################

    def _p1_inflight_tokens(self) -> int:
        total = 0
        for p1_state in self._p1_states.values():
            if p1_state.stage in ("PREFETCHING", "PROMOTING", "READY_FOR_FORWARD"):
                total += p1_state.ext_tokens
        return total

    def _has_unpromoted_p1(self) -> bool:
        for p1_state in self._p1_states.values():
            if p1_state.stage in ("PREFETCHING", "PROMOTING"):
                return True
        return False

    def _has_unscheduled_ready_p1(self) -> bool:
        for p1_state in self._p1_states.values():
            if p1_state.stage == "READY_FOR_FORWARD":
                return True
        return False

    def _prefill_backlog_tokens(self) -> int:
        total = 0
        for remaining in self._prefill_remaining.values():
            total += remaining
        return total

    def _p1_inflight_reqs(self) -> int:
        count = 0
        for p1_state in self._p1_states.values():
            if p1_state.stage in ("PREFETCHING", "PROMOTING", "READY_FOR_FORWARD"):
                count += 1
        return count

    def _prefetch_enabled(self) -> bool:
        if self.load_budget_mode == "req_concurrency":
            return self.async_load_max_reqs > 0
        return self.prefetch_token_budget > 0

    def _passes_tier1_compute_gate(self, uncached_tokens: int) -> bool:
        if not self._prefetch_enabled():
            return True
        backlog = self._prefill_backlog_tokens()
        if backlog == 0 and self._step_compute_tokens == 0:
            return True
        remaining_compute = (
            self.compute_token_budget
            - min(backlog, self.compute_token_budget)
            - self._step_compute_tokens
        )
        return uncached_tokens <= remaining_compute

    def _can_admit_sync_p0(
        self, ext_tokens: int, uncached_tokens: int
    ) -> bool:
        if self.has_mamba or self.load_budget_mode == "prefetch_only":
            return False
        if self._has_unpromoted_p1() or self._has_unscheduled_ready_p1():
            return False
        if self.load_budget_mode == "req_concurrency":
            fits_load = self._step_p0_load_reqs < self.sync_load_max_reqs
        else:
            fits_load = self._step_p0_load_reqs == 0 or (
                self._step_p0_load_tokens + ext_tokens <= self.load_token_budget
            )
        if not fits_load:
            return False
        return self._passes_tier1_compute_gate(uncached_tokens)

    def _can_admit_prefetch_p1(self, ext_tokens: int) -> bool:
        if self.load_budget_mode == "req_concurrency":
            inflight_reqs = self._p1_inflight_reqs()
            if self.has_mamba and inflight_reqs == 0:
                return True
            return (
                self.async_load_max_reqs > 0
                and inflight_reqs < self.async_load_max_reqs
            )
        inflight = self._p1_inflight_tokens()
        if self.has_mamba:
            if inflight == 0:
                return True
            return (
                self.prefetch_token_budget > 0
                and inflight + ext_tokens <= self.prefetch_token_budget
            )
        if self.prefetch_token_budget == 0:
            return False
        return (
            inflight == 0
            or inflight + ext_tokens <= self.prefetch_token_budget
        )

    def _can_promote_p1(
        self,
        promote_reqs: int,
        promote_compute_tokens: int,
        promote_ext_tokens: int,
        p1_state: P1ReqState,
    ) -> bool:
        if promote_reqs == 0:
            return True
        if (
            promote_compute_tokens + p1_state.uncached_tokens
            > self.compute_token_budget
        ):
            return False
        if self.load_budget_mode == "token_budget_capped":
            return (
                promote_ext_tokens + p1_state.ext_tokens
                <= self.load_token_budget
            )
        if self.load_budget_mode == "req_concurrency":
            return promote_reqs < self.sync_load_max_reqs
        return True

    def _slice_load_block_ids(
        self,
        block_ids: tuple[list[int], ...],
        load_start: int,
        load_end: int,
    ) -> tuple[list[int], ...]:
        all_ids: list[list[int]] = []
        for _ in range(self.num_groups):
            all_ids.append([])
        for group_id, group in self.groups.items():
            group_ids = list(block_ids[group_id])[load_start:load_end]
            if group.is_mamba and len(group_ids) > 1:
                group_ids[:-1] = [0] * (len(group_ids) - 1)
            all_ids[group_id] = group_ids
        return tuple(all_ids)

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[Optional[int], bool]:
        if self.load_budget_mode != "off":
            cached_hit_tokens = self._known_hit_tokens.get(request.request_id)
            if cached_hit_tokens is not None:
                cached_uncached = max(
                    0,
                    request.num_tokens - num_computed_tokens - cached_hit_tokens,
                )
                if self._step_blocked or (
                    not self._can_admit_sync_p0(
                        cached_hit_tokens, cached_uncached
                    )
                    and not self._can_admit_prefetch_p1(cached_hit_tokens)
                ):
                    self._step_blocked = True
                    return None, False
        else:
            if self._req_states.pop(request.request_id, None) is not None:
                logger.warning("Discarded stale state for request %s", request.request_id)

        # vLLM always computes the last prompt token, so it is never loaded.
        num_blocks = (request.num_tokens - 1) // self.block_size
        block_hashes: list[str] = []
        for block_hash in request.block_hashes[:num_blocks]:
            block_hashes.append(block_hash.hex())
        existence_cache = self._store().has(block_hashes)
        state = ReqState(
            num_computed_tokens=num_computed_tokens,
            existence_cache=existence_cache,
            block_hashes=block_hashes,
        )

        matched_blocks = next(
            (
                index
                for index, exists in enumerate(existence_cache)
                if not exists
            ),
            len(existence_cache),
        )
        if self.has_mamba:
            attention_matched_blocks = matched_blocks
            # A hit must end at a block whose mamba state was saved.
            state.mamba_existence_cache = self._store().has(
                block_hashes, label="mamba", truncate=False
            )
            while (
                matched_blocks > 0
                and not state.mamba_existence_cache[matched_blocks - 1]
            ):
                matched_blocks -= 1
            # Stop the chunk at the end of the stored attention KV to save its mamba state.
            if attention_matched_blocks > matched_blocks:
                request.shared_prefix_boundary = (
                    attention_matched_blocks * self.block_size
                )
        matched_tokens = matched_blocks * self.block_size
        num_new_tokens = max(0, matched_tokens - num_computed_tokens)

        if self.load_budget_mode == "off":
            self._req_states[request.request_id] = state

            # Concurrency is approximated by the number of in-flight requests.
            selected_layers = self._async_load_layer_config.select(
                len(self._req_states)
            )
            use_async = num_new_tokens > 0 and (
                self.has_mamba or selected_layers != 0
            )
            state.is_async = use_async
            if use_async:
                state.async_load_layers = selected_layers

            logger.info(
                f"get_num_new_matched_tokens, req-{request.request_id}, "
                f"externally-cached tokens: {num_new_tokens}, "
                f"locally-cached tokens: {num_computed_tokens}, async={use_async}, "
                f"selected_load_layers={selected_layers}, "
                f"async_load_layers={state.async_load_layers}, "
                f"shared_prefix_boundary={request.shared_prefix_boundary}"
            )
            return num_new_tokens, use_async

        uncached_tokens = max(
            0, request.num_tokens - num_computed_tokens - num_new_tokens
        )
        if num_new_tokens == 0:
            self._known_hit_tokens.pop(request.request_id, None)
            self._pending_decisions[request.request_id] = PendingDecision(
                req_state=state,
                ext_tokens=0,
                is_async=False,
                uncached_tokens=uncached_tokens,
            )
            return 0, False

        if not self._step_blocked and self._can_admit_sync_p0(
            num_new_tokens, uncached_tokens
        ):
            state.is_async = False
            self._pending_decisions[request.request_id] = PendingDecision(
                req_state=state,
                ext_tokens=num_new_tokens,
                is_async=False,
                uncached_tokens=uncached_tokens,
            )
            return num_new_tokens, False

        if not self._step_blocked and self._can_admit_prefetch_p1(num_new_tokens):
            state.is_async = True
            state.async_load_layers = self.early_start_layers
            self._pending_decisions[request.request_id] = PendingDecision(
                req_state=state,
                ext_tokens=num_new_tokens,
                is_async=True,
                uncached_tokens=uncached_tokens,
            )
            return num_new_tokens, True

        self._known_hit_tokens[request.request_id] = num_new_tokens
        self._step_blocked = True
        return None, False

    def update_state_after_alloc(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        num_external_tokens: int,
    ) -> None:
        if self.load_budget_mode == "off":
            state = self._req_states.get(request.request_id)
            if state is None:
                raise RuntimeError(f"Missing state for request {request.request_id}")

            if num_external_tokens == 0:
                return
            if num_external_tokens % self.block_size != 0:
                raise ValueError("External token count must be block aligned")

            block_ids = blocks.get_block_ids()
            load_start = state.num_computed_tokens // self.block_size
            load_end = load_start + num_external_tokens // self.block_size
            assert load_end <= len(state.block_hashes)

            self._reqs_to_load.add_request(
                request.request_id,
                self._slice_load_block_ids(block_ids, load_start, load_end),
                state.block_hashes[load_start:load_end],
                is_async=state.is_async,
                async_load_layers=state.async_load_layers,
            )
            return

        decision = self._pending_decisions.pop(request.request_id, None)
        if decision is not None:
            if self._req_states.pop(request.request_id, None) is not None:
                logger.warning(
                    "Discarded stale state for request %s", request.request_id
                )
            state = decision.req_state
            self._req_states[request.request_id] = state
            self._known_hit_tokens.pop(request.request_id, None)
            use_async = num_external_tokens > 0 and decision.is_async
            state.is_async = use_async
            state.async_load_layers = self.early_start_layers if use_async else -1
            selected_layers = self.early_start_layers if use_async else 0
            logger.info(
                "get_num_new_matched_tokens, req-%s, "
                "externally-cached tokens: %d, "
                "locally-cached tokens: %d, async=%s, "
                "selected_load_layers=%d, "
                "async_load_layers=%d, "
                "shared_prefix_boundary=%d",
                request.request_id,
                num_external_tokens,
                state.num_computed_tokens,
                use_async,
                selected_layers,
                state.async_load_layers,
                request.shared_prefix_boundary,
            )
            if num_external_tokens == 0:
                uncached = max(0, request.num_tokens - state.num_computed_tokens)
                self._step_compute_tokens += uncached
                self._step_prefill_admitted[request.request_id] = uncached
                return
            if num_external_tokens % self.block_size != 0:
                raise ValueError("External token count must be block aligned")
            block_ids = blocks.get_block_ids()
            load_start = state.num_computed_tokens // self.block_size
            load_end = load_start + num_external_tokens // self.block_size
            assert load_end <= len(state.block_hashes)
            self._reqs_to_load.add_request(
                request.request_id,
                self._slice_load_block_ids(block_ids, load_start, load_end),
                state.block_hashes[load_start:load_end],
                is_async=use_async,
                async_load_layers=state.async_load_layers,
            )
            if use_async:
                self._p1_states[request.request_id] = P1ReqState(
                    ext_tokens=num_external_tokens,
                    uncached_tokens=decision.uncached_tokens,
                    stage="PREFETCHING",
                )
            else:
                self._step_p0_load_tokens += num_external_tokens
                self._step_p0_load_reqs += 1
                self._step_compute_tokens += decision.uncached_tokens
                self._step_prefill_admitted[request.request_id] = (
                    decision.uncached_tokens
                )
            return

        state = self._req_states.get(request.request_id)
        if state is None:
            raise RuntimeError(f"Missing state for request {request.request_id}")
        if num_external_tokens == 0:
            p1_state = self._p1_states.get(request.request_id)
            if p1_state is not None:
                p1_state.stage = "SCHEDULED_THIS_STEP"
                self._step_compute_tokens += p1_state.uncached_tokens
                self._step_prefill_admitted[request.request_id] = (
                    p1_state.uncached_tokens
                )
                if self.load_budget_mode in (
                    "token_budget_capped",
                    "req_concurrency",
                ):
                    self._step_p0_load_tokens += p1_state.ext_tokens
                    self._step_p0_load_reqs += 1
            return
        raise RuntimeError(
            f"Missing pending decision for external load of request {request.request_id}"
        )

    def _add_request_to_save(
        self,
        req_id: ReqId,
        num_computed_tokens: int,
        num_scheduled_tokens: int,
        boundary_offloads: list[tuple[int, int, int]],
    ) -> None:
        state = self._req_states.get(req_id)
        if state is None:
            raise RuntimeError(f"Missing state for request {req_id}")

        num_tokens = num_computed_tokens + num_scheduled_tokens
        start = num_computed_tokens // self.block_size
        end = min(num_tokens // self.block_size, len(state.block_hashes))
        if end <= start:
            return
        boundaries: dict[int, list[tuple[int, int]]] = {}
        for gid, block_id, tokens in boundary_offloads:
            boundaries.setdefault(gid, []).append((block_id, tokens))

        all_ids: list[list[int]] = [[] for _ in range(self.num_groups)]
        for group_id, group in self.groups.items():
            blocks = [0] * len(state.block_hashes)
            exists = (
                state.mamba_existence_cache
                if group.is_mamba
                else state.existence_cache
            )
            if group.is_mamba:
                # boundary_offloads carries the exact GPU block id of every
                # committed boundary; the request still owns it this step.
                candidates = (
                    (tokens // self.block_size - 1, block_id)
                    for block_id, tokens in boundaries.get(group_id, ())
                )
            else:
                ids = state.block_ids[group_id]
                candidates = (
                    (index, ids[index])
                    for index in range(start, min(len(ids), end))
                )
            for index, block_id in candidates:
                if block_id and start <= index < end and not exists[index]:
                    blocks[index] = block_id
            all_ids[group_id] = blocks

        if any(any(ids) for ids in all_ids):
            self._reqs_to_save.add_request(
                req_id, tuple(all_ids), state.block_hashes
            )

    def bind_gpu_block_pool(self, gpu_block_pool: Any) -> None:
        self._gpu_block_pool = gpu_block_pool

    def _update_gpu_kv_drain_puts(self) -> bool:
        if self._gpu_block_pool is None or self._put_drain_low_free_ratio == 0.0:
            self._gpu_kv_drain_puts = False
            return False
        free_ratio = 1.0 - self._gpu_block_pool.get_usage()
        unfreed_blocks = 0
        for count in self._finished_unfreed_blocks.values():
            unfreed_blocks += count
        if not self._gpu_kv_drain_puts:
            if (
                free_ratio <= self._put_drain_low_free_ratio
                and unfreed_blocks > 0
            ):
                self._gpu_kv_drain_puts = True
        elif (
            free_ratio >= self._put_drain_high_free_ratio
            or unfreed_blocks == 0
        ):
            self._gpu_kv_drain_puts = False
        return self._gpu_kv_drain_puts

    def update_connector_output(
        self, connector_output: "KVConnectorOutput"
    ) -> None:
        if connector_output.finished_recving:
            connector_output.finished_recving.difference_update(
                self._finished_before_free
            )
        if connector_output.finished_sending:
            self._finished_before_free.difference_update(
                connector_output.finished_sending
            )
            for req_id in connector_output.finished_sending:
                self._finished_unfreed_blocks.pop(req_id, None)
        if self.load_budget_mode != "off" and connector_output.finished_recving:
            for req_id in connector_output.finished_recving:
                p1_state = self._p1_states.get(req_id)
                if p1_state is not None:
                    p1_state.stage = "READY_FOR_FORWARD"

    def _finish_request(
        self,
        request: "Request",
        block_ids_per_group: tuple[list[int], ...],
    ) -> tuple[bool, Optional[dict[str, Any]]]:
        req_id = request.request_id
        self._req_states.pop(req_id, None)
        self._p1_states.pop(req_id, None)
        self._pending_decisions.pop(req_id, None)
        self._known_hit_tokens.pop(req_id, None)
        self._prefill_remaining.pop(req_id, None)
        self._step_prefill_admitted.pop(req_id, None)
        self._finished_before_free.add(req_id)
        self._finished_unfreed_blocks.pop(req_id, None)
        unique_blocks: set[int] = set()
        for group_ids in block_ids_per_group:
            for block_id in group_ids:
                if block_id > 0:
                    unique_blocks.add(block_id)
        if unique_blocks:
            self._finished_unfreed_blocks[req_id] = len(unique_blocks)
        return True, None

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, Optional[dict[str, Any]]]:
        # True = defer freeing to get_finished() (async load/save may still run).
        return self._finish_request(request, (block_ids,))

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, Optional[dict[str, Any]]]:
        return self._finish_request(request, block_ids)

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        num_scheduled_tokens = scheduler_output.num_scheduled_tokens
        for request in scheduler_output.scheduled_new_reqs:
            state = self._req_states[request.req_id]
            state.block_ids = self._current_block_ids(scheduler_output, request.req_id)
            self._add_request_to_save(
                request.req_id,
                request.num_computed_tokens,
                num_scheduled_tokens[request.req_id],
                self._boundary_offloads(scheduler_output, request.req_id),
            )

        cached_reqs = scheduler_output.scheduled_cached_reqs
        for index, req_id in enumerate(cached_reqs.req_ids):
            if req_id in cached_reqs.resumed_req_ids:
                raise RuntimeError("Resuming from preemption is not supported")

            state = self._req_states[req_id]
            state.block_ids = self._current_block_ids(scheduler_output, req_id)
            self._add_request_to_save(
                req_id,
                cached_reqs.num_computed_tokens[index],
                num_scheduled_tokens[req_id],
                self._boundary_offloads(scheduler_output, req_id),
            )

        reqs_to_promote: list[ReqId] = []
        if self.load_budget_mode != "off":
            for req_id in list(self._p1_states.keys()):
                p1_state = self._p1_states[req_id]
                if req_id in num_scheduled_tokens:
                    del self._p1_states[req_id]
                elif p1_state.stage == "SCHEDULED_THIS_STEP":
                    p1_state.stage = "READY_FOR_FORWARD"

            if self.load_budget_mode != "prefetch_only":
                promote_compute_tokens = 0
                promote_ext_tokens = 0
                promote_reqs = 0
                for p1_state in self._p1_states.values():
                    if p1_state.stage == "READY_FOR_FORWARD":
                        promote_compute_tokens += p1_state.uncached_tokens
                        promote_ext_tokens += p1_state.ext_tokens
                        promote_reqs += 1
                    elif p1_state.stage == "PROMOTING":
                        if (
                            self._async_scheduling
                            and p1_state.promoted_step == self._sched_step - 1
                        ):
                            continue
                        promote_compute_tokens += p1_state.uncached_tokens
                        promote_ext_tokens += p1_state.ext_tokens
                        promote_reqs += 1

                for req_id, p1_state in self._p1_states.items():
                    if p1_state.stage != "PREFETCHING":
                        continue
                    if not self._can_promote_p1(
                        promote_reqs,
                        promote_compute_tokens,
                        promote_ext_tokens,
                        p1_state,
                    ):
                        break
                    p1_state.stage = "PROMOTING"
                    p1_state.promoted_step = self._sched_step
                    reqs_to_promote.append(req_id)
                    promote_compute_tokens += p1_state.uncached_tokens
                    promote_ext_tokens += p1_state.ext_tokens
                    promote_reqs += 1
            self._sched_step += 1

            for req_id, uncached in self._step_prefill_admitted.items():
                if req_id in num_scheduled_tokens:
                    self._prefill_remaining[req_id] = uncached
            for req_id in list(self._prefill_remaining.keys()):
                scheduled = num_scheduled_tokens.get(req_id, 0)
                if scheduled <= 0:
                    continue
                remaining = self._prefill_remaining[req_id] - scheduled
                if remaining <= 0:
                    del self._prefill_remaining[req_id]
                else:
                    self._prefill_remaining[req_id] = remaining

            self._step_p0_load_tokens = 0
            self._step_p0_load_reqs = 0
            self._step_compute_tokens = 0
            self._step_prefill_admitted.clear()
            self._pending_decisions.clear()
            self._step_blocked = False

        # kvshrink loads asynchronously, but its start_load_kv only submits
        # host-side work; running it before the forward keeps the 0.23-style
        # placement (0.29 would otherwise defer it to post_forward).
        scheduler_output.has_sync_kv_loads = True
        drain_puts = self._update_gpu_kv_drain_puts()
        metadata = KVShrinkConnectorMetadata(
            reqs_to_load=self._reqs_to_load,
            reqs_to_save=self._reqs_to_save,
            # scheduler_output.num_scheduled_tokens is a dict keyed by req id.
            scheduled_req_ids=set(scheduler_output.num_scheduled_tokens.keys()),
            reqs_to_promote=reqs_to_promote,
            drain_puts=drain_puts,
        )
        self._reqs_to_load = RequestMetadata()
        self._reqs_to_save = RequestMetadata()
        return metadata

    ############################################################
    # Worker Side Methods
    ############################################################

    def _view_as_blocks(
        self, kv_caches: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """View each layer's KV cache as contiguous ``(num_blocks, page)`` rows
        per logical block, taken from the ``KVCacheConfig`` geometry."""
        num_blocks = self.kv_cache_config.num_blocks
        spec_by_layer: dict[str, Any] = {}
        for group in self.kv_cache_config.kv_cache_groups:
            specs = (
                group.kv_cache_spec.kv_cache_specs
                if isinstance(group.kv_cache_spec, UniformTypeKVCacheSpecs)
                else {}
            )
            for layer_name in group.layer_names:
                spec_by_layer[layer_name] = specs.get(
                    layer_name, group.kv_cache_spec
                )

        attn_dtype = next(
            (
                spec.dtype
                for spec in spec_by_layer.values()
                if isinstance(spec, AttentionSpec)
            ),
            None,
        )
        assert attn_dtype is not None

        views: dict[str, torch.Tensor] = {}
        for layer_name, cache in kv_caches.items():
            ref = group_kernel_blocks(cache, num_blocks)
            # vLLM hands mamba layers int8 views of the shared buffer (their
            # MambaSpec carries per-state dtypes, so the view is not cast), so
            # offset and stride are in int8 units: rescale them by bytes.
            itemsize = attn_dtype.itemsize
            offset = ref.storage_offset() * ref.element_size()
            stride = ref.stride(0) * ref.element_size()
            page = spec_by_layer[layer_name].page_size_bytes
            assert offset % itemsize == 0 and stride % itemsize == 0
            assert page % itemsize == 0 and page <= stride
            views[layer_name] = torch.tensor(
                [], dtype=attn_dtype, device=ref.device
            ).set_(
                ref.untyped_storage(),
                offset // itemsize,
                (num_blocks, page // itemsize),
                (stride // itemsize, 1),
            )
        return views

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        if not kv_caches:
            raise ValueError("kv_caches must not be empty")

        hookless_layers = _hookless_layer_names(self.vllm_config, kv_caches)
        self.num_hookless_layers = len(hookless_layers)
        logger.info(
            "KVShrinkConnector: %d of %d registered layers have no per-layer hook",
            self.num_hookless_layers,
            len(kv_caches),
        )

        # Skip draft (MTP) layers; put layers without a hook first so the
        # early start loads them before the forward.
        enabled_layers = {
            ln for group in self.groups.values() for ln in group.layer_names
        }
        kv_caches = {
            ln: kv_caches[ln]
            for ln in sorted(kv_caches, key=lambda ln: ln not in hookless_layers)
            if ln in enabled_layers and extract_layer_index(ln) < self.num_layers
        }

        # A transformer layer can own more than one cache module (e.g. MLA and
        # its indexer). Append an ordinal to keep the short KVStore keys unique.
        index_layers: dict[int, list[str]] = {}
        for ln in kv_caches:
            index_layers.setdefault(extract_layer_index(ln), []).append(ln)
        self._layer_key = {}
        for index, names in index_layers.items():
            if len(names) == 1:
                self._layer_key[names[0]] = str(index)
            else:
                for ordinal, ln in enumerate(sorted(names)):
                    self._layer_key[ln] = f"{index}.{ordinal}"

        # A per-layer hook moves only its own attention cache. Indexer and mamba
        # caches use the hookless path: load before the forward, save after it.
        self._hooked_layer_group = {
            ln: group_id
            for group_id, group in self.groups.items()
            for ln in group.layer_names
            if ln in kv_caches and ln not in hookless_layers
        }

        self._hookless_group_layers: dict[int, list[str]] = {}
        for group_id, group in self.groups.items():
            names = [
                ln
                for ln in group.layer_names
                if ln in kv_caches and ln in hookless_layers
            ]
            if names:
                self._hookless_group_layers[group_id] = names

        self._last_layer_name = next(reversed(kv_caches)) if kv_caches else None
        self._layer_names = list(kv_caches)
        num_mamba_layers = sum(
            len(group.layer_names)
            for group in self.groups.values()
            if group.is_mamba
        )
        logger.info(
            "KVShrinkConnector: %d of %d registered layers are mamba state",
            num_mamba_layers,
            len(kv_caches),
        )

        if not kv_caches:
            logger.info("No enabled KV cache layers; connector is a no-op")
            self.kvstore = None
            return

        kv_caches = self._view_as_blocks(kv_caches)
        first_kv_cache = next(iter(kv_caches.values()))
        self.kvstore = KVStore(
            model_name=os.path.basename(self.model_config.model),
            kv_caches={self._layer_key[ln]: t for ln, t in kv_caches.items()},
            rank=self.global_rank,
            tp_size=self.tp_size,
        )
        logger.info(
            "Registered %d KV cache layers (%d mamba) with shape %s",
            len(kv_caches),
            num_mamba_layers,
            list(first_kv_cache.shape),
        )

    def start_load_kv(
        self,
        forward_context: "ForwardContext",
        **kwargs: Any,
    ) -> None:
        metadata = self._get_connector_metadata()
        if not isinstance(metadata, KVShrinkConnectorMetadata):
            raise TypeError("Unexpected connector metadata")

        sync_reqs: list[tuple[ReqId, ReqMeta]] = []
        async_reqs: list[tuple[ReqId, ReqMeta]] = []
        for req_id, request in metadata.reqs_to_load.requests.items():
            for group_id, ids in enumerate(request.block_ids):
                if group_id in self.groups:
                    assert len(ids) == len(request.block_hashes), req_id
            if request.is_async:
                async_reqs.append((req_id, request))
            else:
                assert not self.has_mamba
                sync_reqs.append((req_id, request))

        self._current_get_tasks = None
        if sync_reqs:
            sync_tasks: dict[str, Any] = {}
            for group_id, group in self.groups.items():
                layer_keys: list[str] = []
                for layer_name in group.layer_names:
                    if layer_name in self._layer_key:
                        layer_keys.append(self._layer_key[layer_name])
                if not layer_keys:
                    continue
                group_block_ids: list[int] = []
                group_block_hashes: list[str] = []
                for _req_id, request in sync_reqs:
                    req_block_ids, req_block_hashes = request.for_group(group_id)
                    group_block_ids.extend(req_block_ids)
                    group_block_hashes.extend(req_block_hashes)
                if not group_block_ids:
                    continue
                sync_tasks.update(
                    self._store().get(
                        block_indices=group_block_ids,
                        block_hashs=group_block_hashes,
                        layer_names=layer_keys,
                        label=group.label,
                    )
                )
            if sync_tasks:
                self._current_get_tasks = sync_tasks
                if self._hookless_group_layers:
                    hookless_keys: list[str] = []
                    for layer_names in self._hookless_group_layers.values():
                        for layer_name in layer_names:
                            if layer_name in self._layer_key:
                                hookless_keys.append(self._layer_key[layer_name])
                    if hookless_keys:
                        success = self._store().get_wait(
                            get_results=self._current_get_tasks,
                            layer_names=hookless_keys,
                        )
                        if not success:
                            raise RuntimeError(
                                "Failed to load hookless KV cache layers"
                            )
                    if len(hookless_keys) >= len(self._layer_names):
                        self._current_get_tasks = None

        # Wait only on promoted requests scheduled in this forward; a no-forward batch waits on none.
        if forward_context.attn_metadata is not None:
            duplicates = (
                self._active_promoted_tasks.keys()
                & self._early_promoted_tasks.keys()
            )
            if duplicates:
                raise RuntimeError(
                    f"Duplicate promoted load tasks for requests {duplicates}"
                )
            scheduled: list[ReqId] = []
            for req_id in self._early_promoted_tasks:
                if req_id in metadata.scheduled_req_ids:
                    scheduled.append(req_id)
            raise_load_bundle_ids: list[int] = []
            for req_id in scheduled:
                self._active_promoted_tasks[req_id] = self._early_promoted_tasks.pop(
                    req_id
                )
                load_bundle_id = self._load_bundle_ids.pop(req_id, None)
                if load_bundle_id is not None:
                    raise_load_bundle_ids.append(load_bundle_id)
            if raise_load_bundle_ids:
                # Finish the remaining layers needed by the scheduled forward first.
                self._store().set_bundles_priority(raise_load_bundle_ids, LOAD_PRIORITY_P0)
                self._store().sort_priority_level(LOAD_PRIORITY_P0)

        # Submit asynchronous loads per request; they are polled across
        # scheduler steps in get_finished().
        if self.load_budget_mode == "off":
            for req_id, request in async_reqs:
                # First N layers at P1 overtake waiting remaining layers, which stay at P2 until raised.
                # Layers without a per-layer hook must be loaded before the
                # forward; they lead the order, so the count has to cover them.
                prefetch_layers = request.async_load_layers
                if prefetch_layers >= 0:
                    prefetch_layers += self.num_hookless_layers
                priorities: dict[str, int] = {}
                has_remaining_layers = False
                for layer_index, layer_name in enumerate(self._layer_names):
                    # -1 promotes only after every layer is loaded.
                    if prefetch_layers == -1 or layer_index < prefetch_layers:
                        priorities[self._layer_key[layer_name]] = LOAD_PRIORITY_P1
                    else:
                        priorities[self._layer_key[layer_name]] = LOAD_PRIORITY_P2
                        has_remaining_layers = True
                load_bundle_id = self._next_load_bundle_id
                self._next_load_bundle_id += 1
                tasks: dict[str, Any] = {}
                for group_id, group in self.groups.items():
                    layer_keys = []
                    for layer_name in group.layer_names:
                        if layer_name in self._layer_key:
                            layer_keys.append(self._layer_key[layer_name])
                    if not layer_keys:
                        continue
                    block_ids, block_hashes = request.for_group(group_id)
                    if not block_ids:
                        continue
                    tasks.update(
                        self._store().get(
                            block_indices=block_ids,
                            block_hashs=block_hashes,
                            layer_names=layer_keys,
                            description=req_id,
                            label=group.label,
                            priorities=priorities,
                            bundle_id=load_bundle_id,
                        )
                    )
                self._pending_load_tasks[req_id] = tasks
                self._pending_load_layers[req_id] = prefetch_layers
                if has_remaining_layers:
                    self._load_bundle_ids[req_id] = load_bundle_id
        else:
            ordered_group_ids: list[int] = []
            for group_id, group in self.groups.items():
                if group.is_mamba:
                    ordered_group_ids.append(group_id)
            for group_id, group in self.groups.items():
                if not group.is_mamba:
                    ordered_group_ids.append(group_id)

            for req_id, request in async_reqs:
                prefetch_layers = request.async_load_layers
                if prefetch_layers >= 0:
                    prefetch_layers += self.num_hookless_layers
                    if prefetch_layers >= len(self._layer_names):
                        prefetch_layers = -1
                priorities = {}
                has_remaining_layers = False
                for layer_index, layer_name in enumerate(self._layer_names):
                    if prefetch_layers == -1 or layer_index < prefetch_layers:
                        priorities[self._layer_key[layer_name]] = LOAD_PRIORITY_P1
                    else:
                        priorities[self._layer_key[layer_name]] = LOAD_PRIORITY_P2
                        has_remaining_layers = True
                load_bundle_id = 0
                if has_remaining_layers:
                    load_bundle_id = self._next_load_bundle_id
                    self._next_load_bundle_id += 1
                tasks = {}
                for group_id in ordered_group_ids:
                    group = self.groups[group_id]
                    layer_keys = []
                    for layer_name in group.layer_names:
                        if layer_name in self._layer_key:
                            layer_keys.append(self._layer_key[layer_name])
                    if not layer_keys:
                        continue
                    block_ids, block_hashes = request.for_group(group_id)
                    if not block_ids:
                        continue
                    tasks.update(
                        self._store().get(
                            block_indices=block_ids,
                            block_hashs=block_hashes,
                            layer_names=layer_keys,
                            description=req_id,
                            label=group.label,
                            priorities=priorities,
                            bundle_id=load_bundle_id,
                            xfer_priority=LOAD_PRIORITY_P1,
                        )
                    )
                self._pending_load_tasks[req_id] = tasks
                self._pending_load_layers[req_id] = prefetch_layers
                if has_remaining_layers:
                    self._load_bundle_ids[req_id] = load_bundle_id

            for req_id in metadata.reqs_to_promote:
                if (
                    req_id in self._pending_load_tasks
                    and req_id not in self._deferred_finished_req_ids
                ):
                    self._promote_requested.add(req_id)

        if self.kvstore is not None:
            self._update_worker_put_drain(metadata.drain_puts)

    def _update_worker_put_drain(self, gpu_drain_puts: bool) -> None:
        self._last_gpu_drain_puts = gpu_drain_puts
        store = self._store()
        free_ratio = store.staging_free_ratio()
        if free_ratio is None or self._put_drain_low_free_ratio == 0.0:
            self._staging_drain_puts = False
        else:
            if (
                free_ratio <= self._put_drain_low_free_ratio
                or self._staging_drain_puts
            ):
                store.reclaim_completed_puts()
                free_ratio = store.staging_free_ratio()
            has_puts = store.has_pending_puts()
            if not self._staging_drain_puts:
                if (
                    free_ratio is not None
                    and free_ratio <= self._put_drain_low_free_ratio
                    and has_puts
                ):
                    self._staging_drain_puts = True
            elif (
                free_ratio is None
                or free_ratio >= self._put_drain_high_free_ratio
                or not has_puts
            ):
                self._staging_drain_puts = False
        store.set_low_priority_drain(gpu_drain_puts or self._staging_drain_puts)

    def wait_for_layer_load(self, layer_name: str) -> None:
        if not self._current_get_tasks and not self._active_promoted_tasks:
            return
        # Draft (MTP) layers are not registered.
        if layer_name not in self._layer_key:
            return

        layer_keys = [self._layer_key[layer_name]]

        if self._current_get_tasks:
            success = self._store().get_wait(
                get_results=self._current_get_tasks,
                layer_names=layer_keys,
            )
            if not success:
                raise RuntimeError(
                    f"Failed to load KV cache for layer {layer_name}"
                )

        # Wait for the remaining layers of early-promoted async loads. Their
        # first N layers were already finalized in get_finished(); waiting on an
        # already-finalized layer is a no-op.
        for tasks in self._active_promoted_tasks.values():
            success = self._store().get_wait(
                get_results=tasks,
                layer_names=layer_keys,
            )
            if not success:
                raise RuntimeError(
                    f"Failed to load promoted KV cache for layer {layer_name}"
                )

        if layer_name == self._last_layer_name:
            self._current_get_tasks = None
            self._active_promoted_tasks = {}

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: "AttentionMetadata",
        **kwargs: Any,
    ) -> None:
        # Draft (MTP) and hookless layers are not saved by an attention bracket.
        if (
            self._connector_metadata is None
            or layer_name not in self._hooked_layer_group
        ):
            return

        metadata = self._get_connector_metadata()
        if not isinstance(metadata, KVShrinkConnectorMetadata):
            raise TypeError("Unexpected connector metadata")

        group_id = self._hooked_layer_group[layer_name]
        for req_id, request in metadata.reqs_to_save.requests.items():
            self._put_group(req_id, request, group_id, [layer_name])

    def wait_for_save(self) -> None:
        # Layers without a per-layer hook (mamba state, unclaimed caches) are
        # submitted after the forward; nothing waits here: request_finished()
        # keeps the blocks alive until every queued copy lands.
        if self._connector_metadata is None or not self._hookless_group_layers:
            return
        metadata = self._get_connector_metadata()
        if not isinstance(metadata, KVShrinkConnectorMetadata):
            raise TypeError("Unexpected connector metadata")

        for req_id, request in metadata.reqs_to_save.requests.items():
            for group_id, layer_names in self._hookless_group_layers.items():
                self._put_group(req_id, request, group_id, layer_names)

    def _put_group(
        self, req_id: ReqId, request: ReqMeta, group_id: int, layer_names: list[str]
    ) -> None:
        """Queue one group's caches of a request for writing."""
        block_ids, block_hashes = request.for_group(group_id)
        if not block_ids:
            return
        tasks = self._store().put(
            block_indices=block_ids,
            block_hashs=block_hashes,
            layer_names=[self._layer_key[ln] for ln in layer_names],
            label=self.groups[group_id].label,
        )
        self._current_put_tasks.setdefault(req_id, []).append(tasks)

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[Optional[set[str]], Optional[set[str]]]:
        self._deferred_finished_req_ids.update(finished_req_ids)
        self._promote_requested.difference_update(finished_req_ids)

        # Poll asynchronous load tasks submitted in start_load_kv().
        finished_recving: set[str] = set()
        for req_id in list(self._pending_load_tasks.keys()):
            if req_id in self._deferred_finished_req_ids:
                continue
            tasks = self._pending_load_tasks[req_id]
            if (
                self.load_budget_mode not in ("off", "prefetch_only")
                and req_id not in self._promote_requested
            ):
                continue
            prefetch_layers = self._pending_load_layers[req_id]
            if prefetch_layers == -1:
                if self._store().get_wait(get_results=tasks, wait=False):
                    del self._pending_load_tasks[req_id]
                    del self._pending_load_layers[req_id]
                    self._promote_requested.discard(req_id)
                    finished_recving.add(req_id)
            else:
                first_n_layers: list[str] = []
                for name in self._layer_names[:prefetch_layers]:
                    first_n_layers.append(self._layer_key[name])
                if self._store().get_wait(
                    get_results=tasks, layer_names=first_n_layers, wait=False
                ):
                    del self._pending_load_tasks[req_id]
                    del self._pending_load_layers[req_id]
                    self._promote_requested.discard(req_id)
                    self._early_promoted_tasks[req_id] = tasks
                    finished_recving.add(req_id)

        completed: set[str] = set()

        for req_id in self._deferred_finished_req_ids:
            load_tasks = (
                self._pending_load_tasks.get(req_id)
                or self._early_promoted_tasks.get(req_id)
                or self._active_promoted_tasks.get(req_id)
            )
            if load_tasks is not None:
                if not self._store().get_wait(
                    get_results=load_tasks, wait=False
                ):
                    continue
                self._pending_load_tasks.pop(req_id, None)
                self._pending_load_layers.pop(req_id, None)
                self._early_promoted_tasks.pop(req_id, None)
                self._active_promoted_tasks.pop(req_id, None)
                # Finished before entering a forward: its bundle is never raised.
                self._load_bundle_ids.pop(req_id, None)

            tasks = self._current_put_tasks.get(req_id)
            if tasks is None:
                completed.add(req_id)
                continue

            while tasks and self._store().put_wait(tasks[0], wait=False):
                tasks.pop(0)
            if not tasks:
                self._current_put_tasks.pop(req_id)
                completed.add(req_id)

        self._deferred_finished_req_ids.difference_update(completed)
        if self.kvstore is not None:
            self._update_worker_put_drain(self._last_gpu_drain_puts)
        return (completed or None), (finished_recving or None)

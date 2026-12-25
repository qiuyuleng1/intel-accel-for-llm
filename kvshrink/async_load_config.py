# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Configuration policy for KVShrink asynchronous KV loading."""

import logging
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AsyncLoadLayerConfig:
    """Select the number of leading KV layers required before prefill."""

    enabled: bool
    dynamic: bool = False
    fixed_layers: int = -1
    dynamic_rules: tuple[tuple[int, Optional[int], int], ...] = ()

    def select(self, concurrency: int) -> int:
        """Return the layer count selected for the request concurrency.

        A return value of zero selects synchronous loading for the request.
        """
        if not self.enabled:
            return 0
        if not self.dynamic:
            return self.fixed_layers
        for start, end, layers in self.dynamic_rules:
            if concurrency >= start and (end is None or concurrency <= end):
                return layers
        raise RuntimeError(f"No async load layer rule for concurrency {concurrency}")


def _parse_dynamic_layer_map(
    specification: str,
    num_layers: int,
) -> tuple[tuple[int, Optional[int], int], ...]:
    rules: list[tuple[int, Optional[int], int]] = []
    expected_start = 0
    entries = [entry.strip() for entry in specification.split(",")]

    if not entries or any(not entry for entry in entries):
        raise ValueError(
            "KVSHRINK_VLLM_KV_ASYNC_LOAD_LAYERS_DYNAMIC_MAP must not be empty"
        )

    for index, entry in enumerate(entries):
        parts = entry.split(":")
        if len(parts) != 2:
            raise ValueError(
                "KVSHRINK_VLLM_KV_ASYNC_LOAD_LAYERS_DYNAMIC_MAP entries must "
                f"use START-END:LAYERS, got {entry!r}"
            )
        concurrency_range, layers_text = (part.strip() for part in parts)
        try:
            layers = int(layers_text)
        except ValueError as error:
            raise ValueError(
                "KVSHRINK_VLLM_KV_ASYNC_LOAD_LAYERS_DYNAMIC_MAP layer values "
                f"must be integers, got {layers_text!r}"
            ) from error
        if not 0 <= layers < num_layers:
            raise ValueError(
                "KVSHRINK_VLLM_KV_ASYNC_LOAD_LAYERS_DYNAMIC_MAP layer values "
                f"must be in [0, {num_layers}), got {layers}"
            )

        range_parts = concurrency_range.split("-")
        if len(range_parts) != 2:
            raise ValueError(
                "KVSHRINK_VLLM_KV_ASYNC_LOAD_LAYERS_DYNAMIC_MAP ranges must "
                f"use START-END:LAYERS, got {entry!r}"
            )
        start_text, end_text = (part.strip() for part in range_parts)
        try:
            start = int(start_text)
            end = int(end_text) if end_text else None
        except ValueError as error:
            raise ValueError(
                "KVSHRINK_VLLM_KV_ASYNC_LOAD_LAYERS_DYNAMIC_MAP concurrency "
                f"range bounds must be non-negative integers, got "
                f"{concurrency_range!r}"
            ) from error
        if start < 0 or (end is not None and end < 0):
            raise ValueError(
                "KVSHRINK_VLLM_KV_ASYNC_LOAD_LAYERS_DYNAMIC_MAP concurrency "
                "range bounds must be non-negative"
            )
        if start != expected_start:
            raise ValueError(
                "KVSHRINK_VLLM_KV_ASYNC_LOAD_LAYERS_DYNAMIC_MAP ranges must "
                f"start at 0 and be contiguous; expected start "
                f"{expected_start}, got {start}"
            )
        if end is None:
            if index != len(entries) - 1:
                raise ValueError(
                    "KVSHRINK_VLLM_KV_ASYNC_LOAD_LAYERS_DYNAMIC_MAP open "
                    "range must be the final entry"
                )
        elif end < start:
            raise ValueError(
                "KVSHRINK_VLLM_KV_ASYNC_LOAD_LAYERS_DYNAMIC_MAP range end "
                f"must be at least its start, got {concurrency_range!r}"
            )
        else:
            expected_start = end + 1
        rules.append((start, end, layers))

    if rules[-1][1] is not None:
        raise ValueError(
            "KVSHRINK_VLLM_KV_ASYNC_LOAD_LAYERS_DYNAMIC_MAP must end with an "
            "open range such as '7-:8'"
        )
    return tuple(rules)


def build_async_load_layer_config(
    async_enabled: int,
    fixed_layers: int,
    dynamic_enabled: int,
    dynamic_map: str,
    num_layers: int,
    dynamic_map_configured: bool = True,
) -> AsyncLoadLayerConfig:
    """Validate async-load layer settings and build the selection policy."""
    if async_enabled not in (0, 1):
        raise ValueError(
            "KVSHRINK_VLLM_KV_ASYNC_LOAD_ENABLED must be 0 or 1, got "
            f"{async_enabled}"
        )
    if dynamic_enabled not in (0, 1):
        raise ValueError(
            "KVSHRINK_VLLM_KV_ASYNC_LOAD_LAYERS_DYNAMIC must be 0 or 1, got "
            f"{dynamic_enabled}"
        )

    if not async_enabled:
        logger.warning(
            "Ignoring async load layer configuration because "
            "KVSHRINK_VLLM_KV_ASYNC_LOAD_ENABLED=0 disables async "
            "loading"
        )
        return AsyncLoadLayerConfig(enabled=False)

    if dynamic_enabled:
        if fixed_layers != -1:
            logger.warning(
                "Ignoring KVSHRINK_VLLM_KV_ASYNC_LOAD_LAYERS=%d because "
                "dynamic async load layers are enabled",
                fixed_layers,
            )
        rules = _parse_dynamic_layer_map(
            dynamic_map,
            num_layers,
        )
        return AsyncLoadLayerConfig(
            enabled=True,
            dynamic=True,
            dynamic_rules=rules,
        )

    if dynamic_map_configured:
        logger.warning(
            "Ignoring KVSHRINK_VLLM_KV_ASYNC_LOAD_LAYERS_DYNAMIC_MAP=%s "
            "because dynamic async load layers are disabled",
            dynamic_map,
        )
    if fixed_layers != -1 and not 1 <= fixed_layers < num_layers:
        raise ValueError(
            "KVSHRINK_VLLM_KV_ASYNC_LOAD_LAYERS must be -1 or in "
            f"[1, {num_layers}), got {fixed_layers}"
        )
    return AsyncLoadLayerConfig(
        enabled=True,
        fixed_layers=fixed_layers,
    )


def load_async_load_layer_config_from_env(
    num_layers: int,
    environ: Mapping[str, str] | None = None,
) -> AsyncLoadLayerConfig:
    """Load async KV settings exported by ``setvars.sh``.

    No defaults are supplied here. This keeps ``setvars.sh`` as the single
    source of runtime defaults and makes missing configuration explicit.
    """
    source = os.environ if environ is None else environ

    def required(name: str) -> str:
        try:
            value = source[name]
        except KeyError as error:
            raise ValueError(
                f"{name} must be set; source setvars.sh before starting vLLM"
            ) from error
        if not value:
            raise ValueError(f"{name} must not be empty")
        return value

    def required_int(name: str) -> int:
        value = required(name)
        try:
            return int(value)
        except ValueError as error:
            raise ValueError(f"{name} must be an integer, got {value!r}") from error

    return build_async_load_layer_config(
        async_enabled=required_int(
            "KVSHRINK_VLLM_KV_ASYNC_LOAD_ENABLED"
        ),
        fixed_layers=required_int("KVSHRINK_VLLM_KV_ASYNC_LOAD_LAYERS"),
        dynamic_enabled=required_int(
            "KVSHRINK_VLLM_KV_ASYNC_LOAD_LAYERS_DYNAMIC"
        ),
        dynamic_map=required(
            "KVSHRINK_VLLM_KV_ASYNC_LOAD_LAYERS_DYNAMIC_MAP"
        ),
        num_layers=num_layers,
        dynamic_map_configured=True,
    )


@dataclass(frozen=True)
class LoadBudgetConfig:
    mode: str
    load_token_budget: int
    prefetch_budget_ratio: float
    sync_load_max_reqs: int
    async_load_max_reqs: int
    early_start_layers: int = -1
    prefetch_token_budget: int = 0
    put_drain_low_free_ratio: float = 0.20


def build_load_budget_config(
    load_token_budget: int,
    prefetch_budget_ratio: float,
    load_token_budget_promote_cap: int = 0,
    sync_load_max_reqs: int = 0,
    async_load_max_reqs: int = 0,
    early_start_layers: int = -1,
    num_layers: Optional[int] = None,
    prefetch_token_budget: int = 0,
    put_drain_low_free_ratio: float = 0.20,
) -> LoadBudgetConfig:
    if load_token_budget < 0:
        raise ValueError(
            "KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET must be >= 0, got "
            f"{load_token_budget}"
        )
    if prefetch_token_budget < 0:
        raise ValueError(
            "KVSHRINK_VLLM_KV_PREFETCH_TOKEN_BUDGET must be >= 0, got "
            f"{prefetch_token_budget}"
        )
    if not math.isfinite(prefetch_budget_ratio) or prefetch_budget_ratio < 0.0:
        raise ValueError(
            "KVSHRINK_VLLM_KV_PREFETCH_BUDGET_RATIO must be a finite "
            f"number >= 0, got {prefetch_budget_ratio}"
        )
    if (
        not math.isfinite(put_drain_low_free_ratio)
        or put_drain_low_free_ratio < 0.0
        or put_drain_low_free_ratio >= 1.0
    ):
        raise ValueError(
            "KVSHRINK_VLLM_KV_PUT_DRAIN_LOW_FREE_RATIO must be in [0, 1), got "
            f"{put_drain_low_free_ratio}"
        )
    if load_token_budget_promote_cap not in (0, 1):
        raise ValueError(
            "KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET_PROMOTE_CAP must be 0 or 1, "
            f"got {load_token_budget_promote_cap}"
        )
    if sync_load_max_reqs < 0:
        raise ValueError(
            "KVSHRINK_VLLM_KV_SYNC_LOAD_MAX_REQS must be >= 0, got "
            f"{sync_load_max_reqs}"
        )
    if async_load_max_reqs < 0:
        raise ValueError(
            "KVSHRINK_VLLM_KV_ASYNC_LOAD_MAX_REQS must be >= 0, got "
            f"{async_load_max_reqs}"
        )
    if early_start_layers != -1:
        if early_start_layers < 1:
            raise ValueError(
                "KVSHRINK_VLLM_KV_EARLY_START_LAYERS must be -1 or >= 1, got "
                f"{early_start_layers}"
            )
        if num_layers is not None and early_start_layers >= num_layers:
            raise ValueError(
                "KVSHRINK_VLLM_KV_EARLY_START_LAYERS must be -1 or in "
                f"[1, {num_layers}), got {early_start_layers}"
            )
    token_mode_enabled = load_token_budget > 0
    req_mode_enabled = sync_load_max_reqs > 0 or async_load_max_reqs > 0
    prefetch_only_enabled = prefetch_token_budget > 0
    enabled_modes = (
        int(token_mode_enabled)
        + int(req_mode_enabled)
        + int(prefetch_only_enabled)
    )
    if enabled_modes > 1:
        raise ValueError(
            "Cannot combine KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET, "
            "KVSHRINK_VLLM_KV_PREFETCH_TOKEN_BUDGET, and "
            "KVSHRINK_VLLM_KV_SYNC_LOAD_MAX_REQS / "
            "KVSHRINK_VLLM_KV_ASYNC_LOAD_MAX_REQS"
        )
    if load_token_budget_promote_cap == 1 and not token_mode_enabled:
        raise ValueError(
            "KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET_PROMOTE_CAP=1 requires "
            "KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET > 0"
        )
    if async_load_max_reqs > 0 and sync_load_max_reqs == 0:
        raise ValueError(
            "KVSHRINK_VLLM_KV_ASYNC_LOAD_MAX_REQS > 0 requires "
            "KVSHRINK_VLLM_KV_SYNC_LOAD_MAX_REQS > 0"
        )
    if early_start_layers != -1 and enabled_modes == 0:
        raise ValueError(
            "KVSHRINK_VLLM_KV_EARLY_START_LAYERS requires "
            "KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET > 0, "
            "KVSHRINK_VLLM_KV_PREFETCH_TOKEN_BUDGET > 0, or "
            "KVSHRINK_VLLM_KV_SYNC_LOAD_MAX_REQS > 0"
        )
    if early_start_layers != -1 and token_mode_enabled and prefetch_budget_ratio == 0.0:
        raise ValueError(
            "KVSHRINK_VLLM_KV_EARLY_START_LAYERS requires "
            "KVSHRINK_VLLM_KV_PREFETCH_BUDGET_RATIO > 0"
        )
    if early_start_layers != -1 and req_mode_enabled and async_load_max_reqs == 0:
        raise ValueError(
            "KVSHRINK_VLLM_KV_EARLY_START_LAYERS requires "
            "KVSHRINK_VLLM_KV_ASYNC_LOAD_MAX_REQS > 0"
        )

    if token_mode_enabled:
        mode = (
            "token_budget_capped"
            if load_token_budget_promote_cap == 1
            else "token_budget"
        )
        logger.warning(
            "Ignoring KVSHRINK_VLLM_KV_ASYNC_LOAD_* because "
            "KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET=%d enables %s mode",
            load_token_budget,
            mode,
        )
    elif prefetch_only_enabled:
        mode = "prefetch_only"
        logger.warning(
            "Ignoring KVSHRINK_VLLM_KV_ASYNC_LOAD_* because "
            "KVSHRINK_VLLM_KV_PREFETCH_TOKEN_BUDGET=%d enables %s mode",
            prefetch_token_budget,
            mode,
        )
    elif req_mode_enabled:
        mode = "req_concurrency"
        logger.warning(
            "Ignoring KVSHRINK_VLLM_KV_ASYNC_LOAD_* because "
            "KVSHRINK_VLLM_KV_SYNC_LOAD_MAX_REQS=%d, "
            "KVSHRINK_VLLM_KV_ASYNC_LOAD_MAX_REQS=%d enables %s mode",
            sync_load_max_reqs,
            async_load_max_reqs,
            mode,
        )
    else:
        mode = "off"

    return LoadBudgetConfig(
        mode=mode,
        load_token_budget=load_token_budget,
        prefetch_budget_ratio=prefetch_budget_ratio,
        sync_load_max_reqs=sync_load_max_reqs,
        async_load_max_reqs=async_load_max_reqs,
        early_start_layers=early_start_layers,
        prefetch_token_budget=prefetch_token_budget,
        put_drain_low_free_ratio=put_drain_low_free_ratio,
    )


def load_load_budget_config_from_env(
    environ: Mapping[str, str] | None = None,
    num_layers: Optional[int] = None,
) -> LoadBudgetConfig:
    source = os.environ if environ is None else environ

    def required(name: str) -> str:
        try:
            value = source[name]
        except KeyError as error:
            raise ValueError(
                f"{name} must be set; source setvars.sh before starting vLLM"
            ) from error
        if not value:
            raise ValueError(f"{name} must not be empty")
        return value

    def required_int(name: str) -> int:
        value = required(name)
        try:
            return int(value)
        except ValueError as error:
            raise ValueError(f"{name} must be an integer, got {value!r}") from error

    def required_float(name: str) -> float:
        value = required(name)
        try:
            return float(value)
        except ValueError as error:
            raise ValueError(f"{name} must be a float, got {value!r}") from error

    early_start_text = source.get("KVSHRINK_VLLM_KV_EARLY_START_LAYERS", "-1")
    if not early_start_text:
        raise ValueError("KVSHRINK_VLLM_KV_EARLY_START_LAYERS must not be empty")
    try:
        early_start_layers = int(early_start_text)
    except ValueError as error:
        raise ValueError(
            "KVSHRINK_VLLM_KV_EARLY_START_LAYERS must be an integer, got "
            f"{early_start_text!r}"
        ) from error

    prefetch_budget_text = source.get("KVSHRINK_VLLM_KV_PREFETCH_TOKEN_BUDGET", "0")
    if not prefetch_budget_text:
        raise ValueError("KVSHRINK_VLLM_KV_PREFETCH_TOKEN_BUDGET must not be empty")
    try:
        prefetch_token_budget = int(prefetch_budget_text)
    except ValueError as error:
        raise ValueError(
            "KVSHRINK_VLLM_KV_PREFETCH_TOKEN_BUDGET must be an integer, got "
            f"{prefetch_budget_text!r}"
        ) from error

    put_drain_ratio_text = source.get(
        "KVSHRINK_VLLM_KV_PUT_DRAIN_LOW_FREE_RATIO", "0.20"
    )
    if not put_drain_ratio_text:
        raise ValueError(
            "KVSHRINK_VLLM_KV_PUT_DRAIN_LOW_FREE_RATIO must not be empty"
        )
    try:
        put_drain_low_free_ratio = float(put_drain_ratio_text)
    except ValueError as error:
        raise ValueError(
            "KVSHRINK_VLLM_KV_PUT_DRAIN_LOW_FREE_RATIO must be a float, got "
            f"{put_drain_ratio_text!r}"
        ) from error

    return build_load_budget_config(
        load_token_budget=required_int("KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET"),
        prefetch_budget_ratio=required_float(
            "KVSHRINK_VLLM_KV_PREFETCH_BUDGET_RATIO"
        ),
        load_token_budget_promote_cap=required_int(
            "KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET_PROMOTE_CAP"
        ),
        sync_load_max_reqs=required_int(
            "KVSHRINK_VLLM_KV_SYNC_LOAD_MAX_REQS"
        ),
        async_load_max_reqs=required_int(
            "KVSHRINK_VLLM_KV_ASYNC_LOAD_MAX_REQS"
        ),
        early_start_layers=early_start_layers,
        num_layers=num_layers,
        prefetch_token_budget=prefetch_token_budget,
        put_drain_low_free_ratio=put_drain_low_free_ratio,
    )

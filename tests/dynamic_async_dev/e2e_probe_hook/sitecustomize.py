import importlib.abc
import importlib.util
import os
import sys


def _install_probe(module) -> None:
    connector_cls = module.KVShrinkConnector
    if "_e2e_drain_probe_installed" in connector_cls.__dict__:
        return
    connector_cls._e2e_drain_probe_installed = True

    orig_bind = connector_cls.bind_gpu_block_pool
    orig_finish = connector_cls._finish_request
    orig_gpu_drain = connector_cls._update_gpu_kv_drain_puts
    orig_worker_drain = connector_cls._update_worker_put_drain

    def wrapped_bind(self, gpu_block_pool):
        orig_bind(self, gpu_block_pool)
        print(
            f"[E2E_DRAIN_PROBE] pid={os.getpid()} bind_gpu_block_pool "
            f"num_gpu_blocks={gpu_block_pool.num_gpu_blocks} "
            f"usage={gpu_block_pool.get_usage():.4f}",
            file=sys.stderr,
            flush=True,
        )

    def wrapped_finish(self, request, block_ids_per_group):
        result = orig_finish(self, request, block_ids_per_group)
        if "_probe_finish_logs" not in self.__dict__:
            self._probe_finish_logs = 0
        if self._probe_finish_logs < 6:
            self._probe_finish_logs += 1
            tracked = self._finished_unfreed_blocks.get(request.request_id, 0)
            print(
                f"[E2E_DRAIN_PROBE] pid={os.getpid()} finish_request "
                f"req_id={request.request_id} groups={len(block_ids_per_group)} "
                f"unique_blocks={tracked}",
                file=sys.stderr,
                flush=True,
            )
        return result

    def wrapped_gpu_drain(self):
        prev = self._gpu_kv_drain_puts
        result = orig_gpu_drain(self)
        free_ratio = -1.0
        if self._gpu_block_pool is not None:
            free_ratio = 1.0 - self._gpu_block_pool.get_usage()
        unfreed = 0
        for count in self._finished_unfreed_blocks.values():
            unfreed += count
        if "_probe_min_gpu_free" not in self.__dict__:
            self._probe_min_gpu_free = 2.0
        if result != prev:
            print(
                f"[E2E_DRAIN_PROBE] pid={os.getpid()} gpu_drain_transition "
                f"{prev}->{result} free_ratio={free_ratio:.4f} "
                f"unfreed_blocks={unfreed}",
                file=sys.stderr,
                flush=True,
            )
        if free_ratio >= 0.0 and free_ratio < self._probe_min_gpu_free - 0.05:
            self._probe_min_gpu_free = free_ratio
            print(
                f"[E2E_DRAIN_PROBE] pid={os.getpid()} gpu_free_min "
                f"free_ratio={free_ratio:.4f} unfreed_blocks={unfreed} "
                f"drain={result}",
                file=sys.stderr,
                flush=True,
            )
        return result

    def wrapped_worker_drain(self, gpu_drain_puts):
        prev_staging = self._staging_drain_puts
        if "_probe_effective_drain" not in self.__dict__:
            self._probe_effective_drain = False
            self._probe_min_staging_free = 2.0
        prev_effective = self._probe_effective_drain
        orig_worker_drain(self, gpu_drain_puts)
        effective = gpu_drain_puts or self._staging_drain_puts
        self._probe_effective_drain = effective
        store = self._store()
        staging_ratio = store.staging_free_ratio()
        has_puts = store.has_pending_puts()
        if self._staging_drain_puts != prev_staging or effective != prev_effective:
            ratio_text = "None" if staging_ratio is None else f"{staging_ratio:.4f}"
            print(
                f"[E2E_DRAIN_PROBE] pid={os.getpid()} worker_drain_transition "
                f"gpu={gpu_drain_puts} staging={prev_staging}->{self._staging_drain_puts} "
                f"effective={prev_effective}->{effective} "
                f"staging_free_ratio={ratio_text} has_puts={has_puts}",
                file=sys.stderr,
                flush=True,
            )
        if (
            staging_ratio is not None
            and staging_ratio < self._probe_min_staging_free - 0.05
        ):
            self._probe_min_staging_free = staging_ratio
            print(
                f"[E2E_DRAIN_PROBE] pid={os.getpid()} worker_staging_min "
                f"free_ratio={staging_ratio:.4f} has_puts={has_puts} "
                f"gpu={gpu_drain_puts} staging={self._staging_drain_puts}",
                file=sys.stderr,
                flush=True,
            )

    connector_cls.bind_gpu_block_pool = wrapped_bind
    connector_cls._finish_request = wrapped_finish
    connector_cls._update_gpu_kv_drain_puts = wrapped_gpu_drain
    connector_cls._update_worker_put_drain = wrapped_worker_drain


class _ProbeLoaderWrapper(importlib.abc.Loader):
    def __init__(self, inner) -> None:
        self._inner = inner

    def create_module(self, spec):
        return self._inner.create_module(spec)

    def exec_module(self, module):
        self._inner.exec_module(module)
        _install_probe(module)


class _ConnectorProbeFinder(importlib.abc.MetaPathFinder):
    def __init__(self) -> None:
        self._active = False

    def find_spec(self, fullname, path, target=None):
        if fullname != "kvshrink.kvshrink_connector" or self._active:
            return None
        self._active = True
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            self._active = False
        if spec is None or spec.loader is None:
            return spec
        spec.loader = _ProbeLoaderWrapper(spec.loader)
        return spec


if os.environ.get("IAXL_E2E_DRAIN_PROBE") == "1":
    sys.meta_path.insert(0, _ConnectorProbeFinder())

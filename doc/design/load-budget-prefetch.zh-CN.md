# KVShrink 基于加载预算与有界后台预取的异步加载优化设计

> 状态：设计讨论稿（第1轮Review的6条修订已写入，正文中用"【Review修订】"标出；第1轮Review的其余意见尚未写入；写回过程中新发现的2个问题也已写入，用"【Review修订】新发现"标出，其中放行时机问题写了选项A和选项B，推荐选项A，做完旁证实验再定，见第7节问题#7）
> 目标仓库：`intel-accel-for-llm`（当前开发分支 `dynamic-async-optimization-dev`）
> 目标 vLLM 基线：vLLM V1 `v0.29.0`（零修改 vLLM 源码）

---

## 1. 背景与问题定义

### 1.1 现有机制及痛点

KVShrink（`kvshrink/kvshrink_connector.py`）当前通过以下四个环境变量控制同步/异步 KV 加载（定义在 `setvars.sh` 与 `kvshrink/async_load_config.py`）：

- `KVSHRINK_VLLM_KV_ASYNC_LOAD_ENABLED`（默认 `1`）
- `KVSHRINK_VLLM_KV_ASYNC_LOAD_LAYERS`（默认 `-1`）
- `KVSHRINK_VLLM_KV_ASYNC_LOAD_LAYERS_DYNAMIC`（默认 `1`）
- `KVSHRINK_VLLM_KV_ASYNC_LOAD_LAYERS_DYNAMIC_MAP`（默认 `0-3:0,4-6:8,7-:16`）

现有方案试图解决的问题是：**vLLM V1 的 `Scheduler.schedule()` 在计算每步 `token_budget`（默认等于 `max_num_batched_tokens`）时，只扣减未命中需要重新计算的 `num_new_tokens`，不扣减外部命中的 `num_external_computed_tokens`**（`vllm/v1/core/sched/scheduler.py`）。因此在高并发、高命中率下，纯同步加载会把大量命中请求塞进同一个调度步形成大 batch，每层 `wait_for_layer_load()` 必须等待整批所有请求加载完毕才能继续前向，GPU 计算无法盖住 KV 加载，产生严重车队效应（convoy effect），拖垮 TTFT。

但现有"按并发数查前 N 层"的动态异步方案在工程实践中暴露出五个结构性问题：

1. **调参不直观，方向难以判断**：参数 `async_load_layers`（前 $N$ 层）同时耦合了"单次唤醒批大小"、"前 $N$ 层串行等待代价"与"剩余层追赶窗口"三个互相冲突的效果。$N$ 太小会导致上一个慢步结束前有大批请求同时跨过前 $N$ 层门槛、在同一步一起被唤醒（车队回潮）；$N$ 太大则丢掉前 $N$ 层的逐层计算-加载重叠（在命中率 80% 的 6000D TP=8 实测中，默认 `7-:16` 使并发 32/48 的平均 TTFT 反而比纯同步不限流慢 22.4%–22.5%）。最佳 $N$ 强依赖模型层数、上下文长度、命中率、QAT/IAA/DSA 速率与上一步耗时，无法通用。
2. **并发度指标失真**：`KVShrinkConnector.get_num_new_matched_tokens()` 当前用 `len(self._req_states)` 查询 `DYNAMIC_MAP`，但 `_req_states` 包含所有未结束请求（包括早已进入稳态 decode、不再加载 KV 的请求）。当系统已有 10 条请求在 decode、新到 1 条请求时，明明加载通道完全空闲，新请求仍被强制送进 `7-:16` 异步路径。
3. **异步准入无上限，导致显存与 `ScratchPool` 压力爆炸**：在 `vllm-0.29.0` 的 `Scheduler.schedule()` 中，返回 `load_kv_async=True` 的请求当步 `num_new_tokens=0`、不消耗 `token_budget`。高并发下等待队列里几十条请求会在同一步全部转入 `WAITING_FOR_REMOTE_KVS`，提前锁定大量 GPU KV 块；同时 worker 侧 `KVFlow.get()` 在提交时立即为每条请求的全部层分配主机端 pinned 中转池 `ScratchPool` 块（`iaxl/kvflow/flow.py`），可能耗尽默认的 8 GB `ScratchPool`，触发 `KVFlow._allocate()` 在 worker 主线程自旋轮询、推迟当步前向启动。**【Review修订】**这一条目前只有源码推断，没有实测：6000D TP=8先导实验从一开始就把`IAXL_SCRATCH_POOL_SIZE_GB`设成56 GB/rank，默认8 GB下没有跑过；56 GB下`scratch_wait_count`全部为0。
4. **`OMP-Main` 与 `H2D` 队列优先级脱节**：`iaxl/csrc/include/task_queue.h` 为 `omp_queue`（`OMP-Main`）实现了 `P0`–`P3` 四档优先级及 `set_bundles_priority()`/`sort_priority_level()`；但 `iaxl/csrc/torch_ext/xfer.cpp` 向 `h2d_queue`（`H2D`）提交的 `xfer_chunks_batch()` 与 `xfer_finish()` 未透传优先级，全部走默认 `P0` FIFO，后台预加载拷贝仍可能排在紧急前向拷贝前面。
5. **需要维护 4 档优先级且 `P1`/`P2` 语义强绑定旧方案**：`P1`（异步前 $N$ 层）与 `P2`（异步剩余层）只在"按层数切分提前唤醒"的旧设计下才有意义，增加了理解与调度复杂度。

### 1.2 先导实验证据（为什么要转向"加载预算 + 有界后台预取"）

在修改 vLLM `Scheduler.schedule()` 的控制变量原型实验（`Qwen3-32B`、`IAXL_KV_COMPRESSION=0`、`IAXL_DSA_GD_ENABLE=1`、输出 128 token）中，我们分别在 NVIDIA L20 TP=4（输入 16k/32k）与 NVIDIA RTX 6000D TP=8（输入 32k、并发 1/8/16/32/48、命中率 80%/95%/100%）验证了限制单步加载量的效果。

**6000D TP=8、输入 32000 关键实测结果（`mean TTFT / P50 TTFT`，单位 ms；括号内为均值相对 `sync_unlimited` 变化）**：

| 配置 | 命中率 | 并发 8（24 req） | 并发 16（32 req） | 并发 32（64 req） | 并发 48（96 req） | 并发 48 输出吞吐 (tok/s) | 并发 48 平均 TPOT (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `sync_unlimited`（纯同步无限制） | 80% | 5632.1 / 6216.1 (+0.0%) | 9102.2 / 8824.7 (+0.0%) | 13589.5 / 6894.7 (+0.0%) | 19335.8 / 7186.2 (+0.0%) | 84.55 (+0.0%) | 417.34 (+0.0%) |
| `dynamic_async_default`（现有默认） | 80% | 5648.1 / 5629.8 (+0.3%) | 9773.8 / 10385.5 (+7.4%) | 16640.4 / 14254.0 (+22.5%) | 23667.1 / 17974.2 (+22.4%) | 84.06 (-0.6%) | 386.10 (-7.5%) |
| `sync_max_prefill_1`（每步限 1 req） | 80% | **4450.1** / 4604.6 (-21.0%) | **6517.4** / 4630.3 (-28.4%) | **12001.8** / 5624.4 (-11.7%) | **17543.0** / 5852.0 (-9.3%) | 84.28 (-0.3%) | 432.66 (+3.7%) |
| `sync_load_budget_64k`（纯同步限 64k） | 80% | 5459.2 / 6204.7 (-3.1%) | 8926.8 / 8341.8 (-1.9%) | 14153.2 / 8650.8 (+4.1%) | 20373.5 / 9207.4 (+5.4%) | 84.06 (-0.6%) | 412.50 (-1.2%) |
| `sync_unlimited` | 95% | 1953.2 / 1950.6 (+0.0%) | 3314.2 / 3394.2 (+0.0%) | 5769.2 / 5951.4 (+0.0%) | 7737.1 / 7533.2 (+0.0%) | 232.68 (+0.0%) | 146.21 (+0.0%) |
| `dynamic_async_default` | 95% | 1702.3 / 1770.6 (-12.8%) | 3316.1 / 3897.5 (+0.1%) | 5754.4 / 5881.6 (-0.3%) | 7898.8 / 7202.6 (+2.1%) | 234.24 (+0.7%) | 143.12 (-2.1%) |
| `sync_max_prefill_1` | 95% | **1474.7** / 1542.2 (-24.5%) | **2073.3** / 1402.2 (-37.4%) | **3771.3** / 1672.7 (-34.6%) | **5569.8** / 1870.9 (-28.0%) | 221.34 (-4.9%) | 171.42 (+17.2%) |
| `sync_load_budget_64k` | 95% | 1576.7 / 1678.4 (-19.3%) | 2570.7 / 2648.6 (-22.4%) | 3963.6 / 2693.9 (-31.3%) | 5617.6 / 3109.4 (-27.4%) | **238.33** (+2.4%) | 157.04 (+7.4%) |
| `sync_unlimited` | 100% | 720.6 / 700.0 (+0.0%) | 1107.1 / 1061.8 (+0.0%) | 1992.7 / 1677.8 (+0.0%) | 3403.7 / 2980.6 (+0.0%) | 409.14 (+0.0%) | 90.67 (+0.0%) |
| `dynamic_async_default` | 100% | **524.6** / 459.8 (-27.2%) | **825.6** / 483.7 (-25.4%) | 1531.7 / 867.9 (-23.1%) | 2253.8 / 1277.4 (-33.8%) | 411.19 (+0.5%) | 95.75 (+5.6%) |
| `sync_max_prefill_1` | 100% | 554.5 / 510.9 (-23.0%) | 871.2 / 617.9 (-21.3%) | **1483.0** / 653.8 (-25.6%) | 2292.1 / 908.2 (-32.7%) | 379.07 (-7.3%) | 106.28 (+17.2%) |
| `sync_load_budget_64k` | 100% | 596.1 / 613.4 (-17.3%) | 1002.4 / 910.6 (-9.5%) | 2300.8 / 2264.9 (+15.5%) | **2045.7** / 972.7 (-39.9%) | **438.63** (+7.2%) | 92.49 (+2.0%) |

实测结果清晰揭示了三点结论：

1. **按加载预算拆小批是降 TTFT 的核心抓手**：仅靠纯同步限流 `sync_load_budget_64k`，在命中 95% 全并发和命中 100% 并发 48 下就能拿到 -19.3% 到 -39.9% 的 TTFT 改善且输出吞吐反增 +2.4% 到 +7.2%，远胜硬拆 1 条（`sync_max_prefill_1` 在并发 48 因反复读权重和打断 decode 导致 TPOT +17.2%、吞吐 -4.9% 到 -7.3%）。
2. **纯同步浪费了 decode 间隙和计算尾段**：在命中 100% 并发 8/16 下，纯同步全部输给 `dynamic_async_default`（596ms vs 525ms，1002ms vs 826ms），因为预算外的请求在 decode 步期间未做任何后台预取，DSA/QAT 通道闲置。**【Review修订】新发现**：这条归因没有实测支持；更可能的原因是`dynamic_async_default`让每条请求加载完前16层就单独放行，见第7节问题#7。
3. **固定 64k 预算不可移植**：64k 碰巧贴合 6000D TP=8 非压缩场景；换到 L20 TP=4（单 rank 每 token KV 字节数翻倍、默认 `max_num_batched_tokens=2048`）或开启 QAT 压缩后，最优预算会按 `compute / load` 速率比显著偏移。

---

## 2. 设计目标与非目标

### 设计目标

1. **零修改 vLLM 源码**：全部调度限流、预算记账、预取与提权逻辑闭环在 `KVShrinkConnector` 和 IAXL 内部完成，只使用 vLLM V1 公开的 `KVConnectorBase_V1` 接口。
2. **废除难调的层数映射表**：不再依赖按总请求数查表决定前 $N$ 层的 `DYNAMIC_MAP`；改用具有清晰物理含义的 `load_token_budget`（单步前向允许的剩余加载 token 预算）和 `prefetch_token_budget`（后台预取窗口上限）。
3. **三档优先级替代四档优先级**：将 `TaskQueue` 优先级精简为 `P0`（当步前向紧急加载）、`P1`（有界后台预取）、`P2`（写回保存与重试），并同步贯通 `omp_queue` 与 `h2d_queue`。
4. **精准剩余负载记账（口径 B）**：通过 vLLM 原生 `KVConnectorWorkerMetadata` 把各 TP rank 上每条预取请求的实时未完成层数回传给调度器，按 `max` 聚合后计算精确的 `remaining_load_tokens`，决定提权配额与同步补新同步请求的剩余预算。
5. **同时吃满逐层重叠与 decode 空隙**：预取请求在上一波计算尾段和 decode 步利用 `P1` 提前加载，下一可调度步按预算提权成 `P0` 进入前向、继续逐层重叠剩余层；若提权后预算仍有余量（且前方无未提权 `P1` 请求），当步直接补入新同步 `P0` 请求。
6. **硬性约束 `ScratchPool` 与显存锁定**：任意时刻在途加载总量不超过 `load_token_budget + prefetch_token_budget`。**【Review修订】**这个上限只管"还没加载完的块"；已加载完尚未回收的块和保存路径占用的块另算，见4.2.1节。
7. **分两阶段演进**：Phase 1 验证调度机制与队列优先级（手动指定预算参数）；Phase 2 接入基于 `max_num_batched_tokens × (t_comp / t_load)` 的启动自动标定。

### 非目标

- 不拆分单条请求的外部命中前缀跨多个 step 分段加载（受因果注意力前缀依赖与 vLLM 仅在 `num_computed_tokens == 0` 调用 `get_num_new_matched_tokens()` 限制）。
- 不修改 vLLM 抢占恢复逻辑（当前 `KVShrinkConnector` 仍不支持 `resumed_req_ids`）。

---

## 3. 整体架构与数据流

```mermaid
flowchart TB
    subgraph SchedProc["vLLM EngineCore 进程（Scheduler 侧）"]
        Sched["vLLM Scheduler.schedule()<br/>(未修改，含 AsyncScheduler)"]
        SConn["KVShrinkConnector (SCHEDULER)<br/>• step_p0_load_tokens<br/>• _p1_states (FIFO: PREFETCHING / PROMOTING / READY)<br/>• 预算决策: 同步P0 / 预取P1 / (None, False)"]
        Agg["vLLM KVOutputAggregator<br/>• finished_recving 等所有 TP rank 到齐<br/>• worker_meta 逐 req 取 max(remaining_layers)"]
    end

    subgraph WorkerProc["TP Worker 进程 x TP_SIZE"]
        WConn["KVShrinkConnector (WORKER)<br/>• start_load_kv(): 下发 P0 / P1、提权 P1->P0<br/>• wait_for_layer_load(): 逐层阻塞等待 P0<br/>• get_finished(): 按 reqs_to_promote 放行<br/>• build_connector_worker_meta(): 回报未完成层数"]
        OMP["omp_queue (OMP-Main)<br/>P0(当步) > P1(预取) > P2(保存)"]
        H2D["h2d_queue (H2D)<br/>P0(当步) > P1(预取)"]
        Pool["ScratchPool (Pinned Host)"]
    end

    Sched -- "1. get_num_new_matched_tokens()<br/>2. update_state_after_alloc()<br/>3. build_connector_meta()" --> SConn
    SConn -- "KVShrinkConnectorMetadata<br/>(reqs_to_load, reqs_to_promote, scheduled_req_ids)" --> WConn
    WConn --> OMP
    OMP -- "unzip 完成后原子提交<br/>(copy + record_event)" --> H2D
    OMP -. "分配/释放中转块" .- Pool
    WConn -- "finished_recving +<br/>KVShrinkWorkerMetadata(remaining_layers)" --> Agg
    Agg -- "update_connector_output()" --> SConn
```

---

## 4. 详细设计（Phase 1：机制落地，手动配置预算）

### 4.1 队列优先级精简为三档并贯通 `h2d_queue`

#### 4.1.1 优先级定义（`iaxl/csrc/include/task_queue.h`、`kvshrink/kvshrink_connector.py`）

将 `TaskQueue` 优先级从 4 档精简为 3 档：

| 级别 | 枚举值 | 业务用途 | 原方案对应关系 |
| --- | --- | --- | --- |
| `P0` | `PRIORITY_P0 = 0` (`PRIORITY_HIGH`) | 当前 GPU 前向正在等待的加载（当步新同步加载 + 从 `P1` 提权进入当步前向的剩余层） | 原 `P0` |
| `P1` | `PRIORITY_P1 = 1` | 有界后台预取加载（处于 `WAITING_FOR_REMOTE_KVS` 的请求） | 合并原 `P1`（前 $N$ 层）与 `P2`（剩余层） |
| `P2` | `PRIORITY_P2 = 2` (`PRIORITY_LOW`) | 后台写回保存（`zip_to_mem`）与 cache miss 重试 | 原 `P3` |

`NUM_PRIORITIES = 3`。由于不再按前 $N$ 层切分异步任务，同一条 `P1` 请求的全部层按层号 `0..L-1` 依次入队 `P1`；多条 `P1` 请求在 `P1` 内天然按请求到达 FIFO 顺序排列（先集中加载完队头请求的全部层，再加载下一条，符合排队论最优平均完成时间）。

> **Mamba 混合模型说明**：`KVShrinkConnector.register_kv_caches()` 已将所有 Mamba 层排在 `_layer_names` 最前面（`kvshrink/kvshrink_connector.py`）。单条 `P1` 请求内 Mamba 层天然最先出队，无需额外优先级档位；若同一步向 `P1` 提交多条混合模型请求，因队头请求的 Mamba 层本就位于最前，队头将最先满足 Mamba 层就绪条件。**【Review修订】新发现**：上面"单条`P1`请求内Mamba层天然最先出队"不成立。`P1`内的出队顺序就是提交顺序；`KVShrinkConnector.start_load_kv()`按`self.groups`逐组提交加载任务，`self.groups`的顺序来自vLLM的`kv_cache_config.kv_cache_groups`，不保证Mamba组排在Attention组前面，`_layer_names`的顺序不影响提交顺序。现有设计靠"前N层放`P1`、剩下的层放`P2`"（N已加上Mamba层数）让Mamba层先加载；新设计全部层同在`P1`，Mamba层在前的保证消失。Mamba组排在后面时，混合模型的请求要等全部Attention层加载完才轮到Mamba层，等同于全部加载完才能放行。修订：`start_load_kv()`提交`P1`请求时先提交Mamba组的层，再提交Attention组的层（4.5节第2点）。

#### 4.1.2 `h2d_queue` 优先级透传与原子提交（`iaxl/csrc/include/task_queue.h`、`iaxl/csrc/torch_ext/{context.h,zip.cpp,xfer.cpp,torch_ext.cpp}`）

当前 `iaxl/csrc/torch_ext/zip.cpp` 在 `UnzipFromMemWork::execute()` 中解压完单层后调用：

```cpp
ctx->xfer_chunks_batch(chunk_indices, cpu_block_indices);
ctx->xfer_finish();
```

这里存在两个问题需要一并修复：

1. **优先级丢失**：`xfer_chunks_batch` 与 `xfer_finish` 提交到 `h2d_queue()` 时都未传优先级（默认 `PRIORITY_HIGH = P0`），且即使传了初始优先级，若该任务在 `omp_queue` 中等待期间被 `set_bundles_priority(..., P0)` 提权，写死的初始优先级仍是 `P1`。
2. **双提交竞态**：`xfer_chunks_batch` 与 `xfer_finish` 分两次 `queue_->submit(...)` 提交到 `h2d_queue()`；一旦另一线程调用 `set_bundles_priority()` 或 `sort_priority_level()` 恰好落在两次 `submit` 之间，同一层的拷贝和 `record_event` 可能落入不同优先级。

**修复方案**：

1. **【Review修订】`TaskQueue`记住每个bundle已提权到的优先级，`submit()`时取更紧急的一档**（替换原稿的"把出队时的优先级`active_priority`传给任务函数"）：
   - 原稿方案的漏洞（任务出队时拿到的是出队那一刻的优先级）：
     - Step 0：`omp_queue`线程取出R3第k层的解压任务并开始执行，出队时该任务在`P1`。
     - Step 1：worker主线程调用`set_bundles_priority([R3的bundle], P0)`。第k层的任务已经不在任何队列里，提权动作碰不到。
     - Step 2：第k层解压完成，仍按`P1`向`h2d_queue`提交拷贝，排在所有`P0`拷贝之后。第k层正是GPU前向最先等待的那一层，前向卡到`P0`拷贝排空为止。被提权的通常就是正在加载的队头请求，所以几乎每次提权都会碰上。
   - 修订方案：`TaskQueue`新增`raised_bundles_`（`bundle_id -> priority`，受现有`mutex_`保护）。`set_bundles_priority(bundle_ids, priority)`除了搬移队列里的任务，还把每个`bundle_id`提权到的`priority`写入`raised_bundles_`；`submit(func, priority, bundle_id, sort_key)`入队前查`raised_bundles_`，有记录时取`min(priority, 记录值)`。搬移和查表在同一把锁内，任务要么已在队列里被搬走，要么入队时查到记录，没有空窗。
   - 任务函数签名不变，不需要`active_priority`。`UnzipFromMemWork`保存自己提交时的`priority`、`bundle_id`、`sort_key`，原样传给`h2d_queue`。
   - 新增`forget_bundles(bundle_ids)`：连接器在某条请求的加载任务全部结束后调用，清除`raised_bundles_`里的记录，避免记录无限增长。
   - cache miss重试保持在最低档，不继承原优先级：`KVStoreLocal.put()`在提交最后一层的保存任务时就写入记录（`put_finish`），调度器侧的`has()`随即返回命中，而保存任务`zip_to_mem`还在最低档排队。加载任务先于保存任务执行时会cache miss，重试任务排到最低档队尾，才能保证排在对应的保存任务之后；重试提到更高档会在保存完成前再次cache miss并触发`IAXL_CHECK`中止进程。
2. **合并单层 H2D 拷贝与事件记录为单个原子 `TaskQueue::Item`**：新增 `Context::xfer_chunks_batch_and_finish(chunk_indices, cpu_block_indices, priority, bundle_id, sort_key)`，在 `h2d_queue()` 的同一个 lambda 内依次执行 `copy_chunks_batch`、`context_record_event` 与 `event_recorded_.store(true, std::memory_order_release)`，将 `xfer_last_future_` 指向该单个 future。既消除双提交竞态，又确保 `sort_priority_level()` 永远不会把拷贝和事件拆开。
3. **提权与按层排序同时作用于 `omp_queue` 和 `h2d_queue`**：`task_queue_set_bundles_priority(bundle_ids, priority)` 同时对 `omp_queue()` 和 `h2d_queue()` 调用 `set_bundles_priority`；`task_queue_sort_priority_level(priority)` 同时对 `omp_queue()` 和 `h2d_queue()` 调用 `sort_priority_level`。

> **Remote Pool 兼容性**：`iaxl/remote_pool/kvstore_remote.py` 通过 RPC 将 `set_bundles_priority` 与 `sort_priority_level` 转发给 daemon 上的 `KVStoreLocal`，协议接口无需变更，daemon 自动受益于同样的三档优先级与 `h2d_queue` 透传。**【Review修订】**新增的`forget_bundles`需要按同样方式增加一条RPC转发。

#### 4.1.3 【Review修订】最低档`P2`防饿死

- 问题：`TaskQueue.worker_loop()`是严格优先级，只要`P0`或`P1`非空，`P2`的保存任务`zip_to_mem`就不执行。保存任务不执行有两个后果：`KVFlow.put()`为保存分配的`ScratchPool`中转块不释放；已结束请求的GPU KV块要等保存完成、worker回报`finished_sending`后才归还。新设计里`P1`窗口会被持续补满，在解压是瓶颈的配置下（开启QAT压缩），`omp_queue`的`P1`可能长时间非空。以上是源码推断，没有实测；现有设计同样存在这个问题。
- 修订：`worker_loop()`每连续执行`N`个`P1`任务后，若`P2`非空，先执行1个`P2`任务再回到`P1`。`P0`不受影响，永远最先执行。`N`初值取8，开启QAT压缩实测后再定。

---

### 4.2 预算参数定义与 `P1` 预取窗口大小分析（`1×` vs `2×`）

#### 4.2.1 预算参数（Phase 1 手动配置，Phase 2 自动标定）

- `load_token_budget`（环境变量 `KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET`，整数，单位 token；`0` 表示不限流，回退纯同步无限制）：单步 GPU 前向允许的同步/提权外部加载剩余 token 预算。
- `prefetch_budget_ratio`（环境变量 `KVSHRINK_VLLM_KV_PREFETCH_BUDGET_RATIO`，浮点数，默认 `2.0`；`0` 表示关闭后台预取、退化为纯同步预算模式）：`P1` 后台预取窗口相对 `load_token_budget` 的倍率，即：

$$\text{raw\_prefetch\_budget} = \lfloor \text{load\_token\_budget} \times \text{prefetch\_budget\_ratio} \rfloor$$

同时引入基于 `ScratchPool` 容量的安全上限（仅当主机端使用 `ScratchPool` 即非 CPU in-place 模式时生效），防止配置过大导致 `ScratchPool` 耗尽卡死主线程：

$$\text{scratch\_tokens} = \left\lfloor \frac{\text{IAXL\_SCRATCH\_POOL\_SIZE\_GB} \times 1024^3}{\text{bytes\_per\_token\_per\_rank}} \right\rfloor$$

$$\text{prefetch\_token\_budget} = \min\!\left(\text{raw\_prefetch\_budget},\; \max(0,\; \text{scratch\_tokens} - \text{load\_token\_budget} - \text{save\_reserve\_tokens})\right)$$

**【Review修订】上面这个上限的适用范围和补充规则**：

1. **新增`save_reserve_tokens`**：保存路径也占`ScratchPool`。`KVFlow.put()`为每层分配中转块，直到最低档的`zip_to_mem`执行完才释放；原稿的公式没有给保存留余量。`save_reserve_tokens`初值取`4 × max_num_batched_tokens`（每个调度步最多新算并保存`max_num_batched_tokens`个token，预留4步的积压；6000D上是32768 token≈1 GiB，L20上是8192 token≈0.5 GiB），按保存积压的实测再调。
2. **上限只约束还没加载完的块**：某层加载完成后，中转块并不立刻归还，要等`KVFlow.get_wait()`终结该层任务才释放；被提权的请求要到进入前向、`wait_for_layer_load()`逐层走过时才终结。所以瞬时占用可以超过`load_token_budget + prefetch_token_budget`。例如6000D上`load_token_budget=64000`、`prefetch_token_budget=128000`：上一个窗口的128000 token全部加载完并一起进入前向，同一步又补入128000 token的新窗口和64000 token的同步加载，瞬时需求是320000 token≈9.8 GiB，超过默认8 GiB。此时`KVFlow._allocate()`会在worker主线程上遍历未终结的任务，把已完成的层逐个终结并回收（`get_wait(wait=False)`），不会卡死，代价是一次遍历。默认8 GiB下回收发生的次数和每次的耗时需要实测（见6.2节）。
3. **混合模型的保底准入**：`prefetch_token_budget`算出0时（`prefetch_budget_ratio=0`，或`scratch_tokens`不大于`load_token_budget + save_reserve_tokens`），纯Attention模型退化为纯同步预算模式；Mamba混合模型不能走同步加载，仍按4.4.2节档位2的保底规则在`P1`为空时准入1条，否则所有命中请求永远返回`(None, False)`。

其中 `bytes_per_token_per_rank` 在 `KVShrinkConnector.__init__()` 中直接由 `kv_cache_config` 精确算出：

$$\text{bytes\_per\_token\_per\_rank} = \sum_{g \in \text{kv\_cache\_groups}} \frac{|\text{group\_layers}(g)| \times \text{page\_size\_bytes}(g)}{\text{block\_size}(g)}$$

（对 6000D TP=8 的 `Qwen3-32B`：`64 × 8192 / 16 = 32768 B/token`，`8 GiB` `ScratchPool` 对应约 `262k` token；对 L20 TP=4 的 `Qwen3-32B`：`64 × 16384 / 16 = 65536 B/token`，`8 GiB` `ScratchPool` 对应约 `131k` token。）

#### 4.2.2 为什么 `P1` 预取窗口默认取 `2 × load_token_budget` 优于 `1 × load_token_budget`

vLLM `v0.29.0` 默认开启 `async_scheduling=True`（`vllm/config/vllm.py:1311`，`EngineCore.step_with_batch_queue()` 中 `batch_queue_size = 2`），Scheduler 会超前 Worker 调度 1 个 step，产生 **1 步反馈延迟**。比较 `1×` 与 `2×` 在双缓冲流水线上的表现：

| 对比维度 | `prefetch_token_budget = 1 × load_token_budget` | `prefetch_token_budget = 2 × load_token_budget`（推荐默认） |
| --- | --- | --- |
| 异步调度 1 步延迟下的通道利用率 | Step $t$ 提交 Wave 1 进 `P1` 并标记提权；Step $t+1$ 因 `P1` 已满无法补入 Wave 2；要到 Step $t+2$ Wave 1 进前向后才能补入 Wave 2。若 Wave 1 在 Step $t$ 尾段 + Step $t+1$ decode 提前加载完毕，`omp_queue`/`h2d_queue` 出现空转气泡 | **双缓冲无气泡**：Wave 1 处于 `PROMOTING` 被提权期间，Wave 2 已提前排队在 `P1`（`PREFETCHING`）中；Wave 1 在队列中一结束，Wave 2 无缝衔接开始加载，彻底盖住 1 步反馈延迟 |
| 车队风险 | 低（最多 `1×` 进下一步） | **可控，前提是提权严格受 `load_token_budget` 门控**（见 4.4 节）：绝不把 `2×` 未加载完的请求一起放进同一步前向 |
| 6000D TP=8 `Qwen3-32B` 非压缩 `ScratchPool` 峰值（`load_budget=64k`） | `P0(64k) + P1(64k) = 128k` ≈ **4 GiB/rank** | `P0(64k) + P1(128k) = 192k` ≈ **6 GiB/rank**（仍小于默认 8 GiB `ScratchPool`） |
| L20 TP=4 `Qwen3-32B` 非压缩 `ScratchPool` 峰值（`load_budget=32k`） | `P0(32k) + P1(32k) = 64k` ≈ **4 GiB/rank** | `P0(32k) + P1(64k) = 96k` ≈ **6 GiB/rank**（仍小于默认 8 GiB `ScratchPool`） |
| GPU KV 显存预占 | 额外预占 `1 × load_token_budget` 块 | 额外预占 `2 × load_token_budget` 块（当 GPU 显存紧张时，vLLM `allocate_slots()` 的 `reserved_blocks` 会自动拒绝过量 `P1` 准入，不会引发死锁或 OOM） |

**【Review修订】**上表两行`ScratchPool`峰值只统计还没加载完的块，不含已加载完尚未回收的块和保存占用，见4.2.1节的补充规则。

**结论**：在有"按 `load_token_budget` 门控提权"与"`ScratchPool` 容量安全封顶"两道护栏的前提下，**默认取 `2 × load_token_budget`**（通过 `KVSHRINK_VLLM_KV_PREFETCH_BUDGET_RATIO=2.0` 可调，实验阶段可同步对比 `1.0` 与 `2.0`）。

---

### 4.3 口径 B：Worker 剩余未加载层数精确回传与聚合

#### 4.3.1 Worker 侧无阻塞统计未完成层数

在 `KVStoreLocal`（`iaxl/kvstore/kvstore.py` -> `iaxl/kvflow/flow.py`）与 `KVStoreRemote`（`iaxl/remote_pool/kvstore_remote.py`）上新增统一的只读无阻塞方法：

```python
def count_incomplete_layers(self, get_results: dict[str, Any]) -> int:
```

- **`KVStoreLocal` / `KVFlow` 实现**：遍历 `get_results.values()`，对于每个 `Task`：
  - 若 `task.ctx is None`（已被 `get_wait()` 终结），计为已完成；
  - 否则调用纯原子/非阻塞检查 `task.ctx.unzip_is_complete() and task.ctx.xfer_is_complete()`；返回 `False` 则未完成计数 +1。
  - **重要语义说明**：根据 `iaxl/csrc/torch_ext/xfer.cpp` 与 `iaxl/csrc/kv_xfer/cuda.cpp`，`xfer_is_complete()` 检查的是 H2D 队列线程已提交拷贝（DSA 异步 ticket 或 CUDA stream batch copy）且已记录 event，不调用 `event_synchronize()` 或 `dsa_copy_wait()`，因此耗时为微秒级、绝不阻塞 worker 主线程；处于硬件在途飞行的至多 1–2 层误差在毫秒级，对调度预算估算完全可接受。
- **`KVStoreRemote` 实现**：先调用非阻塞 `self.rpc.drain()` 消费已到达的完成通知，统计 `not task.done` 的层数。

#### 4.3.2 跨 TP Rank 聚合协议（复用 vLLM 原生 `KVConnectorWorkerMetadata`）

vLLM `v0.29.0` 已在 V1/V2 ModelRunner 和 `KVOutputAggregator`（`vllm/distributed/kv_transfer/kv_connector/utils.py:134-142`）中完整实现了 `build_connector_worker_meta() -> aggregate() -> update_connector_output()` 通道：

1. **数据结构**：定义 `KVShrinkWorkerMetadata(KVConnectorWorkerMetadata)`：
   ```python
   @dataclass
   class KVShrinkWorkerMetadata(KVConnectorWorkerMetadata):
       # req_id -> remaining incomplete layer count (max across TP ranks)
       remaining_layers: dict[ReqId, int]

       def aggregate(
           self, other: KVConnectorWorkerMetadata
       ) -> KVShrinkWorkerMetadata:
           assert isinstance(other, KVShrinkWorkerMetadata)
           merged = dict(self.remaining_layers)
           for req_id, rem in other.remaining_layers.items():
               prev = merged.get(req_id)
               if prev is None or rem > prev:
                   merged[req_id] = rem
           return KVShrinkWorkerMetadata(remaining_layers=merged)
   ```
   - **为什么用 `max` 聚合**：在 TP=8 下，每层 Attention 执行前所有 rank 同步，加载进度由最慢的 rank 决定；对每个 `req_id` 取各 rank 的 `max(remaining_layers)` 既保守又准确。
2. **零空闲开销**：在 `KVShrinkConnector.build_connector_worker_meta()` 中，仅当 `_pending_load_tasks` 或 `_early_promoted_tasks` 非空时才构造并返回 `KVShrinkWorkerMetadata`；在纯同步或纯 decode 阶段无 `P1` 任务时直接返回 `None`，保持 `KVConnectorOutput.is_empty()` 零序列化开销。
3. **调度器侧换算剩余加载 token（口径 B）**：

$$\text{remaining\_load\_tokens}(r) = \left\lceil \text{ext\_tokens}(r) \times \frac{\text{remaining\_layers}(r)}{\text{num\_layers}} \right\rceil$$

   - 刚提交尚未收到首次 worker 回报的新 `P1` 请求，初始化 `remaining_layers = num_layers`（即按全量 `ext_tokens` 保守计账）；
   - 当某条 `P1` 请求全部层均已在后台加载完成时，`remaining_layers == 0`，其 `remaining_load_tokens == 0`，进入前向时不消耗 `load_token_budget`。

---

### 4.4 调度器侧状态机与准入/提权规则（核心设计）

#### 4.4.1 Scheduler 侧状态数据结构

在 `KVShrinkConnector`（`role == KVConnectorRole.SCHEDULER`）中维护以下状态：

- `_p1_states: dict[ReqId, P1ReqState]`（利用 Python `dict` 保持严格 FIFO 插入顺序），每个 `P1ReqState` 包含：
  - `ext_tokens: int`（外部命中 token 总数）
  - `remaining_layers: int`（初始为 `self.num_layers`，由 `update_connector_output()` 实时刷新）
  - `stage: Literal["PREFETCHING", "PROMOTING", "READY_FOR_FORWARD"]`
    - `PREFETCHING`：已下发至 worker `P1`，尚未下发提权指令。
    - `PROMOTING`：已在某步 `metadata.reqs_to_promote` 中指令 worker 放行，等待 `finished_recving` 回传。
    - `READY_FOR_FORWARD`：已收到 `finished_recving`（vLLM `Scheduler.finished_recving_kv_req_ids` 已记录该请求），等待 vLLM 下一步将其从 `skipped_waiting` 排进 `running`。
- `_step_p0_load_tokens: int`：当前调度步已承诺的 `P0` 剩余加载 token 总量（包含本步刚从 `READY_FOR_FORWARD` 排进 `running` 的提权请求剩余负载，以及本步新准入的同步 `P0` 请求负载）。在每次 `build_connector_meta()` 末尾清零。
- `_step_p0_load_reqs: int`：当前调度步已承诺的非零加载 `P0` 请求个数（用于"首条保底放行"判断，防止单条超长请求饿死）。在每次 `build_connector_meta()` 末尾清零。
- `_pending_decisions: dict[ReqId, tuple[int, bool]]`：暂存 `get_num_new_matched_tokens()` 对某条请求做出的 `(ext_tokens, use_async)` 决策，**仅在 `update_state_after_alloc()` 真正被调用（GPU 显存块分配成功）后才正式记账**，避免 `allocate_slots()` 失败时造成状态泄漏。

**【Review修订】新增状态**（用途分别见4.4.3节的计算预算闸门、4.4.2节回调2第1步的单步闩锁、4.4.4节的中止竞态修复）：

- `compute_token_budget: int`：等于vLLM每步的计算token预算`max_num_batched_tokens`（从`vllm_config.scheduler_config`读取）。
- `_prefill_remaining: dict[ReqId, int]`：已经进入vLLM `running`队列、提示词还没算完的请求，各自还剩多少token要计算。请求被排进前向时在`update_state_after_alloc()`里登记，每次`build_connector_meta()`按`scheduler_output.num_scheduled_tokens`扣减，扣到0或`request_finished()`时删除。`prefill_backlog_tokens`是`_prefill_remaining`所有值之和。
- `_step_compute_tokens: int`：当前调度步里，经等待队列新排进前向的请求一共要计算多少token。每次`build_connector_meta()`末尾清零。
- `P1ReqState`新增字段`uncached_tokens: int`：该请求未命中、需要GPU计算的token数。
- `_step_blocked: bool`：单步闩锁，每次`build_connector_meta()`末尾复位为`False`。
- `_known_hit_tokens: dict[ReqId, int]`：因预算不足被拒过的命中请求，上一次`has()`算出的外部命中token数。
- `_finished_before_free: set[ReqId]`：已调用过`request_finished()`、vLLM还没归还GPU KV块的请求。

辅助统计（均为 $O(|\text{\_p1\_states}|)$，集合通常不超过 4–8 条请求）：

- `p1_inflight_tokens`：`_p1_states` 中所有 `stage in ("PREFETCHING", "PROMOTING", "READY_FOR_FORWARD")` 请求的 `ext_tokens` 之和（衡量 `ScratchPool` 与显存预占总量）。
- `has_unpromoted_p1`：是否存在 `stage in ("PREFETCHING", "PROMOTING")` 的请求（即尚未在本步进入 `running` 的更早到达的 `P1` 请求）。
- `has_unscheduled_ready_p1`：是否存在尚未被本步 `update_state_after_alloc()` 消费的 `READY_FOR_FORWARD` 请求（用于避免本步跳过前方已就绪请求）。

#### 4.4.2 四个 vLLM 回调的精确行为

##### 回调 1：`update_connector_output(connector_output)`（每步收到 worker 输出后、下次 `schedule()` 前触发）

1. 若 `connector_output.kv_connector_worker_meta` 非空，用其中的 `remaining_layers` 刷新 `_p1_states` 中对应 `req_id` 的 `remaining_layers`（取单调不增 `min(old, new)`，防止异步乱序回退）。
2. 对 `connector_output.finished_recving` 中的每个 `req_id`：若在 `_p1_states` 中，将其 `stage` 更新为 `"READY_FOR_FORWARD"`。

3. **【Review修订】**把`_finished_before_free`里的请求从`connector_output.finished_recving`中剔除（原因和时序见4.4.4节）。vLLM的`Scheduler._update_from_kv_xfer_finished()`先调用本回调，再遍历`finished_recving`，所以剔除对vLLM生效。
4. **【Review修订】**对`connector_output.finished_sending`中的每个`req_id`，从`_finished_before_free`移除。

##### 回调 2：`get_num_new_matched_tokens(request, num_computed_tokens)`（`schedule()` 遍历等待队列、仅对 `num_computed_tokens == 0` 调用）

前提校验：当 `load_token_budget == 0` 时退化为不限流纯同步（或保留旧行为开关）。当 `load_token_budget > 0` 时：

1. **【Review修订】单步闩锁与免查库拦截（在 `self._store().has()` 之前执行，替换原稿的"快速背压拦截"）**：
   - 原稿漏掉的vLLM行为：vLLM收到`(None, False)`后不会停在这条请求上，而是把这条请求挪进`step_skipped_waiting`后`continue`，继续询问等待队列里后面的每一条请求（`Scheduler.schedule()`里`if ext_tokens is None:`分支）；步末再通过`FCFSRequestQueue.prepend_requests()`（`vllm/v1/core/sched/request_queue.py:93-103`）把被跳过的请求按原顺序放回。由此有两个后果：
     - 插队：`P1`窗口上限128k、已用100k时，R7（外部命中40k）装不下被拒，排在R7后面的R8（外部命中20k）装得下被准入，R8先于R7加载。`prefetch_token_budget == 0`的纯同步预算模式同理。
     - 重复查库：原稿的O(1)拦截只在`p1_inflight_tokens >= prefetch_token_budget`时生效。窗口差一点没满时（例如4条30.4k共121.6k，上限128k），每条等待请求每个调度步都执行一次`has()`；调度器侧的`has()`每次都会写SQLite（`KVStoreLocal.has()`里的`record.touch`）。
   - 规则：
     - 请求在`_known_hit_tokens`里（之前因预算不足被拒过）：若`_step_blocked`为真，或者按缓存的外部命中token数判断档位1和档位2都进不去，直接返回`(None, False)`并置`_step_blocked = True`，不查库。否则继续走第2步重新查库（等待期间缓存块可能已被淘汰，准入前必须重查）。
     - 请求不在`_known_hit_tokens`里（第一次见到）：继续走第2步查库1次。
     - 第4步里任何一条命中请求因为加载预算或预取窗口不足落到档位3时：把该请求的外部命中token数写入`_known_hit_tokens`，并置`_step_blocked = True`。
     - `_step_blocked`为真时，第4步对所有命中请求一律按档位3处理（即使装得下也不准入），保证命中请求之间严格先来先服务。
     - 请求被准入（`update_state_after_alloc()`）或结束（`request_finished()`）时，从`_known_hit_tokens`移除。
   - 效果：命中请求不会互相插队；每条命中请求在等待期间只查库1次，准入前再查1次；冷请求不受单步闩锁影响（见第3步）。
2. **正常查缓存**：执行原有的 `self._store().has(block_hashes)`（及 Mamba `mamba_existence_cache` 对齐逻辑），算出 `num_new_tokens`。
3. **冷请求（`num_new_tokens == 0`）**：
   - 若前方存在 `has_unpromoted_p1`（更早到达的请求还在 `P1` 排队），为保持严格 FCFS 防止冷请求抢光下一步 `token_budget`，可选择返回 `(None, False)`（或直接返回 `(0, False)` 允许冷请求先算——详见第 7 节待 Review 问题 #3）；若前方无 `P1` 请求，直接返回 `(0, False)`。
   - **【Review修订】结论**：冷请求一律直接返回`(0, False)`，不受`P1`排队和单步闩锁影响（第7节问题#3采用方案3B）。冷请求不占加载通道；冷请求能不能在本步开始计算，由vLLM自己的`token_budget`决定。
4. **命中请求（`num_new_tokens > 0`）三档分流**：
   - **档位 1 — 当步同步 `P0`（返回 `(num_new_tokens, False)`）**：
     - 条件（仅纯 Attention 模型 `not self.has_mamba`）：
       - 前方没有尚未进入本步前向的更早 `P1` 请求（`not has_unpromoted_p1` 且 `not has_unscheduled_ready_p1`）；
       - **且** 满足预算：`(_step_p0_load_reqs == 0) or (_step_p0_load_tokens + num_new_tokens <= load_token_budget)`。
       - **【Review修订】且** 通过计算预算闸门（规则和原因见4.4.3节）。没通过计算预算闸门的请求不走档位1，改按档位2判断。
     - **正好覆盖你的核心场景**：如果上一步放进 `P1` 的请求在本步全部被提权进入前向（`not has_unpromoted_p1`），按口径 B 扣完它们的 `remaining_load_tokens` 后只要 `_step_p0_load_tokens + num_new_tokens <= load_token_budget`，本步新来的请求立刻进入同步 `P0` 补满预算！
   - **档位 2 — 有界后台预取 `P1`（返回 `(num_new_tokens, True)`）**：
     - 条件：未进入档位 1，且 `prefetch_token_budget > 0`，且 `(p1_inflight_tokens == 0) or (p1_inflight_tokens + num_new_tokens <= prefetch_token_budget)`（保证即使单条请求超过 `prefetch_token_budget`，在 `P1` 为空时也能保底准入 1 条，绝不死锁）。
     - （对 Mamba 混合模型 `self.has_mamba=True`：因其无法走纯同步，所有外部命中请求均先进入档位 2，并由 `build_connector_meta()` 按预算在当步标记 `reqs_to_promote`。）
     - **【Review修订】混合模型在`prefetch_token_budget == 0`时的保底**：上面的条件要求`prefetch_token_budget > 0`，而混合模型进不了档位1。`prefetch_token_budget`为0时（`prefetch_budget_ratio=0`，或4.2.1节的`ScratchPool`封顶算出0），混合模型的所有命中请求永远落到档位3，请求永久不被调度。修订：`self.has_mamba`为真时，档位2的条件改为`(p1_inflight_tokens == 0) or (prefetch_token_budget > 0 and p1_inflight_tokens + num_new_tokens <= prefetch_token_budget)`，即`P1`为空时无条件准入1条。
   - **档位 3 — 暂不准入（返回 `(None, False)`）**：
     - 未满足档位 1 也未满足档位 2（例如 `P1` 剩余空间装不下本条请求，或纯同步预算模式下已超预算）。不分配显存、不占 `ScratchPool`，留待下一步按 FCFS 顺序重询。**【Review修订】**同时按第1步的规则把该请求写入`_known_hit_tokens`并置`_step_blocked = True`。

##### 回调 3：`update_state_after_alloc(request, blocks, num_external_tokens)`（GPU 显存块真正分配成功后触发）

此处处理**两类**请求（vLLM `Scheduler.schedule()` 对两类都会调用此回调）：

1. **新命中请求（`num_external_tokens > 0`）**：
   - 若为同步 `P0`（`is_async=False`）：
     - `_step_p0_load_tokens += num_external_tokens`
     - `_step_p0_load_reqs += 1`
     - 加入 `_reqs_to_load`（`is_async=False`）
   - 若为预取 `P1`（`is_async=True`）：
     - 写入 `_p1_states[req_id] = P1ReqState(ext_tokens=num_external_tokens, remaining_layers=self.num_layers, stage="PREFETCHING")`
     - 加入 `_reqs_to_load`（`is_async=True`）
2. **刚从 `READY_FOR_FORWARD` 排进 `running` 的提权请求（`num_external_tokens == 0` 且 `req_id in _p1_states`）**：
   - 计算精确剩余负载 `rem = remaining_load_tokens(_p1_states[req_id])`（口径 B）；
   - `_step_p0_load_tokens += rem`；
   - 若 `rem > 0`：`_step_p0_load_reqs += 1`；
   - 标记该请求为"本步已排入前向"（从 `has_unscheduled_ready_p1` 扣除，并预先释放其在 `p1_inflight_tokens` 中占用的预取窗口额度，让排在后面的新请求可以在**同一 `schedule()` 循环**内无缝补入 `P1` 甚至同步 `P0`！）。

3. **【Review修订】计算量记账（4.4.3节的计算预算闸门使用）**：
   - 本次调用意味着请求被排进本步前向时（同步`P0`新请求、冷请求、刚从`READY_FOR_FORWARD`排进`running`的提权请求）：把该请求未命中的token数加到`_step_compute_tokens`，并登记到`_prefill_remaining[req_id]`。
   - 预取`P1`新请求（`is_async=True`）本步不进前向：只把未命中token数记到`P1ReqState.uncached_tokens`。

##### 回调 4：`build_connector_meta(scheduler_output)`（本步调度结束，打包发往 Worker）

1. **清理真正进入本步前向的提权请求**：
   - 遍历 `_p1_states` 中所有满足 `req_id in scheduler_output.num_scheduled_tokens` 的条目，将其从 `_p1_states` 移除（它们已正式转为 `P0` 活跃前向）。
   - 若某条请求在回调 3 已被标记排入，但因后续极端情况未出现在 `num_scheduled_tokens`（例如同步内 LoRA/异常），恢复其 `READY_FOR_FORWARD` 状态，保证记账自洽。
2. **挑选下一波要提权的 `P1` 请求（构造 `reqs_to_promote`）**：
   - 先计算已经处于 `PROMOTING` 或仍滞留在 `READY_FOR_FORWARD` 的请求占用的剩余负载：
     ```python
     pending_promote_load = 0
     pending_promote_reqs = 0
     for state in self._p1_states.values():
         if state.stage in ("PROMOTING", "READY_FOR_FORWARD"):
             cost = remaining_load_tokens(state)
             pending_promote_load += cost
             if cost > 0:
                 pending_promote_reqs += 1
     ```
   - 按 FIFO 顺序扫描 `_p1_states` 中的 `PREFETCHING` 请求：
     ```python
     reqs_to_promote: list[ReqId] = []
     for req_id, state in self._p1_states.items():
         if state.stage != "PREFETCHING":
             continue
         cost = remaining_load_tokens(state)
         if cost == 0 or pending_promote_reqs == 0 or (
             pending_promote_load + cost <= load_token_budget
         ):
             state.stage = "PROMOTING"
             reqs_to_promote.append(req_id)
             pending_promote_load += cost
             if cost > 0:
                 pending_promote_reqs += 1
         else:
             break
     ```
   - **关键性质**：
     - 已 100% 加载完的队头请求（`cost == 0`）免费放行，零车队风险；
     - 尚未加载完的队头请求按 `remaining_load_tokens` 严格卡在 `load_token_budget` 以内（`pending_promote_reqs == 0` 保底放行队头第 1 条，防超长请求死锁）；
     - 一旦队头装不下立刻 `break`，保证严格 FIFO 顺序，绝不跳单提权。
     - **【Review修订】提权还要通过计算预算闸门**：上面的循环在`pending_promote_load`条件之外再加一个计算量条件，规则见4.4.3节；不满足时同样`break`。
3. **组装元数据并复位单步计数**：
   - 保持 `scheduler_output.has_sync_kv_loads = True`（确保 `start_load_kv()` 在 `pre_forward()` 运行）。
   - 返回 `KVShrinkConnectorMetadata(reqs_to_load=..., reqs_to_save=..., scheduled_req_ids=..., reqs_to_promote=reqs_to_promote)`。
   - 清零 `_step_p0_load_tokens = 0`、`_step_p0_load_reqs = 0`、`_pending_decisions.clear()`。
   - **【Review修订】**按`scheduler_output.num_scheduled_tokens`扣减`_prefill_remaining`；清零`_step_compute_tokens = 0`；复位`_step_blocked = False`。

##### 回调 5：`request_finished(request, block_ids)`（正常结束或客户端中止）

- 从 `_req_states`、`_p1_states`、`_pending_decisions` 中弹出 `request.request_id`，防止中途 abort 的 `P1` 请求永久占住 `p1_inflight_tokens`。
- **【Review修订】**同时从`_known_hit_tokens`、`_prefill_remaining`中弹出，并把`request.request_id`加入`_finished_before_free`（用途见4.4.4节）。

#### 4.4.3 【Review修订】计算预算闸门：解决命中率80%时`P1`预取不启动的问题

**问题：原稿在命中率80%下等价于`sync_unlimited`。** 以6000D TP=8、输入32000 token、命中率80%为例：每条请求外部命中25600 token，另有6400 token要GPU计算；vLLM每步的计算预算`max_num_batched_tokens`是8192；`load_token_budget=64000`。

| Step | 原稿的行为 |
| --- | --- |
| Step 0 | R1走档位1，vLLM给R1排6400 token，`token_budget`剩1792。R2走档位1（加载量51200不超过64000），vLLM把R2切出1792 token的分块排进本步，`token_budget`归零。vLLM等待队列循环的条件是`token_budget > 0`，循环结束，R3及之后的请求本步连`get_num_new_matched_tokens()`都不会被调用。 |
| Step 1 | `running`里R2剩余的4608 token先占预算，`token_budget`剩约3583。R3走档位1，被切出3583 token的分块，`token_budget`归零，循环结束。 |
| 之后每步 | 同Step 1。每步恰好新进1条同步请求，没有任何请求进入`P1`，后台预取从不启动。 |

- 实测佐证（1.2节表格）：命中率80%下`sync_load_budget_64k`相对`sync_unlimited`的平均TTFT只有-3.1%到+5.4%，而`sync_max_prefill_1`快9.3%到28.4%。
- `sync_max_prefill_1`快的原因（源码推断）：`sync_max_prefill_1`不会把下一条请求切一小块塞进当前步，每步只算6400 token而不是8192 token，每步耗时约为原来的6400/8192≈78%，排队中的每条请求的首token时间都相应提前约22%，与并发8、并发16实测的-21.0%、-28.4%量级相符。

**规则。** `uncached_tokens = request.num_tokens − num_computed_tokens − num_new_tokens`是一条命中请求需要GPU计算的token数。

- 档位1的附加条件：`(prefill_backlog_tokens == 0 and _step_compute_tokens == 0) or (uncached_tokens <= compute_token_budget − min(prefill_backlog_tokens, compute_token_budget) − _step_compute_tokens)`。含义：本步还没有别的预填充计算时保底放行1条；否则只有整段未命中token都装得进本步剩余计算预算，才允许同步进入本步。没通过的请求改按档位2判断。`P1`请求不消耗vLLM的`token_budget`，vLLM的循环会继续询问后面的请求，`P1`窗口因此能被填满。
- `reqs_to_promote`的附加条件：每次`build_connector_meta()`里，`promote_compute_tokens`的初值取"已是`READY_FOR_FORWARD`但还没被排进前向的请求"的`uncached_tokens`之和，每提权1条就加上该请求的`uncached_tokens`。只有`promote_compute_tokens == 0`或`promote_compute_tokens + uncached_tokens <= compute_token_budget`时才提权，否则`break`。处于`PROMOTING`的请求不计入：worker在本步末尾放行的请求，调度器要到下下次`schedule()`才看到，所以按"每次`build_connector_meta()`一份计算预算"提权，才能让每个前向步各有1批请求到位。
- 计算预算闸门只把请求从档位1改派到档位2，自身不会导致`(None, False)`。`prefetch_token_budget == 0`的纯Attention纯同步预算模式不启用计算预算闸门，避免未命中token数大于`compute_token_budget`的请求在冷请求持续到达时一直进不去。

**修订后命中率80%的预期时序**（源码推断，未实测；单条25600 token的加载按实测7.25 µs/token约186 ms）：

| Step | 调度器 | worker |
| --- | --- | --- |
| Step 0 | R1走档位1（6400 token）。R2没通过计算预算闸门，进`P1`；R3–R6进`P1`（R2–R6共128000 token）；R7装不下，触发单步闩锁。`reqs_to_promote=[R2]`（再提权R3会让`promote_compute_tokens`超过8192）。 | `P0`加载R1，约186 ms完成；R1的计算还在继续，`P1`接着加载R2、R3。本步末尾放行R2。 |
| Step 1 | 只有R1的decode。`reqs_to_promote=[R3]`。 | decode步；`P1`继续加载。本步末尾放行R3。 |
| Step 2 | R2进前向（6400 token，R2的KV已基本加载完）；R7补进`P1`。`reqs_to_promote=[R4]`。 | R2预填充，不等加载。本步末尾放行R4。 |
| Step 3及之后 | 每步1条已预取好的请求进前向。 | 同Step 2。 |

每步只算6400 token、且前向不等加载，节奏与`sync_max_prefill_1`相同。命中率95%和100%下`uncached_tokens`很小（1600和1），计算预算闸门基本不起作用，仍由`load_token_budget`决定。

**待验证**：以上是源码推断。6.2节增加命中率80%下新方案与`sync_max_prefill_1`、`sync_unlimited`的对比，并检查命中率95%、100%没有因计算预算闸门退化。

#### 4.4.4 【Review修订】请求中止与立即放行的竞态

**vLLM的约定。** vLLM把worker回报的`finished_recving`当作"这条请求的外部KV已经全部到位"。`Scheduler._update_from_kv_xfer_finished()`对`finished_recving`里的每条请求：请求还在`WAITING_FOR_REMOTE_KVS`就记入`finished_recving_kv_req_ids`；请求已经结束（例如被客户端中止）就立刻调用`_free_blocks()`归还GPU KV块，并把请求从`self.requests`删除。4.5节的"立即放行"在加载刚提交时就回报`finished_recving`，与这个约定不符。

**出错时序。**

| Step | 发生了什么 |
| --- | --- |
| Step 0 | R3进`P1`并被写入`reqs_to_promote`。worker在本步末尾回报`finished_recving={R3}`，此时R3的64层还在加载。 |
| Step 1 | 调度器处理Step 0的输出之前，客户端断开R3。`Scheduler.finish_requests()`看到R3处于`WAITING_FOR_REMOTE_KVS`且不在`finished_recving_kv_req_ids`里，延迟归还GPU KV块；`KVShrinkConnector.request_finished()`也返回`True`要求延迟。 |
| Step 2 | 调度器处理Step 0的输出：R3在`finished_recving`里且已结束，`_free_blocks()`被调用。R3从未被调度过（`Request.last_sched_seq`为0），GPU KV块立刻归还，R3从`self.requests`删除。 |
| Step 3 | 新请求分到同一批GPU KV块；worker上R3的加载任务还在往同一批块里写，新请求的KV被覆盖，输出出错且没有任何报错。 |
| Step 4 | worker等R3的加载任务全部结束后，把R3放进`finished_sending`。`_update_from_kv_xfer_finished()`执行`assert req_id in self.requests`失败，EngineCore进程崩溃。 |

- 另一条触发路径：worker在同一次`get_finished()`里既收到`finished_req_ids={R3}`，又因为R3在`_promote_requested`里而放行R3。
- 现有代码（按前N层提前放行）在同样的时间窗口里也会走到Step 2到Step 4；新设计把放行时机提前到加载刚提交，时间窗口变大。

**修订（不改vLLM）。**

1. 调度器侧：`request_finished()`把请求记入`_finished_before_free`；`update_connector_output()`把`_finished_before_free`里的请求从`connector_output.finished_recving`剔除，并在收到对应的`finished_sending`后把请求从`_finished_before_free`移除（4.4.2节回调1、回调5）。修订后已结束请求的GPU KV块只会经`finished_sending`归还，而worker只在该请求的全部加载和保存任务结束后才回报`finished_sending`。
2. worker侧：`get_finished()`先处理`finished_req_ids`，再做放行判断；已结束的请求不放行（4.5节第3点）。

以上竞态和修订效果来自读源码，没有复现；6.2节增加对应的单元测试。

---

### 4.5 Worker 侧执行流程与提权时序

Worker 侧需要做以下改造（均在 `kvshrink/kvshrink_connector.py`）：

1. **持久记忆提权指令 `_promote_requested: set[ReqId]`**：
   - 在 `start_load_kv()` 中执行 `self._promote_requested.update(metadata.reqs_to_promote)`。
   - 为什么要持久化集合？在 Mamba 混合模型上，某条请求在 Step $t$ 收到 `reqs_to_promote` 时其 Mamba 层可能还未加载完，需要跨后续步（含 `no_forward()` 空轮询步）记住提权指令，待 Mamba 层一完成即立刻放行，无需 Scheduler 重复下发。
2. **下发同步 `P0`、提权当步活跃请求、下发预取 `P1`**：
   - 同步 `P0` 请求合并成单个 batch，以 `LOAD_PRIORITY_P0` 提交到 `self._store().get(...)`；
   - 对 `self._early_promoted_tasks` 中出现在 `metadata.scheduled_req_ids` 的请求（仅当 `forward_context.attn_metadata is not None`）：移入 `self._active_promoted_tasks`，收集其 `load_bundle_id`，调用 `set_bundles_priority(raise_ids, LOAD_PRIORITY_P0)` + `sort_priority_level(LOAD_PRIORITY_P0)`（现在同时作用于 `omp_queue` 和 `h2d_queue`！）；
   - 对本步新到的异步 `P1` 请求：所有层统一以 `LOAD_PRIORITY_P1`、`bundle_id=load_bundle_id`、`sort_key=layer_index` 提交到 `self._store().get(...)`，放入 `self._pending_load_tasks[req_id]`。**【Review修订】新发现**：混合模型先提交Mamba组的层，再提交Attention组的层，原因见4.1.1节。
   - **重要**：收到 `reqs_to_promote` 时**不在当步提前把 `P1` 提到 `P0`**，避免抢占当步正在前向的 `P0` 请求带宽；等真正进入前向（出现在 `scheduled_req_ids`）时才提权到 `P0`。
3. **`get_finished()` 严格保证 At-Most-Once 放行**：
   - 遍历 `list(self._pending_load_tasks.keys())`：
     - 仅当 `req_id in self._promote_requested` 时考虑放行：
       - 纯 Attention 模型（`not self.has_mamba`）：直接放行（因为第 0 层到最后一层都会经过 `wait_for_layer_load()` 保护）；
       - 混合模型（`self.has_mamba`）：调用非阻塞 `self._store().get_wait(tasks, layer_names=mamba_layer_names, wait=False)`，仅当所有 Mamba 层就绪后放行。
     - 放行时：**立刻** `del self._pending_load_tasks[req_id]`、`self._promote_requested.discard(req_id)`、移入 `self._early_promoted_tasks[req_id] = tasks`、加入 `finished_recving`。
     - **严格 At-Most-Once 保障**：每个 `req_id` 从 `_pending_load_tasks` 移除后不可能再次进入 `finished_recving`，杜绝 `KVOutputAggregator._recv_remaining_count` 被同一 rank 重复扣减的 bug。
   - 对 `finished_req_ids`（中止/结束请求）：同样执行 `self._promote_requested.discard(req_id)` 并沿用现有逻辑等待该请求在途 load/put 完成后才在 `completed` 返回，避免 use-after-free。
   - **【Review修订】顺序要求**：`get_finished()`必须先把`finished_req_ids`并入`_deferred_finished_req_ids`并从`_promote_requested`移除，再做上面的放行遍历；放行遍历跳过`_deferred_finished_req_ids`里的请求。原因和时序见4.4.4节。
4. **`build_connector_worker_meta()` 上报未完成层数**：
   - 若 `_pending_load_tasks` 和 `_early_promoted_tasks` 均为空，返回 `None`。
   - 否则对两者中的每条 `req_id` 调用 `self._store().count_incomplete_layers(tasks)`，构造并返回 `KVShrinkWorkerMetadata(remaining_layers=...)`。
5. **【Review修订】清除bundle提权记录**：某条请求的加载任务全部结束后（`wait_for_layer_load()`走完最后一层，或中止清理完成），调用`self._store().forget_bundles([load_bundle_id])`（4.1.2节）。

---

### 4.6 端到端时序演练（含 `AsyncScheduler` 1 步流水线与"提权后补新请求"）

以 6000D TP=8、`Qwen3-32B`（64 层）、`load_token_budget = 64k`、`prefetch_token_budget = 128k`（`2×`）、默认 `async_scheduling=True`（`batch_queue_size = 2`）为例，追踪两种典型场景。

#### 场景 A：高并发突发（16 条 32k 满命中/95% 命中请求 R1–R16 同时到达）

| Step | Scheduler 决策 | Worker 执行与后台加载 | `P1` 窗口与 `ScratchPool` 占用 |
| --- | --- | --- | --- |
| **Step 0** (`t=0ms`) | R1, R2 进同步 `P0`（64k）；R3–R6 进预取 `P1`（128k）；R7–R16 各查库1次后返回 `(None, False)` 留队（**【Review修订】**见4.4.2节回调2第1步）。`build_connector_meta` 选 `[R3, R4]` 写入 `reqs_to_promote`（`PROMOTING`） | 提交 R1, R2（`P0`）、R3–R6（`P1`）；GPU 跑 `[R1, R2 prefill]`；`P0` 加载完后计算尾段后台已开始加载 R3。`post_forward` 放行 `finished_recving={R3, R4}`，回报 `{R3:34, R4:64, R5:64, R6:64}` | 占用 `P0 64k + P1 128k = 192k`（约 6 GiB/rank） |
| **Step 1** (`t=1ms`，超前调度) | `running=[R1, R2 decode]`；`P1` 已满（128k），R7–R16 均 O(1) 返回 `(None, False)`；`pending_promote_load=64k` 已满，`reqs_to_promote=[]` | Step 0 一结束立刻上 GPU 跑 `[R1, R2 decode]`（~20ms）；期间 `P0` 空闲，`omp_queue`/`h2d_queue` 满速继续加载 R3 与 R4 | 占用 `P1 128k`（约 4 GiB/rank） |
| **Step 2** (Step 0 返回后) | 收到 `{R3, R4}` 放行与剩余层数：R3（`17k`）+ R4（`32k`）= `49k` 排进 `running` 并释放 64k `P1` 额度；R5, R6 仍在 `P1`，R7, R8 补进 `P1` 预取（`p1=128k`）；`build_connector_meta` 选 `[R5, R6]` 写入 `reqs_to_promote` | Step 1 一结束立刻上 GPU 跑 `[R1, R2 decode + R3, R4 prefill]`；`start_load_kv` 把 R3, R4 剩余层提权到 `P0` 按层排序，并提交 R7, R8 到 `P1`；`post_forward` 放行 `{R5, R6}` | 占用 `P0 ≤49k + P1 128k ≤ 177k` |
| **Step 3+** | 稳态流水：每步 decode 期间后台持续拉取 `P1`，下一波无缝提权进 `P0`，`omp_queue` 与 GPU 双线满载、零车队回潮 | 同上 | 恒定封顶 ≤ 6 GiB/rank |

**【Review修订】新发现**：场景A按命中率100%估算时，每一波的耗时与`sync_load_budget_64k`基本相同；上表Step 3+的"双线满载"不等于TTFT有收益，见第7节问题#7。

#### 场景 B：提权后 `load_token_budget` 未满、当步补入新同步 `P0` 请求

假设 Step 0 只有 3 条请求到达（R1, R2 进同步 `P0`，R3 进 `P1` 并写入 `reqs_to_promote`）；到 Step 2 时 R3 已在后台加载完 48/64 层（剩余 16 层，口径 B 折合 `8k` token），同时新请求 R4（32k）到达：

1. Step 2 `schedule()` 先把 `READY_FOR_FORWARD` 的 R3 排进 `running`，`update_state_after_alloc(R3, ..., 0)` 仅扣减 `_step_p0_load_tokens = 8k`；此时 `_p1_states` 已空（无未提权 `P1` 请求）。
2. `schedule()` 紧接着对新到的 R4 调用 `get_num_new_matched_tokens()`：看到前方无未提权 `P1` 请求，且 `8k + 32k = 40k <= 64k`，直接返回 `(32k, False)` 让 R4 进入当步同步 `P0`。
3. Worker `start_load_kv()` 先提交 R4 的 0–63 层到 `P0`，再把 R3 剩余的 48–63 层从 `P1` 提权到 `P0` 并调用 `sort_priority_level(P0)`：0–47 层专供 R4 加载，48–63 层 R3 与 R4 按层交错加载并逐层重叠 GPU 计算。

---

## 5. Phase 2 设计：基于 Compute / Load Profiling 自动估算 `load_token_budget`

Phase 1 验证通过后，Phase 2 消除手工配置 `KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET` 的需求。

### 5.1 核心公式

将单步允许的 KV 加载耗时锚定到 vLLM 自身的单步计算预算 `max_num_batched_tokens`（由 `vllm/engine/arg_utils.py` 按 GPU 显存自动选定或由用户显式传入）：

$$\text{load\_token\_budget} = \left\lfloor \frac{T_{\text{comp}}(\text{max\_num\_batched\_tokens})}{t_{\text{load}}} \right\rfloor = \left\lfloor \text{max\_num\_batched\_tokens} \times \frac{t_{\text{comp}}}{t_{\text{load}}} \right\rfloor$$

- 物理含义：让单步外部 KV 加载时间与 vLLM 允许的单步 prefill 计算时间保持同量级（1:1 对齐），既保证逐层计算能盖住加载，又自然适配不同 GPU 算力、不同模型架构（GQA / MLA）、不同 TP 度、以及开关 QAT/IAA 压缩带来的加载速率变化。

### 5.2 两项标定口径与防坑要点

1. **加载单 token 耗时 $t_{\text{load}}$（复用 `tools/accel_auto_config.py`）**：
   - 同 socket 多 rank 并发实测每 rank 有效 H2D 带宽 $BW_{\text{h2d}}$（已有 `calibrate_dsa()`，扩展输出最终胜出后端在 KV block 尺寸下的并发有效带宽）；
   - 开启压缩时同时实测 QAT/IAA 并发解压带宽 $BW_{\text{unzip}}$（已有 `calibrate_qat()`，补充同 socket 多 rank 并发口径，避免单 rank 高估共享 QAT/内存带宽）；
   - 按层流水线瓶颈取 $BW_{\text{eff}} = \min(BW_{\text{h2d}}, BW_{\text{unzip}})$（非压缩时直接取 $BW_{\text{h2d}}$）；
   - 结合 `KVShrinkConnector.__init__()` 从 `kv_cache_config` 算出的 `bytes_per_token_per_rank` 得：
     $$t_{\text{load}} = \frac{\text{bytes\_per\_token\_per\_rank}}{BW_{\text{eff}}}$$
2. **基准计算耗时 $T_{\text{comp}}(\text{max\_num\_batched\_tokens})$（必须用 0 前缀短上下文测）**：
   - **关键防坑**：绝对不能用 32k 长上下文测 `max_num_batched_tokens` 耗时，否则长上下文 Attention 会把 $T_{\text{comp}}$ 拉长 2–3 倍，导致算出的 `load_token_budget` 虚高（例如算出 180k、单步塞入 6 条 32k 请求），车队效应回潮。
   - 正确做法：在模型加载完成后的启动探测阶段（或在独立标定步骤中），用 **0 前缀**、长度等于 `max_num_batched_tokens` 执行 2 次预热 + 3 次计时前向，取中位数作为 $T_{\text{comp}}$。
   - 参数传递遵循 `setvars.sh` 规范：标定脚本仅打印 `*_AUTO_DETECT=...`，由 `setvars.sh` 执行 `export VAR=${VAR:-${VAR_AUTO_DETECT:-}}`，保证用户显式设置始终优先。

### 5.3 现有实测数据回代验算

| 环境 | `max_num_batched_tokens` | 估算 0 前缀 $T_{\text{comp}}$ | 单 rank 每 token KV | 实测有效 $t_{\text{load}}$ | 公式产出 `load_token_budget` | 实测最优参考 |
| --- | --- | --- | --- | --- | --- | --- |
| 6000D TP=8 `Qwen3-32B` 非压缩+DSA | `8192` | ~500 ms | 32 KB | ~7.25 µs/tok (~4.4 GB/s/rank) | **~69k**（约 2 条 32k） | `sync_load_budget_64k` 综合最优 |
| L20 TP=4 `Qwen3-32B` 非压缩+DSA | `2048` | ~450–500 ms | 64 KB | ~14–16 µs/tok | **~30k–35k**（约 2 条 16k / 1 条 32k） | `sync_max_prefill_1`（32k）/ `sync_max_prefill_2`（16k）最优 |

---

## 6. 涉及文件改动清单与验证计划

### 6.1 Phase 1 改动文件（均在 `iaxl-dynamic-async`，零修改 vLLM）

| 文件 | 改动摘要 |
| --- | --- |
| `iaxl/csrc/include/task_queue.h` | 优先级精简为 `P0`/`P1`/`P2`（`NUM_PRIORITIES=3`）；**【Review修订】**`set_bundles_priority()`记录bundle已提权到的优先级、`submit()`取更紧急的一档、新增`forget_bundles()`（替换原稿的`active_priority`）；`worker_loop()`增加`P2`防饿死 |
| `iaxl/csrc/torch_ext/context.h`、`xfer.cpp`、`zip.cpp`、`torch_ext.cpp` | 新增原子 `xfer_chunks_batch_and_finish(..., priority, bundle_id, sort_key)`；**【Review修订】**`UnzipFromMemWork::execute` 把提交时的`priority`、`bundle_id`、`sort_key`原样传给`h2d_queue`；新增`task_queue_forget_bundles`；`task_queue_set_bundles_priority` 与 `task_queue_sort_priority_level` 同时作用于 `omp_queue()` 和 `h2d_queue()` |
| `iaxl/kvflow/flow.py`、`iaxl/kvstore/kvstore.py`、`iaxl/remote_pool/kvstore_remote.py` | 新增非阻塞 `count_incomplete_layers(get_results)`；**【Review修订】**新增`forget_bundles(bundle_ids)`转发 |
| `kvshrink/kvshrink_connector.py` | 实现 `KVShrinkWorkerMetadata`、`update_connector_output()`、`build_connector_worker_meta()`、三档准入状态机、Scheduler 驱动 `reqs_to_promote`、口径 B 剩余负载记账与 Worker 侧 `_promote_requested` 持久化；**【Review修订】**计算预算闸门、单步闩锁与`_known_hit_tokens`、中止竞态修复（`_finished_before_free`）、混合模型保底准入、`start_load_kv()`先提交Mamba组的层 |
| `kvshrink/async_load_config.py`、`setvars.sh` | 新增 `KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET` 与 `KVSHRINK_VLLM_KV_PREFETCH_BUDGET_RATIO`（默认 `2.0`），并明确与旧 `KVSHRINK_VLLM_KV_ASYNC_LOAD_*` 参数的共存/切换关系 |

### 6.2 Phase 1 验证矩阵

**【Review修订】新发现**：动手实现之前，先做第7节问题#7的旁证实验，用实测决定后台预取的请求何时放行。

1. **单元测试**：
   - `TaskQueue` 3 档优先级出队、提权同步到 `h2d_queue`、原子 `xfer_chunks_batch_and_finish` 不乱序；
   - `KVShrinkConnector` 调度器侧状态机纯单测：覆盖并发 1 直通 `P0`、高并发 `P0 + 2× P1 + (None, False)` 严格 FIFO、口径 B 剩余层扣减后同步补新同步 `P0`、`allocate_slots()` 失败不漏账、请求中途 `request_finished()` 清理、`KVShrinkWorkerMetadata.aggregate()` 跨 TP 取 `max`、Worker `get_finished()` 严格 At-Most-Once 放行。
   - **【Review修订】新增单测**：
     - 提权发生在某层解压执行期间时，该层随后的H2D拷贝落在`P0`；
     - `P1`任务连续不断时`P2`任务仍能按`N`个`P1`任务1次的节奏执行；
     - 请求在worker已回报`finished_recving`、调度器尚未处理时被中止：GPU KV块只经`finished_sending`归还，不触发`assert req_id in self.requests`；
     - 混合模型在`prefetch_token_budget == 0`时仍能逐条准入；
     - `P1`窗口差一点没满时命中请求不插队，每条等待中的命中请求只查库1次；
     - 命中率80%形态的请求序列下`P1`预取能启动，每步只有1条请求进入前向；
     - **【Review修订】新发现**：混合模型的`P1`请求里Mamba层先于Attention层出队（4.1.1节）。
2. **正确性门禁**：长 prompt 冷热命中日志 `externally-cached tokens > 0`、回复正确无乱码。
3. **6000D TP=8 端到端压测（同条件对比）**：
   - 基线：`sync_unlimited`、`dynamic_async_default`、`sync_load_budget_64k`（复用已测口径，输入 32k、并发 1/8/16/32/48、命中率 80%/95%/100%）；
   - 新方案对比：`budget_64k_prefetch_1x` vs `budget_64k_prefetch_2x`，同时覆盖**非压缩+DSA**与**开启 QAT 压缩+DSA**，重点检查：
     - 命中 100% 并发 8/16 是否追平或超越 `dynamic_async_default`（**【Review修订】新发现**：按第7节问题#7的分析，保持立即放行时这一项预计达不到）；
     - 命中 80% 并发 32/48 是否彻底消除 `dynamic_async_default` 的 +22% TTFT 退化；
     - 命中 95% 全并发是否优于 `sync_load_budget_64k`；
     - 默认 `IAXL_SCRATCH_POOL_SIZE_GB=8` 下并发 48 `scratch_wait_count` 是否归零。
     - **【Review修订】**命中 80% 全并发是否追平 `sync_max_prefill_1`，命中 95%、100% 是否没有因计算预算闸门退化（4.4.3节）；
     - **【Review修订】**默认 `IAXL_SCRATCH_POOL_SIZE_GB=8` 下`KVFlow._allocate()`打印`ScratchPool exhausted`回收日志的次数和每次耗时（4.2.1节）；开启QAT压缩时保存任务的积压情况（4.1.3节）。

---

## 7. 待 Review 确认的开放问题清单

以下问题希望其他 AI Reviewer 重点审视并提出反例或改进建议：

1. **命中率 80% 下"独立加载预算" vs "统一计算+加载预算"**：
   - 在 6000D TP=8 命中率 80%（单请求算 6400 token、加载 25.6k token、`max_num_batched_tokens=8192`）下，纯同步 `sync_load_budget_64k` 允许 Step 0 在 R1（6400 compute）后把 R2 切出 1792 token chunk 连同 25.6k 加载一起塞进同一步，导致 TTFT 慢于 `sync_max_prefill_1`（-28.4%）。
   - 加入有界 `P1` 预取后，R2/R3 在后台提前加载能否自然抹平这部分差距？还是在 `get_num_new_matched_tokens()` 里也应把本步尚未算完的 compute chunk 纳入预算约束（即统一预算公式 `compute_tokens + load_tokens * (t_load / t_comp) <= max_num_batched_tokens`）？
   - **【Review修订】结论**：原稿的做法抹不平这部分差距，命中率80%下`P1`预取根本不会启动。改为加载预算和计算预算各设一条闸门，不做单位换算，见4.4.3节；效果待实验验证。
2. **Step 0 立即将 Wave 1 写入 `reqs_to_promote` 是否会造成"预取未充分展开就过早提权"**：
   - 当 Step 0 本身是很短的 100% 命中 step（~250ms）且紧接着 Step 1 是 20ms decode 时，R3/R4 在 Step 0 结束即被放行、Step 2 进入前向时 R3 可能只加载完一半、R4 几乎未开始，提权进 `P0` 后仍通过逐层重叠完成（效果至少不劣于 `sync_load_budget_64k`，且多了 Step 0 尾段 + Step 1 的预加载红利）。
   - 反过来，如果改为"等 `remaining_layers == 0` 才放行"，在并发 1 或 GPU 空闲时会额外空等整个加载时长、丢失逐层重叠。需要确认"立即按预算放行 + 进前向提权 `P0`"是否存在反例（例如在混合模型或超高并发 100% 命中下是否反而应保留少量提前层数门槛）。
   - **【Review修订】前提**：立即放行必须先落实4.4.4节的中止竞态修复，否则请求中止会导致KV被覆盖和EngineCore断言失败。
   - **【Review修订】新发现**：立即放行在加载比计算慢的场景预计没有收益，见问题#7。
3. **前方有 `P1` 请求排队时，新到的冷请求（`ext_tokens == 0`）如何处理**：
   - 方案 3A（严格 FCFS）：在 `P1` 满窗时直接 `return None, False`（连 `has()` 都不查），保证冷请求不插队抢占下一个 step 的 `token_budget`。
   - 方案 3B（允许冷请求先算）：仅对有外部命中的请求受 `P1` 窗口限制，冷请求返回 `(0, False)` 直接跑纯计算。代价是每次被拦截的请求都要执行一次 SQLite `has()` 查询，且混合冷热流量下冷请求可能插队挤占热请求推迟其唤醒。
   - **【Review修订】结论**：采用方案3B，冷请求直接放行。"每次被拦截都要查库"的代价由4.4.2节回调2第1步的`_known_hit_tokens`消除：每条命中请求在等待期间只查库1次，准入前再查1次。
4. **`update_state_after_alloc()` 区分提权请求与重入请求是否绝对可靠**：
   - 当前设计假设：若 `num_external_tokens == 0` 且 `req_id in _p1_states`（`stage == "READY_FOR_FORWARD"`），则该请求正被 vLLM 排入前向。需要核对 vLLM `v0.29.0` 在 `partial_tail`、speculative decoding、structured output grammar blocking 或 `allocate_slots()` 失败重试等边界路径下，是否可能出现 `READY_FOR_FORWARD` 请求调用多次 `update_state_after_alloc()` 或跳过调用。
5. **DP > 1 与多进程共享 `KVStore` 场景**：
   - 当前每个 DP rank 有独立的 Scheduler 和 `KVShrinkConnector` 实例，本设计的所有状态均为 DP-rank-local，无跨 DP 同步问题；唯一需核查的是 `tools/accel_auto_config.py` 在 DP > 1 时 `t_load` 的并发 rank 数计算（沿用 `NUM_WORKERS` 按同 socket 划分）。
6. **Phase 2 自动标定 $T_{\text{comp}}$ 的实现落点**：
   - 是在 `tools/accel_auto_config.py` 启动 vLLM 之前单独加载/估算（代价：不想重复加载 32B 模型权重，加载一次权重需 60s+），还是在 vLLM Worker 初始化完成模型加载后、首次收到请求前（或在 vLLM `profile_run()` 阶段通过 hook）计时一次 0 前缀 `max_num_batched_tokens` 前向，并通过首次 `build_connector_worker_meta()` 回传给 Scheduler？后者几乎零额外启动开销，但需确认 vLLM `v0.29.0` 是否允许在不改源码的前提下拿到该计时（例如在首个真实或预热 step 观察前向时间，或通过 `vllm.general_plugins` 轻量包装 `profile_run`）。
7. **【Review修订】新发现：后台预取的请求何时放行（推荐选项A，做完旁证实验再定；4.4节、4.5节的规则尚未改动）**：
   - 要回答的问题：一条请求的KV缓存还在后台加载时，什么时候把请求交给GPU。选项B是"加载任务一提交就交给GPU"（现稿的立即放行），选项A是"等到GPU不用停下来等加载时才交给GPU"。
   - 背景（判断两个选项要用到的4个事实）：
     - GPU算到某一层时，只要同一步里有请求在同一层的KV缓存没加载完，GPU就停下来等（`KVShrinkConnector.wait_for_layer_load()`）。GPU一停，同一步里正在生成输出的请求也跟着停。
     - 加载通道严格先做当步GPU正在等的加载（`P0`），`P0`做完才轮到后台预取（`P1`）（`TaskQueue`是严格优先级）。
     - worker通知vLLM"请求可以调度了"叫放行。放行后要隔1步请求才进GPU，因为vLLM总是提前排好下一步（`EngineCore.step_with_batch_queue()`）。
     - 6000D TP=8上单条32000 token请求的TTFT实测247.4 ms，其中加载按7.25 µs/token折合约232 ms。
   - 用来对比的例子：6000D TP=8，R1到R4同时到达，都是32000 token、命中率100%；`load_token_budget=64000`，够2条请求；只生成输出的步按25 ms估（假设）。本条里的时序表和对比表都是源码推断，未实测。
   - **选项B：保持现稿的立即放行**
     - 做法：`P1`的加载任务刚提交，worker就放行（4.5节第3点）。本意是让GPU边算边加载。
     - 适用范围：请求要算的部分很多时（命中率80%，6400 token），边算边加载成立；请求要算的部分很少时（命中率100%，1 token），GPU没东西可算，只能停下来等加载。
     - 时序：

       | 时间 | 发生了什么 |
       | --- | --- |
       | 0–464 ms | R1、R2同步加载，GPU一直在等。加载通道被R1、R2占满，R3没有进展。 |
       | 464–490 ms | 一个只生成输出的步。R3加载了约1/10。 |
       | 490–930 ms | R3、R4已被放行，进入GPU。GPU又停约440 ms，等R3、R4剩下的加载。 |

     - 问题：R3、R4名义上走了后台预取，进GPU时却几乎没加载，GPU照样停下来等，每一波的耗时与`sync_load_budget_64k`相同。命中率95%、100%下`P1`预取预计没有收益，6.2节"命中100%并发8/16追平或超越`dynamic_async_default`"预计达不到。
     - 问题的原因：加载比计算慢时，加载通道本来就一直在忙，后台预取不增加通道容量；被放行的请求立即进入GPU，GPU照样逐层等待剩下的加载。
   - **选项A：GPU不用等加载时才放行**
     - 做法：`P1`的请求等到"GPU算完请求自己未命中部分的时间，足够把剩下的KV缓存加载完"才放行。条件满足时，GPU进到每一层都不用等。放行由worker按本地实时的剩余加载量判断。
     - 公式：`剩余加载token数 ≤ ρ × 请求未命中的token数`。`ρ`的含义是GPU算1个token的时间里加载通道能加载多少个token，取`load_token_budget / max_num_batched_tokens`，6000D上是64000 / 8192 ≈ 7.8。
     - 不同命中率下的放行时机（输入32000 token）：

       | 命中率 | 请求要算的token数 | GPU算完未命中部分的时间里能加载的token数 | 要加载的token总数 | 何时放行 |
       | --- | --- | --- | --- | --- |
       | 80% | 6400 | 约50000 | 25600 | 加载任务一提交就放行，与选项B相同 |
       | 95% | 1600 | 约12500 | 30400 | 加载完约59%再放行 |
       | 100% | 1 | 约8 | 32000 | 基本加载完才放行 |

     - 时序：

       | 时间 | 发生了什么 |
       | --- | --- |
       | 0–464 ms | R1、R2同步加载，与选项B相同。 |
       | 464–696 ms | GPU不停，连续跑只生成输出的步；R3在后台加载完，被放行。 |
       | 约770 ms | R3进GPU，不用等，出首token。 |
       | 696–928 ms | R4在后台加载完，被放行；GPU仍在连续生成输出。 |
       | 约1000 ms | R4进GPU，不用等，出首token。 |

     - 代价：实现比选项B复杂很多。4.4节的`reqs_to_promote`和`PROMOTING`状态、4.3节的口径B回传要改成worker自主放行，4.4.3节的提权条件要随之调整，`ρ`是一个新增的需要标定的量。
   - 两个选项在同一个例子下的对比：

     | 对比项 | 选项B：立即放行 | 选项A：GPU不用等加载时才放行 |
     | --- | --- | --- |
     | R3出首token | 约930 ms | 约770 ms |
     | R4出首token | 约930 ms | 约1000 ms |
     | 464 ms之后正在生成输出的请求 | 再被卡约440 ms | 不被卡 |
     | 命中率80%的请求 | 立即放行 | 立即放行，没有差别 |
     | 实现复杂度 | 按现稿实现 | 比现稿复杂很多，要重写4.4节、4.5节的放行规则 |

     选项A的主要收益是正在生成输出的请求不再被加载卡住；首token时间有快有慢，平均略好。
   - 对1.2节结论2的影响：`dynamic_async_default`在命中率100%并发8、16下最快（实测），更可能是因为每条请求加载完前16层就单独放行、放行粒度是1条请求，而不是因为利用了decode间隙（源码推断）。
   - **推荐：选项A。** 理由：选项B在命中率95%、100%下预计与`sync_load_budget_64k`效果相同，`P1`预取增加的复杂度换不来收益。
   - **先做旁证实验再定。** 选项A的收益目前只有源码推断，实现又比选项B复杂很多，所以决定之前先用现有代码拿实测数据。
     - 旁证配置（不改代码）：`KVSHRINK_VLLM_KV_ASYNC_LOAD_ENABLED=1`、`KVSHRINK_VLLM_KV_ASYNC_LOAD_LAYERS_DYNAMIC=0`、`KVSHRINK_VLLM_KV_ASYNC_LOAD_LAYERS=-1`。现有代码在旁证配置下，每条命中请求都走异步加载，全部层加载完才放行（`kvshrink/async_load_config.py`的`AsyncLoadLayerConfig.select()`返回`-1`；`KVShrinkConnector.get_finished()`对`-1`要求全部层就绪）。
     - 旁证配置与选项A的两点差别：现有代码不限制同时在后台加载的请求数（没有`P1`窗口）；现有代码在命中率80%、95%下也等全部层加载完，而选项A在命中率80%下立即放行。
     - 对比对象：`sync_unlimited`、`sync_load_budget_64k`、`dynamic_async_default`，条件与1.2节相同（6000D TP=8，输入32000 token，并发1/8/16/32/48，命中率80%/95%/100%）。基线和旁证配置在同一轮里一起跑，不直接拿1.2节的旧数据对比；每个负载点重复3次，报告均值、中位数和样本数（1.2节的数据每个点只跑了1次）。
     - 怎么判断：
       - 支持选项A：命中率100%下，旁证配置的平均TPOT和输出吞吐明显好于`sync_load_budget_64k`，平均TTFT不差于`sync_load_budget_64k`。
       - 支持"计算量大的请求不该等加载完"：命中率80%下，旁证配置的平均TTFT差于`sync_unlimited`。
       - 不支持选项A：命中率100%下三项指标都不好于`sync_load_budget_64k`；此时要重新评估`P1`预取在高命中率下是否值得做。
   - 状态：推荐选项A，等旁证实验结果出来后决定；决定之前4.4节、4.5节的规则不改。

---

## 8. TODO

1. **远端存储池`KVStoreRemote`支持拷贝优先级`xfer_priority`透传**
   - 现状：修改前的旧异步路径（按前N层异步加载）在`KVStoreRemote`（`iaxl/remote_pool/kvstore_remote.py`）和RPC协议（`iaxl/remote_pool/rpc.py`）里是支持的，因为旧路径只用到了已转发的解压优先级`priorities`、分组号`bundle_id`以及`set_bundles_priority()`/`sort_priority_level()`。
   - 缺口：阶段2给本地加载接口新增了主机到GPU拷贝优先级参数`xfer_priority`；为避免阶段2修改`rpc.py`的二进制协议格式，当前`KVStoreRemote.get()`遇到`xfer_priority != 0`会直接抛出`NotImplementedError`（旧路径默认传0不受影响）。
   - 待办：扩展`iaxl/remote_pool/rpc.py`的`pack_blocks()`/`unpack_blocks()`与`KVStoreService._xfer()`，以及`iaxl/remote_pool/kvstore_remote.py`的`KVStoreRemote._xfer()`/`get()`，把`xfer_priority`透传到远端守护进程上的`KVStoreLocal.get()`，使远端存储池模式完整支持加载预算与后台预取新路径。


# KVStore热路径优化精简重做计划

## 1.目的与状态

- 旧PR分支`perf/kvstore-hotpath-opt`（仓库`/home/pese/qiuyu/iaxl_kvstore_hotpot`）实测有性能收益，但改动量是`+1,442/-478`行、11个文件，无法review。
- 本文档记录三件事：旧PR分支每条优化是怎样改的、体量膨胀在哪里、精简重做打算怎样改。
- 状态（2026-12-15）：「重复转换与拷贝」已改代码并提交到本地开发分支（commit`b326839`），已在远程L20编译并通过测试，记录见第11节。「重复查表」已按5.2改了代码并提交到本地开发分支（commit`0f2599e`），已在远程L20编译并通过测试，记录见5.2末尾的“编译与测试记录”。两条都没有做改动前后的性能对比。其余2条只有计划，所有“估算”都没有写代码验证。
- 状态补充（2026-12-16）：「`has_and_touch`」已改代码并提交到本地开发分支，已在远程L20编译并通过测试，记录见5.3末尾的“实施记录”。只剩「`_allocate()`等待循环」只有计划。
- cuda put sync那一条仍在测试，本文档没有看。
- 状态补充（2026-12-16，晚些时候）：上一行说的cuda put sync那一条在本文档里叫「`put()`堵塞同步」，已改代码并提交到本地开发分支，已在远程L20编译并通过测试，记录见5.5。没有做端到端的性能对比。

本文档里4条优化统一用下面的名字，不用编号指代：

|名字|内容|旧PR分支对应commit|
|---|---|---|
|「重复转换与拷贝」|`KVFlow.get()`和`KVFlow.put()`每层重复过pybind11、重复拷贝字符串|`86f2056`，以及`0bd58b4`里除`Mem::put_cached`之外的部分|
|「重复查表」|读和写每层都重新查一遍`Mem`的哈希表|`2d6dfc8`，以及`0bd58b4`里的`Mem::put_cached`|
|「`has_and_touch`」|SQLite的`has`和`touch`合并成一次调用，`has`不再等后台`touch`|`a9ef49b`|
|「`_allocate()`等待循环」|`StagingPool`满载时`KVFlow._allocate()`的等待回收循环|`8557df4`|

另有一条「`put()`堵塞同步」（`KVFlow.put()`每层在主线程等GPU算完）。旧PR分支里没有这一条，只在旧仓库的开发分支上做过（commit`55b7662`），见5.5。

## 2.代码基线与分支【git核对】

- 旧PR分支`perf/kvstore-hotpath-opt`的5笔commit直接叠在`b10198b`上。`b10198b`就是PR#73自己的合入提交（`kv_pool: one staging pool per page geometry, and a CPU build that runs (#73)`，作者cocotyty，2026-12-11）。旧PR分支的全部改动都发生在PR#73之后。
- PR#73里与本计划有关的改动：
  - 删除Python写的`ScratchPool`（`iaxl/kvflow/scratch_pool.py`，79行），新增C++写的`StagingPool`（`iaxl/csrc/kv_pool/staging.cpp`，113行）。
  - `KVFlow._allocate()`的返回值从Python list改成C++对象`StagingAlloc`，并多了一个`tensor_key`参数用来查每层的`page_bytes`。`KVFlow._allocate()`里“暂存池满了就等待回收”的循环体，PR#73只改了名字，逻辑没动。
  - `KVFlow.get()`和`KVFlow.put()`新增了读取`allocation.indices`的写法：2,000个暂存页下标先从C++转成Python list，下一行再作为参数传回C++。往返转换是PR#73新引入的开销。
- 新仓库`/home/pese/qiuyu/iaxl_kvstore_hotpot_refine`的`origin/main`是`e77d9fa`（PR#77），比`b10198b`多1笔commit。PR#77只改了`examples/`下6个文件，没有碰热路径的11个文件。
- 新开发分支`perf/kvstore-hotpath-refine-dev`从上游`main`最新的一笔提交（PR#77，`e77d9fa`）切出，只在本地，未推送。

## 3.组件分工与调用链【源代码】

### 3.1 `KVStore`和`KVFlow`的分工

|组件|文件|来源|负责什么|
|---|---|---|---|
|`KVShrinkConnector`|`kvshrink/kvshrink_connector.py`|社区原有|vLLM的KV connector插件。按请求、按层调用`KVStore`|
|`KVStoreLocal`|`iaxl/kvstore/kvstore.py`（524行）|社区原有（初始提交`8019129`）|给connector用的接口。管“模型和rank”层面的事：缓存目录（模型名+rank）、层名和层顺序、前N层不压缩、调度器进程的has-only模式、管理HTTP接口、跨rank淘汰、`has()`的前缀截断、最后一层写完后提交`Record`|
|`KVStoreRemote`|`iaxl/remote_pool/kvstore_remote.py`（223行）|社区PR#12|和`KVStoreLocal`接口相同的远端外壳：把调用经RPC转给另一台机器上的daemon，daemon进程里再创建`KVStoreLocal`|
|`KVFlow`|`iaxl/kvflow/flow.py`（615行）|社区原有（初始提交`8019129`）|数据搬运引擎。持有`Mem`（DDR内存池索引）、`Record`（SQLite块索引）、`Storage`（磁盘）、`StagingPool`（CPU暂存池）和GPU stream。把“若干层+若干块下标”变成C++异步任务：写是GPU→暂存池→压缩→`Mem`，读是`Mem`→解压→暂存池→GPU。`KVFlow`不知道模型、rank、调度器|

- 设计文档原话【原文，`doc/design/iaxl.md`】：“`KVStore` owns model- and rank-local cache state. `KVFlow` converts tensor layers and block indices into asynchronous native tasks.”
- `KVStore`这个名字在`iaxl/kvstore/kvstore.py`末尾二选一：环境变量`IAXL_RDMA_ENABLE`打开时是`KVStoreRemote`，否则是`KVStoreLocal`。
- `KVFlow`全仓库只在`KVStoreLocal.__init__()`一处被创建。
- 分成两个文件的原因【源代码推断】：给connector的接口有本地、远端两种实现；数据搬运引擎只有一份，本地实现和远端daemon共用。
- 对本计划的影响：Python到C++有三层转手（`KVShrinkConnector`→`KVStoreLocal`→`KVFlow`→C++）。任何要从connector带到C++的新参数，三层都要加，`KVStoreRemote`也要加同名参数。

### 3.2 三条调用链

- 读：`KVShrinkConnector.start_load_kv()`→`KVStoreLocal.get()`（每请求1次）→`KVFlow.get()`（内部for循环64层，每层调一次C++的`Context::unzip_from_mem()`）→每层1个后台任务在`OMP-Main`线程查`Mem`并解压→`H2D`线程搬进GPU。
- 写：vLLM每算完1层调1次`KVShrinkConnector.save_kv_layer()`→`KVStoreLocal.put()`→`KVFlow.put()`（每次只带1层）→C++的`Context::zip_to_mem()`→后台任务压缩并写入`Mem`。
- 查命中：vLLM调度器→`KVShrinkConnector.get_num_new_matched_tokens()`→`KVStoreLocal.has()`→`Record`。

### 3.3 本文档用到的几个对象【源代码，来源经git核对】

|名字|来源|是什么|
|---|---|---|
|`StagingPool`|同事cocotyty的PR#73新加，C++|每个Worker进程里一块固定大小的CPU内存，切成等长的小格子（默认每格16KB，环境变量`IAXL_STAGING_SLOT_SIZE_KB`）。`StagingPool`是GPU和DDR内存池之间搬数据的中转区：读是`Mem`→解压到`StagingPool`→搬进GPU；写是GPU→搬到`StagingPool`→压缩→`Mem`|
|`StagingAlloc`|PR#73新加，C++|`StagingPool`的借用凭条。一个请求的每一层向`StagingPool`借一次格子（`StagingPool.allocate()`），借成功就得到一个`StagingAlloc`。`StagingAlloc`里只有两样：`indices`（32k请求是2,000个整数，每个整数是一个块在`StagingPool`里的起始格子编号）和`slots_per_page`（一个块占几个格子）。用途两个：告诉C++每个块的数据放在`StagingPool`的哪个位置；一层的任务完成后交给`StagingPool.release()`归还格子|
|`Context`|社区原有（初始提交`8019129`），C++|一个请求的每一层各创建一个`Context`。`Context`绑定所在层的GPU KV缓存和CPU侧存放位置，记录所在层的搬运、压缩、解压任务的完成状态。Python靠`Context`查询和等待所在层的任务|
|`Task`|社区原有（初始提交`8019129`），Python；`allocation`字段是PR#73加的|一个请求的每一层各一个`Task`，里面装着所在层的`Context`和`StagingAlloc`。`KVFlow`把还没收尾的`Task`登记在`_pending_gets`和`_pending_puts`两张表里；`KVFlow._allocate()`等待回收时扫的就是`_pending_gets`和`_pending_puts`|
|`ChunkBatch`|旧PR分支新加，C++；本计划沿用名字|一个请求里64层都相同的数据：label、2,000个哈希、2,000个GPU块下标。见5.1|

`allocation.indices`的往返转换【源代码】：基线`KVFlow.get()`和`KVFlow.put()`每层先在Python里读`StagingAlloc`的`indices`，pybind11把2,000个C++整数逐个转成Python list；下一行Python把同一个list作为参数传回C++，pybind11又把2,000个Python整数逐个转回C++数组。2,000个编号从C++出发，绕Python一圈回到C++，内容没变。

## 4.旧PR分支体量拆解【git统计】

|旧PR commit|对应内容|新增/删除（行）|膨胀的主要来源|
|---|---|---|---|
|`2d6dfc8`|「重复查表」读路径|+412/-197|`Mem`分组内层容器从哈希表换成数组、原有类型挪进`detail`命名空间、`put_one_unlocked`拆成4个函数|
|`86f2056`|「重复转换与拷贝」读路径|+355/-70|批量入口`unzip_from_mem_batch`、6个手写CPython提取函数、Python侧攒批|
|`0bd58b4`|「重复转换与拷贝」写路径+「重复查表」写路径|+371/-64|批量入口`put_to_mem_batch`、`Mem::put_cached`（+115）|
|`a9ef49b`|「`has_and_touch`」|+237/-136|只读连接、预编译语句、顺带重写`is_persisted`和`submit`|
|`8557df4`|「`_allocate()`等待循环」|+68/-12|新写一份回收扫描`_release_completed_tasks()`|

5笔commit的净差异是`+1,442/-478`。

## 5.逐条：旧PR分支怎样改，打算怎样改

### 5.1「重复转换与拷贝」（第一个动手）

#### 基线里一个请求发生了什么

以32k输入的请求为例：2,000个块，每个块有一个64字符的哈希，模型64层。

读路径【源代码】：
- `KVFlow.get()`里的for循环跑64次，每次调一次`Context::unzip_from_mem()`（社区原有，给一层提交一个后台解压任务）。
- 每次循环都把三份数据从Python交给C++：2,000个哈希字符串、2,000个GPU块下标、2,000个暂存页下标。
- Python的list交给C++时，pybind11（Python调用C++的绑定库）要把元素逐个转成C++对象。同样的2,000个哈希字符串，64层转了64遍。
- C++收到后，为了交给后台线程，把2,000个字符串再深拷贝一份放进任务对象。64层又拷贝64遍。
- 2,000个暂存页下标本来就是C++的`StagingPool`分配出来的C++数组。`KVFlow.get()`读`allocation.indices`时C++数组被转成Python list，下一行又作为参数传回C++转回数组。
- 【实测，旧总结文档表3-1，单请求，开启压缩】`KVStore.get()`提交共19.44ms，其中pybind11转换12.56ms、C++拷贝字符串和下标4.73ms，两项合计17.29ms，占89%。

写路径【源代码】：
- 64次循环不在IAXL代码里：vLLM每算完1层调1次`KVShrinkConnector.save_kv_layer()`，一路调到`KVFlow.put()`，每次只带1层。
- 每次`KVFlow.put()`同样把2,000个哈希和两份2,000个下标转一遍，并且在Python主线程把2,000个哈希逐个拼成`label:哈希:层名`的完整标签字符串。
- 每次`KVShrinkConnector.save_kv_layer()`还重新调一次`ReqMeta.for_group()`过滤块列表。
- 【实测，旧总结文档优化3表】64次单层`put`主线程提交72.62ms；`ReqMeta.for_group()`调64次6.68ms。

浪费的根源：label、2,000个哈希、2,000个GPU块下标在同一个请求的64层里完全相同，却被转换和拷贝了64遍。

#### 旧PR分支怎样改【源代码】

- 新增C++对象`ChunkBatch`保存label、2,000个哈希、2,000个GPU块下标，由Python一次转入。
- 新增两个批量入口`unzip_from_mem_batch`和`put_to_mem_batch`，一次收下多层的`Context`列表、暂存页、优先级，在C++里循环提交。
- `KVFlow.get()`和`KVFlow.put()`仍然逐层创建`Context`、逐层申请暂存页，结果攒进`_GetBatch`/`_PutBatch`，最后一次调批量入口。攒到一半暂存池满了，已攒的层没提交就不会完成、不会归还暂存页，所以又加了“先把半批提交出去再等”的逻辑。
- 绑定文件新增6个手写的CPython列表提取函数（约125行），替代pybind11自带转换。
- 写路径每次只有1层，批量入口对写路径没有作用。

#### 打算怎样改

一句话：同一个请求里64层都相同的数据，只从Python转给C++一次，放进一个C++小对象；之后每层只把小对象的引用交给C++。循环留在Python，结构和基线一样。

1. 新增C++小对象`ChunkBatch`（名字沿用旧PR分支），只有三个字段：label、2,000个哈希、2,000个GPU块下标。Python在循环开始前创建1次，用pybind11自带转换，不手写提取函数。
2. `Context::unzip_from_mem()`和`Context::zip_to_mem()`两个社区原有入口只换参数，不新增入口：原来收“哈希列表+GPU块下标列表+暂存页下标列表”，改成收“`ChunkBatch`+`StagingAlloc`对象”。`StagingAlloc`对象直接传给C++，Python不再读`allocation.indices`。同一个请求、同一个层组内各层的后台任务共同引用同一个`ChunkBatch`（纯注意力模型`Qwen3-32B`只有1个层组，就是64个后台任务共用1个`ChunkBatch`），不再各存一份2,000个字符串。
3. `KVFlow.get()`和`KVFlow.put()`的for循环、暂存页申请、在途任务登记都和基线一样，只是循环前多一行创建`ChunkBatch`，循环内的调用换参数。
4. 写路径的64次`KVFlow.put()`是vLLM分64次调进来的，必须有地方在64次调用之间保管`ChunkBatch`。由`KVShrinkConnector`保管：`save_kv_layer()`第一次遇到某个（请求，层组）时创建`ChunkBatch`，连同`ReqMeta.for_group()`的过滤结果一起记下，后面63层直接取用；`wait_for_save()`清空。`ChunkBatch`经`KVStoreLocal.put()`透传到`KVFlow.put()`。旧PR分支在保管这一部分的做法相同，保留。
5. 写路径在Python主线程拼2,000个完整标签字符串的那一行，挪到后台任务里执行（移动1行）。

旧PR分支做了、本计划不做的：
- 不新增批量入口`unzip_from_mem_batch`、`put_to_mem_batch`和配套的批量参数校验。
- 不新增`_GetBatch`、`_PutBatch`和半批提交。
- 不手写6个CPython列表提取函数。
- 不新增`xfer_chunks_batch_shared`。
- 不改`ReqMeta.for_group()`的写法，不改`KVStoreLocal.get()`里的`sort_keys`，不改`KVStoreLocal.put()`里的`list.index()`。

#### 含mamba层的混合模型

`ChunkBatch`的粒度是（请求，层组），不是（请求）。层组是vLLM的KV cache group，`KVShrinkConnector.groups`（社区原有）每个层组记一项，注意力层和mamba层在不同层组。

- 【实测，旧GSM8K服务日志】`Qwen3.8-27B`是混合模型：64层里48层是mamba层。`Qwen3-32B`是纯注意力模型：64层，0层mamba。
- 【源代码】同一个请求在不同层组里，`ChunkBatch`的三个字段都不同：
  - label：注意力层组用`kv`，mamba层组用`mamba`。
  - GPU块下标：`ReqMeta.block_ids`给每个层组各存一张块表。
  - 哈希列表：`ReqMeta.for_group()`丢掉块下标为0的块。注意力层组传全部块；mamba层组每个请求每步最多传1个块（块边界上保存的状态）。
- 【源代码】同一个层组内各层共用同一份块下标和哈希，是基线已有的前提：基线`KVFlow.get()`和`KVFlow.put()`本来就用一份`chunk_indices`、一份`chunk_labels`配多个层。
- 计划里三处都已经按层组：
  - 读：`KVShrinkConnector.start_load_kv()`对每个层组调一次`KVStoreLocal.get()`；`ChunkBatch`在`KVFlow.get()`里创建，所以每个（请求，层组）一个。
  - 写注意力层：`KVShrinkConnector.save_kv_layer()`按（请求，层组）保管`ChunkBatch`。
  - 写mamba层：mamba层没有逐层保存回调，`KVShrinkConnector.wait_for_save()`对每个mamba层组调一次`KVStoreLocal.put()`，一次带上层组内全部mamba层；`KVFlow.put()`没收到`ChunkBatch`就自己创建一个，层组内各层共用。
- mamba层组每次最多1个块，省下的转换很少；收益主要在注意力层组【源代码推断】。
- 旧PR分支用的也是（请求，层组）粒度，在`Qwen3.8-27B`上通过了GSM8K双pass【实测，旧总结文档表6-1】。新实现还没写，没有在混合模型上测过。

#### 和“把循环搬进C++”的差别

- 相同点：2,000个哈希只过一次Python→C++边界。
- 不同点：64次循环留在Python。理由：
  1. 循环本身不贵。旧PR分支优化后仍在Python里逐层创建`Context`、逐层申请暂存页，两项64次合计0.60ms【实测，旧总结文档表3-1：0.38ms+0.22ms】。贵的是每次循环重复转换2,000个字符串。
  2. 循环体里“暂存池满了就等待回收”（`KVFlow._allocate()`）和在途任务登记都在Python。把循环搬进C++，要么把等待回收和任务登记也搬进C++，要么C++申请失败后退回Python再续上；后一种就是旧PR分支的半批提交。
  3. 写路径的64次循环在vLLM里，IAXL搬不动，写路径只能用“传`ChunkBatch`”。读路径如果另做一套“循环搬进C++”，就有两套机制。

#### 改动量【估算，未写代码】

|文件|估算新增/删除（行）|改什么|
|---|---|---|
|`iaxl/csrc/torch_ext/context.h`|+12/-9|新增`ChunkBatch`结构；`unzip_from_mem`、`zip_to_mem`换参数|
|`iaxl/csrc/torch_ext/zip.cpp`|+30/-28|后台任务改为引用`ChunkBatch`；两个入口的函数体换参数；拼完整标签移到后台任务|
|`iaxl/csrc/torch_ext/torch_ext.cpp`|+22/-5|`ChunkBatch`的Python绑定；D2H拷贝入口`xfer_chunks_batch`加一个收`ChunkBatch`+`StagingAlloc`的重载；两个入口的参数声明|
|`iaxl/kvflow/flow.py`|+20/-15|`KVFlow.get()`、`KVFlow.put()`循环前创建`ChunkBatch`，调用换参数|
|`iaxl/kvstore/kvstore.py`|+12/-0|新增`prepare_put_batch()`；`put()`多一个透传参数|
|`iaxl/remote_pool/kvstore_remote.py`|+4/-1|同名接口，保持两种`KVStore`接口一致|
|`kvshrink/kvshrink_connector.py`|+24/-6|`save_kv_layer()`保管`ChunkBatch`和过滤结果，`wait_for_save()`清空|
|合计|约+125/-65|旧PR分支同一部分约+607/-134|

`iaxl/csrc/torch_ext/xfer.cpp`和`Mem`的两个文件在「重复转换与拷贝」里不改。

#### 预期效果【源代码推断，需要重测】

- 读路径`KVStore.get()`主线程提交：预计和旧PR分支的1.65ms同一量级（1.5–2.5ms）。依据：2,000个字符串只转1次约0.2ms（基线64层共12.56ms，折合每层约0.2ms）；其余是64次小参数调用。
- 写路径主线程提交：预计和旧PR分支的5.85ms同一量级。
- 写路径后台线程：每层仍要拼2,000个完整标签，并在`Mem::put()`里逐个解析、查表。后台这部分开销留给「重复查表」解决。

#### 实施记录（2026-12-15，分支`perf/kvstore-hotpath-refine-dev`，已提交到本地，未推送）

2026-12-16补充：本小节记录的是第一次提交时的状态。之后接口又改过（`SaveGroup`已删除，`put()`改为只收`PutBatch`等），现状以第13节为准；编译与测试记录见第11节和第13节。

状态：代码已改；没有编译，没有运行任何测试。C++能否编译通过、行为是否正确、性能是否达到预期，都还没有验证。验证脚本已写好（`tests/hotpath_refine_dev/`下的`sync_to_l20.sh`、`run_verify_l20.sh`、`test_chunk_batch.py`），还没有运行过。

实际改动量【git统计】：7个文件，`+109/-54`行。

|文件|实际新增/删除（行）|改了什么|
|---|---|---|
|`iaxl/csrc/torch_ext/context.h`|+11/-7|新增`ChunkBatch`结构（`label`、`chunk_labels`、`chunk_indices`三个字段）；`Context::zip_to_mem()`、`Context::unzip_from_mem()`改为接收`ChunkBatch`和`StagingAlloc`指针|
|`iaxl/csrc/torch_ext/zip.cpp`|+29/-26|后台解压任务`UnzipFromMemWork`不再自己存label、哈希、GPU块下标，改为引用`ChunkBatch`；写路径拼完整标签从提交线程移到后台任务|
|`iaxl/csrc/torch_ext/torch_ext.cpp`|+18/-4|`ChunkBatch`的Python绑定（pybind11自带转换）；`xfer_chunks_batch`加一个接收`ChunkBatch`+`StagingAlloc`的重载；两个入口的参数声明，`batch`参数禁止传None|
|`iaxl/kvflow/flow.py`|+15/-12|`KVFlow.get()`循环前创建`ChunkBatch`；`KVFlow.put()`多一个可选参数`chunk_batch`，没传就自己创建；两处都不再读`allocation.indices`|
|`iaxl/kvstore/kvstore.py`|+11/-0|新增`KVStoreLocal.prepare_put_batch()`；`KVStoreLocal.put()`多一个透传参数`chunk_batch`|
|`iaxl/remote_pool/kvstore_remote.py`|+4/-1|`KVStoreRemote`加同名的`prepare_put_batch()`（返回None）和`chunk_batch`参数（忽略）|
|`kvshrink/kvshrink_connector.py`|+21/-4|新增dataclass `SaveGroup`；`save_kv_layer()`按（请求，层组）保管`ReqMeta.for_group()`的结果和`ChunkBatch`；`wait_for_save()`清空|

和计划的出入：
- 没有改`iaxl/csrc/torch_ext/xfer.cpp`；D2H拷贝的新重载只在绑定文件里，内部调用社区原有的`Context::xfer_chunks_batch()`。
- 没有在`KVFlow`上加创建`ChunkBatch`的方法，`KVFlow`和`KVStoreLocal`直接构造`ChunkBatch`。
- 没有新增任何代码注释；`KVFlow.put()`的docstring加了一行`chunk_batch`参数说明。

`SaveGroup`什么时候清空【源代码】：
- `KVShrinkConnector.save_kv_layer()`把每个（请求，层组）的块列表和`ChunkBatch`记在`SaveGroup`里，只在`KVShrinkConnector.wait_for_save()`里清空。`wait_for_save()`是vLLM的回调：一次模型前向结束后vLLM调用，通知connector“本次前向的保存可以收尾了”。
- 清空依赖vLLM每次前向结束都调`wait_for_save()`。已核对两个版本都满足：容器`iaxl-e2e-opt12-qiuyu`里实际安装的vLLM 0.29.0，和工作区里的vllm-0.33.0源码。
- 社区原有代码已经有同样的依赖：mamba层的保存就是在`wait_for_save()`里提交的。
- 如果某个vLLM版本在两次前向之间不调`wait_for_save()`，同一个请求下一步会拿到上一步的块列表，存错数据。
- 旧PR分支另外加了一道保护，本次没有加。保护的内容：调度器每一步给Worker发一张“任务单”（代码里叫`KVShrinkConnectorMetadata`，社区原有，由调度器侧的`KVShrinkConnector.build_connector_meta()`每一步新建一个，写着本步哪些请求要加载哪些块、哪些请求要保存哪些块）；`save_kv_layer()`发现手里的任务单换了一张，就先把记下的`SaveGroup`清空。不加的理由：两个vLLM版本都已核对，mamba层保存已有同样依赖。

### 5.2「重复查表」

旧PR分支把三件事混在「重复查表」读路径那一笔提交（`2d6dfc8`）里【源代码】：
1. 加请求级缓存`Mem::LookupCache`：第0层查到的2,000个分组指针记下来，第1–63层直接用。约110行。
2. 防止缓存的指针在分组被淘汰后悬空：`Mem`主表从“直接存分组”改成“存分组的共享指针”，分组加`evicted`标记，4个删除点各加约5行清理。
3. 把分组内部“层名→数据”的字符串哈希表换成整数槽位数组，为此新增全局“层名↔槽位”映射和两个增量计数，`has`、淘汰、持久化、统计等约10个原有函数跟着改。

另有两项纯噪音：原有类型挪进`detail`命名空间（49行新增只是加前缀）；`put_one_unlocked`拆成4个辅助函数（约80行移动）。

打算怎样改：
- 只做第1件事，`Mem`的分组和主表结构不动。
- 防悬空改用“删除计数器”：`Mem`加1个整数，任何分组被删除时加一（4个删除点各1行）；`LookupCache`记下填充时的计数值；每层使用缓存前在`Mem`锁内比较，计数没变就直接用指针，变了就整批重查一次。
- 依据【源代码】：`Mem`主表是节点式哈希表，分组地址在插入和扩容时不变，只有删除才失效；社区原有的LRU链表已经依赖同一性质。
- 代价：淘汰发生时在途请求多查一轮，约0.9ms（55ms÷64层【实测推算】）。淘汰默认每30秒检查一次（`IAXL_DDR_POOL_EVICT_INTERVAL_S`默认30【源代码】）。
- 写路径同理：第0层“找到或新建分组”并记下指针，后面各层直接写。
- 分组内层换数组：不做（2026-12-15用户决定：分组里的小表不到100项，没必要）。128,000次在分组小表里按层名查找保留；实测`Mem::get()`时把这部分剩余耗时一并报出。

#### 实施记录（2026-12-15，分支`perf/kvstore-hotpath-refine-dev`，已提交到本地commit`0f2599e`，未推送）

状态：代码已改，已在远程L20编译并通过测试，见本节末尾的“编译与测试记录”。没有做改动前后的性能对比。

`Mem::get()`读一层时对每个块做三个动作：「找分组」（检查块哈希、拼`label:块哈希`、查外层大表）、「找层数据」（在分组小表里按层名查）、「更新LRU」（把分组挪到LRU队尾，命中计数加一）。本次只让第1–63层跳过「找分组」，「找层数据」和「更新LRU」不变。

实际改动量【git统计】：产品代码4个文件`+152/-33`行，C++单测1个文件`+68/-0`行，Python 0行。

|文件|实际新增/删除（行）|改了什么|
|---|---|---|
|`iaxl/csrc/include/kv_pool.h`|+16/-1|新增结构`LookupCache`（一个块列表对应的分组地址，加填写时的版本号）；`Mem::get(label, 层名, 块哈希列表)`加可选参数`lookup_cache`；新增和读对称的`Mem::put(label, 层名, 块哈希列表, 数据)`|
|`iaxl/csrc/kv_pool/mem.cpp`|+130/-27|版本号`epoch_`（2026-12-16改名为`groups_version_`，见12.3；全进程不重复，4个删除点各1行换新值）；读入口在版本号相同时直接用记下的分组地址；新的写入口；单块读函数`get_one_unlocked`、单块写函数`put_one_unlocked`各加一个“分组已知”的入口，原函数体留在原位；`EntryGroup`移出匿名命名空间（移动2行），供头文件前置声明|
|`iaxl/csrc/torch_ext/context.h`|+1/-0|`ChunkBatch`加字段`lookup_cache`|
|`iaxl/csrc/torch_ext/zip.cpp`|+5/-5|后台解压任务调`Mem::get()`、后台压缩任务调`Mem::put()`时传`ChunkBatch`里的`lookup_cache`；写路径不再拼2,000个完整标签|
|`iaxl/csrc/test/kv_pool_test.cpp`|+68/-0|新增一组用例：带`LookupCache`写3层、读3层，结果和不带`LookupCache`相同；命中计数不变；另一个`Mem`不复用；删除分组后重新「找分组」；有分组缺失的`LookupCache`不复用；`clear()`后全部未命中|

规则【源代码】：
- 分组地址只在分组被删除时失效。4个删除点：`evict_labels`（按名单淘汰）、`evict_unlocked`（按容量淘汰）、`remove_unlocked`（单个删除）、`clear`（清空）。
- 一个块列表的分组全部在内存里，`LookupCache`才可复用；有1个分组缺失就把`LookupCache`的版本号记成0，下一层重新「找分组」。
- `LookupCache`只在`Mem`的锁内读写。

和计划的出入：
- 产品代码估算`+145/-40`行，实际`+152/-33`行。
- `kv_pool::make_chunk_labels()`（社区原有，拼完整标签）改完后没有调用方，当时没有删；2026-12-16已删，见12.3。
- 本节的表是「重复查表」第一次提交时的状态。2026-12-16又做了清理和改名（`Mem`只留一个`put`，`epoch`一组名字改为`groups_version`），现状以12.3为准。

#### 编译与测试记录（2026-12-15，远程L20）【实测】

环境和步骤同第11节：远程`qiuyu@10.239.23.130`，容器`iaxl-refine-qiuyu`，GPU 0和GPU 1，`TP=2`，`QAT device` 0和1，脚本`tests/hotpath_refine_dev/run_verify_l20.sh`。被测代码和commit`0f2599e`一致：两边`git diff`的md5都是`f3fb0e1d02c8e954856bd9daa4be6117`。

|测试|结果|
|---|---|
|编译（README的命令`pip install -e . --verbose --no-build-isolation`）|通过，39秒，`build.log`里0行编译错误|
|C++单测`iaxl/csrc/test/kv_pool_test.cpp`|36项检查全部通过，包含新增的9项|
|仓库自带Python单测`tests/iaxl_unittest.py`|2个用例通过|
|`tests/hotpath_refine_dev/test_chunk_batch.py`，QAT+IAA压缩、Intel DSA拷贝|5个用例通过|
|`tests/hotpath_refine_dev/test_chunk_batch.py`，关闭压缩、CUDA拷贝|5个用例通过|
|仓库自带基准`kvstore_benchmark.sh --ranks 2 --data-source mock`|2个rank的数据回读校验都通过；PUT 19.269GiB/s、GET 15.002GiB/s（单次运行，没有基线，不是性能结论）|
|端到端：`Qwen3-32B`，两个相同的长输入请求|输入7,081 tokens；第一个请求命中0 tokens（3456.41ms），第二个请求命中7,072 tokens（567.93ms）；两次都回答`NEON-DRAGON-7421`，无乱码|

- 端到端服务日志`e2e_serve.log`里`ERROR`、`IAXL check failed`、`Traceback`、`cache miss on unzip`、`StagingPool exhausted`各0行。
- 测试结束后vLLM已停，GPU 0和GPU 1显存0MiB。
- 没有覆盖：端到端运行中发生淘汰（删除分组后重新「找分组」只有C++单测覆盖）；含mamba层的混合模型；CPU推理的原地模式；`KVStoreRemote`；改动前后的性能对比。

```text
remote_results: /home/qiuyu/iaxl_kvstore_hotpot_refine/tests/hotpath_refine_dev/results/verify_l20_20261215_184734
remote_log: /home/qiuyu/iaxl_kvstore_hotpot_refine/tests/hotpath_refine_dev/results/verify_l20_20261215_184734/verify.log
```

### 5.3「`has_and_touch`」

旧总结文档里7.40ms→2.29ms的收益来自三件事，只有第1件是“调用处改改”：
1. 合并调用：省1次pybind11转换，只`touch`命中块。量级零点几毫秒【源代码推断】。
2. `has`不再等后台`touch`：基线里`has`和后台`touch`共用一条SQLite连接，`has`开头必须等上一请求的`touch`事务写完【源代码】。基线单独`has`是3.54ms，背靠背`has`+`touch`是7.40ms【实测】，多出的约3.9ms主要是等待【源代码推断，旧总结文档没有单独拆】。要让`has`不等`touch`，必须给`has`单开一条只读连接（SQLite WAL模式支持一写多读）。改动在`Record`内部，不在调用处。
3. 查询方式：基线每次拼一条带900个问号的`IN(...)`语句并现场编译；改成预编译单行点查后，单独`has`从3.54ms降到1.87ms【实测】。

旧PR分支多余的部分【源代码】：重写了与优化无关的`is_persisted`和`submit`；`submit`、`touch`、`has`的绑定换成手写提取；用原子计数+守卫+try/catch判断“是否要等写入”。

打算怎样改：三件事都保留，各自最小实现，`is_persisted`和`submit`不动；“是否要等写入”改成更简单的规则：查询前只等`submit`，不等`touch`。预计`Record`源文件改动减半【估算】。

#### 实施记录（2026-12-16，分支`perf/kvstore-hotpath-refine-dev`，已提交到本地）

状态：代码已改，已在远程L20编译并通过测试。

基线里调度器每个新请求先`Record.has()`再`Record.touch()`，有三处浪费，本次全部去掉：

|名字|浪费在哪|怎样去掉|
|---|---|---|
|「重复转换」|同样的2,000个块哈希从Python交给C++两次，拼键两次，加锁两次；不存在的块也各执行一次UPDATE|新增`Record::has_and_touch()`：加一次锁，拼一次键，查完只把存在的块交给后台线程`TZ-REC`刷新|
|「查询等刷新」|`has`第一行要等后台线程把任务全部做完，调度器进程里等的就是上一个请求的刷新|查询改走单独的只读连接；`has`只在有还没等过的`submit`时才等|
|「现编SQL」|`has`每次拼3条带几百个问号的SQL并现场编译，查到的键还要进一次临时集合|改成一条预编译的单块查询，在一个读事务里执行2,000次|

实际改动量【git统计】：产品代码5个文件`+113/-83`行（估算是约`+103/-75`行）。

|文件|实际新增/删除（行）|改了什么|
|---|---|---|
|`iaxl/csrc/kv_pool/record.cpp`|+90/-69|新增`has_and_touch`；新增只读连接`read_db_`和预编译的单块查询`has_stmt_`；查询部分改成内部函数`has_locked`；`touch`的函数体改成内部函数`touch_locked`；新增布尔成员`unsynced_submit_`；删除`Record::touch`|
|`iaxl/csrc/include/kv_pool.h`|+3/-2|声明`has_and_touch`，删除`touch`的声明|
|`iaxl/csrc/torch_ext/torch_ext.cpp`|+11/-10|Python绑定：新增`has_and_touch`，删除`touch`；`has`的说明文字改为“只等`submit`”|
|`iaxl/kvflow/flow.py`|+6/-0|`KVFlow.has_and_touch()`，写法和旁边的`KVFlow.has()`一样|
|`iaxl/kvstore/kvstore.py`|+3/-2|has-only模式（调度器进程）调一次`has_and_touch`，代替原来的`has`加`touch`|

规则【源代码】：
- `has`和`has_and_touch`都是“加锁、调`has_locked`”；`has_and_touch`再把存在的块交给`touch_locked`。查和刷新在`Record`的同一次加锁里完成。
- `has_locked`只在`unsynced_submit_`为真时等后台线程。`submit`把`unsynced_submit_`置为真，“全部等完”的函数`sync_locked`置为假。调度器进程从不`submit`，所以调度器的查询不再等刷新；Worker进程和远端daemon里`submit`之后的`has`照旧等。
- 淘汰（`Record::evict`）照旧先等所有刷新做完再挑名单，租约保护不变。
- `KVStoreLocal`里的Python锁`_evict_cond`不动。
- `Record::touch`删除（2026-12-16用户决定）：合并后没有调用方。

旧PR分支做了、本次没做：重写`is_persisted`和`submit`；绑定换成手写提取；原子计数器加守卫对象加try/catch；`touch`和`is_persisted`的SQL改预编译；前缀截断从numpy改成纯Python。

编译与测试（远程L20，环境同第11节，脚本`tests/hotpath_refine_dev/run_verify_l20.sh`）【实测】：

- 完整运行一次，被测的是删除`Record::touch`之前的代码，用时3分27秒，全部通过。
- 删除`Record::touch`之后重跑，跑到端到端之前被停掉（用户决定：只删了一个没有调用方的函数，不必重跑整套）。端到端之前的各步全部通过，被测代码和提交的代码一致（测试时远程和本地`git diff`的md5都是`5972fa467f27b121a082895930577aad`，之后本地只改了本文档）。

|测试|删除`Record::touch`之前的代码|删除之后的代码|
|---|---|---|
|编译（README的命令）|通过|通过|
|C++单测`iaxl/csrc/test/kv_pool_test.cpp`|36项检查通过|36项检查通过|
|`tests/hotpath_refine_dev/test_record_has_and_touch.py`|7个用例通过|7个用例通过|
|仓库自带Python单测`tests/iaxl_unittest.py`|2个用例通过|2个用例通过|
|`tests/hotpath_refine_dev/test_chunk_batch.py`，两种配置|各5个用例通过|各5个用例通过|
|仓库自带基准`kvstore_benchmark.sh --ranks 2 --data-source mock`|数据回读校验通过|数据回读校验通过|
|端到端：`Qwen3-32B`，两个相同的长输入请求|输入7,081 tokens；第二个请求命中7,072 tokens（3416.89ms→561.17ms）；两次都回答`NEON-DRAGON-7421`；服务日志0行`ERROR`|没有重跑|
|端到端：第二个请求之后调度器的`chunks.db`|共442行，第二个请求开始后被刷新442行，等于命中的442个块|没有重跑|

`test_record_has_and_touch.py`的7个用例：结果和`has`一致；`has`不改变淘汰顺序；`has_and_touch`改变淘汰顺序；不存在的块不刷新也不新建；`submit`后不等待也能查到；`has`不等刷新；另一个进程`submit`的块能查到。

`Record`微基准【实测】：`tests/hotpath_refine_dev/bench_record_has.cpp`，同一台机器上把上游`main`的`record.cpp`和改完的`record.cpp`各编译一份。配置：L20，绑定CPU 0–15，`chunks.db`里10万行，每次2,000个块，连续10次，计时前有一遍不计时的预热。只测C++这一层，不含Python到C++的转换。单元格是平均/中位数（ms）：

|测法|代码|命中100%|命中80%|命中0%|
|---|---|---|---|---|
|查加刷新，一个接一个|上游`main`（`has`加`touch`）|9.407/9.928|10.713/10.960|8.497/8.686|
|查加刷新，一个接一个|改完（`has_and_touch`）|2.480/2.202|4.785/4.720|2.837/2.707|
|只查|上游`main`|6.011/5.580|3.683/3.595|3.102/3.099|
|只查|改完|4.245/4.025|2.683/2.635|2.203/2.177|

- 上表是删除`Record::touch`之后那次运行的数据。删除之前那次运行（微基准当时没有预热）的“查加刷新”：上游`main`是10.765/11.384、12.663/13.043、10.063/10.219，改完是4.480/4.941、4.233/4.545、2.767/2.664。
- 两次运行的数字波动大，只能看量级：查加刷新在上游`main`是8.5–12.7ms，改完是2.5–4.8ms。
- “只查、命中100%”在两份代码里都比命中80%高，加了预热仍然如此，原因不明【不确定】。

没有覆盖：
- 删除`Record::touch`之后的代码没有重跑端到端。
- 含Python到C++转换的耗时对比；端到端的性能对比。
- 含mamba层的混合模型（调度器对label`mamba`再查一次）；远端存储`KVStoreRemote`；端到端运行中发生淘汰。
- 社区的`iaxl/csrc/test/record_test.cpp`没有运行。没有任何编译脚本引用这个文件；文件里用了带冒号的块哈希，而现在的代码遇到带冒号的块哈希会直接中止，所以很可能已经跑不过【源代码推断】。

验证脚本的一个漏洞【实测】：`run_verify_l20.sh`在vLLM启动到一半被停时，只杀掉vLLM主进程，子进程（`VLLM::EngineCore`等）会留在容器里。2026-12-16那次已手动清理，脚本没有修。

```text
full_run_before_deletion: /home/qiuyu/iaxl_kvstore_hotpot_refine/tests/hotpath_refine_dev/results/verify_l20_20261216_150501
stopped_run_after_deletion: /home/qiuyu/iaxl_kvstore_hotpot_refine/tests/hotpath_refine_dev/results/verify_l20_20261216_150936
```

### 5.4「`_allocate()`等待循环」

`KVFlow._allocate()`在干什么【源代码】：
- 读写任务的每一层都要向`StagingPool`（固定大小的CPU暂存区）借暂存页，任务完成并被收尾后才归还。
- `StagingPool`借空时，`KVFlow._allocate()`在Worker的Python主线程原地打转：扫一遍在途任务→给已完成的任务收尾并归还暂存页→再申请一次，直到成功。
- 基线每圈给每个在途任务包一个单元素临时字典，再调带性能埋点的`put_wait()`/`get_wait()`；不管本圈有没有归还暂存页都重新申请。
- 旧PR分支新写`_release_completed_tasks()`直接扫在途任务表并计数，只有确实归还了才重新申请；另加每层`page_bytes`的字典缓存。

结论：「`_allocate()`等待循环」保留在重做范围内，并且必须用能触发等待的配置来验证。

已有证据【实测，读已有日志】：
- 旧端到端三方对比（`Qwen3-32B`，`TP=8`，32k输入，`IAXL_STAGING_POOL_SIZE_GB=48`，每个rank各48GB）的8个正式计时窗口里`scratch_wait_count`都是0。
- 同一次运行的预热阶段（`prewarm: hit 100, 64 prompts, concurrency 32`，约32个命中31,984 tokens的请求同时加载）触发了等待，服务日志里有`StagingPool exhausted: waited`告警：

|代码版本|告警条数（8个rank合计）|等待合计（ms）|单次等待平均/中位数/最大（ms）|平均轮数|告警时间范围|
|---|---|---|---|---|---|
|`kvshrink-origin-main`（基线，上游PR#73的合入提交`b10198b`）|952|879.3|0.924/0.911/1.478|2.0|09:35:38.633–09:35:39.040|
|`kvshrink-opt-all`（当时`KVFlow._allocate()`仍带`time.sleep()`）|2,455|2,295.5|0.935/0.936/1.548|2.4|09:48:43.195–09:48:43.675|

- 告警只在等待超过1轮时才打印，所以表里的条数是下限。
- 两行不能当性能对比用：预热阶段不在计时窗口内，两边代码不同，`kvshrink-opt-all`当时还带`time.sleep()`。
- 压测脚本`kvshrink-benchmark.sh`里的注释【原文】：“At 16 GB (TP=8, 100k, 32 simultaneous hit-100 loads) each rank waited ~3 s in total against a ~27 s mean TTFT.”
- 48GB的`StagingPool`为什么在32个请求同时加载时不够用，没有核实【不确定】。

旧PR分支在「`_allocate()`等待循环」上的两个问题：
1. 旧总结文档的-16.9%是带`time.sleep()`退避的旧版本测的。`time.sleep()`已删，最终代码没有在满载下重测【原文】。
2. `_release_completed_tasks()`把`put_wait()`/`get_wait()`的收尾逻辑又抄了一份，以后改收尾要改两处【源代码】。

验证办法（脚本和参数先对齐，再由用户决定是否运行）：
- 微基准：旧开发分支已有`bench_hotspots_123.py`的`HOTSPOT 3`（`IAXL_STAGING_POOL_SIZE_GB=0.25`，64层×2,000块的`get`），在最终代码上对比基线和新实现。
- 端到端：把`IAXL_STAGING_POOL_SIZE_GB`调小到正式计时窗口内也会触发等待，报`scratch_wait_count`、等待合计、TTFT平均值和中位数。

具体怎样改，等「重复转换与拷贝」做完后再给方案。

### 5.5「`put()`堵塞同步」

`KVFlow.put()`里的堵塞同步在干什么【源代码】：
- 调用链：vLLM每算完一层attention调`KVShrinkConnector.save_kv_layer()`→`KVStoreLocal.put()`→`KVFlow.put()`（每次只带1层）→C++的`Context::xfer_wait_cur_stream(sync_cur_stream=True)`→`cudaStreamSynchronize(cur_stream)`。全程在Worker的Python主线程，也就是跑模型前向的线程。
- `cur_stream`是vLLM跑前向用的CUDA stream（GPU上的一条任务队列，主线程把计算任务放进去就返回，GPU在后面按顺序算）。`cudaStreamSynchronize(cur_stream)`让主线程原地等，直到GPU把这一层的KV算完写进显存。搬运和压缩本来就是后台线程做的，主线程只等这一件事。
- 必须等的原因：Intel DSA从CPU侧直接读显存，不经过CUDA stream，GPU不会替Intel DSA排队；不等就可能读到没写完的KV。
- 来源：社区初始提交`8019129`就有【git核对】。

堵塞的代价【源代码】：
- 主线程停在第i层，不能提前把后面的GPU任务放进队列。GPU算完第i层后队列是空的，要等主线程做完`put()`剩下的活才有任务可算，每层一个空档。
- 空档长度约等于主线程每层做`put()`自己花的时间，和要存的块数成正比。命中率100%时没有块要存，`save_kv_layer()`不调`put()`，收益为0。

旧仓库开发分支怎样做【源代码】【git统计】：
- 旧仓库`/home/pese/qiuyu/iaxl_kvstore_hotpot`开发分支`perf/kvstore-hotpath-opt-dev`的commit`55b7662`，7个C++文件`+132/-14`行。主线程用`cudaEventRecord`在`cur_stream`上记一个事件，后台`D2H`线程（每个Worker进程里一个，按先进先出执行显存到CPU暂存区的搬运）用`cudaEventSynchronize`等这个事件。
- 体量膨胀在：新写按GPU分桶的事件池`BlockingEventPool`（事件带`cudaEventBlockingSync`标志）；新增3个后端接口，cuda、xpu、cpu、rdma四个后端各实现一遍。
- 没解决的问题【实测，读已有日志】：本机6000D上出现过1次60.09秒卡顿（vLLM刚启动后的第一条冷请求，prefill和第1个输出token正常，之后停了约59秒自己恢复，没有报错）。之后同一份二进制7次冷启动173条请求没有复现，根因没有找到。

#### 实施记录（2026-12-16，分支`perf/kvstore-hotpath-refine-dev`，已提交到本地）

状态：代码已改，已在远程L20编译并通过测试。没有做端到端的性能对比。

改法【源代码】：
- 等待不取消，换成后台`D2H`线程去等。主线程从社区现成的事件池取一个事件（`event_acquire`），在`cur_stream`上记下（新接口`context_record_cur_event`）就返回；“等这个事件”（`event_synchronize`）和“归还事件”（`event_release`）作为一个任务排进`D2H`线程的队列。`D2H`线程只有一个、先进先出，所以每层的搬运一定排在“等这一层算完”之后。
- 新接口是可选的，只有CUDA后端提供：接口表`Ops`的最后一项，CUDA编译时填，其他编译留空。`Context::xfer_wait_cur_stream`遇到留空就走原来的堵塞分支。同一张接口表里的`copy_wait`已经是这种写法。
- `xpu.cpp`、`cpu.cpp`、`rdma.cpp`一行没动，行为和改动前一样。
- `context_sync_cur`和`gpu_stream_synchronize`保留（用户决定：以后可能要回退）。回退办法是删掉`xfer.cpp`里新加的11行。
- 没有带`cudaEventBlockingSync`（用户决定）。等待期间`D2H`线程和改动前的主线程一样，按CUDA默认方式等。
- 没有调`cudaSetDevice`：`cuda.cpp`里调了`cudaSetDevice`并且有调用方的3个函数都由后台线程执行，调用方线程上没有；社区代码本来就在`OMP-Main`线程里不调`cudaSetDevice`等事件（`Context::xfer_wait()`）。

实际改动量【git统计】：产品代码4个文件`+24/-4`行，Python 0行。

|文件|实际新增/删除（行）|改了什么|
|---|---|---|
|`iaxl/csrc/torch_ext/xfer.cpp`|+11/-0|`Context::xfer_wait_cur_stream`：后端提供了`context_record_cur_event`就只记事件、让`D2H`线程等；原来的堵塞分支没动|
|`iaxl/csrc/include/kv_xfer.h`|+7/-2|声明`context_record_cur_event`（只在CUDA编译时）；接口表`Ops`最后加一项，CUDA编译时填，其他编译留空|
|`iaxl/csrc/kv_xfer/cuda.cpp`|+4/-0|`context_record_cur_event`：在`cur_stream`上`cudaEventRecord`|
|`iaxl/csrc/torch_ext/torch_ext.cpp`|+2/-2|`xfer_wait_cur_stream`的说明文字|

修正记录：第一版改了7个文件，给xpu、cpu、rdma三个后端也加了`context_record_cur_event`。问题有两个：xpu的行为跟着变了，而本机和L20都没有Intel GPU可测；cpu和rdma多了只为凑接口的代码。用户指出后改成上面的可选接口。这类问题应该在写代码之前就拦住。

编译与测试（远程L20，环境同第11节）【实测】：

脚本`tests/hotpath_refine_dev/run_put_cur_stream_l20.sh`按顺序做：把`iaxl/csrc`临时还原成commit`98d481b`的版本并编译，恢复源码，跑微基准；再跑`run_verify_l20.sh`（编译改动后的版本、全部单元测试、端到端）；最后在改动后的编译产物上再跑微基准。完整跑了两次：第一次被测的是7个文件的版本，第二次是最终的4个文件版本。两个版本在CUDA上执行的代码相同。

|测试|第一次（7个文件的版本）|第二次（最终代码）|
|---|---|---|
|编译（README的命令）|通过|通过|
|C++单测`iaxl/csrc/test/kv_pool_test.cpp`|通过|通过|
|`tests/hotpath_refine_dev/test_record_has_and_touch.py`|7个用例通过|7个用例通过|
|仓库自带Python单测`tests/iaxl_unittest.py`|2个用例通过|2个用例通过|
|`tests/hotpath_refine_dev/test_chunk_batch.py`，两种配置|各5个用例通过|各5个用例通过|
|`tests/hotpath_refine_dev/test_put_cur_stream_event.py`，两种配置|各2个用例通过|各2个用例通过|
|仓库自带基准`kvstore_benchmark.sh --ranks 2 --data-source mock`|数据回读校验通过|数据回读校验通过|
|端到端：`Qwen3-32B`，`TP=2`，两个相同的7,081 tokens请求|冷请求3426.5ms，命中请求561.77ms，命中7,072 tokens，回答正确，服务日志0行`ERROR`|冷请求3426.83ms，命中请求560.41ms，命中7,072 tokens，回答正确，服务日志0行`ERROR`|

- 改动前的代码同一个端到端是3416.89ms和561.17ms（见5.3）。冷请求各只有1个样本，看不出差别。
- 端到端用2张GPU，rank 1在非0号GPU上走的就是不调`cudaSetDevice`的路径。

`test_put_cur_stream_event.py`的2个用例（32层，每层先排3个慢的GPU矩阵乘法，再排“把64个块写成新值”，然后立刻`put()`这一层；QAT+IAA压缩加Intel DSA搬运、不压缩加CUDA搬运各跑一遍）：
- 全部`put()`返回的时间小于GPU算完时间的一半（第二次运行是2.65ms对117.43ms、3.25ms对118.51ms），并且读回来的是GPU最后写进去的值，逐位一致。
- `put()`还在等GPU的时候立刻`get`同一批块，读回来的数据逐位一致。

微基准【实测】：`tests/hotpath_refine_dev/bench_put_cur_stream.py`。配置：L20的GPU 0，64层，每块16KB（`Qwen3-32B`在`TP=2`时的块大小），QAT+IAA压缩，Intel DSA搬运，`IAXL_STAGING_POOL_SIZE_GB=4`，`IAXL_DDR_POOL_SIZE_GB=64`。每层先排GPU任务（4096×5120乘5120×1024的矩阵乘法，1个或50个）再`put()`这一层。每种配置预热1轮、计时10轮。每层50个GPU任务时一步约1.26秒，接近真实prefill的量级。下面两张表是第二次运行（最终代码）的数据。

一步前向的完成时间（主线程提交完并且GPU算完），平均/中位数（ms），n=10：

|配置|改动前|改动后|存块的额外时间（平均，ms），改动前→改动后|
|---|---|---|---|
|每层存400块，每层1个GPU任务|30.684/30.234|24.988/25.000|5.8→0.0|
|每层存2,000块，每层1个GPU任务|48.119/47.088|27.079/26.230|23.2→2.1|
|每层存400块，每层50个GPU任务|1261.492/1261.684|1256.891/1256.967|9.8→0.6|
|每层存2,000块，每层50个GPU任务|1283.566/1285.248|1260.486/1260.618|28.7→1.2|

- “存块的额外时间”是同一次运行里，这一步的完成时间减去不存块时的完成时间。不存块时的完成时间（平均，ms，按表里4行的顺序）：改动前那次运行是24.867、24.967、1251.661、1254.860，改动后那次运行是25.012、25.010、1256.313、1259.257。
- 第一次运行（7个文件的版本）同样4行：改动前28.781/28.677、37.870/37.570、1264.360/1264.163、1287.704/1288.292，改动后25.024/25.025、26.755/25.445、1256.107/1256.640、1259.220/1259.433；存块的额外时间是3.9→0.0、12.8→1.7、10.0→0.1、29.3→0.9。
- 每层50个GPU任务的两行两次运行吻合：每个存块的前向步省约10ms（每层400块）和约28ms（每层2,000块），是约1.26秒一步的0.7%和2.2%。
- 每层1个GPU任务的两行，改动前的数字两次运行相差大（每层2,000块是37.870对48.119），只能看方向。

块全部压缩进内存池的时间，平均/中位数（ms），n=10：

|配置|改动前|改动后|
|---|---|---|
|每层存400块，每层1个GPU任务|40.156/40.178|34.189/33.777|
|每层存2,000块，每层1个GPU任务|186.417/186.539|160.968/160.860|
|每层存400块，每层50个GPU任务|1261.749/1261.941|1257.925/1258.050|
|每层存2,000块，每层50个GPU任务|1284.247/1285.960|1264.801/1264.829|

- 前两行不能当结论：“每层存2,000块，每层1个GPU任务”在第一次运行里是变慢6.0%（180.077→190.944），第二次是变快13.7%，而两个版本在CUDA上执行的代码相同。

没有覆盖：
- 端到端的性能对比。按上面的绝对值折算：旧总结文档里6000D、`TP=8`、32k输入、命中80%、并发1的基线平均TTFT是1176.95ms，省10ms约是0.8%【估算】。
- 每个编译版本每次运行只跑了1个进程；不存块的参照在两个进程之间相差最多0.6%。GPU负载是矩阵乘法模拟的，不是真实模型。
- xpu、cpu、rdma三种后端没有编译也没有运行；`xpu.cpp`、`cpu.cpp`、`rdma.cpp`和commit`98d481b`逐字节一致。
- 含mamba层的混合模型（mamba层在`KVShrinkConnector.wait_for_save()`里一次`put()`多层，同样走`xfer_wait_cur_stream(sync_cur_stream=True)`）没有重测；GSM8K没有重跑。
- 60秒卡顿：两次运行各1次冷启动都没有出现，对偶发问题不构成证据。本次实现没有带`cudaEventBlockingSync`，和出过卡顿的旧实现不同，和卡顿是否有关不知道【不确定】。

```text
first_run_7_files: /home/qiuyu/iaxl_kvstore_hotpot_refine/tests/hotpath_refine_dev/results/put_cur_stream_l20_20261216_170524
first_run_verify: /home/qiuyu/iaxl_kvstore_hotpot_refine/tests/hotpath_refine_dev/results/verify_l20_20261216_170724
second_run_final_code: /home/qiuyu/iaxl_kvstore_hotpot_refine/tests/hotpath_refine_dev/results/put_cur_stream_l20_20261216_171842
second_run_verify: /home/qiuyu/iaxl_kvstore_hotpot_refine/tests/hotpath_refine_dev/results/verify_l20_20261216_172036
old_repo_commit: 55b7662 (/home/pese/qiuyu/iaxl_kvstore_hotpot, branch perf/kvstore-hotpath-opt-dev)
old_stall_run: /home/pese/qiuyu/iaxl_kvstore_hotpot/tests/e2e_opt12_dev/results/debug_opt6_6000d_20261215_031151
old_no_repro_run: /home/pese/qiuyu/iaxl_kvstore_hotpot/tests/e2e_opt12_dev/results/repro_opt6_stall_6000d_20261215_052847
```

## 6.旧PR分支里与4条优化无关的改动【源代码】

- 删了社区原有注释：`Mem`源文件至少5处，`KVStoreLocal.has()`2处，`KVFlow._allocate()`1处。
- 把社区原有的推导式改写成for循环（`ReqMeta.for_group()`、`KVStoreLocal.has()`）。`ReqMeta.for_group()`的98×来自“64次变1次”的保管，不来自改写【源代码推断】。新写的代码不用推导式，社区原有的写法不动。
- `KVStoreLocal.has()`的numpy截断改成列表操作；`Mem`的`hits_`统计改成批量累加。

## 7.改动量汇总【估算，未写代码】

|内容|旧PR分支新增/删除（行）|重做估算新增/删除（行）|
|---|---|---|
|「重复转换与拷贝」|约+607/-134|约+125/-65|
|「重复查表」|约+531/-197|约+150/-15|
|「`has_and_touch`」|+237/-136|约+115/-60|
|「`_allocate()`等待循环」|+68/-12|约+40/-15|
|合计|+1,442/-478（净差异）|约+430/-155|

## 8.待确认

1. 「重复转换与拷贝」走“`ChunkBatch`只转一次、循环留在Python、不加批量入口”，还是读路径坚持把循环搬进C++。
2. 「重复查表」：已定（2026-12-15），只做“请求级缓存+删除版本号”，分组内层换数组不做。
3. 「`has_and_touch`」保留只读连接（收益大头，改动在`Record`内部），还是只做合并调用+点查（改动最小）。
4. 「`_allocate()`等待循环」的小`StagingPool`验证配置（微基准的暂存池大小、端到端的暂存池大小和并发）。

## 9.修正记录

2026-12-15上一轮分析里写了“`KVFlow._allocate()`等待循环在端到端压测里从未被触发，建议从本PR拿掉”。两处都错：
1. 事实错：当时只引用了旧总结文档的`scratch_wait_count=0`，没有去查服务日志。`scratch_wait_count`只统计正式计时窗口；同一次运行的预热阶段触发了952次（基线）和2,455次（旧全量优化版本）等待，见5.4的表。
2. 做法错：一条路径在某次压测里没触发，不能当成不优化的理由。正确做法是调小`StagingPool`让等待触发，再测性能。

## 10.路径

```text
old_repo: /home/pese/qiuyu/iaxl_kvstore_hotpot
old_summary_doc: /home/pese/qiuyu/iaxl_kvstore_hotpot/kvstore-hotpath-opt-summary.zh-CN.md
old_pr_branch: perf/kvstore-hotpath-opt (HEAD 8557df4, base b10198b)
new_repo: /home/pese/qiuyu/iaxl_kvstore_hotpot_refine
new_dev_branch: perf/kvstore-hotpath-refine-dev (base e77d9fa)
this_doc: /home/pese/qiuyu/iaxl_kvstore_hotpot_refine/kvstore-hotpath-refine-plan.zh-CN.md
e2e_run_dir: /home/pese/qiuyu/iaxl_kvstore_hotpot/tests/e2e_opt12_dev/results/Qwen3-32B_tp8_32k_origin_main_vs_opt_all_20261211_092951
e2e_summary_csv: /home/pese/qiuyu/iaxl_kvstore_hotpot/tests/e2e_opt12_dev/results/Qwen3-32B_tp8_32k_origin_main_vs_opt_all_20261211_092951/summary.csv
e2e_serve_log_origin_main: /home/pese/qiuyu/iaxl_kvstore_hotpot/tests/e2e_opt12_dev/results/Qwen3-32B_tp8_32k_origin_main_vs_opt_all_20261211_092951/kvshrink-origin-main/serve.log
e2e_serve_log_opt_all: /home/pese/qiuyu/iaxl_kvstore_hotpot/tests/e2e_opt12_dev/results/Qwen3-32B_tp8_32k_origin_main_vs_opt_all_20261211_092951/kvshrink-opt-all/serve.log
staging_microbench: /home/pese/qiuyu/iaxl_kvstore_hotpot/tests/e2e_opt12_dev/bench_hotspots_123.py
benchmark_script: /home/pese/qiuyu/iaxl_kvstore_hotpot/tests/e2e_opt12_dev/kvshrink-benchmark.sh
```

## 11.「重复转换与拷贝」的编译与测试记录（2026-12-15，远程L20）

### 11.1 环境

- 机器：`qiuyu@10.239.23.130`（主机名`L20x8`，8张NVIDIA L20）。只用GPU 0和GPU 1，`TP_SIZE=2`。
- 代码：本地工作区（含未提交改动）用`tests/hotpath_refine_dev/sync_to_l20.sh`（rsync）复制到远程`/home/qiuyu/iaxl_kvstore_hotpot_refine`。
- 容器：新建`iaxl-refine-qiuyu`，镜像`vllm-iaxl-dev:1.6.0`，里面的vLLM是0.29.0。创建方式沿用旧开发分支脚本的写法：在主机上`source setvars.sh`，取其中的`DOCKER_RUN_ARGS`，去掉`--rm`和`-it`后`docker run -d ... sleep infinity`。
- 依赖库：`_build`和`_lib`（QAT、QPL的用户态库）软链接到远程已有的`/home/qiuyu/iaxl_kvstore_hotpot`，该目录以只读方式挂进容器。远程旧验证目录也是同样的做法。
- 编译命令（README）：容器内`pip install -e . --verbose --no-build-isolation`。
- 和正在进行的cuda put sync测试隔离：不用容器`iaxl-verify-qiuyu`，不动目录`/home/qiuyu/iaxl_kvstore_hotpot_verify`，不用GPU 4–7。`setvars.sh`默认会把全部8个`QAT device`平分给2个rank（rank 0用0–3，rank 1用4–7），所以显式设`KVSHRINK_QAT_DEVICES='0|1'`，只用`QAT device` 0和1。端口用8350、19750、19850。
- 运行方式：远程tmux会话`refine-verify-l20-qiuyu`里执行`tests/hotpath_refine_dev/run_verify_l20.sh`，任何一步失败立即停止。

### 11.2 结果【实测】

结果目录是远程的`tests/hotpath_refine_dev/results/verify_l20_20261215_174645`。

|步骤|内容|结果|
|---|---|---|
|编译|`pip install -e . --verbose --no-build-isolation`|通过，无编译错误；`import iaxl, kvshrink`指向新目录|
|C++单测|`iaxl/csrc/test/kv_pool_test.cpp`（`Mem`、`Record`、`Storage`，本次没有改到）|`All kv_pool checks passed.`|
|仓库自带Python单测|`tests/iaxl_unittest.py`（压缩/解压往返，本次没有改到）|2个用例通过|
|新写的测试，压缩+DSA|`tests/hotpath_refine_dev/test_chunk_batch.py`，QAT+IAA压缩、Intel DSA拷贝|5个用例通过|
|新写的测试，无压缩|同一个文件，关闭压缩、CUDA拷贝|5个用例通过|
|仓库自带基准|`benchmark/kvstore/kvstore_benchmark.sh --ranks 2 --data-source mock`（AGENTS.md里的例子，2个rank各用1张GPU，带数据回读校验）|2个rank的`Verify`都是`pass`|
|端到端|`Qwen3-32B`，`TP=2`，两个相同的长输入请求，看第二个请求的命中token数、回答、乱码|见11.4|

`tests/hotpath_refine_dev/test_chunk_batch.py`的5个用例（全部逐位比较读回的数据）：
- 8层逐层`put`，每次1层，8次共用同一个`ChunkBatch`，再一次`get`回8层。对应vLLM逐层保存的路径。
- 8层一次`put`，不传`ChunkBatch`，由`KVFlow.put()`自己创建。
- 3层一次`put`，label用`mamba`，再用同一个label`get`。对应mamba层在`KVShrinkConnector.wait_for_save()`里的保存方式。
- `KVShrinkConnector.save_kv_layer()`连续两次前向：同一个请求两次前向保存不同的块；检查每次前向里`SaveGroup`只建1个、`wait_for_save()`后清空、第二次前向用的是新的块列表。
- `xfer_chunks_batch`的旧调用方式（传两个整数列表）仍然可用。

没有覆盖的：
- 含mamba层的混合模型端到端（远程`/media/hf_models/Qwen`下没有`Qwen3.8-27B`）。
- CPU推理的原地模式（`StagingAlloc`传None的分支），需要`DEVICE=cpu`的构建。
- 远端存储`KVStoreRemote`。
- 性能：本次只验证能编译、结果正确，没有做改动前后的性能对比。仓库自带基准那一步的吞吐数字只跑了1次、没有基线，不能当性能结论。

### 11.3 测试中发现的上游问题（和本次改动无关）【实测】【源代码】

- 现象：容器里`source setvars.sh`，在`IAXL_DSA_GD_ENABLE=1`时失败，报`register_kv_pool_gpu(): incompatible function arguments`，然后`[accel_auto_config] failed`。
- 原因：`setvars.sh`会调用`tools/accel_auto_config.py`（PR#72新加，启动前自动标定DSA和CUDA拷贝的分界块大小）。标定用到`iaxl/tensor_ops.py`里的`SliceCopier`，`SliceCopier`给`register_kv_pool_gpu`传3个参数；PR#73把`register_kv_pool_gpu`改成只收2个参数，没有同步改`iaxl/tensor_ops.py`。上游`main`上PR#73的合入提交（`b10198b`）和PR#77的提交（`e77d9fa`）都有这个问题。
- 旧的端到端运行（基线、旧全量优化、GSM8K）的服务日志里都有同样的报错。旧脚本用`bash examples/kvshrink-vllm-serve.sh`启动，脚本第一行的`-e`不生效，`setvars.sh`中途失败后带着不完整的环境继续跑：两个DSA分界阈值和压缩分段大小都没有设置，C++用默认值。
- 本次的处理：没有改上游代码。运行脚本预设`IAXL_DSA_H2D_CROSSOVER_KB=0`和`IAXL_DSA_D2H_CROSSOVER_KB=0`，`tools/accel_auto_config.py`对已经设置的变量会跳过标定。0表示全部用DSA拷贝，和旧运行实际生效的值相同。`setvars.sh`因此能完整跑完，QAT压缩分段大小的标定正常执行（旧运行里这一项没有执行）。仓库脚本改用`./examples/kvshrink-vllm-serve.sh`的方式调用，让`-e`生效。

### 11.4 端到端结果【实测】

配置：`Qwen3-32B`，`TP=2`，GPU 0和GPU 1，`MAX_MODEL_LEN=16384`，`BLOCK_SIZE=16`，QAT+IAA压缩，Intel DSA拷贝，`IAXL_DDR_POOL_TOTAL_SIZE_GB=32`，`IAXL_STAGING_POOL_SIZE_GB=8`，`temperature=0`，`seed=42`，`max_tokens=64`。样本数：冷请求1个，命中请求1个，内容完全相同。

|项目|第一个请求（冷）|第二个请求（命中）|
|---|---|---|
|输入token数|7,081|7,081|
|connector日志里的`externally-cached tokens`|0|7,072|
|回答|`NEON-DRAGON-7421`（正确）|`NEON-DRAGON-7421`（正确）|
|乱码|无|无|
|请求耗时（ms，各1个样本，不是性能结论）|3503.89|569.83|

- 两次回答逐字节相同。
- 服务日志里`ERROR`、`IAXL check failed`、`Traceback`共0行；`cache miss on unzip`0行；`StagingPool exhausted`0行。
- vLLM启动用时155秒。测试结束后vLLM已停止，GPU 0和GPU 1的显存占用回到0 MiB。容器`iaxl-refine-qiuyu`保留，供后面几条优化复用。
- 证据文件：请求内容、两次回答、connector日志行都在结果目录的`e2e_two_requests.json`里，服务日志是`e2e_serve.log`。

第一次运行（结果目录`verify_l20_20261215_174258`）在“新写的测试，压缩+DSA”这一步之前停下，原因是11.3的上游问题；编译、C++单测、仓库自带Python单测在第一次运行里也是通过的。改了运行脚本（没有改产品代码）后重跑，得到上面的结果。

### 11.5 路径

```text
remote_host: qiuyu@10.239.23.130
remote_repo: /home/qiuyu/iaxl_kvstore_hotpot_refine
remote_container: iaxl-refine-qiuyu
remote_tmux: refine-verify-l20-qiuyu
remote_results: /home/qiuyu/iaxl_kvstore_hotpot_refine/tests/hotpath_refine_dev/results/verify_l20_20261215_174645
remote_log: /home/qiuyu/iaxl_kvstore_hotpot_refine/tests/hotpath_refine_dev/results/verify_l20_20261215_174645/verify.log
run_script: /home/pese/qiuyu/iaxl_kvstore_hotpot_refine/tests/hotpath_refine_dev/run_verify_l20.sh
sync_script: /home/pese/qiuyu/iaxl_kvstore_hotpot_refine/tests/hotpath_refine_dev/sync_to_l20.sh
new_test: /home/pese/qiuyu/iaxl_kvstore_hotpot_refine/tests/hotpath_refine_dev/test_chunk_batch.py
```

## 12.可删可不删的代码（已按决定处理，结果见12.3）

两笔已提交的改动做完后，有几处代码删掉或留着都不影响功能：「重复转换与拷贝」（commit`b326839`）留下2处，「重复查表」（commit`0f2599e`）留下3处。两笔都是本分支`perf/kvstore-hotpath-refine-dev`上我们自己的commit。本节逐条记下：是什么、现在还有谁在用、删掉要改什么、建议。12.1和12.2的两张表是处理之前的状态，“建议”一列是我当时的看法；最终怎样处理以12.3为准。调用方是在全仓库搜索核对的（2026-12-16，当时本分支最新的commit是`3081ede`，内容是「重复查表」的远程测试记录，只改了本文档）【源代码】。

本节用到的名字：
- `ChunkBatch`：「重复转换与拷贝」加的C++小对象，装着一个请求各层都相同的label、块哈希、GPU块下标。
- `StagingAlloc`：同事cocotyty的PR#73加的C++对象，是CPU暂存区`StagingPool`的借用凭条；字段`indices`是每个块在暂存区里的起始格子编号。
- `Mem`：C++里的DDR内存池索引，社区原有。
- `LookupCache`：「重复查表」加的C++结构，记着一个请求每个块的分组在内存里的地址，加一个版本号。
- 完整标签：`label:块哈希:层名`拼成的一个字符串，例如`kv:块哈希:17`。

### 12.1「重复转换与拷贝」留下的2处

|代码|来源|现在谁在用|删掉要改什么|建议|
|---|---|---|---|---|
|`prepare_put_batch()`的`label`参数。`prepare_put_batch()`是给connector创建`ChunkBatch`用的接口，`KVStoreLocal`（`iaxl/kvstore/kvstore.py`）和`KVStoreRemote`（`iaxl/remote_pool/kvstore_remote.py`）各有一个|「重复转换与拷贝」的commit`b326839`新加|没有调用方传`label`。只有`KVShrinkConnector.save_kv_layer()`调用`prepare_put_batch()`，给注意力层用，走默认label`kv`。mamba层的保存（`KVShrinkConnector.wait_for_save()`）直接调`put(label="mamba")`，不经过`prepare_put_batch()`|去掉参数，`KVStoreLocal.prepare_put_batch()`里直接用默认label；约-2行。后果：`put()`能传`label`而`prepare_put_batch()`不能，两个接口不对称|倾向删。没有人用的参数是我多加的；以后mamba层要共用`ChunkBatch`时再加回来|
|`StagingAlloc.indices`的Python属性（`iaxl/csrc/torch_ext/torch_ext.cpp`里1行绑定）|PR#73|没有Python代码读。基线里`KVFlow.get()`和`KVFlow.put()`各读一次；「重复转换与拷贝」的commit`b326839`改成把`StagingAlloc`对象直接交给C++，不再读|删1行绑定|留。PR#73的代码，和优化无关；调试时可以用来看暂存区格子编号|

核对后不能删的3处（看起来像多余，其实有调用方）：
- `Context.xfer_chunks_batch`的旧调用方式（传两个整数列表）。`KVFlow`已经不用，但`iaxl/tensor_ops.py`的`SliceCopier.copy()`（社区原有）还在调用。
- `KVFlow.put()`在没收到`ChunkBatch`时自己创建一个。不传`ChunkBatch`的调用方有3个：mamba层的保存（`KVShrinkConnector.wait_for_save()`）、仓库自带基准（`benchmark/kvstore/kvstore_benchmark.py`）、远端daemon（`iaxl/remote_pool/rpc.py`）。
- `KVStoreRemote.prepare_put_batch()`返回None、`KVStoreRemote.put()`忽略`chunk_batch`参数。`KVShrinkConnector`不区分本地和远端两种`KVStore`，两种`KVStore`必须有同名接口。

### 12.2「重复查表」留下的3处

|代码|来源|现在谁在用|删掉要改什么|建议|
|---|---|---|---|---|
|旧的写入口，共4段代码，要留一起留、要删一起删（`keys`就是完整标签列表）：`iaxl/csrc/include/kv_pool.h`里`Mem::put(keys, …)`的声明；`iaxl/csrc/kv_pool/mem.cpp`末尾`Mem::put(keys, …)`的对外转发函数；`mem.cpp`里`Mem::Impl::put(keys, …)`（检查参数、加锁）；`mem.cpp`里`put_unlocked(keys, …)`（循环2,000个块逐个写，全仓库只被`Mem::Impl::put(keys, …)`调用）|社区初始提交`8019129`|产品代码的写路径已经不调用（「重复查表」的commit`0f2599e`改用新的写入口`Mem::put(label, 层名, 块哈希列表, 数据)`）。还剩两处：Python接口`Mem.put`（`torch_ext.cpp`，社区初始提交，仓库里没有Python代码调用）；社区原有C++单测`iaxl/csrc/test/kv_pool_test.cpp`3处|删约30行【估算】；同时要删掉或改写Python接口`Mem.put`，并改写社区单测的3处调用。`put_one_unlocked(完整标签, …)`（写一个块的函数）不能跟着删：从磁盘读回数据的函数`load_misses_unlocked`还在调用|留。删旧入口等于删社区的对外接口，和优化无关，会让PR更难review；要删就在PR合入后单独提一笔。读路径有先例：社区PR#53加了按“label、层名、块哈希列表”读的入口，按完整标签读的旧入口`Mem::get(完整标签列表)`也留着|
|`kv_pool::make_chunk_labels()`（`kv_pool.h`，9行）：把2,000个块哈希拼成2,000个完整标签|社区初始提交`8019129`|没有调用方。「重复查表」的commit`0f2599e`之前，唯一的调用方是后台压缩任务（`iaxl/csrc/torch_ext/zip.cpp`）|删9行|倾向删。是「重复查表」的commit`0f2599e`造成的死代码。拼单个完整标签的`make_chunk_label()`还有2处调用，不动|
|`lookup_cache`参数的默认值`nullptr`，以及“没传就用函数里的临时`LookupCache`”的分支。读入口`Mem::get(label, 层名, 块哈希列表)`和新的写入口各一处|「重复查表」的commit`0f2599e`新加|产品代码的两处调用（`zip.cpp`的后台解压任务、后台压缩任务）都传了`LookupCache`。不传的只有C++单测里“带`LookupCache`和不带`LookupCache`结果相同”的对比|改成必须传，约-4行；单测的对比要改写|留。读入口不传时行为和改动前相同，PR#53定下的调用写法不用改|

### 12.3 处理结果（2026-12-16，已在远程L20编译并通过测试，已提交到本地）

用户决定：除了`StagingAlloc.indices`的Python属性和`lookup_cache`参数的默认值`nullptr`两处保留，其余都清理；`Mem`只留一个`put`，在社区原有的`put`和`put_unlocked`上直接改，代码写法和社区一致。

|代码|处理|
|---|---|
|`Mem::Impl::put`（`iaxl/csrc/kv_pool/mem.cpp`）|只剩一个。在社区原有的`put`上原地改参数：收`label`、层名、块哈希列表、数据、`LookupCache`。函数体仍是社区的写法：检查参数、加锁、调`put_unlocked`|
|`put_unlocked`（`mem.cpp`）|只剩一个。在社区原有的`put_unlocked`上原地改：2,000次循环里加“有分组地址就直接写，没有就查外层大表”的分支|
|收完整标签列表的旧`put`：`kv_pool.h`里的声明、`mem.cpp`末尾的对外转发函数、`Mem::Impl::put(keys, …)`、`put_unlocked(keys, …)`|不再单独存在，已合并进上面两行|
|`put_one_unlocked(完整标签, …)`（写一个块）|保留。从磁盘读回数据的函数`load_misses_unlocked`还在调用|
|`kv_pool::make_chunk_labels()`（`kv_pool.h`）|已删|
|`prepare_put_batch()`的`label`参数（`KVStoreLocal`和`KVStoreRemote`各一处）|已删|
|社区原有C++单测`iaxl/csrc/test/kv_pool_test.cpp`里3处`mem.put(完整标签列表, …)`|改成新的调用写法，检查项不变|
|Python接口`Mem.put`（`iaxl/csrc/torch_ext/torch_ext.cpp`，社区原有，仓库里没有Python代码调用）|保留，参数跟着C++的`put`改（用户决定）|
|`StagingAlloc.indices`的Python属性|保留（用户决定）|
|`lookup_cache`参数的默认值`nullptr`和“没传就用临时`LookupCache`”的分支|保留（用户决定）|

改名（用户确认，只改名、逻辑不变，只动`mem.cpp`和`kv_pool.h`）：

|原来的名字|现在的名字|含义|
|---|---|---|
|函数`next_epoch()`|`new_groups_version()`|发一个全进程没用过的新版本号|
|`Mem`的成员`epoch_`|`groups_version_`|`Mem`里分组的当前版本号；删除分组时换新|
|`LookupCache`的字段`epoch`|`groups_version`|这批分组地址是在`Mem`分组的哪个版本下记的；0表示还没填|
|`put_one_unlocked`里的局部变量`target`|`group_ptr`|要写入的分组的地址|

没有采用的名字：`next_…`（读起来像加一）、`epoch`和`generation`（行话）、`deletion_id`（正常在用的数据结构里放一个“删除编号”，读的人会误解）。

Python接口`Mem.put`：用户决定保留，参数跟着C++的`put`改成`label`、层名、块哈希列表、数据列表。

改动量【git统计】：清理加改名共6个文件，`+61/-97`行。整个分支相对上游`main`：产品代码9个文件`+259/-120`行，C++单测`+74/-7`行。

编译与测试（2026-12-16，远程L20，环境和步骤同第11节）【实测】：被测代码是未提交的工作区，远程和本地`git diff`的md5都是`35217ba9b251155270ce4093dd58396c`。

|测试|结果|
|---|---|
|编译（README的命令）|通过，38秒，`build.log`里0行编译错误|
|C++单测`iaxl/csrc/test/kv_pool_test.cpp`|36项检查全部通过，包含改写过调用写法的3组社区用例|
|仓库自带Python单测`tests/iaxl_unittest.py`|2个用例通过|
|`tests/hotpath_refine_dev/test_chunk_batch.py`，QAT+IAA压缩、Intel DSA拷贝|5个用例通过|
|`tests/hotpath_refine_dev/test_chunk_batch.py`，关闭压缩、CUDA拷贝|5个用例通过|
|仓库自带基准`kvstore_benchmark.sh --ranks 2 --data-source mock`|2个rank的数据回读校验都通过；PUT 17.880GiB/s、GET 13.782GiB/s（单次运行，不是性能结论）|
|端到端：`Qwen3-32B`，两个相同的长输入请求|输入7,081 tokens；第一个请求命中0 tokens（3456.95ms），第二个请求命中7,072 tokens（566.56ms）；两次都回答`NEON-DRAGON-7421`，无乱码|

- 端到端服务日志里`ERROR`、`IAXL check failed`、`Traceback`、`cache miss on unzip`、`StagingPool exhausted`各0行。测试结束后vLLM已停，GPU 0和GPU 1显存0MiB。
- 没有覆盖：Python接口`Mem.put`（没有任何测试调用，只验证到编译通过）；端到端运行中发生淘汰；含mamba层的混合模型；CPU推理的原地模式；`KVStoreRemote`；改动前后的性能对比。

```text
remote_results: /home/qiuyu/iaxl_kvstore_hotpot_refine/tests/hotpath_refine_dev/results/verify_l20_20261216_105149
```

## 13.「重复转换与拷贝」同类问题的清理（2026-12-16，已提交到本地；已在远程L20和本机编译并通过测试）

起因：「重复查表」的`put`被指出四类问题（同名函数并排放、不按文件原有写法、没用的代码没清、名字含义不明）后，按同样的标准复查了「重复转换与拷贝」的代码。

本节用到的名字：
- `ChunkBatch`：一个请求各层共用的C++小对象，装着label、块哈希、GPU块下标；Python变量名和C++参数名都叫`chunk_batch`。
- `PutBatch`：本轮新增的Python小对象（定义在`iaxl/kvflow/flow.py`，两种存储共用），装着块下标列表、块哈希列表、label，以及这三样的C++形式`chunk_batch`（远端存储里为None）。
- `StagingAlloc`：CPU暂存区的借用凭条。

### 13.1 查出的问题和处理【源代码】

|问题|处理|
|---|---|
|同名的函数有两个：Python里`Context.xfer_chunks_batch`有两个同名入口，我加的那个只写在绑定文件里，C++的`Context`类里没有|换成`Context`类里正式的C++函数`xfer_staged_chunks(chunk_batch, allocation)`：声明在`context.h`，实现在`xfer.cpp`，绑定写法和社区一致。社区原有的`xfer_chunks_batch`（收两个整数列表，`iaxl/tensor_ops.py`的`SliceCopier.copy()`在用）不动|
|同一份数据传两遍：`KVFlow.put()`、`KVStoreLocal.put()`、connector的`SaveGroup`都同时带着三个列表和`chunk_batch`|新增`PutBatch`，只在`prepare_put_batch(block_indices, block_hashs, label=None)`里创建；两种存储的`put(put_batch, layer_names, description)`只收`PutBatch`；`KVFlow.put(chunk_batch, tensor_keys, description, skip_compression_count)`只收`chunk_batch`；connector的`SaveGroup`删除，改为每个（请求，层组）存一个`PutBatch`。`put()`的调用方都改成先`prepare_put_batch()`再`put()`：connector的逐层保存、mamba层保存、远端daemon（`iaxl/remote_pool/rpc.py`）、仓库自带基准脚本（`benchmark/kvstore/kvstore_benchmark.py`）|
|同一个东西两个名字：C++里叫`batch`，Python里叫`chunk_batch`；`prepare_put_batch()`返回的东西叫`chunk_batch`|C++统一成`chunk_batch`；`prepare_put_batch()`现在返回`PutBatch`，名字对上了|
|被忽略的参数：`KVStoreRemote.put()`的`chunk_batch`参数不使用，`KVStoreRemote.prepare_put_batch()`固定返回None|随`PutBatch`一起消失：`KVStoreRemote.prepare_put_batch()`返回装着列表的`PutBatch`，`KVStoreRemote.put()`从`PutBatch`里取列表发RPC|
|一行说明文字超过100列（`KVFlow.put()`）|`KVFlow.put()`改参数后，那一行已不存在|

附带改动：
- `ChunkBatch`的Python绑定加了`__len__`（取块数），`KVFlow.put()`不再收列表后靠它知道有多少块。
- 写路径的`Task`（每层一个的任务对象）不再填`label`和`chunk_labels`。这两个字段只在`Task.__repr__`里出现，代码里没有别处读。
- `prepare_put_batch()`的`label`参数加回来了（12.3里删过），调用方是mamba层保存和远端daemon。
- 仓库自带基准脚本的PUT改为“建一次`PutBatch`、各层共用”，和connector的用法一致。之后跑出的PUT吞吐不能和旧结果直接比较。

### 13.2 改动量【git统计】

本轮11个文件，`+104/-121`行。整个分支相对上游`main`：产品代码11个文件`+272/-151`行，C++单测`+74/-7`行，基准脚本`+4/-3`行。

### 13.3 编译与测试（远程L20，环境和步骤同第11节）【实测】

被测代码是未提交的工作区，远程和本地`git diff`的md5都是`eb0bcec23539cef993a5458db97e07d9`。整套用时3分2秒。

|测试|结果|
|---|---|
|编译（README的命令）|通过，35秒，`build.log`里0行编译错误|
|C++单测`iaxl/csrc/test/kv_pool_test.cpp`|36项检查全部通过|
|仓库自带Python单测`tests/iaxl_unittest.py`|2个用例通过|
|`tests/hotpath_refine_dev/test_chunk_batch.py`，QAT+IAA压缩、Intel DSA拷贝|5个用例通过（用例已按新的`put()`改写）|
|`tests/hotpath_refine_dev/test_chunk_batch.py`，关闭压缩、CUDA拷贝|5个用例通过|
|仓库自带基准`kvstore_benchmark.sh --ranks 2 --data-source mock`|2个rank的数据回读校验都通过；PUT 17.924GiB/s、GET 15.783GiB/s（单次运行，不是性能结论）|
|端到端：`Qwen3-32B`，两个相同的长输入请求|输入7,081 tokens；第一个请求命中0 tokens（3447.77ms），第二个请求命中7,072 tokens（564.69ms）；两次都回答`NEON-DRAGON-7421`，无乱码|

- 端到端服务日志里`ERROR`、`IAXL check failed`、`Traceback`、`cache miss on unzip`、`StagingPool exhausted`各0行。测试结束后vLLM已停，GPU 0和GPU 1显存0MiB。
- 没有覆盖：远端存储`KVStoreRemote.put()`和远端daemon（需要RDMA环境）；Python接口`Mem.put`；端到端运行中发生淘汰；CPU推理的原地模式；改动前后的性能对比。前两处的代码本轮改过，只验证到编译或语法检查通过。
- mamba层保存在远程L20上测不到（远程机器上没有含mamba层的模型），已在本机补测，见13.4。

```text
remote_results: /home/qiuyu/iaxl_kvstore_hotpot_refine/tests/hotpath_refine_dev/results/verify_l20_20261216_112839
```

### 13.4 本机补测：含mamba层的`Qwen3.8-27B`答两遍GSM8K（2026-12-16）【实测】

目的：覆盖mamba层保存。connector在`wait_for_save()`里用`prepare_put_batch(block_ids, block_hashes, label="mamba")`加`put(put_batch, layer_names=layer_names)`保存mamba层状态，这段代码本轮改过。connector的`get_num_new_matched_tokens()`判断命中时，要求命中的最后一块存有mamba状态（用`has(block_hashes, label="mamba")`查）【源代码】，所以第二遍全部命中就说明mamba状态存进去了、也读出来了。

环境：本机`h8263-6000d`，GPU 4–7（RTX 6000D），`TP=4`，`QAT device` 4、5、6、7，QAT+IAA压缩，Intel DSA拷贝，DDR池120GB，暂存区16GB；容器`iaxl-refine-qiuyu`（镜像`vllm-iaxl-dev-pr70:1.6.0`，vLLM 0.29.0）。被测代码和13.3在远程L20上测的代码逐字节相同：只算代码文件的`git diff`，md5两边都是`eb0bcec23539cef993a5458db97e07d9`。

做法：GSM8K取200题，每题前面带26个示例，并发50，`temperature=0`，`max_tokens=2048`；同样的200题连续答两遍，第一遍写缓存，第二遍从缓存加载。输入长度最小5,413、平均5,450.3、中位数5,445.5、最大5,523 tokens；`block_size`由vLLM自动选为784。脚本是`tests/hotpath_refine_dev/run_gsm8k_6000d.sh`，流程和参数沿用旧仓库的`tests/e2e_opt12_dev/run_gsm8k_pr.sh`。整套用时8分34秒，其中vLLM启动300秒。

|项目|第一遍（写缓存）|第二遍（从缓存加载）|
|---|---|---|
|准确率|0.98（196/200）|0.975（195/200）|
|有乱码的回答|0|0|
|请求的加载情况（200个请求）|整段加载184，部分加载15，没有加载1|整段加载200|
|每个请求加载的tokens：最小/平均/中位数/最大|0/4680.5/4704/4704|4704/4762.8/4704/5488|
|用时|80秒|77秒|

- “整段加载”：输入里能加载的整块全部来自缓存（输入最后一个token必须重新计算，所以是6或7个整块，即4,704或5,488 tokens）。第一遍也有加载，是因为200题共用前面的26个示例。
- 第二遍比第一遍少对1题（第93题，标准答案36）：第一遍用1,898个输出tokens答出36；第二遍推理过程正常、无乱码，但写满了`max_tokens=2048`还没给出最终答案。RTX 6000D上同一输入、`temperature=0`的输出本来就不逐字节稳定（两遍逐字节相同的回答是137/200）。
- 对照（旧仓库的旧实现，2026-12-15，同一台机器同一套参数）：两遍准确率都是0.975，第二遍整段加载200，乱码0。
- 服务日志里`ERROR`、`IAXL check failed`、`Traceback`、`cache miss on unzip`、`StagingPool exhausted`各0行。测试结束后vLLM已停，GPU 4–7显存0MiB。

```text
local_results: /home/pese/qiuyu/iaxl_kvstore_hotpot_refine/tests/hotpath_refine_dev/results/gsm8k_6000d_20261216_033651
summary: /home/pese/qiuyu/iaxl_kvstore_hotpot_refine/tests/hotpath_refine_dev/results/gsm8k_6000d_20261216_033651/Qwen3.8-27B/summary.json
serve_log: /home/pese/qiuyu/iaxl_kvstore_hotpot_refine/tests/hotpath_refine_dev/results/gsm8k_6000d_20261216_033651/Qwen3.8-27B/serve.log
```

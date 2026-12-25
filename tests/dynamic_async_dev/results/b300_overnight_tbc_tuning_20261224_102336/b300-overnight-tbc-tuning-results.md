# B300通宵多模型`token_budget_capped`最优配置调优实验报告

- **运行批次**：`overnight_tbc_tuning_20261224_102336`
- **时间范围**：`2026-12-24 10:23:36`至`2026-12-24 21:09:12`(总耗时`10.76`小时，`645.6`分钟)
- **最终状态**：`ALL_DONE_PASS pass=11 smoke_warn=2 fail=0`(全部13组配置第1次直接跑完，0次重试、0次`preemptions`、全部13组服务日志运行期间0报错；运行结束后B300全部8张GPU显存归零，4个`QAT device`状态均为`up`)
- **代码基线**：`iaxl-dynamic-async`仓库`dynamic-async-optimization-dev`分支(基于上游`origin/main`「默认异步加载层数映射并发0-3等待1层」改动(`c344417`)，已同步本地6000D验证通过的「两步提权不重复计账」修复(避免vLLM异步调度两步流水线重复扣除已在提权中的请求未命中token)与「双空闲率排空迟滞」改动——当GPU KV块池空闲率`<=20%`且有未释放GPU块、或Worker侧中转池`StagingPool`空闲率`<=20%`且有待写回任务时，将`TaskQueue`切入`2:1`优先写回排空，待空闲率`>=40%`或待释放项归零时退出)
- **硬件与通用环境**：B300服务器，全部只跑开启压缩的`kvshrink-dsa-qat-iaa`(同时启用Intel DSA数据搬运、Intel QAT与IAA压缩解压)，镜像`tangyang/vllm-iaxl:0.33.0`(vLLM `v0.33.0` + Rust前端)，`output_len=128`，每组结束自动执行宿主机5步`QAT device`驱动复位
  - `Qwen3-32B` / `Qwen3.8-27B` / `GLM-5.3-Flash`：`TP=4`(GPU0/2/4/6)，`IAXL_DDR_POOL_TOTAL_SIZE_GB=1000`，`IAXL_STAGING_POOL_SIZE_GB=64`(每rank)，`IAXL_OMP_THREAD_NUM=16`，`VLLM_CPU_OMP_THREADS_BIND='0-23|24-47|48-71|72-95'`
  - `Kimi-K3`：`TP=8`(GPU0-7)，`IAXL_DDR_POOL_TOTAL_SIZE_GB=600`，`IAXL_STAGING_POOL_SIZE_GB=64`(每rank)，`IAXL_OMP_THREAD_NUM=8`，`KVSHRINK_QAT_DEVICES='0|0|1|1|2|2|3|3'`，`--max-num-seqs 128`

---

## 0.统计口径与核心结论

### 统计口径

- **参数记法**：`token_budget_capped(budget,ratio)+early_start=L`中，`budget`对应环境变量`KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET`(单步同步`P0`与提权token上限)，`ratio`对应环境变量`KVSHRINK_VLLM_KV_PREFETCH_BUDGET_RATIO`(后台`P1`预取窗口倍数，预取池=`budget×ratio`)，`L`对应环境变量`KVSHRINK_VLLM_KV_EARLY_START_LAYERS`(请求进入GPU前向计算前先加载完的带逐层钩子Attention层数，所有无钩子线性Attention/Mamba/KDA层自动全部先加载)；`default`为关闭加载预算限流的IAXL原有动态异步加载基线。
- **延迟表(`TTFT`与`TPOT`)**：每格显示`均值/P50`(单位`ms`)，括号内百分比为当前配置均值相对同场景`default`均值的变化率`(当前均值 - default均值) / default均值 * 100%`，每列加粗为最低均值；`TTFT`均值高于`default`(正百分比)用红色标出。
- **吞吐表(`输出吞吐`)**：每格显示输出吞吐`output_throughput_tok_s`(单位`tok/s`)，括号内为相对`default`变化率，每列加粗为最高吞吐。
- **样本数与基线说明**：
  - 模块1(`Qwen3-32B`)、模块2(`Qwen3.8-27B`)、模块3(`GLM-5.3-Flash`)均为**3倍并发请求数**(每个并发点发`3×并发数`个命中请求)；`default`基线复用B300 `2026-12-23`同脚本同3倍请求数实测(`overnight_16h_suite_20261223_091315`)。
  - 模块4(`Kimi-K3`)为**10倍并发请求数**(沿用`test-kimi-k3.sh`官方设置：并发2为20请求、并发6为60请求、并发8为80请求、并发24为240请求)；`default`基线与3组调优配置均在本次通宵脚本内同版本连跑。
  - 两处无同3倍样本数`default`基线的测试点(`Qwen3-32B` `32k并发16`为48请求、`Qwen3.8-27B` `32k并发64`为192请求)：`2026-12-23`同口径3倍`default`未测对应并发点，表内标注`未测(无同口径基线)`且不计算百分比，仅作同列横向最优加粗。

### 核心结论1. **四个模型当前推荐最优配置**
   - **`Qwen3-32B`(纯Attention，64层)**：沿用`token_budget_capped(64k,2x)+early_start=16`。在`32k`并发32/64/80全部6个有基线的测试点中，`TTFT`均值全面低于`default`(`-33.4%`至`-62.9%`)，并发64/80输出吞吐提升`+4.5%`至`+18.6%`。
   - **`Qwen3.8-27B`(混合64层，16层Attention+48层线性Attention)**：常规高并发`32k`首选`token_budget_capped(128k,2x)+early_start=2`(`32k并发256`的`TTFT`降`-24.4%`/`-18.4%`，`hit=95%`输出吞吐升`+15.4%`、`TPOT`降`-16.5%`)；超长文`128k/256k`最稳的是`token_budget_capped(256k,2x)+early_start=4`(`128k并发80 hit=95%`输出吞吐`+3.3%`且`TPOT -3.5%`，`256k并发40 hit=95%`仅`-0.7%`吞吐)。建议补测组合`token_budget_capped(256k,2x)+early_start=2`。
   - **`GLM-5.3-Flash`(混合45层，11层Attention+34层线性Attention)**：全场景综合首选`token_budget_capped(256k,2x)+early_start=3`(10个测试点中9个优于或持平`default`且无任何大幅回退，`32k`与`128k并发64`全面领跑，输出吞吐最高`+21.3%`)；`256k`高命中低`TTFT`首选`token_budget_capped(128k,2x)+early_start=1`(`256k并发64 hit=95%`把`TTFT`压低`-40.2%`、输出吞吐提升`+9.0%`)。建议补测组合`token_budget_capped(256k,2x)+early_start=1`。
   - **`Kimi-K3`(混合93层，24层MLA+69层KDA线性Attention)**：明确首选`token_budget_capped(256k,2x)+early_start=3`。首次真机跑通`Kimi-K3`早启动且全部4组冒烟`PASS`；在`32k并发24`上`TTFT`降`-13.6%`(`hit=80%`)与`-7.1%`(`hit=95%`)，`hit=95%`同时获得输出吞吐`+5.5%`与`TPOT -4.1%`；`128k/256k`低并发点与`default`基本持平无明显回退。
2. **三条跨模型调参规律**
   - **`ratio=4x`全面淘汰，`PREFETCH_BUDGET_RATIO`固定为`2.0`**：把后台预取倍数从`2x`放大到`4x`后，3个调优模型的解压重试次数(`cache miss on unzip`)全部暴涨3至10倍(`Qwen3.8-27B`从`758`升至`3203`，`GLM-5.3-Flash`从`128`升至`1283`，`Kimi-K3`从`1481`升至`4736`)，并在多个点造成严重回退(`Qwen3.8-27B` `32k并发64 hit=95%`吞吐跌25%；`GLM-5.3-Flash` `32k并发64 hit=95%` `TTFT +47.2%`、`128k并发64 hit=80%` `TTFT +91.3%`；`Kimi-K3` `32k并发24 hit=95%`吞吐`-9.1%`)。
   - **混合模型将`early_start`设为约`1/8`带钩子Attention层普遍优于`1/4`**：`Qwen3.8-27B`(16层)取`L=2`优于`L=4`，`GLM-5.3-Flash`(11层)取`L=1`在高并发长文优于`L=3`，`Kimi-K3`(24层)取`L=3`优于`L=6`。
   - **「两步提权不重复计账」+「双空闲率排空迟滞」治好了12-23高并发翻车，`StagingPool`等待全部归零**：对比12-23旧版同参数，`Qwen3.8-27B`的`32k并发256 hit=80%` `TTFT`从`20660.3ms(+148.2%)`降到`6809.6ms(-18.2%)`；`GLM-5.3-Flash`的`32k并发256 hit=80%`从`22393.4ms(+128.4%)`降到`8393.1ms(-14.4%)`、`128k并发128 hit=95%`从`18450.9ms(+69.4%)`降到`8783.4ms(-19.4%)`；全部13组运行的`StagingPool exhausted`等待次数均为`0`。
3. **2处`SMOKE_WARN`核查结论(均为脚本固定子串校验误报，非乱码与缓存错误)**
   - `GLM-5.3-Flash` `token_budget_capped(128k,2x)+early_start=3`：外部命中`externally_cached_tokens=13056`，冷热回复均无乱码，热命中回复为`7429-DELTA, Iceland.`，仅因模型省略了`GEN-`前缀导致子串校验返回`false`。
   - `GLM-5.3-Flash` `token_budget_capped(128k,2x)+early_start=1`：外部命中`externally_cached_tokens=13056`，冷热回复均无乱码，热命中完整答对`GEN-7429-DELTA`与`Iceland`，仅因冷请求首token输出结束符导致冷回复为空串。

---

## 1.全量13组运行健康度与冒烟校验汇总

说明：`StagingPool`等待次数统计`serve.log`中`StagingPool exhausted`出现次数；解压重试次数统计`cache miss on unzip`；全部13组运行期间`serve.log`错误行数为`0`、抢占数`preemptions`为`0`。

| 模块/模型/路径 | 配置名称 | 单组耗时<br>(含启动) | CSV<br>行数 | Staging<br>等待 | 解压<br>重试 | 峰值<br>GPU KV | 冒烟命中<br>令牌/状态 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 模块1 `Qwen3-32B`<br>`TP=4 bs16 qat-iaa` | `token_budget_capped(64k,2x)`<br>`+early_start=16` | 14.2分<br>(启动3.3分) | 8 | 0 | 0 | 99.9% | 16704<br>PASS |
| 模块2 `Qwen3.8-27B`<br>`TP=4 bs832 qat-iaa` | `token_budget_capped(128k,2x)`<br>`+early_start=4` | 46.7分<br>(启动4.4分) | 8 | 0 | 758 | 82.0% | 16640<br>PASS |
| 模块2 `Qwen3.8-27B`<br>`TP=4 bs832 qat-iaa` | `token_budget_capped(128k,4x)`<br>`+early_start=4` | 47.0分<br>(启动4.4分) | 8 | 0 | 3203 | 82.1% | 16640<br>PASS |
| 模块2 `Qwen3.8-27B`<br>`TP=4 bs832 qat-iaa` | `token_budget_capped(128k,2x)`<br>`+early_start=2` | 45.2分<br>(启动4.4分) | 8 | 0 | 968 | 82.0% | 16640<br>PASS |
| 模块2 `Qwen3.8-27B`<br>`TP=4 bs832 qat-iaa` | `token_budget_capped(256k,2x)`<br>`+early_start=4` | 48.3分<br>(启动4.4分) | 8 | 0 | 3445 | 82.0% | 16640<br>PASS |
| 模块3 `GLM-5.3-Flash`<br>`TP=4 bs2176 qat-iaa` | `token_budget_capped(128k,2x)`<br>`+early_start=3` | 64.1分<br>(启动10.9分) | 10 | 0 | 128 | 77.3% | 13056<br>SMOKE_WARN |
| 模块3 `GLM-5.3-Flash`<br>`TP=4 bs2176 qat-iaa` | `token_budget_capped(128k,4x)`<br>`+early_start=3` | 63.9分<br>(启动10.9分) | 10 | 0 | 1283 | 76.0% | 13056<br>PASS |
| 模块3 `GLM-5.3-Flash`<br>`TP=4 bs2176 qat-iaa` | `token_budget_capped(128k,2x)`<br>`+early_start=1` | 62.9分<br>(启动10.9分) | 10 | 0 | 548 | 73.6% | 13056<br>SMOKE_WARN |
| 模块3 `GLM-5.3-Flash`<br>`TP=4 bs2176 qat-iaa` | `token_budget_capped(256k,2x)`<br>`+early_start=3` | 63.0分<br>(启动10.9分) | 10 | 0 | 0 | 80.3% | 13056<br>PASS |
| 模块4 `Kimi-K3`<br>`TP=8 bs768 qat-iaa` | `default` | 51.7分<br>(启动31.2分) | 8 | 0 | 0 | 61.8% | 13824<br>PASS |
| 模块4 `Kimi-K3`<br>`TP=8 bs768 qat-iaa` | `token_budget_capped(128k,2x)`<br>`+early_start=6` | 45.2分<br>(启动24.5分) | 8 | 0 | 1481 | 59.9% | 13824<br>PASS |
| 模块4 `Kimi-K3`<br>`TP=8 bs768 qat-iaa` | `token_budget_capped(128k,4x)`<br>`+early_start=6` | 48.5分<br>(启动27.8分) | 8 | 0 | 4736 | 59.2% | 13824<br>PASS |
| 模块4 `Kimi-K3`<br>`TP=8 bs768 qat-iaa` | `token_budget_capped(256k,2x)`<br>`+early_start=3` | 45.0分<br>(启动24.8分) | 8 | 0 | 519 | 60.5% | 13824<br>PASS |

参考基线健康度(`2026-12-23`同脚本3倍请求数`default`)：`Qwen3-32B` `StagingPool`等待`3793`次、峰值显存`80.7%`；`Qwen3.8-27B` `StagingPool`等待`2132`次、解压重试`3621`次、峰值显存`82.4%`；`GLM-5.3-Flash` `StagingPool`等待`5309`次、峰值显存`80.6%`。

---

## 2.模块1：`Qwen3-32B`参考基线(`32k`、`bs16`、`kvshrink-dsa-qat-iaa`、3倍请求数)

样本数(均为3倍并发)：并发16为48请求、并发32为96请求、并发64为192请求、并发80为240请求。

### 2.1 TTFT(均值/P50，单位`ms`)

| 命中率 | 配置名称 | 32k并发16 | 32k并发32 | 32k并发64 | 32k并发80 |
| --- | --- | --- | --- | --- | --- |
| 80% | `default`<br>(12-23同口径3倍基线) | 未测(无同口径基线) | 2714.9/2791.0 | 4365.8/3342.6 | 5697.3/3979.3 |
| 80% | `token_budget_capped(64k,2x)`<br>`+early_start=16`(12-23旧排空) | 未测(无同口径基线) | **1326.4**/560.4<br>(-51.1%) | **2403.0**/583.2<br>(-45.0%) | **2971.4**/615.4<br>(-47.8%) |
| 80% | `token_budget_capped(64k,2x)`<br>`+early_start=16`(本次双空闲率排空) | **1050.3**/874.1 | 1525.0/1050.1<br>(-43.8%) | 2906.4/2032.6<br>(-33.4%) | 3188.9/1093.2<br>(-44.0%) |
| 95% | `default`<br>(12-23同口径3倍基线) | 未测(无同口径基线) | 1467.3/1202.0 | 5347.9/5447.1 | 6171.8/6643.6 |
| 95% | `token_budget_capped(64k,2x)`<br>`+early_start=16`(12-23旧排空) | 未测(无同口径基线) | 957.6/307.8<br>(-34.7%) | **1858.5**/556.8<br>(-65.2%) | **2600.5**/1090.6<br>(-57.9%) |
| 95% | `token_budget_capped(64k,2x)`<br>`+early_start=16`(本次双空闲率排空) | **583.0**/307.1 | **935.1**/297.4<br>(-36.3%) | 1985.6/796.9<br>(-62.9%) | 3235.1/2340.8<br>(-47.6%) |

### 2.2 TPOT(均值/P50，单位`ms`)

| 命中率 | 配置名称 | 32k并发16 | 32k并发32 | 32k并发64 | 32k并发80 |
| --- | --- | --- | --- | --- | --- |
| 80% | `default`<br>(12-23同口径3倍基线) | 未测(无同口径基线) | **37.9**/36.8 | **79.9**/84.4 | **105.9**/112.8 |
| 80% | `token_budget_capped(64k,2x)`<br>`+early_start=16`(12-23旧排空) | 未测(无同口径基线) | 48.3/54.4<br>(+27.4%) | 92.3/105.4<br>(+15.5%) | 119.3/135.9<br>(+12.7%) |
| 80% | `token_budget_capped(64k,2x)`<br>`+early_start=16`(本次双空闲率排空) | **24.6**/26.2 | 46.1/50.1<br>(+21.5%) | 86.4/93.2<br>(+8.2%) | 116.1/131.7<br>(+9.6%) |
| 95% | `default`<br>(12-23同口径3倍基线) | 未测(无同口径基线) | **33.8**/36.0 | **45.7**/43.5 | **61.4**/59.1 |
| 95% | `token_budget_capped(64k,2x)`<br>`+early_start=16`(12-23旧排空) | 未测(无同口径基线) | 40.1/43.7<br>(+18.9%) | 56.9/64.2<br>(+24.5%) | 71.4/78.8<br>(+16.2%) |
| 95% | `token_budget_capped(64k,2x)`<br>`+early_start=16`(本次双空闲率排空) | **22.8**/24.5 | 39.2/42.6<br>(+16.1%) | 61.2/63.4<br>(+33.8%) | 65.3/69.5<br>(+6.3%) |

### 2.3输出吞吐(单位`tok/s`)

| 命中率 | 配置名称 | 32k并发16 | 32k并发32 | 32k并发64 | 32k并发80 |
| --- | --- | --- | --- | --- | --- |
| 80% | `default`<br>(12-23同口径3倍基线) | 未测(无同口径基线) | 541.4 | 561.1 | 531.4 |
| 80% | `token_budget_capped(64k,2x)`<br>`+early_start=16`(12-23旧排空) | 未测(无同口径基线) | 544.7<br>(+0.6%) | 573.8<br>(+2.3%) | 558.4<br>(+5.1%) |
| 80% | `token_budget_capped(64k,2x)`<br>`+early_start=16`(本次双空闲率排空) | **487.5** | **552.4**<br>(+2.0%) | **586.4**<br>(+4.5%) | **567.2**<br>(+6.7%) |
| 95% | `default`<br>(12-23同口径3倍基线) | 未测(无同口径基线) | **692.5** | 730.1 | 723.4 |
| 95% | `token_budget_capped(64k,2x)`<br>`+early_start=16`(12-23旧排空) | 未测(无同口径基线) | 661.8<br>(-4.4%) | **872.3**<br>(+19.5%) | 854.2<br>(+18.1%) |
| 95% | `token_budget_capped(64k,2x)`<br>`+early_start=16`(本次双空闲率排空) | **578.5** | 676.0<br>(-2.4%) | 814.9<br>(+11.6%) | **858.1**<br>(+18.6%) |

---

## 3.模块2：`Qwen3.8-27B`参数调优(`32k/128k/256k`、`bs832`、`kvshrink-dsa-qat-iaa`、3倍请求数)

样本数(均为3倍并发)：并发40为120请求、并发64为192请求、并发80为240请求、并发256为768请求。

### 3.1 TTFT(均值/P50，单位`ms`)

| 命中率 | 配置名称 | 32k并发64 | 32k并发256 | 128k并发80 | 256k并发40 |
| --- | --- | --- | --- | --- | --- |
| 80% | `default`<br>(12-23同口径3倍基线) | 未测(无同口径基线) | 8324.1/3680.3 | **12326.8**/4742.6 | 19991.0/7753.5 |
| 80% | `token_budget_capped(128k,2x)`<br>`+early_start=4` | **2487.1**/1628.8 | 6809.6/1303.4<br>(-18.2%) | <span style="color:red">15731.5/12465.9<br>(+27.6%)</span> | 18630.4/7213.7<br>(-6.8%) |
| 80% | `token_budget_capped(128k,4x)`<br>`+early_start=4` | 2551.0/1173.4 | 6430.8/1797.8<br>(-22.7%) | <span style="color:red">14050.3/9967.0<br>(+14.0%)</span> | **17825.1**/6409.0<br>(-10.8%) |
| 80% | `token_budget_capped(128k,2x)`<br>`+early_start=2` | 2513.8/1399.8 | **6296.8**/1549.2<br>(-24.4%) | <span style="color:red">15322.2/11441.9<br>(+24.3%)</span> | 18391.3/7184.5<br>(-8.0%) |
| 80% | `token_budget_capped(256k,2x)`<br>`+early_start=4` | 2950.0/1401.7 | 6463.6/1805.3<br>(-22.4%) | <span style="color:red">13664.5/8170.4<br>(+10.9%)</span> | 18462.0/6719.0<br>(-7.6%) |
| 95% | `default`<br>(12-23同口径3倍基线) | 未测(无同口径基线) | 10139.1/8281.3 | 5890.1/3782.4 | **7199.6**/5999.7 |
| 95% | `token_budget_capped(128k,2x)`<br>`+early_start=4` | **1707.2**/906.3 | 9107.3/10172.4<br>(-10.2%) | 5267.8/5003.0<br>(-10.6%) | <span style="color:red">7757.5/7927.2<br>(+7.8%)</span> |
| 95% | `token_budget_capped(128k,4x)`<br>`+early_start=4` | 2664.9/775.5 | 8342.5/9321.5<br>(-17.7%) | **5184.2**/4615.0<br>(-12.0%) | <span style="color:red">7445.7/7527.0<br>(+3.4%)</span> |
| 95% | `token_budget_capped(128k,2x)`<br>`+early_start=2` | 2061.0/980.9 | **8274.4**/9383.1<br>(-18.4%) | 5201.3/4808.9<br>(-11.7%) | <span style="color:red">7613.2/7847.1<br>(+5.7%)</span> |
| 95% | `token_budget_capped(256k,2x)`<br>`+early_start=4` | 1980.5/925.6 | 8497.5/9851.2<br>(-16.2%) | 5696.0/5582.6<br>(-3.3%) | <span style="color:red">7583.0/8008.6<br>(+5.3%)</span> |

### 3.2 TPOT(均值/P50，单位`ms`)

| 命中率 | 配置名称 | 32k并发64 | 32k并发256 | 128k并发80 | 256k并发40 |
| --- | --- | --- | --- | --- | --- |
| 80% | `default`<br>(12-23同口径3倍基线) | 未测(无同口径基线) | **203.9**/228.6 | 305.6/347.7 | **400.6**/460.2 |
| 80% | `token_budget_capped(128k,2x)`<br>`+early_start=4` | **51.2**/55.9 | 211.9/247.0<br>(+3.9%) | **271.9**/292.7<br>(-11.0%) | 405.6/465.2<br>(+1.2%) |
| 80% | `token_budget_capped(128k,4x)`<br>`+early_start=4` | 53.5/58.7 | 210.3/243.9<br>(+3.1%) | 284.9/314.3<br>(-6.8%) | 410.4/481.3<br>(+2.4%) |
| 80% | `token_budget_capped(128k,2x)`<br>`+early_start=2` | 52.5/57.8 | 211.2/244.7<br>(+3.6%) | 274.7/298.1<br>(-10.1%) | 406.7/475.2<br>(+1.5%) |
| 80% | `token_budget_capped(256k,2x)`<br>`+early_start=4` | 55.2/58.7 | 210.3/243.5<br>(+3.1%) | 286.8/326.8<br>(-6.1%) | 406.1/468.7<br>(+1.4%) |
| 95% | `default`<br>(12-23同口径3倍基线) | 未测(无同口径基线) | 79.4/83.5 | 97.5/103.7 | 114.7/120.1 |
| 95% | `token_budget_capped(128k,2x)`<br>`+early_start=4` | **27.0**/28.4 | **62.7**/59.6<br>(-20.9%) | 99.5/104.1<br>(+2.0%) | 126.3/127.0<br>(+10.2%) |
| 95% | `token_budget_capped(128k,4x)`<br>`+early_start=4` | 32.8/30.5 | 66.6/66.2<br>(-16.1%) | 102.5/110.4<br>(+5.0%) | 115.4/117.4<br>(+0.6%) |
| 95% | `token_budget_capped(128k,2x)`<br>`+early_start=2` | 27.8/28.3 | 66.2/65.7<br>(-16.5%) | 98.7/103.2<br>(+1.2%) | 125.6/125.8<br>(+9.5%) |
| 95% | `token_budget_capped(256k,2x)`<br>`+early_start=4` | 27.4/28.9 | 67.1/67.0<br>(-15.5%) | **94.2**/96.8<br>(-3.5%) | **112.7**/112.4<br>(-1.7%) |

### 3.3输出吞吐(单位`tok/s`)

| 命中率 | 配置名称 | 32k并发64 | 32k并发256 | 128k并发80 | 256k并发40 |
| --- | --- | --- | --- | --- | --- |
| 80% | `default`<br>(12-23同口径3倍基线) | 未测(无同口径基线) | 946.1 | 198.7 | 71.8 |
| 80% | `token_budget_capped(128k,2x)`<br>`+early_start=4` | **903.0** | 960.5<br>(+1.5%) | 198.7<br>(+0.0%) | 72.6<br>(+1.0%) |
| 80% | `token_budget_capped(128k,4x)`<br>`+early_start=4` | 868.6 | 976.8<br>(+3.2%) | 199.9<br>(+0.6%) | **72.8**<br>(+1.3%) |
| 80% | `token_budget_capped(128k,2x)`<br>`+early_start=2` | 884.9 | **977.6**<br>(+3.3%) | 199.4<br>(+0.4%) | 72.7<br>(+1.2%) |
| 80% | `token_budget_capped(256k,2x)`<br>`+early_start=4` | 814.9 | 976.3<br>(+3.2%) | **200.3**<br>(+0.8%) | 72.7<br>(+1.2%) |
| 95% | `default`<br>(12-23同口径3倍基线) | 未测(无同口径基线) | 1534.1 | 555.3 | **233.8** |
| 95% | `token_budget_capped(128k,2x)`<br>`+early_start=4` | **1576.8** | 1707.6<br>(+11.3%) | 561.6<br>(+1.1%) | 212.5<br>(-9.1%) |
| 95% | `token_budget_capped(128k,4x)`<br>`+early_start=4` | 1184.6 | 1764.5<br>(+15.0%) | 551.7<br>(-0.6%) | 229.9<br>(-1.7%) |
| 95% | `token_budget_capped(128k,2x)`<br>`+early_start=2` | 1449.0 | **1770.1**<br>(+15.4%) | 566.7<br>(+2.1%) | 214.6<br>(-8.2%) |
| 95% | `token_budget_capped(256k,2x)`<br>`+early_start=4` | 1480.3 | 1743.8<br>(+13.7%) | **573.4**<br>(+3.3%) | 232.1<br>(-0.7%) |

---

## 4.模块3：`GLM-5.3-Flash`参数调优(`32k/128k/256k`、`bs2176`、`kvshrink-dsa-qat-iaa`、3倍请求数)

样本数(均为3倍并发)：并发64为192请求、并发128为384请求、并发256为768请求。

### 4.1 TTFT(均值/P50，单位`ms`)

| 命中率 | 配置名称 | 32k并发64 | 32k并发256 | 128k并发64 | 128k并发128 | 256k并发64 |
| --- | --- | --- | --- | --- | --- | --- |
| 80% | `default`<br>(12-23同口径3倍基线) | 4302.0/2233.7 | 9804.4/4365.9 | 10134.1/3912.1 | 39494.9/30537.2 | 38215.8/32892.3 |
| 80% | `token_budget_capped(128k,2x)`<br>`+early_start=3` | 3581.7/1884.7<br>(-16.7%) | **8393.1**/2013.2<br>(-14.4%) | <span style="color:red">13895.6/3859.3<br>(+37.1%)</span> | 34212.3/31327.2<br>(-13.4%) | 37305.0/32957.3<br>(-2.4%) |
| 80% | `token_budget_capped(128k,4x)`<br>`+early_start=3` | 3767.5/2123.7<br>(-12.4%) | 8656.0/2343.2<br>(-11.7%) | <span style="color:red">19391.3/3850.3<br>(+91.3%)</span> | **34206.7**/31326.0<br>(-13.4%) | **37191.1**/32898.0<br>(-2.7%) |
| 80% | `token_budget_capped(128k,2x)`<br>`+early_start=1` | 3453.4/1880.2<br>(-19.7%) | 8593.0/2347.5<br>(-12.4%) | <span style="color:red">11460.4/2912.0<br>(+13.1%)</span> | 34210.1/31329.2<br>(-13.4%) | 37355.2/32961.0<br>(-2.3%) |
| 80% | `token_budget_capped(256k,2x)`<br>`+early_start=3` | **3129.9**/1886.7<br>(-27.2%) | 8426.4/2016.7<br>(-14.1%) | **9926.8**/3854.9<br>(-2.0%) | 34224.9/31355.1<br>(-13.3%) | <span style="color:red">38693.1/32915.1<br>(+1.2%)</span> |
| 95% | `default`<br>(12-23同口径3倍基线) | 3031.1/1426.1 | 8487.9/6335.1 | 7231.2/3138.5 | 10892.5/4247.7 | 10890.4/4800.1 |
| 95% | `token_budget_capped(128k,2x)`<br>`+early_start=3` | 2834.1/1364.4<br>(-6.5%) | **4667.5**/1829.1<br>(-45.0%) | <span style="color:red">9649.5/2732.8<br>(+33.4%)</span> | 8783.4/6088.0<br>(-19.4%) | 8818.3/3274.2<br>(-19.0%) |
| 95% | `token_budget_capped(128k,4x)`<br>`+early_start=3` | <span style="color:red">4462.7/1093.6<br>(+47.2%)</span> | 5147.1/2125.1<br>(-39.4%) | 6340.7/2169.0<br>(-12.3%) | 9315.7/8414.1<br>(-14.5%) | <span style="color:red">10969.2/5025.9<br>(+0.7%)</span> |
| 95% | `token_budget_capped(128k,2x)`<br>`+early_start=1` | 2857.0/1379.1<br>(-5.7%) | 4870.5/2624.2<br>(-42.6%) | 7191.3/3007.2<br>(-0.6%) | **8452.8**/6030.5<br>(-22.4%) | **6509.4**/3204.8<br>(-40.2%) |
| 95% | `token_budget_capped(256k,2x)`<br>`+early_start=3` | **2685.0**/1695.9<br>(-11.4%) | 4908.9/2412.6<br>(-42.2%) | **5624.2**/2359.5<br>(-22.2%) | 9329.9/8774.3<br>(-14.3%) | <span style="color:red">11062.0/5761.0<br>(+1.6%)</span> |

### 4.2 TPOT(均值/P50，单位`ms`)

| 命中率 | 配置名称 | 32k并发64 | 32k并发256 | 128k并发64 | 128k并发128 | 256k并发64 |
| --- | --- | --- | --- | --- | --- | --- |
| 80% | `default`<br>(12-23同口径3倍基线) | **71.7**/77.4 | **261.5**/303.3 | 224.2/257.3 | 297.7/328.1 | 323.5/357.2 |
| 80% | `token_budget_capped(128k,2x)`<br>`+early_start=3` | 74.4/80.3<br>(+3.8%) | 272.8/320.2<br>(+4.3%) | 229.1/257.1<br>(+2.2%) | 293.5/322.9<br>(-1.4%) | 323.9/358.1<br>(+0.1%) |
| 80% | `token_budget_capped(128k,4x)`<br>`+early_start=3` | 75.1/78.8<br>(+4.7%) | 271.3/317.9<br>(+3.8%) | 231.7/257.3<br>(+3.3%) | **293.5**/322.8<br>(-1.4%) | 323.7/357.5<br>(+0.1%) |
| 80% | `token_budget_capped(128k,2x)`<br>`+early_start=1` | 74.5/80.3<br>(+3.9%) | 271.5/318.1<br>(+3.8%) | 227.1/260.8<br>(+1.3%) | 293.5/322.9<br>(-1.4%) | **323.5**/358.1<br>(-0.0%) |
| 80% | `token_budget_capped(256k,2x)`<br>`+early_start=3` | 73.0/80.0<br>(+1.7%) | 273.5/320.6<br>(+4.6%) | **222.8**/254.5<br>(-0.6%) | 293.8/323.1<br>(-1.3%) | 323.8/357.6<br>(+0.1%) |
| 95% | `default`<br>(12-23同口径3倍基线) | 51.7/53.2 | 136.8/150.5 | **79.8**/85.9 | 150.2/166.1 | 144.6/159.5 |
| 95% | `token_budget_capped(128k,2x)`<br>`+early_start=3` | 45.4/46.7<br>(-12.1%) | 136.1/154.2<br>(-0.5%) | 94.5/98.6<br>(+18.4%) | 150.9/168.5<br>(+0.4%) | 160.4/182.0<br>(+10.9%) |
| 95% | `token_budget_capped(128k,4x)`<br>`+early_start=3` | 52.8/51.8<br>(+2.1%) | 131.9/150.3<br>(-3.6%) | 86.1/94.3<br>(+7.9%) | **138.9**/144.4<br>(-7.5%) | 144.4/157.8<br>(-0.2%) |
| 95% | `token_budget_capped(128k,2x)`<br>`+early_start=1` | 45.3/46.2<br>(-12.4%) | 132.9/148.8<br>(-2.9%) | 88.7/93.9<br>(+11.1%) | 153.1/169.1<br>(+2.0%) | 158.5/181.1<br>(+9.6%) |
| 95% | `token_budget_capped(256k,2x)`<br>`+early_start=3` | **43.1**/43.6<br>(-16.6%) | **131.5**/149.0<br>(-3.9%) | 86.9/92.0<br>(+8.9%) | 139.2/142.6<br>(-7.3%) | **144.1**/154.7<br>(-0.4%) |

### 4.3输出吞吐(单位`tok/s`)

| 命中率 | 配置名称 | 32k并发64 | 32k并发256 | 128k并发64 | 128k并发128 | 256k并发64 |
| --- | --- | --- | --- | --- | --- | --- |
| 80% | `default`<br>(12-23同口径3倍基线) | 604.6 | 751.9 | 210.0 | 204.7 | 99.7 |
| 80% | `token_budget_capped(128k,2x)`<br>`+early_start=3` | 622.1<br>(+2.9%) | **752.9**<br>(+0.1%) | 188.4<br>(-10.3%) | 220.3<br>(+7.7%) | 100.7<br>(+1.0%) |
| 80% | `token_budget_capped(128k,4x)`<br>`+early_start=3` | 609.5<br>(+0.8%) | 751.3<br>(-0.1%) | 166.1<br>(-20.9%) | **220.4**<br>(+7.7%) | **100.9**<br>(+1.2%) |
| 80% | `token_budget_capped(128k,2x)`<br>`+early_start=1` | 627.8<br>(+3.8%) | 752.3<br>(+0.1%) | 201.1<br>(-4.3%) | 220.4<br>(+7.7%) | 100.8<br>(+1.1%) |
| 80% | `token_budget_capped(256k,2x)`<br>`+early_start=3` | **654.6**<br>(+8.3%) | 750.3<br>(-0.2%) | **212.1**<br>(+1.0%) | 220.1<br>(+7.5%) | 99.1<br>(-0.6%) |
| 95% | `default`<br>(12-23同口径3倍基线) | 836.5 | 1234.0 | 466.5 | 540.2 | 277.0 |
| 95% | `token_budget_capped(128k,2x)`<br>`+early_start=3` | 942.3<br>(+12.7%) | 1452.0<br>(+17.7%) | 372.1<br>(-20.2%) | 571.2<br>(+5.8%) | 275.6<br>(-0.5%) |
| 95% | `token_budget_capped(128k,4x)`<br>`+early_start=3` | 724.8<br>(-13.4%) | 1478.4<br>(+19.8%) | 467.3<br>(+0.2%) | **592.1**<br>(+9.6%) | 276.7<br>(-0.1%) |
| 95% | `token_budget_capped(128k,2x)`<br>`+early_start=1` | 941.3<br>(+12.5%) | 1461.1<br>(+18.4%) | 436.2<br>(-6.5%) | 573.8<br>(+6.2%) | **301.9**<br>(+9.0%) |
| 95% | `token_budget_capped(256k,2x)`<br>`+early_start=3` | **994.8**<br>(+18.9%) | **1497.0**<br>(+21.3%) | **484.4**<br>(+3.8%) | 588.7<br>(+9.0%) | 276.3<br>(-0.3%) |

---

## 5.模块4：`Kimi-K3`参数调优(`32k/128k/256k`、`bs768`、`kvshrink-dsa-qat-iaa`、10倍请求数)

样本数(均为10倍并发)：并发2为20请求、并发6为60请求、并发8为80请求、并发24为240请求。

### 5.1 TTFT(均值/P50，单位`ms`)

| 命中率 | 配置名称 | 32k并发8 | 32k并发24 | 128k并发6 | 256k并发2 |
| --- | --- | --- | --- | --- | --- |
| 80% | `default`<br>(本次同版本10倍基线) | 1767.5/1609.8 | 3754.3/3687.0 | **5538.9**/5719.1 | 6758.9/6480.8 |
| 80% | `token_budget_capped(128k,2x)`<br>`+early_start=6` | 1726.6/1601.7<br>(-2.3%) | <span style="color:red">3764.2/3605.8<br>(+0.3%)</span> | <span style="color:red">5669.1/5859.4<br>(+2.3%)</span> | <span style="color:red">6862.4/6583.8<br>(+1.5%)</span> |
| 80% | `token_budget_capped(128k,4x)`<br>`+early_start=6` | **1703.6**/1589.0<br>(-3.6%) | 3623.2/3171.7<br>(-3.5%) | <span style="color:red">5586.1/5776.8<br>(+0.9%)</span> | <span style="color:red">6858.5/6590.4<br>(+1.5%)</span> |
| 80% | `token_budget_capped(256k,2x)`<br>`+early_start=3` | 1729.2/1585.2<br>(-2.2%) | **3241.9**/3012.7<br>(-13.6%) | <span style="color:red">5583.9/5658.8<br>(+0.8%)</span> | **6696.3**/6495.8<br>(-0.9%) |
| 95% | `default`<br>(本次同版本10倍基线) | **1101.5**/842.5 | 2271.9/1785.5 | 2294.4/1970.4 | **1904.2**/1846.8 |
| 95% | `token_budget_capped(128k,2x)`<br>`+early_start=6` | <span style="color:red">1130.1/1120.2<br>(+2.6%)</span> | 2248.6/1736.2<br>(-1.0%) | **2178.3**/1840.4<br>(-5.1%) | <span style="color:red">2104.9/1964.7<br>(+10.5%)</span> |
| 95% | `token_budget_capped(128k,4x)`<br>`+early_start=6` | <span style="color:red">1102.4/850.4<br>(+0.1%)</span> | 2132.4/1249.3<br>(-6.1%) | 2200.1/2029.6<br>(-4.1%) | <span style="color:red">2097.6/2501.4<br>(+10.2%)</span> |
| 95% | `token_budget_capped(256k,2x)`<br>`+early_start=3` | <span style="color:red">1135.6/1068.1<br>(+3.1%)</span> | **2109.8**/1799.7<br>(-7.1%) | 2256.8/2073.9<br>(-1.6%) | <span style="color:red">1994.8/2408.2<br>(+4.8%)</span> |

### 5.2 TPOT(均值/P50，单位`ms`)

| 命中率 | 配置名称 | 32k并发8 | 32k并发24 | 128k并发6 | 256k并发2 |
| --- | --- | --- | --- | --- | --- |
| 80% | `default`<br>(本次同版本10倍基线) | **23.0**/22.2 | **53.7**/53.4 | 45.2/44.5 | **28.8**/25.2 |
| 80% | `token_budget_capped(128k,2x)`<br>`+early_start=6` | 23.7/22.5<br>(+3.2%) | 55.5/54.5<br>(+3.3%) | **44.8**/43.6<br>(-0.8%) | 28.8/25.2<br>(+0.1%) |
| 80% | `token_budget_capped(128k,4x)`<br>`+early_start=6` | 23.7/22.5<br>(+3.2%) | 55.1/54.5<br>(+2.5%) | 45.3/44.8<br>(+0.3%) | 28.9/25.2<br>(+0.2%) |
| 80% | `token_budget_capped(256k,2x)`<br>`+early_start=3` | 23.6/22.5<br>(+2.7%) | 57.7/57.0<br>(+7.4%) | 44.8/44.8<br>(-0.8%) | 29.4/25.2<br>(+2.2%) |
| 95% | `default`<br>(本次同版本10倍基线) | 19.3/18.5 | 33.3/31.5 | **26.2**/23.8 | 18.4/17.9 |
| 95% | `token_budget_capped(128k,2x)`<br>`+early_start=6` | 18.7/18.7<br>(-2.8%) | 34.9/34.4<br>(+4.9%) | 29.1/28.5<br>(+10.9%) | 18.7/17.8<br>(+1.5%) |
| 95% | `token_budget_capped(128k,4x)`<br>`+early_start=6` | 19.8/18.7<br>(+2.7%) | 39.5/37.0<br>(+18.7%) | 28.3/27.5<br>(+7.8%) | **17.5**/13.9<br>(-5.2%) |
| 95% | `token_budget_capped(256k,2x)`<br>`+early_start=3` | **18.7**/17.2<br>(-2.8%) | **31.9**/30.8<br>(-4.1%) | 27.2/25.9<br>(+3.5%) | 17.5/13.9<br>(-5.2%) |

### 5.3输出吞吐(单位`tok/s`)

| 命中率 | 配置名称 | 32k并发8 | 32k并发24 | 128k并发6 | 256k并发2 |
| --- | --- | --- | --- | --- | --- |
| 80% | `default`<br>(本次同版本10倍基线) | **218.4** | 290.1 | **68.1** | **24.6** |
| 80% | `token_budget_capped(128k,2x)`<br>`+early_start=6` | 216.0<br>(-1.1%) | 283.7<br>(-2.2%) | 67.5<br>(-0.8%) | 24.3<br>(-1.0%) |
| 80% | `token_budget_capped(128k,4x)`<br>`+early_start=6` | 217.1<br>(-0.6%) | 289.0<br>(-0.4%) | 67.7<br>(-0.6%) | 24.3<br>(-1.0%) |
| 80% | `token_budget_capped(256k,2x)`<br>`+early_start=3` | 216.5<br>(-0.9%) | **290.3**<br>(+0.1%) | 68.1<br>(-0.0%) | 24.5<br>(-0.2%) |
| 95% | `default`<br>(本次同版本10倍基线) | 288.2 | 472.0 | **136.4** | 60.2 |
| 95% | `token_budget_capped(128k,2x)`<br>`+early_start=6` | **291.5**<br>(+1.2%) | 458.9<br>(-2.8%) | 130.4<br>(-4.4%) | 57.1<br>(-5.3%) |
| 95% | `token_budget_capped(128k,4x)`<br>`+early_start=6` | 282.9<br>(-1.8%) | 429.0<br>(-9.1%) | 132.4<br>(-2.9%) | 59.2<br>(-1.7%) |
| 95% | `token_budget_capped(256k,2x)`<br>`+early_start=3` | 291.1<br>(+1.0%) | **497.8**<br>(+5.5%) | 134.4<br>(-1.4%) | **60.7**<br>(+0.7%) |

---

## 6.原始数据与日志路径```text
local_report_md: /home/pese/qiuyu/iaxl-dynamic-async/tests/dynamic_async_dev/results/b300_overnight_tbc_tuning_20261224_102336/b300-overnight-tbc-tuning-results.md
local_parsed_json: /home/pese/qiuyu/iaxl-dynamic-async/tests/dynamic_async_dev/results/b300_overnight_tbc_tuning_20261224_102336/parsed_all_results.json
b300_suite_dir: b300:/home/lightning/qiuyu/iaxl-dynamic-async/b300-baselines/bench-results/overnight_tbc_tuning_20261224_102336
b300_status_file: b300:/home/lightning/qiuyu/iaxl-dynamic-async/b300-baselines/bench-results/overnight_tbc_tuning_20261224_102336/status.txt
b300_summary_tsv: b300:/home/lightning/qiuyu/iaxl-dynamic-async/b300-baselines/bench-results/overnight_tbc_tuning_20261224_102336/run_summary.tsv
b300_master_log: b300:/home/lightning/qiuyu/iaxl-dynamic-async/b300-baselines/bench-results/overnight_tbc_tuning_20261224_102336/master.log
b300_step_results_glob: b300:/home/lightning/qiuyu/iaxl-dynamic-async/b300-baselines/bench-results/tbc_20261224_102336_*
b300_m1_m2_m3_default_baseline_dir: b300:/home/lightning/qiuyu/iaxl-dynamic-async/b300-baselines/bench-results/overnight_16h_suite_20261223_091315
```

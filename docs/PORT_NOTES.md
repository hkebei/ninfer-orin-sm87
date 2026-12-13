# NInfer v3 (`Qwen4-35B-A3B`) 移植到 NVIDIA Orin (`sm_87` / CUDA 12.2 / glibc 2.31) 技术说明

> 目标平台：NVIDIA Orin 32 GB（`Tegra234 / sm_87`，16 SM @ 1275 MHz，aarch64，glibc 2.31，系统驱动 CUDA 12.1 `12010`，用户态运行时 CUDA 12.2.140，统一内存约 28.7 GiB，0 swap）  
> 上游基准：`iamwavecut/ninfer-all@009f86c484dd9d476e5b521b500a85e8d0a31fb8`（详见 [`BASE_COMMIT.txt`](../BASE_COMMIT.txt)）

---

## 1. 路线选择：移植 v3（`ninfer-all`）而非回移到 v2

| 对比项 | 将 Qwen4 回移到 v2（`ninfer-jetson-orin`） | 将 v3（`ninfer-all`）移植到 `sm_87` + CUDA 12.2 |
|---|---|---|
| `Qwen4-35B-A3B` 支持 | 无（v2 源码中 `qwen4` / `qsa_indexer` / `hyper_connection` / `ngram` / `gguf` 命中数均为 0） | 原生支持（`Qwen4ExpForCausalLM` / Flash-Next 家族） |
| 专属代码量（v3 统计） | 需迁移超 6 万行核心代码（`qwen4_exp` 20,180、`ggml-quants` 22,878、`linear/gguf` 9,061、`moe_experts` 5,793、`qsa_indexer` 865、`sparse_attention` 1,127、`hyper_connection` 1,122、`tools/convert` 18,329） | 零重写 |
| 产物格式 | v2 读取器仅认 v1/v2 封装，直接拒绝 v3 `.ninfer` 产物 | 原生读取 v3 `.ninfer` 与独立 n-gram 表产物 |
| 工具链与平台改动量 | 已有 12.6/12.2 经验，但缺全部新架构代码 | 仅 **8 项 CUDA 12.2 / `sm_87` 兼容改动 + 1 项 Orin MTP 修复**（共 20 个文件） |

结论：直接移植 `ninfer-all`（v3）的工作量与维护风险比回移 v2 低一个数量级以上。

---

## 2. 补丁改动清单（共 20 个文件）

合并补丁位于 [`patches/ninfer-port-sm87-cuda122.patch`](../patches/ninfer-port-sm87-cuda122.patch)，拆分为两部分：
- [`patches/01-sm87-cuda122-port.patch`](../patches/01-sm87-cuda122-port.patch)：19 个文件（含 2 个新增头文件），解决 P1–P8 的 CUDA 12.2 / `sm_87` 编译与算力适配；
- [`patches/02-orin-mtp-disable-draft-prefetch.patch`](../patches/02-orin-mtp-disable-draft-prefetch.patch)：1 个文件，解决 P9 的 Tegra Orin MTP 同步点卡顿。

### 2.1 八项 CUDA 12.2 / `sm_87` 兼容性改动（P1–P8）

> 行号对应上游基准提交 `009f86c484dd9d476e5b521b500a85e8d0a31fb8`。

| 编号 | 位置 | 原始限制 / 最低版本 | 补丁处理 |
|---|---|---|---|
| **P1** | `CMakeLists.txt:345-349` | 硬门槛要求 `CMAKE_CUDA_COMPILER_VERSION >= 12.8` | 仅对 `87` 单架构构建放宽至 `12.2`，其余架构构建仍保留 `12.8` 要求 |
| **P2** | `CMakeLists.txt:32,48-49,169` | 架构白名单缺少 `87` | 白名单加入 `87`（限定单架构构建），映射至 `NINFER_TIER_AMPERE`（复用 `sm_86` 指令路径），并排除出 PTX 候选列表，确保仅生成 `--generate-code=arch=compute_87,code=[sm_87]` 纯 SASS（**0 PTX**，避免 CUDA 12.1 驱动无法 JIT CUDA 12.2 PTX） |
| **P3** | `src/ops/softmax_attention/dense/causal_cache/{int8,k8v4,nvfp4,fp8}/prompt.cuh` | `__maxnreg__(120)` 需 CUDA 12.4+ | 新增 `src/core/cuda_maxnreg.h`：nvcc ≥ 12.4 维持 `__maxnreg__(120)`；更老版本回退为 `__launch_bounds__(512, 1)`。4 个 kernel 均为 16 warp = 512 线程，65,536 ÷ 512 = 128 寄存器/线程，每 SM 驻留块数同为 1，占用率不变 |
| **P4** | 7 处 `.cuh/.cu` 引用 `<cuda_fp4.h>`（`nvfp4_codec*.cuh`、`sm70_dequantize.cu`、`sm70_small.cuh`、`nvfp4/prompt_*.cuh`、`sm70/small_t_quant.cuh`） | `#include <cuda_fp4.h>` 需 CUDA 12.8+ | 新增 `src/core/cuda_fp4_compat.h`：`__has_include(<cuda_fp4.h>)` 为真时直接引入官方头；否则提供仓库用到的 E2M1 软件实现子集（最近偶数舍入、饱和 ±6）。`sm_8x` 本无 FP4 硬件指令，且 `Qwen4 UD-IQ4_XS` 运行期不走 NVFP4 |
| **P5** | `src/core/graph_branch.h:18` | `std::vector<cudaGraphEdgeData>` 需 CUDA 12.3+ | 该成员仅在 `CUDART_VERSION >= 13000` 路径读取（`graph_branch.cpp:30/46/61`），补齐同条件编译守卫 |
| **P6** | `causal_cache/int8/small_t_{tiled,pipelined_launch,sm70_launch}.cuh` | CUDA 12.2 头文件里 `cudaGetKernel(&k, kernel<...>)` 模板重载签名 `const T*` 推导失败 | 改为等价的 C 接口调用 `cudaGetKernel(&k, reinterpret_cast<const void*>(&kernel<...>))` |
| **P7** | `causal_cache/int8/prompt.cuh:328` | nvcc 12.2 前端在被丢弃的 `if constexpr (PackedKeys)` 分支中仍求值 `static_assert(PackedValues, ...)` | 改为语义等价的 `static_assert(!PackedKeys \|\| PackedValues, ...)` |
| **P8** | `src/models/qwen3_5/program/planning/startup.cpp:1707` | Qwen3.5 家族运行期算力白名单缺少 `87` | 白名单加入 `87`，使同二进制也能运行 Qwen3.5/3.6 家族模型（Qwen4 的 `qwen4_exp` 路径本身无白名单限制） |

### 2.2 第九项：Orin MTP 160 ms/轮同步点阻塞根治（P9）

| 编号 | 位置 | 根因 | 补丁处理 |
|---|---|---|---|
| **P9** | `src/models/qwen4_exp/executor.cpp` | `NgramDraftPrefetch` 在辅助流调用 `cudaLaunchHostFunc`，并由 `join(main_stream)` 经 `cudaStreamWaitEvent` 阻塞主推理流。在 Tegra Orin（`libnvrm_host1x` + `libnvcucompat` + CUDA 12.1 驱动 + `PREEMPT_RT` 内核）上触发每轮 **160–177 ms** `tegra_drm_ioctl_syncpoint_wait` 卡顿，GPU 利用率锁死在 `105/1000`（10.5%），解码掉至 `9.9–10.9 tok/s` | 当 `device.rank(head).compute_capability() == 87` 时默认跳过可选预读器 `NgramDraftPrefetch`（不影响计算正确性），同时保留环境变量 `NINFER_ENABLE_DRAFT_PREFETCH=1` 允许按需开启。实测修复后 GPU 利用率恢复至 **`926–998/1000`**，MTP `d1` 解码飙升至 **`50.2–56.3 tok/s`** |

### 2.3 上游已自带守卫、无需改动的特性

经源码逐项审计，以下特性在上游 `009f86c4` 已自带正确的版本/架构守卫，在 `sm_87` + CUDA 12.2 + 驱动 12.1 下安全兼容：
- `-compress-mode=size`（`cmake/NinferTargets.cmake:72`）：已有 `VERSION_GREATER_EQUAL 12.8` 守卫；CUDA 12.2 自动走 `-Xfatbin=-compress-all`；
- CUDA 13 Graph API 新签名（`src/core/graph_branch.cpp`）：已有 `CUDART_VERSION >= 13000` 守卫；
- Blackwell / Hopper 专属指令（`kind::mxf8f6f4`、`mbarrier`、TMA、`setmaxnreg`、PDL、`cvt.rn.bf16x2.e4m3x2`）：受 `NINFER_PRE_BLACKWELL_DEVICE` / `__CUDA_ARCH__ >= 900` 守卫保护；
- Ada FP8 转换指令（`fp8_e4m3_row_codec.cuh`）：受 `__CUDA_ARCH__ >= 890` 守卫保护，`sm_87` 走软件回退；
- GDN 协作启动（`bf16_gdn_gating_proj_plan.cpp`）与 QSA 打分（`qsa_indexer.cu`）：按运行时 SM 数自动适配；
- x86 SIMD：仅在 `CMAKE_SYSTEM_PROCESSOR == x86_64` 时编译，aarch64 自动使用可移植路径；
- 主路径 CUDA 驱动 API 仅调用 `cuInit` / `cuDeviceGetAttribute` / `cuCtxGetCurrent` / `cuGetErrorName` 等 11.x 基础接口，未调用任何要求驱动 ≥ 12.2 的符号。

---

## 3. 原生 ARM64 编译环境与静态校验实测

### 3.1 为什么必须使用 `g++-12`（或 `g++-11`）+ `-static-libstdc++`

- **GCC 10 不可用**：v3 宿主代码广泛使用 C++20 特性（`std::bit_cast`、`<barrier>`、`using enum`、`std::atomic::wait/notify`），需 GCC ≥ 11；
- **GCC 13 不可用**：CUDA 12.2 的 `host_config.h` 拒绝 GCC > 12；
- **最终方案**：在 `nvidia/cuda:12.2.2-devel-ubuntu20.04`（原生 aarch64，glibc 2.31）中通过 `ppa:ubuntu-toolchain-r/test` 安装 `g++-12`，并以 `-static-libstdc++ -static-libgcc -Wl,--enable-new-dtags` 静态链接 C++ 标准库，彻底消除目标机 `GLIBCXX` / `CXXABI` 版本上限约束。

### 3.2 原生 ARM64 全量编译静态校验结果

基于合并补丁（含 P1–P9）在原生 ARM64 `nvidia/cuda:12.2.2-devel-ubuntu20.04` 容器中实测构建并通过全部自动校验：

| 校验项 | 实测结果 | 要求 |
|---|---|---|
| 二进制架构与体积 | `ninfer-multicall`（594,881,048 B / ~568 MiB，ARM aarch64 ELF64 PIE） | aarch64 |
| `cuobjdump --list-elf` | **`752 cubins, 752 of them sm_87`** | 100% `sm_87` |
| `cuobjdump --list-ptx` | **`0 PTX entries`** | 严格为 0（防 12.1 驱动 JIT 失败） |
| `readelf -d` RUNPATH / RPATH | `RUNPATH=[$ORIGIN/../lib]`、`RPATH=[]` | 优先加载同目录 `../lib` 且允许覆写 |
| `NEEDED` 依赖 | 含 `libcuda.so.1`、`libcudart.so.12`、`libcublas.so.12`，**不含 `libstdc++`** | 不打包 `libcuda.so.1`、静态链接 `libstdc++` |
| 符号版本上限 | `ninfer-multicall`：**`GLIBC_2.30`**、`GLIBCXX=0`、`CXXABI=0` | `GLIBC <= 2.31` |
| 入口软链 | `ninfer`、`ninfer-serve`、`ninfer-calibrate`、`ninfer-perplexity`、`ninfer-ngram-profile` | `--version` / `--help` 原生冒烟通过 |

---

## 4. `Qwen4-35B-A3B` 架构与 Orin 32 GB 实机内存实测

### 4.1 模型结构摘要
- **架构**：40 层混合结构（30 层 Gated DeltaNet + 10 层 QSA 稀疏注意力），4 流超连接残差（秩 256），hidden 2048，16 Q heads × 256 dim，2 KV heads；
- **MoE**：256 路由专家（每 token 激活 8 个）+ 共享专家，宽度 512；
- **PLE / n-gram 表**：第 2 层前挂载 160,003,584 行独立表（IQ4_NL 约 10.73 GiB），在 28.7 GiB 统一内存上必须走 `--ngram-residency disk`；
- **MTP + Vision**：1 个 MTP 层 + 131,072 行 proposal head；Vision 塔 27 块 × 1152（`mmproj-BF16` 约 0.84 GiB，仅支持 GPU 驻留）。

### 4.2 Orin 实机落地关键发现（相对初期静态估算的修正）

1. **必须设置 `CUDA_MODULE_LOADING=LAZY`**：CUDA 12.1 驱动默认 `EAGER` 模式启动即全量解压 568 MB 压缩 fatbin，导致 `RssAnon` 暴涨至 `5,224 MiB`（`[heap] 3.03 GiB + 匿名 mmap 1.95 GiB`）外加 `2.01 GiB /dmabuf`，8K 上下文也会 OOM。开启 `LAZY` 后就绪内存立省 **`+6.51 GiB`**（`178.1 MiB → 6,691 MiB`）。
2. **必须用 Tegra 原生 CUDA 12.2 运行时替换 SBSA 库**：Docker 镜像默认打包的 `targets/sbsa-linux/lib/libcublas*.so.12` 在 Orin 上调用 `cublasCreate()` 会报 `cublasCreate failed (3)`；替换为 Tegra 原生 CUDA 12.2 `libcublas.so.12` / `libcublasLt.so.12` / `libcudart.so.12` 后彻底解决并解锁 `--prefill-cublas`。
3. **必须清理 `nvmap` 页池**：进程退出后 Tegra `nvmap` 会滞留 ~3.68 GiB（`941,282` 页），单独写 `shrink_page_pools` 无效，必须组合执行 `sync && echo 1 > /sys/module/nvmap/parameters/shrink_page_pools && echo 3 > /proc/sys/vm/drop_caches`。
4. **必须显式设置 `--host-cache-mib 0`**：服务端默认分配 `8192 MiB` 固定页主机缓存，在 28.7 GiB 统一内存上极易直接触发 OOM。
5. **256K + Vision + MTP 在 28.7 GiB 上完全可行**：实测 `M3`（256K `rk4v4` + `c1024` + Vision + MTP `d1`）复合压测全程最低内存余量仍有 **`1,130 MiB`**；`M1b`（256K `int8` + `c512` + Vision + MTP `d1` + `--full-draft-head`）最低余量 **`796 MiB`**（闲置 `856 MiB`）；无 MTP 的 `S11`（256K `int8` + `c1024` + Vision）最低余量 **`1,071 MiB`**。详细压测数据见 [`docs/BENCHMARKS.md`](BENCHMARKS.md)。

---

## 5. S1–S6 深度演进（`b6d5ef5d` + `patches/s6-orin-sm87.patch`）

基于 [`iamwavecut/ninfer-all@b6d5ef5d8b90d96560b504bfa5b7096215dcc231`](https://github.com/iamwavecut/ninfer-all/commit/b6d5ef5d8b90d96560b504bfa5b7096215dcc231)（tag `2026-12-07.9`）的单一累积补丁 [`patches/s6-orin-sm87.patch`](../patches/s6-orin-sm87.patch)（共改动 70 个文件）汇总了 S1–S6 五个阶段的系统性优化：

1. **S1（上游对齐与 Orin 内存护栏）**：
   - 合入上游 `#681`（权重 read-ahead）、`#690`（drafted rounds 缩短 + 512 环）、`#687`/`#691`/`#699`；
   - 保留 Orin MTP `NgramDraftPrefetch` 屏蔽（补丁 02）与纯主机侧 `hint_next()` + `#690 follow()` 早期通知（补丁 03）；
   - 增加 `NINFER_DEVICE_SPAN_CHUNKS`（推荐 `4`）、`NINFER_MAX_LOGIT_ROWS`（推荐 `64`）及跳过单轮 verify CUDA graph 的统一内存护栏。
2. **S2（算子与计算路径重构）**：
   - `B4`：将 GDN recurrent fold 延迟融合进下一轮 verify record 内核；
   - `D1`：逐位无损的多列共享扫描 QSA indexer 评分核；
   - `A2`/`A5`：原生 `Q6_K` 超连接 `hc_up` 核与 `Q4_K` 稠密/proposal 头 `K=2048/4096` 静态展开。
3. **S4（16-SM 宽验证断崖消除与 `--adaptive-mtp` 修复）**：
   - 修复 `sm_87` MoE 解码在 `w=2→3`（`+10.07 → +4.75 ms`）与 `w=4→5`（`+12.44 → +6.23 ms`）的双台阶占用率/spill 断崖；
   - `hc_up_mix_q8_kernel` 在 `< sm_90` 上改走 SMEM 解码权重，削减 64 regs/thread；
   - 修复 `--adaptive-mtp` 跳过 `d=2` 的代价模型与滞回控制缺陷。
4. **S5（16B SoA 重排、`sm_87` `cp.async` GEMV 与 4 组层内算子融合）**：
   - `S5-1`：加载期原地 16B 对齐 SoA 重排 `Q8_0`/`Q6_K` 稠密投影；
   - `S5-2`：Ampere `sm_87` `cp.async` 两级跨行流水线 GEMV（`Q5_K`/`Q8_0`/`Q6_K`，`T=1..4`，`NINFER_VEC_CP_ASYNC=1`）；
   - `S5-3A/B/C/D`：融合 `rmsnorm + q8_1`、`sparse_attention merge + sigmoid_mul + q8_1`、`hc up_mix + q8_1` 与 `hc_down + MoE decode prep/zero`。
5. **S6（`--spec hybrid` 常驻切换 & S6-1c 共享 `proposal/head` 修复）**：
   - `S6-1` / `S6-1b`：MTP + DFlash2 常驻自适应切换控制器（`src/runtime/contract/hybrid_drafter.h`），支持零税率 tap 特征复用、延迟批处理 catch-up 与速度/熵退避分离；
   - **S6-1c 修复**：当 `.ninfer` 同时启用 `mtp`、`dflash2` 与 `proposal/head`（`prop65k`）时，`src/models/qwen4_exp/model.cpp` 原先连续两次调用 `bind_proposal()` 导致 `proposal/head: duplicate model parameter declaration` 启动报错；修复为单次绑定 `proposal/head`（`{"mtp/final_hidden", "dflash2/final_hidden"}`）并共享同一组 `ProposalWeights`。
6. **S6 构建校验与安全校准档**：
   - `ninfer-multicall.s6`（`269,719,528 B`，SHA256 `91402edca9f4881d7044758f93d537f61bb8e2f0c377153a555f8b6abd2901f6`）：实测 `638/638 sm_87` cubin、`0 PTX`、静态链接 `libstdc++`、`RUNPATH=[$ORIGIN/../lib]`、`GLIBC <= 2.30`；
   - [`profiles/device-profiles-s6.json`](../profiles/device-profiles-s6.json)：75 键 Orin `sm_87` 安全校准档（`route_catalog=ed67ff640d9311bb`），通过局部增量校准生成并跳过上游 `ninfer-calibrate` 在 `mxfp4` 路径的越界崩溃。

---

## 6. S7 升级与根因修复（`218ea014` + `patches/s7-orin-sm87.patch`）

基于上游 [`iamwavecut/ninfer-all@218ea01421bfbdd6152508b5960f59b7c6f8b939`](https://github.com/iamwavecut/ninfer-all/commit/218ea01421bfbdd6152508b5960f59b7c6f8b939)（tag `2026-12-13.2`）重新整合 S1–S6 全量 Orin `sm_87` 优化，生成单一累积补丁 [`patches/s7-orin-sm87.patch`](../patches/s7-orin-sm87.patch)（共改动 76 个文件），并修复 4 项合入/联调根因：

1. **修复 `<=24` SM 设备上 `moe_decode_down_rows_kernel` 共享内存越界根因**：
   - Orin（16 SM `<= 24`）会将 `moe_decode_max_chunk()` 压至 `2`，而 `moe_decode_down_rows_kernel<type, T, W>` 按模板参数 `T` 分配 `__shared__ totals[kDownWarps][kRows][T]` 且要求 `T >= tokens`；
   - 当 `/v1/chat/completions` 的 `TurnClosure` 7-token 提示词后缀或投机验证 `3..8` tokens 进入 `decode_down` 时，`T=2 < tokens` 会导致共享内存越界；
   - 修复（`src/ops/moe_experts/moe_experts_gguf.cu`、`src/ops/linear/gguf/ggml_bridge_vec.cuh`）：`up` 与 `shared_down` 继续沿用 `decode_chunk` 以保持高 SM 驻留，而 `moe_decode_down` 传入 `raw_decode_chunk(state.tokens)` 确保 `T >= state.tokens`，并在 `ggml_bridge_vec.cuh` 入口增加不变量校验。
2. **修复编译与符号冲突**：
   - `src/ops/moe_experts/moe_experts_gguf.cu`：补齐 `moe_experts_gguf_decode_alloc` 中 `sum_words(..., out.shared_q8 != nullptr)` 缺参；
   - `src/models/qwen4_exp/executor.cpp`：移除与 `verification.h` 冲突的匿名 `kVectorTokens` 常量；
   - `cmake/Dependencies.cmake` 与 [`scripts/build-s7-arm64-cuda122.sh`](../scripts/build-s7-arm64-cuda122.sh)：为缺少 `zstdConfig.cmake` 的 Ubuntu 20.04 构建环境增加 `PkgConfig::NINFER_ZSTD` 回退与 `libzstd-dev` 自动安装。
3. **S7 构建校验与 88 键安全校准档**：
   - `ninfer-multicall.s7`（`276,218,800 B`，SHA256 `6bae1cda0164ba256fbd5cb0348fd925cd1f80639445ca1e634be3a9c7ff8345`）：实测 **`639/639 sm_87`** cubin、**`0 PTX`**、静态 `libstdc++`、`RUNPATH=[$ORIGIN/../lib]`、`GLIBC <= 2.30`；全库 `14,056` 个设备函数中 **`LOCAL > 0` 为 `0`**（零局部内存寄存器溢出）；
   - [`profiles/device-profiles-s7.json`](../profiles/device-profiles-s7.json)：扩展至 **88 键**（含 `gguf_shared_middle/q8_0/2048 = [[1, ''], [8, 'prepared']]` 启用 `#710` 优化，同时避开 `mxfp4` 校准越界）。

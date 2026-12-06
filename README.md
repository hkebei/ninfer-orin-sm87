# ninfer-orin-sm87: NInfer v3 (`Qwen4-35B-A3B`) Port & MTP Fix for NVIDIA Orin

将上游 [`iamwavecut/ninfer-all`](https://github.com/iamwavecut/ninfer-all)（NInfer v3）完整移植至 **NVIDIA Orin (`Tegra234 / sm_87`)**，并根治 Tegra 平台上 **MTP 投机解码 160 ms/轮同步点卡顿**、**CUDA 12.1 启动期 EAGER Fatbin OOM**、**SBSA cuBLAS 初始化失败** 与 **`nvmap` 页池滞留** 等核心问题。

在 32 GB 统一内存（可用约 28.7 GiB，0 swap）的 16-SM Orin 上，**单机满血运行 `Qwen/Qwen4-35B-A3B`（UD-IQ4_XS 文本 + BF16 Vision 视觉塔 + MTP 投机解码 + 10.73 GiB 磁盘 n-gram 表 + 256K 上下文）**，在冷启动、长文预填充、视觉编码、长文解码、KV 精度与内存余量 **6 个核心维度全面超越 `llama.cpp` 基线**：

- **解码吞吐**：长文后生成 **`65.9–69.25 tok/s`**，代码 **`63.4 tok/s`**，512 高思考 **`58.1–58.6 tok/s`**（单轮 **`29.01 ms`**），改代码/文档复述 **`85.5 tok/s`**（相对 `llama.cpp` MTP2 领先 **`+40%~100%+`**，相对初版 `ninfer-v3` 提速 **`+16%~25%`**）
- **长文预填充**：10.5K / 16.9K 实测 **`933 / 920 tok/s`**（开启 75 键 GGUF 校准 + `carbon_01`，领先 `llama.cpp` **`+29%`**）
- **视觉编码**：1024×1024 图像 **`652.4 tok/s`**（视觉塔耗时 `0.355s`，达 `llama.cpp` 的 **`3.4×`**）
- **内存余量**：256K `rk4v4` + 纯无损 GDN FP32 + Vision + MTP + `lookup-ngram` + `prop65k` 常驻余量 **`1,119–1,149 MiB`**（可选加 `--gdn-state-fp16` 压测最低余量 **`1,207 MiB`**，为 `llama.cpp` 256K 档的 **`3×+`**）

---

## 适用环境 / Target Hardware & Software

| 项目 | 规格 |
|---|---|
| SoC / GPU | NVIDIA Orin (`Tegra234` / `sm_87` Ampere，16 SM @ 1275 MHz) |
| 内存 | 32 GB 统一内存（实测可用 ~28.7 GiB，0 swap） |
| 系统与驱动 | Linux `5.15.116-rt-tegra`（aarch64），glibc 2.31，系统驱动 CUDA 12.1 (`12010`) |
| 编译工具链 | 原生 ARM64 `nvidia/cuda:12.2.2-devel-ubuntu20.04`（nvcc 12.2.140 + g++-12，静态链接 `libstdc++`） |
| 运行时库 | Tegra 原生 CUDA 12.2 用户态库（`libcudart.so.12.2.140` / `libcublas*.so.12.2.5.6`）+ 系统 `libcuda.so.1` |
| 模型与特性 | `Qwen/Qwen4-35B-A3B`（UD-IQ4_XS `.ninfer` v3 + BF16 Vision + MTP + 磁盘驻留 IQ4_NL n-gram 表） |

---

## 核心实测对比 / Benchmark Summary

> 全部实测数据取自服务端 `request_log.jsonl` 精确字段，0% 前缀缓存命中（`prefix_cache_hit_tokens = 0`），10.5K / 16.9K 长文大海捞针召回率 100%，1024×1024 图像识别准确率 100%。完整消融矩阵见 [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)。

| 对比维度 | `llama.cpp` 基线<br>(256K `q4_0` + Vis + MTP2) | `ninfer-v3` 无 MTP<br>(`S11`: 256K `int8` c1024) | **`ninfer-v3` MTP 修复 (`M3`)**<br>**256K `rk4v4` c1024 + MTP `d1`** | **`ninfer-v3` MTP 修复 (`M1b`)**<br>**256K `int8` c512 + `d1 --full-draft-head`** | **`ninfer-v3` MTP 修复 (`M4`)**<br>**128K `int8` c1024 + MTP `d1`** |
|---|---|---|---|---|---|
| 冷启动加载 | `51–53s` | `47.6s` | **`47.2s`** | **`47.2s`** | **`47.2s`** |
| 10.5K 预填充 | `722.9–724.5 t/s` | **`884.5–885.9 t/s`** | **`813.8–815.0 t/s`** (+12.5%) | `778.2–779.6 t/s` (+7.6%) | `822.9–824.0 t/s` |
| 16.9K 预填充 | `709–715 t/s` | **`895.0 t/s`** | **`814.4 t/s`** (+14.4%) | `783.7 t/s` (+10.1%) | `823.8 t/s` |
| 1024×1024 视觉 | `191.6 t/s` | **`701.5 t/s`** (`0.353s`) | **`652.4 t/s`** (`0.355s`, **3.4×**) | `648.5 t/s` (`0.355s`) | `654.9 t/s` (`0.354s`) |
| 512 思考解码 | `41.5–45.2 t/s` | `40.98 t/s` | **`50.35 t/s`** (+11%~21%) | `48.96 t/s` | `50.19 t/s` |
| 长文后解码 | `41.5–45.2 t/s` | `41.2–42.4 t/s` | **`52.6–56.3 t/s`** (+16%~25%) | `51.8–54.5 t/s` | `53.0–54.9 t/s` |
| KV 缓存精度 | `q4_0` (4-bit) | **`int8`** (8-bit) | **`rk4v4`** (旋转 4-bit) | **`int8`** (8-bit) | **`int8`** (8-bit) |
| 压测最低余量 | `190–418 MiB`（紧） | `1,071 MiB` | **`1,130 MiB`** (**2.7×**) | `796 MiB`（闲置 `856`） | **`1,403 MiB`** |

---

## 五大 Orin 专属深坑与根治方案 / Five Orin-Specific Pitfalls & Fixes

### 1. `CUDA_MODULE_LOADING=LAZY`：根治 CUDA 12.1 启动期 OOM（立省 `+6.51 GiB`）

- **现象与根因**：`ninfer-multicall` 二进制高达 **568 MiB**（含 752 个压缩 `sm_87` cubin）。CUDA 12.1 驱动默认采用 **`EAGER`** 急加载，启动瞬间全量解压全部 fatbin 并映射进主机堆与设备内存，实测 `/proc/<pid>/smaps` 仅启动即吃掉 **`5,224 MiB` `RssAnon`**（`[heap]` 3.03 GiB + 匿名 mmap 1.95 GiB）外加 **`2.01 GiB` `/dmabuf`**，导致 8K 上下文就绪后只剩 `178.1 MiB`，任何 64K/128K/Vision 配置必 OOM。
- **根治方案**：启动环境变量显式传入 **`CUDA_MODULE_LOADING=LAZY`**（同时务必传 `--host-cache-mib 0` 关闭默认 `8192 MiB` 固定页主机缓存）。
- **实测收益**（8K 无 Vision 对照）：
  - `CUDA initialized`：`2.8s → 119 ms`（**快 23×**）
  - 稳态 `RssAnon`：`5,224 MiB → 482 MiB`（**省 4.74 GiB**）
  - 服务就绪可用内存：`178.1 MiB → 6,691 MiB`（**净省 `+6.51 GiB`**）

### 2. Tegra `nvmap` 页池满血回收公式（释放滞留 `3.68 GiB`）

- **现象与根因**：推理进程退出后，Tegra `nvmap` 页池仍滞留约 `941,282` 个 4 KiB 页（**`3.68 GiB`**），导致 `MemAvailable` 从 `28.3 GiB` 跌至 `24.5 GiB`。`/sys/module/nvmap/parameters/shrink_page_pools` 只是允许内核 shrinker 回收的布尔开关，单独写入 `1` 不会触发实际回收，必须配合 `drop_caches`。
- **根治命令**（进程退出后等 ~2 秒执行，建议写入服务 `ExecStartPre`）：
  ```bash
  sync && echo 1 > /sys/module/nvmap/parameters/shrink_page_pools && echo 3 > /proc/sys/vm/drop_caches
  ```
- **实测效果**：`/sys/kernel/debug/nvmap/pagepool/page_pool_available_pages` 从 `941,280` 瞬间归 `0`，`MemAvailable` 恢复至 **`27,975–28,279 MiB`**。

### 3. Tegra 原生 CUDA 12.2 运行时替换 SBSA `libcublas`（解决 `cublasCreate failed (3)`）

- **现象与根因**：原生 ARM64 编译容器 `nvidia/cuda:12.2.2-devel-ubuntu20.04` 携带的是服务器 ARM64 **SBSA** 架构库（`targets/sbsa-linux/lib/`），在 Tegra Orin 上调用 `cublasCreate()` 会直接失败报错 `cublasCreate failed (3)`。
- **根治方案**：利用本二进制内置的 `RUNPATH=$ORIGIN/../lib`，将打包目录 `lib/` 中的以下三个文件替换为 **Tegra 原生 CUDA 12.2** 运行时库（来自 NVIDIA Tegra/L4T CUDA 12.2 `targets/aarch64-linux/lib`），系统驱动 `libcuda.so.1` 始终保持由 Orin 宿主提供、切勿打包：
  ```bash
  ln -sf /path/to/tegra-cuda-12.2/lib64/libcudart.so.12.2.140   ninfer-orin-sm87-cuda122/lib/libcudart.so.12
  ln -sf /path/to/tegra-cuda-12.2/lib64/libcublas.so.12.2.5.6   ninfer-orin-sm87-cuda122/lib/libcublas.so.12
  ln -sf /path/to/tegra-cuda-12.2/lib64/libcublasLt.so.12.2.5.6 ninfer-orin-sm87-cuda122/lib/libcublasLt.so.12
  ```

### 4. MTP 160 ms/轮 `cudaLaunchHostFunc` 同步点阻塞根因与源码修复

- **现象与取证**：未修复前，只要同时启用 `--spec mtp` 与磁盘 `--ngram-table`，解码速度从 `41.2 tok/s` 暴跌至 **`9.9–10.9 tok/s`**（单轮 `201–203 ms`），即使换 `mmap` / `direct` / `1 GiB RAM 缓存`（命中率 82.3%）依然无解，且 `ngram stalls` 全程仅 `61–88 ms`。现场检查 `/sys/devices/platform/17000000.ga10b/load` 锁死在 **`105/1000`（GPU 闲置 ~90%）**，`gdb` 与内核栈定位到引擎线程反复卡死在 `tegra_drm_ioctl_syncpoint_wait -> dma_fence_default_wait`（调用链：`cudaStreamSynchronize ← wait_for_stream ← Executor::Impl::draft ← Qwen4ExpCore::Impl::speculative_round`）。
- **根因**：`NgramDraftPrefetch` 在辅助流通过 `cudaLaunchHostFunc` 提交异步预读提示，再由 `join(main_stream)` 经 `cudaStreamWaitEvent` 令主推理流等待其完成；在 Tegra（`libnvrm_host1x` + `libnvcucompat` + CUDA 12.1 + `PREEMPT_RT`）上，这种跨流 host callback 同步每轮触发 **160–177 ms** syncpoint 阻塞。
- **源码修复**（见 [`patches/02-orin-mtp-disable-draft-prefetch.patch`](patches/02-orin-mtp-disable-draft-prefetch.patch) 与 [`patches/03-orin-mtp-anchor-row-hint.patch`](patches/03-orin-mtp-anchor-row-hint.patch)）：
  - **补丁 02**：在 `src/models/qwen4_exp/executor.cpp` 中，当检测到 `device.rank(head).compute_capability() == 87` 时默认跳过依赖 `cudaLaunchHostFunc` 的 `NgramDraftPrefetch`（保留 `NINFER_ENABLE_DRAFT_PREFETCH=1` 回归开关）。
  - **补丁 03**：在跳过 `NgramDraftPrefetch` 的 `else` 分支补充 8 行纯主机侧 `hint_next(*drafting[j], anchors.subspan(j, 1))`（仅 `POSIX_FADV_WILLNEED`，零 CUDA 回调），在 GPU 运行 catch-up 与草稿步的同时异步预读下一轮 anchor 行，进一步将 `ngram_table` 停顿腰斩 **`-41%`**（`p50 2.0ms → 1.0ms`）、Decode GPU 占用拉升至 **`98.0%`**，512 思考与代码解码再净涨 **`+1.35 ~ +1.38 tok/s`**（零额外内存、逐 token 无损）。
- **实测效果**：解码期 GPU 利用率从 **`10.5%` (`105/1000`) 拉回 `98.0%` (`980/1000`)**，`d1` 单轮耗时从 `201–203 ms` 骤降至 **`33.78–34.09 ms`**。

### 5. Orin 16-SM 投机步数消融规律与 `--full-draft-head` 省内存技巧

- **最优步数是 `--draft-tokens 1`（而非 `d2`/`d3`）**：Orin 仅有 16 SM，每增加 1 个 draft token，验证阶段边际耗时增加约 **`+10.5 ms`**，超过第 2/3 个 draft 的边际接受率收益：
  - `d1`（推荐）：512 思考 **`50.19 tok/s`**（`34.58 ms/轮`，接受率 `73.2%`），384 代码 **`53.88 tok/s`**（`87.2%`）
  - `d2`：`45.03 tok/s`（`45.30 ms/轮`，`51.8%`）；加 `--draft-min-p 0.5` 为 `46.86 tok/s`
  - `d3`：跌至 `39.87 tok/s`（`53.96 ms/轮`，`38.2%`）
- **`--full-draft-head` 省 `+204–211 MiB` 统一内存**：不加载独立的 proposal head 权重而直接复用主模型 `lm_head`，实测立省 **`+205 MiB`**（128K 最低余量 `1,429 → 1,634 MiB`；256K `int8` 最低余量 `601 → 796 MiB`），接受率反而提升（`73.2% → 76.2%`），解码吞吐仅微降 `~1.2 tok/s`。

---

## 仓库目录结构 / Repository Layout

```text
.
├── BASE_COMMIT.txt                                   # 上游 ninfer-all 基准提交与参考仓库清单
├── LICENSE                                           # MIT 协议（仅适用本仓库补丁/脚本/文档）
├── README.md                                         # 本说明文档
├── deploy/
│   ├── ninfer-serve.service                          # 生产级 systemd 服务模板（M3 档位 + LAZY 加载）
│   └── nvmap-preflight.sh                            # 启动前 nvmap 页池满血回收与可用内存检查脚本
├── docs/
│   ├── MODEL_AND_RUN_PARAMS.md                       # 实机运行模型名称、HuggingFace 下载直链与完整参数详解
│   ├── PORT_NOTES.md                                 # 8 项 CUDA 12.2 / sm_87 移植改动 + MTP 修复详述
│   └── BENCHMARKS.md                                 # 全量消融实验与同口径压测矩阵
├── patches/
│   ├── ninfer-port-sm87-cuda122.patch                # 完整 26 文件合并补丁（含 01+02+03+05+06+carbon_01~04，构建脚本默认使用）
│   ├── 01-sm87-cuda122-port.patch                    # 原始 19 文件 sm_87 + CUDA 12.2 移植补丁
│   ├── 02-orin-mtp-disable-draft-prefetch.patch      # Orin MTP 同步点卡顿修复补丁
│   ├── 03-orin-mtp-anchor-row-hint.patch             # Orin 纯主机侧 anchor 行异步预读优化（+1.35 tok/s）
│   ├── 05-qwen4-exp-gdn-state-fp16.patch             # 6 行接入 qwen4_exp --gdn-state-fp16（+1.3 tok/s，净省 +87 MiB）
│   ├── 06-sm87-moe-decode-occupancy-knobs.patch      # sm_87 MoE T<=2 活跃块 4→6/5（0 spill，单项狂涨 +3.8~4.2 tok/s）
│   ├── carbon_01_mtp_catchup_kv_only.patch           # 裁剪 mtp_catch_up 32.3 MB 死权重 + 挽回 MTP prefill 掉速（+35 tok/s prefill）
│   ├── carbon_02_ngram_inline_resident_fastpath.patch # 修复 io_uring 下误关页缓存内联直读 + 免除命中态计时事件
│   ├── carbon_03_gguf_16sm_fusion_unroll.patch       # 16-SM GGUF jobs 融合预算放宽 + Q5_K/Q6_K/Q8_0 KS=2048/4096 静态展开
│   └── carbon_04_hc_down_16sm_tailwave.patch         # 消除超连接 hc_down_narrow_q8 65→64 CTA 16-SM 尾波串行
├── profiles/
│   └── device-profiles-orin-16sm.json                # 16-SM Orin 实机 75 键完整校准档（含 28 个 GGUF 路由键，开箱即用）
└── scripts/
    ├── build-arm64-cuda122.sh                        # 原生 ARM64 Docker 一键编译（默认含补丁 06 宏）+ 静态校验 + 打包脚本
    └── trim_ninfer_proposal.py                       # 纯标准库流式裁剪 .ninfer proposal_head（131K→65K，净省 105 MiB + -0.7 ms/轮）
```

---

## 完整复现步骤 / Full Reproduction Guide

### 方式一（免编译）：直接下载预编译 Release 包

前往 [GitHub Releases](https://github.com/hkebei/ninfer-orin-sm87/releases) 下载最新 `v5-tier3` 预编译压缩包（已内置纯 `sm_87` `ninfer-multicall`、**Tegra 原生 CUDA 12.2 运行时库**、75 键 `device-profiles-orin-16sm.json` 与 `trim_ninfer_proposal.py`，解压即用，无需再次替换 SBSA `libcublas`）：

```bash
sha256sum -c ninfer-orin-sm87-cuda122-v5-tier3.tar.gz.sha256
mkdir -p /opt/ninfer-orin
tar -xzf ninfer-orin-sm87-cuda122-v5-tier3.tar.gz --strip-components=1 -C /opt/ninfer-orin
```

下载并校验后可直接跳到 **步骤 2** 准备模型与 **步骤 4** 启动（生产常驻可直接套用 [`deploy/ninfer-serve.service`](deploy/ninfer-serve.service) 与 [`deploy/nvmap-preflight.sh`](deploy/nvmap-preflight.sh)）。

### 步骤 1（从源码编译）：在原生 ARM64 机器上 Docker 一键编译

> 要求：原生 `aarch64` Linux 主机（切勿使用 QEMU 模拟，磁盘需约 25 GB 空闲空间）。  
> 挂载 `-v "$PWD/work:/work"` 可持久化源码树与 Ninja 编译缓存，后续改补丁只需增量重编，无需重头全编。

```bash
git clone <your-repo-url> ninfer-orin-sm87
cd ninfer-orin-sm87
mkdir -p work

docker run --rm -it \
  -v "$PWD:/io" \
  -v "$PWD/work:/work" \
  nvidia/cuda:12.2.2-devel-ubuntu20.04 \
  bash /io/scripts/build-arm64-cuda122.sh
```

构建脚本将自动完成：安装 `g++-12` / CMake / Ninja → 检出固定上游提交 → 应用 `patches/ninfer-port-sm87-cuda122.patch` → 仅编纯 `sm_87` SASS（0 PTX）与静态 `libstdc++` → `cuobjdump` / `readelf` 强制静态校验 → 打包输出 `ninfer-orin-sm87-cuda122.tar.gz`。

确认脚本输出 `verification passed`：
- `cuobjdump`: `752 cubins, 752 of them sm_87, 0 PTX entries`
- `readelf`: `GLIBC_2.30 (<= 2.31)`、`GLIBCXX=0`、`CXXABI=0`、`RUNPATH=[$ORIGIN/../lib]`

### 步骤 2：准备模型与 n-gram 表产物

**方式 A（推荐）：直接下载预转换 NInfer v3 产物**
- 主模型：`WaveCut/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-v3`（约 20.15 GiB，含 Text + Vision + MTP + Proposal Head）
- 独立 n-gram 表：`WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-v3`（约 10.73 GiB，含热点行画像）

**方式 B：从 Unsloth GGUF 本地 CPU 转换（无需 GPU，Python 3.11 + PyTorch CPU + NumPy）**
```bash
# 拉取官方配置与分词器（无需 safetensors）
hf download Qwen/Qwen4-35B-A3B --local-dir /path/to/models/Qwen4-35B-A3B \
  --include '*.json' 'tokenizer-compat/*'

cd work/ninfer-all
G=/path/to/models/Qwen4-35B-A3B-GGUF   # 内含 UD-IQ4_XS/ 两分片与 mmproj-BF16.gguf

# 1) 转换主模型（Text + Vision + MTP + 131,072 行 Proposal Head）
python3.11 -m tools.convert --model /path/to/models/Qwen4-35B-A3B \
  --recipe qwen3_8_flash_next_gguf --components text,vision,mtp \
  --source gguf=$G/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --source ngram=$G/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  --source vision=$G/mmproj-BF16.gguf \
  --device cpu --rows-per-chunk 65536 \
  --name qwen4-35b-a3b --proposal \
  --out /path/to/models/Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer

# 2) 转换独立 n-gram (PLE/Engram) 表产物
python3.11 -m tools.convert --model /path/to/models/Qwen4-35B-A3B \
  --recipe qwen3_8_flash_next_gguf --components ngram \
  --source ngram=$G/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  --device cpu --rows-per-chunk 65536 \
  --out /path/to/models/Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer
```

### 步骤 3：部署到 Orin、替换 Tegra CUDA 12.2 库与加载 16-SM 校准档

```bash
# 1. 解压产物到 Orin，并用 Tegra 原生 CUDA 12.2 替换 lib/ 下的 SBSA 运行时库
tar -xzf ninfer-orin-sm87-cuda122.tar.gz -C /path/to/install
ln -sf /path/to/tegra-cuda-12.2/lib64/libcudart.so.12.2.140   /path/to/install/ninfer-orin-sm87-cuda122/lib/libcudart.so.12
ln -sf /path/to/tegra-cuda-12.2/lib64/libcublas.so.12.2.5.6   /path/to/install/ninfer-orin-sm87-cuda122/lib/libcublas.so.12
ln -sf /path/to/tegra-cuda-12.2/lib64/libcublasLt.so.12.2.5.6 /path/to/install/ninfer-orin-sm87-cuda122/lib/libcublasLt.so.12

# 2. 检查动态库解析（libcuda.so.1 必须指向系统 Tegra 驱动，其余指向 ../lib）
ldd /path/to/install/ninfer-orin-sm87-cuda122/bin/ninfer-multicall

# 3. 直接复用本仓库提供的 16-SM Orin 校准档（省去首次 5–10+ 分钟校准）
cp profiles/device-profiles-orin-16sm.json /path/to/install/device-profiles-orin-16sm.json
# 若硬件 SM 数不同（如 8-SM Orin Nano/NX），可自行运行：
# CUDA_MODULE_LOADING=LAZY /path/to/install/ninfer-orin-sm87-cuda122/bin/ninfer-calibrate
```

### 步骤 4：推荐启动命令（启动前务必先回收 `nvmap` 页池）

```bash
# 每次冷启动前执行，回收滞留 nvmap 页池与文件系统页缓存
sync && echo 1 > /sys/module/nvmap/parameters/shrink_page_pools && echo 3 > /proc/sys/vm/drop_caches
```

#### 档位 `M3`（首选纯无损常驻）：256K `rk4v4` + GDN FP32 无损 + `c1024` + Vision + MTP `d1` + `lookup-ngram`（配合 75 键校准与 `prop65k`，实测代码 **`61.95 tok/s`**、20.5K `xhigh` 全程 **`60.22 tok/s`**（代码段 **`68.34 tok/s`**），剩余内存 **`1,119–1,149 MiB`**）
```bash
CUDA_MODULE_LOADING=LAZY \
NINFER_DEVICE_PROFILES=/path/to/install/device-profiles-orin-16sm.json \
/path/to/install/ninfer-orin-sm87-cuda122/bin/ninfer-serve \
  /path/to/models/Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer \
  --ngram-table /path/to/models/Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer \
  --host 0.0.0.0 --port 8080 --model-id qwen4-35b-a3b \
  --max-concurrency 1 --expert-residency device \
  --max-context 262144 --kv-capacity 262144 --kv-dtype rk4v4 --kv-resident all \
  --prefill-chunk 1024 --prefill-cublas --fast-prefill-kernel \
  --spec mtp --draft-tokens 1 \
  --lookup-ngram 8 --lookup-draft-tokens 3 \
  --vision --host-cache-mib 0 \
  --ngram-residency disk --ngram-io buffered \
  --response-store-max-mib 16 --media-cache-mib 64
```
> 注：
> 1. **100% 数学无损常驻**：默认不加 `--gdn-state-fp16`（保持 GDN 线性注意力 FP32 状态），以上全部 6 项加速（75 键校准、补丁 `03/06/carbon_01~04`、`lookup-ngram`、`prop65k`）均不改变主模型前向精度；若追求极限吞吐或额外再省 `~87 MiB` 内存，可按需追加可选参数 `--gdn-state-fp16`（代码约 `+1.4 tok/s`，长文压测余量升至 `1,207 MiB`）。
> 2. 仓库内 `profiles/device-profiles-orin-16sm.json` 已预置 **75 键完整实机校准**（含全部 28 个 `gguf_*` 路由键，自动避开 `mxfp4`），单凭此档零代码改动即可带来 `+84 tok/s` Prefill 与 `+1.3–1.4 tok/s` Decode 提升。
> 3. 可选使用 [`scripts/trim_ninfer_proposal.py`](scripts/trim_ninfer_proposal.py) 将现有 `.ninfer` 的 `proposal_head` 流式裁剪至 65,536 行（自动保护 `eos_token_id`、写后结构校验），免重转全模型即可再省 `105.25 MiB` 内存与 `-0.6~0.7 ms/轮`。
> 4. Orin 实测对比显示 `--kv-dtype rk4v4` 显著优于 `--kv-dtype nvfp4`（`nvfp4` 会令高思考 MTP 接受率由 `74.4%` 跌至 `52.7%`，掉速 `-12.3%` 且多占 44 MiB）；`--ngram-io buffered` 显著优于 `direct`（详见 [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)）。

#### 档位 `M1b`（256K 8-bit 高精度 KV）：256K `int8` + `c512` + Vision + MTP `d1 --full-draft-head`（最低余量 `796 MiB`）
将 `M3` 命令中的 KV/Chunk/MTP 参数替换为：
```bash
  --max-context 262144 --kv-capacity 262144 --kv-dtype int8 --kv-resident all \
  --prefill-chunk 512 --prefill-cublas --fast-prefill-kernel \
  --spec mtp --draft-tokens 1 --full-draft-head --vision --host-cache-mib 0
```

#### 档位 `M4`（128K 极速宽余量）：128K `int8` + `c1024` + Vision + MTP `d1`（最低余量 `1,403 MiB`）
将 `M3` 命令中的上下文与 KV 参数替换为：
```bash
  --max-context 131072 --kv-capacity 131072 --kv-dtype int8 --kv-resident all \
  --prefill-chunk 1024 --prefill-cublas --fast-prefill-kernel \
  --spec mtp --draft-tokens 1 --vision --host-cache-mib 0
```

#### 档位 `S11`（无 MTP 最高预填充 / 零投机抖动）：256K `int8` + `c1024` + Vision + `--spec none`（最低余量 `1,071 MiB`，16.9K 预填充 `895 tok/s`）
将 `M3` 命令中的 KV 与投机参数替换为：
```bash
  --max-context 262144 --kv-capacity 262144 --kv-dtype int8 --kv-resident all \
  --prefill-chunk 1024 --prefill-cublas --fast-prefill-kernel \
  --spec none --vision --host-cache-mib 0
```

---

## 致谢 / Acknowledgments

- 上游引擎：[`iamwavecut/ninfer-all`](https://github.com/iamwavecut/ninfer-all)（NInfer v3）与 [`Neroued/ninfer`](https://github.com/Neroued/ninfer)
- Orin v2 移植参考：[`calvinvette/ninfer-jetson-orin`](https://github.com/calvinvette/ninfer-jetson-orin)
- 模型与预转换产物：[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)、Unsloth `UD-IQ4_XS` GGUF 量化及 WaveCut 发布的 NInfer v3 预转换产物

## 许可说明 / License

本仓库自研补丁、构建脚本、硬件校准档与文档基于 [MIT License](LICENSE) 开源；上游 `iamwavecut/ninfer-all`、`Qwen/Qwen4-35B-A3B` 及第三方预转换产物遵循其各自原有许可协议。

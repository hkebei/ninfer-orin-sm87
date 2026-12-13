# ninfer-orin-sm87: NInfer v3 (`Qwen4-35B-A3B`) Port, S1–S7 Kernels & Speculative Decoding for NVIDIA Orin

将上游 [`iamwavecut/ninfer-all`](https://github.com/iamwavecut/ninfer-all)（NInfer v3，当前已同步至 `2026-12-13.2` / `218ea014`）完整移植并深度优化至 **NVIDIA Orin (`Tegra234 / sm_87`)**。

在 32 GB 统一内存（可用约 28.7 GiB，0 swap）的 16-SM Orin 上，**单机满血纯无损运行 `Qwen4-35B-A3B`（UD-IQ4_XS 文本 + BF16 Vision + MTP / DFlash2 + 10.73 GiB 磁盘 n-gram 表 + 256K `rk4v4` KV + GDN FP32）**，在 S7（`v7-s7`）实现吞吐与内存余量双重突破：

- **5 题综合解码吞吐（`4,016` tokens，256K `rk4v4` + GDN FP32 + Vision）**：
  - S0 基线 **`66.24 tok/s`** → S6 `hybrid d4` **`75.48 tok/s`** → **S7-C（生产默认，纯 MTP `d3 lk3`）`78.19 tok/s`**（`+18.0%` vs S0）→ **S7-A（极速备选，`hybrid d4 lk3`）`79.45 tok/s`**（`+19.9%` vs S0 / **`+5.26%` vs S6**，5/5 单题全面超越 S6）
- **统一内存余量（S7-C vs S7-A）**：
  - **S7-C（生产默认，`--spec mtp --adaptive-mtp --draft-tokens 3`）**：不仅反超带 DFlash2 的 S6，压测最低可用内存还高达 **`3,188 MiB`**（稳态空载 `~3.2 GiB`，比 `hybrid` 多留出近 `1 GiB` 余量），`Swap = 0 MiB`；
  - **S7-A（极速备选，`--spec hybrid --draft-tokens 4 --adaptive-mtp`）**：`code` **`79.34 tok/s`**、`math` **`91.05 tok/s`**、`copy_edit` **`112.95 tok/s`**、`json` **`60.76 tok/s`**、`zh` **`54.90 tok/s`**，最低 `MemAvailable = 2,222 MiB`，`Swap = 0 MiB`。
- **20/20 数学逐位无损验收**：S7 Group A / B(`lk15`) / B(`lk31`) / C 全部 4 组 × 5 题的首 256 token 文本/ID 及全文 SHA256 与 S0 金标准 **100% 位级一致**。

---

## 最新版本：`v7-s7` 核心更新（`2026-12-13.2` + Orin `sm_87` S1–S7 融合）

基于上游 [`iamwavecut/ninfer-all@218ea01421bfbdd6152508b5960f59b7c6f8b939`](https://github.com/iamwavecut/ninfer-all/commit/218ea01421bfbdd6152508b5960f59b7c6f8b939)（tag `2026-12-13.2`）的单一全量补丁 [`patches/s7-orin-sm87.patch`](patches/s7-orin-sm87.patch)（76 文件）：

1. **合入上游 `2026-12-13.2`（`#786` 等）并融合 S1–S6 全套 Orin `sm_87` 优化**：
   - 保留 `CUDA 12.2` / `sm_87` 纯 SASS 编译支持（`0 PTX`）、`#690 follow()` 早期唤醒、`NgramDraftPrefetch` 屏蔽、GDN 延迟折叠（`B4`）、无损多列 QSA scorer（`D1`）、`w=2→3`/`w=4→5` MoE 断崖削平、16B SoA 重排、`sm_87` `cp.async` GEMV、4 组层内算子融合及 `--spec hybrid` 常驻切换（含 `S6-1c` 共享 `proposal/head` 修复）。
2. **修复 `<=24` SM 设备 `moe_decode_down_rows_kernel` 共享内存越界根因**：
   - Orin（16 SM）将 `moe_decode_max_chunk()` 压至 `2`，当 `/v1/chat/completions` 的 `TurnClosure` 7-token 提示词后缀或投机验证 `3..8` tokens 进入 `decode_down` 时，按 `T=2` 分配 `__shared__ totals[kDownWarps][kRows][T]` 会发生越界；
   - 修复为仅 `up`/`shared_down` 沿用 `decode_chunk`，`moe_decode_down` 传入 `raw_decode_chunk(state.tokens)` 确保 `T >= state.tokens`，并在 `ggml_bridge_vec.cuh` 入口加入不变量校验。
3. **修复 Ubuntu 20.04 编译与符号兼容**：
   - 补齐 `moe_experts_gguf_decode_alloc` 中 `sum_words(..., out.shared_q8 != nullptr)` 缺参；
   - 移除 `src/models/qwen4_exp/executor.cpp` 与 `verification.h` 冲突的匿名 `kVectorTokens` 常量；
   - `cmake/Dependencies.cmake` 与 [`scripts/build-s7-arm64-cuda122.sh`](scripts/build-s7-arm64-cuda122.sh) 新增 `PkgConfig::NINFER_ZSTD` 回退与 `libzstd-dev` 自动安装。
4. **88 键 Orin `sm_87` 安全校准档 & 静态零溢栈校验**：
   - 新增 [`profiles/device-profiles-s7.json`](profiles/device-profiles-s7.json)（88 键，已配 `gguf_shared_middle/q8_0/2048` 启用 `#710` 优化，并避开 `mxfp4` 越界崩溃）；
   - `ninfer-multicall.s7`（`276,218,800 B`）静态校验：**`639/639 sm_87` cubin、`0 PTX`、静态 `libstdc++`、`GLIBC <= 2.30`、全库 `14,056` 个设备函数 `LOCAL > 0` 为 `0`**。

---

## 适用环境 / Target Hardware & Software

| 项目 | 规格 |
|---|---|
| SoC / GPU | NVIDIA Orin (`Tegra234` / `sm_87` Ampere，16 SM @ 1275 MHz) |
| 内存 | 32 GB 统一内存（实测可用 ~28.7 GiB，0 swap） |
| 系统与驱动 | Linux `5.15.116-rt-tegra`（aarch64），glibc 2.31，系统驱动 CUDA 12.1 (`12010`) |
| 编译工具链 | 原生 ARM64 `nvidia/cuda:12.2.2-devel-ubuntu20.04`（nvcc 12.2.140 + g++-12，静态链接 `libstdc++`） |
| `ninfer-multicall.s7` 校验 | `276,218,800 B`，`639/639 sm_87` SASS，`0 PTX`，全库 `LOCAL=0`，`GLIBC <= 2.30`，SHA256 `6bae1cda0164ba256fbd5cb0348fd925cd1f80639445ca1e634be3a9c7ff8345` |
| 模型与特性 | `Qwen4-35B-A3B`（UD-IQ4_XS `.ninfer` v3 + BF16 Vision + MTP + 可选 DFlash2 + `prop65k` + 磁盘驻留 IQ4_NL n-gram 表） |

---

## 核心实测对比 / Orin P3663 Benchmark Summary

> 统一测试口径：256K `rk4v4` KV + GDN FP32（纯无损）+ GPU Vision + 磁盘 PLE（`--ngram-io buffered`），服务端 `temperature=0`、`seed=42`、`reasoning_effort="none"`、`prefix_cache_hit_tokens=0`。完整消融矩阵（含 `S7-B lk15/lk31`、接受分布、PPL 与历史 `S0–S6` 数据）见 [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)。

| 评测题 (Prompt/Gen) | S0 (`v6 d1`) | S6 `hybrid d4`<br>(12-07 MTP) | **S7-C（生产默认）**<br>(`mtp d3 lk3`) | **S7-A（极速备选）**<br>(`hybrid d4 lk3`) | S7-A vs S6 |
|---|---:|---:|---:|---:|---:|
| `code` (225/800) | `62.60 t/s` | `74.78 t/s` | **`77.23 t/s`** | **`79.34 t/s`** | **`+6.10%`** |
| `json` (283/640) | `57.02 t/s` | `58.95 t/s` | **`61.07 t/s`** | **`60.76 t/s`** | **`+3.07%`** |
| `math` (285/1024) | `67.74 t/s` | `86.01 t/s` | **`87.85 t/s`** | **`91.05 t/s`** | **`+5.86%`** |
| `zh` (206/528) | `54.44 t/s` | `53.05 t/s` | **`54.02 t/s`** | **`54.90 t/s`** | **`+3.49%`** |
| `copy_edit` (1263/1024) | `86.70 t/s` | `104.56 t/s` | **`112.59 t/s`** | **`112.95 t/s`** | **`+8.02%`** |
| **5 题合计 (4,016 tok)** | `60.629 s` (`66.24`) | `53.206 s` (`75.48`) | **`51.364 s` (`78.19`)** | **`50.547 s` (`79.45`)** | **`+5.26%`** |
| 最低 `MemAvailable` | `2,455 MiB` | `2,322 MiB` | **`3,188 MiB`**（稳态 ~3.2 GiB） | `2,222 MiB` | Swap `0 MiB` |
| 5/5 SHA256 一致性 | 金标准 | `5/5` 一致 | **`5/5` 一致** | **`5/5` 一致** | **20/20 逐位无损** |

---

## 仓库目录结构 / Repository Layout

```text
.
├── BASE_COMMIT.txt                                   # 上游 ninfer-all 基准提交 (218ea014 / 2026-12-13.2) 与 S7 说明
├── LICENSE                                           # MIT 协议（仅适用本仓库补丁/脚本/文档）
├── README.md                                         # 本说明文档
├── deploy/
│   ├── ninfer-serve.service                          # S7-C 纯 MTP 生产 systemd 服务模板（256K rk4v4 + GDN FP32 + Vision + PLE disk）
│   ├── ninfer-serve.override.conf                    # 现有服务的 systemd drop-in override 脱敏模板（含 S7-A 对照注释）
│   └── nvmap-preflight.sh                            # 启动前 nvmap 页池满血回收与可用内存检查脚本
├── docs/
│   ├── MODEL_AND_RUN_PARAMS.md                       # 运行模型、SC117 MTP 嫁接来源、S7-C/S7-A 全参数详解
│   ├── PORT_NOTES.md                                 # sm_87 / CUDA 12.2 移植、S1-S7 演进与根因修复详述
│   └── BENCHMARKS.md                                 # 全量消融实验（v3/v5 + S0-S6 + S7-A/B/C 逐题对比）
├── patches/
│   ├── s7-orin-sm87.patch                            # [当前主推] 基于 218ea014 的 S7 全量累积补丁（76 文件）
│   ├── s6-orin-sm87.patch                            # [历史 v6] 基于 b6d5ef5d 的 S1-S6 累积补丁（70 文件）
│   ├── ninfer-port-sm87-cuda122.patch                # [历史 v5] 基于 009f86c4 的合并补丁
│   └── ... (01-06, carbon_01-04 历史分拆补丁)
├── profiles/
│   ├── device-profiles-s7.json                       # [当前主推] S7 88 键 Orin sm_87 安全校准档（启用 #710）
│   ├── device-profiles-s6.json                       # [历史 v6] S6 75 键 Orin sm_87 安全校准档
│   └── device-profiles-orin-16sm.json                # [历史 v5] 16-SM Orin 75 键校准档
└── scripts/
    ├── build-s7-arm64-cuda122.sh                     # [当前主推] S7 原生 ARM64 Docker 一键编译 + 静态校验 + 打包脚本
    ├── build-s6-arm64-cuda122.sh                     # [历史 v6] S6 编译脚本
    ├── graft_mtp_ninfer.py                           # SC117 2026-12-07 MTP 原地等长嫁接工具（支持全量 GGUF / BPDELTA1 / bundle 导出）
    ├── repack_dflash2_q4k.py                         # [可选实验] 离线将 DFlash2 投影重打包为 Q4_K / Q4_0（生产默认纯无损）
    ├── build-arm64-cuda122.sh                        # [历史 v5] Docker 一键编译脚本
    └── trim_ninfer_proposal.py                       # 流式裁剪 .ninfer proposal_head（131K→65K，省 105 MiB）
```

---

## 快速安装、SC117 MTP 嫁接与回滚指南

### 方式一（免编译）：下载 `v7-s7` Release 预编译包

前往 [GitHub Releases](https://github.com/hkebei/ninfer-orin-sm87/releases/tag/v7-s7) 下载 **`v7-s7`** 资产包（`ninfer-multicall-v7-s7-orin-sm87.tar.gz` 与 `SHA256SUMS.txt`）：

```bash
sha256sum -c SHA256SUMS.txt
mkdir -p /var/lib/llm/ninfer-v3
tar -xzf ninfer-multicall-v7-s7-orin-sm87.tar.gz -C /var/lib/llm/ninfer-v3
```

> **Tegra CUDA 12.2 运行时提醒**：`ninfer-multicall.s7` 依赖系统驱动 `libcuda.so.1` 以及 Tegra 原生 CUDA 12.2 运行时库（`libcudart.so.12`、`libcublas.so.12`、`libcublasLt.so.12`，位于 `lib/` 或系统的 Tegra CUDA 12.2 目录）。若从全新环境部署而非升级现有 `v5-tier3`/`v6-s6-hybrid` 环境，请确保 `lib/` 中放置的是 **Tegra 原生** CUDA 12.2 运行时库（可从 `v5-tier3` Release 压缩包的 `lib/` 提取，切勿使用 Docker 容器内 SBSA 库，否则会报 `cublasCreate failed (3)`）。

### 方式二（从源码编译 S7）：原生 ARM64 Docker 一键编译

```bash
git clone https://github.com/hkebei/ninfer-orin-sm87.git
cd ninfer-orin-sm87
mkdir -p work

docker run --rm -it \
  -v "$PWD:/io" \
  -v "$PWD/work:/work" \
  nvidia/cuda:12.2.2-devel-ubuntu20.04 \
  bash /io/scripts/build-s7-arm64-cuda122.sh
```

脚本将基于 `218ea01421bfbdd6152508b5960f59b7c6f8b939` 自动应用 `patches/s7-orin-sm87.patch`，构建纯 `sm_87` SASS（`0 PTX`）与静态 `libstdc++`，并在 `out/` 生成 `ninfer-multicall.s7` 与发布压缩包。

### 推荐启动配置（S7-C 纯 MTP 纯无损生产默认档）

```bash
# 1. 启动前回收 nvmap 页池
sync && echo 1 > /sys/module/nvmap/parameters/shrink_page_pools && echo 3 > /proc/sys/vm/drop_caches

# 2. 启动 S7-C（256K rk4v4 + GDN FP32 无损 + GPU Vision + disk PLE + 纯 MTP d3 lk3）
CUDA_MODULE_LOADING=LAZY \
NINFER_DEVICE_SPAN_CHUNKS=4 \
NINFER_MAX_LOGIT_ROWS=64 \
NINFER_DEVICE_PROFILES=/var/lib/llm/ninfer-v3/device-profiles-s7.json \
/var/lib/llm/ninfer-v3/bin/ninfer-serve \
  /path/to/models/Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer \
  --ngram-table /path/to/models/Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer \
  --host 0.0.0.0 --port 8080 --model-id qwen4-35b-a3b \
  --max-concurrency 1 --expert-residency device \
  --max-context 262144 --kv-capacity 262144 --kv-dtype rk4v4 --kv-resident all \
  --prefill-chunk 1024 --prefill-cublas --fast-prefill-kernel \
  --spec mtp --adaptive-mtp --draft-tokens 3 \
  --lookup-ngram 8 --lookup-draft-tokens 3 \
  --vision --cors --host-cache-mib 0 \
  --ngram-residency disk --ngram-io buffered \
  --response-store-max-mib 16 --media-cache-mib 128 --vision-max-merged 4096
```

> 若使用的 `.ninfer` 模型含 DFlash2 + `proposal/head` 并追求极致吞吐，可将 `--spec mtp --adaptive-mtp --draft-tokens 3` 切换为 **S7-A** `--spec hybrid --draft-tokens 4 --adaptive-mtp`（实测 `79.45 tok/s`）。生产完整 systemd 模板见 [`deploy/ninfer-serve.service`](deploy/ninfer-serve.service) 与 [`deploy/ninfer-serve.override.conf`](deploy/ninfer-serve.override.conf)。

### 从 `v7-s7` 回滚至 `v6-s6-hybrid`

将 `bin/ninfer-multicall` 软链切回 `ninfer-multicall.s6`、恢复 S6 备份配置（`override.conf.s6.bak` / `device-profiles-s6.json`），执行 `systemctl daemon-reload && systemctl restart ninfer-serve` 即可秒级回滚。

---

## 致谢与许可 / Acknowledgments & License

- 上游引擎：[`iamwavecut/ninfer-all`](https://github.com/iamwavecut/ninfer-all)（NInfer v3）与 [`Neroued/ninfer`](https://github.com/Neroued/ninfer)
- 模型与权重生态：[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)、[`SC117/Qwen4-35B-A3B-abliterated-UD-GGUF`](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF)、[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)、Unsloth `UD-IQ4_XS` 与 WaveCut NInfer v3 转换产物
- 本仓库自研补丁、构建/嫁接脚本、硬件校准档与文档基于 [MIT License](LICENSE) 开源；上游工程及模型权重遵循各自原有许可。

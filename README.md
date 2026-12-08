# ninfer-orin-sm87: NInfer v3 (`Qwen4-35B-A3B`) Port, S1–S6 Kernels & Hybrid Speculative Decoding for NVIDIA Orin

将上游 [`iamwavecut/ninfer-all`](https://github.com/iamwavecut/ninfer-all)（NInfer v3，当前已同步至 `2026-12-07.9` / `b6d5ef5d`）完整移植并深度优化至 **NVIDIA Orin (`Tegra234 / sm_87`)**。

在 32 GB 统一内存（可用约 28.7 GiB，0 swap）的 16-SM Orin 上，**单机满血纯无损运行 `Qwen4-35B-A3B`（UD-IQ4_XS 文本 + BF16 Vision + MTP + DFlash2 `--spec hybrid` + 10.73 GiB 磁盘 n-gram 表 + 256K `rk4v4` KV + GDN FP32）**，相比 S0 基线与 `llama.cpp` 实现全面突破：

- **5 题综合解码吞吐（`4,016` tokens，256K `rk4v4` + GDN FP32 + Vision）**：S0 基线 **`66.24 tok/s`** → S5 `d=1` **`71.72 tok/s`** → S4+S5 `adapt` **`72.40 tok/s`** → **S6 `--spec hybrid -d 4`** **`75.70 tok/s`**（SC117 `2026-12-07` 新 MTP 为 **`75.48 tok/s`**，总提速 **`+13.9% ~ +14.3%`**）
- **单场景峰值加速（12-07 新 MTP vs S0）**：`code` **`74.78 tok/s`（`+19.5%`**）、`math` **`86.01 tok/s`（`+27.0%`**）、`copy_edit` **`104.56 tok/s`（`+20.6%`**）、`json` **`58.95 tok/s`（`+3.4%`**），中文对话自动止损回落 MTP `d=1` 避免纯 DFlash2 掉速崩跌
- **100% 数学无损验证**：全部 15/15 组请求首 256 token 文本/ID 及全文 SHA256 与 S0 金标准 **100% 位级一致**；PPL 金标准回归 `en = 7.976301`、`zh = 11.609790`、`overall = 9.732213`（偏差 **`0.000000`**）
- **统一内存余量**：S6 `--spec hybrid -d 4` 生产稳态可用内存 **`~2.35 GiB`（`2,343 MiB`）**，压测全程最低 **`2,322 MiB`**（12-07 新 MTP）/ **`2,309 MiB`**（旧 MTP），Swap = `0 MiB`

---

## 最新版本：`v6-s6-hybrid` 核心更新（S1–S6 累积优化）

基于上游 [`iamwavecut/ninfer-all@b6d5ef5d8b90d96560b504bfa5b7096215dcc231`](https://github.com/iamwavecut/ninfer-all/commit/b6d5ef5d8b90d96560b504bfa5b7096215dcc231)（tag `2026-12-07.9`）的单一全量补丁 [`patches/s6-orin-sm87.patch`](patches/s6-orin-sm87.patch)：

1. **S1（上游 `2026-12-07.9` 对齐与 `#690 follow` 早期唤醒）**：
   - Rebase 至 `2026-12-07.9`（合入 `#681` 权重预读、`#690` drafted rounds 缩短与 512 环、`#691`/`#699`）；
   - 保留 Orin 专属 `NgramDraftPrefetch` 屏蔽（补丁 02）与纯主机侧 `hint_next()` + `#690 follow()` 早期通知（补丁 03）；
   - 加入 Orin 统一内存护栏（`NINFER_DEVICE_SPAN_CHUNKS=4`、`NINFER_MAX_LOGIT_ROWS=64`、跳过单轮 verify graph）。
2. **S2（GDN 延迟折叠与 QSA / HC / Q4_K 内核提速）**：
   - 将 GDN recurrent fold 延迟融合进下一轮 verify record 内核（`B4`）；
   - 新增逐位无损的多列共享扫描 QSA indexer 评分核（`D1`）；
   - 新增原生 `Q6_K` 超连接 `hc_up` 核与 GGUF 转换保真（`A2`），并为 `Q4_K` 稠密/proposal 头启用 `K=2048/4096` 静态展开（`A5`）。
3. **S4（削平 `w=2→3` / `w=4→5` 双断崖与修复 `--adaptive-mtp`）**：
   - 彻底削平 Orin `sm_87` MoE 解码在验证宽度 `w=2→3`（跳涨从 `+10.07 ms` 压至 `+4.75 ms`）与 `w=4→5`（从 `+12.44 ms` 压至 `+6.23 ms`）的双重占用率/溢出悬崖，`w=8` 验证吞吐升至 **`130.7 tok/s`**（S0 `102.9 tok/s`，**`+27.0%`**）；
   - `hc_up_mix_q8_kernel` 权重改走 SMEM 解码，每线程减压 64 寄存器；
   - 修复 `--adaptive-mtp` 跳过 `d=2` 的代价非单调缺陷，补全 `d=1/2/3` 平滑过渡与随机滞回控制，并加入宽验证图内存护栏。
4. **S5（16B SoA 重排、`sm_87` `cp.async` 双缓冲 GEMV 与 4 组层内算子融合）**：
   - 加载期原地 16 字节对齐 SoA 重排 `Q8_0`/`Q6_K` 稠密投影权重（`S5-1`）；
   - 为 `Q5_K`/`Q8_0`/`Q6_K`（`T=1..4`）实现 Ampere `sm_87` 专属 `cp.async` 两级跨行流水线 GEMV（`NINFER_VEC_CP_ASYNC=1`，`S5-2`）；
   - 4 组层内融合（`S5-3A/B/C/D`）：`rmsnorm + q8_1`、`sparse_attention merge + sigmoid_mul + q8_1`、`hyper_connection up_mix + q8_1`、`hc_down + MoE decode prep/zero`。
5. **S6（`--spec hybrid` MTP+DFlash2 常驻自适应切换 & 共享 `proposal/head` 修复）**：
   - 实现 MTP + DFlash2 双草稿器常驻内存的在线分段自适应切换（`S6-1` / `S6-1b`）：零税率复用 tap 特征、延迟批处理 catch-up、无偏探针 + 速度/熵退避分离，在代码/数学长串中自动切入 DFlash2 `d=4` 爆发加速，在中文/低确定性段落毫秒级止损回退 MTP `d=1`；
   - **S6-1c 修复**：当工件同时含 `mtp`、`dflash2` 与 `proposal/head`（`prop65k`）时，`src/models/qwen4_exp/model.cpp` 改为单次绑定 `proposal/head`（`{"mtp/final_hidden", "dflash2/final_hidden"}`）并共享同一组权重，彻底解决 `--spec hybrid` 启动报 `proposal/head: duplicate model parameter declaration` 的问题。
   - **75 键 Orin `sm_87` 安全校准档**：新增 [`profiles/device-profiles-s6.json`](profiles/device-profiles-s6.json)（`route_catalog=ed67ff640d9311bb`），绕过上游 `ninfer-calibrate` 跑 `mxfp4` 越界崩溃问题。

---

## 适用环境 / Target Hardware & Software

| 项目 | 规格 |
|---|---|
| SoC / GPU | NVIDIA Orin (`Tegra234` / `sm_87` Ampere，16 SM @ 1275 MHz) |
| 内存 | 32 GB 统一内存（实测可用 ~28.7 GiB，0 swap） |
| 系统与驱动 | Linux `5.15.116-rt-tegra`（aarch64），glibc 2.31，系统驱动 CUDA 12.1 (`12010`) |
| 编译工具链 | 原生 ARM64 `nvidia/cuda:12.2.2-devel-ubuntu20.04`（nvcc 12.2.140 + g++-12，静态链接 `libstdc++`） |
| `ninfer-multicall.s6` 校验 | `269,719,528 B`，`638/638 sm_87` SASS，`0 PTX`，静态 `libstdc++`，`GLIBC <= 2.30`，SHA256 `91402edca9f4881d7044758f93d537f61bb8e2f0c377153a555f8b6abd2901f6` |
| 模型与特性 | `Qwen4-35B-A3B`（UD-IQ4_XS `.ninfer` v3 + BF16 Vision + MTP + DFlash2 + `prop65k` + 磁盘驻留 IQ4_NL n-gram 表） |

---

## 核心实测对比 / Orin P3663 Benchmark Summary

> 统一测试口径：256K `rk4v4` KV + GDN FP32（纯无损）+ GPU Vision + 磁盘 PLE（`--ngram-io buffered`），服务端 `temperature=0`、`seed=42`、`reasoning_effort="none"`、`prefix_cache_hit_tokens=0`。完整消融矩阵（含 `R(w)` 曲线、`cp.async` A/B、PPL 与老版 `v5-tier3` 长上下文数据）见 [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)。

| 评测题 (Prompt/Gen) | S0 (`v6 d1`) | S5 (`d=1 + lk3`) | S4+S5 (`adapt d3`) | 纯 `dflash2 d4` | **S6 `hybrid d4` (旧 MTP)** | **S6 `hybrid d4` (12-07 新 MTP)** | 12-07 新 MTP vs S0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `code` (225/800) | `62.60 t/s` | `65.39 t/s` | `67.49 t/s` | `69.36 t/s` | **`73.68 t/s`** | **`74.78 t/s`** | **`+19.5%`** |
| `json` (283/640) | `57.02 t/s` | `60.57 t/s` | `59.80 t/s` | `45.68 t/s`（回退） | **`59.02 t/s`** | **`58.95 t/s`** | **`+3.4%`** |
| `math` (285/1024) | `67.74 t/s` | `72.48 t/s` | `74.58 t/s` | `86.56 t/s` | **`85.67 t/s`** | **`86.01 t/s`** | **`+27.0%`** |
| `zh` (206/528) | `54.44 t/s` | `57.33 t/s` | `56.27 t/s` | `35.64 t/s`（回退） | **`55.05 t/s`** | **`53.05 t/s`** | `-2.6%` |
| `copy_edit` (1263/1024) | `86.70 t/s` | `103.90 t/s` | `104.48 t/s` | `105.57 t/s` | **`104.47 t/s`** | **`104.56 t/s`** | **`+20.6%`** |
| **5 题合计 (4,016 tok)** | `60.629 s` (`66.24`) | `55.992 s` (`71.72`) | `55.472 s` (`72.40`) | `61.891 s` (`64.89`) | **`53.049 s` (`75.70`)** | **`53.206 s` (`75.48`)** | **`+13.9%` / `+14.3%`** |
| 最低 `MemAvailable` | `2,455 MiB` | `3,234 MiB` | `3,254 MiB` | `3,079 MiB` | **`2,309 MiB`** | **`2,322 MiB`**（稳态 `2,343`） | 远超 1,200 MiB 红线 |
| SHA256 一致性 / PPL | 金标准 | `5/5` 一致 / Δ=`0.000000` | `5/5` 一致 | `5/5` 一致 | `5/5` 一致 | `5/5` 一致 | **100% 逐位无损** |

### 新旧 MTP 选型说明（SC117 2026-12-07 新版 vs 旧版）
- **升级 `2026-12-07` 新 MTP**：显著抬升理工类长窗口（`d=3`）命中率——`code` `d=3` 轮数由 `2 → 116`（`73.68 → 74.78 tok/s`）、`math` `d=3` 轮数由 `20 → 92`（`mtp_tps 65.2 → 90.2`，`85.67 → 86.01 tok/s`）、`json` 总接受率 `56.6% → 60.1%`，适合偏重代码、数学推理与结构化输出的场景；
- **保留旧版 MTP**：在自由中文长生成（`zh`）中稳态略高约 `+2 tok/s`（`55.05` vs `53.05 tok/s`）；
- **零重转可逆切换**：通过 [`scripts/graft_mtp_ninfer.py`](scripts/graft_mtp_ninfer.py) 仅原地等长替换 `.ninfer` 中 28 个 `mtp/*` 对象（文件总长变化 **`±0 B`**，主模型/Vision/DFlash2/Proposal 100% 不动），并可导出备份包一键还原。

---

## 仓库目录结构 / Repository Layout

```text
.
├── BASE_COMMIT.txt                                   # 上游 ninfer-all 基准提交 (b6d5ef5d / 2026-12-07.9) 与 S1-S6 累积说明
├── LICENSE                                           # MIT 协议（仅适用本仓库补丁/脚本/文档）
├── README.md                                         # 本说明文档
├── deploy/
│   ├── ninfer-serve.service                          # S6 Hybrid 生产 systemd 服务模板（256K rk4v4 + GDN FP32 + Vision + PLE disk）
│   ├── ninfer-serve.override.conf                    # 现有服务的 systemd drop-in override 脱敏模板
│   └── nvmap-preflight.sh                            # 启动前 nvmap 页池满血回收与可用内存检查脚本
├── docs/
│   ├── MODEL_AND_RUN_PARAMS.md                       # 运行模型、SC117 MTP 嫁接来源、DFlash2 与全参数详解
│   ├── PORT_NOTES.md                                 # sm_87 / CUDA 12.2 移植、S1-S6 演进与 S6-1c proposal/head 修复详述
│   └── BENCHMARKS.md                                 # 全量消融实验（v3/v5 + S0-S6 R(w)/CP_ASYNC/Hybrid/PPL/12-07 MTP）
├── patches/
│   ├── s6-orin-sm87.patch                            # [当前主推] 基于 b6d5ef5d 的 S1-S6 全量累积补丁（70 文件）
│   ├── ninfer-port-sm87-cuda122.patch                # [历史 v5] 基于 009f86c4 的合并补丁
│   └── ... (01-06, carbon_01-04 历史分拆补丁)
├── profiles/
│   ├── device-profiles-s6.json                       # [当前主推] S6 75 键 Orin sm_87 安全校准档（route_catalog=ed67ff640d9311bb）
│   └── device-profiles-orin-16sm.json                # [历史 v5] 16-SM Orin 75 键校准档
└── scripts/
    ├── build-s6-arm64-cuda122.sh                     # [当前主推] S6 原生 ARM64 Docker 一键编译 + 静态校验 + 打包脚本
    ├── graft_mtp_ninfer.py                           # SC117 2026-12-07 MTP 原地等长嫁接工具（支持全量 GGUF / BPDELTA1 / bundle 导出）
    ├── repack_dflash2_q4k.py                         # [可选实验] 离线将 DFlash2 投影/码本重打包为 Q4_K / Q4_0（生产默认纯无损）
    ├── build-arm64-cuda122.sh                        # [历史 v5] Docker 一键编译脚本
    └── trim_ninfer_proposal.py                       # 流式裁剪 .ninfer proposal_head（131K→65K，省 105 MiB）
```

---

## 快速安装、SC117 MTP 嫁接与回滚指南

### 方式一（免编译）：下载 `v6-s6-hybrid` Release 预编译包

前往 [GitHub Releases](https://github.com/hkebei/ninfer-orin-sm87/releases/tag/v6-s6-hybrid) 下载 **`v6-s6-hybrid`** 资产包（`ninfer-multicall-v6-s6-hybrid-orin-sm87.tar.gz` 与 `SHA256SUMS.txt`）：

```bash
sha256sum -c SHA256SUMS.txt
mkdir -p /var/lib/llm/ninfer-v3
tar -xzf ninfer-multicall-v6-s6-hybrid-orin-sm87.tar.gz -C /var/lib/llm/ninfer-v3
```

> **Tegra CUDA 12.2 运行时提醒**：`ninfer-multicall.s6` 依赖系统驱动 `libcuda.so.1` 以及 Tegra 原生 CUDA 12.2 运行时库（`libcudart.so.12`、`libcublas.so.12`、`libcublasLt.so.12`，位于 `lib/` 或系统的 Tegra CUDA 12.2 目录）。若从全新环境部署而非升级现有 `v5-tier3` 环境，请确保 `lib/` 中放置的是 **Tegra 原生** CUDA 12.2 运行时库（可从 `v5-tier3` Release 压缩包的 `lib/` 提取，切勿使用 Docker 容器内 SBSA 库，否则会报 `cublasCreate failed (3)`）。

### 方式二（从源码编译 S6）：原生 ARM64 Docker 一键编译

```bash
git clone https://github.com/hkebei/ninfer-orin-sm87.git
cd ninfer-orin-sm87
mkdir -p work

docker run --rm -it \
  -v "$PWD:/io" \
  -v "$PWD/work:/work" \
  nvidia/cuda:12.2.2-devel-ubuntu20.04 \
  bash /io/scripts/build-s6-arm64-cuda122.sh
```

脚本将基于 `b6d5ef5d8b90d96560b504bfa5b7096215dcc231` 自动应用 `patches/s6-orin-sm87.patch`，构建纯 `sm_87` SASS（`0 PTX`）与静态 `libstdc++`，并在 `out/` 生成 `ninfer-multicall.s6` 与发布压缩包。

### 推荐启动配置（S6 Hybrid 纯无损生产档）

```bash
# 1. 启动前回收 nvmap 页池
sync && echo 1 > /sys/module/nvmap/parameters/shrink_page_pools && echo 3 > /proc/sys/vm/drop_caches

# 2. 启动 S6 Hybrid（256K rk4v4 + GDN FP32 无损 + GPU Vision + disk PLE）
CUDA_MODULE_LOADING=LAZY \
NINFER_DEVICE_SPAN_CHUNKS=4 \
NINFER_MAX_LOGIT_ROWS=64 \
NINFER_DEVICE_PROFILES=/var/lib/llm/ninfer-v3/device-profiles-s6.json \
/var/lib/llm/ninfer-v3/bin/ninfer-serve \
  /path/to/models/Qwen4-35B-A3B-UD-IQ4_XS-dflash2-ninfer-v3-prop65k.ninfer \
  --ngram-table /path/to/models/Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer \
  --host 0.0.0.0 --port 8080 --model-id qwen4-35b-a3b \
  --max-concurrency 1 --expert-residency device \
  --max-context 262144 --kv-capacity 262144 --kv-dtype rk4v4 --kv-resident all \
  --prefill-chunk 1024 --prefill-cublas --fast-prefill-kernel \
  --spec hybrid --draft-tokens 4 --adaptive-mtp \
  --lookup-ngram 8 --lookup-draft-tokens 3 \
  --vision --cors --host-cache-mib 0 \
  --ngram-residency disk --ngram-io buffered \
  --response-store-max-mib 16 --media-cache-mib 64
```

> 若使用的 `.ninfer` 模型仅含 MTP 不含 DFlash2（如 `WaveCut` 预转换产物），请将 `--spec hybrid --draft-tokens 4` 替换为 `--spec mtp --draft-tokens 3 --adaptive-mtp`（S4+S5 已修复 `d=2` 跳过与双台阶断崖，实测 `72.40 tok/s`）。生产完整 systemd 模板见 [`deploy/ninfer-serve.service`](deploy/ninfer-serve.service) 与 [`deploy/ninfer-serve.override.conf`](deploy/ninfer-serve.override.conf)。

### SC117 `2026-12-07` 新版 MTP 原地等长嫁接教程

`SC117/Qwen4-35B-A3B-abliterated-UD-GGUF` 于 `2026-12-07` 同步了官方新版 MTP 权重，并提供仅 `566.4 MiB` 的 `BPDELTA1` 增量补丁 [`UD-IQ4_XS-mtp-20261207.bin`](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF/blob/main/mtp_patch/UD-IQ4_XS-mtp-20261207.bin)（SHA256 `3d8f427ad2f4c7fb3071c696a4276257cc7913eafb1844b5c5ab8795f41d9b13`）。使用 [`scripts/graft_mtp_ninfer.py`](scripts/graft_mtp_ninfer.py) 可在**不重新转换 20.5 GiB 主模型**的前提下，原地等长替换 `.ninfer` 内全部 28 个 `mtp/*` 对象（`597,505,536 B`，文件总大小变化 **`±0 B`**）：

```bash
# 0. 先备份原版 28 个 mtp/* 对象（使用旧版 Shard-1 GGUF 导出或对原 .ninfer 导出备份 bundle）
python3 scripts/graft_mtp_ninfer.py \
  --repo /path/to/ninfer-all \
  --header-or-artifact /path/to/target.ninfer \
  --gguf /path/to/old-UD-IQ4_XS-00001-of-00002.gguf \
  --export-bundle ./backups/mtp-pre-20261207

# 1. Dry-run 校验（对照 BPDELTA1 增量补丁，确认 28 个对象全部匹配）
python3 scripts/graft_mtp_ninfer.py \
  --repo /path/to/ninfer-all \
  --header-or-artifact /path/to/target.ninfer \
  --gguf /path/to/old-UD-IQ4_XS-00001-of-00002.gguf \
  --bpdelta /path/to/UD-IQ4_XS-mtp-20261207.bin \
  --dry-run

# 2A. 若本机直接操作 .ninfer：原地替换并做写后读回 SHA256 校验
python3 scripts/graft_mtp_ninfer.py \
  --repo /path/to/ninfer-all \
  --header-or-artifact /path/to/target.ninfer \
  --gguf /path/to/old-UD-IQ4_XS-00001-of-00002.gguf \
  --bpdelta /path/to/UD-IQ4_XS-mtp-20261207.bin \
  --in-place

# 2B. 若 Orin 端无 Python/PyTorch 环境：在构建机导出独立增量包，拷到 Orin 用 node apply.sh 原地写入
python3 scripts/graft_mtp_ninfer.py \
  --repo /path/to/ninfer-all \
  --header-or-artifact ./header.bin \
  --gguf /path/to/old-UD-IQ4_XS-00001-of-00002.gguf \
  --bpdelta /path/to/UD-IQ4_XS-mtp-20261207.bin \
  --export-bundle ./mtp-20261207-bundle
# 在 Orin 上执行（含 SHA256 校验 + fsync + 读回校验）：
bash ./mtp-20261207-bundle/apply.sh /path/to/target.ninfer
```

### 从 `v6-s6-hybrid` 回滚至 `v5-tier3`（及 MTP 回滚）

1. **二进制与服务回滚**：将 `bin/ninfer-multicall` 切回 `v5-tier3` 二进制，环境变量 `NINFER_DEVICE_PROFILES` 切回 `device-profiles-orin-16sm.json`（移除 `NINFER_DEVICE_SPAN_CHUNKS` / `NINFER_MAX_LOGIT_ROWS`），参数切回 `--spec mtp --draft-tokens 1 --lookup-ngram 8 --lookup-draft-tokens 3`，执行 `systemctl daemon-reload && systemctl restart ninfer-serve`。
2. **MTP 权重回滚**：使用嫁接前导出的 `./backups/mtp-pre-20261207/apply.sh /path/to/target.ninfer` 即可原位还原旧版 MTP。

---

## 致谢与许可 / Acknowledgments & License

- 上游引擎：[`iamwavecut/ninfer-all`](https://github.com/iamwavecut/ninfer-all)（NInfer v3）与 [`Neroued/ninfer`](https://github.com/Neroued/ninfer)
- 模型与权重生态：[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)、[`SC117/Qwen4-35B-A3B-abliterated-UD-GGUF`](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF)、[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)、Unsloth `UD-IQ4_XS` 与 WaveCut NInfer v3 转换产物
- 本仓库自研补丁、构建/嫁接脚本、硬件校准档与文档基于 [MIT License](LICENSE) 开源；上游工程及模型权重遵循各自原有许可。

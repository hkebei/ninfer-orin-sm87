# Orin 实机运行模型、下载链接与完整启动参数

> 对应运行版本：[`v7-s7`](https://github.com/hkebei/ninfer-orin-sm87/releases/tag/v7-s7)（基于 `iamwavecut/ninfer-all@218ea014` / `2026-12-13.2` + `patches/s7-orin-sm87.patch` + 88 键 `device-profiles-s7.json`，默认生产采用 **S7-C 纯 MTP** 256K `rk4v4` + GDN FP32 纯无损 + GPU Vision + `--spec mtp --adaptive-mtp --draft-tokens 3` + `--lookup-ngram 8/3` + 磁盘 PLE；另提供 **S7-A** `--spec hybrid -d 4` 极速备选；向下兼容历史 [`v6-s6-hybrid`](https://github.com/hkebei/ninfer-orin-sm87/releases/tag/v6-s6-hybrid) 与 [`v5-tier3`](https://github.com/hkebei/ninfer-orin-sm87/releases/tag/v5-tier3)）  
> 目标硬件：NVIDIA Orin（32 GB 统一内存 / 约 28.7 GiB 可用，0 swap，`sm_87`，16 SM @ 1275 MHz，CUDA 12.1 驱动）

---

## 1. 运行模型名称与规格

- **服务模型 ID（`--model-id` / `/v1/models`）**：`qwen4-35b-a3b`
- **基础模型**：**`Qwen/Qwen4-35B-A3B`**（40 层混合架构：30 层 Gated DeltaNet + 10 层 QSA 稀疏注意力 + 256 路由专家/激活 8 个 + PLE/Engram n-gram 表 + MTP + 视觉塔）
- **实机加载元数据（`/v1/models` 实测）**：
  - 总参数量（`n_params`）：`36,611,373,680`（含文本、视觉塔、MTP 与 Proposal Head）
  - 词表大小（`n_vocab`）：`248,320`｜隐藏维度（`n_embd`）：`2048`
  - 原生训练上下文（`n_ctx_train`）：`1,048,576`｜实机配置上下文（`n_ctx`）：`262,144`（256K）
  - 权重格式（`ftype`）：`bf16+fp32+gguf_iq4_xs+gguf_q4_k+gguf_q5_k+gguf_q6_k+gguf_q8_0+int32`
  - 支持模态：`text`、`image`、`video`（`vision: true`）

---

## 2. 模型文件清单与官方下载链接

### 2.1 推荐方式：直接下载预转换 NInfer v3 产物（与 Orin 实机完全一致）

| 文件用途 | 文件名 | 精确大小 | HuggingFace 仓库与直接下载链接 | LFS SHA256 |
|---|---|---:|---|---|
| **主模型**（Text `UD-IQ4_XS` + Vision `BF16` + MTP + Proposal Head） | `Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer` | `21,638,727,424` B<br>（`~20.15 GiB`） | 仓库：[`WaveCut/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-v3`](https://huggingface.co/WaveCut/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-v3)<br>直链：[下载主模型 `.ninfer`](https://huggingface.co/WaveCut/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-v3/resolve/main/Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer) | `459e95f6b2699530268a5c631b23ed636c5d1dfffd725198303f581694ac9edd` |
| **独立 n-gram 表**（PLE/Engram `IQ4_NL`，磁盘驻留） | `Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer` | `11,520,262,144` B<br>（`~10.73 GiB`） | 仓库：[`WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-v3`](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-v3)<br>直链：[下载 n-gram 表 `.ninfer`](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-v3/resolve/main/Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer) | `3e80ff27db61a06ada8e8357b68be81318159396b86e38254c9fa235d56c7c24` |

> 可选 `hf` CLI 下载命令：
> ```bash
> hf download WaveCut/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-v3 \
>   Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer \
>   --local-dir /path/to/models/qwen4-ninfer
>
> hf download WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-v3 \
>   Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer \
>   --local-dir /path/to/models/qwen4-ninfer
> ```

### 2.2 上游原始模型与 GGUF 量化源（自行转换用）

| 来源 | 用途 | 链接 |
|---|---|---|
| 官方原版模型 | 提供 `*.json` 与 `tokenizer-compat/*` 配置（`e45bb952` 含 `2026-12-07` 新版 MTP） | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) |
| Unsloth GGUF 量化 | 提供 `UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`、`00002-of-00002.gguf` 与 `mmproj-BF16.gguf` | [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) |
| SC117 去拒绝版 + 12-07 MTP 增量补丁 | 提供 `UD-IQ4_XS` 去拒绝版 GGUF 与 `566.4 MiB` `BPDELTA1` 增量补丁 `mtp_patch/UD-IQ4_XS-mtp-20261207.bin`（SHA256 `3d8f427ad2f4c7fb3071c696a4276257cc7913eafb1844b5c5ab8795f41d9b13`） | [`SC117/Qwen4-35B-A3B-abliterated-UD-GGUF`](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF) |
| DFlash2 草稿权重 | 用于 `--spec hybrid` / `--spec dflash2`（转换时 `--components text,vision,mtp,dflash2 --proposal`） | [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) |

> **SC117 `2026-12-07` 新 MTP 嫁接与选型说明**：
> - 可使用 [`scripts/graft_mtp_ninfer.py`](../scripts/graft_mtp_ninfer.py) 基于旧版 GGUF + `UD-IQ4_XS-mtp-20261207.bin` 对现有 `.ninfer` 原地等长替换 28 个 `mtp/*` 对象（`±0 B` 体积变化，主模型/Vision/DFlash2/Proposal 逐字节不变）。
> - **选型**：12-07 新 MTP 在 `code`（`73.68 → 74.78 tok/s`）、`math`（`85.67 → 86.01 tok/s`、`d=3` 轮数 `20 → 92`）与 `json` 接受率（`56.6% → 60.1%`）表现更佳；旧版 MTP 在纯中文（`zh`）略高约 `+2 tok/s`（`55.05` vs `53.05 tok/s`）。
> - **可选实验工具**：[`scripts/repack_dflash2_q4k.py`](../scripts/repack_dflash2_q4k.py) 可离线将 DFlash2 投影重打包为 `Q4_K` / 码本 `Q4_0`（仅作省内存实验用途，生产默认使用纯无损权重）。

---

## 3. Orin 实机运行完整启动参数

### 3.1 启动前预处理（必选）

每次冷启动前清理 Tegra `nvmap` 滞留页池与文件系统页缓存（释放高达 ~3.68 GiB 统一内存）：

```bash
sync
echo 1 > /sys/module/nvmap/parameters/shrink_page_pools
echo 3 > /proc/sys/vm/drop_caches
```

### 3.2 环境变量（必选）

| 变量 | 值 | 作用 |
|---|---|---|
| `CUDA_MODULE_LOADING` | `LAZY` | **极关键**：避免 CUDA 12.1 驱动默认 `EAGER` 模式启动解压 fatbin 吃掉数 GiB `RssAnon`，立省 `+6.51 GiB` 内存 |
| `NINFER_DEVICE_SPAN_CHUNKS` | `4` | S1/S7 统一内存护栏：限制设备 span 分块预留，控制 256K 上下文内存峰值 |
| `NINFER_MAX_LOGIT_ROWS` | `64` | S1/S7 统一内存护栏：限制最大 logit 行工作区（配合 `c1024` 兼顾高吞吐与余量） |
| `NINFER_DEVICE_PROFILES` | `/var/lib/llm/ninfer-v3/device-profiles-s7.json` | 指向 S7 88 键 Orin 安全校准档（启用 `#710 gguf_shared_middle`，跳过校准并绕过上游 `mxfp4` 越界崩溃） |

### 3.3 实机运行命令行（S7-C 纯 MTP 纯无损生产默认档）

```bash
CUDA_MODULE_LOADING=LAZY \
NINFER_DEVICE_SPAN_CHUNKS=4 \
NINFER_MAX_LOGIT_ROWS=64 \
NINFER_DEVICE_PROFILES=/var/lib/llm/ninfer-v3/device-profiles-s7.json \
/var/lib/llm/ninfer-v3/bin/ninfer-serve \
  /path/to/models/qwen4-ninfer/Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer \
  --ngram-table /path/to/models/qwen4-ninfer/Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer \
  --host 0.0.0.0 --port 8080 \
  --model-id qwen4-35b-a3b \
  --max-concurrency 1 --expert-residency device \
  --max-context 262144 --kv-capacity 262144 --kv-dtype rk4v4 --kv-resident all \
  --prefill-chunk 1024 --prefill-cublas --fast-prefill-kernel \
  --spec mtp --adaptive-mtp --draft-tokens 3 \
  --lookup-ngram 8 --lookup-draft-tokens 3 \
  --vision --cors \
  --host-cache-mib 0 \
  --ngram-residency disk --ngram-io buffered \
  --response-store-max-mib 16 --media-cache-mib 128 --vision-max-merged 4096 \
  --request-log-jsonl /var/lib/llm/ninfer-v3/logs/ninfer_requests.jsonl \
  --request-log-max-mib 16 --request-log-keep 2 \
  --log-stats-interval-ms 5000
```

> 若模型含 DFlash2 + `proposal/head` 并追求极致吞吐，可将 `--spec mtp --adaptive-mtp --draft-tokens 3` 切换为 **S7-A** `--spec hybrid --draft-tokens 4 --adaptive-mtp`（5 题合计 `79.45 tok/s`，`min_MemAvail = 2,222 MiB`）。生产请勿开启 `--use-alt-prefix-caching` 或 `NINFER_HYBRID_TRACE`。

### 3.4 逐项参数说明

| 参数 | 取值 | 说明与实测依据 |
|---|---|---|
| 主位置参数 | `*.ninfer` | 主模型权重路径（S7-C 仅需 `text`、`vision`、`mtp` 与 `proposal/head`；若开启 S7-A `--spec hybrid` 还需含 `dflash2`） |
| `--ngram-table` | `Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer` | 独立 PLE/Engram n-gram 表路径 |
| `--host` / `--port` | `0.0.0.0` / `8080` | OpenAI 兼容 HTTP API 监听地址与端口 |
| `--model-id` | `qwen4-35b-a3b` | `/v1/models` 返回及请求匹配的模型标识 |
| `--max-concurrency` | `1` | 单路独占最大并发槽，确保 256K 上下文统一内存可控 |
| `--expert-residency` | `device` | MoE 专家全量驻留设备统一内存 |
| `--max-context` / `--kv-capacity` | `262144` / `262144` | 开启完整 256K 上下文窗口与 KV 容量 |
| `--kv-dtype` | `rk4v4` | 旋转 4-bit KV 量化（Orin 实测大幅优于 `nvfp4`：512 高思考 `50.4–51.7` vs `44.2 tok/s`，接受率 `74.4%` vs `52.7%`） |
| `--kv-resident` | `all` | 全层 KV 常驻设备 |
| `--prefill-chunk` | `1024` | 预填充块大小（配合以下两项把 10.5K/16.9K 预填充拉至最高 `933 tok/s`） |
| `--prefill-cublas` / `--fast-prefill-kernel` | 开启 | 使用 Tegra CUDA 12.2 cuBLAS 与快速预填充核 |
| `--spec` / `--draft-tokens` / `--adaptive-mtp` | `mtp` / `3` / 开启 | **S7-C 生产默认**：纯 MTP 自适应窗口（5 题综合 **`78.19 tok/s`**，最低内存余量 **`3,188 MiB`**；备选 S7-A `hybrid -d 4` 可达 **`79.45 tok/s`**、最低余量 `2,222 MiB`） |
| `--lookup-ngram` / `--lookup-draft-tokens` | `8` / `3` | 开启上下文匹配草稿（长文摘录提速，改代码/复述飙至 `112.59–112.95 tok/s`；不建议默认拉大至 `15/31`，以免拉低 `code`/`math`） |
| `--vision` / `--cors` | 开启 | 启用 GPU 视觉塔（`mmproj-BF16`）与跨域 HTTP 响应头 |
| `--host-cache-mib` | `0` | **必设**：关闭默认 `8192 MiB` 固定页主机前缀缓存，防直接 OOM |
| `--ngram-residency` / `--ngram-io` | `disk` / `buffered` | 10.73 GiB n-gram 表留盘并走 Linux page cache（比 `direct` 少 `44%` 停顿） |
| `--response-store-max-mib` / `--media-cache-mib` / `--vision-max-merged` | `16` / `128` / `4096` | 限制服务端响应存储、多媒体缓存与单次视觉合并 token 上限，防止长时间运行涨内存 |
| `--request-log-jsonl` / `-max-mib` / `-keep` / `--log-stats-interval-ms` | 日志轮转 `16 MiB × 2`，统计间隔 `5000 ms` | 可选观测日志参数，便于统计首字延迟、吞吐、接受率与停顿耗时 |

---

## 4. 配套部署参考

- 一键打包与系统服务配置模板见：[`deploy/ninfer-serve.service`](../deploy/ninfer-serve.service)、[`deploy/ninfer-serve.override.conf`](../deploy/ninfer-serve.override.conf) 与 [`deploy/nvmap-preflight.sh`](../deploy/nvmap-preflight.sh)
- 同口径基准压测数据见：[`docs/BENCHMARKS.md`](BENCHMARKS.md)

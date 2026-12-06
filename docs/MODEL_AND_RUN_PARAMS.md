# Orin 实机运行模型、下载链接与完整启动参数

> 对应运行版本：[`v5-tier3`](https://github.com/hkebei/ninfer-orin-sm87/releases/tag/v5-tier3)（合入补丁 `01 + 02 + 03 + 05 + 06 + carbon_01~04` + 75 键 GGUF 校准，默认推荐 **GDN FP32 纯无损** 256K `rk4v4` + GPU Vision + MTP `d1` + `--lookup-ngram 8/3` 生产档位 `M3`；可选 `--gdn-state-fp16` 与 `scripts/trim_ninfer_proposal.py` 裁剪 `prop65k`）  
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
| 官方原版模型 | 提供 `*.json` 与 `tokenizer-compat/*` 配置 | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) |
| Unsloth GGUF 量化 | 提供 `UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`、`00002-of-00002.gguf` 与 `mmproj-BF16.gguf` | [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) |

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
| `CUDA_MODULE_LOADING` | `LAZY` | **极关键**：避免 CUDA 12.1 驱动默认 `EAGER` 模式启动解压 568 MiB fatbin 吃掉 5.2 GiB `RssAnon`，立省 `+6.51 GiB` 内存 |
| `NINFER_DEVICE_PROFILES` | `/opt/ninfer-orin/device-profiles-orin-16sm.json` | 指向 16-SM Orin 预校准路由文件，跳过首次启动 5–10+ 分钟校准 |

### 3.3 实机运行命令行（`M3` 推荐全能档）

```bash
CUDA_MODULE_LOADING=LAZY \
NINFER_DEVICE_PROFILES=/opt/ninfer-orin/device-profiles-orin-16sm.json \
/opt/ninfer-orin/bin/ninfer-serve \
  /path/to/models/qwen4-ninfer/Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer \
  --ngram-table /path/to/models/qwen4-ninfer/Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer \
  --host 0.0.0.0 --port 8080 \
  --model-id qwen4-35b-a3b \
  --max-concurrency 1 --expert-residency device \
  --max-context 262144 --kv-capacity 262144 --kv-dtype rk4v4 --kv-resident all \
  --prefill-chunk 1024 --prefill-cublas --fast-prefill-kernel \
  --spec mtp --draft-tokens 1 \
  --lookup-ngram 8 --lookup-draft-tokens 3 \
  --vision --cors \
  --host-cache-mib 0 \
  --ngram-residency disk --ngram-io buffered \
  --response-store-max-mib 16 --media-cache-mib 64 \
  --request-log-jsonl /opt/ninfer-orin/logs/ninfer_requests.jsonl \
  --request-log-max-mib 16 --request-log-keep 2 \
  --log-stats-interval-ms 5000
```

### 3.4 逐项参数说明

| 参数 | 取值 | 说明与实测依据 |
|---|---|---|
| 主位置参数 | `Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer` | 主模型权重路径 |
| `--ngram-table` | `Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer` | 独立 PLE/Engram n-gram 表路径 |
| `--host` / `--port` | `0.0.0.0` / `8080` | OpenAI 兼容 HTTP API 监听地址与端口 |
| `--model-id` | `qwen4-35b-a3b` | `/v1/models` 返回及请求匹配的模型标识 |
| `--max-concurrency` | `1` | 单路独占最大并发槽，确保 256K 上下文统一内存可控 |
| `--expert-residency` | `device` | MoE 专家全量驻留设备统一内存 |
| `--max-context` / `--kv-capacity` | `262144` / `262144` | 开启完整 256K 上下文窗口与 KV 容量 |
| `--kv-dtype` | `rk4v4` | 旋转 4-bit KV 量化（Orin 实测大幅优于 `nvfp4`：512 高思考 `50.4–51.7` vs `44.2 tok/s`，接受率 `74.4%` vs `52.7%`） |
| `--kv-resident` | `all` | 全层 KV 常驻设备 |
| `--prefill-chunk` | `1024` | 预填充块大小（配合以下两项把 10.5K/16.9K 预填充拉至 `814–815 tok/s`） |
| `--prefill-cublas` / `--fast-prefill-kernel` | 开启 | 使用 Tegra CUDA 12.2 cuBLAS 与快速预填充核 |
| `--spec` / `--draft-tokens` | `mtp` / `1` | 开启 1 步 MTP 投机解码（16-SM Orin 最优，优于 `d2`/`d3`） |
| `--lookup-ngram` / `--lookup-draft-tokens` | `8` / `3` | 开启上下文匹配草稿（长文摘录提速 `+3%~8%`，改代码/复述飙至 `73.7–80.3 tok/s`） |
| `--vision` / `--cors` | 开启 | 启用 GPU 视觉塔（`mmproj-BF16`）与跨域 HTTP 响应头 |
| `--host-cache-mib` | `0` | **必设**：关闭默认 `8192 MiB` 固定页主机前缀缓存，防直接 OOM |
| `--ngram-residency` / `--ngram-io` | `disk` / `buffered` | 10.73 GiB n-gram 表留盘并走 Linux page cache（比 `direct` 少 `44%` 停顿） |
| `--response-store-max-mib` / `--media-cache-mib` | `16` / `64` | 限制服务端响应存储与多媒体缓存上限，防止长时间运行涨内存 |
| `--request-log-jsonl` / `-max-mib` / `-keep` / `--log-stats-interval-ms` | 日志轮转 `16 MiB × 2`，统计间隔 `5000 ms` | 可选观测日志参数，便于统计首字延迟、吞吐、接受率与停顿耗时 |

---

## 4. 配套部署参考

- 一键打包与系统服务配置模板见：[`deploy/ninfer-serve.service`](../deploy/ninfer-serve.service) 与 [`deploy/nvmap-preflight.sh`](../deploy/nvmap-preflight.sh)
- 同口径基准压测数据见：[`docs/BENCHMARKS.md`](BENCHMARKS.md)

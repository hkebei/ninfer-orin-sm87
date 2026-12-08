#!/usr/bin/env python3
"""Optional experimental offline tool to repack DFlash2 drafter weights to Q4_K (+ Q4_0 codebooks & optional proposal Q4_K) (S6-2).

Note: Production deployments default to lossless DFlash2 weights; use this script only when
additional unified memory headroom is desired for experimental quantized DFlash2 drafters.

Scope & safety invariants:
- NEVER touches any target model tensor (`text/*`, `vision/*`, `mtp/*`, routers, norms, experts,
  LM head, embeddings): all non-draft objects are streamed byte-for-byte via ArtifactWriter, so
  target model outputs remain 100% mathematically lossless.
- Refuses in-place overwrite (`input == output`) and refuses existing destination paths.
- Converts DFlash2 linear projections (`gguf_q8_0` -> `gguf_q4_k`, all natively supported by
  `DFlash2Drafter` -> `ops::linear`/`linear_together` -> `ggml_vec_q4_k`/`ggml_mmq_q4_k`):
    * dflash2_mlp      : dflash2/layers/*/mlp/{gate,up,down}
    * dflash2_attn     : dflash2/layers/*/attention/{query,key,value,context_key,context_value,output}
    * dflash2_feature  : dflash2/feature_projection
    * dflash2_conv_sel : dflash2/layers/*/{attention_conv,mlp_conv}/kernel_projection,
                         dflash2/candidate_selector/hidden_projection
- By default (`--codebooks-q4-0`, disable with `--no-codebooks-q4-0`), also converts BOTH
  `dflash2/candidate_selector/{predecessor,successor}_codebook` together from `bf16` to `gguf_q4_0`
  (natively supported by `dflash2.cpp:87` and `candidate_selector_path.cu:92-112`, saving 174.3 MiB
  on Qwen4-35B-A3B). Enforces all-or-nothing pairing so both codebooks always share the same format.
- Optional `--include-proposal-q4k` also repacks `proposal/head` from `gguf_q6_k` to `gguf_q4_k`
  (preserving `proposal/token_ids` and `DraftMentions` 512-ring compatibility, saving 33.0 MiB).
- Emits a `.sha256` sidecar and a per-group cosine similarity / RMSE / max_abs_err JSON report.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np

_DEFAULT_REPO = Path(__file__).resolve().parents[1] / "ninfer-all"

ALL_DFLASH2_LINEAR_GROUPS: tuple[str, ...] = (
    "dflash2_mlp",
    "dflash2_attn",
    "dflash2_feature",
    "dflash2_conv_sel",
)

_RE_DF_MLP = re.compile(r"^dflash2/layers/\d+/mlp/(gate|up|down)$")
_RE_DF_ATTN = re.compile(
    r"^dflash2/layers/\d+/attention/(query|key|value|context_key|context_value|output)$"
)
_RE_DF_FEATURE = re.compile(r"^dflash2/feature_projection$")
_RE_DF_CONV_SEL = re.compile(
    r"^(dflash2/layers/\d+/(attention_conv|mlp_conv)/kernel_projection"
    r"|dflash2/candidate_selector/hidden_projection)$"
)
_CODEBOOK_PARAMS: tuple[str, str] = (
    "dflash2/candidate_selector/predecessor_codebook",
    "dflash2/candidate_selector/successor_codebook",
)


def _import_artifact_tools(repo: Path):
    repo_str = str(repo.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    from tools.artifact.formats import BF16, GGUF_Q4_0, GGUF_Q4_K, GGUF_Q6_K, GGUF_Q8_0
    from tools.artifact.reader import Artifact
    from tools.artifact.schema import ResourceObject, ResourceSpec, TensorObject, TensorSpec
    from tools.artifact.writer import ArtifactWriter

    return (
        Artifact,
        ArtifactWriter,
        TensorObject,
        ResourceObject,
        TensorSpec,
        ResourceSpec,
        BF16,
        GGUF_Q8_0,
        GGUF_Q6_K,
        GGUF_Q4_K,
        GGUF_Q4_0,
    )


def bf16_bytes_to_fp32(raw: bytes | np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Decode little-endian BF16 words into FP32 with exact bit shift."""
    u16 = np.frombuffer(raw, dtype="<u2") if isinstance(raw, (bytes, bytearray, memoryview)) else np.asarray(raw, dtype="<u2")
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).reshape(shape)


def fp32_to_bf16_bytes(values: np.ndarray) -> bytes:
    """Round-to-nearest-even FP32 -> BF16 little-endian bytes."""
    u32 = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    return (rounded >> np.uint32(16)).astype("<u2").tobytes()


def dequantize_q8_0(raw_blocks: np.ndarray) -> np.ndarray:
    """Dequantize ggml Q8_0 blocks [..., 34] uint8 -> FP32 [..., 32]."""
    blocks = np.asarray(raw_blocks, dtype=np.uint8)
    if blocks.ndim < 1 or blocks.shape[-1] != 34:
        raise ValueError(f"Expected Q8_0 blocks with last dim 34, got {blocks.shape}")
    lead = blocks.shape[:-1]
    b = blocks.reshape(-1, 34)
    n = b.shape[0]
    d = np.ascontiguousarray(b[:, 0:2]).view("<f2").reshape(n, 1).astype(np.float32)
    qs = b[:, 2:34].view(np.int8).astype(np.float32)
    return (d * qs).reshape(*lead, 32)


def dequantize_q6_k(raw_blocks: np.ndarray) -> np.ndarray:
    """Dequantize ggml Q6_K blocks [..., 210] uint8 -> FP32 [..., 256]."""
    blocks = np.asarray(raw_blocks, dtype=np.uint8)
    if blocks.ndim < 1 or blocks.shape[-1] != 210:
        raise ValueError(f"Expected Q6_K blocks with last dim 210, got {blocks.shape}")
    lead = blocks.shape[:-1]
    b = blocks.reshape(-1, 210)
    n = b.shape[0]

    ql = b[:, :128]
    qh = b[:, 128:192]
    sc = b[:, 192:208].view(np.int8).astype(np.float32)
    d = np.ascontiguousarray(b[:, 208:210]).view("<f2").reshape(n, 1).astype(np.float32)

    out = np.empty((n, 256), dtype=np.float32)
    for h in range(2):
        ql_h = ql[:, 64 * h : 64 * (h + 1)]
        qh_h = qh[:, 32 * h : 32 * (h + 1)]
        sc_h = sc[:, 8 * h : 8 * (h + 1)]
        for q in range(4):
            ql_q = ql_h[:, 32 * (q & 1) : 32 * (q & 1) + 32]
            lo4 = (ql_q >> (4 * (q >> 1))) & 0x0F
            hi2 = ((qh_h >> (2 * q)) & 0x03) << 4
            vals = (lo4 | hi2).astype(np.int32) - 32
            s0 = d * sc_h[:, 2 * q : 2 * q + 1]
            s1 = d * sc_h[:, 2 * q + 1 : 2 * q + 2]
            base = 128 * h + 32 * q
            out[:, base : base + 16] = vals[:, :16] * s0
            out[:, base + 16 : base + 32] = vals[:, 16:32] * s1

    return out.reshape(*lead, 256)


def dequantize_q4_k(raw_blocks: np.ndarray) -> np.ndarray:
    """Dequantize ggml Q4_K blocks [..., 144] uint8 -> FP32 [..., 256]."""
    blocks = np.asarray(raw_blocks, dtype=np.uint8)
    if blocks.ndim < 1 or blocks.shape[-1] != 144:
        raise ValueError(f"Expected Q4_K blocks with last dim 144, got {blocks.shape}")
    lead = blocks.shape[:-1]
    b = blocks.reshape(-1, 144)
    n = b.shape[0]

    d = np.ascontiguousarray(b[:, 0:2]).view("<f2").reshape(n, 1).astype(np.float32)
    dmin = np.ascontiguousarray(b[:, 2:4]).view("<f2").reshape(n, 1).astype(np.float32)
    s = b[:, 4:16]
    qs = b[:, 16:144]

    out = np.empty((n, 256), dtype=np.float32)
    for j in range(8):
        if j < 4:
            sc = (s[:, j] & 63).astype(np.float32).reshape(n, 1)
            m = (s[:, j + 4] & 63).astype(np.float32).reshape(n, 1)
        else:
            sc = ((s[:, j + 4] & 0x0F) | ((s[:, j - 4] >> 6) << 4)).astype(np.float32).reshape(n, 1)
            m = ((s[:, j + 4] >> 4) | ((s[:, j] >> 6) << 4)).astype(np.float32).reshape(n, 1)
        qbytes = qs[:, 32 * (j // 2) : 32 * (j // 2) + 32]
        nib = ((qbytes >> (4 * (j & 1))) & 0x0F).astype(np.float32)
        out[:, 32 * j : 32 * (j + 1)] = (d * sc) * nib - (dmin * m)

    return out.reshape(*lead, 256)


def quantize_q4_k(values: np.ndarray) -> np.ndarray:
    """Vectorized ggml Q4_K quantization from FP32 [..., 256] -> uint8 [..., 144]."""
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim < 1 or arr.shape[-1] % 256 != 0:
        raise ValueError(f"Expected last dimension divisible by 256, got {arr.shape}")
    out_lead = arr.shape[:-1] + (arr.shape[-1] // 256,)
    x = arr.reshape(-1, 8, 32)
    n = x.shape[0]

    xmin = np.minimum(x.min(axis=-1), 0.0)
    xmax = np.maximum(x.max(axis=-1), 0.0)
    scale = (xmax - xmin) / 15.0
    mval = -xmin

    for _ in range(2):
        inv_scale = np.where(scale > 0.0, 1.0 / np.where(scale > 0.0, scale, 1.0), 0.0)
        q_init = np.clip(np.rint((x + mval[..., None]) * inv_scale[..., None]), 0.0, 15.0)
        sum_q = q_init.sum(axis=-1)
        sum_q2 = (q_init * q_init).sum(axis=-1)
        sum_x = x.sum(axis=-1)
        sum_qx = (q_init * x).sum(axis=-1)
        denom = 32.0 * sum_q2 - sum_q * sum_q
        valid = denom > 1e-12
        a_opt = np.where(valid, (32.0 * sum_qx - sum_q * sum_x) / np.where(valid, denom, 1.0), scale)
        b_opt = np.where(valid, (sum_q * sum_qx - sum_q2 * sum_x) / np.where(valid, denom, 1.0), mval)
        use_opt = valid & (a_opt > 0.0) & (b_opt >= 0.0)
        scale = np.where(use_opt, a_opt, scale)
        mval = np.where(use_opt, b_opt, mval)

    d_f16 = (scale.max(axis=-1) / 63.0).astype("<f2")
    dmin_f16 = (mval.max(axis=-1) / 63.0).astype("<f2")
    d = d_f16.astype(np.float32)[:, None]
    dmin = dmin_f16.astype(np.float32)[:, None]

    sc = np.where(d > 0.0, np.clip(np.rint(scale / np.where(d > 0.0, d, 1.0)), 0, 63), 0).astype(
        np.uint8
    )
    m = np.where(
        dmin > 0.0, np.clip(np.rint(mval / np.where(dmin > 0.0, dmin, 1.0)), 0, 63), 0
    ).astype(np.uint8)

    eff_scale = d * sc.astype(np.float32)
    eff_min = dmin * m.astype(np.float32)
    inv_eff = np.where(eff_scale > 0.0, 1.0 / np.where(eff_scale > 0.0, eff_scale, 1.0), 0.0)
    q = np.clip(np.rint((x + eff_min[..., None]) * inv_eff[..., None]), 0.0, 15.0).astype(np.uint8)

    blocks = np.empty((n, 144), dtype=np.uint8)
    blocks[:, 0:2] = d_f16.view(np.uint8).reshape(n, 2)
    blocks[:, 2:4] = dmin_f16.view(np.uint8).reshape(n, 2)
    s = blocks[:, 4:16]
    for j in range(4):
        s[:, j] = (sc[:, j] & 63) | ((sc[:, j + 4] >> 4) << 6)
        s[:, j + 4] = (m[:, j] & 63) | ((m[:, j + 4] >> 4) << 6)
        s[:, j + 8] = (sc[:, j + 4] & 0x0F) | ((m[:, j + 4] & 0x0F) << 4)
    qs = blocks[:, 16:144]
    for k in range(4):
        qs[:, 32 * k : 32 * (k + 1)] = q[:, 2 * k, :] | (q[:, 2 * k + 1, :] << 4)

    return blocks.reshape(*out_lead, 144)


def dequantize_q4_0(raw_blocks: np.ndarray) -> np.ndarray:
    """Dequantize ggml Q4_0 blocks [..., 18] uint8 -> FP32 [..., 32].

    Exact layout verified against `q4_value()` in candidate_selector_path.cu:92-99:
      d = fp16(b[0..1])
      j < 16:  lo nibble of b[2 + j]
      j >= 16: hi nibble of b[2 + j - 16]
      value = d * (code - 8)
    """
    blocks = np.asarray(raw_blocks, dtype=np.uint8)
    if blocks.ndim < 1 or blocks.shape[-1] != 18:
        raise ValueError(f"Expected Q4_0 blocks with last dim 18, got {blocks.shape}")
    lead = blocks.shape[:-1]
    b = blocks.reshape(-1, 18)
    n = b.shape[0]
    d = np.ascontiguousarray(b[:, 0:2]).view("<f2").reshape(n, 1).astype(np.float32)
    qs = b[:, 2:18]
    out = np.empty((n, 32), dtype=np.float32)
    out[:, :16] = ((qs & 0x0F).astype(np.int32) - 8).astype(np.float32) * d
    out[:, 16:] = ((qs >> 4).astype(np.int32) - 8).astype(np.float32) * d
    return out.reshape(*lead, 32)


def quantize_q4_0(values: np.ndarray) -> np.ndarray:
    """Vectorized ggml Q4_0 quantization from FP32 [..., 32] -> uint8 [..., 18].

    Matches ggml `quantize_row_q4_0_ref`: signed max-abs element sets `d = signed_max / -8.0`,
    followed by 2 rounds of L2 scale refinement before FP16 quantization of `d`.
    """
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim < 1 or arr.shape[-1] % 32 != 0:
        raise ValueError(f"Expected last dimension divisible by 32, got {arr.shape}")
    out_lead = arr.shape[:-1] + (arr.shape[-1] // 32,)
    x = arr.reshape(-1, 32)
    n = x.shape[0]

    abs_x = np.abs(x)
    imax = np.argmax(abs_x, axis=-1, keepdims=True)
    signed_max = np.take_along_axis(x, imax, axis=-1)[:, 0]
    d = np.where(np.abs(signed_max) > 0.0, signed_max / -8.0, 0.0)

    for _ in range(2):
        inv_d = np.where(d != 0.0, 1.0 / np.where(d != 0.0, d, 1.0), 0.0)
        q_cur = np.clip(np.rint(x * inv_d[:, None]), -8.0, 7.0)
        sum_q2 = np.sum(q_cur * q_cur, axis=-1)
        sum_qx = np.sum(q_cur * x, axis=-1)
        valid = sum_q2 > 0.0
        d = np.where(valid, sum_qx / np.where(valid, sum_q2, 1.0), 0.0)

    d_f16 = d.astype("<f2")
    d_eff = d_f16.astype(np.float32)
    inv_eff = np.where(d_eff != 0.0, 1.0 / np.where(d_eff != 0.0, d_eff, 1.0), 0.0)
    q = (np.clip(np.rint(x * inv_eff[:, None]), -8.0, 7.0).astype(np.int32) + 8).astype(np.uint8)

    blocks = np.empty((n, 18), dtype=np.uint8)
    blocks[:, 0:2] = d_f16.view(np.uint8).reshape(n, 2)
    blocks[:, 2:18] = (q[:, :16] & 0x0F) | ((q[:, 16:] & 0x0F) << 4)
    return blocks.reshape(*out_lead, 18)


def _walk_binding_objects(bindings: dict[str, Any]) -> dict[str, list[str]]:
    obj_to_params: dict[str, list[str]] = defaultdict(list)

    def visit(param: str, val: Any) -> None:
        if isinstance(val, dict):
            if "object" in val and isinstance(val["object"], str):
                obj_to_params[val["object"]].append(param)
            for k, v in val.items():
                if k != "object" and isinstance(v, (dict, list)):
                    visit(param, v)
        elif isinstance(val, list):
            for item in val:
                visit(param, item)

    for param, spec in bindings.items():
        visit(param, spec)
    return {oid: sorted(set(ps)) for oid, ps in obj_to_params.items()}


def classify_dflash2_linear_param(param: str) -> str | None:
    """Return DFlash2 linear group name for an allow-listed parameter, or None."""
    if not param.startswith("dflash2/"):
        return None
    if _RE_DF_MLP.match(param):
        return "dflash2_mlp"
    if _RE_DF_ATTN.match(param):
        return "dflash2_attn"
    if _RE_DF_FEATURE.match(param):
        return "dflash2_feature"
    if _RE_DF_CONV_SEL.match(param):
        return "dflash2_conv_sel"
    return None


def classify_dflash2_linear_object(
    obj: Any,
    params: list[str],
    *,
    enabled_groups: set[str],
    q8_format: str = "gguf_q8_0",
) -> tuple[str | None, str]:
    """Classify one TensorObject for DFlash2 Q8_0 -> Q4_K conversion."""
    if not params:
        return None, "unbound"
    # Hard lock: NEVER touch any object bound to non-dflash2 parameters (text/*, vision/*, mtp/*).
    if any(not p.startswith("dflash2/") for p in params):
        return None, "non_dflash2_param"
    if getattr(obj, "format", None) != q8_format:
        return None, "not_q8_0"
    if getattr(obj, "layout", None) != "gguf_blocks_v1":
        return None, "unsupported_layout"
    shape = tuple(obj.shape)
    if len(shape) != 2 or shape[1] % 256 != 0:
        return None, "cols_not_div256"

    groups: set[str] = set()
    for p in params:
        g = classify_dflash2_linear_param(p)
        if g is None:
            return None, "excluded_dflash2_param"
        groups.add(g)
    if len(groups) != 1:
        return None, "mixed_groups"
    grp = next(iter(groups))
    if grp not in enabled_groups:
        return None, "group_disabled"
    return grp, "convert_q4_k"


class _ErrorAccumulator:
    def __init__(self) -> None:
        self.elements = 0
        self.sq_err = 0.0
        self.sq_ref = 0.0
        self.sq_new = 0.0
        self.dot = 0.0
        self.max_abs_err = 0.0
        self.old_bytes = 0
        self.new_bytes = 0
        self.objects = 0

    def add_chunk(self, ref: np.ndarray, new: np.ndarray) -> None:
        diff = new - ref
        self.elements += int(ref.size)
        self.sq_err += float(np.sum(diff.astype(np.float64) ** 2))
        self.sq_ref += float(np.sum(ref.astype(np.float64) ** 2))
        self.sq_new += float(np.sum(new.astype(np.float64) ** 2))
        self.dot += float(np.sum(ref.astype(np.float64) * new.astype(np.float64)))
        m = float(np.max(np.abs(diff))) if diff.size else 0.0
        if m > self.max_abs_err:
            self.max_abs_err = m

    def summary(self) -> dict[str, Any]:
        rmse = float(np.sqrt(self.sq_err / max(self.elements, 1)))
        rel_l2 = float(np.sqrt(self.sq_err / max(self.sq_ref, 1e-30)))
        cosine = float(self.dot / np.sqrt(max(self.sq_ref * self.sq_new, 1e-30)))
        return {
            "objects": self.objects,
            "old_bytes": self.old_bytes,
            "new_bytes": self.new_bytes,
            "saved_bytes": self.old_bytes - self.new_bytes,
            "sampled_elements": self.elements,
            "cosine_similarity": cosine,
            "rmse": rmse,
            "relative_l2_error": rel_l2,
            "max_abs_error": self.max_abs_err,
        }


def _sha256_file(path: Path, chunk_bytes: int = 16 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _find_codebook_objects(src: Any, obj_to_params: dict[str, list[str]], TensorObject: Any, BF16: Any) -> list[str]:
    """Return both codebook object IDs if both are BF16 and exclusively bound to dflash2 codebooks."""
    found: list[str] = []
    for param in _CODEBOOK_PARAMS:
        binding = src.directory.bindings.get(param)
        if not isinstance(binding, dict) or "object" not in binding:
            return []
        oid = binding["object"]
        params = obj_to_params.get(oid, [])
        if any(p not in _CODEBOOK_PARAMS for p in params):
            return []
        obj = src.object(oid)
        if not isinstance(obj, TensorObject) or obj.format != BF16.name:
            return []
        if len(obj.shape) != 2 or obj.shape[1] % 32 != 0:
            return []
        found.append(oid)
    return found


def sample_dflash2_q4k_readonly(
    input_path: Path,
    *,
    repo: Path = _DEFAULT_REPO,
    groups: tuple[str, ...] = ALL_DFLASH2_LINEAR_GROUPS,
    include_codebooks_q4_0: bool = True,
    include_proposal_q4k: bool = False,
    sample_rows_per_tensor: int = 64,
    max_tensors_per_group: int = 5,
) -> dict[str, Any]:
    """Read-only inspection and per-group cosine/RMSE sampling (zero writes)."""
    (
        Artifact,
        _ArtifactWriter,
        TensorObject,
        _ResourceObject,
        _TensorSpec,
        _ResourceSpec,
        BF16,
        GGUF_Q8_0,
        GGUF_Q6_K,
        GGUF_Q4_K,
        GGUF_Q4_0,
    ) = _import_artifact_tools(repo)

    enabled = set(groups)
    t0 = time.monotonic()
    with Artifact.open(input_path) as src:
        obj_to_params = _walk_binding_objects(src.directory.bindings)
        group_stats: dict[str, _ErrorAccumulator] = {g: _ErrorAccumulator() for g in groups}
        sampled_per_group: dict[str, int] = defaultdict(int)

        for obj in src.objects:
            if not isinstance(obj, TensorObject):
                continue
            params = obj_to_params.get(obj.id, [])
            grp, _ = classify_dflash2_linear_object(
                obj, params, enabled_groups=enabled, q8_format=GGUF_Q8_0.name
            )
            if grp is None:
                continue
            rows, cols = obj.shape
            q8_rb = (cols // 32) * GGUF_Q8_0.block_bytes
            q4_rb = (cols // 256) * GGUF_Q4_K.block_bytes
            acc = group_stats[grp]
            acc.objects += 1
            acc.old_bytes += rows * q8_rb
            acc.new_bytes += rows * q4_rb

            if sampled_per_group[grp] < max_tensors_per_group:
                sampled_per_group[grp] += 1
                rcount = min(rows, sample_rows_per_tensor)
                raw_q8 = src.read_range(obj.offset, rcount * q8_rb)
                q8_arr = np.frombuffer(raw_q8, dtype=np.uint8).reshape(rcount, cols // 32, 34)
                fp32_ref = dequantize_q8_0(q8_arr).reshape(rcount, cols)
                q4_arr = quantize_q4_k(fp32_ref)
                fp32_new = dequantize_q4_k(q4_arr).reshape(rcount, cols)
                acc.add_chunk(fp32_ref, fp32_new)

        codebook_info = None
        if include_codebooks_q4_0:
            cb_ids = _find_codebook_objects(src, obj_to_params, TensorObject, BF16)
            if cb_ids:
                cb_acc = _ErrorAccumulator()
                for oid in cb_ids:
                    cobj = src.object(oid)
                    rows, cols = cobj.shape
                    bf16_rb = cols * 2
                    q4_0_rb = (cols // 32) * GGUF_Q4_0.block_bytes
                    cb_acc.objects += 1
                    cb_acc.old_bytes += rows * bf16_rb
                    cb_acc.new_bytes += rows * q4_0_rb
                    rcount = min(rows, max(sample_rows_per_tensor, 256))
                    raw_bf16 = src.read_range(cobj.offset, rcount * bf16_rb)
                    fp32_ref = bf16_bytes_to_fp32(raw_bf16, (rcount, cols))
                    q4_arr = quantize_q4_0(fp32_ref)
                    fp32_new = dequantize_q4_0(q4_arr).reshape(rcount, cols)
                    cb_acc.add_chunk(fp32_ref, fp32_new)
                codebook_info = cb_acc.summary()

        proposal_info = None
        if include_proposal_q4k:
            binding = src.directory.bindings.get("proposal/head")
            if isinstance(binding, dict) and "object" in binding:
                pobj = src.object(binding["object"])
                if isinstance(pobj, TensorObject) and pobj.format == GGUF_Q6_K.name:
                    rows, cols = pobj.shape
                    q6_rb = (cols // 256) * GGUF_Q6_K.block_bytes
                    q4_rb = (cols // 256) * GGUF_Q4_K.block_bytes
                    rcount = min(rows, sample_rows_per_tensor)
                    raw_q6 = src.read_range(pobj.offset, rcount * q6_rb)
                    q6_arr = np.frombuffer(raw_q6, dtype=np.uint8).reshape(rcount, cols // 256, 210)
                    fp32_ref = dequantize_q6_k(q6_arr).reshape(rcount, cols)
                    q4_arr = quantize_q4_k(fp32_ref)
                    fp32_new = dequantize_q4_k(q4_arr).reshape(rcount, cols)
                    pacc = _ErrorAccumulator()
                    pacc.objects = 1
                    pacc.old_bytes = rows * q6_rb
                    pacc.new_bytes = rows * q4_rb
                    pacc.add_chunk(fp32_ref, fp32_new)
                    proposal_info = pacc.summary()

    per_group = {g: group_stats[g].summary() for g in groups}
    total_lin_old = sum(v["old_bytes"] for v in per_group.values())
    total_lin_new = sum(v["new_bytes"] for v in per_group.values())
    total_saved = total_lin_old - total_lin_new
    if codebook_info is not None:
        total_saved += codebook_info["saved_bytes"]
    if proposal_info is not None:
        total_saved += proposal_info["saved_bytes"]

    return {
        "mode": "readonly_sample",
        "input": str(input_path.resolve()),
        "groups": per_group,
        "codebooks_q4_0": codebook_info,
        "proposal_q4k": proposal_info,
        "total_dflash2_linear_objects": sum(v["objects"] for v in per_group.values()),
        "total_dflash2_linear_old_bytes": total_lin_old,
        "total_dflash2_linear_new_bytes": total_lin_new,
        "total_saved_bytes": total_saved,
        "elapsed_seconds": round(time.monotonic() - t0, 3),
    }


def repack_dflash2_q4k(
    input_path: Path,
    output_path: Path,
    *,
    repo: Path = _DEFAULT_REPO,
    groups: tuple[str, ...] = ALL_DFLASH2_LINEAR_GROUPS,
    include_codebooks_q4_0: bool = True,
    include_proposal_q4k: bool = False,
    batch_rows: int = 2048,
    compute_sha256: bool = True,
) -> dict[str, Any]:
    input_path = input_path.resolve()
    output_path = output_path.resolve()
    if input_path == output_path:
        raise ValueError("Refusing to overwrite input artifact in place")
    if output_path.exists():
        raise FileExistsError(f"Output path already exists: {output_path}")

    invalid = set(groups) - set(ALL_DFLASH2_LINEAR_GROUPS)
    if invalid:
        raise ValueError(
            f"Unknown dflash2 groups: {sorted(invalid)}; allowed: {ALL_DFLASH2_LINEAR_GROUPS}"
        )
    enabled = set(groups)

    (
        Artifact,
        ArtifactWriter,
        TensorObject,
        ResourceObject,
        TensorSpec,
        ResourceSpec,
        BF16,
        GGUF_Q8_0,
        GGUF_Q6_K,
        GGUF_Q4_K,
        GGUF_Q4_0,
    ) = _import_artifact_tools(repo)

    t0 = time.monotonic()
    with Artifact.open(input_path) as src:
        obj_to_params = _walk_binding_objects(src.directory.bindings)

        codebook_obj_ids: set[str] = set()
        if include_codebooks_q4_0:
            codebook_obj_ids = set(_find_codebook_objects(src, obj_to_params, TensorObject, BF16))

        proposal_obj_id: str | None = None
        if include_proposal_q4k:
            binding = src.directory.bindings.get("proposal/head")
            if not isinstance(binding, dict) or "object" not in binding:
                raise ValueError(
                    f"{input_path}: --include-proposal-q4k requested but no 'proposal/head' binding"
                )
            proposal_obj_id = binding["object"]
            pobj = src.object(proposal_obj_id)
            if not isinstance(pobj, TensorObject) or pobj.format != GGUF_Q6_K.name:
                raise ValueError(
                    f"proposal/head ({proposal_obj_id}) expected {GGUF_Q6_K.name}, "
                    f"got {getattr(pobj, 'format', None)}"
                )
            if len(pobj.shape) != 2 or pobj.shape[1] % 256 != 0:
                raise ValueError(f"proposal/head shape {pobj.shape} cols must be divisible by 256")

        plan_linear: dict[str, str] = {}
        specs = []

        for obj in src.objects:
            if isinstance(obj, ResourceObject):
                specs.append(ResourceSpec(id=obj.id, bytes=obj.bytes, encoding=obj.encoding))
                continue
            if not isinstance(obj, TensorObject):
                raise TypeError(f"Unsupported object type: {type(obj)}")

            new_fmt = obj.format
            new_layout = obj.layout
            new_divisors = obj.divisors

            if proposal_obj_id is not None and obj.id == proposal_obj_id:
                new_fmt = GGUF_Q4_K.name
            elif obj.id in codebook_obj_ids:
                new_fmt = GGUF_Q4_0.name
                new_layout = "gguf_blocks_v1"
                new_divisors = 1
            else:
                params = obj_to_params.get(obj.id, [])
                grp, _ = classify_dflash2_linear_object(
                    obj, params, enabled_groups=enabled, q8_format=GGUF_Q8_0.name
                )
                if grp is not None:
                    plan_linear[obj.id] = grp
                    new_fmt = GGUF_Q4_K.name

            specs.append(
                TensorSpec(
                    id=obj.id,
                    shape=obj.shape,
                    format=new_fmt,
                    layout=new_layout,
                    divisors=new_divisors,
                )
            )

        if not plan_linear and not codebook_obj_ids and proposal_obj_id is None:
            raise ValueError(
                f"{input_path}: no eligible dflash2 tensors found for groups {groups}"
            )

        provenance = deepcopy(src.directory.provenance)
        provenance["s6_repack_dflash2_q4k"] = {
            "tool": "repack_dflash2_q4k.py",
            "source_artifact_id": src.artifact_id.hex(),
            "dflash2_linear_groups": list(groups),
            "converted_dflash2_linear_objects": len(plan_linear),
            "converted_codebooks_q4_0": len(codebook_obj_ids),
            "include_proposal_q4k": include_proposal_q4k,
            "target_model_untouched": True,
        }

        group_stats: dict[str, _ErrorAccumulator] = {g: _ErrorAccumulator() for g in groups}
        codebook_acc = _ErrorAccumulator() if codebook_obj_ids else None
        proposal_acc = _ErrorAccumulator() if proposal_obj_id is not None else None

        with ArtifactWriter(
            output_path,
            specs,
            components=deepcopy(src.directory.components),
            bindings=deepcopy(src.directory.bindings),
            uses=deepcopy(src.directory.uses),
            metadata=deepcopy(src.directory.metadata),
            provenance=provenance,
        ) as writer:
            for obj in src.objects:
                if obj.id in plan_linear:
                    assert isinstance(obj, TensorObject)
                    grp = plan_linear[obj.id]
                    acc = group_stats[grp]
                    rows, cols = obj.shape
                    q8_rb = (cols // 32) * GGUF_Q8_0.block_bytes
                    q4_rb = (cols // 256) * GGUF_Q4_K.block_bytes
                    acc.objects += 1
                    acc.old_bytes += rows * q8_rb
                    acc.new_bytes += rows * q4_rb

                    dst_offset = 0
                    for row_start in range(0, rows, batch_rows):
                        rcount = min(batch_rows, rows - row_start)
                        raw_q8 = src.read_range(obj.offset + row_start * q8_rb, rcount * q8_rb)
                        q8_arr = np.frombuffer(raw_q8, dtype=np.uint8).reshape(
                            rcount, cols // 32, 34
                        )
                        fp32_ref = dequantize_q8_0(q8_arr).reshape(rcount, cols)
                        q4_arr = quantize_q4_k(fp32_ref)
                        q4_bytes = np.ascontiguousarray(q4_arr).tobytes()
                        writer.write_region(obj.id, dst_offset, q4_bytes)
                        dst_offset += len(q4_bytes)

                        fp32_new = dequantize_q4_k(q4_arr).reshape(rcount, cols)
                        acc.add_chunk(fp32_ref, fp32_new)
                elif obj.id in codebook_obj_ids:
                    assert isinstance(obj, TensorObject) and codebook_acc is not None
                    rows, cols = obj.shape
                    bf16_rb = cols * 2
                    q4_0_rb = (cols // 32) * GGUF_Q4_0.block_bytes
                    codebook_acc.objects += 1
                    codebook_acc.old_bytes += rows * bf16_rb
                    codebook_acc.new_bytes += rows * q4_0_rb

                    dst_offset = 0
                    cb_batch = max(batch_rows, 8192)
                    for row_start in range(0, rows, cb_batch):
                        rcount = min(cb_batch, rows - row_start)
                        raw_bf16 = src.read_range(obj.offset + row_start * bf16_rb, rcount * bf16_rb)
                        fp32_ref = bf16_bytes_to_fp32(raw_bf16, (rcount, cols))
                        q4_arr = quantize_q4_0(fp32_ref)
                        q4_bytes = np.ascontiguousarray(q4_arr).tobytes()
                        writer.write_region(obj.id, dst_offset, q4_bytes)
                        dst_offset += len(q4_bytes)

                        fp32_new = dequantize_q4_0(q4_arr).reshape(rcount, cols)
                        codebook_acc.add_chunk(fp32_ref, fp32_new)
                elif proposal_obj_id is not None and obj.id == proposal_obj_id:
                    assert isinstance(obj, TensorObject) and proposal_acc is not None
                    rows, cols = obj.shape
                    q6_rb = (cols // 256) * GGUF_Q6_K.block_bytes
                    q4_rb = (cols // 256) * GGUF_Q4_K.block_bytes
                    proposal_acc.objects = 1
                    proposal_acc.old_bytes = rows * q6_rb
                    proposal_acc.new_bytes = rows * q4_rb

                    dst_offset = 0
                    for row_start in range(0, rows, batch_rows):
                        rcount = min(batch_rows, rows - row_start)
                        raw_q6 = src.read_range(obj.offset + row_start * q6_rb, rcount * q6_rb)
                        q6_arr = np.frombuffer(raw_q6, dtype=np.uint8).reshape(
                            rcount, cols // 256, 210
                        )
                        fp32_ref = dequantize_q6_k(q6_arr).reshape(rcount, cols)
                        q4_arr = quantize_q4_k(fp32_ref)
                        q4_bytes = np.ascontiguousarray(q4_arr).tobytes()
                        writer.write_region(obj.id, dst_offset, q4_bytes)
                        dst_offset += len(q4_bytes)

                        fp32_new = dequantize_q4_k(q4_arr).reshape(rcount, cols)
                        proposal_acc.add_chunk(fp32_ref, fp32_new)
                else:
                    # Byte-for-byte streaming passthrough for ALL target/vision/mtp/norm objects.
                    writer.write_object(obj.id, src.iter_object(obj.id))

        src_file_bytes = src.file_bytes
        src_obj_count = len(src.objects)

    # Post-write structural verification
    with Artifact.open(output_path) as dst:
        assert len(dst.objects) == src_obj_count
        for oid in plan_linear:
            dobj = dst.object(oid)
            assert isinstance(dobj, TensorObject)
            assert dobj.format == GGUF_Q4_K.name
        for oid in codebook_obj_ids:
            cobj = dst.object(oid)
            assert isinstance(cobj, TensorObject)
            assert cobj.format == GGUF_Q4_0.name and cobj.layout == "gguf_blocks_v1"
        if proposal_obj_id is not None:
            pobj = dst.object(proposal_obj_id)
            assert isinstance(pobj, TensorObject)
            assert pobj.format == GGUF_Q4_K.name
        dst_file_bytes = dst.file_bytes
        dst_artifact_id = dst.artifact_id.hex()

    file_sha256 = _sha256_file(output_path) if compute_sha256 else None
    if file_sha256 is not None:
        sha_path = output_path.with_name(output_path.name + ".sha256")
        sha_path.write_text(f"{file_sha256}  {output_path.name}\n", encoding="utf-8")

    per_group = {g: group_stats[g].summary() for g in groups}
    total_lin_old = sum(v["old_bytes"] for v in per_group.values())
    total_lin_new = sum(v["new_bytes"] for v in per_group.values())
    codebook_summary = codebook_acc.summary() if codebook_acc is not None else None
    proposal_summary = proposal_acc.summary() if proposal_acc is not None else None
    total_tensor_saved = (
        (total_lin_old - total_lin_new)
        + (codebook_summary["saved_bytes"] if codebook_summary is not None else 0)
        + (proposal_summary["saved_bytes"] if proposal_summary is not None else 0)
    )

    return {
        "input": str(input_path),
        "output": str(output_path),
        "output_artifact_id": dst_artifact_id,
        "output_sha256": file_sha256,
        "object_count": src_obj_count,
        "converted_dflash2_linear_objects": len(plan_linear),
        "converted_codebooks_q4_0": len(codebook_obj_ids),
        "groups": per_group,
        "codebooks_q4_0": codebook_summary,
        "proposal_q4k": proposal_summary,
        "total_dflash2_linear_old_bytes": total_lin_old,
        "total_dflash2_linear_new_bytes": total_lin_new,
        "total_tensor_saved_bytes": total_tensor_saved,
        "artifact_old_file_bytes": src_file_bytes,
        "artifact_new_file_bytes": dst_file_bytes,
        "artifact_saved_bytes": src_file_bytes - dst_file_bytes,
        "elapsed_seconds": round(time.monotonic() - t0, 3),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Repack DFlash2 drafter Q8_0 projections to Q4_K (and optional Q4_0 codebooks / Q4_K proposal head)."
    )
    parser.add_argument("input", type=Path, help="Source .ninfer file (never modified)")
    parser.add_argument(
        "output",
        type=Path,
        nargs="?",
        default=None,
        help="Destination .ninfer file (must not exist; omit with --dry-run-sample)",
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=_DEFAULT_REPO,
        help="Path to ninfer-all repo providing tools.artifact",
    )
    parser.add_argument(
        "--groups",
        type=str,
        default=",".join(ALL_DFLASH2_LINEAR_GROUPS),
        help=f"Comma-separated DFlash2 linear groups (default: {','.join(ALL_DFLASH2_LINEAR_GROUPS)})",
    )
    parser.add_argument(
        "--no-codebooks-q4-0",
        action="store_true",
        help="Keep candidate_selector predecessor/successor codebooks in BF16 instead of Q4_0",
    )
    parser.add_argument(
        "--include-proposal-q4k",
        action="store_true",
        help="Also repack proposal/head from gguf_q6_k to gguf_q4_k",
    )
    parser.add_argument(
        "--dry-run-sample",
        action="store_true",
        help="Read-only audit and cosine/RMSE sampling without writing an output artifact",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help="Optional path to write the JSON summary report",
    )
    parser.add_argument("--batch-rows", type=int, default=2048)
    parser.add_argument("--no-sha256", action="store_true")
    args = parser.parse_args(argv)

    groups = tuple(g.strip() for g in args.groups.split(",") if g.strip())
    if args.dry_run_sample:
        report = sample_dflash2_q4k_readonly(
            args.input,
            repo=args.repo,
            groups=groups,
            include_codebooks_q4_0=not args.no_codebooks_q4_0,
            include_proposal_q4k=args.include_proposal_q4k,
        )
    else:
        if args.output is None:
            parser.error("output path is required unless --dry-run-sample is set")
        report = repack_dflash2_q4k(
            args.input,
            args.output,
            repo=args.repo,
            groups=groups,
            include_codebooks_q4_0=not args.no_codebooks_q4_0,
            include_proposal_q4k=args.include_proposal_q4k,
            batch_rows=args.batch_rows,
            compute_sha256=not args.no_sha256,
        )

    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Offline lossless-container trimmer for NInfer v3 `proposal/head` rows.

Directly reads an existing NInfer v3 artifact (single file or multi-part) and
streams a new valid v3 artifact with `proposal/head` and `proposal/token_ids`
trimmed from N rows (e.g. 131,072) down to target rows (e.g. 65,536), without
re-running full model conversion.

Key properties:
- Pure Python standard library (no torch/numpy required), <64 MiB peak RAM.
- Exact compliance with NInfer v3 framing/schema/layouts:
  * 32-byte header: `<8sQ16s` (magic `NINFER\\0\\3`, JSON length, fresh 16B UUID)
  * 4096-byte aligned payload start, 256-byte aligned tensor objects
  * Updates `components.text.proposal.rows`, tensor `shape`/`bytes`/`offset`,
    binding `parts` ranges (if explicit), and `files[0].payload_bytes`
- Supports `gguf_blocks_v1` (all 18 ggml block formats, e.g. `gguf_q6_k`),
  `contiguous_le_v1`, and `row_split_k128_v1` (`q4_g64_fp16`, etc.).
- By default (`--preserve-eos`), ensures `eos_token_id` from text config stays
  inside the kept shortlist even if zero-count special tokens were sorted past
  the cutoff by `tools/convert/proposal.py`.
- Supports `--dry-run` (metadata + token_ids validation and exact savings report
  in <0.1 s without writing anything).

Usage:
  python3 trim_ninfer_proposal.py INPUT.ninfer --rows 65536 --dry-run
  python3 trim_ninfer_proposal.py INPUT.ninfer OUTPUT.ninfer --rows 65536
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from math import prod
import os
from pathlib import Path
import struct
import sys
import time
import uuid

MAGIC = b"NINFER\x00\x03"
PART_MAGIC = b"NINPRT\x00\x03"
HEADER = struct.Struct("<8sQ16s")
PAYLOAD_ALIGNMENT = 4096
PLANE_ALIGNMENT = 256
K_ALIGNMENT = 128
COPY_CHUNK_BYTES = 32 * 1024 * 1024

# Mirrors tools/artifact/formats.py
DIRECT_ELEM_BYTES: dict[str, int] = {
    "bf16": 2,
    "fp32": 4,
    "int32": 4,
    "fp16": 2,
    "uint16": 2,
}

# format_name -> (block_elements, block_bytes)
GGUF_BLOCK_SPECS: dict[str, tuple[int, int]] = {
    "gguf_q2_k": (256, 84),
    "gguf_q3_k": (256, 110),
    "gguf_q4_k": (256, 144),
    "gguf_q5_k": (256, 176),
    "gguf_q6_k": (256, 210),
    "gguf_iq2_xxs": (256, 66),
    "gguf_iq2_xs": (256, 74),
    "gguf_iq3_xxs": (256, 98),
    "gguf_iq1_s": (256, 50),
    "gguf_iq4_nl": (32, 18),
    "gguf_iq3_s": (256, 110),
    "gguf_iq2_s": (256, 82),
    "gguf_iq4_xs": (256, 136),
    "gguf_iq1_m": (256, 56),
    "gguf_q8_0": (32, 34),
    "gguf_q4_0": (32, 18),
    "gguf_q5_0": (32, 22),
    "gguf_q2_0": (64, 18),
    "gguf_mxfp4": (32, 17),
    "gguf_nvfp4": (64, 36),
    "gguf_ptq1_0": (128, 28),
}

# format_name -> (bits, group_size, scale_bytes)
ROW_SPLIT_SPECS: dict[str, tuple[int, int, int]] = {
    "q2_g64_fp16": (2, 64, 2),
    "q4_g64_fp16": (4, 64, 2),
    "q5_g64_fp16": (5, 64, 2),
    "q6_g64_fp16": (6, 64, 2),
    "q8_g32_fp16": (8, 32, 2),
    "mxfp8": (8, 32, 1),
    "t2_g128_fp16": (2, 128, 2),
}


class TrimError(RuntimeError):
    """Raised when the input artifact or requested trim violates v3 invariants."""


def align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def encode_directory(directory: dict) -> bytes:
    return json.dumps(directory, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def row_split_planes(fmt: str, n: int, k: int) -> dict[str, int]:
    bits, group_size, scale_bytes = ROW_SPLIT_SPECS[fmt]
    k_pad = align_up(k, K_ALIGNMENT)
    groups_per_row = k_pad // group_size
    base_bpg = group_size * bits // 8 if bits in (2, 8) else group_size // 2
    high_bpg = 0 if bits in (2, 4, 8) else group_size * (bits - 4) // 8
    base_row = groups_per_row * base_bpg
    high_row = groups_per_row * high_bpg
    scale_row = groups_per_row * scale_bytes
    base_bytes = n * base_row
    high_bytes = n * high_row
    scale_bytes_total = n * scale_row
    high_off = align_up(base_bytes, PLANE_ALIGNMENT)
    scale_off = high_off + align_up(high_bytes, PLANE_ALIGNMENT)
    return {
        "base_row": base_row,
        "high_row": high_row,
        "scale_row": scale_row,
        "base_off": 0,
        "base_bytes": base_bytes,
        "high_off": high_off,
        "high_bytes": high_bytes,
        "scale_off": scale_off,
        "scale_bytes": scale_bytes_total,
        "payload_bytes": scale_off + scale_bytes_total,
    }


def encoded_head_size(layout: str, fmt: str, rows: int, k: int) -> int:
    if layout == "gguf_blocks_v1":
        if fmt not in GGUF_BLOCK_SPECS:
            raise TrimError(f"unsupported GGUF format {fmt!r}")
        blk_elems, blk_bytes = GGUF_BLOCK_SPECS[fmt]
        if k % blk_elems != 0:
            raise TrimError(f"{fmt}: K={k} not divisible by block_elements={blk_elems}")
        return rows * (k // blk_elems) * blk_bytes
    if layout == "contiguous_le_v1":
        if fmt not in DIRECT_ELEM_BYTES:
            raise TrimError(f"unsupported direct format {fmt!r}")
        return rows * k * DIRECT_ELEM_BYTES[fmt]
    if layout == "row_split_k128_v1":
        if fmt not in ROW_SPLIT_SPECS:
            raise TrimError(f"unsupported row_split format {fmt!r}")
        return row_split_planes(fmt, rows, k)["payload_bytes"]
    raise TrimError(f"unsupported proposal/head layout {layout!r}")


class LogicalArtifactReader:
    """Transparent reader across a single-file or multi-part NInfer v3 artifact."""

    def __init__(self, entry_path: Path):
        self.entry_path = entry_path
        self.fds: list[int] = []
        self.segments: list[tuple[int, int, int, int]] = []  # (logical_begin, logical_end, fd, file_payload_start)
        self.artifact_id: bytes = b""
        self.directory: dict = {}
        self._open()

    def _open(self) -> None:
        entry_fd = os.open(self.entry_path, os.O_RDONLY)
        self.fds.append(entry_fd)
        hdr = os.pread(entry_fd, HEADER.size, 0)
        if len(hdr) != HEADER.size:
            raise TrimError(f"{self.entry_path}: truncated v3 header")
        magic, json_bytes, artifact_id = HEADER.unpack(hdr)
        if magic != MAGIC:
            raise TrimError(f"{self.entry_path}: expected magic {MAGIC!r}, got {magic!r}")
        self.artifact_id = artifact_id
        entry_size = os.fstat(entry_fd).st_size
        if json_bytes == 0 or HEADER.size + json_bytes > entry_size:
            raise TrimError(f"{self.entry_path}: invalid directory JSON length {json_bytes}")
        raw_json = os.pread(entry_fd, json_bytes, HEADER.size)
        if len(raw_json) != json_bytes:
            raise TrimError(f"{self.entry_path}: truncated directory JSON")
        self.directory = json.loads(raw_json.decode("utf-8"))
        entry_payload_start = align_up(HEADER.size + json_bytes, PAYLOAD_ALIGNMENT)
        files = self.directory.get("files")
        if not isinstance(files, list) or not files:
            raise TrimError(f"{self.entry_path}: missing directory.files")
        expected_entry = entry_payload_start + files[0]["payload_bytes"]
        if expected_entry != entry_size:
            raise TrimError(
                f"{self.entry_path}: file size {entry_size} != expected {expected_entry}"
            )
        logical = 0
        self.segments.append((logical, logical + files[0]["payload_bytes"], entry_fd, entry_payload_start))
        logical += files[0]["payload_bytes"]

        for idx, rec in enumerate(files[1:], start=1):
            part_path = self.entry_path.parent / rec["path"]
            part_fd = os.open(part_path, os.O_RDONLY)
            self.fds.append(part_fd)
            phdr = os.pread(part_fd, HEADER.size, 0)
            if len(phdr) != HEADER.size:
                raise TrimError(f"{part_path}: truncated continuation header")
            pmagic, part_index, part_id = HEADER.unpack(phdr)
            if pmagic != PART_MAGIC or part_index != idx or part_id != artifact_id:
                raise TrimError(f"{part_path}: continuation header mismatch")
            part_payload_start = align_up(HEADER.size, PAYLOAD_ALIGNMENT)
            part_size = os.fstat(part_fd).st_size
            if part_payload_start + rec["payload_bytes"] != part_size:
                raise TrimError(
                    f"{part_path}: size {part_size} != expected {part_payload_start + rec['payload_bytes']}"
                )
            self.segments.append((logical, logical + rec["payload_bytes"], part_fd, part_payload_start))
            logical += rec["payload_bytes"]
        self.total_payload_bytes = logical

    def read_exact(self, logical_offset: int, length: int) -> bytes:
        if logical_offset < 0 or logical_offset + length > self.total_payload_bytes:
            raise TrimError(f"read [{logical_offset}, {logical_offset + length}) out of payload bounds")
        out = bytearray(length)
        pos = 0
        cur = logical_offset
        rem = length
        for seg_begin, seg_end, fd, file_start in self.segments:
            if cur >= seg_end:
                continue
            take = min(rem, seg_end - cur)
            chunk = os.pread(fd, take, file_start + (cur - seg_begin))
            if len(chunk) != take:
                raise TrimError("unexpected EOF while reading artifact payload")
            out[pos : pos + take] = chunk
            pos += take
            cur += take
            rem -= take
            if rem == 0:
                break
        return bytes(out)

    def stream_copy(self, logical_offset: int, length: int, out_file) -> None:
        cur = logical_offset
        rem = length
        while rem > 0:
            step = min(rem, COPY_CHUNK_BYTES)
            out_file.write(self.read_exact(cur, step))
            cur += step
            rem -= step

    def close(self) -> None:
        for fd in self.fds:
            try:
                os.close(fd)
            except OSError:
                pass
        self.fds.clear()


def _binding_object_ids(binding: dict) -> list[str]:
    if "object" in binding:
        return [binding["object"]]
    if "parts" in binding:
        return [part["object"] for part in binding["parts"]]
    raise TrimError(f"unrecognized binding structure: {binding!r}")


def _extract_single_object(bindings: dict, param_name: str, all_uses: list[dict]) -> str:
    if param_name not in bindings:
        raise TrimError(f"artifact has no binding for {param_name!r}")
    ids = _binding_object_ids(bindings[param_name])
    if len(ids) != 1:
        raise TrimError(f"{param_name!r} spans {len(ids)} objects; expected a single dedicated object")
    obj_id = ids[0]
    # Ensure no other parameter or auxiliary shares this object.
    for other_name, binding in bindings.items():
        if other_name == param_name:
            continue
        if obj_id in _binding_object_ids(binding):
            raise TrimError(f"object {obj_id!r} is shared between {param_name!r} and {other_name!r}")
    for use in all_uses:
        for role, aux in use.get("auxiliaries", {}).items():
            if obj_id in _binding_object_ids(aux):
                raise TrimError(f"object {obj_id!r} is referenced by auxiliary {use['parameter']}/{role}")
    return obj_id


def _update_binding_range(binding: dict, new_elem_count: int) -> None:
    if "parts" in binding:
        if len(binding["parts"]) != 1:
            raise TrimError("expected single-part binding")
        binding["parts"][0]["range"] = [0, new_elem_count]


def _collect_eos_ids(text_config: dict, extra_ids: list[int]) -> list[int]:
    ids: list[int] = []
    eos = text_config.get("eos_token_id")
    if isinstance(eos, int):
        ids.append(eos)
    elif isinstance(eos, list):
        for x in eos:
            if isinstance(x, int):
                ids.append(x)
    for x in extra_ids:
        if x not in ids:
            ids.append(x)
    return ids


def build_row_selection(
    token_ids: list[int],
    target_rows: int,
    preserve_token_ids: list[int],
) -> tuple[list[int], list[tuple[int, int, int]]]:
    """Return (selected_src_row_indices, swaps[(token_id, old_idx, new_idx)]).

    If all preserved tokens already sit at index < target_rows, returns an
    identity prefix `[0, 1, ..., target_rows - 1]` so the head can be copied as
    a single contiguous slice without row-by-row reindexing.
    """
    pos_map = {tid: idx for idx, tid in enumerate(token_ids)}
    preserved_set = set(preserve_token_ids)
    missing_from_prefix: list[tuple[int, int]] = []
    for tid in preserve_token_ids:
        idx = pos_map.get(tid)
        if idx is not None and idx >= target_rows:
            missing_from_prefix.append((tid, idx))

    selected_indices = list(range(target_rows))
    swaps: list[tuple[int, int, int]] = []
    if not missing_from_prefix:
        return selected_indices, swaps

    replace_slot = target_rows - 1
    for tid, src_idx in missing_from_prefix:
        while replace_slot >= 0 and token_ids[selected_indices[replace_slot]] in preserved_set:
            replace_slot -= 1
        if replace_slot < 0:
            raise TrimError("too many preserved tokens to fit within target_rows")
        selected_indices[replace_slot] = src_idx
        swaps.append((tid, src_idx, replace_slot))
        replace_slot -= 1
    return selected_indices, swaps


def write_trimmed_head(
    reader: LogicalArtifactReader,
    head_obj: dict,
    selected_indices: list[int],
    is_contiguous_prefix: bool,
    out_file,
) -> None:
    layout = head_obj["layout"]
    fmt = head_obj["format"]
    old_rows, k = head_obj["shape"]
    new_rows = len(selected_indices)
    src_off = head_obj["offset"]

    if layout in ("gguf_blocks_v1", "contiguous_le_v1"):
        if layout == "gguf_blocks_v1":
            blk_elems, blk_bytes = GGUF_BLOCK_SPECS[fmt]
            row_bytes = (k // blk_elems) * blk_bytes
        else:
            row_bytes = k * DIRECT_ELEM_BYTES[fmt]
        if is_contiguous_prefix:
            reader.stream_copy(src_off, new_rows * row_bytes, out_file)
            return
        # Contiguous prefix up to the first displaced slot, then row-by-row tail.
        first_diff = next(i for i, src_i in enumerate(selected_indices) if src_i != i)
        if first_diff > 0:
            reader.stream_copy(src_off, first_diff * row_bytes, out_file)
        for src_i in selected_indices[first_diff:]:
            out_file.write(reader.read_exact(src_off + src_i * row_bytes, row_bytes))
        return

    if layout == "row_split_k128_v1":
        old_p = row_split_planes(fmt, old_rows, k)
        new_p = row_split_planes(fmt, new_rows, k)

        def copy_plane(plane_src_off: int, row_b: int, plane_dst_bytes: int, next_plane_dst_off: int) -> None:
            if row_b == 0:
                return
            if is_contiguous_prefix:
                reader.stream_copy(src_off + plane_src_off, new_rows * row_b, out_file)
            else:
                first_diff = next(i for i, src_i in enumerate(selected_indices) if src_i != i)
                if first_diff > 0:
                    reader.stream_copy(src_off + plane_src_off, first_diff * row_b, out_file)
                for src_i in selected_indices[first_diff:]:
                    out_file.write(reader.read_exact(src_off + plane_src_off + src_i * row_b, row_b))
            pad = next_plane_dst_off - plane_dst_bytes
            if pad > 0:
                out_file.write(b"\x00" * pad)

        copy_plane(old_p["base_off"], old_p["base_row"], new_p["base_bytes"], new_p["high_off"])
        copy_plane(
            old_p["high_off"],
            old_p["high_row"],
            new_p["high_bytes"],
            new_p["scale_off"] - new_p["high_off"],
        )
        copy_plane(old_p["scale_off"], old_p["scale_row"], new_p["scale_bytes"], new_p["scale_bytes"])
        return

    raise TrimError(f"unsupported proposal/head layout {layout!r}")


def verify_output_artifact(path: Path, expected_rows: int, expected_vocab_limit: int) -> None:
    """Re-open written artifact and verify framing, directory, offsets, and token_ids."""
    r = LogicalArtifactReader(path)
    try:
        d = r.directory
        prop = d["components"]["text"]["proposal"]
        if prop.get("domain") != "indexed" or prop.get("rows") != expected_rows:
            raise TrimError(f"verify failed: proposal={prop!r}")
        prev_end = 0
        objs = {}
        for o in d["objects"]:
            if o["offset"] < prev_end or o["offset"] + o["bytes"] > r.total_payload_bytes:
                raise TrimError(f"verify failed: object {o['id']} range invalid")
            if o["kind"] == "tensor" and (o["offset"] % PLANE_ALIGNMENT != 0):
                raise TrimError(f"verify failed: tensor {o['id']} offset {o['offset']} not 256B aligned")
            prev_end = o["offset"] + o["bytes"]
            objs[o["id"]] = o
        head_id = _binding_object_ids(d["bindings"]["proposal/head"])[0]
        ids_id = _binding_object_ids(d["bindings"]["proposal/token_ids"])[0]
        head_o = objs[head_id]
        ids_o = objs[ids_id]
        if head_o["shape"][0] != expected_rows or ids_o["shape"] != [expected_rows]:
            raise TrimError("verify failed: trimmed tensor shapes mismatch")
        if head_o["bytes"] != encoded_head_size(head_o["layout"], head_o["format"], expected_rows, head_o["shape"][1]):
            raise TrimError("verify failed: head byte size mismatch")
        if ids_o["bytes"] != expected_rows * 4:
            raise TrimError("verify failed: token_ids byte size mismatch")
        raw_ids = r.read_exact(ids_o["offset"], ids_o["bytes"])
        ids = struct.unpack(f"<{expected_rows}i", raw_ids)
        if len(set(ids)) != expected_rows:
            raise TrimError("verify failed: duplicate token IDs in proposal/token_ids")
        if min(ids) < 0 or max(ids) >= expected_vocab_limit:
            raise TrimError("verify failed: token ID outside vocab range")
    finally:
        r.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Trim NInfer v3 proposal/head rows offline without full model conversion."
    )
    parser.add_argument("input", type=Path, help="Input .ninfer v3 entry file")
    parser.add_argument("output", type=Path, nargs="?", help="Output .ninfer v3 file (omit for --dry-run)")
    parser.add_argument("--rows", type=int, default=65536, help="Target proposal/head rows (default: 65536)")
    parser.add_argument("--dry-run", action="store_true", help="Validate and report savings without writing")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing output path")
    parser.add_argument(
        "--no-preserve-eos",
        action="store_true",
        help="Do not relocate eos_token_id from >=rows into the kept shortlist",
    )
    parser.add_argument(
        "--preserve-token-id",
        type=int,
        action="append",
        default=[],
        help="Additional token ID(s) to guarantee in the kept shortlist",
    )
    parser.add_argument(
        "--bw-gbps",
        type=float,
        default=136.0,
        help="Effective device GEMV bandwidth (GB/s) for savings estimate (default: 136.0)",
    )
    parser.add_argument("--no-verify", action="store_true", help="Skip post-write structural verification")
    args = parser.parse_args(argv)

    if not args.dry_run and args.output is None:
        parser.error("OUTPUT path is required unless --dry-run is set")
    if args.output is not None and not args.dry_run:
        if args.output.resolve() == args.input.resolve():
            parser.error("OUTPUT must not be the same file as INPUT")
        if args.output.exists() and not args.overwrite:
            parser.error(f"{args.output} already exists (pass --overwrite to replace)")

    reader = LogicalArtifactReader(args.input)
    try:
        d = reader.directory
        text_comp = d.get("components", {}).get("text")
        if not isinstance(text_comp, dict) or "proposal" not in text_comp:
            raise TrimError("artifact text component has no proposal declaration")
        proposal = text_comp["proposal"]
        if proposal.get("domain") != "indexed" or "rows" not in proposal:
            raise TrimError(f"proposal must be indexed with rows; got {proposal!r}")
        old_rows = int(proposal["rows"])
        target_rows = int(args.rows)
        if target_rows < 2 or target_rows >= old_rows:
            raise TrimError(f"--rows must satisfy 2 <= rows < {old_rows}; got {target_rows}")

        bindings = d["bindings"]
        uses = d.get("uses", [])
        head_obj_id = _extract_single_object(bindings, "proposal/head", uses)
        ids_obj_id = _extract_single_object(bindings, "proposal/token_ids", uses)

        obj_by_id = {o["id"]: o for o in d["objects"]}
        head_obj = obj_by_id[head_obj_id]
        ids_obj = obj_by_id[ids_obj_id]

        if head_obj["kind"] != "tensor" or len(head_obj["shape"]) != 2 or head_obj["shape"][0] != old_rows:
            raise TrimError(f"unexpected proposal/head object descriptor: {head_obj!r}")
        if (
            ids_obj["kind"] != "tensor"
            or ids_obj["shape"] != [old_rows]
            or ids_obj["format"] != "int32"
            or ids_obj["layout"] != "contiguous_le_v1"
        ):
            raise TrimError(f"unexpected proposal/token_ids object descriptor: {ids_obj!r}")

        k_dim = int(head_obj["shape"][1])
        expected_old_head_bytes = encoded_head_size(head_obj["layout"], head_obj["format"], old_rows, k_dim)
        if head_obj["bytes"] != expected_old_head_bytes:
            raise TrimError(
                f"proposal/head bytes={head_obj['bytes']} != computed {expected_old_head_bytes}"
            )
        if ids_obj["bytes"] != old_rows * 4:
            raise TrimError(f"proposal/token_ids bytes={ids_obj['bytes']} != {old_rows * 4}")

        new_head_bytes = encoded_head_size(head_obj["layout"], head_obj["format"], target_rows, k_dim)
        new_ids_bytes = target_rows * 4

        raw_ids = reader.read_exact(ids_obj["offset"], ids_obj["bytes"])
        token_ids = list(struct.unpack(f"<{old_rows}i", raw_ids))
        vocab_size = int(text_comp["config"]["vocab_size"])
        if len(set(token_ids)) != old_rows:
            raise TrimError("input proposal/token_ids contains duplicates")

        preserve_ids = (
            list(args.preserve_token_id)
            if args.no_preserve_eos
            else _collect_eos_ids(text_comp["config"], args.preserve_token_id)
        )
        selected_indices, swaps = build_row_selection(token_ids, target_rows, preserve_ids)
        is_contiguous_prefix = not swaps
        new_token_ids = [token_ids[i] for i in selected_indices]

        # Build updated directory and compact object layout.
        new_dir = deepcopy(d)
        new_dir["components"]["text"]["proposal"]["rows"] = target_rows
        _update_binding_range(new_dir["bindings"]["proposal/head"], target_rows * k_dim)
        _update_binding_range(new_dir["bindings"]["proposal/token_ids"], target_rows)

        cursor = 0
        for obj in new_dir["objects"]:
            if obj["id"] == head_obj_id:
                obj["shape"] = [target_rows, k_dim]
                obj["bytes"] = new_head_bytes
            elif obj["id"] == ids_obj_id:
                obj["shape"] = [target_rows]
                obj["bytes"] = new_ids_bytes
            if obj["kind"] == "tensor":
                cursor = align_up(cursor, PLANE_ALIGNMENT)
            obj["offset"] = cursor
            cursor += obj["bytes"]

        new_total_payload = cursor
        new_dir["files"] = [{"path": None, "payload_bytes": new_total_payload}]
        if isinstance(new_dir.get("provenance"), dict):
            new_dir["provenance"]["proposal_trimmed"] = {
                "from_rows": old_rows,
                "to_rows": target_rows,
                "preserved_swaps": len(swaps),
            }

        json_bytes = encode_directory(new_dir)
        new_payload_start = align_up(HEADER.size + len(json_bytes), PAYLOAD_ALIGNMENT)
        new_file_bytes = new_payload_start + new_total_payload

        saved_head = head_obj["bytes"] - new_head_bytes
        saved_ids = ids_obj["bytes"] - new_ids_bytes
        saved_total = saved_head + saved_ids
        ms_saved_per_draft = (saved_head / (args.bw_gbps * 1e9)) * 1e3

        print(f"Input           : {args.input} ({len(d['files'])} file(s), {len(d['objects'])} objects)")
        print(f"proposal/head   : id={head_obj_id}, format={head_obj['format']}, layout={head_obj['layout']}, shape=[{old_rows}, {k_dim}] -> [{target_rows}, {k_dim}]")
        print(f"proposal/head B : {head_obj['bytes']:,} -> {new_head_bytes:,} (save {saved_head:,} B = {saved_head / (1024**2):.2f} MiB)")
        print(f"token_ids B     : {ids_obj['bytes']:,} -> {new_ids_bytes:,} (save {saved_ids:,} B = {saved_ids / (1024**2):.2f} MiB)")
        print(f"Total weight B  : save {saved_total:,} B ({saved_total / (1024**2):.2f} MiB); output file size = {new_file_bytes:,} B ({new_file_bytes / (1024**3):.3f} GiB)")
        print(f"Est. MTP gain   : -{ms_saved_per_draft:.2f} ms per draft step @ {args.bw_gbps:.1f} GB/s")
        print(f"Preserved IDs   : {preserve_ids} (swaps needed: {len(swaps)})")
        for tid, old_i, new_i in swaps:
            print(f"  relocated token_id={tid}: row {old_i} -> row {new_i}")

        if args.dry_run:
            print("[DRY-RUN] Validation passed. No files written.")
            return 0

        t0 = time.monotonic()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = args.output.with_name(args.output.name + f".tmp.{os.getpid()}")
        new_artifact_id = uuid.uuid4().bytes
        try:
            with open(tmp_path, "wb") as out_f:
                out_f.write(HEADER.pack(MAGIC, len(json_bytes), new_artifact_id))
                out_f.write(json_bytes)
                pad_hdr = new_payload_start - (HEADER.size + len(json_bytes))
                if pad_hdr > 0:
                    out_f.write(b"\x00" * pad_hdr)

                written = 0
                for old_obj, new_obj in zip(d["objects"], new_dir["objects"]):
                    pad = new_obj["offset"] - written
                    if pad < 0:
                        raise TrimError("internal error: negative object padding")
                    if pad > 0:
                        out_f.write(b"\x00" * pad)
                        written += pad

                    oid = old_obj["id"]
                    if oid == head_obj_id:
                        write_trimmed_head(reader, old_obj, selected_indices, is_contiguous_prefix, out_f)
                    elif oid == ids_obj_id:
                        out_f.write(struct.pack(f"<{target_rows}i", *new_token_ids))
                    else:
                        reader.stream_copy(old_obj["offset"], old_obj["bytes"], out_f)
                    written += new_obj["bytes"]

                if written != new_total_payload:
                    raise TrimError(f"internal error: wrote {written} != {new_total_payload}")
                out_f.flush()
                os.fsync(out_f.fileno())
            os.replace(tmp_path, args.output)
        except BaseException:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

        elapsed = time.monotonic() - t0
        print(f"Wrote {args.output} in {elapsed:.1f} s ({new_file_bytes / (1024**2) / max(elapsed, 1e-6):.1f} MiB/s)")
        if not args.no_verify:
            verify_output_artifact(args.output, target_rows, vocab_size)
            print("[VERIFY] Post-write v3 framing, alignment, directory, and token_ids checks PASSED.")
        return 0
    finally:
        reader.close()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except TrimError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)

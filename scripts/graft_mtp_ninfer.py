#!/usr/bin/env python3
"""In-place equal-length MTP weight grafter for NInfer v3 artifacts (`ninfer-all` container).

Strictly follows `tools/convert/` and `tools/artifact/` contracts from `ninfer-all`:
- Resolves `text` and `mtp` configs, `bindings`, `uses` (including `prop65k`'s
  `("proposal/head", "mtp/final_hidden")`), and `objects` from a `.ninfer` entry
  or a backed-up v3 header (`header.bin`).
- Supports either a full upgraded GGUF (`--gguf NEW.gguf`) or a base GGUF header +
  SC117 `BPDELTA1` incremental patch (`--gguf BASE.gguf --bpdelta PATCH.bin`),
  reading `blk.40.*` directly from the patch spans without needing a 20.5 GiB copy.
- Verifies 1-to-1 match on object ID, format, layout, shape, exact byte length
  (±0 B file size change), and zero non-`mtp/` parameter sharing.
- Supports `--dry-run`, `--export-bundle DIR` (for zero-Python targets like Orin
  via `node`), and `--in-place` (direct local artifact update).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import struct
import sys
from typing import Any

import numpy as np
import torch

_DEFAULT_REPO = Path(__file__).resolve().parents[1] / "ninfer-all"
BPDELTA_MAGIC = b"BPDELTA1"
BPDELTA_HDR = struct.Struct("<8s32s32sQQ")
BPDELTA_REC = struct.Struct("<QQ")


def _ensure_repo(repo: Path) -> None:
    repo_str = str(repo.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)


def parse_bpdelta_toc(patch_path: Path) -> dict[str, Any]:
    with patch_path.open("rb") as pf:
        hdr = pf.read(BPDELTA_HDR.size)
        if len(hdr) != BPDELTA_HDR.size:
            raise ValueError(f"{patch_path}: truncated BPDELTA1 header")
        magic, src_sha, dst_sha, file_size, num_chunks = BPDELTA_HDR.unpack(hdr)
        if magic != BPDELTA_MAGIC:
            raise ValueError(f"{patch_path}: invalid magic {magic!r}")
        records: list[tuple[int, int, int]] = []
        prev_end = 0
        for idx in range(num_chunks):
            rec = pf.read(BPDELTA_REC.size)
            if len(rec) != BPDELTA_REC.size:
                raise ValueError(f"{patch_path}: truncated record {idx}")
            offset, length = BPDELTA_REC.unpack(rec)
            if length == 0 or offset < prev_end or offset + length > file_size:
                raise ValueError(f"{patch_path}: invalid record {idx}: [{offset}, {offset + length})")
            data_off = pf.tell()
            pf.seek(length, 1)
            records.append((offset, length, data_off))
            prev_end = offset + length
        if pf.read(1):
            raise ValueError(f"{patch_path}: unexpected trailing bytes")
    return {
        "old_sha256": src_sha.hex(),
        "new_sha256": dst_sha.hex(),
        "file_size": file_size,
        "num_chunks": num_chunks,
        "records": records,
    }


def open_mtp_gguf(gguf_path: Path, bpdelta_path: Path | None):
    from tools.convert.sources.gguf import GGUFFile

    if bpdelta_path is None:
        return GGUFFile(gguf_path)

    toc = parse_bpdelta_toc(bpdelta_path)

    class BpdeltaGGUFFile(GGUFFile):
        def __init__(self, path: Path, patch: Path, patch_toc: dict[str, Any]) -> None:
            super().__init__(path)
            if self.file_bytes != patch_toc["file_size"]:
                raise ValueError(
                    f"{path}: size {self.file_bytes} != BPDELTA1 file_size {patch_toc['file_size']}"
                )
            self._patch_path = patch
            self._patch_fh = patch.open("rb", buffering=0)
            self._patch_toc = patch_toc
            rec_by_span = {(off, length): data_off for off, length, data_off in patch_toc["records"]}
            self._tensor_patch: dict[str, int] = {}
            for name, info in self.tensors.items():
                if name.startswith("blk.40."):
                    span = (self.data_offset + info.offset, info.nbytes)
                    if span not in rec_by_span:
                        raise ValueError(
                            f"{name} span {span} missing in BPDELTA1 {patch}"
                        )
                    self._tensor_patch[name] = rec_by_span[span]
            if len(self._tensor_patch) != len(patch_toc["records"]):
                raise ValueError(
                    f"Matched {len(self._tensor_patch)} blk.40.* tensors vs "
                    f"{len(patch_toc['records'])} BPDELTA1 records"
                )

        def close(self) -> None:
            if getattr(self, "_patch_fh", None) is not None:
                self._patch_fh.close()
                self._patch_fh = None
            super().close()

        def tensor_bytes(
            self, name: str, byte_begin: int = 0, byte_end: int | None = None
        ) -> np.ndarray:
            if name not in self._tensor_patch:
                raise KeyError(
                    f"{name}: BpdeltaGGUFFile refuses reads outside BPDELTA1 blk.40.* tensors"
                )
            info = self.info(name)
            end = info.nbytes if byte_end is None else byte_end
            if not 0 <= byte_begin <= end <= info.nbytes:
                raise ValueError(f"{name}: byte range [{byte_begin},{end}) outside {info.nbytes}")
            self._patch_fh.seek(self._tensor_patch[name] + byte_begin)
            raw = self._patch_fh.read(end - byte_begin)
            if len(raw) != end - byte_begin:
                raise EOFError(f"{name}: short read from BPDELTA1 patch")
            return np.frombuffer(raw, dtype=np.uint8).copy()

    return BpdeltaGGUFFile(gguf_path, bpdelta_path, toc)


def read_v3_header(path: Path) -> tuple[bytes, bytes, dict[str, Any], int]:
    """Read v3 MAGIC + JSON directory + payload_offset from a .ninfer or header.bin."""
    from tools.artifact.framing import HEADER, MAGIC, PAYLOAD_ALIGNMENT
    from tools.artifact.layouts import align_up
    from tools.artifact.schema import decode_directory

    with path.open("rb") as f:
        hdr = f.read(HEADER.size)
        if len(hdr) != HEADER.size:
            raise ValueError(f"{path}: truncated v3 header")
        magic, json_bytes, artifact_id = HEADER.unpack(hdr)
        if magic != MAGIC:
            raise ValueError(f"{path}: bad v3 magic {magic!r}")
        raw_json = f.read(json_bytes)
        if len(raw_json) != json_bytes:
            raise ValueError(f"{path}: truncated directory JSON")
        directory = decode_directory(raw_json, entry_name=path.name)
        payload_offset = align_up(HEADER.size + json_bytes, PAYLOAD_ALIGNMENT)
    return artifact_id, raw_json, directory, payload_offset


def _walk_binding_objects(bindings: dict[str, Any]) -> dict[str, list[str]]:
    obj_params: dict[str, list[str]] = defaultdict(list)

    def walk(param: str, val: Any) -> None:
        if isinstance(val, dict):
            if "object" in val and isinstance(val["object"], str):
                obj_params[val["object"]].append(param)
            for k, v in val.items():
                if k != "object":
                    walk(param, v)
        elif isinstance(val, list):
            for x in val:
                walk(param, x)

    for k, v in bindings.items():
        walk(k, v)
    return {oid: sorted(set(ps)) for oid, ps in obj_params.items()}


class _DummyStore:
    def __init__(self) -> None:
        self.path = Path("<dummy-mtp-store>")

    def has(self, _name: str) -> bool:
        return False

    def logical_source(self, name: str, shape: tuple[int, ...]):
        from tools.convert.sources.logical import LogicalSource

        return LogicalSource(shape, name, lambda a, b: torch.empty(b - a, dtype=torch.bfloat16))

    def source(self, name: str, shape: tuple[int, ...], dtype=None):
        return self.logical_source(name, shape)


class _MemWriter:
    def __init__(self, obj_id: str, spec: Any, byte_len: int) -> None:
        from tools.artifact.schema import TensorObject

        self.obj = TensorObject(
            obj_id, spec.shape, spec.format, spec.layout, 0, byte_len, spec.divisors
        )
        self.by_id = {obj_id: self.obj}
        self.buf = bytearray(byte_len)

    def write_region(self, object_id: str, offset: int, data: bytes | bytearray | memoryview) -> None:
        mv = memoryview(data).cast("B")
        self.buf[offset : offset + len(mv)] = mv

    def write_zeros(self, object_id: str, offset: int, length: int) -> None:
        self.buf[offset : offset + length] = b"\x00" * length


def build_mtp_replacements(
    directory: Any,
    payload_offset: int,
    gguf_path: Path,
    bpdelta_path: Path | None,
) -> list[dict[str, Any]]:
    from tools.artifact.schema import TensorObject
    from tools.artifact.tensor_output import TensorOutput
    from tools.convert.model import Model
    from tools.convert.qwen3_5 import _Builder
    from tools.convert.qwen4_exp import _mtp
    from tools.convert.qwen4_exp_gguf import (
        _assign,
        _group_attention,
        _group_moe,
        mtp_sources,
        validate_mtp,
    )
    from tools.convert.recipe import Recipe

    if "text" not in directory.components or "mtp" not in directory.components:
        raise ValueError("Artifact directory must contain both 'text' and 'mtp' components")

    text_cfg = directory.components["text"]["config"]
    mtp_cfg = directory.components["mtp"]["config"]

    # Verify prop65k / proposal/head invariants when present
    prop_head_binding = directory.bindings.get("proposal/head")
    if prop_head_binding is not None:
        has_mtp_use = any(
            u.get("parameter") == "proposal/head" and u.get("input") == "mtp/final_hidden"
            for u in directory.uses
        )
        if not has_mtp_use:
            raise ValueError("proposal/head present but ('proposal/head', 'mtp/final_hidden') use missing")

    obj_params = _walk_binding_objects(directory.bindings)
    by_id = {obj.id: obj for obj in directory.objects}
    expected_mtp_ids = {
        oid for oid, ps in obj_params.items() if any(p.startswith("mtp/") for p in ps)
    }
    for oid in expected_mtp_ids:
        non_mtp = [p for p in obj_params[oid] if not p.startswith("mtp/")]
        if non_mtp:
            raise ValueError(f"{oid}: shared with non-mtp parameters {non_mtp}; refusing graft")

    with open_mtp_gguf(gguf_path, bpdelta_path) as gguf:
        validate_mtp(gguf, mtp_cfg["num_experts"], text_cfg)
        model = Model({"text": {"config": text_cfg}, "mtp": {"config": mtp_cfg, "target": "text"}})
        _mtp(_Builder(model), _DummyStore(), text_cfg, mtp_cfg)
        recipe = Recipe(model)
        found = mtp_sources(gguf, mtp_cfg["num_experts"], config=text_cfg)
        formats: dict[str, str] = {}
        for name, (src, encoded) in found.items():
            formats[name] = _assign(recipe, name, src, encoded, model)
        _group_attention(recipe, "mtp/layer/", formats)
        _group_moe(recipe, "mtp/layer/moe/", mtp_cfg["num_experts"], formats)
        prepared = recipe.prepare(device="cpu")

        if len(prepared.weights) != len(expected_mtp_ids):
            raise ValueError(
                f"Prepared {len(prepared.weights)} MTP jobs vs {len(expected_mtp_ids)} artifact objects"
            )

        replacements: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for job in prepared.weights:
            p0 = job.parameters[0]
            b_entry = directory.bindings.get(p0)
            if not isinstance(b_entry, dict):
                raise ValueError(f"Missing binding in target artifact for {p0}")
            art_oid = b_entry["object"] if "object" in b_entry else b_entry["parts"][0]["object"]
            if art_oid in seen_ids:
                raise ValueError(f"Duplicate target object mapping for {art_oid}")
            seen_ids.add(art_oid)

            art_obj = by_id[art_oid]
            if not isinstance(art_obj, TensorObject):
                raise ValueError(f"{art_oid} is not a TensorObject")
            if art_obj.format != job.spec.format:
                raise ValueError(f"{art_oid}: format {art_obj.format} != {job.spec.format}")
            if art_obj.layout != job.spec.layout:
                raise ValueError(f"{art_oid}: layout {art_obj.layout} != {job.spec.layout}")
            if tuple(art_obj.shape) != tuple(job.spec.shape):
                raise ValueError(f"{art_oid}: shape {art_obj.shape} != {job.spec.shape}")

            # Verify every parameter in job maps to the exact same art_oid
            for pname in job.parameters:
                pb = directory.bindings.get(pname)
                p_oid = pb["object"] if "object" in pb else pb["parts"][0]["object"]
                if p_oid != art_oid:
                    raise ValueError(f"{pname}: mapped to {p_oid} != {art_oid}")

            mw = _MemWriter(job.spec.id, job.spec, art_obj.bytes)
            job.prepared.produce(TensorOutput(mw, job.spec.id))
            data = bytes(mw.buf)
            if len(data) != art_obj.bytes:
                raise ValueError(f"{art_oid}: produced {len(data)} B != {art_obj.bytes} B")

            replacements.append(
                {
                    "id": art_oid,
                    "format": art_obj.format,
                    "layout": art_obj.layout,
                    "shape": list(art_obj.shape),
                    "payload_offset_rel": art_obj.offset,
                    "file_offset": payload_offset + art_obj.offset,
                    "bytes": art_obj.bytes,
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "params": sorted(obj_params[art_oid]),
                    "data": data,
                }
            )

        if seen_ids != expected_mtp_ids:
            raise ValueError(f"Object set mismatch: {expected_mtp_ids ^ seen_ids}")

    replacements.sort(key=lambda r: r["file_offset"])
    return replacements


def export_bundle(
    bundle_dir: Path,
    artifact_id: bytes,
    payload_offset: int,
    directory: Any,
    replacements: list[dict[str, Any]],
    old_manifest: dict[str, Any] | None,
) -> None:
    obj_dir = bundle_dir / "objects"
    obj_dir.mkdir(parents=True, exist_ok=True)
    old_by_id = {o["id"]: o for o in old_manifest["objects"]} if old_manifest else {}
    sha_lines: list[str] = []
    manifest_objs: list[dict[str, Any]] = []
    changed = 0
    for rec in replacements:
        rel_file = f"objects/{rec['id'].replace('/', '__')}.bin"
        out_path = bundle_dir / rel_file
        out_path.write_bytes(rec["data"])
        sha_lines.append(f"{rec['sha256']}  {rel_file}")
        old_sha = old_by_id[rec["id"]]["sha256"] if rec["id"] in old_by_id else None
        if old_sha is not None and old_sha != rec["sha256"]:
            changed += 1
        manifest_objs.append(
            {
                "id": rec["id"],
                "format": rec["format"],
                "layout": rec["layout"],
                "shape": rec["shape"],
                "payload_offset_rel": rec["payload_offset_rel"],
                "file_offset": rec["file_offset"],
                "bytes": rec["bytes"],
                "sha256": rec["sha256"],
                "old_sha256": old_sha,
                "changed": None if old_sha is None else (old_sha != rec["sha256"]),
                "file": rel_file,
                "params": rec["params"],
            }
        )

    expected_file_bytes = payload_offset + directory.payload_bytes
    manifest = {
        "artifact_id": artifact_id.hex(),
        "payload_offset": payload_offset,
        "expected_file_bytes": expected_file_bytes,
        "mtp_object_count": len(manifest_objs),
        "mtp_total_bytes": sum(o["bytes"] for o in manifest_objs),
        "changed_objects": changed if old_manifest else None,
        "objects": manifest_objs,
    }
    mpath = bundle_dir / "manifest.json"
    mbytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    mpath.write_bytes(mbytes)
    sha_lines.append(f"{hashlib.sha256(mbytes).hexdigest()}  manifest.json")
    (bundle_dir / "SHA256SUMS").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    apply_sh = """#!/usr/bin/env bash
set -euo pipefail
TARGET="${1:?Usage: $0 /path/to/target.ninfer}"
BUNDLE="$(cd "$(dirname "$0")" && pwd)"
cd "$BUNDLE"
sha256sum -c SHA256SUMS
NODE_BIN="${NODE_BIN:-$(command -v node || true)}"
if [[ -z "$NODE_BIN" ]]; then
  echo "ERROR: Node.js binary not found in PATH (set NODE_BIN=/path/to/node)" >&2
  exit 1
fi
"$NODE_BIN" - "$TARGET" << 'JSEOF'
const fs = require("fs");
const crypto = require("crypto");
const target = process.argv[2];
const m = JSON.parse(fs.readFileSync("manifest.json", "utf8"));
const st = fs.statSync(target);
if (st.size !== m.expected_file_bytes) {
  throw new Error(`Target size ${st.size} != expected ${m.expected_file_bytes}`);
}
const fd = fs.openSync(target, "r+");
const hdr = Buffer.alloc(32);
fs.readSync(fd, hdr, 0, 32, 0);
const aid = hdr.slice(16, 32).toString("hex");
if (aid !== m.artifact_id) {
  throw new Error(`artifact_id mismatch: ${aid} != ${m.artifact_id}`);
}
for (const o of m.objects) {
  const data = fs.readFileSync(o.file);
  if (data.length !== o.bytes) throw new Error("bundle size mismatch " + o.id);
  const sha = crypto.createHash("sha256").update(data).digest("hex");
  if (sha !== o.sha256) throw new Error("bundle sha mismatch " + o.id);
  let written = 0;
  while (written < data.length) {
    const n = fs.writeSync(fd, data, written, data.length - written, o.file_offset + written);
    if (n <= 0) throw new Error("short write on " + o.id);
    written += n;
  }
}
fs.fsyncSync(fd);
// Post-write readback verification of all 28 MTP objects
for (const o of m.objects) {
  const rbuf = Buffer.allocUnsafe(o.bytes);
  let got = 0;
  while (got < o.bytes) {
    const n = fs.readSync(fd, rbuf, got, o.bytes - got, o.file_offset + got);
    if (n <= 0) throw new Error("short readback on " + o.id);
    got += n;
  }
  const sha = crypto.createHash("sha256").update(rbuf).digest("hex");
  if (sha !== o.sha256) throw new Error("post-write readback sha mismatch on " + o.id);
}
fs.closeSync(fd);
console.log("GRAFTED & VERIFIED", m.mtp_object_count, "objects (", m.mtp_total_bytes, "bytes) in", target);
JSEOF
"""
    apply_path = bundle_dir / "apply.sh"
    apply_path.write_text(apply_sh, encoding="utf-8")
    apply_path.chmod(0o755)


def apply_in_place(
    artifact_path: Path,
    artifact_id: bytes,
    directory: Any,
    replacements: list[dict[str, Any]],
) -> None:
    expected_bytes = replacements[-1]["file_offset"] + replacements[-1]["bytes"]
    actual_bytes = artifact_path.stat().st_size
    if actual_bytes != directory.payload_bytes + (replacements[0]["file_offset"] - replacements[0]["payload_offset_rel"]):
        raise ValueError(f"{artifact_path}: file size mismatch")
    with artifact_path.open("r+b") as f:
        hdr = f.read(32)
        if hdr[16:32] != artifact_id:
            raise ValueError(f"{artifact_path}: artifact_id mismatch")
        for rec in replacements:
            f.seek(rec["file_offset"])
            f.write(rec["data"])
        f.flush()
        import os

        os.fsync(f.fileno())
        for rec in replacements:
            f.seek(rec["file_offset"])
            rb = f.read(rec["bytes"])
            if hashlib.sha256(rb).hexdigest() != rec["sha256"]:
                raise ValueError(f"{rec['id']}: post-write readback SHA-256 mismatch")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, default=_DEFAULT_REPO, help="Path to ninfer-all repo")
    ap.add_argument(
        "--header-or-artifact",
        type=Path,
        required=True,
        help="Target .ninfer file OR backed-up v3 header.bin",
    )
    ap.add_argument("--gguf", type=Path, required=True, help="GGUF Shard-1 (base or full upgraded)")
    ap.add_argument("--bpdelta", type=Path, default=None, help="Optional BPDELTA1 patch .bin")
    ap.add_argument("--old-manifest", type=Path, default=None, help="Optional backup manifest.json for diff summary")
    ap.add_argument("--dry-run", action="store_true", help="Verify only; write nothing")
    ap.add_argument("--export-bundle", type=Path, default=None, help="Write verified patch bundle to DIR")
    ap.add_argument("--in-place", action="store_true", help="Apply directly to --header-or-artifact")
    args = ap.parse_args(argv)

    _ensure_repo(args.repo)
    artifact_id, _raw_json, directory, payload_offset = read_v3_header(args.header_or_artifact)
    old_manifest = (
        json.loads(args.old_manifest.read_text(encoding="utf-8"))
        if args.old_manifest is not None
        else None
    )

    replacements = build_mtp_replacements(directory, payload_offset, args.gguf, args.bpdelta)
    total_bytes = sum(r["bytes"] for r in replacements)
    old_by_id = {o["id"]: o for o in old_manifest["objects"]} if old_manifest else {}
    changed = 0
    unchanged = 0
    for r in replacements:
        if r["id"] in old_by_id:
            if old_by_id[r["id"]]["sha256"] != r["sha256"]:
                changed += 1
            else:
                unchanged += 1
    print(
        f"Prepared {len(replacements)} MTP objects ({total_bytes:,} B); "
        f"artifact_id={artifact_id.hex()} payload_offset={payload_offset}",
        flush=True,
    )
    if old_manifest:
        print(f"Diff vs old manifest: changed={changed}, unchanged={unchanged}", flush=True)

    if args.dry_run:
        return 0
    if args.export_bundle is not None:
        export_bundle(args.export_bundle, artifact_id, payload_offset, directory, replacements, old_manifest)
        print(f"Exported verified bundle -> {args.export_bundle}", flush=True)
    if args.in_place:
        if args.header_or_artifact.name == "header.bin":
            raise ValueError("Refusing --in-place on header.bin; pass actual .ninfer file")
        apply_in_place(args.header_or_artifact, artifact_id, directory, replacements)
        print(f"Applied and readback-verified in-place -> {args.header_or_artifact}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

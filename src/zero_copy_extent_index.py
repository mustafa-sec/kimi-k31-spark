#!/usr/bin/env python3
"""
Builds a self-contained binary direct-I/O extent index (FK3X v2) for all 82,432 routed
experts of moonshotai/Kimi-K3.1-Pro directly inside the 96 official safetensors shards.

Verified empirically across the official HF shards: every K3.1 expert's 6 tensors
(w1.weight_packed, w1.weight_scale, w2.weight_packed, w2.weight_scale,
 w3.weight_packed, w3.weight_scale = 17,547,264 bytes) appear in exact deltafin raw-v1
order as ONE contiguous byte extent inside a single shard, saving 1.45 TB of duplicate
disk unpack on a single 4 TB DGX Spark.

Binary format (FK3X v2, little-endian):
  Header (28 bytes):
    4s magic = b"FK3X"
    u32 version = 2
    u32 n_layers (92, layers 1..92)
    u32 n_experts (896, experts 0..895)
    u32 n_shards
    u64 record_bytes (17547264)
  Shard table (n_shards entries):
    u32 path_len
    bytes[path_len] absolute shard path (UTF-8)
  Expert table (n_layers * n_experts entries, indexed by (layer-1)*n_experts + expert):
    u32 shard_id (0xFFFFFFFF if missing)
    u64 exact_off (exact byte offset of w1.weight_packed in shard)
    u32 flags (0 = native MXFP4 raw-v1)

Usage on spark once $KIMI_DIR/models/kimi-k3.1-pro finishes downloading:
    python3 zero_copy_extent_index.py $KIMI_DIR/models/kimi-k3.1-pro \
        $KIMI_DIR/tracks/track-b-kimi-k31-pro/kimi_extents.fk3x \
        --text-out $KIMI_DIR/tracks/track-b-kimi-k31-pro/kimi_ckpt_index.txt
"""
import argparse, json, os, struct, sys

EXPECTED_ORDER = [
    ("w1", "weight_packed", 5_505_024),
    ("w1", "weight_scale",    344_064),
    ("w2", "weight_packed", 5_505_024),
    ("w2", "weight_scale",    344_064),
    ("w3", "weight_packed", 5_505_024),
    ("w3", "weight_scale",    344_064),
]
EXPECTED_EXPERT_BYTES = sum(x[2] for x in EXPECTED_ORDER)  # 17,547,264
NUM_LAYERS = 92   # MoE layers 1..92 (layer 0 is dense)
NUM_EXPERTS = 896


def build_index(model_dir: str, out_path: str, text_out: str | None = None, allow_partial: bool = False):
    model_dir = os.path.abspath(model_dir)
    idx_file = os.path.join(model_dir, "model.safetensors.index.json")
    with open(idx_file) as f:
        wm = json.load(f)["weight_map"]

    all_shards = sorted(set(wm.values()))
    shards = []
    shard_headers = {}
    missing_shards = 0
    for s in all_shards:
        p = os.path.join(model_dir, s)
        if not os.path.exists(p):
            if allow_partial:
                missing_shards += 1
                continue
            raise FileNotFoundError(f"Missing shard: {p}")
        with open(p, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        shard_headers[s] = (8 + hdr_len, hdr)
        shards.append(s)
    shard_to_id = {s: i for i, s in enumerate(shards)}

    records = []
    text_lines = []
    contiguous_ok = 0
    skipped = 0
    aligned_4k = 0
    aligned_512 = 0

    for layer in range(1, NUM_LAYERS + 1):
        for exp in range(NUM_EXPERTS):
            prefix = f"language_model.model.layers.{layer}.block_sparse_moe.experts.{exp}."
            keys = [f"{prefix}{w}.{t}" for w, t, _ in EXPECTED_ORDER]
            s_set = {wm[k] for k in keys}
            assert len(s_set) == 1, f"L{layer} E{exp} spans multiple shards: {s_set}"
            shard = next(iter(s_set))
            if shard not in shard_headers:
                records.append((0xFFFFFFFF, 0, 0))
                skipped += 1
                continue
            base, hdr = shard_headers[shard]
            # Verify STRICT raw-v1 order and contiguity (no gaps, no reordering)
            first_off = base + hdr[keys[0]]["data_offsets"][0]
            cur = first_off
            for (w, t, expected_len), k in zip(EXPECTED_ORDER, keys):
                a, b = hdr[k]["data_offsets"]
                abs_a, abs_b = base + a, base + b
                assert abs_a == cur, f"Order/gap mismatch in L{layer} E{exp} {k}: expected {cur}, got {abs_a}"
                assert (abs_b - abs_a) == expected_len, (
                    f"Length mismatch in L{layer} E{exp} {k}: expected {expected_len}, got {abs_b - abs_a}"
                )
                cur = abs_b
            assert (cur - first_off) == EXPECTED_EXPERT_BYTES
            sid = shard_to_id[shard]
            records.append((sid, first_off, 0))
            if text_out:
                text_lines.append(f"{layer} {exp} {sid} {first_off}\n")
            contiguous_ok += 1
            if first_off % 4096 == 0:
                aligned_4k += 1
            if first_off % 512 == 0:
                aligned_512 += 1

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<4sIIIIQ", b"FK3X", 2, NUM_LAYERS, NUM_EXPERTS, len(shards), EXPECTED_EXPERT_BYTES))
        for s in shards:
            p_bytes = os.path.join(model_dir, s).encode("utf-8")
            f.write(struct.pack("<I", len(p_bytes)))
            f.write(p_bytes)
        for sid, exact_off, flags in records:
            f.write(struct.pack("<IQI", sid, exact_off, flags))

    if text_out:
        os.makedirs(os.path.dirname(os.path.abspath(text_out)), exist_ok=True)
        with open(text_out, "w") as f:
            f.write(f"shards {len(shards)}\n")
            for s in shards:
                f.write(os.path.join(model_dir, s) + "\n")
            f.writelines(text_lines)

    print(
        f"OK: verified {contiguous_ok}/{NUM_LAYERS*NUM_EXPERTS} strict raw-v1 contiguous extents "
        f"(skipped={skipped}, missing_shards={missing_shards}, 4KiB-aligned={aligned_4k}, 512B-aligned={aligned_512}) "
        f"-> {out_path} ({os.path.getsize(out_path):,} bytes)"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out_path")
    ap.add_argument("--text-out", default=None, help="Also emit ds4 text ckpt index")
    ap.add_argument("--allow-partial", action="store_true", help="Allow incomplete checkpoint directories")
    args = ap.parse_args()
    build_index(args.model_dir, args.out_path, args.text_out, args.allow_partial)

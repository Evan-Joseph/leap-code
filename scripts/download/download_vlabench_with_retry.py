#!/usr/bin/env python3
"""Download the VLABench evaluation suite, resuming via the Hugging Face CLI."""

import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

DIMENSIONS = ("M&T", "CommenSence", "Complex", "PhysicsLaw", "Semantic", "Spatial")
ALIASES = {"CommonSense": "CommenSence", "PhysicalLaw": "PhysicsLaw"}
DEFAULT_DIR = Path(__file__).resolve().parents[2] / "dataset" / "vlm_evaluation_v1.0"


def ensure_common_sense_alias(local_dir):
    target = local_dir / "CommenSence"
    alias = local_dir / "CommonSense"
    if not target.is_dir():
        return
    if alias.is_symlink():
        if os.readlink(alias) == target.name:
            return
        alias.unlink()
    if not alias.exists():
        alias.symlink_to(target.name, target_is_directory=True)


def verify_suite(local_dir):
    counts = {
        dim: sum(path.is_file() for path in
                 (local_dir / dim).glob("*/example*/output/operation_sequence.json"))
        for dim in DIMENSIONS
    }
    total = sum(counts.values())
    print(f"VLABench {local_dir}: {total}/4500 episodes across {counts}", flush=True)
    return total == 4500 and all(counts.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimensions", nargs="+", default=list(DIMENSIONS))
    parser.add_argument("--local-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--initial-sleep", type=int, default=60)
    parser.add_argument("--max-sleep", type=int, default=600)
    endpoint = parser.add_mutually_exclusive_group()
    endpoint.add_argument("--hf-endpoint", default=os.environ.get("HF_ENDPOINT") or "https://huggingface.co")
    endpoint.add_argument("--mirror", action="store_true", help="Use https://hf-mirror.com")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Print commands without downloading")
    mode.add_argument("--verify-only", action="store_true", help="Verify all six dimensions and exactly 4500 episodes")
    parser.add_argument("--ensure-alias", action="store_true", help="Create CommonSense alias after successful verification")
    args = parser.parse_args()

    root = DEFAULT_DIR.parents[1]
    local_dir = (root / args.local_dir.expanduser()).absolute()
    if args.verify_only:
        if not verify_suite(local_dir):
            return 1
        if args.ensure_alias:
            ensure_common_sense_alias(local_dir)
        return 0

    mapped_dims = [ALIASES.get(dim, dim) for dim in args.dimensions]
    dims = list(dict.fromkeys(mapped_dims))
    if invalid := set(dims).difference(DIMENSIONS):
        parser.error(f"Unknown dimensions: {', '.join(sorted(invalid))}")
    if args.max_workers < 1 or min(args.initial_sleep, args.max_sleep) < 0:
        parser.error("Expected positive max-workers and non-negative retry delays")

    cli = shutil.which("hf") or shutil.which("huggingface-cli")
    if cli is None and not args.dry_run:
        parser.error("Neither hf nor huggingface-cli is installed; install huggingface_hub first.")
    hf_endpoint = "https://hf-mirror.com" if args.mirror else args.hf_endpoint
    env = dict(os.environ, HF_ENDPOINT=hf_endpoint)
    env.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    env.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
    print("Dimensions: " + ", ".join(dims), flush=True)
    for given, actual in zip(args.dimensions, mapped_dims):
        if given != actual:
            print(f"Alias: {given} -> {actual}", flush=True)

    for dim in dims:
        cmd = [
            cli or "hf", "download", "VLABench/vlm_evaluation_v1.0",
            "--repo-type", "dataset", "--local-dir", str(local_dir),
            "--max-workers", str(args.max_workers), "--include", f"{dim}/**",
        ]
        print(f"HF_ENDPOINT={shlex.quote(hf_endpoint)} {shlex.join(cmd)}", flush=True)
        if args.dry_run:
            continue
        for attempt in (1, 2):
            status = subprocess.run(cmd, env=env, check=False).returncode
            if status == 0 and any((local_dir / dim).glob("*/example*/output/operation_sequence.json")):
                break
            print(f"{dim}: attempt {attempt} failed (CLI exit {status}, or no episodes found)", file=sys.stderr)
            if status < 0 or attempt == 2:
                return 1
            time.sleep(min(args.initial_sleep, args.max_sleep))

    if not args.dry_run:
        ensure_common_sense_alias(local_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

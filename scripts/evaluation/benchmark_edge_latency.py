#!/usr/bin/env python3
"""R1-10: single-request, batch-one VLABench latency on local CUDA, MPS, CPU or MLX.

HF accepts local unquantized checkpoints (and an optional unmerged PEFT adapter).
For MLX, point --model-path at an already converted local mlx-vlm checkpoint;
--quant describes its actual storage precision, it does not convert the model.
MLX adapters, if supplied, must be in native MLX format, not PEFT format.
No model downloads or conversions are performed.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import ctypes
import fcntl
import importlib.metadata
import json
import os
os.environ["MPLBACKEND"] = "Agg"
import platform
import random
import resource
import statistics
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from uuid import uuid4

import numpy as np

from run_vlm_evaluation_vllm import (
    CANONICAL_DIMENSIONS,
    DEFAULT_DATA_PATH,
    REPO_ROOT,
    load_vlabench_helpers,
    normalize_skill_sequence,
    parse_model_output,
    scoreable_sequence,
    build_messages_and_images,
    load_pre_prompt,
)

MIB = 1024 ** 2


def sample_episodes(data_path, num_samples, seed):
    """Stratify by official dimension; assign any remainder in canonical order."""
    per_dim, extra = divmod(num_samples, len(CANONICAL_DIMENSIONS))
    rng = random.Random(seed)
    samples = []
    for idx, (label, subdir) in enumerate(CANONICAL_DIMENSIONS):
        inputs = sorted((data_path / subdir).glob("*/example*/output/operation_sequence.json"))
        episodes = [path.parent.parent for path in inputs if path.is_file()]
        count = per_dim + (idx < extra)
        if not episodes or len(episodes) < count:
            raise ValueError(f"{label}: found {len(episodes)} episodes in {data_path}, need {max(count, 1)}")
        samples.extend((label, path) for path in rng.sample(episodes, count))
    rng.shuffle(samples)
    return samples


def load_request(episode, prompt, get_ti_list):
    input_dir = episode / "input"
    image_paths = [input_dir / name for name in ("input.png", "input_mask.png")]
    messages, images, _ = build_messages_and_images(
        {
            "pre_prompt": prompt,
            "input_pic": str(image_paths[0]),
            "input_pic_gt": str(image_paths[1]),
            "input_instruction": (input_dir / "instruction.txt").read_text(encoding="utf-8"),
        },
        get_ti_list,
    )
    if [image.size for image in images] != [(960, 960), (960, 960)]:
        raise ValueError(f"{episode}: expected two 960×960 images")
    return messages, images


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def hardware_fingerprint(device, torch=None):
    hardware = {
        "os": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "device": device,
        "device_name": platform.processor() or platform.machine(),
        "versions": {name: package_version(name) for name in
                     ("torch", "transformers", "peft", "bitsandbytes", "mlx", "mlx-vlm")},
    }
    if device.startswith("cuda"):
        props = torch.cuda.get_device_properties(device)
        hardware.update(device_name=props.name, gpu_memory_mb=props.total_memory / MIB,
                        cuda_version=torch.version.cuda, compute_capability=[props.major, props.minor])
    elif sys.platform == "darwin":
        # Query the exact sysctl rather than the CLI, which first enumerates
        # names and may be blocked in a macOS sandbox.
        sysctl = ctypes.CDLL(None).sysctlbyname
        sysctl.argtypes = (ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
                           ctypes.c_void_p, ctypes.c_size_t)
        brand = ctypes.create_string_buffer(256)
        length = ctypes.c_size_t(len(brand))
        if sysctl(b"machdep.cpu.brand_string", brand, ctypes.byref(length), None, 0) == 0:
            hardware["device_name"] = brand.value.decode()
        physical_memory = ctypes.c_uint64()
        length = ctypes.c_size_t(ctypes.sizeof(physical_memory))
        if sysctl(b"hw.memsize", ctypes.byref(physical_memory), ctypes.byref(length), None, 0) == 0:
            hardware["system_memory_mb"] = physical_memory.value / MIB
        else:
            hardware["system_memory_mb"] = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / MIB
    return hardware


def sample_memory(device, torch=None, mlx_memory=None):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    memory = {"peak_rss_mb": rss / (MIB if sys.platform == "darwin" else 1024)}
    if device.startswith("cuda"):
        memory.update(max_memory_allocated_mb=torch.cuda.max_memory_allocated(device) / MIB,
                      max_memory_reserved_mb=torch.cuda.max_memory_reserved(device) / MIB)
    elif device == "mps":
        memory.update(mps_current_allocated_mb=torch.mps.current_allocated_memory() / MIB,
                      mps_driver_allocated_mb=torch.mps.driver_allocated_memory() / MIB)
    elif mlx_memory is not None:
        memory["mlx_peak_memory_mb"] = mlx_memory.get_peak_memory() / MIB
    return memory


def weight_bytes(path):
    if path is None:
        return 0
    files = [*path.glob("*.safetensors"), *path.glob("pytorch_model*.bin"), *path.glob("adapter_model.bin")]
    if not files:
        raise ValueError(f"No local model weights found in {path}")
    return sum(file.stat().st_size for file in files)


def stream_hf(worker, model, tokenizer, batch, limit):
    import torch
    from transformers import TextIteratorStreamer

    class TokenClock(TextIteratorStreamer):
        # Text chunks are word-buffered. Timestamp CPU token IDs before decoding.
        def put(self, value):
            if not self.next_tokens_are_prompt:
                arrivals.append(time.perf_counter())
            super().put(value)

    arrivals = []
    streamer = TokenClock(tokenizer, skip_prompt=True, skip_special_tokens=True)

    @torch.inference_mode()
    def produce():
        try:
            model.generate(**batch, do_sample=False, num_beams=1, max_new_tokens=limit, streamer=streamer)
        except BaseException:
            # Unblock the consumer, then propagate the worker exception via result().
            streamer.on_finalized_text("", stream_end=True)
            raise

    future = worker.submit(produce)
    text = "".join(streamer)
    future.result()
    if not arrivals:
        raise RuntimeError("HF generated no output token events")
    return text, len(arrivals), arrivals[0], arrivals[-1], {}


def run_hf(args):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    device = args.device
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "cuda":
        device = "cuda:0"
    quantized = args.quant in {"int8", "int4"}
    if quantized and not device.startswith("cuda"):
        raise ValueError("HF INT8/INT4 requires CUDA with bitsandbytes. On Apple Silicon use a local quantized MLX checkpoint.")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but torch.cuda.is_available() is False.")
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is not available in this PyTorch build/host.")
    if quantized and package_version("bitsandbytes") is None:
        raise ValueError("HF INT8/INT4 requires bitsandbytes; install a CUDA-compatible bitsandbytes build.")
    if args.adapter_path and package_version("peft") is None:
        raise ValueError("--adapter-path with HF requires PEFT; install the peft package.")

    config = json.loads((args.model_path / "config.json").read_text(encoding="utf-8"))
    if config.get("quantization_config"):
        raise ValueError("HF expects an unquantized source checkpoint; use --quant to load via bitsandbytes.")
    dtype = {"none": "auto", "bf16": torch.bfloat16, "fp16": torch.float16}.get(args.quant, torch.bfloat16)
    load_kwargs = {"dtype": dtype, "local_files_only": True}
    if quantized:
        load_kwargs.update(
            device_map={"": device},
            quantization_config=BitsAndBytesConfig(
                load_in_8bit=args.quant == "int8", load_in_4bit=args.quant == "int4",
                llm_int8_skip_modules=["visual", "lm_head"],
                bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            ),
        )

    def synchronize():
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)
        elif device == "mps":
            torch.mps.synchronize()

    started = time.perf_counter()
    processor = AutoProcessor.from_pretrained(args.processor_path, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(args.model_path, **load_kwargs)
    if not quantized:
        model.to(device)
    if args.adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(
            model, str(args.adapter_path), is_trainable=False, local_files_only=True
        )
    model.eval()
    synchronize()
    load_time = time.perf_counter() - started
    param_count = model.get_nb_trainable_parameters()[1] if args.adapter_path else model.num_parameters()

    def generate(prompt, images):
        batch = processor(text=[prompt], images=images, return_tensors="pt").to(device)
        return stream_hf(worker, model, processor.tokenizer, batch, args.max_new_tokens)

    def reset_peak():
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(device)

    with ThreadPoolExecutor(max_workers=1) as worker:
        return measure(args, processor, generate, synchronize, hardware_fingerprint(device, torch),
                       lambda: sample_memory(device, torch), reset_peak, load_time, param_count,
                       str(model.dtype), model.get_memory_footprint())


def run_mlx(args):
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise ValueError("The MLX benchmark requires an Apple Silicon Mac.")
    if args.device not in {"auto", "mps", "metal"}:
        raise ValueError("MLX uses Apple Metal; use --device auto or metal.")
    try:
        import mlx.core as mx
        from mlx.utils import tree_flatten
        from mlx_vlm import load, stream_generate
    except ImportError as error:
        raise ValueError(f"MLX requires mlx-vlm and its dependencies (pip install mlx-vlm): {error}") from error

    config = json.loads((args.model_path / "config.json").read_text(encoding="utf-8"))
    quant_config = config.get("quantization") or config.get("quantization_config") or {}
    bits = quant_config.get("bits") if isinstance(quant_config, dict) else None
    expected_bits = {"int4": 4, "int8": 8}.get(args.quant)
    if bits != expected_bits or (quant_config and bits is None):
        raise ValueError(f"--quant {args.quant} does not match the MLX checkpoint quantization: {quant_config}")

    mlx_memory = mx if hasattr(mx, "get_peak_memory") else mx.metal
    started = time.perf_counter()
    load_kwargs = {"adapter_path": str(args.adapter_path)} if args.adapter_path else {}
    model, processor = load(str(args.model_path), **load_kwargs)
    if args.processor_path != args.model_path:
        from mlx_vlm.utils import load_processor
        processor = load_processor(str(args.processor_path))
    mx.eval(model.parameters())
    mx.synchronize()
    load_time = time.perf_counter() - started

    parameters = dict(tree_flatten(model.parameters()))
    count = sum(value.size for value in parameters.values())
    packed_weights = 0
    for name, value in parameters.items():
        if name.endswith(".scales"):
            stem = name.removesuffix("scales")
            packed = parameters.get(stem + "weight")
            offsets = parameters.get(stem + "biases")
            if packed is not None and packed.dtype == mx.uint32:
                if bits not in (4, 8):
                    raise ValueError("MLX model contains packed weights without 4-bit/8-bit metadata.")
                packed_weights += 1
                # Undo packing and exclude quantizer bookkeeping.
                count += packed.size * (32 // bits - 1) - value.size
                if offsets is not None:
                    count -= offsets.size
    if expected_bits is not None and not packed_weights:
        raise ValueError("MLX model claims quantization but did not load any packed weights.")
    dtypes = {value.dtype for value in parameters.values() if value.ndim >= 2}
    requested_dtype = {"bf16": mx.bfloat16, "fp16": mx.float16}.get(args.quant)
    if requested_dtype is not None and requested_dtype not in dtypes:
        raise ValueError(f"--quant {args.quant} does not match MLX matrix dtypes: {dtypes}")

    def generate(prompt, images):
        chunks = []
        first = last = None
        count = 0
        for event in stream_generate(model, processor, prompt, image=images,
                                     max_tokens=args.max_new_tokens, temperature=0.0):
            # A final detokenizer flush may repeat the last token count.
            if event.generation_tokens > count:
                last = time.perf_counter()
                if first is None:
                    first = last
                count = int(event.generation_tokens)
            chunks.append(event.text)
        if not count:
            raise RuntimeError("MLX generated no output token events")
        native = {k: float(getattr(event, k)) for k in ("prompt_tps", "generation_tps", "peak_memory")}
        return "".join(chunks), count, first, last, native

    return measure(args, processor, generate, mx.synchronize, hardware_fingerprint("metal"),
                   lambda: sample_memory("metal", mlx_memory=mlx_memory), mlx_memory.reset_peak_memory,
                   load_time, count, ", ".join(sorted(map(str, dtypes))), sum(v.nbytes for v in parameters.values()))


TIMING = ("ttft_ms", "tpot_ms", "e2e_ms", "decode_tokens_per_sec")
ACCURACY = ("parse_rate", "macro_raw", "macro_norm")
NATIVE = ("prompt_tps", "generation_tps", "peak_memory")


def token_metrics(start, first, last, finish, tokens):
    if tokens < 1 or not start <= first <= last <= finish:
        raise ValueError("Invalid token timestamps or token count")
    # No decode interval exists for a single output token.
    tpot = (last - first) * 1000 / (tokens - 1) if tokens > 1 else None
    return dict(ttft_ms=(first - start) * 1000, e2e_ms=(finish - start) * 1000,
                tpot_ms=tpot, decode_tokens_per_sec=1000 / tpot if tpot else None)


def score_prediction(episode, text, get_final_score, seq_indep):
    parsed = parse_model_output(text)
    if "format_error" in parsed:
        return dict(parsed=False, raw=0.0, norm=0.0)
    seq = parsed["skill_sequence"]
    gt = json.loads((episode / "output/operation_sequence.json").read_text())["skill_sequence"]
    dependency = "Seq-independent" if episode.parent.name in seq_indep else "Sequential"
    # A parsed array can still be unscoreable (missing keys, nested IDs, etc.).
    if not scoreable_sequence(seq):
        return dict(parsed=True, raw=0.0, norm=0.0, score_error="malformed skill")

    def score(plan):
        return get_final_score(gt, plan, dependency=dependency)["total_score"]

    return dict(parsed=True, raw=score(seq), norm=score(normalize_skill_sequence(seq)))


def aggregate(rows):
    latency = [row["latency_ms"] for row in rows]
    total_tokens = sum(row["generated_tokens"] for row in rows)
    seconds = sum(latency) / 1000
    percentiles = np.percentile(latency, [50, 95, 99])
    # Equal dimension weight; parse failures remain in the denominator.
    dimensions = sorted({row["dimension"] for row in rows})

    def macro(key):
        return statistics.mean(statistics.mean(r[key] for r in rows if r["dimension"] == d) for d in dimensions)

    means = {}
    for key in TIMING + NATIVE:
        values = [r[key] for r in rows if r.get(key) is not None]
        means[key] = statistics.mean(values) if values else None
    return {
        **means, "parse_rate": sum(r["parsed"] for r in rows) / len(rows),
        "macro_raw": macro("raw"), "macro_norm": macro("norm"),
        "valid_samples": len(rows),
        "generated_tokens": total_tokens,
        "timed_seconds": seconds,
        "tokens_per_sec": total_tokens / seconds,
        "episodes_per_min": 60 * len(rows) / seconds,
        "latency_ms": {
            "mean": statistics.mean(latency), "std": statistics.pstdev(latency),
            **dict(zip(("p50", "p95", "p99"), map(float, percentiles))),
        },
    }


def measure(args, processor, generate, synchronize, hardware, memory, reset_peak,
            load_time, parameters, dtype, live_bytes):
    get_ti_list, scorer, seq_indep = load_vlabench_helpers()
    prompt = load_pre_prompt("en")
    samples = sample_episodes(args.data_path, args.num_samples, args.seed)
    template = processor if hasattr(processor, "apply_chat_template") else processor.tokenizer
    requests = []
    preload = time.perf_counter()
    for _, episode in samples:
        messages, images = load_request(episode, prompt, get_ti_list)
        rendered = template.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        requests.append((rendered, images))
    preload = time.perf_counter() - preload
    for idx in range(args.warmup):
        generate(*requests[idx % len(requests)])
    synchronize()
    reset_peak()
    maxima = memory()
    rows = []
    predictions = {}
    for idx, (dim, episode) in enumerate(samples):
        synchronize()
        started = time.perf_counter()
        text, tokens, first, last, native = generate(*requests[idx])
        synchronize()
        timing = token_metrics(started, first, last, time.perf_counter(), tokens)
        for key, value in memory().items():
            maxima[key] = max(maxima[key], value)
        path = episode.relative_to(args.data_path).as_posix()
        predictions[path] = text
        rows.append(dict(dimension=dim, episode=path, generated_tokens=tokens,
                         latency_ms=timing["e2e_ms"], **timing, **native))
        print(f"[{idx + 1}/{len(samples)}] {path}: {timing['e2e_ms']:.1f} ms, {tokens} tokens", flush=True)
    mem = memory()
    for row, (_, episode) in zip(rows, samples):
        row.update(score_prediction(episode, predictions[row["episode"]], scorer, seq_indep))
    for key in ("mps_current_allocated_mb", "mps_driver_allocated_mb"):
        if key in maxima:
            mem[f"peak_observed_{key}"] = maxima[key]
    return {
        "run_id": uuid4().hex, "model": args.model_name or args.model_path.name,
        "model_path": str(args.model_path), "adapter_path": str(args.adapter_path) if args.adapter_path else None,
        "backend": args.backend, "quant": args.quant, "dtype": dtype, "hardware": hardware,
        "data_path": str(args.data_path), "seed": args.seed, "sample_counts": dict(Counter(dim for dim, _ in samples)),
        "warmup": args.warmup, "max_new_tokens": args.max_new_tokens,
        "preload_s": preload, "processor_path": str(args.processor_path),
        "timing_scope": "Batch 1: preprocessing through synchronized completion; excludes PNG/prompt preload. "
                        "Decode: first to last token, N-1 intervals. TTFT includes preprocessing.",
        "score_scope": "Fenced JSON parse fraction; equal dimension means of official total_score (0–80); "
                       "norm converts decimal ID strings only. Invalid predictions score zero.",
        "load_time_s": load_time, "parameter_count": parameters,
        "disk_checkpoint_bytes": weight_bytes(args.model_path) + weight_bytes(args.adapter_path),
        "live_model_memory_bytes": live_bytes, "predictions": predictions,
        "live_memory_scope": "Resident parameter and buffer tensor bytes, not allocator peak or KV cache.",
        "adapter_weight_bytes": weight_bytes(args.adapter_path),
        "memory": mem, "metrics": aggregate(rows), "samples": rows,
    }


def markdown_table(runs):
    columns = ("Model", "Backend / Device", "Quant", "N", "Load (s)", "Mean (ms)", "P50 (ms)",
               "P95 (ms)", "P99 (ms)", "Tokens/s", "Episodes/min", "Device peak (MiB)", "Peak RSS (MiB)", *TIMING, *ACCURACY, *NATIVE, "Disk bytes", "Live bytes")
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for run in runs:
        metrics = run["metrics"]
        latency = metrics["latency_ms"]
        memory = run["memory"]
        peak = next((memory[key] for key in ("max_memory_reserved_mb", "peak_observed_mps_driver_allocated_mb",
                                             "mlx_peak_memory_mb") if key in memory), None)
        fields = (run["model"], f"{run['backend']} / {run['hardware']['device_name']}", run["quant"],
                  str(metrics["valid_samples"]), f"{run['load_time_s']:.2f}",
                  *(f"{latency[key]:.2f}" for key in ("mean", "p50", "p95", "p99")),
                  f"{metrics['tokens_per_sec']:.2f}", f"{metrics['episodes_per_min']:.2f}",
                  f"{peak:.1f}" if peak is not None else "—", f"{memory['peak_rss_mb']:.1f}")
        fields += tuple(f"{metrics[k]:.4f}" if metrics.get(k) is not None else "—"
                        for k in TIMING + ACCURACY + NATIVE)
        fields += tuple(str(run.get(k, "—")) for k in ("disk_checkpoint_bytes", "live_model_memory_bytes"))
        lines.append("| " + " | ".join(field.replace("|", r"\|").replace("\n", " ") for field in fields) + " |")
    lines.extend(["", "Token metrics are per-request means; MLX peak_memory in GB. Device peak: CUDA reserved, highest observed MPS driver allocation, or MLX allocator peak."])
    return "\n".join(lines) + "\n"


def write_outputs(output_dir, run, append):
    output_dir.mkdir(parents=True, exist_ok=True)
    # Lock the directory for concurrent appenders; the JSON is the source for both exports.
    dir_fd = os.open(output_dir, os.O_RDONLY)
    try:
        fcntl.flock(dir_fd, fcntl.LOCK_EX)
        summary_name = "benchmark_summary.json"
        summary_path = output_dir / summary_name
        runs = json.loads(summary_path.read_text(encoding="utf-8"))["runs"] if append and summary_path.exists() else []
        model = "".join(c if c.isalnum() or c in "-_" else "_" for c in run["model"])
        tag = f"{model}_{run['backend']}_{run['quant']}_{run['run_id']}"
        prediction_file = f"predictions_{tag}.json"
        predictions = run["predictions"]
        runs.append({k: v for k, v in run.items() if k != "predictions"} | {"prediction_file": prediction_file})
        with tempfile.TemporaryDirectory(prefix=".benchmark-", dir=output_dir) as staging:
            stage = Path(staging)
            (stage / prediction_file).write_text(json.dumps(predictions, ensure_ascii=False, indent=2), encoding="utf-8")
            csv_name = "benchmark_results.csv"
            with (stage / csv_name).open("w", encoding="utf-8", newline="") as handle:
                fields = ["run_id", "model", "backend", "device", "quant", "dimension", "episode",
                          "latency_ms", "generated_tokens", *TIMING, *NATIVE, "parsed", "raw", "norm",
                          "score_error", *ACCURACY, "disk_checkpoint_bytes", "live_model_memory_bytes"]
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for item in runs:
                    config = {key: item[key] for key in ("run_id", "model", "backend", "quant")}
                    config.update({k: item["metrics"].get(k) for k in ACCURACY})
                    config.update({k: item.get(k) for k in ("disk_checkpoint_bytes", "live_model_memory_bytes")})
                    writer.writerows({**config, "device": item["hardware"]["device"], **row}
                                     for row in item["samples"])
            table_name = "benchmark_table.md"
            (stage / table_name).write_text(markdown_table(runs), encoding="utf-8")
            (stage / summary_name).write_text(json.dumps({"runs": runs}, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            for name in (prediction_file, csv_name, table_name, summary_name):
                (stage / name).replace(output_dir / name)
    finally:
        os.close(dir_fd)


def self_test(data_path):
    samples = sample_episodes(data_path, 12, 42)
    assert samples == sample_episodes(data_path, 12, 42)
    assert Counter(dim for dim, _ in samples) == {dim: 2 for dim, _ in CANONICAL_DIMENSIONS}
    prompt = load_pre_prompt("en")
    get_ti_list, scorer, independent = load_vlabench_helpers()
    for _, episode in samples:
        messages, images = load_request(episode, prompt, get_ti_list)
        assert messages[0]["content"][0]["text"] == prompt
        for image in images:
            assert image.size == (960, 960) and image.getpixel((959, 959)) is not None
    print("[OK] 12 real episodes, two per dimension, all 24 PNGs decoded at 960×960")

    hardware, memory = hardware_fingerprint("cpu"), sample_memory("cpu")
    assert hardware["device"] == "cpu" and hardware["device_name"] and memory["peak_rss_mb"] > 0
    rows, predictions = [], {}
    for i, (dim, ep) in enumerate(samples[:3], 1):
        path = ep.relative_to(data_path).as_posix()
        plan = json.loads((ep / "output/operation_sequence.json").read_text())["skill_sequence"]
        if i == 2:
            for skill in plan:
                for key, value in skill["params"].items():
                    skill["params"][key] = str(value)
        text = "```json\n" + json.dumps(plan) + "\n```" if i < 3 else "invalid"
        predictions[path] = text
        scores = score_prediction(ep, text, scorer, independent)
        timing = token_metrics(0, .01, .01 + (i * 10 - 1) * .005, i * .1, i * 10)
        rows.append(dict(dimension=dim, episode=path, latency_ms=i * 100, generated_tokens=i * 10,
                         **scores, **timing))
    assert rows[0]["raw"] == rows[0]["norm"] == 80
    assert rows[1]["raw"] < rows[1]["norm"] == 80 and rows[2]["norm"] == 0
    assert token_metrics(0, .1, .1, .2, 1)["tpot_ms"] is None
    metrics = aggregate(rows)
    assert np.allclose([metrics[k] for k in TIMING], [10, 5, 200, 200])
    assert metrics["parse_rate"] == 2 / 3 and metrics["macro_raw"] < metrics["macro_norm"]
    print("[OK] TTFT, TPOT, E2E, decode throughput, parse_rate, official raw/normalized scoring")
    assert np.allclose([metrics["latency_ms"][key] for key in ("p50", "p95", "p99")], [200, 290, 298])
    assert np.allclose([metrics["tokens_per_sec"], metrics["episodes_per_min"]], [100, 300])
    print(f"[OK] CPU hardware/RSS: {hardware['device_name']}, "
          f"system memory={hardware.get('system_memory_mb', 'unavailable')} MiB")
    print("[OK] p50=200 ms, p95=290 ms, p99=298 ms, 100 tokens/s, 300 episodes/min")

    run = {"run_id": "test-1", "model": "fake-base", "backend": "hf", "quant": "bf16",
           "predictions": predictions, "disk_checkpoint_bytes": 123, "live_model_memory_bytes": 45,
           "metrics": metrics, "hardware": hardware, "memory": memory, "load_time_s": 0.1, "samples": rows}
    with tempfile.TemporaryDirectory(prefix="leap-benchmark-self-test-") as temp:
        path = Path(temp)
        write_outputs(path, run, append=False)
        write_outputs(path, dict(run, run_id="test-2", model="fake-lora", quant="int4"), append=True)
        saved = json.loads((path / "benchmark_summary.json").read_text())["runs"]
        assert len(saved) == len(list(path.glob("predictions_*.json"))) == 2
        for item in saved:
            assert json.loads((path / item["prediction_file"]).read_text()) == predictions
            assert item["metrics"] == metrics
        with (path / "benchmark_results.csv").open(newline="") as handle:
            records = list(csv.DictReader(handle))
            assert all(records[0][key] for key in TIMING + ACCURACY)
            assert Counter(row["run_id"] for row in records) == {"test-1": 3, "test-2": 3}
        table = (path / "benchmark_table.md").read_text()
        assert all(key in table for key in TIMING + ACCURACY)
        assert "| fake-base |" in table and "| fake-lora |" in table
    assert not path.exists()
    print("[OK] JSON, CSV and Markdown append; temporary output cleaned")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=("hf", "mlx"), default="hf")
    parser.add_argument("--device", default="auto", help="auto, cpu, mps, cuda[:INDEX] (HF) or metal (MLX)")
    parser.add_argument("--model-path", type=Path, help="Local checkpoint directory")
    parser.add_argument("--processor-path", type=Path, help="Local base processor (default: model path)")
    parser.add_argument("--model-name", help="Configuration label in reports")
    parser.add_argument("--adapter-path", type=Path, help="Local PEFT (HF) or native MLX adapter directory")
    parser.add_argument("--quant", choices=("none", "bf16", "fp16", "int8", "int4"), default="bf16")
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--num-samples", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "output" / "benchmark_edge_latency")
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--self-test", action="store_true", help="Verify sampling and reporting without model loads")
    args = parser.parse_args()
    args.data_path = args.data_path.expanduser().resolve()
    if args.self_test:
        self_test(args.data_path)
        return
    if args.num_samples < 1 or args.warmup < 0 or args.max_new_tokens < 1:
        parser.error("num-samples and max-new-tokens must be positive; warmup cannot be negative")
    args.processor_path = args.processor_path or args.model_path
    for field in ("model_path", "processor_path", "adapter_path"):
        path = getattr(args, field)
        if path is None and field == "adapter_path":
            continue
        if path is None or not path.expanduser().is_dir():
            parser.error(f"--{field.replace('_', '-')} must be an existing local directory")
        setattr(args, field, path.expanduser().resolve())
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    try:
        run = run_hf(args) if args.backend == "hf" else run_mlx(args)
        write_outputs(args.output_dir.expanduser(), run, args.append)
    except (ValueError, ImportError, OSError) as error:
        parser.exit(1, f"[ERROR] {error}\n")
    print(markdown_table([run]))
    print(f"Reports: {args.output_dir}")


if __name__ == "__main__":
    main()

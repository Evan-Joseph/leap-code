#!/usr/bin/env python3
"""Unified vLLM + XGrammar Constrained Decoding & Visual Occlusion Evaluator for VLABench.

Designed for high-throughput cloud GPU evaluation of `Qwen3-VL-2B-Instruct`
(Zero-Shot Base / Full SFT / merged LoRA) on `VLABench` (`dataset/vlm_evaluation_v1.0`),
addressing Neurocomputing 2026 Major Revision points R1-4 / R1-6 / R1-10 / R2-3 / R2-4:

1. Offline vLLM batch inference (`LLM` + `SamplingParams`) with structured JSON
   constrained decoding (`StructuredOutputsParams(json=VLABENCH_JSON_SCHEMA)` with
   automatic fallback to legacy `GuidedDecodingParams(json=VLABENCH_JSON_SCHEMA)`).
2. Configurable decoding controls: `--max-tokens` (512/1024/2048),
   `--repetition-penalty`, `--no-repeat-ngram-size`, `--constrained-json`.
3. Controlled visual ablation modes (`--visual-mode {normal, text_only, mask_objects}`):
   - `normal`: official 2-image VLABench input (`input.png` + `input_mask.png`).
   - `text_only`: strips all image inputs and minimally adapts image headers.
   - `mask_objects`: extracts the non-background segmentation mask from
     `abs(input_mask.png - input.png) > threshold` and applies neutral gray fill
     (or Gaussian blur) to object pixels, verifying non-zero occlusion area ratios.
4. Latency & throughput telemetry (batch-amortized latency, batch wall clock,
   total output tokens, tokens/s) saved to `runtime_profile.json` and `benchmeatinfo`.
5. 100% output format compatibility with existing `output.json`, `final_score.json`,
   VLABench's official `get_final_score`, and Stage-2 ID normalization.
6. Local zero-GPU `--self-test` verifying JSON Schema validity on real VLABench GT
   files, real `mask_objects` pixel modification ratios, `text_only` prompt adaptation,
   and `output.json`/`final_score.json` compatibility.
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import os
os.environ["MPLBACKEND"] = "Agg"
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter


REPO_ROOT = Path(__file__).resolve().parents[2]
VLABENCH_ROOT = REPO_ROOT / "VLABench" / "VLABench"
DEFAULT_DATA_PATH = REPO_ROOT / "dataset" / "vlm_evaluation_v1.0"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "evals" / "vlabench" / "vllm_eval"

# Canonical 6 evaluation dimensions: (canonical_name, gt_subdir_name)
CANONICAL_DIMENSIONS: list[tuple[str, str]] = [
    ("M&T", "M&T"),
    ("Semantic", "Semantic"),
    ("Spatial", "Spatial"),
    ("PhysicsLaw", "PhysicsLaw"),
    ("Complex", "Complex"),
    ("CommonSense", "CommenSence"),
]

DIMENSION_ALIASES: dict[str, str] = {
    "m&t": "M&T",
    "mandt": "M&T",
    "mesh_texture": "M&T",
    "semantic": "Semantic",
    "spatial": "Spatial",
    "physicslaw": "PhysicsLaw",
    "physicallaw": "PhysicsLaw",
    "physics_law": "PhysicsLaw",
    "complex": "Complex",
    "commonsense": "CommonSense",
    "commensence": "CommonSense",
    "common_sense": "CommonSense",
}

# Flat schema for the nine skills in the 4,500 canonical GT sequences.
def build_json_schema(id_mode="int", max_items=32):
    if id_mode not in ("int", "int_or_str") or max_items < 0:
        raise ValueError("Expected int/int_or_str and nonnegative schema-max-items")
    try:
        from pydantic import BaseModel, create_model
    except ImportError:
        BaseModel = None

    def closed_object(properties):
        return {"type": "object", "properties": properties, "required": list(properties),
                "additionalProperties": False}

    def params_schema(field):
        if not field:
            return closed_object({})
        if hasattr(BaseModel, "model_json_schema"):
            annotation = int if id_mode == "int" else int | str
            model = create_model("Params", __config__={"extra": "forbid"}, **{field: (annotation, ...)})
            schema = model.model_json_schema()
            schema.pop("title", None)
            schema["properties"][field].pop("title", None)
            return schema
        value = {"type": "integer"}
        if id_mode == "int_or_str":
            value = {"anyOf": [value, {"type": "string"}]}
        return closed_object({field: value})

    variants = [closed_object({"name": {"type": "string", "enum": names}, "params": params_schema(field)})
                for names, field in [(["pick", "press"], "target_entity_name"),
                                     (["place", "insert", "pour", "push"], "target_container_name"),
                                     (["open_door", "pull", "lift"], None)]]
    schema = {"type": "array", "minItems": 1, "items": {"anyOf": variants}}
    if max_items:
        schema["maxItems"] = max_items
    return schema


VLABENCH_JSON_SCHEMA = build_json_schema()


def prepare_images(images, processor):
    # Older qwen-vl-utils assumes 14px patches. Avoid rounding 960 to a multiple
    # of 28: let the engine's Qwen processor resize the original PILs instead.
    try:
        from qwen_vl_utils import process_vision_info
    except ModuleNotFoundError as exc:
        if exc.name != "qwen_vl_utils":
            raise
        return images
    patch = getattr(processor.image_processor, "patch_size", 16)
    options = {}
    if "image_patch_size" in inspect.signature(process_vision_info).parameters:
        options["image_patch_size"] = patch
    elif patch != 14:
        return images
    content = [{"type": "image", "image": image} for image in images]
    processed, _ = process_vision_info([{"role": "user", "content": content}], **options)
    return processed


def scoreable_sequence(seq):
    """The official scorer indexes names/params and counts hashable IDs."""
    return isinstance(seq, list) and all(isinstance(op, dict) and isinstance(op.get("name"), str)
               and isinstance(op.get("params"), dict)
               and all(not isinstance(op["params"].get(key), (dict, list))
                       for key in ("target_entity_name", "target_container_name")) for op in seq)


def normalize_skill_sequence(sequence):
    """Convert only decimal entity/container IDs, never skill names or other params."""
    normalized = []
    for skill in sequence:
        params = dict(skill["params"])
        for key in ("target_entity_name", "target_container_name"):
            value = params.get(key)
            if isinstance(value, str) and value.strip().isdecimal():
                params[key] = int(value)
        normalized.append({**skill, "params": params})
    return normalized


STRICT_JSON_INSTRUCTION = (
    "\n\n[Output Format - Mandatory]\n"
    "Return ONLY a JSON array matching the skill sequence schema.\n"
    "Do not use Markdown fences or output explanations before or after the JSON.\n"
)


def _load_module(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module {module_name} from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_vlabench_helpers():
    base_mod = _load_module("vlabench_base_mod", VLABENCH_ROOT / "evaluation" / "model" / "vlm" / "base.py")
    utils_mod = _load_module("vlabench_utils_mod", VLABENCH_ROOT / "evaluation" / "utils.py")
    seq_indep_path = VLABENCH_ROOT / "configs" / "evaluation" / "seq_independent_task.json"
    seq_indep = set(json.loads(seq_indep_path.read_text(encoding="utf-8")))
    return base_mod.get_ti_list, utils_mod.get_final_score, seq_indep


def load_pre_prompt(language: str = "en") -> str:
    prompt_path = VLABENCH_ROOT / "configs" / "prompt" / f"eval_vlm_{language}.txt"
    return prompt_path.read_text(encoding="utf-8")


def apply_object_mask(
    input_img: Image.Image,
    mask_img: Image.Image,
    diff_threshold: int = 15,
    fill_mode: str = "gray",
    apply_to: str = "both_keep_tags",
    gray_value: int = 128,
    blur_radius: float = 18.0,
) -> tuple[Image.Image, Image.Image, dict[str, float]]:
    """Occlude segmented object regions extracted from `input_mask.png` vs `input.png`.

    In VLABench `vlm_evaluation_v1.0`, `input_mask.png` is a Set-of-Marks rendering of
    `input.png` where background pixels are untouched (`diff == 0`) while segmented
    foreground/tabletop regions have semi-transparent color overlays plus black-box /
    white-digit numeric ID tags.

    Returns (occluded_input_img, occluded_mask_img, stats_dict).
    """
    in_rgb = np.asarray(input_img.convert("RGB"), dtype=np.uint8)
    mk_rgb = np.asarray(mask_img.convert("RGB"), dtype=np.uint8)
    if in_rgb.shape != mk_rgb.shape:
        mk_rgb = np.asarray(
            mask_img.convert("RGB").resize((in_rgb.shape[1], in_rgb.shape[0]), Image.BILINEAR),
            dtype=np.uint8,
        )

    diff_max = np.abs(in_rgb.astype(np.int16) - mk_rgb.astype(np.int16)).max(axis=-1)
    fg_mask = diff_max > int(diff_threshold)

    # Identify high-contrast black-box + white-digit numeric ID tags inside `input_mask.png`
    is_black_box = (mk_rgb.max(axis=-1) < 20) & (diff_max > 20)
    is_white_digit = (mk_rgb.min(axis=-1) > 235) & (diff_max > 20)
    tag_mask = is_black_box | is_white_digit

    def _fill_pixels(base_arr: np.ndarray, region_mask: np.ndarray) -> np.ndarray:
        out = base_arr.copy()
        if fill_mode == "gray":
            out[region_mask] = np.array([gray_value, gray_value, gray_value], dtype=np.uint8)
        elif fill_mode == "blur":
            blurred = np.asarray(
                Image.fromarray(base_arr).filter(ImageFilter.GaussianBlur(radius=blur_radius)),
                dtype=np.uint8,
            )
            out[region_mask] = blurred[region_mask]
        elif fill_mode == "gray_blur":
            blurred = np.asarray(
                Image.fromarray(base_arr).filter(ImageFilter.GaussianBlur(radius=blur_radius)),
                dtype=np.uint8,
            )
            blended = ((blurred.astype(np.int16) + int(gray_value)) // 2).astype(np.uint8)
            out[region_mask] = blended[region_mask]
        else:
            raise ValueError(f"Unsupported fill_mode: {fill_mode}")
        return out

    occluded_in_arr = _fill_pixels(in_rgb, fg_mask)
    if apply_to == "input_only":
        occluded_mk_arr = mk_rgb.copy()
    elif apply_to == "both_keep_tags":
        occluded_mk_arr = _fill_pixels(mk_rgb, fg_mask & (~tag_mask))
    elif apply_to == "both":
        occluded_mk_arr = _fill_pixels(mk_rgb, fg_mask)
    else:
        raise ValueError(f"Unsupported apply_to: {apply_to}")

    in_changed = float(np.any(occluded_in_arr != in_rgb, axis=-1).mean())
    mk_changed = float(np.any(occluded_mk_arr != mk_rgb, axis=-1).mean())
    stats = {
        "fg_mask_area_ratio": round(float(fg_mask.mean()), 6),
        "tag_area_ratio": round(float(tag_mask.mean()), 6),
        "input_changed_pixel_ratio": round(in_changed, 6),
        "mask_changed_pixel_ratio": round(mk_changed, 6),
    }
    return Image.fromarray(occluded_in_arr), Image.fromarray(occluded_mk_arr), stats


def build_messages_and_images(
    input_dict: dict[str, Any],
    get_ti_list_fn: Any,
    language: str = "en",
    with_cot: bool = False,
    visual_mode: str = "normal",
    force_json_prompt: bool = False,
    mask_diff_threshold: int = 15,
    mask_fill: str = "gray",
    mask_apply_to: str = "both_keep_tags",
) -> tuple[list[dict[str, Any]], list[Image.Image], dict[str, float]]:
    """Build Qwen-VL chat messages and PIL images for normal / text_only / mask_objects."""
    if force_json_prompt:
        prompt = input_dict["pre_prompt"].replace("```json", "").replace("```", "")
        input_dict = {**input_dict, "pre_prompt": prompt}
    ti_list = get_ti_list_fn(input_dict, language, with_CoT=with_cot)
    if force_json_prompt:
        ti_list = list(ti_list) + [["text", STRICT_JSON_INSTRUCTION]]

    if visual_mode == "text_only":
        content: list[dict[str, Any]] = []
        omitted_notice_added = False
        for item_type, item_val in ti_list:
            if item_type == "image":
                continue
            txt = str(item_val)
            if txt.strip() in {
                "Input picture",
                "Input picture with numbered tags",
                "输入图片",
                "输入带编号标签的图片",
            }:
                if not omitted_notice_added:
                    content.append(
                        {
                            "type": "text",
                            "text": (
                                "[Visual input omitted: text-only ablation mode. "
                                "Generate the skill sequence using only the language instruction and skill rules.]"
                            ),
                        }
                    )
                    omitted_notice_added = True
                continue
            content.append({"type": "text", "text": txt})
        return [{"role": "user", "content": content}], [], {}

    # Normal or mask_objects
    occluded_pair: dict[str, Image.Image] = {}
    occlusion_stats: dict[str, float] = {}
    if visual_mode == "mask_objects":
        raw_in = Image.open(input_dict["input_pic"]).convert("RGB")
        raw_mk = Image.open(input_dict["input_pic_gt"]).convert("RGB")
        occ_in, occ_mk, occlusion_stats = apply_object_mask(
            raw_in,
            raw_mk,
            diff_threshold=mask_diff_threshold,
            fill_mode=mask_fill,
            apply_to=mask_apply_to,
        )
        occluded_pair[str(input_dict["input_pic"])] = occ_in
        occluded_pair[str(input_dict["input_pic_gt"])] = occ_mk

    content = []
    images: list[Image.Image] = []
    for item_type, item_val in ti_list:
        if item_type == "text":
            content.append({"type": "text", "text": str(item_val)})
        elif item_type == "image":
            content.append({"type": "image"})
            key = str(item_val)
            if key in occluded_pair:
                images.append(occluded_pair[key])
            else:
                images.append(Image.open(key).convert("RGB"))
    return [{"role": "user", "content": content}], images, occlusion_stats


def parse_model_output(response_text: str, constrained_json: bool = False) -> dict[str, Any]:
    """Parse raw model text into VLABench-compatible `output.json` episode dict.

    - In unconstrained mode (`constrained_json=False`), matches official VLABench
      wrapper strictly: requires fenced ```json ... ``` block.
    - In constrained JSON mode (`constrained_json=True`), vLLM XGrammar emits raw
      JSON directly without markdown fences, so direct `json.loads` is parsed first
      with fenced fallback.
    """
    text = response_text if isinstance(response_text, str) else str(response_text)
    out: dict[str, Any] = {"origin_output": text}
    parsed: Any = None

    if constrained_json:
        stripped = text.strip()
        try:
            parsed = json.loads(stripped)
        except (IndexError, json.JSONDecodeError):
            try:
                fenced = text.split("```json")[1].split("```")[0]
                parsed = json.loads(fenced)
            except (IndexError, json.JSONDecodeError):
                parsed = None
    else:
        try:
            fenced = text.split("```json")[1].split("```")[0]
            parsed = json.loads(fenced)
        except (IndexError, json.JSONDecodeError):
            parsed = None

    if isinstance(parsed, list):
        out["skill_sequence"] = parsed
    else:
        out["format_error"] = "format_error"
    return out


class NoRepeatNGramLogitsProcessor:
    """Lightweight vLLM V0-compatible per-sequence no-repeat n-gram logits processor.

    Note: vLLM V1 engine restricts custom Python per-step `logits_processors` in
    `SamplingParams`; when running under vLLM V1, prefer `--repetition-penalty`
    or disable V1 (`VLLM_USE_V1=0`) if strict hard n-gram blocking is needed.
    """

    def __init__(self, ngram_size: int):
        if ngram_size < 2:
            raise ValueError("ngram_size must be >= 2")
        self.ngram_size = ngram_size

    def __call__(self, token_ids: list[int], logits: Any) -> Any:
        n = self.ngram_size
        if len(token_ids) < n - 1:
            return logits
        prefix = tuple(token_ids[-(n - 1) :])
        banned: set[int] = set()
        for i in range(len(token_ids) - n + 1):
            if tuple(token_ids[i : i + n - 1]) == prefix:
                banned.add(token_ids[i + n - 1])
        if banned:
            logits[list(banned)] = float("-inf")
        return logits


def build_vllm_sampling_params(
    max_tokens: int,
    temperature: float,
    repetition_penalty: float,
    no_repeat_ngram_size: int,
    constrained_json: bool,
    schema_id_mode="int", schema_max_items=32,
):
    """Construct vLLM `SamplingParams` with StructuredOutputsParams / GuidedDecodingParams fallback."""
    from vllm import SamplingParams

    kwargs: dict[str, Any] = {
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "repetition_penalty": float(repetition_penalty),
    }

    backend_used = "unconstrained"
    if constrained_json:
        from vllm import sampling_params
        schema = build_json_schema(schema_id_mode, schema_max_items)
        if hasattr(sampling_params, "StructuredOutputsParams"):
            kwargs["structured_outputs"] = sampling_params.StructuredOutputsParams(json=schema)
            backend_used = "StructuredOutputsParams(xgrammar/json)"
        else:
            kwargs["guided_decoding"] = sampling_params.GuidedDecodingParams(json=schema, backend="xgrammar")
            backend_used = "GuidedDecodingParams(backend=xgrammar)"

    if no_repeat_ngram_size and no_repeat_ngram_size > 0:
        if no_repeat_ngram_size < 2:
            raise ValueError("--no-repeat-ngram-size must be 0 (disabled) or >= 2.")
        try:
            kwargs["logits_processors"] = [NoRepeatNGramLogitsProcessor(no_repeat_ngram_size)]
            return SamplingParams(**kwargs), backend_used
        except TypeError as exc:
            print(
                f"[Warn] Installed vLLM SamplingParams rejected custom logits_processors "
                f"({exc}); continuing with repetition_penalty={repetition_penalty}.",
                file=sys.stderr,
            )
            kwargs.pop("logits_processors", None)

    return SamplingParams(**kwargs), backend_used


def resolve_dimensions(dim_spec: str) -> list[tuple[str, str]]:
    if dim_spec.strip().lower() == "all":
        return list(CANONICAL_DIMENSIONS)
    selected: list[tuple[str, str]] = []
    gt_map = dict(CANONICAL_DIMENSIONS)
    for token in dim_spec.split(","):
        key = token.strip().lower()
        if not key:
            continue
        if key not in DIMENSION_ALIASES:
            raise ValueError(f"Unknown dimension: {token!r}. Valid: all or {list(gt_map.keys())}")
        canon = DIMENSION_ALIASES[key]
        pair = (canon, gt_map[canon])
        if pair not in selected:
            selected.append(pair)
    return selected


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=4)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def score_output_dict(
    model_output: dict[str, Any],
    gt_dim_dir: Path,
    get_final_score_fn: Any,
    seq_indep: set[str],
) -> dict[str, Any]:
    final_score_dict: dict[str, Any] = {}
    for task_name, episodes in model_output.items():
        if task_name == "benchmeatinfo" or not isinstance(episodes, dict):
            continue
        final_score_dict[task_name] = {}
        dep = "Seq-independent" if task_name in seq_indep else "Sequential"
        for ep_id, pred in episodes.items():
            if not isinstance(pred, dict) or "format_error" in pred or not scoreable_sequence(pred.get("skill_sequence")):
                final_score_dict[task_name][ep_id] = {
                    "skill_match_score": 0,
                    "entity_match_score": 0,
                    "skill_with_entity_match_score": 0,
                    "exact_match_score": 0,
                    "total_score": 0,
                }
                continue
            gt_path = gt_dim_dir / task_name / f"example{ep_id}" / "output" / "operation_sequence.json"
            gt_seq = json.loads(gt_path.read_text(encoding="utf-8"))["skill_sequence"]
            final_score_dict[task_name][ep_id] = get_final_score_fn(
                gt_seq, pred["skill_sequence"], dependency=dep
            )
    return final_score_dict


def run_self_test(data_path: Path) -> int:
    """Zero-GPU local verification suite."""
    import jsonschema

    print("=== [Self-Test 1/4] Validating VLABENCH_JSON_SCHEMA against real VLABench GT ===")
    validators = {}
    for mode in ("int", "int_or_str"):
        schema = build_json_schema(mode)
        jsonschema.Draft7Validator.check_schema(schema)
        validators[mode] = jsonschema.Draft7Validator(schema)
        for invalid in [[], [{"name": "pick", "params": {}}], [{"name": "lift", "params": {"x": 1}}],
                        [{"name": "press", "params": {"target_entity_name": True}}],
                        [{"name": "place", "params": {"target_container_name": 1}, "extra": 2}]]:
            assert not validators[mode].is_valid(invalid)
        long_plan = [{"name": "lift", "params": {}}] * 33
        assert not validators[mode].is_valid(long_plan)
        assert jsonschema.Draft7Validator(build_json_schema(mode, 0)).is_valid(long_plan)
    gt_checked = 0
    gt_failed = 0
    for canon_dim, gt_dir_name in CANONICAL_DIMENSIONS:
        dim_dir = data_path / gt_dir_name
        if not dim_dir.is_dir():
            raise FileNotFoundError(f"Missing VLABench dimension dir: {dim_dir}")
        for gt_file in sorted(dim_dir.glob("*/example*/output/operation_sequence.json")):
            seq = json.loads(gt_file.read_text(encoding="utf-8"))["skill_sequence"]
            errors = [e for v in validators.values() for e in v.iter_errors(seq)]
            gt_checked += 1
            if errors:
                gt_failed += 1
                print(f"  [FAIL] {gt_file}: {errors[0].message}")
    assert gt_checked == 4500 and gt_failed == 0, f"GT schema check failed: {gt_checked=} {gt_failed=}"
    # Negative test: quoted string ID must be rejected by strict integer schema
    bad_sample = [{"name": "pick", "params": {"target_entity_name": "4"}}]
    assert not validators["int"].is_valid(bad_sample) and validators["int_or_str"].is_valid(bad_sample)
    print(f"  PASS: int and int_or_str each {gt_checked}/4500 real GT sequences 100% valid; string IDs accepted only in int_or_str.")

    print("=== [Self-Test 2/4] Verifying `mask_objects` on 3 real VLABench image pairs ===")
    get_ti_list_fn, get_final_score_fn, seq_indep = load_vlabench_helpers()
    pre_prompt = load_pre_prompt("en")
    real_examples = [
        data_path / "M&T" / "select_fruit" / "example0",
        data_path / "CommenSence" / "add_condiment_common_sense" / "example0",
        data_path / "Complex" / "take_chemistry_experiment" / "example0",
    ]
    tmp_dir = Path(tempfile.mkdtemp(prefix="vllm_eval_selftest_"))
    try:
        for idx, ex_dir in enumerate(real_examples):
            in_path = ex_dir / "input" / "input.png"
            mk_path = ex_dir / "input" / "input_mask.png"
            inst_path = ex_dir / "input" / "instruction.txt"
            assert in_path.is_file() and mk_path.is_file(), f"Missing image pair under {ex_dir}"
            input_dict = {
                "pre_prompt": pre_prompt,
                "input_pic": str(in_path),
                "input_pic_gt": str(mk_path),
                "input_instruction": inst_path.read_text(encoding="utf-8"),
            }
            msgs_mask, imgs_mask, stats = build_messages_and_images(
                input_dict,
                get_ti_list_fn=get_ti_list_fn,
                visual_mode="mask_objects",
                mask_fill="gray",
                mask_apply_to="both_keep_tags",
            )
            assert len(imgs_mask) == 2
            assert 0.05 < stats["fg_mask_area_ratio"] < 0.95, f"Unexpected mask area: {stats}"
            assert stats["input_changed_pixel_ratio"] > 0.05, f"input.png not masked: {stats}"
            assert stats["mask_changed_pixel_ratio"] > 0.05, f"input_mask.png not masked: {stats}"
            imgs_mask[0].save(tmp_dir / f"ex{idx}_masked_input.png")
            imgs_mask[1].save(tmp_dir / f"ex{idx}_masked_som.png")
            print(
                f"  PASS [{ex_dir.parent.name}/example0]: "
                f"fg_area={stats['fg_mask_area_ratio']:.4f}, "
                f"tag_area={stats['tag_area_ratio']:.4f}, "
                f"in_changed={stats['input_changed_pixel_ratio']:.4f}, "
                f"mask_changed={stats['mask_changed_pixel_ratio']:.4f}"
            )

        print("=== [Self-Test 3/4] Verifying `text_only` mode removes all image inputs ===")
        ex0 = real_examples[0]
        msgs_txt, imgs_txt, _ = build_messages_and_images(
            {
                "pre_prompt": pre_prompt,
                "input_pic": str(ex0 / "input" / "input.png"),
                "input_pic_gt": str(ex0 / "input" / "input_mask.png"),
                "input_instruction": (ex0 / "input" / "instruction.txt").read_text(encoding="utf-8"),
            },
            get_ti_list_fn=get_ti_list_fn,
            visual_mode="text_only", force_json_prompt=True,
        )
        assert all("```" not in block["text"] for block in msgs_txt[0]["content"])
        assert len(imgs_txt) == 0
        assert all(c["type"] == "text" for c in msgs_txt[0]["content"])
        print(f"  PASS: text_only produced 0 images and {len(msgs_txt[0]['content'])} text blocks.")

        print("=== [Self-Test 4/4] Verifying output.json / final_score.json / Stage-2 normalization ===")
        gt_ex0 = json.loads((ex0 / "output" / "operation_sequence.json").read_text(encoding="utf-8"))["skill_sequence"]
        raw_constrained = json.dumps(gt_ex0)
        parsed_ep = parse_model_output(raw_constrained, constrained_json=True)
        assert parsed_ep["skill_sequence"] == gt_ex0
        mock_output = {
            "benchmeatinfo": {"existing_num": 1, "already_running_time": 0.12},
            "select_fruit": {"0": parsed_ep},
        }
        mock_scores = score_output_dict(mock_output, data_path / "M&T", get_final_score_fn, seq_indep)
        assert mock_scores["select_fruit"]["0"]["total_score"] == 80.0
        assert normalize_skill_sequence(bad_sample)[0]["params"]["target_entity_name"] == 4
        assert bad_sample[0]["params"]["target_entity_name"] == "4"
        print("  PASS: official score 80.0, non-mutating entity ID normalization.")
    finally:
        # Clean up temporary self-test images directly (tmp dir with verified prefix)
        if tmp_dir.exists() and tmp_dir.name.startswith("vllm_eval_selftest_"):
            shutil.rmtree(tmp_dir)
    print("ALL 4 SELF-TESTS PASSED (temporary files cleaned).")
    return 0


def run_vllm_evaluation(args: argparse.Namespace) -> int:
    from transformers import AutoProcessor
    from vllm import LLM

    get_ti_list_fn, get_final_score_fn, seq_indep = load_vlabench_helpers()
    pre_prompt = load_pre_prompt(args.language)
    dims = resolve_dimensions(args.dimensions)
    data_path = Path(args.data_path).resolve()
    model_path = str(Path(args.model_path).resolve()) if Path(args.model_path).exists() else args.model_path
    model_name = args.model_name or Path(args.model_path).name
    out_root = Path(args.output_dir).resolve()

    processor_path = args.processor_path or model_path
    processor = AutoProcessor.from_pretrained(processor_path, trust_remote_code=True)
    sampling_params, constraint_backend = build_vllm_sampling_params(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        repetition_penalty=args.repetition_penalty,
        no_repeat_ngram_size=args.no_repeat_ngram_size,
        constrained_json=args.constrained_json,
        schema_id_mode=args.schema_id_mode, schema_max_items=args.schema_max_items,
    )

    llm_kwargs: dict[str, Any] = {
        "model": model_path,
        "dtype": args.dtype,
        "tensor_parallel_size": args.tensor_parallel_size,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": args.max_model_len,
        "trust_remote_code": True,
    }
    image_limit = 0 if args.visual_mode == "text_only" else 2
    llm_kwargs["limit_mm_per_prompt"] = {"image": image_limit, "video": 0}
    if image_limit:
        # vLLM owns a second processor, loaded from the weights directory.
        size = processor.image_processor.size
        llm_kwargs["mm_processor_kwargs"] = {
            "min_pixels": size["shortest_edge"], "max_pixels": size["longest_edge"],
        }
    if constraint_backend.startswith("StructuredOutputsParams"):
        llm_kwargs["structured_outputs_config"] = {"backend": "xgrammar"}

    print(
        f"[vLLM] Loading {model_path} | visual_mode={args.visual_mode} | "
        f"constraint={constraint_backend} | max_tokens={args.max_tokens} | "
        f"repetition_penalty={args.repetition_penalty}"
    )
    t_load_start = time.perf_counter()
    llm = LLM(**llm_kwargs)
    model_load_sec = time.perf_counter() - t_load_start

    for canon_dim, gt_dir_name in dims:
        gt_dim_dir = data_path / gt_dir_name
        tasks = sorted(p.name for p in gt_dim_dir.iterdir() if p.is_dir())
        if args.max_tasks > 0:
            tasks = tasks[: args.max_tasks]

        save_dir = out_root / canon_dim / model_name
        save_dir.mkdir(parents=True, exist_ok=True)
        output_file = save_dir / "output.json"

        if output_file.is_file() and not args.overwrite:
            model_output = json.loads(output_file.read_text(encoding="utf-8"))
        else:
            model_output = {
                "benchmeatinfo": {
                    "existing_num": 0,
                    "already_running_time": 0.0,
                }
            }

        previous = model_output["benchmeatinfo"]
        prior_seconds = previous.get("already_running_time", 0.0)
        prior_tokens = previous.get("total_generated_tokens", 0)
        protocol = {"processor_path": processor_path, "model_path": model_path,
                    "visual_mode": args.visual_mode, "constrained_json": args.constrained_json,
                    "temperature": args.temperature, "max_tokens": args.max_tokens,
                    "repetition_penalty": args.repetition_penalty, "no_repeat_ngram_size": args.no_repeat_ngram_size,
                    "schema_id_mode": args.schema_id_mode,
                    "schema_max_items": args.schema_max_items, "force_json_prompt": args.force_json_prompt}
        if any(k in previous and previous[k] != v for k, v in protocol.items()):
            raise ValueError(f"Incompatible resume settings: {output_file}; choose another name or --overwrite")
        pending: list[tuple[str, str]] = []
        for task_name in tasks:
            ex_ids = sorted(
                int(p.name[len("example") :])
                for p in (gt_dim_dir / task_name).iterdir()
                if p.is_dir() and p.name.startswith("example") and p.name[len("example") :].isdigit()
            )
            if args.num_episodes > 0:
                ex_ids = ex_ids[: args.num_episodes]
            for eid in ex_ids:
                eid_str = str(eid)
                existing_ep = model_output.get(task_name, {}).get(eid_str)
                if isinstance(existing_ep, dict) and (
                    "skill_sequence" in existing_ep or "format_error" in existing_ep
                ):
                    continue
                pending.append((task_name, eid_str))

        print(f"[{canon_dim}] Pending episodes: {len(pending)} (tasks={len(tasks)})")
        if not pending and (save_dir / "runtime_profile.json").exists():
            if not (save_dir / "final_score.json").exists():
                scores = score_output_dict(model_output, gt_dim_dir, get_final_score_fn, seq_indep)
                atomic_write_json(save_dir / "final_score.json", scores)
            continue
        dim_wall_start = time.perf_counter()
        total_gen_tokens = 0
        per_sample_records: list[dict[str, Any]] = []
        mask_area_ratios: list[float] = []

        for b_start in range(0, len(pending), args.batch_size):
            batch_items = pending[b_start : b_start + args.batch_size]
            vllm_inputs = []
            batch_occ_stats = []
            for task_name, eid_str in batch_items:
                ex_dir = gt_dim_dir / task_name / f"example{eid_str}"
                input_dict = {
                    "pre_prompt": pre_prompt,
                    "input_pic": str(ex_dir / "input" / "input.png"),
                    "input_pic_gt": str(ex_dir / "input" / "input_mask.png"),
                    "input_instruction": (ex_dir / "input" / "instruction.txt").read_text(encoding="utf-8"),
                }
                messages, images, occ_stats = build_messages_and_images(
                    input_dict,
                    get_ti_list_fn=get_ti_list_fn,
                    language=args.language,
                    with_cot=args.with_cot,
                    visual_mode=args.visual_mode,
                    force_json_prompt=args.force_json_prompt,
                    mask_diff_threshold=args.mask_diff_threshold,
                    mask_fill=args.mask_fill,
                    mask_apply_to=args.mask_apply_to,
                )
                prompt_text = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                req: dict[str, Any] = {"prompt": prompt_text}
                if images:
                    req["multi_modal_data"] = {"image": prepare_images(images, processor)}
                vllm_inputs.append(req)
                batch_occ_stats.append(occ_stats)
                if "fg_mask_area_ratio" in occ_stats:
                    mask_area_ratios.append(occ_stats["fg_mask_area_ratio"])

            t_b0 = time.perf_counter()
            outputs = llm.generate(vllm_inputs, sampling_params=sampling_params, use_tqdm=False)
            batch_sec = time.perf_counter() - t_b0
            per_item_est_sec = batch_sec / max(1, len(batch_items))

            for (task_name, eid_str), out_obj, occ_stats in zip(batch_items, outputs, batch_occ_stats, strict=True):
                cand = out_obj.outputs[0]
                gen_text = cand.text
                n_toks = len(cand.token_ids)
                total_gen_tokens += n_toks
                parsed = parse_model_output(gen_text, constrained_json=args.constrained_json)
                model_output.setdefault(task_name, {})[eid_str] = parsed
                rec = {
                    "task": task_name,
                    "example_id": eid_str,
                    "output_tokens": n_toks,
                    "batch_amortized_latency_sec": round(per_item_est_sec, 6),
                    "parsed_ok": "skill_sequence" in parsed,
                }
                if occ_stats:
                    rec["occlusion"] = occ_stats
                per_sample_records.append(rec)

            # Checkpoint after each batch
            done_total = sum(
                len(eps) for t, eps in model_output.items() if t != "benchmeatinfo" and isinstance(eps, dict)
            )
            elapsed = time.perf_counter() - dim_wall_start
            model_output["benchmeatinfo"] = {
                "existing_num": done_total,
                "already_running_time": round(prior_seconds + elapsed, 4),
                **protocol,
                "engine": "vllm",
                "constraint_backend": constraint_backend,
                "total_generated_tokens": prior_tokens + total_gen_tokens,
                "tokens_per_sec": round((prior_tokens + total_gen_tokens) / max(1e-6, prior_seconds + elapsed), 2),
            }
            atomic_write_json(output_file, model_output)

        dim_wall_sec = time.perf_counter() - dim_wall_start
        final_scores = score_output_dict(model_output, gt_dim_dir, get_final_score_fn, seq_indep)
        atomic_write_json(save_dir / "final_score.json", final_scores)

        runtime_profile = {
            "dimension": canon_dim,
            "model_name": model_name,
            "model_load_sec": round(model_load_sec, 4),
            "eval_wall_sec": round(dim_wall_sec, 4),
            "episodes_evaluated_this_run": len(per_sample_records),
            "total_generated_tokens": total_gen_tokens,
            "mean_output_tokens": round(total_gen_tokens / max(1, len(per_sample_records)), 2),
            "throughput_tokens_per_sec": round(total_gen_tokens / max(1e-6, dim_wall_sec), 2),
            "processor_path": processor_path,
            "model_path": model_path,
            "batch_amortized_latency_sec": (sum(r["batch_amortized_latency_sec"] for r in per_sample_records)
                                            / len(per_sample_records) if per_sample_records else None),
            "latency_scope": "This run: batch generate time / requests, not single-request latency or TTFT.",
            "decoding_config": {
                **protocol,
                "constraint_backend": constraint_backend,
                "mask_fill": args.mask_fill if args.visual_mode == "mask_objects" else None,
                "mask_apply_to": args.mask_apply_to if args.visual_mode == "mask_objects" else None,
                "mean_fg_mask_area_ratio": round(float(np.mean(mask_area_ratios)), 6) if mask_area_ratios else None,
            },
            "samples": per_sample_records,
        }
        atomic_write_json(save_dir / "runtime_profile.json", runtime_profile)
        print(
            f"[{canon_dim}] Done in {dim_wall_sec:.2f}s | "
            f"tokens={total_gen_tokens} ({runtime_profile['throughput_tokens_per_sec']} tok/s) -> {save_dir}"
        )

    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=str, default=str(REPO_ROOT / "models" / "Qwen3-VL-2B-Instruct"))
    parser.add_argument("--model-name", type=str, default=None, help="Output folder name under each dimension")
    parser.add_argument("--data-path", type=str, default=str(DEFAULT_DATA_PATH))
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument(
        "--dimensions",
        type=str,
        default="all",
        help="Comma-separated dimensions or `all` (M&T,Semantic,Spatial,PhysicsLaw,Complex,CommonSense)",
    )
    parser.add_argument("--num-episodes", type=int, default=100, help="Episodes per task (<=0 for all)")
    parser.add_argument("--max-tasks", type=int, default=0, help="Max tasks per dimension (<=0 for all)")
    parser.add_argument("--language", type=str, default="en", choices=["en", "zh"])
    parser.add_argument("--processor-path", help="Base processor (defaults to --model-path)")
    parser.add_argument("--schema-id-mode", choices=("int", "int_or_str"), default="int")
    parser.add_argument("--schema-max-items", type=int, default=32, help="0 disables the array cap")
    parser.add_argument("--with-cot", action="store_true")

    # Decoding & XGrammar constrained JSON
    parser.add_argument("--max-tokens", type=int, default=512, help="Generation budget (e.g. 512, 1024, 2048)")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument(
        "--no-repeat-ngram-size",
        type=int,
        default=0,
        help="Optional hard n-gram blocking (>=2; uses vLLM V0 logits_processors if supported)",
    )
    parser.add_argument("--constrained-json", action="store_true", help="Enable XGrammar JSON Schema constraint")
    parser.add_argument("--force-json-prompt", action="store_true", help="Append strict JSON instruction")

    # Visual ablation
    parser.add_argument(
        "--visual-mode",
        type=str,
        default="normal",
        choices=["normal", "text_only", "mask_objects"],
        help="Visual modality mode: normal | text_only | mask_objects",
    )
    parser.add_argument("--mask-diff-threshold", type=int, default=15, help="Pixel diff threshold for mask extraction")
    parser.add_argument("--mask-fill", type=str, default="gray", choices=["gray", "blur", "gray_blur"])
    parser.add_argument(
        "--mask-apply-to",
        type=str,
        default="both_keep_tags",
        choices=["input_only", "both_keep_tags", "both"],
        help="Which image(s) to occlude in mask_objects mode (default: both_keep_tags)",
    )

    # vLLM engine settings
    parser.add_argument("--batch-size", type=int, default=32, help="Offline batch chunk size for checkpointing")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--overwrite", action="store_true", help="Ignore existing output.json checkpoints")

    # Local verification
    parser.add_argument("--self-test", action="store_true", help="Run zero-GPU local validation suite and exit")
    args = parser.parse_args()
    if args.schema_max_items < 0 or args.batch_size < 1:
        parser.error("schema-max-items must be nonnegative and batch-size must be positive")
    return args


def main() -> int:
    args = parse_args()
    if args.self_test:
        return run_self_test(Path(args.data_path).resolve())
    return run_vllm_evaluation(args)


if __name__ == "__main__":
    raise SystemExit(main())

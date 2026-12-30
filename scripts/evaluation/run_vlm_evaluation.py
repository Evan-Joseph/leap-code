#!/usr/bin/env python3
"""
简化的VLM任务规划能力评估脚本
基于VLABench官方架构，充分利用32G显存
"""
import os
import sys
import json
import argparse
import time
import signal
import base64
import gc
import random
import importlib.util
import warnings
import shutil
import traceback
from datetime import datetime
from urllib import request as urllib_request
from urllib import error as urllib_error
from urllib.parse import urljoin
import torch
from PIL import Image
from pathlib import Path

# 设置仓库根路径（脚本位置的上两级为 repo 根），并将 VLABench 根加入环境
REPO_ROOT = Path(__file__).resolve().parents[2]
# 默认结果根目录使用规范化布局
EVA_RESULTS_ROOT = REPO_ROOT / "results" / "evals" / "vlabench" / "adhoc"
BACKUP_EVA_RESULTS_ROOT = REPO_ROOT / "results" / "evals" / "vlabench" / "_backup"
vlabench_root = REPO_ROOT / 'VLABench' / 'VLABench'
os.environ['VLABENCH_ROOT'] = str(vlabench_root)
sys.path.insert(0, str(REPO_ROOT / 'VLABench'))

# 导入VLABench评估组件
_VLM_EVALUATOR_IMPORT_ERROR = None
try:
    from VLABench.evaluation.evaluator import VLMEvaluator as _OfficialVLMEvaluator
except Exception as e:
    _OfficialVLMEvaluator = None
    _VLM_EVALUATOR_IMPORT_ERROR = e

_VLABENCH_COMMON_IMPORT_ERROR = None
try:
    from VLABench.evaluation.model.vlm.base import BaseVLM, get_ti_list
    from VLABench.evaluation.utils import get_final_score
except Exception as e:
    _VLABENCH_COMMON_IMPORT_ERROR = e

    def _load_module_from_file(module_name: str, file_path: Path):
        spec = importlib.util.spec_from_file_location(module_name, str(file_path))
        module = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(module)
        return module

    _base_module = _load_module_from_file(
        "vlabench_vlm_base_fallback",
        REPO_ROOT / "VLABench" / "VLABench" / "evaluation" / "model" / "vlm" / "base.py",
    )
    _utils_module = _load_module_from_file(
        "vlabench_eval_utils_fallback",
        REPO_ROOT / "VLABench" / "VLABench" / "evaluation" / "utils.py",
    )
    BaseVLM = _base_module.BaseVLM
    get_ti_list = _base_module.get_ti_list
    get_final_score = _utils_module.get_final_score

if _OfficialVLMEvaluator is not None:
    VLMEvaluator = _OfficialVLMEvaluator
else:
    class VLMEvaluator:
        """
        Lightweight fallback evaluator for VLM scoring.

        Purpose:
        - avoid hard runtime dependency on dm_control/labmaze when only doing
          dataset-based VLM evaluation.
        """

        def __init__(
            self,
            tasks,
            n_episodes,
            data_path="./dataset",
            save_path="./output",
            language="en",
        ):
            self.tasks = tasks
            self.n_episodes = n_episodes
            self.data_path = data_path
            assert os.path.exists(data_path), "Data path does not exist"
            self.save_path = save_path
            os.makedirs(save_path, exist_ok=True)
            self.all_task_list = [d for d in os.listdir(data_path) if os.path.isdir(os.path.join(data_path, d))]
            self.eval_tasks = tasks

            with open(
                os.path.join(os.environ["VLABENCH_ROOT"], f"configs/prompt/eval_vlm_{language}.txt"),
                "r",
                encoding="utf-8",
            ) as file:
                self.pre_prompt = file.read()

            seq_independent_task_config_path = os.path.join(
                os.environ["VLABENCH_ROOT"], "configs/evaluation/seq_independent_task.json"
            )
            with open(seq_independent_task_config_path, "r") as f:
                self.seq_independent_task = json.load(f)

            dim2task_config_path = os.path.join(os.environ["VLABENCH_ROOT"], "configs/evaluation/dim2task.json")
            with open(dim2task_config_path, "r") as f:
                self.dim2task = json.load(f)

            self.task2dim = {}
            self.get_task2dim()
            self.language = language

        def get_task2dim(self):
            for dim in self.dim2task:
                for task in self.dim2task[dim]:
                    self.task2dim[task] = dim
            return self.task2dim

        def change_language(self, language):
            self.language = language
            with open(
                os.path.join(os.environ["VLABENCH_ROOT"], f"configs/prompt/eval_vlm_{language}.txt"),
                "r",
                encoding="utf-8",
            ) as f:
                self.pre_prompt = f.read()

        def build_input(self, task_name, example_num, few_shot_num=0):
            prepared_input = {"pre_prompt": self.pre_prompt}

            if few_shot_num != 0:
                prepared_input["shot_input_pic"] = {}
                prepared_input["shot_input_pic_gt"] = {}
                prepared_input["shot_input_instruction"] = {}
                prepared_input["shot_output"] = {}

            for i in range(few_shot_num):
                shot_task_name = random.choice(self.all_task_list)
                shot_examples = [d for d in os.listdir(os.path.join(self.data_path, shot_task_name)) if d.startswith("example")]
                shot_example_num = int(random.choice(shot_examples)[7:])
                while shot_task_name == task_name and shot_example_num == int(example_num):
                    shot_task_name = random.choice(self.all_task_list)
                    shot_examples = [d for d in os.listdir(os.path.join(self.data_path, shot_task_name)) if d.startswith("example")]
                    shot_example_num = int(random.choice(shot_examples)[7:])

                shot_input_pic, shot_input_pic_gt, shot_input_instruction = self.load_single_input(shot_task_name, shot_example_num)
                shot_output = self.load_single_output(shot_task_name, shot_example_num)
                prepared_input["shot_input_pic"][str(i)] = shot_input_pic
                prepared_input["shot_input_pic_gt"][str(i)] = shot_input_pic_gt
                prepared_input["shot_input_instruction"][str(i)] = shot_input_instruction
                prepared_input["shot_output"][str(i)] = shot_output

            input_pic, input_pic_gt, input_instruction = self.load_single_input(task_name, example_num)
            prepared_input["input_pic"] = input_pic
            prepared_input["input_pic_gt"] = input_pic_gt
            prepared_input["input_instruction"] = input_instruction
            return prepared_input

        def get_result_save_path(self, vlm_name, few_shot_num, with_CoT, eval_dim):
            model_result_save_path = os.path.join(self.save_path, vlm_name, self.language)
            if not with_CoT:
                model_result_save_path = os.path.join(model_result_save_path, str(few_shot_num) + "_shot", eval_dim)
            else:
                model_result_save_path = os.path.join(model_result_save_path, str(few_shot_num) + "_shot_CoT", eval_dim)
            os.makedirs(model_result_save_path, exist_ok=True)
            return model_result_save_path

        def load_single_input(self, task_name, example_num):
            input_pic_path = os.path.join(self.data_path, task_name, "example" + str(example_num), "input/input.png")
            input_pic_gt_path = os.path.join(self.data_path, task_name, "example" + str(example_num), "input/input_mask.png")
            input_instruction_path = os.path.join(self.data_path, task_name, "example" + str(example_num), "input/instruction.txt")
            input_instruction = open(input_instruction_path, "r", encoding="utf-8").read()
            return input_pic_path, input_pic_gt_path, input_instruction

        def load_single_output(self, task_name, example_num):
            gt_operation_sequence_path = os.path.join(
                self.data_path, task_name, "example" + str(example_num), "output/operation_sequence.json"
            )
            with open(gt_operation_sequence_path, "r", encoding="utf-8") as f:
                gt_operation_sequence = json.load(f)
            return gt_operation_sequence

        def get_single_anwer(self, task_name, example_num, vlm, few_shot_num=0, with_CoT=False):
            outputs = vlm.evaluate(self.build_input(task_name, example_num, few_shot_num), self.language, with_CoT=with_CoT)
            if not isinstance(outputs, dict):
                return {"format_error": outputs}
            return outputs

        def check_filled_output(self, answer):
            return any([key in answer for key in ["skill_sequence", "format_error"]])

# 创建自定义VLMEvaluator子类，修复get_result_save_path方法
class CustomVLMEvaluator(VLMEvaluator):
    """自定义评估器，修复get_result_save_path方法"""
    
    def get_result_save_path(self, vlm_name, few_shot_num=0, with_CoT=False, eval_dim=None):
        """重写get_result_save_path方法，使用初始化时传入的save_path"""
        # 构造模型特定的保存目录名，包含 few-shot 信息
        suffix = f"_{few_shot_num}shot" if few_shot_num > 0 else ""
        if with_CoT:
            suffix += "_CoT"
        
        # 返回模型特定的保存路径，基于 self.save_path (即维度目录)
        return os.path.join(self.save_path, f"{vlm_name}{suffix}")

    def _get_task_example_ids(self, task_name):
        """Return deterministic example ids for one task, respecting n_episodes."""
        task_path = os.path.join(self.data_path, task_name)
        if not os.path.isdir(task_path):
            return []

        example_ids = []
        for entry in os.listdir(task_path):
            if not entry.startswith("example"):
                continue
            suffix = entry[len("example") :]
            if suffix.isdigit():
                example_ids.append(int(suffix))
        example_ids.sort()

        # n_episodes <= 0 means evaluate all examples under this task.
        if getattr(self, "n_episodes", 0) and self.n_episodes > 0:
            example_ids = example_ids[: self.n_episodes]
        return [str(i) for i in example_ids]
    
    def evaluate(self, vlm, task_list=None, save_interval=1, few_shot_num=0, with_CoT=False, eval_dim=None):
        """重写evaluate方法，确保正确传递eval_dim参数"""
        # 如果没有提供eval_dim，使用默认值
        if eval_dim is None:
            eval_dim = "default"
        save_interval = max(1, int(save_interval))
            
        print(Fore.YELLOW + Style.BRIGHT + "\n\nworking on ",end = "")
        print(Fore.BLUE + Style.BRIGHT + vlm.name)

        if task_list is None or len(task_list) == 0:
            task_list = self.eval_tasks
            
        # 使用重写的get_result_save_path方法，传递eval_dim参数
        model_result_save_path = self.get_result_save_path(vlm.name, few_shot_num, with_CoT, eval_dim)
        if not os.path.exists(model_result_save_path):
            os.makedirs(model_result_save_path)

        model_result_output_save_file = os.path.join(model_result_save_path, "output.json")
        if os.path.exists(model_result_output_save_file):
            with open(model_result_output_save_file) as f:
                model_output = json.load(f)
        else:
            model_output = {}
            model_output["benchmeatinfo"] = {}
            model_output["benchmeatinfo"]["existing_num"] = 0
            model_output["benchmeatinfo"]["already_running_time"] = 0
            _atomic_dump_json(model_result_output_save_file, model_output)

        test_example_list = []
        is_resuming = False
        existing_num = 0
        for task_name in task_list:
            for example_num in self._get_task_example_ids(task_name):
                if task_name in model_output and str(example_num) in model_output[task_name]:
                    if self.check_filled_output(model_output[task_name][str(example_num)]):
                        is_resuming = True
                        existing_num += 1
                        continue
                test_example_list.append((task_name, str(example_num)))
                
        if len(test_example_list) == 0:
            print(Fore.MAGENTA + Style.BRIGHT + "All examples are already exist")
            return model_output

        if model_output["benchmeatinfo"]["existing_num"] == 0:
            model_output["benchmeatinfo"]["existing_num"] = existing_num
            model_output["benchmeatinfo"]["already_running_time"] = existing_num * 10

        elif model_output["benchmeatinfo"]["existing_num"] != existing_num:
            model_output["benchmeatinfo"]["already_running_time"] = model_output["benchmeatinfo"]["already_running_time"] * existing_num / model_output["benchmeatinfo"]["existing_num"]
            model_output["benchmeatinfo"]["existing_num"] = existing_num
        already_running_time = model_output["benchmeatinfo"]["already_running_time"]

        test_example_num = len(test_example_list)
        working_start_time = time.time()
        working_number = 0
        stop_requested = False

        def _checkpoint():
            new_existing_num = existing_num + working_number
            model_output["benchmeatinfo"]["existing_num"] = new_existing_num
            model_output["benchmeatinfo"]["already_running_time"] = time.time() - working_start_time + already_running_time
            _atomic_dump_json(model_result_output_save_file, model_output)

        def _request_stop(signum, _frame):
            nonlocal stop_requested
            stop_requested = True
            print(
                Fore.YELLOW
                + Style.BRIGHT
                + f"\n[Signal] Received {signum}; will save checkpoint and stop after current sample."
            )

        previous_handlers = {}
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                previous_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _request_stop)
            except Exception:
                import sys as _sys; print(f'[warn] ignored cleanup error in run_vlm_evaluation.py', file=_sys.stderr)

        print(Fore.YELLOW + Style.BRIGHT + "working start at " + time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))

        if is_resuming: 
            print(Fore.MAGENTA + Style.BRIGHT + "{} example existed. Resume start at task: {}, example: {}".format(existing_num, test_example_list[0][0], test_example_list[0][1]))
        
        try:
            for task_name, example_num in test_example_list:
                if stop_requested:
                    break
                try:
                    if task_name not in model_output:
                        model_output[task_name] = {}
                    if example_num not in model_output[task_name]:
                        model_output[task_name][example_num] = {}
                    #   answer should be a dict with keys: operation_sequence / format_error
                    #   if format_error is not in dict, it means the answer is not valid
                    answer = self.get_single_anwer(task_name, example_num, vlm, few_shot_num, with_CoT)
                    model_output[task_name][example_num] = answer
                except Exception as e:
                    print("\n\nError in task: ", task_name, " example: ", example_num)
                    print(e)
                    traceback.print_exc()
                    _checkpoint()
                    raise e
                
                # 先递增计数，再判断保存（确保断电时进度不丢失）
                working_number += 1
                
                # 使用 working_number 判断保存时机
                if working_number % save_interval == 0 or stop_requested:
                    _checkpoint()

                now_time = time.time()
                total_using_time = now_time - working_start_time + already_running_time
                average_using_time = total_using_time / (working_number + existing_num)
                predict_time = average_using_time * (test_example_num - working_number)
                question_percentage = int((working_number + existing_num) / (test_example_num + existing_num) * 100)
                print(Fore.GREEN + question_percentage*'-',end='', flush=True)
                print(Fore.RED + (100-question_percentage)*'-',end='', flush=True)
                print(Fore.GREEN +  "{:>3}%({:>3}/{:>3})".format(question_percentage, (working_number + existing_num), (test_example_num + existing_num)),end='', flush=True)
                print(Fore.GREEN + " using:{:>3}h{:>2}m{:>2}s, ".format(int(total_using_time/3600), int((total_using_time%3600)/60), int(total_using_time%60)),end='', flush=True)
                print(Fore.GREEN + "remain:{:>3}h{:>2}m{:>2}s".format(int(predict_time/3600), int((predict_time%3600)/60), int(predict_time%60)),end='         \r', flush=True)

            _checkpoint()
            print(Fore.YELLOW + Style.BRIGHT + "working end at " + time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))
        finally:
            for sig, handler in previous_handlers.items():
                try:
                    signal.signal(sig, handler)
                except Exception:
                    import sys as _sys; print(f'[warn] ignored cleanup error in run_vlm_evaluation.py', file=_sys.stderr)

        if stop_requested:
            print(Fore.YELLOW + Style.BRIGHT + "Checkpoint saved. Exiting due to stop signal.")
            raise KeyboardInterrupt("Interrupted by signal; checkpoint saved.")

        return model_output
    
    def get_final_score_dict(self, vlm_name, few_shot_num=0, with_CoT=False, eval_dim=None):
        """重写get_final_score_dict方法，添加eval_dim参数"""
        # 如果没有提供eval_dim，使用默认值
        if eval_dim is None:
            eval_dim = "default"
            
        output_file = os.path.join(self.get_result_save_path(vlm_name, few_shot_num, with_CoT, eval_dim), "output.json")
        if not os.path.exists(output_file):
            print(Fore.RED + Style.BRIGHT + f"output file not exist for model: {vlm_name}, few_shot_num: {few_shot_num}, with_CoT: {with_CoT}, eval_dim: {eval_dim}")
            return None
        with open(output_file) as f:
            model_output = json.load(f)

        final_score_dict = {}

        for task_name in model_output:
            if task_name == "benchmeatinfo":
                continue
            if task_name not in final_score_dict:
                final_score_dict[task_name] = {}
            for example_num in model_output[task_name]:
                if example_num not in final_score_dict[task_name]:
                    final_score_dict[task_name][example_num] = {}

                if "format_error" in model_output[task_name][example_num]:
                    final_score_dict[task_name][example_num] = {
                        "skill_match_score": 0,
                        "entity_match_score": 0,
                        "skill_with_entity_match_score": 0,
                        "exact_match_score": 0,
                        "total_score": 0
                    }
                    continue
                standard_output = self.load_single_output(task_name, example_num)["skill_sequence"]
                try:
                    model_skill_sequence = model_output[task_name][example_num]["skill_sequence"]
                    dependency = "Sequential" if task_name not in self.seq_independent_task else "Seq-independent"
                    example_score = get_final_score(standard_output, model_skill_sequence, dependency=dependency)
                    final_score_dict[task_name][example_num] = example_score
                except:
                    final_score_dict[task_name][example_num] = {
                        "skill_match_score": 0,
                        "entity_match_score": 0,
                        "skill_with_entity_match_score": 0,
                        "exact_match_score": 0,
                        "total_score": 0
                    }
                
        final_score_dict_save_path = os.path.join(self.get_result_save_path(vlm_name, few_shot_num, with_CoT, eval_dim), "final_score.json")
        with open(final_score_dict_save_path, 'w', encoding="utf-8") as f:
            json.dump(final_score_dict, f, ensure_ascii=False, indent=4)
        return final_score_dict

# 禁用warnings
warnings.filterwarnings("ignore")
try:
    from colorama import Fore, Back, Style, init
    init(autoreset=True)
except ImportError:
    class Fore:
        YELLOW = ""
        BLUE = ""
        GREEN = ""
        RED = ""
        MAGENTA = ""
    class Style:
        BRIGHT = ""

if _OfficialVLMEvaluator is None:
    print(
        Fore.YELLOW
        + Style.BRIGHT
        + f"[Warn] Official VLMEvaluator unavailable, using lightweight fallback: {_VLM_EVALUATOR_IMPORT_ERROR}"
    )
if _VLABENCH_COMMON_IMPORT_ERROR is not None:
    print(
        Fore.YELLOW
        + Style.BRIGHT
        + f"[Warn] VLABench package import fallback enabled: {_VLABENCH_COMMON_IMPORT_ERROR}"
    )

STRICT_JSON_INSTRUCTION = (
    "\n\n[Output Format - Mandatory]\n"
    "Return ONLY a JSON array enclosed in a ```json code block.\n"
    "Do not output explanations before or after the JSON.\n"
    "Schema:\n"
    "```json\n"
    "[\n"
    "  {\"name\": \"skill_name\", \"params\": {\"key\": \"value\"}}\n"
    "]\n"
    "```\n"
)


def _append_strict_json_instruction(ti_list, enabled: bool):
    if not enabled:
        return ti_list
    copied = list(ti_list)
    copied.append(("text", STRICT_JSON_INSTRUCTION))
    return copied


def _extract_json_from_text(text: str, parse_mode: str = "legacy"):
    if not isinstance(text, str) or not text.strip():
        return None
    # Keep parser behavior aligned with official VLABench wrappers:
    # only accept fenced ```json ... ``` block.
    try:
        json_data = text.split("```json")[1].split("```")[0]
        return json.loads(json_data)
    except Exception:
        return None


def _build_eval_output(response_text: str, parse_mode: str = "legacy", ignore_format_error: bool = False):
    output = {"origin_output": response_text if isinstance(response_text, str) else str(response_text)}
    seq = _extract_json_from_text(output["origin_output"], parse_mode=parse_mode)
    if seq is not None:
        output["skill_sequence"] = seq
        return output

    if ignore_format_error:
        # Debug-only path: keep evaluation running without hard format-zeroing.
        output["skill_sequence"] = []
        output["parse_warning"] = "format_ignored_as_empty_sequence"
        return output

    output["format_error"] = "format_error"
    return output


def _atomic_dump_json(file_path: str, payload: dict):
    """Crash-safe JSON dump to avoid partial/corrupted checkpoints."""
    tmp_path = f"{file_path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=4)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, file_path)


class QwenVLAdapter(BaseVLM):
    """
    Qwen-VL 系列适配器 (支持 Qwen2-VL, Qwen2.5-VL, Qwen3-VL)
    """
    def __init__(
        self,
        model_path: str,
        device: str = "cuda:0",
        batch_size: int = 4,
        baseline_path: str = None,
        parse_mode: str = "legacy",
        force_json_prompt: bool = False,
        ignore_format_error: bool = False,
    ) -> None:
        self.model_path = model_path
        self.baseline_path = baseline_path
        self.device = device
        self.batch_size = batch_size
        self.parse_mode = parse_mode
        self.force_json_prompt = force_json_prompt
        self.ignore_format_error = ignore_format_error
        super().__init__()
        
        self.total_gpu_memory = torch.cuda.get_device_properties(device).total_memory / 1024**3 if torch.cuda.is_available() else 0
        
        print(f"{Fore.YELLOW}正在加载 Qwen-VL 模型: {model_path}")
        self._load_model()
        self.model.eval()
        self.print_memory_usage("模型加载完成")
    
    def _load_model(self):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        print(f"{Fore.GREEN}✓ 使用BF16精度{Style.RESET_ALL}")
        
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map="auto"
        )
        self.processor = AutoProcessor.from_pretrained(self.model_path)
        
        # 尝试加载模板
        baseline_template = None
        if self.baseline_path and os.path.exists(self.baseline_path):
            bt_path = os.path.join(self.baseline_path, "chat_template.json")
            if os.path.exists(bt_path):
                try:
                    with open(bt_path, 'r') as f:
                        data = json.load(f)
                        baseline_template = data.get("chat_template")
                        if baseline_template:
                            print(f"{Fore.GREEN}✓ 已成功沿用 Baseline 模板{Style.RESET_ALL}")
                except: pass

        if baseline_template:
            self.processor.chat_template = baseline_template
        elif not hasattr(self.processor, 'chat_template') or self.processor.chat_template is None:
            chat_template_path = os.path.join(self.model_path, "chat_template.json")
            if os.path.exists(chat_template_path):
                with open(chat_template_path, 'r') as f:
                    template_data = json.load(f)
                    if isinstance(template_data, dict) and "chat_template" in template_data:
                        self.processor.chat_template = template_data["chat_template"]
    
    def print_memory_usage(self, prefix: str = ""):
        if not torch.cuda.is_available(): return
        allocated = torch.cuda.memory_allocated(self.device) / 1024**3
        print(f"{prefix} - 显存使用: {allocated:.1f}GB/{self.total_gpu_memory:.1f}GB")
    
    def evaluate(self, input_dict, language="en", with_CoT=False):
        self.print_memory_usage("开始推理")
        ti_list = get_ti_list(input_dict, language, with_CoT=with_CoT)
        ti_list = _append_strict_json_instruction(ti_list, self.force_json_prompt)
        
        content = []
        image_list = []
        for ti in ti_list:
            if ti[0] == "text":
                content.append({"type": "text", "text": ti[1]})
            elif ti[0] == "image":
                content.append({"type": "image"})
                image_list.append(Image.open(ti[1]).convert('RGB'))
        
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        
        inputs = self.processor(text=[text], images=image_list if image_list else None, padding=True, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        try:
            with torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs, max_new_tokens=512, do_sample=False,
                    pad_token_id=self.processor.tokenizer.eos_token_id
                )
                input_len = inputs["input_ids"].shape[1]
                output_text = self.processor.batch_decode(generated_ids[:, input_len:], skip_special_tokens=True)[0]
            
            output = _build_eval_output(
                output_text,
                parse_mode=self.parse_mode,
                ignore_format_error=self.ignore_format_error,
            )
        except Exception as e:
            output = {"origin_output": "", "format_error": "inference_error"}
        
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        return output

    def get_name(self):
        return os.path.basename(self.model_path)


class InternVLAdapter(BaseVLM):
    """
    InternVL 适配器.
    - 优先使用 InternVL3 推荐的 ImageTextToText 推理接口
    - 若模型不支持，则回退到旧版 chat 接口
    """
    def __init__(
        self,
        model_path: str,
        device: str = "cuda:0",
        batch_size: int = 4,
        baseline_path: str = None,
        parse_mode: str = "legacy",
        force_json_prompt: bool = False,
        ignore_format_error: bool = False,
    ) -> None:
        self.model_path = model_path
        self.device = device
        self.parse_mode = parse_mode
        self.force_json_prompt = force_json_prompt
        self.ignore_format_error = ignore_format_error
        super().__init__()
        
        print(f"{Fore.YELLOW}正在加载 InternVL 模型: {model_path}")
        self.backend = "it2t"
        self.processor = None
        self.tokenizer = None
        self.model = None

        # 1) InternVL3 官方推荐接口（transformers AutoModelForImageTextToText + AutoProcessor）
        try:
            from transformers import AutoModelForImageTextToText, AutoProcessor
            self.model = AutoModelForImageTextToText.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
                device_map="auto",
            ).eval()
            self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
            self.backend = "it2t"
            print(f"{Fore.GREEN}✓ InternVL 使用 it2t 接口{Style.RESET_ALL}")
            return
        except Exception as e:
            print(f"{Fore.YELLOW}[Warn] it2t 接口加载失败，回退 legacy chat: {type(e).__name__}: {e}{Style.RESET_ALL}")

        # 2) 旧版 InternVL chat 接口（兼容历史模型）
        from transformers import AutoModel, AutoTokenizer
        self.model = AutoModel.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
            trust_remote_code=True, device_map="auto"
        ).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=False)
        self.backend = "legacy_chat"

        import torchvision.transforms as T
        from torchvision.transforms.functional import InterpolationMode
        self.IMAGENET_MEAN = (0.485, 0.456, 0.406)
        self.IMAGENET_STD = (0.229, 0.224, 0.225)
        self.transform = T.Compose([
            T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
            T.Resize((448, 448), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=self.IMAGENET_MEAN, std=self.IMAGENET_STD)
        ])

    def dynamic_preprocess(self, image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
        orig_width, orig_height = image.size
        aspect_ratio = orig_width / orig_height
        target_ratios = set((i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1) if i * j <= max_num and i * j >= min_num)
        target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])
        
        best_ratio_diff = float('inf')
        best_ratio = (1, 1)
        area = orig_width * orig_height
        for ratio in target_ratios:
            target_aspect_ratio = ratio[0] / ratio[1]
            ratio_diff = abs(aspect_ratio - target_aspect_ratio)
            if ratio_diff < best_ratio_diff:
                best_ratio_diff = ratio_diff
                best_ratio = ratio
            elif ratio_diff == best_ratio_diff:
                if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                    best_ratio = ratio
        
        target_width = image_size * best_ratio[0]
        target_height = image_size * best_ratio[1]
        blocks = best_ratio[0] * best_ratio[1]
        resized_img = image.resize((target_width, target_height))
        processed_images = []
        for i in range(blocks):
            box = ((i % best_ratio[0]) * image_size, (i // best_ratio[0]) * image_size, ((i % best_ratio[0]) + 1) * image_size, ((i // best_ratio[0]) + 1) * image_size)
            processed_images.append(resized_img.crop(box))
        if use_thumbnail and len(processed_images) != 1:
            processed_images.append(image.resize((image_size, image_size)))
        return processed_images

    def evaluate(self, input_dict, language="en", with_CoT=False):
        ti_list = get_ti_list(input_dict, language, with_CoT=with_CoT)
        ti_list = _append_strict_json_instruction(ti_list, self.force_json_prompt)

        try:
            if self.backend == "it2t":
                content = []
                for ti in ti_list:
                    if ti[0] == "text":
                        content.append({"type": "text", "text": ti[1]})
                    elif ti[0] == "image":
                        content.append({"type": "image", "image": Image.open(ti[1]).convert('RGB')})

                messages = [{"role": "user", "content": content}]
                inputs = self.processor.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                if "pixel_values" in inputs:
                    inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)

                with torch.no_grad():
                    gen_kwargs = dict(
                        max_new_tokens=512,
                        do_sample=False,
                    )
                    eos_id = None
                    if hasattr(self.processor, "tokenizer") and self.processor.tokenizer is not None:
                        eos_id = self.processor.tokenizer.eos_token_id
                    if eos_id is not None:
                        gen_kwargs["pad_token_id"] = eos_id
                    generated_ids = self.model.generate(
                        **inputs,
                        **gen_kwargs,
                    )
                response = self.processor.decode(
                    generated_ids[0, inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True,
                )
            else:
                prompt = ""
                pixel_values_list = []
                for ti in ti_list:
                    if ti[0] == "text":
                        prompt += ti[1]
                    elif ti[0] == "image":
                        prompt += "<image>\n"
                        img = Image.open(ti[1]).convert('RGB')
                        patches = self.dynamic_preprocess(img, image_size=448, use_thumbnail=True, max_num=12)
                        pixel_values = torch.stack([self.transform(p) for p in patches])
                        pixel_values_list.append(pixel_values)

                if pixel_values_list:
                    pixel_values = torch.cat(pixel_values_list, dim=0).to(torch.bfloat16).to(self.device)
                else:
                    pixel_values = None
                generation_config = dict(max_new_tokens=512, do_sample=False)
                response = self.model.chat(self.tokenizer, pixel_values, prompt, generation_config)

            output = _build_eval_output(
                response,
                parse_mode=self.parse_mode,
                ignore_format_error=self.ignore_format_error,
            )
        except Exception as e:
            output = {"origin_output": f"{type(e).__name__}: {e}", "format_error": "inference_error"}
        
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        return output

    def get_name(self):
        return os.path.basename(self.model_path)


class MiniCPMVAdapter(BaseVLM):
    """
    MiniCPM-V 适配器
    """
    def __init__(
        self,
        model_path: str,
        device: str = "cuda:0",
        batch_size: int = 4,
        baseline_path: str = None,
        quantization: str = None,
        parse_mode: str = "legacy",
        force_json_prompt: bool = False,
        ignore_format_error: bool = False,
    ) -> None:
        self.model_path = model_path
        self.device = device
        self.parse_mode = parse_mode
        self.force_json_prompt = force_json_prompt
        self.ignore_format_error = ignore_format_error
        super().__init__()
        
        print(f"{Fore.YELLOW}正在加载 MiniCPM-V 模型: {model_path} (Quantization: {quantization})")
        from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig
        
        load_params = {
            "trust_remote_code": True,
            "attn_implementation": 'sdpa',
            "torch_dtype": torch.bfloat16
        }
        
        if quantization == "4bit":
            load_params["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            load_params["device_map"] = "auto"
        elif quantization == "8bit":
            load_params["load_in_8bit"] = True
            load_params["device_map"] = "auto"
        else:
            load_params["device_map"] = "auto"

        self.model = AutoModel.from_pretrained(model_path, **load_params).eval()
        if quantization is None:
            self.model = self.model.cuda()
            
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    def evaluate(self, input_dict, language="en", with_CoT=False):
        ti_list = get_ti_list(input_dict, language, with_CoT=with_CoT)
        ti_list = _append_strict_json_instruction(ti_list, self.force_json_prompt)
        content = []
        for ti in ti_list:
            if ti[0] == "text":
                content.append(ti[1])
            elif ti[0] == "image":
                content.append(Image.open(ti[1]).convert('RGB'))
        
        msgs = [{'role': 'user', 'content': content}]
        try:
            response = self.model.chat(image=None, msgs=msgs, tokenizer=self.tokenizer)
            output = _build_eval_output(
                response,
                parse_mode=self.parse_mode,
                ignore_format_error=self.ignore_format_error,
            )
        except Exception as e:
            output = {"origin_output": "", "format_error": "inference_error"}
            
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        return output

    def get_name(self):
        return os.path.basename(self.model_path)


class JeniyaAPIAdapter(BaseVLM):
    """
    Jeniya OpenAI-compatible API 适配器.

    约束:
    - 仅直连 Jeniya（默认 https://jeniya.top/v1）
    - 禁用代理变量，避免走本地/系统代理
    """

    RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}

    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        batch_size: int = 1,
        baseline_path: str = None,
        parse_mode: str = "legacy",
        force_json_prompt: bool = True,
        ignore_format_error: bool = False,
        api_base: str = None,
        api_key: str = None,
        timeout_sec: float = 90.0,
        max_retries: int = 6,
        retry_base_sec: float = 1.2,
        max_tokens: int = 512,
        reasoning_effort: str = "minimal",
        response_format: str = "json_object",
        disable_proxy: bool = True,
    ) -> None:
        self.model_path = model_path
        self.model = model_path
        self.parse_mode = parse_mode
        self.force_json_prompt = force_json_prompt
        self.ignore_format_error = ignore_format_error
        self.timeout_sec = float(timeout_sec)
        self.max_retries = int(max_retries)
        self.retry_base_sec = float(retry_base_sec)
        self.max_tokens = int(max_tokens)
        self.reasoning_effort = reasoning_effort
        self.response_format = response_format
        self.disable_proxy = bool(disable_proxy)

        # 优先级: 显式参数 > 环境变量 > 默认值
        env_base = os.getenv("JENIYA_API_BASE") or os.getenv("JENIYA_BASE_URL")
        self.api_base = self._normalize_api_base(api_base or env_base or "https://jeniya.top/v1")
        self.chat_url = urljoin(self.api_base.rstrip("/") + "/", "chat/completions")
        self.api_key = api_key or os.getenv("JENIYA_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("Missing API key. Set --jeniya_api_key or JENIYA_API_KEY/OPENAI_API_KEY.")

        if self.disable_proxy:
            self._clear_proxy_env()

        super().__init__()
        print(f"{Fore.YELLOW}使用 Jeniya API 评估模型: {self.model} @ {self.api_base}{Style.RESET_ALL}")

    @staticmethod
    def _clear_proxy_env():
        for key in (
            "http_proxy",
            "https_proxy",
            "all_proxy",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "NO_PROXY",
            "no_proxy",
        ):
            os.environ.pop(key, None)

    @staticmethod
    def _normalize_api_base(raw: str) -> str:
        base = (raw or "").strip()
        if not base:
            return "https://jeniya.top/v1"
        base = base.rstrip("/")
        if base.endswith("/chat/completions"):
            base = base[: -len("/chat/completions")]
        if not base.endswith("/v1"):
            base += "/v1"
        return base

    @staticmethod
    def _is_reasoning_effort_unsupported(message: str) -> bool:
        text = (message or "").lower()
        return any(
            key in text
            for key in (
                "unrecognized request argument supplied: reasoning_effort",
                "unknown parameter: reasoning_effort",
                "unsupported parameter: reasoning_effort",
                "invalid request argument: reasoning_effort",
            )
        )

    def _should_send_reasoning_effort(self) -> bool:
        model_name = (self.model or "").lower()
        # 目前仅在 gpt-5 系列上显式启用，避免对不支持参数的模型触发无效重试。
        return "gpt-5" in model_name

    @staticmethod
    def _encode_image_to_data_uri(image_path: str) -> str:
        path = Path(image_path)
        suffix = path.suffix.lower()
        mime = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
        }.get(suffix, "image/png")
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("ascii")
        return f"data:{mime};base64,{b64}"

    def _post_json_with_retry(self, payload: dict) -> dict:
        headers = {
            "Accept": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        last_error = None
        for attempt in range(1, self.max_retries + 1):
            status = None
            text = ""
            err_msg = None
            try:
                req = urllib_request.Request(self.chat_url, data=body, headers=headers, method="POST")
                if self.disable_proxy:
                    opener = urllib_request.build_opener(urllib_request.ProxyHandler({}))
                else:
                    opener = urllib_request.build_opener()
                with opener.open(req, timeout=self.timeout_sec) as resp:
                    status = int(resp.getcode())
                    text = resp.read().decode("utf-8", errors="replace")
            except urllib_error.HTTPError as e:
                status = int(e.code)
                text = e.read().decode("utf-8", errors="replace")
            except Exception as e:
                last_error = e
                status = None

            data = None
            if text:
                try:
                    data = json.loads(text)
                except Exception:
                    data = None

            # 成功路径
            if status is not None and 200 <= status < 300 and isinstance(data, dict) and "error" not in data:
                return data

            # 失败判断
            if isinstance(data, dict) and "error" in data:
                err = data.get("error", {})
                err_msg = err.get("message", str(err))
                last_error = RuntimeError(f"HTTP {status}: {err_msg}")
            elif status is not None:
                snippet = (text or "").strip().replace("\n", " ")[:300]
                last_error = RuntimeError(f"HTTP {status}: {snippet}")
            elif last_error is None:
                last_error = RuntimeError("request failed without status")

            retryable = (status in self.RETRYABLE_STATUS) or (status is None)
            if err_msg and self._is_reasoning_effort_unsupported(err_msg):
                retryable = False
            if (not retryable) or attempt >= self.max_retries:
                break
            sleep_sec = min(10.0, self.retry_base_sec * (2 ** (attempt - 1)))
            time.sleep(sleep_sec)

        raise RuntimeError(f"Jeniya API call failed after {self.max_retries} attempts: {last_error}")

    def _build_payload(self, ti_list):
        content = []
        for ti in ti_list:
            if ti[0] == "text":
                content.append({"type": "text", "text": ti[1]})
            elif ti[0] == "image":
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": self._encode_image_to_data_uri(ti[1])},
                    }
                )

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "stream": False,
            "max_tokens": self.max_tokens,
            "temperature": 0,
        }
        if self.reasoning_effort and self._should_send_reasoning_effort():
            payload["reasoning_effort"] = self.reasoning_effort
        if self.response_format in {"json_object"}:
            payload["response_format"] = {"type": self.response_format}
        return payload

    def evaluate(self, input_dict, language="en", with_CoT=False):
        ti_list = get_ti_list(input_dict, language, with_CoT=with_CoT)
        ti_list = _append_strict_json_instruction(ti_list, self.force_json_prompt)
        try:
            payload = self._build_payload(ti_list)
            try:
                data = self._post_json_with_retry(payload)
            except Exception as e:
                # 兼容服务端参数差异：若 reasoning_effort 不被识别，自动去参重试一次。
                if payload.get("reasoning_effort") and self._is_reasoning_effort_unsupported(str(e)):
                    payload = dict(payload)
                    payload.pop("reasoning_effort", None)
                    data = self._post_json_with_retry(payload)
                else:
                    raise
            choice = (data.get("choices") or [{}])[0]
            message = choice.get("message", {}) if isinstance(choice, dict) else {}
            content = message.get("content", "")
            finish_reason = choice.get("finish_reason")

            # 某些模型会在 token 太小时只产出推理 token，自动提升一次 max_tokens 重试
            if (not content) and finish_reason == "length":
                payload_retry = dict(payload)
                payload_retry["max_tokens"] = max(self.max_tokens * 2, 256)
                data = self._post_json_with_retry(payload_retry)
                choice = (data.get("choices") or [{}])[0]
                message = choice.get("message", {}) if isinstance(choice, dict) else {}
                content = message.get("content", "")

            return _build_eval_output(
                content,
                parse_mode=self.parse_mode,
                ignore_format_error=self.ignore_format_error,
            )
        except Exception as e:
            return {"origin_output": f"{type(e).__name__}: {e}", "format_error": "inference_error"}

    def get_name(self):
        return self.model


def get_adapter(
    model_path,
    device="cuda:0",
    batch_size=4,
    baseline_path=None,
    quantization=None,
    adapter_type="auto",
    parse_mode="legacy",
    force_json_prompt=False,
    ignore_format_error=False,
    jeniya_api_base=None,
    jeniya_api_key=None,
    jeniya_timeout_sec=90.0,
    jeniya_max_retries=6,
    jeniya_retry_base_sec=1.2,
    jeniya_max_tokens=512,
    jeniya_reasoning_effort="minimal",
    jeniya_response_format="json_object",
    jeniya_disable_proxy=True,
):
    """模型适配器工厂.

    adapter_type:
      - auto: by model_path keyword
      - qwen / internvl / minicpm / jeniya: force specific adapter
    """
    adapter_type = (adapter_type or "auto").lower()
    model_path_lower = model_path.lower()

    def _build_jeniya():
        return JeniyaAPIAdapter(
            model_path,
            device=device,
            batch_size=batch_size,
            baseline_path=baseline_path,
            parse_mode=parse_mode,
            force_json_prompt=force_json_prompt,
            ignore_format_error=ignore_format_error,
            api_base=jeniya_api_base,
            api_key=jeniya_api_key,
            timeout_sec=jeniya_timeout_sec,
            max_retries=jeniya_max_retries,
            retry_base_sec=jeniya_retry_base_sec,
            max_tokens=jeniya_max_tokens,
            reasoning_effort=jeniya_reasoning_effort,
            response_format=jeniya_response_format,
            disable_proxy=jeniya_disable_proxy,
        )

    if adapter_type == "internvl":
        return InternVLAdapter(
            model_path, device, batch_size, baseline_path,
            parse_mode=parse_mode,
            force_json_prompt=force_json_prompt,
            ignore_format_error=ignore_format_error,
        )
    if adapter_type == "minicpm":
        return MiniCPMVAdapter(
            model_path, device, batch_size, baseline_path, quantization,
            parse_mode=parse_mode,
            force_json_prompt=force_json_prompt,
            ignore_format_error=ignore_format_error,
        )
    if adapter_type == "qwen":
        return QwenVLAdapter(
            model_path, device, batch_size, baseline_path,
            parse_mode=parse_mode,
            force_json_prompt=force_json_prompt,
            ignore_format_error=ignore_format_error,
        )
    if adapter_type == "jeniya":
        return _build_jeniya()

    if "internvl" in model_path_lower:
        return InternVLAdapter(
            model_path, device, batch_size, baseline_path,
            parse_mode=parse_mode,
            force_json_prompt=force_json_prompt,
            ignore_format_error=ignore_format_error,
        )
    if "minicpm" in model_path_lower:
        return MiniCPMVAdapter(
            model_path, device, batch_size, baseline_path, quantization,
            parse_mode=parse_mode,
            force_json_prompt=force_json_prompt,
            ignore_format_error=ignore_format_error,
        )
    if model_path_lower.startswith("gpt-") or model_path_lower.startswith("gemini-"):
        return _build_jeniya()
    return QwenVLAdapter(
        model_path, device, batch_size, baseline_path,
        parse_mode=parse_mode,
        force_json_prompt=force_json_prompt,
        ignore_format_error=ignore_format_error,
    )


def discover_models(baseline_path: str, checkpoints_dir: str, max_checkpoints: int = None, skip_baseline: bool = False):
    """自动发现所有待评估的模型"""
    import glob
    import re
    
    model_paths = []
    model_names = []
    
    # 添加基线模型
    if not skip_baseline and os.path.exists(baseline_path):
        model_paths.append(baseline_path)
        model_names.append("Baseline")
        print(f"{Fore.GREEN}✓ 发现基线模型: {baseline_path}{Style.RESET_ALL}")
    
    # 扫描checkpoint目录
    if os.path.exists(checkpoints_dir):
        checkpoint_dirs = glob.glob(os.path.join(checkpoints_dir, "checkpoint-*"))
        checkpoint_info = []
        for ckpt_dir in checkpoint_dirs:
            # 修复正则表达式，使用单反斜杠
            match = re.search(r'checkpoint-(\d+)', ckpt_dir)
            if match and os.path.isdir(ckpt_dir):
                step = int(match.group(1))
                checkpoint_info.append((step, ckpt_dir))
        
        # 按步数排序
        checkpoint_info.sort(key=lambda x: x[0])
        
        # 如果max_checkpoints为None，则包含所有checkpoint
        checkpoints_to_include = checkpoint_info if max_checkpoints is None else checkpoint_info[:max_checkpoints]
        
        for step, ckpt_dir in checkpoints_to_include:
            model_paths.append(ckpt_dir)
            model_names.append(f"checkpoint-{step}")
            print(f"{Fore.GREEN}✓ 发现checkpoint: {ckpt_dir}{Style.RESET_ALL}")
        
        if max_checkpoints is None:
            print(f"{Fore.GREEN}✓ 包含所有 {len(checkpoint_info)} 个checkpoints{Style.RESET_ALL}")
        else:
            print(f"{Fore.GREEN}✓ 选择前 {min(max_checkpoints, len(checkpoint_info))} 个checkpoints{Style.RESET_ALL}")
    
    return model_paths, model_names


def prepare_dimension_save_path(dimension: str, model_name: str = None, base_results_dir: str = None):
    """为每个维度准备保存路径。
    
    不再自动备份，以支持断点续传。
    """
    if base_results_dir:
        base_dir = base_results_dir
    else:
        base_dir = str(EVA_RESULTS_ROOT)
        
    dimension_dir = os.path.join(base_dir, dimension)

    # 确保目录存在
    os.makedirs(dimension_dir, exist_ok=True)
    
    if model_name:
        model_dir = os.path.join(dimension_dir, model_name)
        os.makedirs(model_dir, exist_ok=True)
        if os.path.exists(os.path.join(model_dir, "output.json")):
            print(f"{Fore.GREEN}发现已存在的模型结果，将尝试断点续传: {model_dir}{Style.RESET_ALL}")
            
    return dimension_dir

def normalize_dimension_name(name: str) -> str:
    """Normalize legacy aliases to canonical dimension names."""
    alias_map = {
        "CommenSence": "CommonSense",
        "PhysicalLaw": "PhysicsLaw",
        # normalized slug aliases
        "mesh_texture": "M&T",
        "common_sense": "CommonSense",
        "physics_law": "PhysicsLaw",
    }
    return alias_map.get(name, name)


API_MODEL_GROUPS = {
    # 小体量/快速模型：建议更大样本量
    "small": [
        "gpt-5-mini",
        "gpt-4o-mini",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
    ],
    # 高性能模型：建议小样本控成本
    "high": [
        "gemini-3-flash-preview",
        "gemini-3.1-pro-preview",
        "gpt-5.2",
    ],
}


def _split_csv_models(raw: str):
    if not raw:
        return []
    models = []
    for item in raw.split(","):
        x = item.strip()
        if x:
            models.append(x)
    return models


def single_model_evaluate(args, model_name=None):
    """单模型评估"""
    print(f"{Fore.BLUE}{'='*60}")
    print("VLM 任务规划能力评估系统 (基于VLABench)")
    print(f"{'='*60}{Style.RESET_ALL}")
    print(f"评估维度: {args.dimension}")
    print(f"模型路径: {args.model_path}")
    print(f"每任务样本数: {args.num_episodes}")
    print(f"数据路径: {args.data_path}")
    print(f"GPU设备: {args.device}")
    print(f"批次大小: {args.batch_size}")
    print(f"断点保存间隔: {args.save_interval} 样本")
    print(f"JSON解析模式: {args.json_parse_mode}")
    print(f"强制JSON提示: {args.force_json_prompt}")
    print(f"忽略格式错误: {args.ignore_format_error}")
    print(f"{'='*60}")
    
    # 如果是baseline维度，使用所有可用维度
    if args.dimension == "baseline":
        all_dimensions = ["M&T", "CommonSense", "Semantic", "Spatial", "PhysicsLaw", "Complex"]
        print(f"{Fore.YELLOW}Baseline模式: 将评估所有维度{Style.RESET_ALL}")
        all_results = {}
        
        # 创建模型适配器 (移出循环，只加载一次)
        vlm = get_adapter(
            args.model_path, 
            device=args.device,
            batch_size=args.batch_size,
            baseline_path=args.baseline_model,
            quantization=args.quantization,
            adapter_type=args.adapter_type,
            parse_mode=args.json_parse_mode,
            force_json_prompt=args.force_json_prompt,
            ignore_format_error=args.ignore_format_error,
            jeniya_api_base=args.jeniya_api_base,
            jeniya_api_key=args.jeniya_api_key,
            jeniya_timeout_sec=args.jeniya_timeout_sec,
            jeniya_max_retries=args.jeniya_max_retries,
            jeniya_retry_base_sec=args.jeniya_retry_base_sec,
            jeniya_max_tokens=args.jeniya_max_tokens,
            jeniya_reasoning_effort=args.jeniya_reasoning_effort,
            jeniya_response_format=args.jeniya_response_format,
            jeniya_disable_proxy=args.jeniya_disable_proxy,
        )
        
        # 如果提供了model_name参数，则使用它作为模型名称
        if model_name:
            vlm.name = model_name

        for dim in all_dimensions:
            print(f"\n{Fore.CYAN}开始评估维度: {dim}{Style.RESET_ALL}")
            print(f"{'-'*40}")
            
            # 检查数据集路径
            dim_path = os.path.join(args.data_path, dim)
            if not os.path.exists(dim_path):
                print(f"{Fore.RED}警告: 维度路径不存在: {dim_path}，跳过{Style.RESET_ALL}")
                continue
            
            # 获取任务列表，限制最多20个
            all_tasks = [d for d in os.listdir(dim_path) if os.path.isdir(os.path.join(dim_path, d))]
            task_list = all_tasks[:min(len(all_tasks), args.max_tasks)]
            
            print(f"发现 {len(all_tasks)} 个任务，评估前 {len(task_list)} 个: {task_list[:3]}...")
            
            # 为每个维度准备保存路径
            save_path = prepare_dimension_save_path(dim, vlm.name)
            
            # 创建评估器
            evaluator = CustomVLMEvaluator(
                tasks=task_list,
                n_episodes=args.num_episodes,
                data_path=dim_path,
                save_path=save_path,
                language="en"
            )
            
            # 执行评估
            result = evaluator.evaluate(
                vlm,
                save_interval=args.save_interval,
                few_shot_num=args.few_shot_num,
                with_CoT=args.with_cot,
                eval_dim=dim
            )
            
            # 获取最终评分
            final_scores = evaluator.get_final_score_dict(vlm.name, few_shot_num=args.few_shot_num, with_CoT=args.with_cot, eval_dim=dim)
            all_results[dim] = final_scores
            
            if final_scores:
                print(f"{Fore.GREEN}✓ {dim} 维度评估完成{Style.RESET_ALL}")
            else:
                print(f"{Fore.RED}✗ {dim} 维度评估失败{Style.RESET_ALL}")
            
            # 清理GPU缓存
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                gc.collect()
        
        # 生成汇总报告
        print(f"\n{Fore.BLUE}{'='*60}")
        print("Baseline评估完成 - 结果汇总")
        print(f"{'='*60}{Style.RESET_ALL}")
        
        success_dims = [dim for dim, result in all_results.items() if result is not None]
        if success_dims:
            print(f"\n{Fore.GREEN}成功评估 {len(success_dims)}/{len(all_dimensions)} 个维度: {', '.join(success_dims)}{Style.RESET_ALL}")
        else:
            print(f"\n{Fore.RED}所有维度评估均失败{Style.RESET_ALL}")
            
        return all_results
    
    # 非baseline模式，正常处理单个维度
    # 检查数据集路径
    dim_path = os.path.join(args.data_path, args.dimension)
    if not os.path.exists(dim_path):
        print(f"{Fore.RED}错误: 评估维度路径不存在: {dim_path}{Style.RESET_ALL}")
        return None
    
    # 获取任务列表，限制最多20个
    all_tasks = [d for d in os.listdir(dim_path) if os.path.isdir(os.path.join(dim_path, d))]
    task_list = all_tasks[:min(len(all_tasks), args.max_tasks)]
    
    print(f"\\n发现 {len(all_tasks)} 个任务，评估前 {len(task_list)} 个: {task_list[:3]}...")
    if len(all_tasks) > len(task_list):
        print(f"{Fore.YELLOW}注意: 由于max_tasks={args.max_tasks}限制，跳过 {len(all_tasks)-len(task_list)} 个任务{Style.RESET_ALL}")
    
    # 创建模型适配器
    vlm = get_adapter(
        args.model_path, 
        device=args.device,
        batch_size=args.batch_size,
        baseline_path=args.baseline_model,
        quantization=args.quantization,
        adapter_type=args.adapter_type,
        parse_mode=args.json_parse_mode,
        force_json_prompt=args.force_json_prompt,
        ignore_format_error=args.ignore_format_error,
        jeniya_api_base=args.jeniya_api_base,
        jeniya_api_key=args.jeniya_api_key,
        jeniya_timeout_sec=args.jeniya_timeout_sec,
        jeniya_max_retries=args.jeniya_max_retries,
        jeniya_retry_base_sec=args.jeniya_retry_base_sec,
        jeniya_max_tokens=args.jeniya_max_tokens,
        jeniya_reasoning_effort=args.jeniya_reasoning_effort,
        jeniya_response_format=args.jeniya_response_format,
        jeniya_disable_proxy=args.jeniya_disable_proxy,
    )
    
    # 如果提供了model_name参数，则使用它作为模型名称
    if model_name:
        vlm.name = model_name
    
    print(f"评估模型: {vlm.name}")
    
    # 为每个维度准备保存路径，不使用时间戳
    save_path = prepare_dimension_save_path(args.dimension, vlm.name, args.output_dir)
    
    # 创建评估器
    evaluator = CustomVLMEvaluator(
        tasks=task_list,
        n_episodes=args.num_episodes,
        data_path=dim_path,
        save_path=save_path,
        language="en"
    )
    
    # 执行评估
    print(f"\\n{Fore.YELLOW}{'='*60}")
    print("开始评估...")
    print(f"{'='*60}{Style.RESET_ALL}")
    
    result = evaluator.evaluate(
        vlm,
        save_interval=args.save_interval,
        few_shot_num=args.few_shot_num,
        with_CoT=args.with_cot,
        eval_dim=args.dimension
    )
    
    # 获取最终评分
    print(f"\n{Fore.YELLOW}{'='*60}")
    print("计算最终评分...")
    print(f"{'='*60}{Style.RESET_ALL}")
    
    final_scores = evaluator.get_final_score_dict(vlm.name, few_shot_num=args.few_shot_num, with_CoT=args.with_cot, eval_dim=args.dimension)
    
    if final_scores:
        print(f"\n{Fore.GREEN}评估完成!{Style.RESET_ALL}")
        print(f"详细结果保存在: {evaluator.save_path}")
    
    print(f"\n{Fore.GREEN}{'='*60}")
    print("评估完成!")
    print(f"{'='*60}{Style.RESET_ALL}")
    
    return final_scores


def batch_evaluate(args):
    """批量评估模式"""
    print(f"{Fore.BLUE}{'='*60}")
    print("批量VLM评估模式")
    print(f"{'='*60}{Style.RESET_ALL}")
    
    # 发现所有模型
    model_paths, model_names = discover_models(
        args.baseline_model,
        args.checkpoints_dir,
        args.max_checkpoints,
        skip_baseline=args.skip_baseline
    )
    
    if not model_paths:
        print(f"{Fore.RED}错误: 未找到任何模型{Style.RESET_ALL}")
        return None
    
    checkpoint_info = "所有" if args.max_checkpoints is None else f"前{args.max_checkpoints}个"
    task_info = f"最多{args.max_tasks}个" if args.max_tasks < 100 else "所有"
    
    print(f"\\n总计发现 {len(model_paths)} 个模型 ({checkpoint_info})")
    print(f"评估维度: {args.dimension}")
    print(f"每任务样本数: {args.num_episodes}")
    print(f"GPU设备: {args.device}")
    print(f"批次大小: {args.batch_size}")
    print(f"JSON解析模式: {args.json_parse_mode}")
    print(f"强制JSON提示: {args.force_json_prompt}")
    print(f"忽略格式错误: {args.ignore_format_error}")
    print(f"任务限制: {task_info}")
    print(f"{'='*60}")
    
    # 为整个批量评估准备一个共享的维度目录
    if args.output_dir:
        dimension_save_path = os.path.join(args.output_dir, args.dimension)
    else:
        dimension_save_path = os.path.join(str(EVA_RESULTS_ROOT), args.dimension)
        
    os.makedirs(dimension_save_path, exist_ok=True)
    
    all_results = []
    for idx, (model_path, model_name) in enumerate(zip(model_paths, model_names), 1):
        print(f"\\n{Fore.YELLOW}[{idx}/{len(model_paths)}] 开始评估: {model_name}{Style.RESET_ALL}")
        print(f"路径: {model_path}")
        print(f"{'-'*60}")
        
        try:
            # 临时修改args
            args.model_path = model_path
            
            # 显存检查
            if torch.cuda.is_available():
                initial_memory = torch.cuda.memory_allocated(args.device) / 1024**3
                print(f"模型加载前显存使用: {initial_memory:.1f}GB")
            
            result = single_model_evaluate(args, model_name)
            
            if result:
                all_results.append({
                    "model_name": model_name,
                    "model_path": model_path,
                    "result": result
                })
                print(f"{Fore.GREEN}✓ {model_name} 评估完成{Style.RESET_ALL}")
            else:
                print(f"{Fore.RED}✗ {model_name} 评估失败{Style.RESET_ALL}")
            
            # 强制清理GPU缓存
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                gc.collect()
                final_memory = torch.cuda.memory_allocated(args.device) / 1024**3
                print(f"模型清理后显存使用: {final_memory:.1f}GB")
            
        except Exception as e:
            print(f"{Fore.RED}✗ {model_name} 评估出错: {str(e)}{Style.RESET_ALL}")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                gc.collect()
            continue
    
    # 生成汇总报告
    print(f"\\n{Fore.BLUE}{'='*60}")
    print("批量评估完成 - 结果汇总")
    print(f"{'='*60}{Style.RESET_ALL}")
    
    if all_results:
        print(f"\\n{Fore.GREEN}所有模型评估完成！共 {len(all_results)} 个模型{Style.RESET_ALL}")
        print(f"结果保存在维度目录: {dimension_save_path}")
    
    return all_results


def run_api_profile(args):
    """按 API 模型分组批量评测（高性能/小体量）。"""
    profile = (args.api_profile or "none").lower()
    explicit_models = _split_csv_models(args.api_models)

    if explicit_models:
        model_list = explicit_models
    elif profile == "small":
        model_list = API_MODEL_GROUPS["small"]
    elif profile == "high":
        model_list = API_MODEL_GROUPS["high"]
    elif profile == "mixed":
        model_list = API_MODEL_GROUPS["small"] + API_MODEL_GROUPS["high"]
    else:
        return single_model_evaluate(args)

    # 强制走 Jeniya 适配器
    args.adapter_type = "jeniya"
    original_output_dir = args.output_dir
    if not original_output_dir:
        original_output_dir = str(
            REPO_ROOT / "results" / "evals" / "vlabench" / "closed_source" / "api_profile_raw"
        )

    all_results = {}
    print(f"{Fore.BLUE}{'='*60}")
    print("Jeniya API 分组评测模式")
    print(f"模型数量: {len(model_list)}")
    print(f"基础输出目录: {original_output_dir}")
    print(f"{'='*60}{Style.RESET_ALL}")

    for idx, model_id in enumerate(model_list, 1):
        is_small = model_id in API_MODEL_GROUPS["small"]
        is_high = model_id in API_MODEL_GROUPS["high"]

        # 若 mixed 或 explicit 模式，按分组预算覆盖；否则沿用用户传参。
        if is_small:
            args.num_episodes = args.small_num_episodes
            args.max_tasks = args.small_max_tasks
        elif is_high:
            args.num_episodes = args.high_num_episodes
            args.max_tasks = args.high_max_tasks

        args.model_path = model_id
        args.output_dir = original_output_dir

        print(f"\n{Fore.YELLOW}[{idx}/{len(model_list)}] 评测模型: {model_id}{Style.RESET_ALL}")
        print(f"预算: max_tasks={args.max_tasks}, num_episodes={args.num_episodes}")
        result = single_model_evaluate(args, model_name=model_id)
        all_results[model_id] = result

    return all_results


def main():
    parser = argparse.ArgumentParser(description="简化的VLM任务规划能力评估系统")
    parser.add_argument("--dimension", type=str, default="M&T", 
                        choices=[
                            "M&T", "CommonSense", "CommenSence",
                            "Semantic", "Spatial",
                            "PhysicsLaw", "PhysicalLaw",
                            "Complex", "baseline"
                        ],
                        help="评估维度")
    parser.add_argument("--model_path", type=str, default="./models/Qwen3-VL-2B-Instruct",
                        help="模型路径")
    parser.add_argument("--num_episodes", type=int, default=5,
                        help="每个任务评估的样本数")
    parser.add_argument("--data_path", type=str, default="./dataset/vlm_evaluation_v1.0",
                        help="评估数据集路径")
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="GPU设备")
    parser.add_argument("--batch_size", type=int, default=4,
                        help="批次大小 (32G显存建议8-16)")
    parser.add_argument("--batch_mode", action="store_true",
                        help="批量模式：评估基线模型+所有checkpoints")
    parser.add_argument("--baseline_model", type=str, default="./models/Qwen3-VL-2B-Instruct",
                        help="批量模式下的基线模型路径")
    parser.add_argument("--checkpoints_dir", type=str, default="./output",
                        help="批量模式下的checkpoints目录")
    parser.add_argument("--max_checkpoints", type=lambda x: None if x == 'None' else int(x), default=None,
                        help="批量模式下最多评估的checkpoint数量，'None'表示全部")
    parser.add_argument("--max_tasks", type=int, default=20,
                        help="每个维度最多评估的任务数量，默认20个")
    parser.add_argument("--save_interval", type=int, default=1,
                        help="断点保存间隔（每处理多少个样本落盘一次），默认1")
    parser.add_argument("--few-shot-num", type=int, default=0, dest="few_shot_num",
                        help="Few-shot样本数量，0表示zero-shot，1表示one-shot，默认0")
    parser.add_argument("--with-cot", action="store_true", dest="with_cot",
                        help="是否使用Chain-of-Thought推理，默认不使用")
    parser.add_argument("--skip-baseline", action="store_true",
                        help="批量模式下跳过基线模型评估")
    parser.add_argument("--quantization", type=str, default=None, choices=["4bit", "8bit"],
                        help="模型量化方式 (仅支持 MiniCPM-V)")
    parser.add_argument("--adapter_type", type=str, default="auto",
                        choices=["auto", "qwen", "internvl", "minicpm", "jeniya"],
                        help="强制指定模型适配器类型，默认auto按model_path推断")
    parser.add_argument("--json_parse_mode", type=str, default="legacy",
                        choices=["legacy", "robust"],
                        help="输出JSON解析模式：legacy与官方一致；robust保留为兼容别名（会自动降级为legacy）")
    parser.add_argument("--force_json_prompt", action="store_true",
                        help="追加严格输出模板提示词（仅输出```json技能序列）")
    parser.add_argument("--ignore_format_error", action="store_true",
                        help="调试开关：解析失败时不记format_error，改为空技能序列")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="结果保存的根目录（默认: results/evals/vlabench/adhoc）")

    # Jeniya API 参数
    parser.add_argument("--jeniya_api_base", type=str, default=os.getenv("JENIYA_API_BASE", os.getenv("JENIYA_BASE_URL", "https://jeniya.top/v1")),
                        help="Jeniya OpenAI-compatible API base，默认 https://jeniya.top/v1")
    parser.add_argument("--jeniya_api_key", type=str, default=os.getenv("JENIYA_API_KEY", os.getenv("OPENAI_API_KEY")),
                        help="Jeniya API Key（可用环境变量 JENIYA_API_KEY/OPENAI_API_KEY）")
    parser.add_argument("--jeniya_timeout_sec", type=float, default=90.0,
                        help="Jeniya 请求超时时间（秒）")
    parser.add_argument("--jeniya_max_retries", type=int, default=6,
                        help="Jeniya 请求最大重试次数")
    parser.add_argument("--jeniya_retry_base_sec", type=float, default=1.2,
                        help="Jeniya 重试指数退避基础秒数")
    parser.add_argument("--jeniya_max_tokens", type=int, default=512,
                        help="Jeniya ChatCompletions max_tokens")
    parser.add_argument("--jeniya_reasoning_effort", type=str, default="minimal",
                        help="Jeniya reasoning_effort（建议 gpt-5 系列使用 minimal）")
    parser.add_argument("--jeniya_response_format", type=str, default="json_object",
                        choices=["none", "json_object"],
                        help="Jeniya response_format 设置")
    parser.add_argument("--jeniya_disable_proxy", action="store_true", default=True,
                        help="禁用代理环境变量并直连 Jeniya（默认开启）")
    parser.add_argument("--jeniya_allow_proxy", action="store_false", dest="jeniya_disable_proxy",
                        help="允许继承代理环境变量（不推荐）")

    # API 分组预算模式
    parser.add_argument("--api_profile", type=str, default="none",
                        choices=["none", "small", "high", "mixed"],
                        help="API分组模式：small/high/mixed 或 none（默认）")
    parser.add_argument("--api_models", type=str, default="",
                        help="显式模型列表，逗号分隔；设置后优先于 api_profile")
    parser.add_argument("--small_max_tasks", type=int, default=30,
                        help="小体量模型每维最多任务数")
    parser.add_argument("--small_num_episodes", type=int, default=30,
                        help="小体量模型每任务样本数")
    parser.add_argument("--high_max_tasks", type=int, default=10,
                        help="高性能模型每维最多任务数")
    parser.add_argument("--high_num_episodes", type=int, default=10,
                        help="高性能模型每任务样本数")
    
    args = parser.parse_args()
    if args.json_parse_mode == "robust":
        print(f"{Fore.YELLOW}[Warn] robust 解析已禁用，为对齐官方将自动使用 legacy 解析{Style.RESET_ALL}")
        args.json_parse_mode = "legacy"
    args.dimension = normalize_dimension_name(args.dimension)

    # 将相对路径解析为基于仓库根的绝对路径，保证从任意 cwd 调用脚本都能正确找到资源
    def _abs(p: str) -> str:
        if p is None:
            return p
        if os.path.isabs(p):
            return p
        return str((REPO_ROOT / p).resolve())

    def _looks_like_api_model(name: str) -> bool:
        if not isinstance(name, str):
            return False
        low = name.lower().strip()
        return low.startswith("gpt-") or low.startswith("gemini-")

    if args.adapter_type == "jeniya" or args.api_profile != "none" or _looks_like_api_model(args.model_path):
        args.model_path = args.model_path.strip()
    else:
        args.model_path = _abs(args.model_path)
    args.data_path = _abs(args.data_path)
    args.baseline_model = _abs(args.baseline_model)
    args.checkpoints_dir = _abs(args.checkpoints_dir)
    
    # 导入torch (放在参数解析后面避免import问题)
    import torch
    
    # 根据模式选择评估方式
    if args.api_profile != "none" or args.api_models.strip():
        return run_api_profile(args)
    if args.batch_mode:
        return batch_evaluate(args)
    else:
        return single_model_evaluate(args)


if __name__ == "__main__":
    main()

# Copyright (c) 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import gc
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import as_completed

import lm_eval
import pandas as pd
import torch
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager
from transformers import AutoModelForCausalLM
from transformers import AutoTokenizer

import nncf
from nncf.parameters import CompressWeightsMode
from nncf.quantization.algorithms.weight_compression.weight_lowering import WeightCompressionConfig

# model ID, output directory raw
models = [("Qwen/Qwen3-4B", "qwen"), ("meta-llama/Llama-3.2-3B", "llama")]
devices = [f"cuda:{i}" for i in range(3)]

_worker_device = None
_worker_task_manager = None


def _init_worker(device_queue):
    global _worker_device, _worker_task_manager
    _worker_device = device_queue.get()
    if _worker_device.startswith("cuda:"):
        torch.cuda.set_device(_worker_device)
    _worker_task_manager = TaskManager()
    # apparently the values for _worker_device and _worker_task_manager persist for each of the processes
    # the ProcessPoolExecutor creates


def load_model(model_id, output_dir, work_device):
    try:
        hf_model = AutoModelForCausalLM.from_pretrained(
            output_dir,
            use_cache=True,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        ).to(work_device)
        tokenizer = AutoTokenizer.from_pretrained(
            output_dir,
            trust_remote_code=True,
            local_files_only=True,
        )
        return hf_model, tokenizer
    except OSError:
        hf_model = AutoModelForCausalLM.from_pretrained(
            model_id, use_cache=True, trust_remote_code=True, torch_dtype=torch.bfloat16
        ).to(work_device)
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

        hf_model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)

        return hf_model, tokenizer


def compress_model(model, mode, group_size, dataset=None):
    if dataset is None:
        dummy_input = {"input_ids": torch.ones((1, 8), dtype=torch.long, device=model.device)}
        dataset = nncf.Dataset([dummy_input])

    model = nncf.compress_weights(
        model,
        mode=mode,
        ratio=1.0,
        group_size=group_size,
        dataset=dataset,
    )
    return model


def eval_wikitext(model, tokenizer, task_manager):
    lm_eval_model = HFLM(pretrained=model, tokenizer=tokenizer)

    results = lm_eval.simple_evaluate(
        model=lm_eval_model,
        tasks=["wikitext"],
        task_manager=task_manager,
        batch_size=4,
        # limit=100,  # limit samples for quicker tests
    )
    return results["results"]["wikitext"]


def format_metrics(row_name, model_id, mode_str, group_size_str, metrics_dict):
    row = {
        "Experiment": row_name,
        "Model": model_id,
        "Mode": mode_str,
        "Group Size": group_size_str,
    }
    for k, v in metrics_dict.items():
        if k != "alias" and not k.endswith("_stderr,none"):
            clean_key = k.replace(",none", "")
            row[clean_key] = round(v, 4) if isinstance(v, float) else v
    return row


def eval_single(model_id, output_dir, device, config, task_manager=None):
    if device is None:
        device = _worker_device
    if task_manager is None:
        task_manager = _worker_task_manager or TaskManager()

    hf_model, tokenizer = load_model(model_id, output_dir, device)
    if config is not None:
        mode_val = config.mode.value if hasattr(config.mode, "value") else str(config.mode)
        group_size_str = config.group_size
        hf_model = compress_model(hf_model, config.mode, config.group_size)
    else:
        mode_val = "RAW"
        group_size_str = "-"

    row_label = f"{model_id} + {mode_val} (gs={group_size_str})"

    print(f"[{device}] === EVALUATE: {row_label} ===", flush=True)
    comp_metrics = eval_wikitext(hf_model, tokenizer, task_manager)

    row = format_metrics(
        row_name=row_label,
        model_id=model_id,
        mode_str=mode_val,
        group_size_str=group_size_str,
        metrics_dict=comp_metrics,
    )

    # release the memory
    del hf_model
    gc.collect()
    torch.cuda.empty_cache()

    return row


if __name__ == "__main__":
    configs = [
        WeightCompressionConfig(mode=CompressWeightsMode.INT4_SYM, group_size=128),
        WeightCompressionConfig(mode=CompressWeightsMode.INT4_ASYM, group_size=256),
        WeightCompressionConfig(mode=CompressWeightsMode.DC_INT4_SYM, group_size=128),
        WeightCompressionConfig(mode=CompressWeightsMode.DC_INT4_ASYM, group_size=256),
    ]

    # Pre-cache models once in the main process to avoid disk race conditions across workers
    for model_id, output_dir in models:
        model, tokenizer = load_model(model_id, output_dir, "cpu")
        del model
        gc.collect()

    model_and_config = [(a, b) for a in models for b in configs]

    ctx = mp.get_context("spawn")
    with mp.Manager() as manager:
        device_queue = manager.Queue()
        for dev in devices:
            device_queue.put(dev)

        table_rows = []
        with ProcessPoolExecutor(
            max_workers=len(devices),
            mp_context=ctx,
            initializer=_init_worker,
            initargs=(device_queue,),
        ) as executor:
            futures = [
                executor.submit(eval_single, model_id, output_dir, None, config)
                for (model_id, output_dir), config in model_and_config
            ]
            for future in as_completed(futures):
                table_rows.append(future.result())

    df = pd.DataFrame(table_rows).sort_values(by="Experiment", ignore_index=True)
    print(df.to_markdown(index=False))
    df.to_csv("eval_results.csv", index=False)

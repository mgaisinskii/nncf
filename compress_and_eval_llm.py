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
from copy import deepcopy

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

WORK_DEVICE = "cuda:0"

# model ID, output directory raw
models = [("Qwen/Qwen3-4B", "qwen"), ("meta-llama/Llama-3.2-3B", "llama")]


def load_model(model_id, output_dir):
    device = WORK_DEVICE if torch.cuda.is_available() else "cpu"
    try:
        hf_model = AutoModelForCausalLM.from_pretrained(
            output_dir,
            use_cache=True,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        ).to(device)
        tokenizer = AutoTokenizer.from_pretrained(
            output_dir,
            trust_remote_code=True,
            local_files_only=True,
        )
        return hf_model, tokenizer
    except OSError:
        hf_model = AutoModelForCausalLM.from_pretrained(
            model_id, use_cache=True, trust_remote_code=True, torch_dtype=torch.bfloat16
        ).to(device)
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


if __name__ == "__main__":
    configs = [
        WeightCompressionConfig(mode=CompressWeightsMode.INT4_SYM, group_size=128),
        WeightCompressionConfig(mode=CompressWeightsMode.INT4_ASYM, group_size=256),
        WeightCompressionConfig(mode=CompressWeightsMode.DC_INT4_SYM, group_size=128),
        WeightCompressionConfig(mode=CompressWeightsMode.DC_INT4_ASYM, group_size=256),
    ]

    task_manager = TaskManager()
    table_rows = []

    for model_id, output_dir in models:
        hf_model, tokenizer = load_model(model_id, output_dir)

        print(f"=== EVALUATE RAW: {model_id} ===")
        raw_metrics = eval_wikitext(hf_model, tokenizer, task_manager)
        table_rows.append(
            format_metrics(
                row_name=f"{model_id} (raw)",
                model_id=model_id,
                mode_str="RAW",
                group_size_str="-",
                metrics_dict=raw_metrics,
            )
        )

        # move to RAM so that deepcopy works in RAM
        hf_model.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()

        for config in configs:
            mode_val = config.mode.value if hasattr(config.mode, "value") else str(config.mode)
            row_label = f"{model_id} + {mode_val} (gs={config.group_size})"
            print(f"=== EVALUATE: {row_label} ===")

            # apparently NNCF mutates the original model
            model_copy = deepcopy(hf_model).to(WORK_DEVICE)
            compressed_model = compress_model(model_copy, config.mode, config.group_size)
            comp_metrics = eval_wikitext(compressed_model, tokenizer, task_manager)

            table_rows.append(
                format_metrics(
                    row_name=row_label,
                    model_id=model_id,
                    mode_str=mode_val,
                    group_size_str=config.group_size,
                    metrics_dict=comp_metrics,
                )
            )

            # release the memory
            del compressed_model, model_copy
            gc.collect()
            torch.cuda.empty_cache()

    df = pd.DataFrame(table_rows)
    print(df.to_markdown(index=False))
    df.to_csv("eval_results.csv", index=False)

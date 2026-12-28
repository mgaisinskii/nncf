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
import os
from functools import partial
from pathlib import Path

import datasets
import lm_eval
import torch
from lm_eval import tasks
from transformers import AutoModelForCausalLM
from transformers import AutoTokenizer

import nncf
from nncf.parameters import BackupMode

model_ids = ["meta-llama/Llama-3.2-3B"]

compression_modes = [nncf.CompressWeightsMode.INT4_SYM]


def generate(model, tokenizer, max_new_tokens=16):
    questions = [
        "What is the capital of France?",
        "What is the highest peak in the Alps?",
        "What is the largest city in Canada?",
        "What is the most visited city in Japan?",
    ]

    messages = [
        {
            "role": "system",
            "content": "You are a chatbot who always responds as short as possible.",
        },
        {"role": "user", "content": "What is the capital of Spain?"},
        {"role": "assistant", "content": "Madrid."},
    ]
    answers_by_questions = {}
    model.request = None

    for question in questions:
        messages.append({"role": "user", "content": question})
        input_ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
        ).to(device=model.device)
        input_len = len(input_ids[0])

        output = model.generate(**input_ids, max_new_tokens=max_new_tokens, do_sample=False)[0]
        answer = tokenizer.decode(output[input_len:], skip_special_tokens=True)
        answers_by_questions[question] = answer
        messages.append({"role": "assistant", "content": answer})

    print(f"Optimized model outputs:\n{answers_by_questions}\n")


def get_dataset(model, tokenizer, use_gsm8k=True):
    def transform_func(item, tokenizer, model, max_tokens=128):
        text = item["text"]
        tokens = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_tokens).to(device=model.device)
        return tokens.data

    if use_gsm8k:
        dataset = datasets.load_dataset("openai/gsm8k", "main", split="train")
        tmp = [{"text": x["question"] + " " + x["answer"]} for x in dataset]
        dataset = datasets.Dataset.from_dict({"text": [x["text"] for x in tmp]})
    else:
        dataset = datasets.load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        dataset = dataset.filter(lambda example: len(example["text"]) > 128)
    quantization_dataset = nncf.Dataset(dataset, partial(transform_func, model=model, tokenizer=tokenizer))
    return quantization_dataset


def compress(model_id, tokenizer_id, output_dir, group_size, mode):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    hf_model = AutoModelForCausalLM.from_pretrained(
        model_id, use_cache=True, trust_remote_code=True, torch_dtype=torch.bfloat16
    ).to(device)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)

    generate(hf_model, tokenizer)
    quantization_dataset = get_dataset(hf_model, tokenizer)

    if not os.path.exists(output_dir):
        hf_model = nncf.compress_weights(
            hf_model,
            mode=mode,
            ratio=1,
            group_size=group_size,
            backup_mode=BackupMode.NONE,
            dataset=quantization_dataset,
        )

        hf_model = nncf.strip(
            hf_model,
            do_copy=False,
            strip_format=nncf.StripFormat.IN_PLACE,
            example_input=tokenizer("Hello world", return_tensors="pt").to(device).data,
        )

        hf_model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)

    hf_model = AutoModelForCausalLM.from_pretrained(
        output_dir, use_cache=True, trust_remote_code=True, torch_dtype=torch.bfloat16
    ).to(device)
    generate(hf_model, tokenizer)

    task_manager = tasks.TaskManager()
    from lm_eval.models.huggingface import HFLM

    lm_eval_model = HFLM(pretrained=hf_model, tokenizer=tokenizer)

    results = lm_eval.simple_evaluate(  # call simple_evaluate
        model=lm_eval_model,
        tasks=["lambada_openai"],
        num_fewshot=5,
        task_manager=task_manager,
        limit=100,  # limit to 10 samples for quicker tests
    )
    print("Pre-test: ", results["results"]["lambada_openai"])

    results = lm_eval.simple_evaluate(  # call simple_evaluate
        model=lm_eval_model,
        tasks=["gsm8k_cot_llama"],
        num_fewshot=8,
        task_manager=task_manager,
        apply_chat_template=True,
        fewshot_as_multiturn=True,
        batch_size=4,
        # limit=100,  # limit to 10 samples for quicker tests
    )
    print(results["results"]["gsm8k_cot_llama"])


def compress_model(model_id, group_size, mode):
    if isinstance(model_id, list):
        tokenizer_id = model_id[1]
        model_id = model_id[0]
    else:
        tokenizer_id = model_id
    output_dir = Path(f"pt_models/{model_id.split('/')[-1]}")

    if not output_dir.exists():
        output_dir.mkdir(parents=True, exist_ok=True)

    output_dir_int4 = output_dir / f"{mode}_gs_{group_size}"
    output_dir_int4 = str(output_dir_int4)

    compress(model_id, tokenizer_id, output_dir_int4, group_size, mode)


if __name__ == "__main__":
    for model_id in model_ids:
        for mode in compression_modes:
            compress_model(model_id, 128, mode)

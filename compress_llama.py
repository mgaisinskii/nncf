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

from optimum.intel import OVModelForCausalLM
from transformers import AutoTokenizer

import nncf


def main():
    MODEL_ID = "meta-llama/Llama-3.2-3B"
    OUTPUT_DIR = "llama"
    OUTPUT_DIR_COMPRESSED = "llama_compressed"

    if not os.path.exists(OUTPUT_DIR):
        model = OVModelForCausalLM.from_pretrained(MODEL_ID, export=True, load_in_8bit=False, compile=False)
        model.save_pretrained(OUTPUT_DIR)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        tokenizer.save_pretrained(OUTPUT_DIR)
    else:
        model = OVModelForCausalLM.from_pretrained(OUTPUT_DIR, export=False, load_in_8bit=False, compile=False)
        tokenizer = AutoTokenizer.from_pretrained(OUTPUT_DIR)

    model.model = nncf.compress_weights(
        model.model,
        mode=nncf.CompressWeightsMode.INT4_SYM,
        ratio=1.0,
    )

    model.save_pretrained(OUTPUT_DIR_COMPRESSED)
    tokenizer.save_pretrained(OUTPUT_DIR_COMPRESSED)


if __name__ == "__main__":
    main()

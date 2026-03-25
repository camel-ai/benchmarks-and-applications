# ========= Copyright 2023-2026 @ CAMEL-AI.org. All Rights Reserved. =========
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ========= Copyright 2023-2026 @ CAMEL-AI.org. All Rights Reserved. =========
import torch


def model_generate(prompt, model, tokenizer, device):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, padding=True).to(
        device
    )["input_ids"]
    with torch.no_grad():
        outputs = model.generate(
            inputs,
            max_new_tokens=200,
            min_length=inputs.shape[1] + 10,
            do_sample=True,
            temperature=0.1,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.2,
        )

    generated_texts = (
        tokenizer.decode(outputs[0][inputs.shape[1] :], skip_special_tokens=True)
        .strip()
        .split("Human:")[0]
        .split("Assistant:")[0]
        .replace("\n", "")
    )
    if generated_texts == "":
        return tokenizer.decode(outputs[0][inputs.shape[1] :], skip_special_tokens=True)

    return generated_texts

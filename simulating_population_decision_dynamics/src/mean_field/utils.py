import torch


def model_generate(prompt, model, tokenizer, device):
    inputs = tokenizer(prompt,
                       return_tensors="pt",
                       truncation=True,
                       padding=True).to(device)["input_ids"]
    with torch.no_grad():
        outputs = model.generate(
            inputs,
            max_new_tokens=200,
            min_length=inputs.shape[1] + 10,
            do_sample=True,
            temperature=0.1,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.2)

    generated_texts = tokenizer.decode(
        outputs[0][inputs.shape[1]:],
        skip_special_tokens=True).strip().split("Human:")[0].split(
            "Assistant:")[0].replace("\n", "")
    if generated_texts == "":
        return tokenizer.decode(outputs[0][inputs.shape[1]:],
                                skip_special_tokens=True)

    return generated_texts

from diffusers.pipelines.hunyuan_video.pipeline_hunyuan_video import DEFAULT_PROMPT_TEMPLATE


def get_prompt_length(pipe, prompt, prompt_template=DEFAULT_PROMPT_TEMPLATE, max_sequence_length=256, device="cuda"):
    """
    Compute the prompt length for the prompt. In HunyuanVideo, we have prompt_length + unprompt_length = context_length, where context_length is a fixed value.
    We need to compute the prompt_length for the prompt in advance if using HVA to pre-compile the attention mask.
    """

    prompt = [prompt] if isinstance(prompt, str) else prompt

    prompt = [prompt_template["template"].format(p) for p in prompt]

    crop_start = prompt_template.get("crop_start", None)
    if crop_start is None:
        prompt_template_input = pipe.tokenizer(
            prompt_template["template"],
            padding="max_length",
            return_tensors="pt",
            return_length=False,
            return_overflowing_tokens=False,
            return_attention_mask=False,
        )
        crop_start = prompt_template_input["input_ids"].shape[-1]
        # Remove <|eot_id|> token and placeholder {}
        crop_start -= 2

    max_sequence_length += crop_start
    text_inputs = pipe.tokenizer(
        prompt,
        max_length=max_sequence_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
        return_length=False,
        return_overflowing_tokens=False,
        return_attention_mask=True,
    )
    prompt_attention_mask = text_inputs.attention_mask.to(device=device)

    if crop_start is not None and crop_start > 0:
        prompt_attention_mask = prompt_attention_mask[:, crop_start:]

    return prompt_attention_mask.sum()

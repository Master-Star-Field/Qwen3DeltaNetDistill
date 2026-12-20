"""Share the evaluated RULER serialization between preparation and inference."""


def ruler_prompt(tokenizer, row):
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": row["input"]}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    text += row["answer_prefix"].lstrip()

    return tokenizer(text, add_special_tokens=False).input_ids

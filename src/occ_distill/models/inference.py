import json
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from transformers import AutoTokenizer

from occ_distill.models.blocks import (
    State,
    load_teacher,
    narrow_block,
    block_forward,
    masks_and_rope,
)
from occ_distill.runtime.events import ROOT
from occ_distill.models.full_width import FullWidthDecoder, selected_variant


def load_variant(checkpoint, group_id):
    model, config = load_teacher(ROOT)
    folder = Path(checkpoint)
    choices = json.loads((folder / "channel-selection.json").read_text())
    saved = torch.load(folder / "training.pt", map_location="cpu", mmap=True, weights_only=True)

    variant = selected_variant(choices)
    if variant is not None:
        idx = 4 * group_id
        block = FullWidthDecoder(model.layers[idx], variant)
        prefix = f"{group_id}.0."
        block.load_state_dict(
            {
                key[len(prefix) :]: value
                for key, value in saved["groups"].items()
                if key.startswith(prefix)
            }
        )
        model.layers[idx] = block.eval().requires_grad_(False)
        model.layers = torch.nn.ModuleList([*model.layers[: idx + 1], *model.layers[idx + 3 :]])
        return model

    for within in range(3):
        idx = 4 * group_id + within
        item = choices[str(idx)]
        block = narrow_block(
            model.layers[idx],
            config,
            torch.tensor(item["q_indices"]),
            torch.tensor(item["value_indices"]),
            torch.tensor(item["ffn_indices"]),
            idx,
        )
        prefix = f"{group_id}.{within}."
        block.load_state_dict(
            {
                key[len(prefix) :]: value
                for key, value in saved["groups"].items()
                if key.startswith(prefix)
            }
        )
        block.eval().requires_grad_(False)
        model.layers[idx] = block

    return model


def full_network_groups(teacher, checkpoint):
    folder = Path(checkpoint)
    choices = json.loads((folder / "channel-selection.json").read_text())
    variant = selected_variant(choices)
    if variant is None:
        raise ValueError("Full-network recovery requires full-width replacement blocks")
    saved = torch.load(folder / "training.pt", map_location="cpu", mmap=True, weights_only=True)
    groups = torch.nn.ModuleList(
        torch.nn.ModuleList([FullWidthDecoder(teacher.layers[4 * group], variant)])
        for group in range(8)
    )
    groups.load_state_dict(saved["groups"], strict=True)
    return groups, variant


def load_full_network(root, checkpoint):
    model, _ = load_teacher(root)
    groups, _ = full_network_groups(model, checkpoint)
    model.layers = torch.nn.ModuleList(
        layer for g, group in enumerate(groups) for layer in (group[0], model.layers[4 * g + 3])
    )
    return model


@torch.no_grad()
def forward_tokens(model, ids, state, offset):
    lengths = torch.full(
        (ids.shape[0],), offset + ids.shape[1], device=ids.device, dtype=torch.long
    )

    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden, valid, attention, rope = masks_and_rope(model, ids, lengths, offset)

        for block in model.layers:
            hidden = block_forward(block, hidden, state, valid, attention, rope)

        logits = F.linear(model.norm(hidden[:, -1]), model.embed_tokens.weight)

    state.detach()

    return logits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--group", type=int, choices=range(8), required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()
    model = load_variant(args.checkpoint, args.group)
    tokenizer = AutoTokenizer.from_pretrained((ROOT / "runs/model-path.txt").read_text().strip())
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        add_generation_prompt=True,
        enable_thinking=False,
        return_tensors="pt",
        return_dict=True,
    )["input_ids"]
    ids = ids.to("cuda")
    state = State()

    for offset in range(0, ids.shape[1], 2048):
        logits = forward_tokens(model, ids[:, offset : offset + 2048], state, offset)

    position = ids.shape[1]
    generated = []

    for _ in range(args.max_new_tokens):
        token = int(logits.argmax(-1))
        generated.append(token)

        if token == tokenizer.eos_token_id:
            break

        logits = forward_tokens(model, torch.tensor([[token]], device="cuda"), state, position)
        position += 1

    print(tokenizer.decode(generated, skip_special_tokens=True))


if __name__ == "__main__":
    main()

import json

from occ_distill.models.blocks import State
from occ_distill.runtime.events import ROOT
from occ_distill.models.inference import forward_tokens
from occ_distill.evaluation.engine import Engine

import torch

from transformers import AutoTokenizer


def test_eval_engine():
    torch.manual_seed(2926)
    engine = Engine(ROOT)
    tokenizer = AutoTokenizer.from_pretrained((ROOT / "runs/model-path.txt").read_text().strip())
    text = "Remember the blue key. The answer is seven. " * 20
    ids = tokenizer(text, add_special_tokens=False).input_ids[:128]
    from occ_distill.models.blocks import load_teacher

    reference = load_teacher(ROOT)[0]
    state = State()
    expected = forward_tokens(reference, torch.tensor([ids], device="cuda"), state, 0)
    actual = engine.prefill([ids], 64, tokenizer.pad_token_id)
    prefill_error = (
        ((expected - actual).float().square().mean() / expected.float().square().mean())
        .sqrt()
        .item()
    )
    assert prefill_error < 0.02, prefill_error
    token = expected.argmax(-1)[:, None]
    expected = forward_tokens(reference, token, state, len(ids))
    actual = engine.step(token, graph=False)
    decode_error = (
        ((expected - actual).float().square().mean() / expected.float().square().mean())
        .sqrt()
        .item()
    )
    assert decode_error < 0.025, decode_error
    engine.prefill([ids], 64, tokenizer.pad_token_id)
    engine.capture()
    graphed = engine.step(token).clone()
    graph_error = (graphed - actual).float().abs().max().item()
    assert graph_error < 0.01, graph_error

    engine.prefill([ids, ids[-30:]], 64, tokenizer.pad_token_id)
    batched = engine.forward(torch.tensor([[17], [17]], device="cuda"), 0, decode=True)[1].clone()
    engine.prefill([ids[-30:]], 64, tokenizer.pad_token_id)
    single = engine.forward(torch.tensor([[17]], device="cuda"), 0, decode=True)[0]
    padding_error = (
        ((batched - single).float().square().mean() / single.float().square().mean()).sqrt().item()
    )
    assert padding_error < 0.025, padding_error
    results = dict(
        prefill_relative_rmse=prefill_error,
        decode_relative_rmse=decode_error,
        graph_max_error=graph_error,
        left_padding_relative_rmse=padding_error,
    )
    output = ROOT / "runs/evaluation"
    output.mkdir(parents=True, exist_ok=True)
    (output / "engine-checks.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    test_eval_engine()

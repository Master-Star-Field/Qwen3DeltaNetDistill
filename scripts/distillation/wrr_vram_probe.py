import gc
import json

import torch

from occ_distill.evaluation.engine import Engine
from occ_distill.models.full_width import FullWidthDecoder
from occ_distill.runtime.paths import ROOT


def report(model, mode, batch, length, phase, **extra):
    torch.cuda.synchronize()
    print(
        json.dumps(
            dict(
                model=model,
                mode=mode,
                batch=batch,
                length=length,
                phase=phase,
                allocated=torch.cuda.memory_allocated(),
                peak=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.memory_reserved(),
                **extra,
            )
        ),
        flush=True,
    )
    torch.cuda.reset_peak_memory_stats()


def main():
    checkpoint = ROOT / "checkpoints/global"
    records = [json.loads(line) for line in (ROOT / "data/test.jsonl").read_text().splitlines()]
    pool = [token for row in records for token in row["ids"]]
    original = FullWidthDecoder.wrr_decode
    for model, mode in (("OCC", "native"), ("Full", "original"), ("Full", "q_only")):
        FullWidthDecoder.wrr_decode = (
            FullWidthDecoder.multiple_actions if mode == "original" else original
        )
        with torch.inference_mode():
            torch.cuda.reset_peak_memory_stats()
            engine = Engine(ROOT, group=None if model == "OCC" else model, checkpoint=checkpoint)
            gc.collect()
            parameters = list(engine.model.parameters())
            storages = {
                p.untyped_storage().data_ptr(): p.untyped_storage().nbytes() for p in parameters
            }
            report(
                model,
                mode,
                0,
                0,
                "load",
                parameter_bytes=sum(p.numel() * p.element_size() for p in parameters),
                storage_bytes=sum(storages.values()),
            )
            del parameters
            for batch, length in ((1, 512), (1, 4096), (8, 4096)):
                prompts = [pool[i * 1000 : i * 1000 + length] for i in range(batch)]
                logits = engine.prefill(prompts, 256, 0)
                report(model, mode, batch, length, "prefill")
                engine.capture()
                report(model, mode, batch, length, "capture")
                token = logits.argmax(-1)[:, None]
                for _ in range(8):
                    token = engine.step(token).argmax(-1)[:, None]
                report(model, mode, batch, length, "decode")
                engine.graph = None
                gc.collect()
                torch.cuda.empty_cache()
                report(model, mode, batch, length, "release_graph")
                del logits, token
            del engine
        gc.collect()
        torch.cuda.empty_cache()
        report(model, mode, 0, 0, "release_model")


if __name__ == "__main__":
    main()

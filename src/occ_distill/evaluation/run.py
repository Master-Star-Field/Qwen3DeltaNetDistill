import gc
import argparse

import torch

from transformers import AutoTokenizer

from occ_distill.runtime.events import ROOT
from occ_distill.evaluation.bfcl import run_bfcl, run_memory
from occ_distill.evaluation.tiny import run_tiny
from occ_distill.evaluation.ruler import run_ruler
from occ_distill.evaluation.common import OUTPUT, GenerationBroker, progress
from occ_distill.evaluation.engine import Engine
from occ_distill.evaluation.search import run_search
from occ_distill.evaluation.protocol import SUITE_RESULTS, suite_complete


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint", default=str(ROOT / "checkpoints/prediction-group-7-complete")
    )
    parser.add_argument("--models", default="OCC,0,1,2,3,4,5,6,7")
    parser.add_argument("--suites", default="tiny,ruler,bfcl,memory,search")
    args = parser.parse_args()
    if set(args.models.split(",")) - {"OCC", *map(str, range(8))}:
        parser.error("--models accepts OCC and group IDs 0 through 7.")
    torch.set_num_threads(8)
    torch.manual_seed(2926)
    from occ_distill.runtime.provenance import record_evaluation

    record_evaluation(args.checkpoint, args.models.split(","))
    tokenizer = AutoTokenizer.from_pretrained((ROOT / "runs/model-path.txt").read_text().strip())
    suites = args.suites.split(",")

    for suite in suites:
        if suite not in SUITE_RESULTS:
            parser.error(f"Unknown suite: {suite}")

    runners = {
        "tiny": run_tiny,
        "ruler": run_ruler,
        "bfcl": run_bfcl,
        "memory": run_memory,
        "search": run_search,
    }

    for suite in suites:
        progress(f"Evaluating {suite} across all requested models", suite=suite)

        for item in args.models.split(","):
            group = None if item == "OCC" else int(item)
            name = "OCC" if group is None else f"Group {group}"

            if suite_complete(OUTPUT, name, suite):
                continue

            progress(f"Loading {name} for benchmark evaluation: {suite}", suite=suite, model=name)
            engine = Engine(ROOT, group=group, checkpoint=args.checkpoint)

            if suite in ("tiny", "ruler"):
                runners[suite](engine, tokenizer, name)
            else:
                broker = GenerationBroker(engine, tokenizer, model_name=name)

                try:
                    runners[suite](broker, name)
                finally:
                    broker.close()

                del broker

            if not suite_complete(OUTPUT, name, suite):
                raise RuntimeError(f"Incomplete result artifacts for {name}/{suite}.")

            del engine
            gc.collect()
            torch.cuda.empty_cache()
            progress(f"Completed {suite} evaluation for {name}", suite=suite, model=name)

        progress(f"Completed {suite} across all requested models", suite=suite)

    progress("Completed the requested automated benchmark suite", complete=True)


if __name__ == "__main__":
    main()

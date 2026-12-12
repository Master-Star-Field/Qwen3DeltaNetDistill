import gc
import argparse
from importlib import import_module

import torch

from transformers import AutoTokenizer

from occ_distill.runtime.events import ROOT
from occ_distill.evaluation.common import OUTPUT, GenerationBroker, progress
from occ_distill.evaluation.engine import Engine
from occ_distill.evaluation.protocol import SUITE_RESULTS, suite_complete


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint", default=str(ROOT / "checkpoints/prediction-group-7-complete")
    )
    parser.add_argument("--models", default="OCC,0,1,2,3,4,5,6,7")
    parser.add_argument("--drop-group", action="store_true", help="Delete the selected group.")
    parser.add_argument("--suites", default="tiny,ruler,bfcl,memory,search")
    parser.add_argument("--wrr-extra-reads", type=int, choices=(1, 2))
    parser.add_argument("--wrr-prefill-chunk", type=int, choices=(64, 128, 256))
    args = parser.parse_args()
    if set(args.models.split(",")) - {"OCC", "Full", *map(str, range(8))}:
        parser.error("--models accepts OCC, Full and group IDs 0 through 7.")
    if args.drop_group and (args.wrr_extra_reads is not None or args.wrr_prefill_chunk is not None):
        parser.error("WRR inference options require a replacement model.")
    if args.drop_group and "Full" in args.models.split(","):
        parser.error("Full and --drop-group are incompatible.")
    torch.set_num_threads(8)
    torch.manual_seed(2926)
    from occ_distill.runtime.provenance import record_evaluation

    record_evaluation(
        args.checkpoint,
        args.models.split(","),
        remove_group=args.drop_group,
        wrr_extra_reads=args.wrr_extra_reads,
        wrr_prefill_chunk=args.wrr_prefill_chunk,
    )
    tokenizer = AutoTokenizer.from_pretrained((ROOT / "runs/model-path.txt").read_text().strip())
    suites = args.suites.split(",")

    for suite in suites:
        if suite not in SUITE_RESULTS:
            parser.error(f"Unknown suite: {suite}")

    runners = {
        "tiny": ("tiny", "run_tiny"),
        "ruler": ("ruler", "run_ruler"),
        "bfcl": ("bfcl", "run_bfcl"),
        "memory": ("bfcl", "run_memory"),
        "search": ("search", "run_search"),
    }

    for suite in suites:
        module, function = runners[suite]
        run_suite = getattr(import_module(f"occ_distill.evaluation.{module}"), function)
        progress(f"Evaluating {suite} across all requested models", suite=suite)

        for item in args.models.split(","):
            group = None if item == "OCC" else item if item == "Full" else int(item)
            name = item if item in {"OCC", "Full"} else f"Group {group}"

            if group is not None and args.drop_group:
                name = f"Drop Group {group}"
            if suite_complete(OUTPUT, name, suite):
                continue

            progress(f"Loading {name} for benchmark evaluation: {suite}", suite=suite, model=name)
            engine = Engine(
                ROOT,
                group=group,
                checkpoint=args.checkpoint,
                remove_group=args.drop_group,
                wrr_extra_reads=args.wrr_extra_reads,
                wrr_prefill_chunk=args.wrr_prefill_chunk,
            )

            if suite in ("tiny", "ruler"):
                run_suite(engine, tokenizer, name)
            else:
                broker = GenerationBroker(engine, tokenizer, model_name=name)

                try:
                    run_suite(broker, name)
                finally:
                    broker.close()

                del broker

            if not suite_complete(OUTPUT, name, suite):
                raise RuntimeError(f"Incomplete result artifacts for {name}/{suite}.")

            engine.close()
            del engine
            gc.collect()
            torch.cuda.empty_cache()
            progress(f"Completed {suite} evaluation for {name}", suite=suite, model=name)

        progress(f"Completed {suite} across all requested models", suite=suite)

    progress("Completed the requested automated benchmark suite", complete=True)


if __name__ == "__main__":
    main()

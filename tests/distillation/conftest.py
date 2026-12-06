"""GPU checks are explicit because they load the full pinned teacher."""

import os

collect_ignore = [] if os.environ.get("OCC_DISTILL_GPU_TESTS") == "1" else ["gpu"]

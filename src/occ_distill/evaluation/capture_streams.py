"""A bounded CUDA stream per host thread and device for serial graph captures."""

import threading

import torch

_local = threading.local()


def capture_stream():
    # Keep no model, graph, storage, or tensor references. The handle can outlive
    # a batch. Calling code synchronizes the caller and side streams for warmup.
    device = torch.cuda.current_device()
    if not hasattr(_local, "streams"):
        _local.streams = {}
    if device not in _local.streams:
        _local.streams[device] = torch.cuda.Stream(device=device)
    return _local.streams[device]

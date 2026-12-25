"""CPU and NVIDIA execution providers for IconLens ONNX models."""

import ctypes
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.capi import onnxruntime_pybind11_state as state

ORT_ERRORS = (state.Fail, state.RuntimeException, state.EPFail, state.EngineError)
CUDA = "CUDAExecutionProvider"
CPU = "CPUExecutionProvider"


def available_devices():
    if CUDA not in ort.get_available_providers():
        return 0
    try:
        driver = (
            ctypes.WinDLL("nvcuda.dll")
            if os.name == "nt"
            else ctypes.CDLL("libcuda.so.1")
        )
        count = ctypes.c_int()
        if driver.cuInit(0) == 0 and driver.cuDeviceGetCount(ctypes.byref(count)) == 0:
            return count.value
    except (AttributeError, OSError):
        pass
    return 0


def session(path, threads, device):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    providers = [CPU]
    if device != "cpu":
        providers.insert(
            0,
            (
                CUDA,
                {
                    "device_id": device.split(":")[1],
                    "use_tf32": "0",
                    "cudnn_conv_algo_search": "HEURISTIC",
                    "arena_extend_strategy": "kSameAsRequested",
                },
            ),
        )
    net = ort.InferenceSession(str(path), options, providers=providers)
    if device != "cpu":
        if net.get_providers()[0] != CUDA:
            raise RuntimeError("CUDA provider unavailable. Check CUDA 12 and cuDNN 9.")
        net.disable_fallback()
    return net


class CudaSearch:
    """Keep the reference matrix on the selected device between predictions."""

    def __init__(self, refs, device, shortlist=False):
        op = "shortlist.onnx" if shortlist else "similarity.onnx"
        self.net = session(Path(__file__).with_name(op), 1, device)
        self.refs = ort.OrtValue.ortvalue_from_numpy(
            np.ascontiguousarray(refs), "cuda", int(device.split(":")[1])
        )

    def scores(self, queries, indices=None):
        binding = self.net.io_binding()
        binding.bind_ortvalue_input("refs", self.refs)
        binding.bind_cpu_input(
            "queries", np.ascontiguousarray(queries, dtype=np.float32)
        )
        if indices is not None:
            binding.bind_cpu_input(
                "indices", np.ascontiguousarray(indices, dtype=np.int64)
            )
        binding.bind_output("scores", "cpu")
        self.net.run_with_iobinding(binding)
        return binding.copy_outputs_to_cpu()[0]

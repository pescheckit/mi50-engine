"""ltx_text_projection_threads: LTX-2.5's text-embedding projection (DualLinearProjection, 188160 -> 3840 video + 2048 audio) runs on the CPU in
stock ComfyUI (the Gemma output stays on the intermediate device; it is moved to the card only on bf16-capable cards). This torch
build has no MKL/OpenBLAS (USE_EIGEN_FOR_BLAS), so that fp32 GEMM runs on ONE core: ~50 s per 80-token prompt. Here the same CPU GEMM
is split by output columns over all cores; every output element is still one Eigen dot product over the same K, so the result is
bit-identical (torch.equal) to stock. Only F.linear calls made inside DualLinearProjection.forward on CPU tensors are touched.
LTX_TE_THREADS=0 disables."""
import logging, math, os, threading
from concurrent.futures import ThreadPoolExecutor
import torch
NODE_CLASS_MAPPINGS = {}
if os.environ.get("LTX_TE_THREADS", "1") == "1":
    import comfy.text_encoders.lt as lt
    F = torch.nn.functional
    _linear = F.linear
    _state = threading.local()
    _pool = ThreadPoolExecutor(max(1, torch.get_num_threads()))

    def linear(input, weight, bias=None):
        if getattr(_state, "on", False) and input.device.type == "cpu" and weight.device.type == "cpu" and weight.shape[0] >= 64:
            n = weight.shape[0]; cs = math.ceil(n / max(1, torch.get_num_threads()))
            parts = list(_pool.map(lambda i: _linear(input, weight[i:i + cs], None if bias is None else bias[i:i + cs]), range(0, n, cs)))
            return torch.cat(parts, dim=-1)
        return _linear(input, weight, bias)
    F.linear = linear

    orig = lt.DualLinearProjection.forward

    def forward(self, x, *a, **kw):
        _state.on = True
        try:
            return orig(self, x, *a, **kw)
        finally:
            _state.on = False
    lt.DualLinearProjection.forward = forward
    logging.info("ltx_text_projection_threads: LTX text projection split over %d CPU threads", torch.get_num_threads())

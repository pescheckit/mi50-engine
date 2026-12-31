"""ltx_split2: LTX-2.5 (LTXAV) transformer blocks computed on two or more cards at once, split by video frames, output identical.

On one MI50 a stage-2 step of the small clip is 69 % GEMM and 25 % attention with no gaps, so the only exact speed-up
left is a second card, and the LTX workflows already have one (cuda:1 holds Gemma and the VAEs and idles during
sampling). Here every model call runs its transformer blocks in two threads: the calling thread on the model's card
with the first half of the video frames, a helper thread on LTX_SPLIT_DEVICE with the second half. Each card computes
the audio stream in full. Everything in a block is per token except attention, so the only exchange is at the video
self-attention and at the video->audio cross-attention, where each card sends its half of K and V (after norm and
RoPE) to the other through pinned host memory, and both attend over the full sequence in the original token order.

Exactness: GPU-Tuning's fp16 GEMM, rocBLAS's small GEMMs and GPU-Tuning's attention give torch.equal rows when the
rows (queries) are split (checked for all LTX shapes at both stages), the other ops are per token, so each token gets
the same arithmetic as on one card.

The helper card streams the block weights itself (two blocks ahead) from host memory: DisTorch's pinned CPU blocks as
they are, and a pinned host copy, made once, of the blocks DisTorch keeps on the first card. It needs ~3 GB on its
card, so Gemma can stay there. Only for fp16 LTX files (all weights fp16, no LoRA patches); otherwise, or with masks
or STG, the stock single-card path runs. LTX_SPLIT_DEVICE unset (default) disables; a list (cuda:2,cuda:0,cuda:3) gives
every listed card a part of the frames, and the text above holds with n parts instead of halves.
"""
import copy
import hashlib
import inspect
import logging
import os
import queue
import textwrap
import threading
import time
import weakref

import torch

import comfy.ldm.lightricks.av_model as avm
import comfy.ldm.lightricks.model as ltxm
import comfy.model_management

try:
    from comfy import mi50_fast_load   # imported at the start, so its pinned pool is filled before the first job
except ImportError:
    mi50_fast_load = None

NODE_CLASS_MAPPINGS = {}
DEV = os.environ.get("LTX_SPLIT_DEVICE", "")
PREFETCH = int(os.environ.get("LTX_SPLIT_PREFETCH", "2"))
# GB of block weights each helper card keeps between steps and videos, in the order of LTX_SPLIT_DEVICE (default 0: all
# streamed). They go when the model is dropped, or when ComfyUI needs the card's memory (see _free_kept).
KEEP = os.environ.get("LTX_SPLIT_KEEP_GB", "")
# Card memory a helper needs for a step besides the weights it keeps: three blocks, the activations and a margin.
WORK_BYTES = int(float(os.environ.get("LTX_SPLIT_WORK_GB", "5")) * 2 ** 30)


def _layout():
    """(helper cards, GB kept on each). A file /tmp/ltx_split.layout ("cuda:2,cuda:0;18,8") overrides both (A/B tests)."""
    dev, keep = DEV, KEEP
    if os.path.exists("/tmp/ltx_split.layout"):
        dev, _, keep = open("/tmp/ltx_split.layout").read().strip().partition(";")
    devs = [d.strip() for d in dev.split(",") if d.strip()]
    keep = [float(x) for x in keep.split(",") if x.strip()]
    return devs, (keep + [0.0] * len(devs))[:len(devs)]


_SHA_CA = "86d8c58804924d652a82c2d59cf6029445e64f4db45596a5a58d77d78a0be515"
_SHA_PTB = "932b49f0c65e6241b6a22efd754229d6558f4213d25c6455c0d4a5ca585025c4"
_tls = threading.local()
_stats = {"calls": 0}


def _sha(fn):
    return hashlib.sha256(textwrap.dedent(inspect.getsource(fn)).strip().encode()).hexdigest()


class _Abort(Exception):
    pass


class _Exchange:
    """The ranks swap their parts of a tensor along dim 1, in call order, through pinned host memory."""

    def __init__(self, n):
        self.size = n
        self.q = {(a, b): queue.Queue() for a in range(n) for b in range(n) if a != b}   # (from, to)
        self.abort = threading.Event()
        self.n = [0] * n
        self.wait = [0.0] * n

    def _get(self, src, rank):
        while True:
            try:
                return self.q[(src, rank)].get(timeout=0.5)
            except queue.Empty:
                if self.abort.is_set():
                    raise _Abort()

    def gather(self, rank, t):
        idx = self.n[rank]
        self.n[rank] += 1
        host = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
        host.copy_(t, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        for peer in range(self.size):
            if peer != rank:
                self.q[(rank, peer)].put((idx, host, ev))
        parts = [None] * self.size
        parts[rank] = t
        for src in range(self.size):
            if src == rank:
                continue
            tw = time.perf_counter()
            j, other, oev = self._get(src, rank)
            if j != idx:
                raise RuntimeError(f"ltx_split2: exchange {idx} got {j}")
            oev.synchronize()   # CPU wait: the peer's pinned buffer must not be reused while it is still read
            self.wait[rank] += time.perf_counter() - tw
            parts[src] = other.to(t.device, non_blocking=True)
        return torch.cat(parts, dim=1)


def _ca_forward(self, x, context=None, mask=None, pe=None, k_pe=None, transformer_options={}):
    """CrossAttention.forward of ComfyUI v0.49.0 with the K/V exchange after norm and RoPE."""
    ex = getattr(_tls, "ex", None)
    if ex is None or not getattr(self, "_v4_split", False):
        return _orig_ca_forward(self, x, context, mask, pe, k_pe, transformer_options)
    rank = _tls.rank
    self_attn = context is None
    q = self.to_q(x)
    context = x if context is None else context
    k = self.to_k(context)
    v = self.to_v(context)
    if self_attn and transformer_options.get("stg_skip_self_attn", False):
        raise RuntimeError("ltx_split2: STG is not split")
    q = self.q_norm(q)
    k = self.k_norm(k)
    if pe is not None:
        if k_pe is None and q.shape == k.shape:
            q, k = ltxm.apply_rotary_emb_qk(q, k, pe)
        else:
            q = ltxm.apply_rotary_emb(q, pe)
            k = ltxm.apply_rotary_emb(k, pe if k_pe is None else k_pe)
    k = ex.gather(rank, k)
    v = ex.gather(rank, v)
    if isinstance(mask, ltxm.GuideAttentionMask):
        raise RuntimeError("ltx_split2: guide masks are not split")
    q, k, v = ltxm.AttentionTensorContainer(q), ltxm.AttentionTensorContainer(k), ltxm.AttentionTensorContainer(v)
    out = ltxm.comfy.ldm.modules.attention.optimized_attention(
        q, k, v, self.heads, mask=mask, attn_precision=self.attn_precision,
        transformer_options=transformer_options, preferred_attention=self.comfy_attention)
    if self.to_gate_logits is not None:
        gate_logits = self.to_gate_logits(x)
        b, t, _ = out.shape
        out = out.view(b, t, self.heads, self.dim_head)
        gates = 2.0 * torch.sigmoid(gate_logits)
        out = out * gates.unsqueeze(-1)
        out = out.view(b, t, self.heads * self.dim_head)
    return self.to_out(out)


def _key(t):
    """Stays the same while ComfyUI only moves the weight between the card and RAM."""
    return mi50_fast_load.key(t) if mi50_fast_load is not None else (id(t), t.data_ptr())


def _shallow_tree(m):
    """A structural copy of a module tree: new module objects and parameter dicts, nothing else copied."""
    c = copy.copy(m)
    c._parameters = {k: None for k in m._parameters}
    c._buffers = {k: None for k in m._buffers}
    c._modules = {k: (_shallow_tree(v) if v is not None else None) for k, v in m._modules.items()}
    return c


class _Helper:
    """Shadow copies of the blocks on the helper card, weights streamed per block.

    It refers to the model and its modules only weakly and looks the weights up at each use: a strong reference kept
    an LTX model that ComfyUI had unloaded and dropped from its cache alive, with DisTorch's 16 GB of card-resident
    blocks on the first card, until the next LTX run replaced the helper after loading its own 16 GB, so
    LTX -> another workflow (SeedVR2) -> LTX ran out of memory on the first card."""

    def __init__(self, model, dev, rank, host, keep_gb):
        self.dev = torch.device(dev)
        self.rank = rank
        self.model_ref = weakref.ref(model)
        self.host = host        # id(param) -> (data_ptr, pinned host copy) for params resident on a card; all helpers share it
        self.shadows = []
        self.refs = []          # per block: [(shadow submodule, kind, name, weakref to the source module)]
        for blk in model.transformer_blocks:
            sh = _shallow_tree(blk)
            src = []
            for (name_m, m_orig), (_, m_sh) in zip(blk.named_modules(), sh.named_modules()):
                for kind in ("_parameters", "_buffers"):
                    for n, t in getattr(m_orig, kind).items():
                        if t is not None:
                            src.append((m_sh, kind, n, weakref.ref(m_orig)))
                if hasattr(m_sh, "comfy_cast_weights"):
                    m_sh.comfy_cast_weights = False
                if hasattr(m_sh, "weight_function"):
                    m_sh.weight_function = []
                    m_sh.bias_function = []
            self.shadows.append(sh)
            self.refs.append(src)
        self.copy_stream = None
        self.compute_stream = None
        self.keep_bytes = self.keep_now = int(keep_gb * 2 ** 30)
        self.kept = {}          # block -> (data_ptrs of its source weights, [weights on this card])
        self.kept_bytes = 0

    def source(self, i):
        """[(shadow submodule, kind, name, the model's tensor now)] of block i."""
        out = []
        for m_sh, kind, n, r in self.refs[i]:
            m = r()
            t = getattr(m, kind).get(n) if m is not None else None
            if t is None:
                raise RuntimeError("ltx_split2: the model's weights are gone")
            out.append((m_sh, kind, n, t))
        return out

    @property
    def sources(self):
        return [self.source(i) for i in range(len(self.refs))]

    def ok(self):
        model = self.model_ref()
        if model is None:
            return False
        for blk, src in zip(model.transformer_blocks, self.sources):
            for m in blk.modules():
                if getattr(m, "weight_function", None) or getattr(m, "bias_function", None):
                    return False
            for _, _, _, t in src:
                if t.dtype not in (torch.float16,) or t.device.type not in ("cpu", "cuda"):
                    return False
        return True

    def _host_copy(self, t):
        if t.device == self.dev:
            return t
        e = self.host.get(id(t))
        if e is None or e[0] != _key(t):
            if t.device.type == "cpu":
                return t
            raise RuntimeError("ltx_split2: a weight moved during a step")
        return e[1]

    def prepare(self):
        """Host copies of the card-resident weights (once per load); done on the calling thread."""
        t0 = time.perf_counter()
        todo = [t for src in self.sources for _, _, _, t in src if t.device.type != "cpu"
                and (id(t) not in self.host or self.host[id(t)][0] != _key(t))]
        if todo:
            for t, h in zip(todo, _pinned_copies(todo)):
                self.host[id(t)] = (_key(t), h)
            logging.info("ltx_split2: %.1f GB of card-resident weights copied to pinned host memory in %.1f s",
                         sum(t.nbytes for t in todo) / 2 ** 30, time.perf_counter() - t0)
            unpinned = sum(t.numel() * t.element_size() for src in self.sources for _, _, _, t in src
                           if t.device.type == "cpu" and not t.is_pinned())
            logging.info("ltx_split2: %.2f GB of CPU-resident weights are not pinned", unpinned / 2 ** 30)

    def _load(self, i):
        src = self.source(i)
        ptrs = tuple(_key(t) for _, _, _, t in src)
        kept = self.kept.get(i)
        if kept is not None:
            if kept[0] == ptrs:
                return [(m, kind, n, d) for (m, kind, n, _), d in zip(src, kept[1])], None
            self.kept_bytes -= sum(d.nbytes for d in kept[1])
            del self.kept[i]
        loaded = []
        with torch.cuda.stream(self.copy_stream):
            for m, kind, n, t in src:
                h = self._host_copy(t)
                d = h if h.device == self.dev else h.to(self.dev, non_blocking=True)
                loaded.append((m, kind, n, d))
            ev = torch.cuda.Event()
            ev.record(self.copy_stream)
        size = sum(d.nbytes for _, _, _, d in loaded)
        if self.kept_bytes + size <= self.keep_now:
            self.kept[i] = (ptrs, [d for _, _, _, d in loaded])
            self.kept_bytes += size
        return loaded, ev

    def copies(self):
        """The stream for everything that goes to this card except the swap: the weights and the step's inputs. HIP gives
        a stream one of the card's two copy engines; with the inputs on the default stream there were three streams, and
        the swap shared an engine with the weights in some clips (large step 9.7 instead of 8.9 s, see image_split2)."""
        if self.copy_stream is None:
            self.copy_stream = torch.cuda.Stream(self.dev)
            self.compute_stream = torch.cuda.Stream(self.dev)
        return torch.cuda.stream(self.copy_stream)

    def run(self, args, ex, result):
        try:
            torch.cuda.set_device(self.dev)
            _tls.ex, _tls.rank = ex, self.rank
            vx, ax, kw = args
            nb = len(self.shadows)
            pending = {}
            with torch.inference_mode(), torch.cuda.stream(self.compute_stream):
                for j in range(min(PREFETCH, nb)):
                    pending[j] = self._load(j)
                tl = 0.0
                for i in range(nb):
                    if i + PREFETCH < nb:
                        tq = time.perf_counter()
                        pending[i + PREFETCH] = self._load(i + PREFETCH)
                        tl += time.perf_counter() - tq
                    loaded, ev = pending.pop(i)
                    if ev is not None:
                        self.compute_stream.wait_event(ev)
                    for m, kind, n, d in loaded:
                        getattr(m, kind)[n] = d
                    vx, ax = self.shadows[i]((vx, ax), **kw)
                    for m, kind, n, d in loaded:
                        if d.device == self.dev and d is not None:
                            d.record_stream(self.compute_stream)
                        getattr(m, kind)[n] = None
                    del loaded
                host = torch.empty(vx.shape, dtype=vx.dtype, pin_memory=True)
                host.copy_(vx, non_blocking=True)
                ev = torch.cuda.Event()
                ev.record()
            result["vx"], result["ev"] = host, ev
            result["t1"] = time.perf_counter()
            result["tload"] = tl
        except _Abort:
            result["error"] = None
        except BaseException as e:
            result["error"] = e
            ex.abort.set()
        finally:
            _tls.ex = None


def _split_plan(vx, v_timestep, n):
    """The n + 1 token boundaries of the ranks' parts (by frames), or None when the layout does not allow a split."""
    if not isinstance(v_timestep, avm.CompressedTimestep) or vx.dim() != 3:
        return None
    t = vx.shape[1]
    f, p = v_timestep.num_frames, v_timestep.patches_per_frame
    if f * p != t:
        return None
    units, per = (t, 1) if p == 1 else (f, p)   # uncompressed: per token; any token boundary will do
    n = min(n, units)
    if n < 2:
        return None
    return [units * k // n * per for k in range(n + 1)], p


def _slice(x, lo, hi, t, p):
    """Rows lo:hi (tokens) of a per-token tensor / CompressedTimestep / tuple; other values unchanged."""
    if isinstance(x, avm.CompressedTimestep):
        if x.patches_per_frame == 1:
            if x.data.shape[1] != t:
                return x
            return avm.CompressedTimestep(x.data[:, lo:hi], None)
        if x.num_frames * x.patches_per_frame != t:
            return x
        out = avm.CompressedTimestep(x.data[:, lo // x.patches_per_frame:hi // x.patches_per_frame],
                                     x.patches_per_frame, per_frame=True)
        return out
    if isinstance(x, torch.Tensor):
        if x.dim() >= 2 and x.shape[1] == t:
            return x[:, lo:hi]
        return x
    if isinstance(x, (tuple, list)):
        return type(x)(_slice(e, lo, hi, t, p) for e in x)
    return x


def _to(x, dev):
    if isinstance(x, avm.CompressedTimestep):
        c = copy.copy(x)
        c.data = _to(x.data, dev)
        return c
    if isinstance(x, torch.Tensor):
        if x.device == dev:
            return x.clone()
        return x.to("cpu").to(dev)
    if isinstance(x, (tuple, list)):
        return type(x)(_to(e, dev) for e in x)
    if isinstance(x, dict):
        return {k: _to(v, dev) for k, v in x.items()}
    return x


_helpers = {}


def _pinned_copies(tensors):
    try:
        if mi50_fast_load is not None and mi50_fast_load.enabled():
            return mi50_fast_load.pinned_copies(tensors)
    except MemoryError as e:
        logging.warning("ltx_split2: slow host copies (%s)", e)
    out = []
    for t in tensors:
        h = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
        h.copy_(t)
        out.append(h)
    return out


class _Team:
    """The helpers of one model, one per card, with one shared set of host copies."""

    def __init__(self, model, layout, host):
        self.model_ref = weakref.ref(model)
        self.layout, self.host = layout, host
        self.helpers = [_Helper(model, d, k + 1, host, gb) for k, (d, gb) in enumerate(zip(*layout))]


def _drop_helper(key, href):
    h = href()
    if h is not None and _helpers.get(key) is h:
        _helpers.pop(key, None)


def _helpers_for(model):
    h = _helpers.get(id(model))
    layout = _layout()
    if h is None or h.model_ref() is not model or h.layout != layout:
        h = _Team(model, layout, h.host if h is not None and h.model_ref() is model else {})
        _helpers.clear()
        _helpers[id(model)] = h
        # the pinned host copies go with the model
        weakref.finalize(model, _drop_helper, id(model), weakref.ref(h))
    return h.helpers


def _make_room(helpers):
    """Room on every helper card for a step and for the weights it still wants to keep. ComfyUI doesn't know that these
    cards are used: with Qwen-Image left on one, a clip ran out of memory, and with less than that every step was
    1.5-2.5x slower because the driver kept moving card memory out."""
    mm = comfy.model_management
    for h in helpers:
        need = WORK_BYTES + h.keep_bytes - h.kept_bytes
        if mm.get_free_memory(h.dev) < need:
            # 2 GB more than needed: with exactly enough, a card with another model on it (Qwen-Image's text encoder)
            # was a little short again at every step, and each request took 0.6 s.
            _orig_free_memory(need + (2 << 30), h.dev)
        h.keep_now = h.kept_bytes + max(0, min(h.keep_bytes - h.kept_bytes, int(mm.get_free_memory(h.dev)) - WORK_BYTES))


def _ptb(self, x, context, attention_mask, timestep, pe, transformer_options={}, self_attention_mask=None, **kwargs):
    vx, ax = x[0], x[1]
    plan = None
    if (DEV and self_attention_mask is None and not transformer_options.get("stg_self_attn_blocks")
            and not transformer_options.get("patches_replace", {}).get("dit") and ax.numel() > 0
            and transformer_options.get("run_vx", True) and transformer_options.get("run_ax", True)
            and transformer_options.get("a2v_cross_attn", True) and transformer_options.get("v2a_cross_attn", True)
            and not isinstance(attention_mask, ltxm.GuideAttentionMask) and len(timestep[2]) == 4):
        plan = _split_plan(vx, timestep[0], len(_layout()[0]) + 1)
    helpers = _helpers_for(self)[:len(plan[0]) - 2] if plan else None
    if not helpers or not helpers[0].ok():
        if plan and not _stats.get("told"):
            _stats["told"] = True
            logging.warning("ltx_split2: model not eligible (not all fp16, or patched); one card")
        return _orig_ptb(self, x, context, attention_mask, timestep, pe, transformer_options, self_attention_mask, **kwargs)

    t0 = time.perf_counter()
    cuts, p = plan
    t = vx.shape[1]
    helpers[0].prepare()   # the host copies are shared
    _make_room(helpers)
    v_pe, v_cross = pe[0]

    def part(lo, hi):
        """timestep and pe of one rank's tokens"""
        return ([_slice(timestep[0], lo, hi, t, p), timestep[1],
                 [timestep[2][0], _slice(timestep[2][1], lo, hi, t, p), _slice(timestep[2][2], lo, hi, t, p), timestep[2][3]],
                 _slice(timestep[3], lo, hi, t, p), timestep[4]],
                [(_slice(v_pe, lo, hi, t, p), _slice(v_cross, lo, hi, t, p)), pe[1]])
    # rank 0: the first frames on the model's card
    x0 = [vx[:, :cuts[1]].contiguous(), ax]
    ts0, pe0 = part(0, cuts[1])
    ex = _Exchange(len(helpers) + 1)
    results, threads = [], []
    # the others: everything copied to their cards
    for helper in helpers:
        lo, hi = cuts[helper.rank], cuts[helper.rank + 1]
        dev1 = helper.dev
        ts1, pe1 = part(lo, hi)
        with helper.copies():   # the thread's arguments keep these alive until its last block is done
            ts1, pe1 = _to(ts1, dev1), _to(pe1, dev1)
            ctx1, am1 = _to(context, dev1), _to(attention_mask, dev1)
            vx1, ax1 = _to(vx[:, lo:hi].contiguous(), dev1), _to(ax, dev1)
        kw1 = dict(v_context=ctx1[0], a_context=ctx1[1], attention_mask=am1, v_timestep=ts1[0], a_timestep=ts1[1],
                   v_pe=pe1[0][0], a_pe=pe1[1][0], v_cross_pe=pe1[0][1], a_cross_pe=pe1[1][1],
                   v_cross_scale_shift_timestep=ts1[2][1], a_cross_scale_shift_timestep=ts1[2][0],
                   v_cross_gate_timestep=ts1[2][2], a_cross_gate_timestep=ts1[2][3],
                   transformer_options=dict(transformer_options), self_attention_mask=None,
                   v_prompt_timestep=ts1[3], a_prompt_timestep=ts1[4])
        results.append({})
        threads.append(threading.Thread(target=helper.run, args=((vx1, ax1, kw1), ex, results[-1]),
                                        name=f"ltx-split{helper.rank}", daemon=True))
    for th in threads:
        th.start()
    _tls.ex, _tls.rank = ex, 0
    t_start = time.perf_counter()
    try:
        out0 = _orig_ptb(self, x0, context, attention_mask, ts0, pe0, transformer_options, None, **kwargs)
        t_r0 = time.perf_counter()
    except _Abort:
        out0 = None   # a helper failed: its own error is raised below
    except BaseException:
        ex.abort.set()
        raise
    finally:
        _tls.ex = None
        for th in threads:
            th.join()
    for result in results:
        if result.get("error") is not None:
            raise result["error"]
    if out0 is None:
        raise RuntimeError("ltx_split2: a helper stopped without an error")
    for result in results:
        result["ev"].synchronize()
    vx_out = torch.cat([out0[0]] + [r["vx"].to(vx.device, non_blocking=True) for r in results], dim=1)
    _stats["calls"] += 1
    if _stats["calls"] <= 2 or _stats["calls"] % 20 == 0 or os.environ.get("LTX_SPLIT_VERBOSE"):
        logging.info("ltx_split2: %d tokens over %s and %s (cuts %s), blocks in %.2f s (setup %.2f, ranks %s, load calls %s, "
                     "exchange waits %s over %d)", t, vx.device, ", ".join(str(h.dev) for h in helpers), cuts[1:-1],
                     time.perf_counter() - t0, t_start - t0,
                     " ".join(f"{x - t_start:.2f}" for x in [t_r0] + [r["t1"] for r in results]),
                     " ".join(f"{r['tload']:.2f}" for r in results), " ".join(f"{w:.2f}" for w in ex.wait), ex.n[0])
    return [vx_out, out0[1]]


def _free_kept(memory_required, device, *args, **kwargs):
    """ComfyUI's free_memory: when a card it needs memory on is short, the weights kept there go first."""
    for team in list(_helpers.values()):
        for h in team.helpers:
            if h.kept and h.dev == device and getattr(_tls, "ex", None) is None:
                if comfy.model_management.get_free_memory(device) < memory_required:
                    logging.info("ltx_split2: %.1f GB of kept weights leave %s", h.kept_bytes / 2 ** 30, device)
                    h.kept.clear()
                    h.kept_bytes = 0
                    torch.cuda.synchronize(device)
                    torch.cuda.empty_cache()
    return _orig_free_memory(memory_required, device, *args, **kwargs)


_orig_free_memory = comfy.model_management.free_memory
_orig_ca_forward = ltxm.CrossAttention.forward
_orig_ptb = avm.LTXAVModel._process_transformer_blocks

if DEV:
    sca, sptb = _sha(_orig_ca_forward), _sha(_orig_ptb)
    if (sca, sptb) != (_SHA_CA, _SHA_PTB) and os.environ.get("LTX_SPLIT_FORCE") != "1":
        logging.warning("ltx_split2: LTX attention or block loop changed (%s %s); not enabled", sca[:12], sptb[:12])
    else:
        ltxm.CrossAttention.forward = _ca_forward
        avm.LTXAVModel._process_transformer_blocks = _ptb
        comfy.model_management.free_memory = _free_kept
        _orig_block_init = avm.BasicAVTransformerBlock.__init__

        def _mark(self, *a, **k):
            _orig_block_init(self, *a, **k)
            self.attn1._v4_split = True
            self.video_to_audio_attn._v4_split = True
        avm.BasicAVTransformerBlock.__init__ = _mark
        logging.info("ltx_split2: LTX blocks split over the model's card and %s", DEV)

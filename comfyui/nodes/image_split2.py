"""image_split2: Qwen-Image 2.1 and Z-Image sampling steps computed on two cards at once, split by rows, output identical.

A Qwen-Image 2.1 or Z-Image step on one MI50 is mostly GEMM with no gaps, so the only exact speed-up left is a second
card. Everything in a block is per token except attention, so the rows are split in two: the calling thread runs the
first half on the model's card, a helper thread runs the second half on IMAGE_SPLIT_DEVICE, and at each attention the
two swap their halves of K and V (after norm and RoPE) through a ring of pinned host buffers; the receiving stream
waits for the copy on the GPU, so no CPU thread blocks on the other card. Both then attend over the full key sequence
in the original order, so every row gets the same arithmetic as on one card (checked: max pixel diff 0).

- Qwen-Image 2.1: with the prefix K/V cache (on by default) every step after the first runs the target image tokens
  only and attends over [cached text/reference prefix K/V, image K/V]; the image rows are split and rank 0 also sends
  the cached prefix K/V of the block. The first step (which fills the cache) runs on one card. Edits work the same way.
- Z-Image (Lumina NextDiT): the main layers run one joint sequence [caption, image] without a mask, so the whole
  sequence is split by rows (the context and noise refiners stay on one card).

The helper streams the block weights (two blocks ahead) from a pinned host copy made once per weight state (a LoRA
patch, and its removal, make a new copy: 13 GB for Qwen-Image, 10 GB for Z-Image), as ltx_split2's helper does. It
needs 2-3 GB on its card while a step runs and hands that back after every step, so the model that lives there stays
loaded. Patches, hooks, tiling, batches above 1 and anything else unusual take the stock single-card path.

The helper card belongs to another ComfyUI instance. Each instance holds an flock on IMAGE_SPLIT_LOCK_DIR/card<N>.lock
for its own card while it runs a prompt; a split step takes the helper card's lock without waiting and runs on one card
when it is busy, so two people at once never share a card (the owner waits at most one model call).

Two processes on one card need GPU_ENABLE_COOP_GROUPS=0 in both instances: otherwise each keeps a cooperative (GWS)
queue on the card, KFD then oversubscribes its runlist (only one GWS queue per card fits) and both processes run ~3x
slower, even when idle (rocm-smi shows 100 % use at ~50 W).

IMAGE_SPLIT_DEVICE (the helper card as this instance sees it, e.g. cuda:1 with ROCR_VISIBLE_DEVICES=4,5) unset
disables. IMAGE_SPLIT_OWN_CARD / IMAGE_SPLIT_HELPER_CARD name the physical cards for the locks (no locking when unset).
A file /tmp/image_split.off turns the split off at runtime (A/B tests).
"""
import contextlib
import copy
import fcntl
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

import comfy.ldm.common_dit
import comfy.ldm.qwen_image21.model as qm

NODE_CLASS_MAPPINGS = {}
DEV = os.environ.get("IMAGE_SPLIT_DEVICE", "")
PREFETCH = int(os.environ.get("IMAGE_SPLIT_PREFETCH", "2"))
CUT = float(os.environ.get("IMAGE_SPLIT_CUT", "0.5"))
LOCK_DIR = os.environ.get("IMAGE_SPLIT_LOCK_DIR", "/data/cache/split-locks")
OWN_CARD = os.environ.get("IMAGE_SPLIT_OWN_CARD", "")
HELPER_CARD = os.environ.get("IMAGE_SPLIT_HELPER_CARD", "")
# the stock forwards this copies (ComfyUI v0.49.0): a different one turns the split off instead of running stale code
_SHA_FORWARD = os.environ.get("IMAGE_SPLIT_SHA", "34501230a11a")
_SHA_Z = os.environ.get("IMAGE_SPLIT_SHA_Z", "6a3085ffc0c3")
RELEASE = os.environ.get("IMAGE_SPLIT_RELEASE", "1") == "1"
_tls = threading.local()
_stats = {"calls": 0, "single": 0}


def _sha(fn):
    return hashlib.sha256(textwrap.dedent(inspect.getsource(fn)).strip().encode()).hexdigest()


class _Abort(Exception):
    pass


_RING = 4
_pool = {}   # (rank, slot, position) -> pinned host buffer, reused across calls (pinned alloc/free synchronize)


def _pinned(rank, slot, pos, t):
    h = _pool.get((rank, slot, pos))
    if h is None or h.dtype != t.dtype or h.numel() < t.numel():
        h = torch.empty(max(t.numel(), 1), dtype=t.dtype, pin_memory=True)
        _pool[(rank, slot, pos)] = h
    return h[:t.numel()].view(t.shape)


class _Exchange:
    """Two ranks swap lists of tensors, in call order, through a ring of pinned host buffers.

    The receiver's stream waits for the sender's copy-out on the GPU, so no CPU thread blocks on the other card.
    A ring slot is rewritten only after the receiver's copy-in from it has finished (its event comes back as an ack).
    """

    def __init__(self):
        self.q = (queue.Queue(), queue.Queue())
        self.abort = threading.Event()
        self.n = [0, 0]
        self.wait = [0.0, 0.0]
        self.acks = ({}, {})          # acks[r][idx]: event after the peer copied in rank r's message idx
        self.cv = threading.Condition()

    def _get(self, rank):
        while True:
            try:
                return self.q[rank].get(timeout=0.5)
            except queue.Empty:
                if self.abort.is_set():
                    raise _Abort()

    def swap(self, rank, tensors):
        idx = self.n[rank]
        self.n[rank] += 1
        slot = idx % _RING
        if idx >= _RING:
            with self.cv:
                while idx - _RING not in self.acks[rank]:
                    if not self.cv.wait(timeout=0.5) and self.abort.is_set():
                        raise _Abort()
                ack = self.acks[rank].pop(idx - _RING)
            ack.synchronize()
        hosts = []
        for pos, t in enumerate(tensors):
            h = _pinned(rank, slot, pos, t)
            h.copy_(t, non_blocking=True)
            hosts.append(h)
        ev = torch.cuda.Event()
        ev.record()
        self.q[1 - rank].put((idx, hosts, ev))
        tw = time.perf_counter()
        j, others, oev = self._get(rank)
        if j != idx:
            raise RuntimeError(f"image_split2: exchange {idx} got {j}")
        self.wait[rank] += time.perf_counter() - tw
        stream = torch.cuda.current_stream()
        stream.wait_event(oev)
        dev = tensors[0].device
        out = [torch.empty(o.shape, dtype=o.dtype, device=dev).copy_(o, non_blocking=True) for o in others]
        cev = torch.cuda.Event()
        cev.record(stream)
        with self.cv:
            self.acks[1 - rank][idx] = cev
            self.cv.notify_all()
        return out


def _split_attention(rank, ex, prefix_k, prefix_v, transformer_options):
    """prefix_cached_attention with the image K/V halves swapped between the ranks."""
    def attn(q, k, v, heads, preferred_attention=None):
        q, k, v = q.take(), k.take(), v.take()
        if rank == 0:
            k1, v1 = ex.swap(0, [k, v, prefix_k, prefix_v])
            kf, vf = torch.cat([prefix_k, k, k1], dim=1), torch.cat([prefix_v, v, v1], dim=1)
        else:
            k0, v0, pk, pv = ex.swap(1, [k, v])
            kf, vf = torch.cat([pk, k0, k], dim=1), torch.cat([pv, v0, v], dim=1)
        del k, v
        return qm.optimized_attention(qm.AttentionTensorContainer(q.flatten(2)), qm.AttentionTensorContainer(kf.flatten(2)),
                                      qm.AttentionTensorContainer(vf.flatten(2)), heads,
                                      transformer_options=transformer_options, preferred_attention=preferred_attention)
    return attn


def _shallow_tree(m):
    """A structural copy of a module tree: new module objects and parameter dicts, nothing else copied.

    Instance attributes that point back into the original tree are pointed at the copy: methods bound to an
    original module (GPU-Tuning replaces to_q/to_k/to_v.forward with methods bound to the module) and plain
    references to original modules (its _gfx906_owner). Left alone they would run the original module, with the
    weights on the first card.
    """
    mapping = {}

    def tree(m):
        c = copy.copy(m)
        mapping[id(m)] = c
        c._parameters = {k: None for k in m._parameters}
        c._buffers = {k: None for k in m._buffers}
        c._modules = {k: (tree(v) if v is not None else None) for k, v in m._modules.items()}
        return c
    root = tree(m)
    for c in mapping.values():
        for k, v in list(vars(c).items()):
            if k in ("_parameters", "_buffers", "_modules"):
                continue
            if inspect.ismethod(v) and id(v.__self__) in mapping:
                object.__setattr__(c, k, v.__func__.__get__(mapping[id(v.__self__)]))
            elif isinstance(v, torch.nn.Module) and id(v) in mapping:
                object.__setattr__(c, k, mapping[id(v)])
    return root


class _Helper:
    """Shadow copies of the blocks on the helper card, weights streamed per block from a pinned host copy.

    Only weak references to the model: a strong one keeps its weights on the card after ComfyUI unloads it (13 GB of
    Qwen-Image stayed, and the LTX clip after it ran out of memory).
    """

    def __init__(self, model, blocks, dev):
        self.dev = torch.device(dev)
        self.model_ref = weakref.ref(model)
        self.host = {}
        self.state = None
        self.shadows, self.sources = [], []
        self.blocks_ref = weakref.ref(blocks)
        for blk in blocks:
            sh = _shallow_tree(blk)
            src = []
            for (_, m_orig), (_, m_sh) in zip(blk.named_modules(), sh.named_modules()):
                for kind in ("_parameters", "_buffers"):
                    for n, t in getattr(m_orig, kind).items():
                        if t is not None:
                            src.append((m_sh, kind, n, weakref.ref(m_orig)))
            self.shadows.append(sh)
            self.sources.append(src)
        self.copy_stream = self.compute_stream = None

    def _tensors(self):
        # read from the modules every time: a LoRA patch (and its unpatch) swaps in other Parameter objects
        return [[getattr(m_orig(), kind)[n] for _, kind, n, m_orig in src] for src in self.sources]

    def ok(self, dev0):
        """Whether every block weight is a plain tensor on the model's card (no lowvram offload, no per-call patches)."""
        self.why = ""
        for blk in self.blocks_ref():
            for name, m in blk.named_modules():
                if getattr(m, "weight_function", None) or getattr(m, "bias_function", None):
                    self.why = f"{name} has a weight function"
                    return False
        for ts in self._tensors():
            for t in ts:
                if t is None or t.dtype not in (torch.float16, torch.bfloat16, torch.float32) or t.device != dev0:
                    self.why = "a weight is " + ("missing" if t is None else f"{t.dtype} on {t.device}")
                    return False
        return True

    def prepare(self):
        """Pinned host copies of the block weights, redone whenever the weights change (load, LoRA patch, unpatch)."""
        cur = self._tensors()
        patcher = getattr(self.model_ref(), "current_patcher", None)
        uuid = getattr(getattr(patcher, "model", None), "current_weight_patches_uuid", None)
        state = (uuid, tuple((id(t), t.data_ptr()) for ts in cur for t in ts))
        if state == self.state:
            return
        t0 = time.perf_counter()
        n = 0
        for i, ts in enumerate(cur):
            for j, t in enumerate(ts):
                h = self.host.get((i, j))
                if h is None or h.shape != t.shape or h.dtype != t.dtype:
                    h = self.host[(i, j)] = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
                h.copy_(t)
                n += t.numel() * t.element_size()
        self.state = state
        logging.info("image_split2: %.1f GB of block weights copied to pinned host memory in %.1f s",
                     n / 2 ** 30, time.perf_counter() - t0)

    def _load(self, i):
        loaded = []
        with torch.cuda.stream(self.copy_stream):
            for j, (m, kind, n, _) in enumerate(self.sources[i]):
                loaded.append((m, kind, n, self.host[(i, j)].to(self.dev, non_blocking=True)))
            ev = torch.cuda.Event()
            ev.record(self.copy_stream)
        return loaded, ev

    def run(self, args, ex, result):
        try:
            torch.cuda.set_device(self.dev)
            if self.copy_stream is None:
                self.copy_stream = torch.cuda.Stream(self.dev)
                self.compute_stream = torch.cuda.Stream(self.dev)
            x, call, topts = args
            nb = len(self.shadows)
            # Weight copies run on a loader thread: hipMemcpyAsync from pinned host memory blocks the calling CPU
            # thread for the whole transfer here, which would stall the kernel launches of the block in between.
            loads = queue.Queue()
            slots = threading.Semaphore(PREFETCH)
            stop = threading.Event()

            def loader():
                try:
                    torch.cuda.set_device(self.dev)
                    for i in range(nb):
                        while not slots.acquire(timeout=0.5):
                            if stop.is_set() or ex.abort.is_set():
                                return
                        loads.put(self._load(i))
                except BaseException as e:
                    loads.put(e)
            lt = threading.Thread(target=loader, name="image-split2-load", daemon=True)
            lt.start()
            try:
                with torch.inference_mode(), torch.cuda.stream(self.compute_stream):
                    for i in range(nb):
                        item = loads.get()
                        if isinstance(item, BaseException):
                            raise item
                        loaded, ev = item
                        self.compute_stream.wait_event(ev)
                        for m, kind, n, d in loaded:
                            getattr(m, kind)[n] = d
                        topts["block_index"] = i
                        x = call(self.shadows[i], x, topts)
                        for m, kind, n, d in loaded:
                            d.record_stream(self.compute_stream)
                            getattr(m, kind)[n] = None
                        del loaded
                        slots.release()
                    host = torch.empty(x.shape, dtype=x.dtype, pin_memory=True)
                    host.copy_(x, non_blocking=True)
                    ev = torch.cuda.Event()
                    ev.record()
            finally:
                stop.set()
                lt.join()
            result["x"], result["ev"], result["t1"] = host, ev, time.perf_counter()
            if RELEASE:
                # The helper card belongs to another instance: hand back what this step cached there.
                ev.synchronize()
                torch.cuda.empty_cache()
        except _Abort:
            result["error"] = None
        except BaseException as e:
            result["error"] = e
            ex.abort.set()
        finally:
            _tls.split = None


def _to(x, dev):
    # through host memory, not a direct card-to-card copy: one of those (hipMemcpyPeer, no P2P between these cards)
    # segfaulted once in testing; everything else between the cards already goes through host memory
    if isinstance(x, torch.Tensor):
        return x.to("cpu").to(dev) if x.device != dev else x.clone()
    if isinstance(x, (tuple, list)):
        return type(x)(_to(e, dev) for e in x)
    return x


_helpers = {}


def _drop_helper(key, h):
    if _helpers.get(key) is h():
        _helpers.pop(key, None)


def _helper_for(model, blocks):
    h = _helpers.get(id(model))
    if h is None or h.model_ref() is not model:
        _helpers.clear()
        h = _helpers[id(model)] = _Helper(model, blocks, DEV)
        # the shadows and pinned host copies go with the model
        weakref.finalize(model, _drop_helper, id(model), weakref.ref(h))
    return h


# --- cross-instance card locks -------------------------------------------------------------------------------------

def _lock_path(card):
    os.makedirs(LOCK_DIR, exist_ok=True)
    return os.path.join(LOCK_DIR, f"card{card}.lock")


@contextlib.contextmanager
def _try_lock(card):
    """The helper card's lock without waiting; yields whether it was taken."""
    if not card:
        yield True
        return
    fd = os.open(_lock_path(card), os.O_RDWR | os.O_CREAT, 0o666)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _install_own_lock():
    """Hold this instance's card lock while it executes a prompt (blocking: waits out a helper's current call)."""
    if not OWN_CARD:
        return
    import execution
    orig = execution.PromptExecutor.execute_async

    async def execute_async(self, *a, **k):
        fd = os.open(_lock_path(OWN_CARD), os.O_RDWR | os.O_CREAT, 0o666)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            return await orig(self, *a, **k)
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
    execution.PromptExecutor.execute_async = execute_async


# --- the split forward ---------------------------------------------------------------------------------------------

def _split_blocks(self, hidden_states, mod, pe, cache, x, dtype, B, transformer_options):
    """The cached-prefix block loop over two cards. Returns the image hidden states, or None to run on one card."""
    helper = _helper_for(self, self.transformer_blocks)
    if not helper.ok(x.device):
        if not _stats.get("told"):
            _stats["told"] = True
            logging.warning("image_split2: Qwen-Image blocks run on one card: %s", helper.why)
        return None
    with _try_lock(HELPER_CARD) as got:
        if not got:
            _stats["single"] += 1
            return None
        return _split_inner(self, helper, hidden_states, mod, pe, cache, x, dtype, B, transformer_options)


def _split_inner(self, helper, hidden_states, mod, pe, cache, x, dtype, B, transformer_options):
    if True:
        t0 = time.perf_counter()
        helper.prepare()
        dev1 = helper.dev
        n = hidden_states.shape[1]
        cut = max(1, min(n - 1, int(round(n * CUT))))
        x0, pe0 = hidden_states[:, :cut].contiguous(), pe[:, :cut]
        topts1 = dict(transformer_options)
        ex = _Exchange()
        mod1, pe1 = _to(mod, dev1), _to(pe[:, cut:].contiguous(), dev1)

        def call(blk, x1, topts):
            return blk(x1, mod1, pe1, _split_attention(1, ex, None, None, topts), 0, topts)
        args1 = (_to(hidden_states[:, cut:].contiguous(), dev1), call, topts1)
        result = {}
        th = threading.Thread(target=helper.run, args=(args1, ex, result), name="image-split2", daemon=True)
        th.start()
        t_start = time.perf_counter()
        try:
            for i, block in enumerate(self.transformer_blocks):
                transformer_options["block_index"] = i
                prefix_k, prefix_v = cache.take(i, x.device, dtype, B).unbind(1)
                if not isinstance(cache, qm.PrefixCache):
                    cache.prefetch(i + 1, x.device, dtype)
                x0 = block(x0, mod, pe0, _split_attention(0, ex, prefix_k, prefix_v, transformer_options), 0, transformer_options)
            t_r0 = time.perf_counter()
        except BaseException:
            ex.abort.set()
            raise
        finally:
            th.join()
            for r in (0, 1):   # the ring is reused by the next call: every copy-in from it must be done
                for ev in ex.acks[r].values():
                    ev.synchronize()
        if result.get("error") is not None:
            raise result["error"]
        result["ev"].synchronize()
        out = torch.cat((x0, result["x"].to(x.device, non_blocking=True)), dim=1)
        _stats["calls"] += 1
        if _stats["calls"] <= 2 or _stats["calls"] % 25 == 0 or os.environ.get("IMAGE_SPLIT_VERBOSE"):
            logging.info("image_split2: %d rows over %s and %s, blocks in %.2f s (rank0 %.2f, rank1 %.2f, waits %.2f / %.2f), "
                         "%d single-card calls so far", n, x.device, dev1, time.perf_counter() - t0, t_r0 - t_start,
                         result.get("t1", 0) - t_start, ex.wait[0], ex.wait[1], _stats["single"])
        return out


def _forward(self, x, timesteps, context, ref_latents=None, image_slots=None, transformer_options={}, prefix_cache=None, **kwargs):
    """QwenImage21Transformer2DModel._forward of ComfyUI v0.49.0, with the split in the cached-prefix case."""
    B, C, H, W = x.shape
    dtype = x.dtype
    ref_latents = list(ref_latents or [])
    image_slots = list(image_slots or [])
    hidden_states, pe, segments = self.build_sequence(x, context, ref_latents, image_slots)
    prefix_len = hidden_states.shape[1] - H * W
    patches = transformer_options.get("patches", {})
    for p in patches.get("post_input", []):
        out = p({"img": hidden_states, "pe": pe, "transformer_options": transformer_options})
        hidden_states, pe = out["img"], out.get("pe", pe)
    t = ((timesteps * 1000).to(dtype) / 1000).to(dtype)
    temb = self.time_text_embed(torch.cat([t, t.new_zeros(1)]), dtype)
    scale1, gate1, scale2, gate2 = self.modulation(temb).chunk(4, dim=-1)
    mod = (qm._split_rows(scale1), qm._split_rows(gate1.tanh()), qm._split_rows(scale2), qm._split_rows(gate2.tanh()), torch.zeros_like(scale1[:1, None]))
    tiling = transformer_options.get("seamless_tiling")
    blocks_replace = transformer_options.get("patches_replace", {}).get("dit", {})
    if (DEV and not tiling and not blocks_replace and not patches and B == 1 and H * W >= 64 and prefix_len > 0
            and self.can_cache_prefix(transformer_options) and "optimized_attention_override" not in transformer_options
            and not os.path.exists("/tmp/image_split.off")):
        cache, cached = None, False
        key = qm.prefix_cache_key(x, context, ref_latents, image_slots)
        options = transformer_options.get("qwen_image21_cache", {})
        if prefix_cache is not None and x.device in prefix_cache:
            cache = qm.PrefixCache(prefix_cache[x.device])
            cached = cache.filled(key)
        elif options.get("device", "auto") in ("cpu", "gpu") or not self.current_patcher.is_dynamic():
            cache_bytes = 2 * len(self.transformer_blocks) * B * prefix_len * self.inner_dim * hidden_states.element_size()
            cache, cached = self.select_prefix_cache(key, cache_bytes, x.device, options)
        if cached and not isinstance(cache, qm.PrefixCache):
            transformer_options["total_blocks"] = len(self.transformer_blocks)
            transformer_options["block_type"] = "single"
            out = _split_blocks(self, hidden_states[:, prefix_len:], mod, pe[:, prefix_len:], cache, x, dtype, B, transformer_options)
            if out is not None:
                output = self.norm_out(out, temb[:-1])
                output = self.proj_out(output)
                return output.transpose(1, 2).reshape(B, self.out_channels, H, W)
        # not split: the stock forward (it reselects the same cache slot)
    return _orig_forward(self, x, timesteps, context, ref_latents, image_slots, transformer_options, prefix_cache=prefix_cache, **kwargs)


def _find_stock():
    """The stock _forward, and how to replace it: through GPU-Tuning's fp16 wrapper's closure when it wraps it."""
    cls = qm.QwenImage21Transformer2DModel
    f = cls._forward
    for cell in (f.__closure__ or ()):
        try:
            v = cell.cell_contents
        except ValueError:
            continue
        if inspect.isfunction(v) and v.__name__ == "_forward" and v.__module__ == qm.__name__:
            return v, (lambda new: setattr(cell, "cell_contents", new))
    if f.__module__ == qm.__name__:
        return f, (lambda new: setattr(cls, "_forward", new))
    return None, None


# --- Z-Image (Lumina NextDiT) ----------------------------------------------------------------------------------------
# Z-Image's main layers run one joint sequence [caption, image] with no mask (patchify_and_embed returns None), and
# everything in a layer is per row except attention, so the whole sequence is split by rows. JointAttention calls the
# module-level optimized_attention_masked with q/k/v as (B, H, S, D) views of (B, S, H, D) tensors; while a split runs
# (thread-local), that call swaps the K/V halves first and attends over the full sequence in the original order.

import comfy.ldm.lumina.model as lm

_z_orig_attn = lm.optimized_attention_masked


def _z_attention(q, k, v, heads, mask=None, *args, **kwargs):
    split = getattr(_tls, "split", None)
    if split is None or mask is not None or not isinstance(k, qm.AttentionTensorContainer):
        return _z_orig_attn(q, k, v, heads, mask, *args, **kwargs)
    rank, ex = split
    k, v = k.take().movedim(2, 1), v.take().movedim(2, 1)       # back to (B, S, H, D)
    ko, vo = ex.swap(rank, [k, v])
    if rank == 0:
        kf, vf = torch.cat([k, ko], dim=1), torch.cat([v, vo], dim=1)
    else:
        kf, vf = torch.cat([ko, k], dim=1), torch.cat([vo, v], dim=1)
    del k, v, ko, vo
    return _z_orig_attn(q, qm.AttentionTensorContainer(kf.movedim(1, 2)), qm.AttentionTensorContainer(vf.movedim(1, 2)),
                        heads, mask, *args, **kwargs)


def _z_split(self, img, freqs_cis, adaln_input, transformer_options):
    """The main layers over two cards. Returns the layer output, or None to run on one card."""
    helper = _helper_for(self, self.layers)
    if not helper.ok(img.device):
        if not _stats.get("told"):
            _stats["told"] = True
            logging.warning("image_split2: Z-Image layers run on one card: %s", helper.why)
        return None
    with _try_lock(HELPER_CARD) as got:
        if not got:
            _stats["single"] += 1
            return None
        t0 = time.perf_counter()
        helper.prepare()
        dev1 = helper.dev
        n = img.shape[1]
        cut = max(1, min(n - 1, int(round(n * CUT))))
        x0, f0 = img[:, :cut].contiguous(), freqs_cis[:, :cut].contiguous()
        ex = _Exchange()
        f1, a1 = _to(freqs_cis[:, cut:].contiguous(), dev1), _to(adaln_input, dev1)

        def call(blk, x1, topts):
            _tls.split = (1, ex)
            try:
                return blk(x1, None, f1, a1, timestep_zero_index=None, transformer_options=topts)
            finally:
                _tls.split = None
        result = {}
        th = threading.Thread(target=helper.run, args=((_to(img[:, cut:].contiguous(), dev1), call, dict(transformer_options)), ex, result),
                              name="image-split2", daemon=True)
        th.start()
        t_start = time.perf_counter()
        try:
            _tls.split = (0, ex)
            for i, layer in enumerate(self.layers):
                transformer_options["block_index"] = i
                x0 = layer(x0, None, f0, adaln_input, timestep_zero_index=None, transformer_options=transformer_options)
            t_r0 = time.perf_counter()
        except BaseException:
            ex.abort.set()
            raise
        finally:
            _tls.split = None
            th.join()
            for r in (0, 1):
                for ev in ex.acks[r].values():
                    ev.synchronize()
        if result.get("error") is not None:
            raise result["error"]
        result["ev"].synchronize()
        out = torch.cat((x0, result["x"].to(img.device, non_blocking=True)), dim=1)
        _stats["calls"] += 1
        if _stats["calls"] <= 2 or _stats["calls"] % 25 == 0 or os.environ.get("IMAGE_SPLIT_VERBOSE"):
            logging.info("image_split2: Z-Image %d rows over %s and %s, layers in %.2f s (rank0 %.2f, rank1 %.2f, waits %.2f / %.2f), "
                         "%d single-card calls so far", n, img.device, dev1, time.perf_counter() - t0, t_r0 - t_start,
                         result.get("t1", 0) - t_start, ex.wait[0], ex.wait[1], _stats["single"])
        return out


def _z_forward(self, x, timesteps, context, num_tokens, attention_mask=None, ref_latents=[], ref_contexts=[], siglip_feats=[], direct_context=None, ref_frames=[], transformer_options={}, **kwargs):
    """NextDiT._forward of ComfyUI v0.49.0, with the main layers split over two cards when nothing unusual is on."""
    omni = len(ref_latents) > 0
    if omni:
        timesteps = torch.cat([timesteps * 0, timesteps], dim=0)

    t = 1.0 - timesteps
    cap_feats = context
    cap_mask = attention_mask
    frames = x.shape[2] if x.ndim == 5 else None
    h, w = x.shape[-2], x.shape[-1]
    x = comfy.ldm.common_dit.pad_to_patch_size(x, (1, self.patch_size, self.patch_size) if frames else (self.patch_size, self.patch_size))

    t = self.t_embedder(t * self.time_scale, dtype=x.dtype)  # (N, D)
    adaln_input = t

    if self.clip_text_pooled_proj is not None:
        pooled = kwargs.get("clip_text_pooled", None)
        if pooled is not None:
            pooled = self.clip_text_pooled_proj(pooled)
        else:
            pooled = torch.zeros((x.shape[0], self.clip_text_dim), device=x.device, dtype=x.dtype)

        adaln_input = self.time_text_embed(torch.cat((t, pooled), dim=-1))

    patches = transformer_options.get("patches", {})
    x_is_tensor = isinstance(x, torch.Tensor)
    img, mask, img_size, cap_size, freqs_cis, timestep_zero_index = self.patchify_and_embed(x, cap_feats, cap_mask, adaln_input, num_tokens, ref_latents=ref_latents, ref_contexts=ref_contexts, siglip_feats=siglip_feats, direct_context=direct_context, ref_frames=ref_frames, transformer_options=transformer_options)
    freqs_cis = freqs_cis.to(img.device)

    transformer_options["total_blocks"] = len(self.layers)
    transformer_options["block_type"] = "double"
    out = None
    if (DEV and x_is_tensor and mask is None and timestep_zero_index is None and "double_block" not in patches
            and img.shape[0] == 1 and img.shape[1] >= 64 and "torus" not in transformer_options
            and not transformer_options.get("seamless_tiling") and "optimized_attention_override" not in transformer_options
            and not os.path.exists("/tmp/image_split.off")):
        out = _z_split(self, img, freqs_cis, adaln_input, transformer_options)
    if out is not None:
        img = out
    else:
        img_input = img
        for i, layer in enumerate(self.layers):
            transformer_options["block_index"] = i
            img = layer(img, mask, freqs_cis, adaln_input, timestep_zero_index=timestep_zero_index, transformer_options=transformer_options)
            if "double_block" in patches:
                for p in patches["double_block"]:
                    out = p({"img": img[:, cap_size[0]:], "img_input": img_input[:, cap_size[0]:], "txt": img[:, :cap_size[0]], "pe": freqs_cis[:, cap_size[0]:], "vec": adaln_input, "x": x, "block_index": i, "transformer_options": transformer_options})
                    if "img" in out:
                        img[:, cap_size[0]:] = out["img"]
                    if "txt" in out:
                        img[:, :cap_size[0]] = out["txt"]

    img = self.final_layer(img, adaln_input, timestep_zero_index=timestep_zero_index)
    img = self.unpatchify(img, img_size, cap_size, return_tensor=x_is_tensor, frames=frames)[..., :h, :w]
    return -img


def _find_stock_in(cls, module):
    """cls._forward as the model's module defines it, and how to replace it (inside a GPU-Tuning wrapper if one wraps it)."""
    f = cls._forward
    for cell in (f.__closure__ or ()):
        try:
            v = cell.cell_contents
        except ValueError:
            continue
        if inspect.isfunction(v) and v.__name__ == "_forward" and v.__module__ == module.__name__:
            return v, (lambda new: setattr(cell, "cell_contents", new))
    if f.__module__ == module.__name__:
        return f, (lambda new: setattr(cls, "_forward", new))
    return None, None


_orig_forward = None
if DEV:
    _orig_forward, _install = _find_stock()
    if _orig_forward is None:
        logging.warning("image_split2: stock Qwen-Image 2.1 forward not found; not enabled")
    else:
        sha = _sha(_orig_forward)
        if _SHA_FORWARD and not sha.startswith(_SHA_FORWARD):
            logging.warning("image_split2: Qwen-Image 2.1 forward changed (%s); not enabled", sha[:12])
        else:
            _install(_forward)
            logging.info("image_split2: Qwen-Image 2.1 steps split over the model's card and %s (forward %s)", DEV, sha[:12])

    zf, zinstall = _find_stock_in(lm.NextDiT, lm)
    zsha = _sha(zf) if zf is not None else ""
    if zf is None or (_SHA_Z and not zsha.startswith(_SHA_Z)):
        logging.warning("image_split2: Z-Image forward not found or changed (%s); not enabled", zsha[:12])
    else:
        zinstall(_z_forward)
        lm.optimized_attention_masked = _z_attention
        logging.info("image_split2: Z-Image steps split over the model's card and %s (forward %s)", DEV, zsha[:12])
    _install_own_lock()

"""image_split2: Qwen-Image 2.1 and Z-Image sampling steps on two or more cards at once, split by rows, output identical.

A Qwen-Image 2.1 or Z-Image step on one MI50 is mostly GEMM with no gaps, so the only exact speed-up left is a second
card. Everything in a block is per token except attention, so the rows are split in two: the calling thread runs the
first half on the model's card, a helper thread runs the second half on IMAGE_SPLIT_DEVICE, and at each attention the
two swap their halves of K and V (after norm and RoPE) through a ring of pinned host buffers; the receiving stream
waits for the copy on the GPU, so no CPU thread blocks on the other card. Both then attend over the full key sequence
in the original order, so every row gets the same arithmetic as on one card (checked: max pixel diff 0).

- Qwen-Image 2.1: with the prefix K/V cache (on by default) every step after the first runs the target image tokens
  only and attends over [cached text/reference prefix K/V, image K/V]; the image rows are split and rank 0 also sends
  the cached prefix K/V of the block. In the first step rank 0 also runs the prefix rows, which fill the cache
  (IMAGE_SPLIT_FIRST=0: that step on one card). Edits work the same way.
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
disables; a list (cuda:2,cuda:1,cuda:3) gives every listed card a part of the rows. IMAGE_SPLIT_OWN_CARD / IMAGE_SPLIT_HELPER_CARD name the physical cards for the locks (no locking when unset).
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
import comfy.model_management
import comfy.ldm.qwen_image21.model as qm

try:
    from comfy import mi50_fast_load   # imported at the start, so its pinned pool is filled before the first job
except ImportError:
    mi50_fast_load = None

NODE_CLASS_MAPPINGS = {}
DEV = os.environ.get("IMAGE_SPLIT_DEVICE", "")
DEVS = [d.strip() for d in DEV.split(",") if d.strip()]   # one helper card each
PREFETCH = int(os.environ.get("IMAGE_SPLIT_PREFETCH", "2"))
# GB of block weights each helper card keeps between steps and images, in the order of IMAGE_SPLIT_DEVICE (default 0:
# all streamed). They go with the model, and when ComfyUI needs the card's memory (see _free_kept).
KEEP = [float(x) for x in os.environ.get("IMAGE_SPLIT_KEEP_GB", "").split(",") if x.strip()]
# Card memory a helper needs for a step besides the weights it keeps: three blocks, the activations and a margin.
WORK_BYTES = int(float(os.environ.get("IMAGE_SPLIT_WORK_GB", "4")) * 2 ** 30)
CUT = float(os.environ.get("IMAGE_SPLIT_CUT", "0.5"))
LOCK_DIR = os.environ.get("IMAGE_SPLIT_LOCK_DIR", "/data/cache/split-locks")
OWN_CARD = os.environ.get("IMAGE_SPLIT_OWN_CARD", "")
HELPER_CARD = os.environ.get("IMAGE_SPLIT_HELPER_CARD", "")
# the stock forwards this copies (ComfyUI v0.49.0): a different one turns the split off instead of running stale code
_SHA_FORWARD = os.environ.get("IMAGE_SPLIT_SHA", "34501230a11a")
_SHA_Z = os.environ.get("IMAGE_SPLIT_SHA_Z", "6a3085ffc0c3")
RELEASE = os.environ.get("IMAGE_SPLIT_RELEASE", "1") == "1"
SPLIT_FIRST = os.environ.get("IMAGE_SPLIT_FIRST", "1") == "1"   # the step that fills Qwen-Image's prefix cache too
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
    """The ranks swap lists of tensors, in call order, through a ring of pinned host buffers.

    A receiver's stream waits for the sender's copy-out on the GPU, so no CPU thread blocks on another card. A ring
    slot is rewritten only after every receiver's copy-in from it has finished (their events come back as acks).
    """

    def __init__(self, n):
        self.size = n
        self.q = {(a, b): queue.Queue() for a in range(n) for b in range(n) if a != b}   # (from, to)
        self.abort = threading.Event()
        self.n = [0] * n
        self.wait = [0.0] * n
        self.acks = tuple({} for _ in range(n))   # acks[r][idx]: events after the peers copied in rank r's message idx
        self.cv = threading.Condition()

    def _get(self, src, rank):
        while True:
            try:
                return self.q[(src, rank)].get(timeout=0.5)
            except queue.Empty:
                if self.abort.is_set():
                    raise _Abort()

    def swap(self, rank, tensors):
        """The tensors of every rank, by rank (this rank's own as they are)."""
        idx = self.n[rank]
        self.n[rank] += 1
        slot = idx % _RING
        if idx >= _RING:
            with self.cv:
                while len(self.acks[rank].get(idx - _RING, ())) < self.size - 1:
                    if not self.cv.wait(timeout=0.5) and self.abort.is_set():
                        raise _Abort()
                acks = self.acks[rank].pop(idx - _RING)
            for ack in acks:
                ack.synchronize()
        hosts = []
        for pos, t in enumerate(tensors):
            h = _pinned(rank, slot, pos, t)
            h.copy_(t, non_blocking=True)
            hosts.append(h)
        ev = torch.cuda.Event()
        ev.record()
        for peer in range(self.size):
            if peer != rank:
                self.q[(rank, peer)].put((idx, hosts, ev))
        stream = torch.cuda.current_stream()
        dev = tensors[0].device
        out = [None] * self.size
        out[rank] = tensors
        for src in range(self.size):
            if src == rank:
                continue
            tw = time.perf_counter()
            j, others, oev = self._get(src, rank)
            if j != idx:
                raise RuntimeError(f"image_split2: exchange {idx} got {j}")
            self.wait[rank] += time.perf_counter() - tw
            stream.wait_event(oev)
            out[src] = [torch.empty(o.shape, dtype=o.dtype, device=dev).copy_(o, non_blocking=True) for o in others]
            cev = torch.cuda.Event()
            cev.record(stream)
            with self.cv:
                self.acks[src].setdefault(idx, []).append(cev)
                self.cv.notify_all()
        return out

    def finish(self):
        """The ring is reused by the next call: every copy-in from it must be done."""
        for acks in self.acks:
            for evs in acks.values():
                for ev in evs:
                    ev.synchronize()


def _split_attention(rank, ex, prefix_k, prefix_v, transformer_options):
    """prefix_cached_attention with the image K/V parts swapped between the ranks."""
    def attn(q, k, v, heads, preferred_attention=None):
        q, k, v = q.take(), k.take(), v.take()
        parts = ex.swap(rank, [k, v, prefix_k, prefix_v] if rank == 0 else [k, v])
        kf = torch.cat([parts[0][2]] + [p[0] for p in parts], dim=1)
        vf = torch.cat([parts[0][3]] + [p[1] for p in parts], dim=1)
        del k, v, parts
        return qm.optimized_attention(qm.AttentionTensorContainer(q.flatten(2)), qm.AttentionTensorContainer(kf.flatten(2)),
                                      qm.AttentionTensorContainer(vf.flatten(2)), heads,
                                      transformer_options=transformer_options, preferred_attention=preferred_attention)
    return attn


def _cuts(n):
    """The boundaries of the ranks' rows. IMAGE_SPLIT_CUT (rank 0's share) counts for two cards only."""
    ranks = len(DEVS) + 1
    if ranks == 2:
        return [0, max(1, min(n - 1, int(round(n * CUT)))), n]
    return [n * k // ranks for k in range(ranks + 1)]


def _make_room(helpers):
    """Room on every helper card for a step and for the weights it still wants to keep. ComfyUI doesn't know that these
    cards are used: with Qwen-Image left on one, a clip ran out of memory, and with less than that every step was
    1.5-2.5x slower because the driver kept moving card memory out."""
    mm = comfy.model_management
    for h in helpers:
        need = WORK_BYTES + h.keep_bytes - h.kept_bytes
        if mm.get_free_memory(h.dev) < need:
            mm.free_memory(need, h.dev)
        h.keep_now = h.kept_bytes + max(0, min(h.keep_bytes - h.kept_bytes, int(mm.get_free_memory(h.dev)) - WORK_BYTES))


def _run_split(team, ex, make_args, rank0):
    """Start the helpers, run rank0() on this thread, and return its result, the helpers' parts and the timings."""
    _make_room(team.helpers)
    results, threads = [], []
    for h in team.helpers:
        results.append({})
        threads.append(threading.Thread(target=h.run, args=(make_args(h), ex, results[-1]), name=f"image-split{h.rank}",
                                        daemon=True))
    for th in threads:
        th.start()
    t_start = time.perf_counter()
    try:
        x0 = rank0()
        t_r0 = time.perf_counter()
    except _Abort:
        x0 = None   # a helper failed: its own error is raised below
    except BaseException:
        ex.abort.set()
        raise
    finally:
        _tls.split = None
        for th in threads:
            th.join()
        ex.finish()
    for r in results:
        if r.get("error") is not None:
            raise r["error"]
    if x0 is None:
        raise RuntimeError("image_split2: a helper stopped without an error")
    for r in results:
        r["ev"].synchronize()
    out = torch.cat([x0] + [r["x"].to(x0.device, non_blocking=True) for r in results], dim=1)
    return out, [t - t_start for t in [t_r0] + [r["t1"] for r in results]]


def _log(what, n, dev, team, t0, ranks, ex):
    _stats["calls"] += 1
    if _stats["calls"] <= 2 or _stats["calls"] % 25 == 0 or os.environ.get("IMAGE_SPLIT_VERBOSE"):
        logging.info("image_split2: %s %d rows over %s and %s, blocks in %.2f s (ranks %s, waits %s), %d single-card calls "
                     "so far", what, n, dev, ", ".join(str(h.dev) for h in team.helpers), time.perf_counter() - t0,
                     " ".join(f"{t:.2f}" for t in ranks), " ".join(f"{w:.2f}" for w in ex.wait), _stats["single"])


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

    def __init__(self, blocks, dev, rank, host):
        self.dev = torch.device(dev)
        self.rank = rank
        self.host = host            # (block, position) -> pinned host copy, shared by the helpers
        self.shadows, self.sources = [], []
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
        self.keep_bytes = self.keep_now = int((KEEP[rank - 1] if rank <= len(KEEP) else 0) * 2 ** 30)
        self.kept = {}             # block -> [weights on this card], dropped when the host copies are redone
        self.kept_bytes = 0

    def drop_kept(self):
        self.kept.clear()
        self.kept_bytes = 0

    def _load(self, i):
        kept = self.kept.get(i)
        if kept is not None:
            return [(m, kind, n, d) for (m, kind, n, _), d in zip(self.sources[i], kept)], None
        loaded = []
        with torch.cuda.stream(self.copy_stream):
            for j, (m, kind, n, _) in enumerate(self.sources[i]):
                loaded.append((m, kind, n, self.host[(i, j)].to(self.dev, non_blocking=True)))
            ev = torch.cuda.Event()
            ev.record(self.copy_stream)
        size = sum(d.nbytes for _, _, _, d in loaded)
        if self.kept_bytes + size <= self.keep_now:
            self.kept[i] = [d for _, _, _, d in loaded]
            self.kept_bytes += size
        return loaded, ev

    def run(self, args, ex, result):
        try:
            torch.cuda.set_device(self.dev)
            if self.copy_stream is None:
                # Weights on the card's default stream: two streams for the card's two copy engines. HIP gives a stream
                # one engine and hands them all out again after every device synchronize; with a third stream the
                # swap shared an engine with the weights in every other picture (+0.17 s a Qwen-Image step).
                self.copy_stream = torch.cuda.default_stream(self.dev)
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
                        if ev is not None:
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


def _key(t):
    """Stays the same while ComfyUI only moves the weight between the card and RAM."""
    return mi50_fast_load.key(t) if mi50_fast_load is not None else (id(t), t.data_ptr())


def _pinned_copies(tensors):
    try:
        if mi50_fast_load is not None and mi50_fast_load.enabled():
            return mi50_fast_load.pinned_copies(tensors)
    except MemoryError as e:
        logging.warning("image_split2: slow host copies (%s)", e)
    out = []
    for t in tensors:
        h = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
        h.copy_(t)
        out.append(h)
    return out


class _Team:
    """The helpers of one model, one per card, with one shared pinned host copy of its block weights."""

    def __init__(self, model, blocks):
        self.model_ref = weakref.ref(model)
        self.blocks_ref = weakref.ref(blocks)
        self.host = {}
        self.state = None
        self.helpers = [_Helper(blocks, d, k + 1, self.host) for k, d in enumerate(DEVS)]

    def _tensors(self):
        # read from the modules every time: a LoRA patch (and its unpatch) swaps in other Parameter objects
        return [[getattr(m_orig(), kind)[n] for _, kind, n, m_orig in src] for src in self.helpers[0].sources]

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
        state = (uuid, tuple(_key(t) for ts in cur for t in ts))
        if state == self.state:
            return
        t0 = time.perf_counter()
        flat = [t for ts in cur for t in ts]
        for h in self.helpers:
            h.drop_kept()
        self.host.clear()
        copies = iter(_pinned_copies(flat))
        for i, ts in enumerate(cur):
            for j in range(len(ts)):
                self.host[(i, j)] = next(copies)
        self.state = state
        logging.info("image_split2: %.1f GB of block weights copied to pinned host memory in %.1f s",
                     sum(t.nbytes for t in flat) / 2 ** 30, time.perf_counter() - t0)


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
        h = _helpers[id(model)] = _Team(model, blocks)
        # the shadows and pinned host copies go with the model
        weakref.finalize(model, _drop_helper, id(model), weakref.ref(h))
    return h


def _free_kept(memory_required, device, *args, **kwargs):
    """ComfyUI's free_memory: when a card it needs memory on is short, the weights kept there go first."""
    for team in list(_helpers.values()):
        for h in team.helpers:
            if h.kept and h.dev == device and comfy.model_management.get_free_memory(device) < memory_required:
                logging.info("image_split2: %.1f GB of kept weights leave %s", h.kept_bytes / 2 ** 30, device)
                h.drop_kept()
                torch.cuda.synchronize(device)
                torch.cuda.empty_cache()
    return _orig_free_memory(memory_required, device, *args, **kwargs)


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

def _split_blocks(self, hidden_states, mod, pe, cache, x, dtype, B, transformer_options, prefix=None):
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
        return _split_inner(self, helper, hidden_states, mod, pe, cache, x, dtype, B, transformer_options, prefix)


def _split_inner(self, helper, hidden_states, mod, pe, cache, x, dtype, B, transformer_options, prefix=None):
    t0 = time.perf_counter()
    helper.prepare()
    n = hidden_states.shape[1]
    cuts = _cuts(n)
    ex = _Exchange(len(cuts) - 1)

    def make_args(h):
        lo, hi = cuts[h.rank], cuts[h.rank + 1]
        mod1, pe1 = _to(mod, h.dev), _to(pe[:, lo:hi].contiguous(), h.dev)

        def call(blk, x1, topts):
            return blk(x1, mod1, pe1, _split_attention(h.rank, ex, None, None, topts), 0, topts)
        return _to(hidden_states[:, lo:hi].contiguous(), h.dev), call, dict(transformer_options)

    def rank0():
        x0, pe0 = hidden_states[:, :cuts[1]].contiguous(), pe[:, :cuts[1]]
        for i, block in enumerate(self.transformer_blocks):
            transformer_options["block_index"] = i
            if prefix is not None:
                # the first step: the text and reference rows of this block fill the cache, as in the stock loop
                states, prefix_pe, segments = prefix
                fill = qm.block_causal_attention(segments, transformer_options, cache, i, states.shape[1])
                prefix[0] = block(states, mod, prefix_pe, fill, states.shape[1], transformer_options)
            prefix_k, prefix_v = cache.take(i, x.device, dtype, B).unbind(1)
            if prefix is None and not isinstance(cache, qm.PrefixCache):
                cache.prefetch(i + 1, x.device, dtype)
            x0 = block(x0, mod, pe0, _split_attention(0, ex, prefix_k, prefix_v, transformer_options), 0, transformer_options)
        return x0
    out, ranks = _run_split(helper, ex, make_args, rank0)
    _log("Qwen-Image", n, x.device, helper, t0, ranks, ex)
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
        if cache is not None and not isinstance(cache, qm.PrefixCache) and (cached or SPLIT_FIRST):
            transformer_options["total_blocks"] = len(self.transformer_blocks)
            transformer_options["block_type"] = "single"
            out = _split_blocks(self, hidden_states[:, prefix_len:], mod, pe[:, prefix_len:], cache, x, dtype, B, transformer_options,
                                None if cached else [hidden_states[:, :prefix_len], pe[:, :prefix_len], segments[:-1]])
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
    parts = ex.swap(rank, [k, v])
    kf, vf = torch.cat([p[0] for p in parts], dim=1), torch.cat([p[1] for p in parts], dim=1)
    del k, v, parts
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
        n = img.shape[1]
        cuts = _cuts(n)
        ex = _Exchange(len(cuts) - 1)

        def make_args(h):
            lo, hi = cuts[h.rank], cuts[h.rank + 1]
            f1, a1 = _to(freqs_cis[:, lo:hi].contiguous(), h.dev), _to(adaln_input, h.dev)

            def call(blk, x1, topts):
                _tls.split = (h.rank, ex)
                try:
                    return blk(x1, None, f1, a1, timestep_zero_index=None, transformer_options=topts)
                finally:
                    _tls.split = None
            return _to(img[:, lo:hi].contiguous(), h.dev), call, dict(transformer_options)

        def rank0():
            x0, f0 = img[:, :cuts[1]].contiguous(), freqs_cis[:, :cuts[1]].contiguous()
            _tls.split = (0, ex)
            for i, layer in enumerate(self.layers):
                transformer_options["block_index"] = i
                x0 = layer(x0, None, f0, adaln_input, timestep_zero_index=None, transformer_options=transformer_options)
            return x0
        out, ranks = _run_split(helper, ex, make_args, rank0)
        _log("Z-Image", n, img.device, helper, t0, ranks, ex)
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
_orig_free_memory = comfy.model_management.free_memory
if DEV:
    if any(KEEP):
        comfy.model_management.free_memory = _free_kept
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

# ComfyUI PR 17931 (patch 14) reads weights through a pinned ring of 512 MB, but a module larger than the ring still went to
# the card straight from the mmap, at 1 GB/s: 4 of LTX-2.5's 24 GB text encoder (token table, text projection) took 4 of the
# 6 s. Such a weight now goes through the same ring in pieces. Same bytes. MI50_BIG_WEIGHTS=0 disables.
P = "/comfyui/comfy/memory_management.py"
s = open(P).read()


def one(old, new):
    global s
    assert s.count(old) == 1, f"{P}: changed upstream: {old[:70]!r} ({s.count(old)})"
    s = s.replace(old, new)


one("""def _move_through_ring(modules, device, staging, workers):
    seen = set()
""", '''def _move_big_in_pieces(module, found, device, arena, pool):
    """Copy the large file-backed weights of ``module`` to ``device`` piece by piece through ``arena``, which nothing else
    uses meanwhile. Anything unusual is left to the module's own .to()."""
    if (os.environ.get("MI50_BIG_WEIGHTS", "1") != "1" or arena is None or not hasattr(os, "preadv") or torch.device(device).type != "cuda"
            or any(type(m)._apply is not torch.nn.Module._apply or "_apply" in m.__dict__ for m in module.modules())):
        return
    piece = min(64 << 20, arena.nbytes // 4) // 4096 * 4096
    slots = arena.nbytes // piece if piece else 0
    if slots < 2:
        return

    def read(info, at, size, slot):
        view = memoryview((ctypes.c_ubyte * size).from_address(arena.data_ptr() + slot * piece))
        fd, done = info.file_ref.fileno(), 0
        while done < size:
            n = os.preadv(fd, [view[done:]], info.offset + at + done)
            if n <= 0:
                raise OSError("unexpected end of file")
            done += n

    for holder, src, info in found:
        if info.size < piece or type(holder) not in (torch.Tensor, torch.nn.Parameter):
            continue
        out = torch.empty(src.shape, dtype=src.dtype, device=device)
        flat = out.view(-1).view(torch.uint8)
        jobs, pending = [(a, min(piece, info.size - a)) for a in range(0, info.size, piece)], collections.deque()
        try:
            for k, (at, size) in enumerate(jobs[:slots]):
                pending.append((k, at, size, pool.submit(read, info, at, size, k)))
            k = len(pending)
            while pending:
                slot, at, size, job = pending.popleft()
                job.result()
                flat[at:at + size].copy_(arena[slot * piece:slot * piece + size])   # synchronous: the slot is free after it
                if k < len(jobs):
                    pending.append((slot, *jobs[k], pool.submit(read, info, *jobs[k], slot)))
                    k += 1
        except OSError:
            for *_, job in pending:   # nobody may still write into the ring
                job.exception()
            continue   # .to() copies it from the mmap
        holder.data = out


def _move_through_ring(modules, device, staging, workers):
    seen = set()
''')
one("""    staging.size = min(staging.size, sum(size for _, _, size in plan if size <= staging.size))
""", """    limit = staging.size
    staging.size = min(limit, sum(size for _, _, size in plan if size <= limit))
    if any(size > limit for _, _, size in plan):
        staging.size = max(staging.size, min(limit, 256 << 20))
""")
one("""                    move(old, staged.result())
                module.to(device)
                continue
            arena = staging.get() if found else None
""", """                    move(old, staged.result())
                _move_big_in_pieces(module, found, device, staging.get() if found else None, pool)
                module.to(device)
                continue
            arena = staging.get() if found else None
""")
for m in ("ctypes", "collections", "os"):
    if f"\nimport {m}\n" not in "\n" + s:
        s = s.replace("import ", f"import {m}\nimport ", 1)
compile(s, P, "exec")
open(P, "w").write(s)
print("patched: weights larger than the read ring go through it in pieces")

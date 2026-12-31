"""PNG files written by several threads, for SaveImage and PreviewImage (patch 18).

Pillow filters and compresses a picture in one thread: 0.15-0.2 s for 1024x1024. Here the rows are cut into strips that
are filtered (Sub or Up, the smaller sum of differences per row) and compressed side by side and joined into one ordinary
zlib stream, as pigz does. The pixels and the text chunks (prompt, workflow) are the same, the file is larger because
Average and Paeth are not tried. Anything but an 8-bit RGB or RGBA picture of at least 256x256 with plain chunks, and any
error, goes to Pillow. FAST_PNG=0 disables, FAST_PNG_THREADS (default 8) sets the strips.
"""
import logging
import os
import struct
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

THREADS = int(os.environ.get("FAST_PNG_THREADS", "8"))
_pool, _lock = None, threading.Lock()


def _workers():
    global _pool
    with _lock:
        if _pool is None:
            _pool = ThreadPoolExecutor(THREADS, thread_name_prefix="fast-png")
        return _pool


def _strip(u, a, b, level, last):
    """Rows a..b of the picture as raw deflate data that ends on a byte, with the adler32 and length of what went in."""
    bpp = u.shape[2]
    cur = u[a:b].reshape(b - a, -1)
    up = np.zeros_like(cur)
    up[1:] = cur[:-1]
    if a:
        up[0] = u[a - 1].reshape(-1)
    sub = cur.copy()
    sub[:, bpp:] -= cur[:, :-bpp]
    up = cur - up

    def cost(d):   # of a difference as a signed byte, libpng's measure
        return np.minimum(d, 0 - d).sum(1, dtype=np.uint32)
    use_sub = cost(sub) <= cost(up)
    rows = np.empty((b - a, 1 + cur.shape[1]), np.uint8)
    rows[:, 0] = np.where(use_sub, 1, 2)
    rows[:, 1:] = np.where(use_sub[:, None], sub, up)
    c = zlib.compressobj(level, zlib.DEFLATED, -15)
    return c.compress(rows) + c.flush(zlib.Z_FINISH if last else zlib.Z_SYNC_FLUSH), zlib.adler32(rows), rows.size


def _join(a, b, size):
    """adler32 of two pieces after each other, the second ``size`` bytes long."""
    m = 65521
    lo, hi = a & 0xffff, a >> 16
    return ((hi + (b >> 16) + size % m * (lo - 1)) % m) << 16 | (lo + (b & 0xffff) - 1) % m


def _chunk(cid, data):
    return b"".join((struct.pack(">I", len(data)), cid, data, struct.pack(">I", zlib.crc32(data, zlib.crc32(cid)))))


def encode(u, chunks=(), level=4):
    """The PNG file of a height x width x 3 or 4 uint8 array; ``chunks``: (id, bytes) to put before the picture."""
    h, w, c = u.shape
    n = min(THREADS, h)
    edges = [h * i // n for i in range(n + 1)]
    parts = list(_workers().map(lambda i: _strip(u, edges[i], edges[i + 1], level, i == n - 1), range(n)))
    adler = 1
    for _, piece, size in parts:
        adler = _join(adler, piece, size)
    data = b"".join([b"\x78\x01"] + [z for z, _, _ in parts] + [struct.pack(">I", adler)])
    head = struct.pack(">IIBBBBB", w, h, 8, 2 if c == 3 else 6, 0, 0, 0)
    return b"".join([b"\x89PNG\r\n\x1a\n", _chunk(b"IHDR", head)] + [_chunk(i, d) for i, d in chunks]
                    + [_chunk(b"IDAT", data), _chunk(b"IEND", b"")])


def save(img, path, pnginfo=None, compress_level=4):
    """img.save(path, pnginfo=..., compress_level=...) for a .png path."""
    data = None
    try:
        # info can hold what Pillow would write too (ICC profile, transparency); it writes only chunks it doesn't know as such
        if (os.environ.get("FAST_PNG", "1") == "1" and img.mode in ("RGB", "RGBA") and min(img.size) >= 256
                and img.width * img.height <= 1 << 28 and not img.info and not getattr(img, "encoderinfo", None)
                and str(path).lower().endswith(".png") and 1 <= compress_level <= 9):
            chunks = [tuple(x) for x in pnginfo.chunks] if pnginfo is not None else []
            if all(len(x) == 2 or not x[2] for x in chunks) and all(x[0] in (b"tEXt", b"zTXt", b"iTXt") for x in chunks):
                data = encode(np.asarray(img), [x[:2] for x in chunks], compress_level)
    except Exception as e:
        logging.warning("fast_png: Pillow writes this one (%s: %s)", type(e).__name__, e)
        data = None
    if data is None:
        return img.save(path, pnginfo=pnginfo, compress_level=compress_level)
    with open(path, "wb") as f:
        f.write(data)

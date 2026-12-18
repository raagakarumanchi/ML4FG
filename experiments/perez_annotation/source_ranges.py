"""Seekable, version-pinned local block cache for selected public Perez H5AD rows."""

import concurrent.futures
import http.client
import io
import os
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

SOURCE_URL = "https://datasets.cellxgene.cziscience.com/c55dc602-d168-4d15-acc1-5de4f2f5d551.h5ad"
ETAG = '"d8119ff1ca5fa4d626f893e80f9efbad-1457"'
SIZE = 12218105530


class PerezRanges(io.RawIOBase):
    def __init__(self, cache, block=512 * 1024):
        self.block = block
        self.cache = Path(cache) / f"c55dc602-{block}"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.pos = 0
        self.workers = threading.local()
        self.url = urlsplit(SOURCE_URL)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = int((0, self.pos, SIZE)[whence] + offset)
        if self.pos < 0:
            raise ValueError("Negative file offset")
        return self.pos

    def fetch(self, key):
        start, stop = key * self.block, min((key + 1) * self.block, SIZE)
        path = self.cache / str(key)
        if path.exists():
            if path.stat().st_size != stop - start:
                raise ValueError("Truncated cached block")
            return path
        for attempt in range(4):
            conn = getattr(self.workers, "connection", None)
            if conn is None:
                conn = http.client.HTTPSConnection(self.url.hostname, timeout=40)
                self.workers.connection = conn
            try:
                conn.request(
                    "GET", self.url.path, headers={"Range": f"bytes={start}-{stop - 1}", "If-Match": ETAG}
                )
                r = conn.getresponse()
                if (
                    r.status != 206
                    or r.getheader("ETag") != ETAG
                    or r.getheader("Content-Range") != f"bytes {start}-{stop - 1}/{SIZE}"
                ):
                    raise ValueError(f"Wrong source version or range, status {r.status}")
                data = r.read(stop - start + 1)
                if len(data) != stop - start:
                    raise ValueError("Incomplete source block")
                with tempfile.NamedTemporaryFile(dir=self.cache, delete=False) as f:
                    f.write(data)
                os.replace(f.name, path)
                return path
            except (OSError, http.client.HTTPException):
                conn.close()
                self.workers.connection = None
                if attempt == 3:
                    raise
                time.sleep(attempt + 1)

    def readinto(self, b):
        view = memoryview(b)
        count = max(0, min(len(view), SIZE - self.pos))
        offset = 0
        while offset < count:
            key, start = divmod(self.pos, self.block)
            n = min(count - offset, self.block - start)
            with self.fetch(key).open("rb") as f:
                f.seek(start)
                if f.readinto(view[offset : offset + n]) != n:
                    raise OSError("Short local read")
            self.pos += n
            offset += n
        return count

    def prefetch(self, spans, workers=14):
        keys = set()
        for start, size in spans:
            keys.update(range(start // self.block, (start + size - 1) // self.block + 1))
        missing_blocks = sorted(k for k in keys if not (self.cache / str(k)).exists())
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for _ in pool.map(self.fetch, missing_blocks):
                pass

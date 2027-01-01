"""Process-local reference pixels. All calls run under app.lock."""

from collections import OrderedDict
from time import monotonic


class ReferenceCache:
    # Three maximum-size 4096 × 1024 BGR images, or up to eight smaller ones.
    max_items = 8
    max_bytes = 36 * 1024**2
    idle_seconds = 2 * 60 * 60

    def __init__(self, clock=monotonic):
        self._clock = clock
        self._entries = OrderedDict()

    def __iter__(self):
        self._expire(self._clock())
        return iter(self._entries)

    def _expire(self, now):
        # Access order also sorts the monotonic timestamps. No timer thread.
        while self._entries:
            last, _ = next(iter(self._entries.values()))
            if now - last < self.idle_seconds:
                break
            self._entries.popitem(last=False)

    def get(self, token, default=None):
        now = self._clock()
        self._expire(now)
        if token not in self._entries:
            return default
        _, image = self._entries.pop(token)
        self._entries[token] = (now, image)
        return image

    # Keep keyed access for callers that temporarily register a reference.
    # Like uploads, insertion must enforce the budget and never rebind a token.
    def __getitem__(self, token):
        image = self.get(token)
        if image is None:
            raise KeyError(token)
        return image

    def __setitem__(self, token, image):
        self.put(token, image)

    def __delitem__(self, token):
        self._expire(self._clock())
        del self._entries[token]

    def put(self, token, image, protect=None):
        # Only decoded, owning uint8 arrays are stored. The current reference
        # survives a pending packet restore without changing its LRU priority.
        now = self._clock()
        self._expire(now)
        if token in self._entries:
            raise ValueError("参考图引用冲突，请重试")
        protected = self._entries.get(protect)
        if image.nbytes + (protected[1].nbytes if protected else 0) > self.max_bytes:
            raise ValueError("参考图超过缓存容量，请缩小图片")
        total = image.nbytes + sum(a.nbytes for _, a in self._entries.values())
        while len(self._entries) >= self.max_items or total > self.max_bytes:
            key = next(k for k in self._entries if k != protect)
            _, old = self._entries.pop(key)
            total -= old.nbytes
        self._entries[token] = (now, image)

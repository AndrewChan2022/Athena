"""Per-process memory snapshots. A missing counter is reported as -1."""
import ctypes as c
import os
from pathlib import Path


class _Memory(c.Structure):
    _fields_ = [
        ("size", c.c_ulong),
        ("faults", c.c_ulong),
        ("peak_rss", c.c_size_t),
        ("rss", c.c_size_t),
        ("other", c.c_size_t * 6),
    ]


class _Item(c.Structure):
    _fields_ = [
        ("instance", c.c_wchar_p),
        ("status", c.c_ulong),
        ("value", c.c_longlong),
    ]


class Memory:
    def __init__(self, pid):
        self.pid = pid
        self.query = c.c_void_p()
        self.counter = c.c_void_p()
        if os.name == "nt":
            self.pdh = c.WinDLL("pdh")
            if self.pdh.PdhOpenQueryW(None, 0, c.byref(self.query)) == 0:
                self.pdh.PdhAddEnglishCounterW(
                    self.query, r"\GPU Process Memory(*)\Dedicated Usage", 0, c.byref(self.counter)
                )

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.query.value:
            self.pdh.PdhCloseQuery(self.query)

    def dedicated(self):
        if not self.counter.value or self.pdh.PdhCollectQueryData(self.query):
            return -1
        size = c.c_ulong()
        count = c.c_ulong()
        # PDH_FMT_LARGE returns a 64-bit byte count per adapter.
        args = (self.counter, 0x400, c.byref(size), c.byref(count))
        self.pdh.PdhGetFormattedCounterArrayW(*args, None)
        if not size.value:
            return -1
        buffer = c.create_string_buffer(size.value)
        if self.pdh.PdhGetFormattedCounterArrayW(*args, buffer):
            return -1
        items = (_Item * count.value).from_buffer(buffer)
        values = [item.value for item in items if item.status in (0, 1)
                  and item.instance.startswith(f"pid_{self.pid}_")]
        return sum(values) if values else -1

    def resident(self):
        if os.name != "nt":
            try:
                pages = Path(f"/proc/{self.pid}/statm").read_text().split()[1]
                return int(pages) * os.sysconf("SC_PAGE_SIZE")
            except (OSError, ValueError, IndexError):
                return -1
        kernel = c.WinDLL("kernel32")
        kernel.OpenProcess.restype = c.c_void_p
        handle = c.c_void_p(kernel.OpenProcess(0x1000, 0, self.pid))
        if not handle.value:
            return -1
        try:
            info = _Memory()
            info.size = c.sizeof(info)
            if kernel.K32GetProcessMemoryInfo(handle, c.byref(info), info.size):
                return info.rss
            return -1
        finally:
            kernel.CloseHandle(handle)

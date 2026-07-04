"""phys_footprint via libproc rusage, the number Activity Monitor shows,
which USS/RSS understate for Metal-heavy processes."""
import ctypes
import os
import threading
import time

_libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
_RUSAGE_INFO_V2 = 2


class _RUsageInfoV2(ctypes.Structure):
    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [
        (n, ctypes.c_uint64) for n in (
            "ri_user_time", "ri_system_time", "ri_pkg_idle_wkups",
            "ri_interrupt_wkups", "ri_pageins", "ri_wired_size",
            "ri_resident_size", "ri_phys_footprint", "ri_proc_start_abstime",
            "ri_proc_exit_abstime", "ri_child_user_time", "ri_child_system_time",
            "ri_child_pkg_idle_wkups", "ri_child_interrupt_wkups",
            "ri_child_pageins", "ri_child_elapsed_abstime",
            "ri_diskio_bytesread", "ri_diskio_byteswritten")]


def _rusage() -> _RUsageInfoV2:
    buf = _RUsageInfoV2()
    ret = _libproc.proc_pid_rusage(os.getpid(), _RUSAGE_INFO_V2, ctypes.byref(buf))
    assert ret == 0, f"proc_pid_rusage failed: errno={ctypes.get_errno()}"
    return buf


def phys_footprint() -> int:
    return int(_rusage().ri_phys_footprint)


def diskio_bytes_read() -> int:
    return int(_rusage().ri_diskio_bytesread)


class FootprintSampler:
    def __init__(self, interval_s: float = 0.05):
        self.interval_s = interval_s
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._disk_start = 0

    def _loop(self) -> None:
        t0 = time.perf_counter()
        while not self._stop.is_set():
            self.samples.append(
                {"t": time.perf_counter() - t0, "footprint": phys_footprint()})
            time.sleep(self.interval_s)

    def start(self) -> None:
        self._disk_start = diskio_bytes_read()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        self._stop.set()
        assert self._thread is not None, "stop() before start()"
        self._thread.join()
        assert self.samples, "sampler collected zero samples"
        return {"footprint_peak": max(s["footprint"] for s in self.samples),
                "samples": self.samples,
                "disk_read_bytes": diskio_bytes_read() - self._disk_start}

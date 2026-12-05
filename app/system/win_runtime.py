"""Windows runtime hardening estratto e adattato da Niko1221/Strata (MIT).

Include:
- Job Object 64-bit con `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` e `start_contained` (`CREATE_SUSPENDED` + resume)
- Disattivazione Windows 11/10 Power Throttling (`ProcessPowerThrottling` / EcoQoS)
- `KeepAwake` ref-counted via `SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)`
- Lettura Windows Commit Limit (`RAM + pagefile`) via `GlobalMemoryStatusEx`
"""
from __future__ import annotations

import atexit
import contextlib
import ctypes
import os
import subprocess
import sys
import threading
from collections.abc import Iterator
from typing import Any, Callable

_REAL_POPEN = subprocess.Popen

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001

CREATE_SUSPENDED = 0x00000004
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
_JOB_OBJECT_EXTENDED_LIMIT_INFO = 9
_PROCESS_POWER_THROTTLING = 4
_POWER_THROTTLING_EXECUTION_SPEED = 0x1
_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION = 0x4
_TH32CS_SNAPTHREAD = 0x00000004
_THREAD_SUSPEND_RESUME = 0x0002
_PROCESS_SET_QUOTA = 0x0100
_PROCESS_TERMINATE = 0x0001
_PROCESS_SET_INFORMATION = 0x0200


class _PowerThrottlingState(ctypes.Structure):
    _fields_ = [
        ("Version", ctypes.c_uint32),
        ("ControlMask", ctypes.c_uint32),
        ("StateMask", ctypes.c_uint32),
    ]


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


if os.name == "nt":
    from ctypes import wintypes

    class _IoCounters(ctypes.Structure):
        _fields_ = [
            (n, ctypes.c_ulonglong)
            for n in (
                "ReadOperationCount",
                "WriteOperationCount",
                "OtherOperationCount",
                "ReadTransferCount",
                "WriteTransferCount",
                "OtherTransferCount",
            )
        ]

    class _BasicLimits(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _BasicLimits),
            ("IoInfo", _IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    class _ThreadEntry(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ThreadID", wintypes.DWORD),
            ("th32OwnerProcessID", wintypes.DWORD),
            ("tpBasePri", wintypes.LONG),
            ("tpDeltaPri", wintypes.LONG),
            ("dwFlags", wintypes.DWORD),
        ]

    _INVALID_HANDLE = wintypes.HANDLE(-1).value

    def _get_kernel32() -> Any:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CreateJobObjectW.argtypes = (wintypes.LPVOID, wintypes.LPCWSTR)
        k32.SetInformationJobObject.restype = wintypes.BOOL
        k32.SetInformationJobObject.argtypes = (
            wintypes.HANDLE,
            ctypes.c_int,
            wintypes.LPVOID,
            wintypes.DWORD,
        )
        k32.AssignProcessToJobObject.restype = wintypes.BOOL
        k32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
        k32.TerminateJobObject.restype = wintypes.BOOL
        k32.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.GetCurrentProcess.argtypes = ()
        k32.SetProcessInformation.restype = wintypes.BOOL
        k32.SetProcessInformation.argtypes = (
            wintypes.HANDLE,
            ctypes.c_int,
            wintypes.LPVOID,
            wintypes.DWORD,
        )
        k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        k32.CreateToolhelp32Snapshot.argtypes = (wintypes.DWORD, wintypes.DWORD)
        k32.Thread32First.restype = wintypes.BOOL
        k32.Thread32First.argtypes = (wintypes.HANDLE, ctypes.POINTER(_ThreadEntry))
        k32.Thread32Next.restype = wintypes.BOOL
        k32.Thread32Next.argtypes = (wintypes.HANDLE, ctypes.POINTER(_ThreadEntry))
        k32.OpenThread.restype = wintypes.HANDLE
        k32.OpenThread.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        k32.ResumeThread.restype = wintypes.DWORD
        k32.ResumeThread.argtypes = (wintypes.HANDLE,)
        k32.CloseHandle.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = (wintypes.HANDLE,)
        k32.GlobalMemoryStatusEx.restype = wintypes.BOOL
        k32.GlobalMemoryStatusEx.argtypes = (ctypes.POINTER(_MemoryStatusEx),)
        return k32

    _K32 = _get_kernel32()
else:
    _K32 = None
    _INVALID_HANDLE = -1


def disable_power_throttling(
    proc_handle: int | None = None,
    *,
    kernel32: Any | None = None,
) -> bool:
    """Disattiva Windows Power Throttling (EcoQoS) per evitare cali di tok/s in background."""
    k32 = kernel32 if kernel32 is not None else (_K32 if os.name == "nt" else None)
    if k32 is None:
        return False
    try:
        handle = proc_handle if proc_handle is not None else k32.GetCurrentProcess()
        if not handle:
            return False
        for mask in (
            _POWER_THROTTLING_EXECUTION_SPEED | _POWER_THROTTLING_IGNORE_TIMER_RESOLUTION,
            _POWER_THROTTLING_EXECUTION_SPEED,
        ):
            info = _PowerThrottlingState(1, mask, 0)
            if k32.SetProcessInformation(
                handle,
                _PROCESS_POWER_THROTTLING,
                ctypes.byref(info),
                ctypes.sizeof(info),
            ):
                return True
    except Exception:
        return False
    return False


def _resume_process_threads(pid: int, *, kernel32: Any | None = None) -> bool:
    k32 = kernel32 if kernel32 is not None else (_K32 if os.name == "nt" else None)
    if k32 is None:
        return True
    if os.name != "nt":
        # Percorso test iniettato su POSIX
        return bool(getattr(k32, "resume_pid", lambda _pid: True)(pid))
    snap = k32.CreateToolhelp32Snapshot(_TH32CS_SNAPTHREAD, 0)
    if not snap or snap == _INVALID_HANDLE:
        return False
    resumed = 0
    try:
        entry = _ThreadEntry()
        entry.dwSize = ctypes.sizeof(_ThreadEntry)
        ok = k32.Thread32First(snap, ctypes.byref(entry))
        while ok:
            if entry.th32OwnerProcessID == pid:
                th = k32.OpenThread(_THREAD_SUSPEND_RESUME, False, entry.th32ThreadID)
                if th:
                    if k32.ResumeThread(th) != 0xFFFFFFFF:
                        resumed += 1
                    k32.CloseHandle(th)
            ok = k32.Thread32Next(snap, ctypes.byref(entry))
    finally:
        k32.CloseHandle(snap)
    return resumed > 0


class WindowsJobController:
    """Windows Job Object 64-bit con KILL_ON_JOB_CLOSE, CREATE_SUSPENDED e no_throttle."""

    def __init__(self, *, kernel32: Any | None = None, force_windows: bool = False) -> None:
        self._is_win = force_windows or (os.name == "nt")
        self._k32 = kernel32 if kernel32 is not None else (_K32 if os.name == "nt" else None)
        self._handle: int | None = None
        self._lock = threading.Lock()

        if not self._is_win or self._k32 is None:
            return
        try:
            job = self._k32.CreateJobObjectW(None, None)
            if not job:
                return
            if os.name == "nt":
                info = _ExtendedLimits()
                info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                ok = self._k32.SetInformationJobObject(
                    job,
                    _JOB_OBJECT_EXTENDED_LIMIT_INFO,
                    ctypes.byref(info),
                    ctypes.sizeof(info),
                )
            else:
                ok = self._k32.SetInformationJobObject(
                    job,
                    _JOB_OBJECT_EXTENDED_LIMIT_INFO,
                    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
                    0,
                )
            if ok:
                self._handle = int(job)
            else:
                self._k32.CloseHandle(job)
        except Exception:
            self._handle = None

    @property
    def active(self) -> bool:
        return bool(self._handle)

    def assign_proc(self, proc: Any) -> bool:
        if not self._is_win or self._k32 is None or proc is None:
            return False
        raw_handle = getattr(proc, "_handle", None)
        if raw_handle:
            try:
                h_int = int(raw_handle)
                disable_power_throttling(h_int, kernel32=self._k32)
                if not self._handle:
                    return False
                return bool(self._k32.AssignProcessToJobObject(self._handle, h_int))
            except Exception:
                return False
        pid = getattr(proc, "pid", None)
        if isinstance(pid, int) and pid > 0:
            return self.assign(pid)
        return False

    def assign(self, pid: int) -> bool:
        if not self._is_win or self._k32 is None or not self._handle:
            return False
        try:
            access = _PROCESS_SET_QUOTA | _PROCESS_TERMINATE | _PROCESS_SET_INFORMATION
            proc_handle = self._k32.OpenProcess(access, False, pid)
            if not proc_handle:
                return False
            try:
                disable_power_throttling(int(proc_handle), kernel32=self._k32)
                return bool(self._k32.AssignProcessToJobObject(self._handle, proc_handle))
            finally:
                self._k32.CloseHandle(proc_handle)
        except Exception:
            return False

    def start_contained(
        self,
        args: list[str],
        *,
        popen_cls: Callable[..., Any] = subprocess.Popen,
        **kwargs: Any,
    ) -> Any:
        """Avvia il processo figlio già nel Job Object prima della prima istruzione."""
        if not self._is_win or self._k32 is None:
            return popen_cls(args, **kwargs)

        kw = dict(kwargs)
        kw["creationflags"] = int(kw.get("creationflags", 0)) | CREATE_SUSPENDED
        proc = popen_cls(args, **kw)
        is_real = isinstance(proc, _REAL_POPEN)
        try:
            self.assign_proc(proc)
        except BaseException:
            if is_real:
                try:
                    proc.kill()
                    proc.wait(timeout=5.0)
                except Exception:
                    pass
            raise

        pid = getattr(proc, "pid", None)
        resumed = isinstance(pid, int) and pid > 0 and _resume_process_threads(pid, kernel32=self._k32)
        if is_real and not resumed:
            try:
                proc.kill()
                proc.wait(timeout=5.0)
            except Exception:
                pass
            prog = args[0] if args else "?"
            raise OSError(f"Windows ha avviato {prog} in stato sospeso ma non ha permesso il resume.")
        return proc

    def terminate(self) -> bool:
        if not self._is_win or self._k32 is None or not self._handle:
            return False
        try:
            return bool(self._k32.TerminateJobObject(self._handle, 1))
        except Exception:
            return False

    def close(self) -> None:
        with self._lock:
            handle = self._handle
            self._handle = None
        if handle and self._is_win and self._k32 is not None:
            try:
                self._k32.CloseHandle(handle)
            except Exception:
                pass


def _windows_set_thread_execution_state() -> Callable[[int], int]:
    fn = ctypes.windll.kernel32.SetThreadExecutionState  # type: ignore[attr-defined]
    fn.argtypes = [ctypes.c_uint32]
    fn.restype = ctypes.c_uint32
    return fn


class KeepAwake:
    """Impedisce lo sleep di Windows solo mentre ci sono richieste o job lunghi attivi."""

    def __init__(self, call: Callable[[int], Any] | None = None) -> None:
        self._call = call
        self._count = 0
        self._cond = threading.Condition()
        self._closed = False
        self._thread: threading.Thread | None = None

    @classmethod
    def create(cls, enabled: bool = True) -> KeepAwake:
        if not enabled or not sys.platform.startswith("win"):
            return cls(call=None)
        try:
            ka = cls(call=_windows_set_thread_execution_state())
        except Exception:
            return cls(call=None)
        atexit.register(ka.close)
        return ka

    @property
    def active_count(self) -> int:
        with self._cond:
            return self._count

    def _loop(self) -> None:
        assert self._call is not None
        held = False
        while True:
            with self._cond:
                while not self._closed and (self._count > 0) == held:
                    self._cond.wait()
                if self._closed:
                    break
                want = self._count > 0
            try:
                self._call(ES_CONTINUOUS | ES_SYSTEM_REQUIRED if want else ES_CONTINUOUS)
            except Exception:
                pass
            held = want
        if held:
            try:
                self._call(ES_CONTINUOUS)
            except Exception:
                pass

    def _ensure_thread(self) -> None:
        if self._call is not None and self._thread is None:
            self._thread = threading.Thread(target=self._loop, daemon=True, name="sistema-one-keepawake")
            self._thread.start()

    def acquire(self) -> None:
        with self._cond:
            if self._closed:
                return
            self._count += 1
            self._ensure_thread()
            self._cond.notify_all()

    def release(self) -> None:
        with self._cond:
            self._count = max(0, self._count - 1)
            self._cond.notify_all()

    @contextlib.contextmanager
    def hold(self) -> Iterator[None]:
        self.acquire()
        try:
            yield
        finally:
            self.release()

    def close(self) -> None:
        try:
            atexit.unregister(self.close)
        except Exception:
            pass
        with self._cond:
            self._closed = True
            self._count = 0
            self._cond.notify_all()
            t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout=2.0)


def get_windows_commit_status(
    raw_reader: Callable[[], dict[str, int] | None] | None = None,
) -> dict[str, float] | None:
    """Restituisce il Windows Commit Limit (RAM + pagefile) in GiB, oppure None su OS non-Windows."""
    if raw_reader is not None:
        raw = raw_reader()
        if not raw:
            return None
        gib = float(1024**3)
        limit_gib = raw["ullTotalPageFile"] / gib
        avail_gib = raw["ullAvailPageFile"] / gib
        ram_total_gib = raw["ullTotalPhys"] / gib
        ram_avail_gib = raw["ullAvailPhys"] / gib
        return {
            "commit_limit_gib": round(limit_gib, 2),
            "commit_avail_gib": round(avail_gib, 2),
            "commit_used_gib": round(max(0.0, limit_gib - avail_gib), 2),
            "ram_total_gib": round(ram_total_gib, 2),
            "ram_avail_gib": round(ram_avail_gib, 2),
        }

    if os.name != "nt" or _K32 is None:
        return None
    try:
        st = _MemoryStatusEx()
        st.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if not _K32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return None
        gib = float(1024**3)
        limit_gib = st.ullTotalPageFile / gib
        avail_gib = st.ullAvailPageFile / gib
        ram_total_gib = st.ullTotalPhys / gib
        ram_avail_gib = st.ullAvailPhys / gib
        return {
            "commit_limit_gib": round(limit_gib, 2),
            "commit_avail_gib": round(avail_gib, 2),
            "commit_used_gib": round(max(0.0, limit_gib - avail_gib), 2),
            "ram_total_gib": round(ram_total_gib, 2),
            "ram_avail_gib": round(ram_avail_gib, 2),
        }
    except Exception:
        return None

"""Chargement ctypes des noyaux C et conversions de résultats."""

from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path

_DIR = Path(__file__).resolve().parent
_SRC = _DIR / "kernels.c"
_LIB = _DIR / "libkernels.so"


def build(force: bool = False) -> Path:
    if force or not _LIB.exists() or _LIB.stat().st_mtime < _SRC.stat().st_mtime:
        cmd = [
            "gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC",
            str(_SRC), "-o", str(_LIB), "-lm",
        ]
        subprocess.run(cmd, check=True)
    return _LIB


_lib: ctypes.CDLL | None = None
c_void_p = ctypes.c_void_p


def lib() -> ctypes.CDLL:
    global _lib
    if _lib is not None:
        return _lib
    path = build()
    L = ctypes.CDLL(str(path))
    c_u64 = ctypes.c_uint64
    c_f32 = ctypes.c_float
    c_i32 = ctypes.c_int32
    c_u32 = ctypes.c_uint32
    c_void_p = ctypes.c_void_p

    L.pe_init.argtypes = []
    L.pe_init.restype = None
    L.pe_set_threads.argtypes = [ctypes.c_int]
    L.pe_set_threads.restype = None
    L.pe_threads.argtypes = []
    L.pe_threads.restype = ctypes.c_int
    L.pe_free.argtypes = [c_void_p]
    L.pe_free.restype = None

    L.pe_layers_run.argtypes = [c_u64, c_u64, ctypes.POINTER(c_void_p), ctypes.POINTER(c_u64)]
    L.pe_layers_run.restype = ctypes.c_int
    L.pe_norm_run.argtypes = [c_u64, c_u64, ctypes.POINTER(c_void_p), ctypes.POINTER(c_u64)]
    L.pe_norm_run.restype = ctypes.c_int
    L.pe_update_run.argtypes = [c_u64, c_u64, c_f32, c_f32, ctypes.POINTER(c_void_p), ctypes.POINTER(c_u64)]
    L.pe_update_run.restype = ctypes.c_int
    L.pe_select_run.argtypes = [c_u64, c_u64, c_u32, c_u32, ctypes.c_int, ctypes.POINTER(c_void_p), ctypes.POINTER(c_u64)]
    L.pe_select_run.restype = ctypes.c_int
    L.pe_specialists_run.argtypes = [c_u64, c_u64, ctypes.POINTER(c_void_p), ctypes.POINTER(c_u64)]
    L.pe_specialists_run.restype = ctypes.c_int
    L.pe_key_run.argtypes = [c_u64, c_u64, ctypes.c_char_p, c_u32, ctypes.POINTER(c_void_p), ctypes.POINTER(c_u64)]
    L.pe_key_run.restype = ctypes.c_int

    L.pe_init()
    _lib = L
    return L


def _take_bytes(L: ctypes.CDLL, ptr: c_void_p, nbytes: int) -> bytes:
    if not ptr.value:
        if nbytes == 0:
            return b""
        raise MemoryError("allocation C nulle")
    try:
        return ctypes.string_at(ptr.value, nbytes)
    finally:
        L.pe_free(ptr)


def layers(start: int, stop: int) -> bytes:
    L = lib()
    ptr = c_void_p()
    n = ctypes.c_uint64(0)
    rc = L.pe_layers_run(ctypes.c_uint64(start), ctypes.c_uint64(stop), ctypes.byref(ptr), ctypes.byref(n))
    if rc != 0:
        raise MemoryError(f"pe_layers_run rc={rc} n={stop - start}")
    return _take_bytes(L, ptr, int(n.value) * 4)


def norm(start: int, stop: int) -> bytes:
    L = lib()
    ptr = c_void_p()
    n = ctypes.c_uint64(0)
    rc = L.pe_norm_run(ctypes.c_uint64(start), ctypes.c_uint64(stop), ctypes.byref(ptr), ctypes.byref(n))
    if rc != 0:
        raise MemoryError(f"pe_norm_run rc={rc} n={stop - start}")
    return _take_bytes(L, ptr, int(n.value) * 512 * 4)


def update(start: int, stop: int, lr: float = 0.01, wd: float = 1e-4) -> bytes:
    L = lib()
    ptr = c_void_p()
    n = ctypes.c_uint64(0)
    rc = L.pe_update_run(
        ctypes.c_uint64(start), ctypes.c_uint64(stop), ctypes.c_float(lr), ctypes.c_float(wd),
        ctypes.byref(ptr), ctypes.byref(n),
    )
    if rc != 0:
        raise MemoryError(f"pe_update_run rc={rc} n={stop - start}")
    return _take_bytes(L, ptr, int(n.value) * 4)


def select(start_query: int, n_queries: int, candidates: int, topk: int, mode: int) -> bytes:
    L = lib()
    ptr = c_void_p()
    n = ctypes.c_uint64(0)
    rc = L.pe_select_run(
        ctypes.c_uint64(start_query), ctypes.c_uint64(n_queries), ctypes.c_uint32(candidates),
        ctypes.c_uint32(topk), ctypes.c_int(mode), ctypes.byref(ptr), ctypes.byref(n),
    )
    if rc != 0:
        raise MemoryError(f"pe_select_run rc={rc} n_queries={n_queries}")
    return _take_bytes(L, ptr, int(n.value) * 4)


def specialists(start: int, stop: int) -> bytes:
    L = lib()
    ptr = c_void_p()
    n = ctypes.c_uint64(0)
    rc = L.pe_specialists_run(ctypes.c_uint64(start), ctypes.c_uint64(stop), ctypes.byref(ptr), ctypes.byref(n))
    if rc != 0:
        raise MemoryError(f"pe_specialists_run rc={rc} n={stop - start}")
    return _take_bytes(L, ptr, int(n.value) * 99)


def key(start: int, stop: int, key_bytes: bytes) -> bytes:
    L = lib()
    ptr = c_void_p()
    n = ctypes.c_uint64(0)
    rc = L.pe_key_run(
        ctypes.c_uint64(start), ctypes.c_uint64(stop), key_bytes, ctypes.c_uint32(len(key_bytes)),
        ctypes.byref(ptr), ctypes.byref(n),
    )
    if rc != 0:
        raise MemoryError(f"pe_key_run rc={rc} n={stop - start}")
    return _take_bytes(L, ptr, int(n.value))

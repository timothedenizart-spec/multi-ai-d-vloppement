"""Écriture des parties en double tampon + prélecture asynchrone du paquet suivant.

- ``AsyncPartWriter`` : le thread principal calcule le paquet suivant pendant
  qu'un thread d'E/S écrit la partie précédente, calcule son SHA-256 et la
  pousse vers l'OS. La file d'attente est bornée (``max_inflight`` = 2), donc la
  RAM des sorties en vol est bornée à deux paquets.
- ``PayloadPrefetcher`` : quand la file contient des lots génériques picklés,
  un thread lit et décode le lot suivant pendant le calcul courant (double
  tampon : lot courant utilisé + lot suivant préparé). Un seul lot en vol.
"""
from __future__ import annotations

import hashlib
import os
import pickle
import queue
import threading
import uuid
from typing import Any


class WriteTicket:
    __slots__ = ("view", "path", "offset", "nbytes", "sha_hex", "done", "error", "hash_data")

    def __init__(self, data: Any, path: str, offset: int, hash_data: bool) -> None:
        mv = memoryview(data)
        if not mv.c_contiguous:
            mv = memoryview(bytes(data))
        self.view = mv
        self.path = path
        self.offset = int(offset)
        self.nbytes = mv.nbytes
        self.sha_hex = ""
        self.done = threading.Event()
        self.error: BaseException | None = None
        self.hash_data = hash_data


class _FlushBarrier:
    __slots__ = ("done", "error")

    def __init__(self) -> None:
        self.done = threading.Event()
        self.error: BaseException | None = None


class AsyncPartWriter:
    def __init__(self, parts_dir: str, rotate_bytes: int, *, max_inflight: int = 2, hash_data: bool = True) -> None:
        self.parts_dir = os.path.abspath(parts_dir)
        os.makedirs(self.parts_dir, exist_ok=True)
        self.rotate_bytes = int(rotate_bytes)
        self.hash_data = bool(hash_data)
        self._q: "queue.Queue[WriteTicket | None]" = queue.Queue(maxsize=max(1, int(max_inflight)))
        self._path: str | None = None
        self._planned_size = 0
        self._group_no = 0
        self.files_written: list[str] = []
        self._fh = None
        self._worker_error: BaseException | None = None
        self._thread = threading.Thread(target=self._loop, name="accel-part-writer", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        try:
            while True:
                t = self._q.get()
                if t is None:
                    self._q.task_done()
                    break
                if isinstance(t, _FlushBarrier):
                    try:
                        if self._fh is not None:
                            self._fh.flush()
                    except BaseException as exc:  # noqa: BLE001
                        t.error = exc
                        if self._worker_error is None:
                            self._worker_error = exc
                    finally:
                        t.done.set()
                        self._q.task_done()
                    continue
                try:
                    if self._fh is None or getattr(self, "_open_path", None) != t.path:
                        if self._fh is not None:
                            try:
                                self._fh.close()
                            except Exception:
                                pass
                        self._fh = open(t.path, "wb", buffering=1024 * 1024)
                        self._open_path = t.path
                    if t.hash_data:
                        t.sha_hex = hashlib.sha256(t.view).hexdigest()
                    self._fh.write(t.view)
                except BaseException as exc:  # noqa: BLE001
                    t.error = exc
                    if self._worker_error is None:
                        self._worker_error = exc
                finally:
                    # Libère la référence aux octets dès l'écriture achevée.
                    try:
                        t.view.release()
                    except Exception:
                        pass
                    t.view = None  # type: ignore[assignment]
                    t.done.set()
                    self._q.task_done()
        finally:
            if self._fh is not None:
                try:
                    self._fh.close()
                except Exception:
                    pass
                self._fh = None

    def reserve(self, nbytes: int) -> tuple[str, int]:
        """Réserve une plage (chemin, offset) dans la partie courante."""
        if self._path is None or self._planned_size >= self.rotate_bytes:
            self._group_no += 1
            name = f"part-{self._group_no:05d}-{uuid.uuid4().hex[:10]}.bin"
            self._path = os.path.join(self.parts_dir, name)
            self._planned_size = 0
            self.files_written.append(name)
        offset = self._planned_size
        self._planned_size += int(nbytes)
        return self._path, offset

    def submit(self, data: Any, *, path: str | None = None, offset: int | None = None,
               hash_data: bool | None = None) -> WriteTicket:
        """Réserve (chemin, offset) et met l'écriture en file ; bloque si 2 en vol."""
        nbytes = len(data)
        if path is None or offset is None:
            path, offset = self.reserve(nbytes)
        h = self.hash_data if hash_data is None else bool(hash_data)
        ticket = WriteTicket(data, path, int(offset), h)
        self._q.put(ticket)
        return ticket

    def submit_chunk(self, data: Any, path: str, offset: int) -> WriteTicket:
        """Écrit un bloc déjà haché côté appelant (une seule écriture groupée)."""
        ticket = WriteTicket(data, path, int(offset), False)
        self._q.put(ticket)
        return ticket

    def wait_tickets(self, tickets: list[WriteTicket]) -> None:
        for t in tickets:
            t.done.wait()
            if t.error is not None:
                raise IOError(f"écriture de partie échouée: {t.error!r}") from t.error
        if tickets:
            bar = _FlushBarrier()
            self._q.put(bar)
            bar.done.wait()
            if bar.error is not None:
                raise IOError(f"flush de partie échoué: {bar.error!r}") from bar.error

    def close(self) -> None:
        self._q.put(None)
        self._q.join()
        self._thread.join(timeout=5.0)


class InlinePartWriter:
    """Écriture synchrone (replace le thread d'E/S, même interface)."""

    def __init__(self, parts_dir: str, rotate_bytes: int, *, max_inflight: int = 2, hash_data: bool = True) -> None:
        self.parts_dir = os.path.abspath(parts_dir)
        os.makedirs(self.parts_dir, exist_ok=True)
        self.rotate_bytes = int(rotate_bytes)
        self.hash_data = bool(hash_data)
        self._path: str | None = None
        self._planned_size = 0
        self._group_no = 0
        self.files_written: list[str] = []
        self._fh = None

    def reserve(self, nbytes: int) -> tuple[str, int]:
        if self._path is None or self._planned_size >= self.rotate_bytes:
            if self._fh is not None:
                self._fh.flush()
                self._fh.close()
            self._group_no += 1
            name = f"part-{self._group_no:05d}-{uuid.uuid4().hex[:10]}.bin"
            self._path = os.path.join(self.parts_dir, name)
            self._planned_size = 0
            self.files_written.append(name)
            self._fh = open(self._path, "wb", buffering=1024 * 1024)
        offset = self._planned_size
        self._planned_size += int(nbytes)
        return self._path, offset

    def submit(self, data: Any, *, path: str | None = None, offset: int | None = None,
               hash_data: bool | None = None) -> WriteTicket:
        nbytes = len(data)
        if path is None or offset is None:
            path, offset = self.reserve(nbytes)
        h = self.hash_data if hash_data is None else bool(hash_data)
        ticket = WriteTicket(data, path, int(offset), h)
        mv = ticket.view
        if h:
            ticket.sha_hex = hashlib.sha256(mv).hexdigest()
        self._fh.write(mv)
        try:
            mv.release()
        except Exception:
            pass
        ticket.view = None  # type: ignore[assignment]
        ticket.done.set()
        return ticket

    def submit_chunk(self, data: Any, path: str, offset: int) -> WriteTicket:
        ticket = WriteTicket(data, path, int(offset), False)
        mv = ticket.view
        self._fh.write(mv)
        try:
            mv.release()
        except Exception:
            pass
        ticket.view = None  # type: ignore[assignment]
        ticket.done.set()
        return ticket

    def wait_tickets(self, tickets: list[WriteTicket]) -> None:
        for t in tickets:
            if t.error is not None:
                raise IOError(f"écriture de partie échouée: {t.error!r}") from t.error
        if self._fh is not None and tickets:
            self._fh.flush()

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            except Exception:
                pass
            self._fh = None


class PayloadPrefetcher:
    """Prélecture + dépicklage d'un lot en arrière-plan (1 seul en vol)."""

    def __init__(self, payload_path: str) -> None:
        self.payload_path = payload_path
        self._lock = threading.Lock()
        self._inflight: set[int] = set()
        self._ready: dict[int, Any] = {}
        self._threads: list[threading.Thread] = []

    def request(self, seq: int, offset: int, nbytes: int) -> None:
        with self._lock:
            if seq in self._inflight or seq in self._ready:
                return
            self._inflight.add(seq)
        t = threading.Thread(
            target=self._work, args=(int(seq), int(offset), int(nbytes)),
            name="accel-prefetch", daemon=True,
        )
        self._threads.append(t)
        t.start()

    def _work(self, seq: int, offset: int, nbytes: int) -> None:
        try:
            with open(self.payload_path, "rb") as f:
                f.seek(offset)
                raw = f.read(nbytes)
            obj = pickle.loads(raw)
            with self._lock:
                self._ready[seq] = obj
        except Exception:
            pass
        finally:
            with self._lock:
                self._inflight.discard(seq)

    def take(self, seq: int) -> Any:
        with self._lock:
            return self._ready.pop(int(seq), None)

    def join(self) -> None:
        for t in list(self._threads):
            t.join(timeout=5.0)
        self._threads = [t for t in self._threads if t.is_alive()]

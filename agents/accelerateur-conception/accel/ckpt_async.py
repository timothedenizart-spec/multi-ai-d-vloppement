"""Écriture de checkpoints asynchrone (deux emplacements en vol au maximum).

Le gros de l'écriture disque (et le remplacement atomique) sort du chemin
critique du pas d'entraînement. Les octets sont déjà sérialisés par l'appelant :
aucune donnée du modèle n'est modifiée, seul le moment du ``write`` change.
"""
from __future__ import annotations

import os
import queue
import threading


class CheckpointTicket:
    __slots__ = ("done", "error")

    def __init__(self) -> None:
        self.done = threading.Event()
        self.error: BaseException | None = None


class AsyncCheckpointWriter:
    def __init__(self, *, max_inflight: int = 2, fsync: bool = False) -> None:
        self._q: "queue.Queue[tuple[bytes, str, CheckpointTicket] | None]" = queue.Queue(
            maxsize=max(1, int(max_inflight))
        )
        self._fsync = bool(fsync)
        self._thread = threading.Thread(target=self._loop, name="accel-ckpt-writer", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                self._q.task_done()
                break
            data, path, ticket = item
            try:
                tmp = path + ".tmp"
                os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
                with open(tmp, "wb") as f:
                    f.write(data)
                    f.flush()
                    if self._fsync:
                        os.fsync(f.fileno())
                os.replace(tmp, path)
            except BaseException as exc:  # noqa: BLE001
                ticket.error = exc
            finally:
                ticket.done.set()
                self._q.task_done()

    def submit(self, data: bytes, path: str) -> CheckpointTicket:
        ticket = CheckpointTicket()
        self._q.put((data, path, ticket))
        return ticket

    def wait(self, ticket: CheckpointTicket) -> None:
        ticket.done.wait()
        if ticket.error is not None:
            raise IOError(f"écriture de checkpoint échouée: {ticket.error!r}") from ticket.error

    def close(self) -> None:
        self._q.put(None)
        self._q.join()
        self._thread.join(timeout=5.0)

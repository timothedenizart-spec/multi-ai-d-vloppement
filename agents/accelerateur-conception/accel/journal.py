"""File d'attente et index de parties dans UN journal binaire en ajout seul.

Remplace la base SQLite de ``agents/paquets-calcul/engine.py`` sans changer les
unités ni l'ordre :

- ``ENQ_RANGE`` : un intervalle contigu d'unités (petit descripteur en RAM) ;
- ``ENQ_PAYLOAD`` : un lot d'unités génériques picklées, écrit dans
  ``payload.bin`` ; la file ne réécrit JAMAIS le reste d'un lot (pas de
  ``pickle.dumps`` O(n²) comme la mise à jour SQLite du moteur de référence) ;
- ``PACKET`` : validation atomique d'un paquet : consommation des unités
  (``seq``, ``take``) + emplacement/empreinte SHA-256 de la partie écrite.

Chaque enregistrement porte un en-tête magique, une longueur et un CRC32. Au
redémarrage, le journal est relu séquentiellement ; une queue tronquée ou
corrompue est ignorée et tronquée au dernier enregistrement valide (même
sémantique que le rollback d'un lot non validé). Les validations de paquets
sont groupées en un seul ``write`` (journal par lots).
"""
from __future__ import annotations

import os
import pickle
import struct
import zlib
from collections import deque
from typing import Any

MAGIC = b"ACC1"
_HDR = struct.Struct("<4sBII")  # magic, type, len, crc32
T_ENQ_RANGE = 1
T_ENQ_PAYLOAD = 2
T_PACKET = 3

_ENQ_RANGE = struct.Struct("<QqqqQQ")  # seq, start, stop, step, n_units, bpu
_ENQ_PAYLOAD = struct.Struct("<QQQQQ")  # seq, offset, nbytes, n_units, bpu
_PACKET_HDR = struct.Struct("<QQQ32sIH")  # units, offset, nbytes, sha, n_consumed, path_len
_PAIR = struct.Struct("<QQ")


class JournalStore:
    def __init__(self, workdir: str, *, fsync_journal: bool = False) -> None:
        self.workdir = os.path.abspath(workdir)
        os.makedirs(self.workdir, exist_ok=True)
        self.journal_path = os.path.join(self.workdir, "queue.journal")
        self.payload_path = os.path.join(self.workdir, "payload.bin")
        self.pending: deque[dict[str, Any]] = deque()
        self.pending_units = 0
        self.parts: list[dict[str, Any]] = []
        self.parts_bytes = 0
        self._fsync = bool(fsync_journal)
        self._buf_parts: list[bytes] = []
        self._buf_bytes = 0
        self._max_seq = 0
        self._payload_cache_seq: int | None = None
        self._payload_cache_list: list[Any] | None = None
        self.prefetcher: Any = None
        self.corrupted = False
        self.corruption_detail = ""
        self._replay()
        # Position d'écriture des lots picklés (fin réelle du fichier).
        self._payload_end = os.path.getsize(self.payload_path) if os.path.exists(self.payload_path) else 0
        self._jf = open(self.journal_path, "ab", buffering=0)
        self._pf = open(self.payload_path, "ab", buffering=0)
        self._wal_bytes_written = 0
        self._journal_bytes = os.path.getsize(self.journal_path) if os.path.exists(self.journal_path) else 0

    # ------------------------------------------------------------------ #
    # Relecture / reprise
    # ------------------------------------------------------------------ #
    def _apply_record(self, typ: int, payload: bytes) -> None:
        if typ == T_ENQ_RANGE:
            seq, start, stop, step, n_units, bpu = _ENQ_RANGE.unpack_from(payload, 0)
            if int(step) <= 0 or int(n_units) < 0:
                raise ValueError(f"plage invalide dans le journal: step={step}, n_units={n_units}")
            if seq > self._max_seq:
                self._max_seq = seq
            row = {
                "seq": int(seq), "kind": "range", "start": int(start), "stop": int(stop),
                "step": int(step), "n_units": int(n_units), "bpu": int(bpu), "consumed": 0,
            }
            self.pending.append(row)
            self.pending_units += row["n_units"]
        elif typ == T_ENQ_PAYLOAD:
            seq, offset, nbytes, n_units, bpu = _ENQ_PAYLOAD.unpack_from(payload, 0)
            if seq > self._max_seq:
                self._max_seq = seq
            row = {
                "seq": int(seq), "kind": "payload", "offset": int(offset), "nbytes": int(nbytes),
                "n_units": int(n_units), "bpu": int(bpu), "consumed": 0,
            }
            self.pending.append(row)
            self.pending_units += row["n_units"]
        elif typ == T_PACKET:
            units, offset, nbytes, sha, n_consumed, path_len = _PACKET_HDR.unpack_from(payload, 0)
            off = _PACKET_HDR.size
            path = payload[off : off + path_len].decode("utf-8")
            off += path_len
            first_seq = None
            for _ in range(n_consumed):
                seq, take = _PAIR.unpack_from(payload, off)
                off += _PAIR.size
                if not self.pending:
                    raise ValueError("consommation sur file vide")
                row = self.pending[0]
                if row["seq"] != seq:
                    raise ValueError("consommation hors tête de file")
                take = int(take)
                if take <= 0 or take > row["n_units"]:
                    raise ValueError("take invalide")
                if first_seq is None:
                    first_seq = int(seq)
                self._consume_row(row, take)
            self.parts.append({
                "seq": first_seq if first_seq is not None else 0,
                "n_units": int(units), "path": path, "offset": int(offset),
                "nbytes": int(nbytes), "sha256": bytes(sha).hex(),
            })
            self.parts_bytes += int(nbytes)
        else:
            raise ValueError(f"type d'enregistrement inconnu: {typ}")

    def _consume_row(self, row: dict[str, Any], take: int) -> None:
        if row["kind"] == "range":
            row["start"] = int(row["start"]) + take * int(row["step"])
        else:
            row["consumed"] = int(row["consumed"]) + take
        row["n_units"] -= take
        self.pending_units -= take
        if row["n_units"] == 0:
            self.pending.popleft()
            if self._payload_cache_seq == row["seq"]:
                self._payload_cache_seq = None
                self._payload_cache_list = None

    @staticmethod
    def _valid_record_after(f, start_offset: int) -> bool:
        """Vrai si un enregistrement valide (magic + CRC32) existe après offset."""
        try:
            f.seek(int(start_offset))
            blob = f.read()
        except OSError:
            return False
        pos = 0
        while True:
            j = blob.find(MAGIC, pos)
            if j < 0:
                return False
            if j + _HDR.size <= len(blob):
                magic, typ, length, crc = _HDR.unpack_from(blob, j)
                end = j + _HDR.size + length
                if (typ in (T_ENQ_RANGE, T_ENQ_PAYLOAD, T_PACKET)
                        and length <= (1 << 30) and end <= len(blob)):
                    payload = blob[j + _HDR.size:end]
                    if (zlib.crc32(payload) & 0xFFFFFFFF) == crc:
                        return True
            pos = j + 1

    def _replay(self) -> None:
        if not os.path.exists(self.journal_path):
            return
        size = os.path.getsize(self.journal_path)
        valid_end = 0
        with open(self.journal_path, "rb") as f:
            while True:
                rec_start = f.tell()
                hdr = f.read(_HDR.size)
                if len(hdr) < _HDR.size:
                    break
                magic, typ, length, crc = _HDR.unpack(hdr)
                if magic != MAGIC or length > (1 << 30):
                    if self._valid_record_after(f, rec_start + 1):
                        self.corrupted = True
                        self.corruption_detail = f"en-tête invalide à {rec_start}"
                    break
                payload = f.read(length)
                if len(payload) < length:
                    break
                if (zlib.crc32(payload) & 0xFFFFFFFF) != crc:
                    if self._valid_record_after(f, f.tell()):
                        self.corrupted = True
                        self.corruption_detail = f"CRC32 invalide à {rec_start}"
                    break
                snap_pending = len(self.pending)
                snap_units = self.pending_units
                snap_parts = len(self.parts)
                snap_bytes = self.parts_bytes
                try:
                    self._apply_record(typ, payload)
                except Exception:
                    # Enregistrement incohérent : on s'arrête avant lui.
                    while len(self.pending) > snap_pending:
                        self.pending.pop()
                    del self.parts[snap_parts:]
                    self.pending_units = snap_units
                    self.parts_bytes = snap_bytes
                    if self._valid_record_after(f, f.tell()):
                        self.corrupted = True
                        self.corruption_detail = f"enregistrement incohérent à {rec_start}"
                    break
                valid_end = f.tell()
        if valid_end != size:
            # Queue non validée / tronquée : on la retire pour un ajout propre.
            with open(self.journal_path, "r+b") as f:
                f.truncate(valid_end)
        self._jfsize_base = valid_end
        # L'index max_seq couvre aussi les parties déjà validées.
        if self.parts:
            self._max_seq = max(self._max_seq, max(int(p.get("seq", 0)) for p in self.parts))
        self._parts_bytes_replayed = self.parts_bytes

    # ------------------------------------------------------------------ #
    # Écriture groupée des enregistrements
    # ------------------------------------------------------------------ #
    def _alloc_seq(self) -> int:
        self._max_seq += 1
        return self._max_seq

    def _push_record(self, typ: int, payload: bytes) -> None:
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        rec = _HDR.pack(MAGIC, typ, len(payload), crc) + payload
        self._buf_parts.append(rec)
        self._buf_bytes += len(rec)

    def add_range_row(self, start: int, stop: int, step: int, n_units: int, bpu: int) -> dict[str, Any]:
        if int(step) <= 0:
            raise ValueError(f"plage à pas négatif ou nul refusée: step={step}")
        if int(n_units) < 0:
            raise ValueError(f"nombre d'unités négatif refusé: {n_units}")
        seq = self._alloc_seq()
        payload = _ENQ_RANGE.pack(seq, int(start), int(stop), int(step), int(n_units), int(bpu))
        self._push_record(T_ENQ_RANGE, payload)
        row = {
            "seq": seq, "kind": "range", "start": int(start), "stop": int(stop),
            "step": int(step), "n_units": int(n_units), "bpu": int(bpu), "consumed": 0,
        }
        self.pending.append(row)
        self.pending_units += int(n_units)
        return row

    def add_payload_chunks(self, chunks: list[list[Any]], bpu: int) -> int:
        """Écrit tous les lots picklés en UN write puis ajoute les descripteurs."""
        if not chunks:
            return 0
        blob = bytearray()
        metas: list[tuple[int, int, int]] = []
        base = self._payload_end
        for chunk in chunks:
            raw = pickle.dumps(chunk, protocol=pickle.HIGHEST_PROTOCOL)
            metas.append((base + len(blob), len(raw), len(chunk)))
            blob += raw
        if blob:
            self._pf.write(blob)
            self._payload_end += len(blob)
        total = 0
        for offset, nbytes, n_units in metas:
            seq = self._alloc_seq()
            payload = _ENQ_PAYLOAD.pack(seq, offset, nbytes, n_units, int(bpu))
            self._push_record(T_ENQ_PAYLOAD, payload)
            row = {
                "seq": seq, "kind": "payload", "offset": int(offset), "nbytes": int(nbytes),
                "n_units": int(n_units), "bpu": int(bpu), "consumed": 0,
            }
            self.pending.append(row)
            self.pending_units += int(n_units)
            total += int(n_units)
        return total

    def abort_buffer(self) -> None:
        """Jette les enregistrements non encore écrits (échec d'un lot)."""
        self._buf_parts.clear()
        self._buf_bytes = 0

    def commit(self) -> None:
        if not self._buf_parts:
            return
        data = b"".join(self._buf_parts)
        self._jf.write(data)
        self._journal_bytes += len(data)
        self._wal_bytes_written += len(data)
        if self._fsync:
            os.fsync(self._jf.fileno())
        self._buf_parts.clear()
        self._buf_bytes = 0
        # Le journal a été tronqué au dernier enregistrement valide puis complété
        # par de nouveaux enregistrements valides : la corruption est réparée.
        self.corrupted = False
        self.corruption_detail = ""

    # ------------------------------------------------------------------ #
    # Lecture d'un paquet (sans mutation : un MemoryError peut réessayer)
    # ------------------------------------------------------------------ #
    def read_payload_bytes(self, row: dict[str, Any]) -> bytes:
        with open(self.payload_path, "rb") as f:
            f.seek(int(row["offset"]))
            return f.read(int(row["nbytes"]))

    def payload_list(self, row: dict[str, Any]) -> list[Any]:
        seq = int(row["seq"])
        if self._payload_cache_seq != seq:
            lst = None
            if self.prefetcher is not None:
                lst = self.prefetcher.take(seq)
            if lst is None:
                raw = self.read_payload_bytes(row)
                lst = pickle.loads(raw)
            self._payload_cache_seq = seq
            self._payload_cache_list = lst
        return self._payload_cache_list  # type: ignore[return-value]

    def clear_payload_cache(self) -> None:
        self._payload_cache_seq = None
        self._payload_cache_list = None

    def plan_packet(self, need: int) -> tuple[Any, list[dict[str, Any]], int]:
        consumed: list[dict[str, Any]] = []
        pieces: list[Any] = []
        kind0: str | None = None
        remaining = int(need)
        first = None  # (start, stop, step)
        contiguous = True
        for row in self.pending:
            if remaining <= 0:
                break
            row_kind = row["kind"]
            if kind0 is None:
                kind0 = row_kind
                if row_kind == "range":
                    first = (int(row["start"]), int(row["start"]), int(row["step"]))
            if row_kind != kind0:
                raise RuntimeError("file mélangeant range et payload dans un même paquet")
            take = min(int(row["n_units"]), remaining)
            if row_kind == "range":
                start = int(row["start"])
                step = int(row["step"])
                if first is None:
                    first = (start, start, step)
                if start != first[1] or step != first[2]:
                    contiguous = False
                else:
                    first = (first[0], start + take * step, step)
            else:
                lst = self.payload_list(row)
                off = int(row["consumed"])
                pieces.extend(lst[off : off + take])
            consumed.append({"seq": int(row["seq"]), "take": take, "kind": row_kind})
            remaining -= take
            if remaining <= 0:
                break
        got = int(need) - remaining
        if got <= 0 or not consumed:
            return None, consumed, 0
        if kind0 == "range":
            if not contiguous or first is None:
                # Rare : intervalles non contigus. On matérialise la liste
                # exactement dans l'ordre, sans changer l'ordre des unités.
                units_obj: Any = []
                for item in consumed:
                    row = self._find_row(item["seq"])
                    if row is None:
                        raise RuntimeError("file incohérente")
                    start = int(row["start"])
                    step = int(row["step"])
                    units_obj.extend(range(start, start + item["take"] * step, step))
            else:
                start, stop, step = first
                units_obj = range(start, stop, step)
        else:
            units_obj = pieces
        return units_obj, consumed, got

    def _find_row(self, seq: int) -> dict[str, Any] | None:
        for row in self.pending:
            if row["seq"] == seq:
                return row
        return None

    # ------------------------------------------------------------------ #
    # Validation d'un paquet (mutation en mémoire + enregistrement différé)
    # ------------------------------------------------------------------ #
    def apply_packet(self, consumed: list[dict[str, Any]]) -> None:
        for item in consumed:
            if not self.pending:
                raise RuntimeError("file vide pendant apply_packet")
            row = self.pending[0]
            if row["seq"] != item["seq"]:
                raise RuntimeError("consommation hors tête de file")
            take = int(item["take"])
            if take <= 0 or take > row["n_units"]:
                raise RuntimeError("take invalide pendant apply_packet")
            self._consume_row(row, take)

    def add_packet_record(
        self,
        consumed: list[dict[str, Any]],
        packet_units: int,
        part_path: str,
        part_offset: int,
        nbytes: int,
        sha_hex: str,
    ) -> None:
        path_b = part_path.encode("utf-8")
        sha_b = bytes.fromhex(sha_hex)
        if len(sha_b) != 32:
            raise ValueError("sha256 invalide")
        first_seq = int(consumed[0]["seq"]) if consumed else 0
        payload = bytearray()
        payload += _PACKET_HDR.pack(
            int(packet_units), int(part_offset), int(nbytes), sha_b, len(consumed), len(path_b)
        )
        payload += path_b
        for item in consumed:
            payload += _PAIR.pack(int(item["seq"]), int(item["take"]))
        self._push_record(T_PACKET, bytes(payload))
        self.parts.append({
            "seq": first_seq, "n_units": int(packet_units), "path": part_path,
            "offset": int(part_offset), "nbytes": int(nbytes), "sha256": sha_hex,
        })
        self.parts_bytes += int(nbytes)

    # ------------------------------------------------------------------ #
    # État disque / fermeture
    # ------------------------------------------------------------------ #
    def disk_bytes(self) -> int:
        """Taille disque de la file, suivie en mémoire (zéro appel stat)."""
        return int(self._journal_bytes) + int(self._payload_end) + int(self._buf_bytes)

    def close(self) -> None:
        try:
            self.commit()
        except Exception:
            pass
        for fh in (getattr(self, "_jf", None), getattr(self, "_pf", None)):
            if fh is not None:
                try:
                    fh.close()
                except Exception:
                    pass

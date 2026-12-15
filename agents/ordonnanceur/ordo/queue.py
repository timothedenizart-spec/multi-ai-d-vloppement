"""File de tâches sur disque (SQLite WAL). États : ready -> waiting -> running -> done.

ready   : tâche planifiée, entrée sur disque dans la base, payload pas encore produit.
waiting : payload (bloc de poids) écrit sur disque, en attente d'une place d'exécution.
running : lue depuis le disque et en cours de calcul dans un worker.
done    : résultat écrit sur disque.
"""
import os
import sqlite3
import time

STATES = ("ready", "waiting", "running", "done")


class TaskQueue:
    def __init__(self, db_path):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path, timeout=30.0)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA temp_store=MEMORY")
        self.conn.execute("PRAGMA busy_timeout=30000")
        self._init_schema()
        self.counts = {s: 0 for s in STATES}
        self.waiting_bytes = 0
        self.refresh_counts()

    def _init_schema(self):
        cur = self.conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                seq INTEGER NOT NULL,
                layer INTEGER NOT NULL,
                block INTEGER NOT NULL,
                count INTEGER NOT NULL,
                state TEXT NOT NULL,
                payload_path TEXT,
                payload_bytes INTEGER DEFAULT 0,
                result_path TEXT,
                result_bytes INTEGER DEFAULT 0,
                created REAL,
                prepared REAL,
                started REAL,
                finished REAL,
                worker_pid INTEGER,
                attempts INTEGER DEFAULT 0
            )
            """
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_state_seq ON tasks(state, seq)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_layer ON tasks(layer)")
        cur.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
        self.conn.commit()

    # ---- meta -----------------------------------------------------------
    def get_meta(self, key, default=None):
        row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else default

    def set_meta(self, key, value):
        self.conn.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, str(value)),
        )
        self.conn.commit()

    # ---- compteurs ------------------------------------------------------
    def refresh_counts(self):
        self.counts = {s: 0 for s in STATES}
        self.waiting_bytes = 0
        cur = self.conn.execute(
            "SELECT state, COUNT(*), COALESCE(SUM(payload_bytes),0) FROM tasks GROUP BY state"
        )
        for st, n, b in cur.fetchall():
            if st in self.counts:
                self.counts[st] = n
            if st == "waiting":
                self.waiting_bytes = b

    def total_tasks(self):
        return sum(self.counts.values())

    # ---- création / reprise --------------------------------------------
    def create_tasks(self, layers, width, block):
        now = time.time()
        rows = []
        blocks_per_layer = (width + block - 1) // block
        seq = 0
        for layer in range(layers):
            for b in range(blocks_per_layer):
                start = b * block
                cnt = min(block, width - start)
                rows.append((seq, layer, b, cnt, "ready", now))
                seq += 1
        self.conn.executemany(
            "INSERT INTO tasks(seq, layer, block, count, state, created) VALUES(?,?,?,?,?,?)",
            rows,
        )
        self.conn.commit()
        self.counts = {s: 0 for s in STATES}
        self.counts["ready"] = len(rows)
        self.waiting_bytes = 0
        return len(rows)

    def recover(self):
        """Après arrêt brutal : running -> waiting (payload intact) sinon ready."""
        cur = self.conn.execute("SELECT id, state, payload_path FROM tasks")
        rows = cur.fetchall()
        restored_waiting = 0
        restored_ready = 0
        removed_running = 0
        upd_waiting = []
        upd_ready = []
        for tid, state, ppath in rows:
            if state == "running":
                removed_running += 1
                if ppath and os.path.exists(ppath):
                    upd_waiting.append((tid,))
                    restored_waiting += 1
                else:
                    upd_ready.append((tid,))
                    restored_ready += 1
        if upd_waiting:
            self.conn.executemany(
                "UPDATE tasks SET state='waiting', worker_pid=NULL, started=NULL WHERE id=?",
                upd_waiting,
            )
        if upd_ready:
            self.conn.executemany(
                "UPDATE tasks SET state='ready', payload_path=NULL, payload_bytes=0, "
                "worker_pid=NULL, started=NULL WHERE id=?",
                upd_ready,
            )
        self.conn.commit()
        self.refresh_counts()
        return {
            "requeued_running": removed_running,
            "restored_waiting": restored_waiting,
            "restored_ready": restored_ready,
        }

    # ---- producteur : ready -> waiting ---------------------------------
    def next_ready(self, limit):
        cur = self.conn.execute(
            "SELECT id, layer, block, count FROM tasks WHERE state='ready' ORDER BY seq LIMIT ?",
            (limit,),
        )
        return cur.fetchall()

    def mark_waiting_batch(self, items):
        # items: list of (id, payload_path, payload_bytes, ts)
        if not items:
            return
        for tid, ppath, nbytes, ts in items:
            self.conn.execute(
                "UPDATE tasks SET state='waiting', payload_path=?, payload_bytes=?, prepared=? "
                "WHERE id=? AND state='ready'",
                (ppath, nbytes, ts, tid),
            )
            self.counts["ready"] -= 1
            self.counts["waiting"] += 1
            self.waiting_bytes += nbytes
        self.conn.commit()

    # ---- répartiteur : waiting -> running ------------------------------
    def pop_waiting(self, limit, worker_pid, ts):
        cur = self.conn.execute(
            "SELECT id, layer, block, count, payload_path, payload_bytes FROM tasks "
            "WHERE state='waiting' ORDER BY seq LIMIT ?",
            (limit,),
        )
        rows = cur.fetchall()
        if not rows:
            return []
        ids = [r[0] for r in rows]
        qs = ",".join("?" for _ in ids)
        self.conn.execute(
            f"UPDATE tasks SET state='running', started=?, worker_pid=?, attempts=attempts+1 "
            f"WHERE id IN ({qs})",
            [ts, worker_pid] + ids,
        )
        self.conn.commit()
        for r in rows:
            self.counts["waiting"] -= 1
            self.counts["running"] += 1
            self.waiting_bytes -= r[5]
        return [
            {
                "id": r[0],
                "layer": r[1],
                "block": r[2],
                "count": r[3],
                "payload_path": r[4],
                "payload_bytes": r[5],
            }
            for r in rows
        ]

    # ---- fin : running -> done -----------------------------------------
    def mark_done_batch(self, rows, ts):
        # rows: list of (id, result_path, result_bytes)
        if not rows:
            return
        self.conn.executemany(
            "UPDATE tasks SET state='done', result_path=?, result_bytes=?, finished=? WHERE id=?",
            [(rp, rb, ts, tid) for tid, rp, rb in rows],
        )
        self.conn.commit()
        self.counts["running"] -= len(rows)
        self.counts["done"] += len(rows)

    # ---- échec / arrêt d'un worker : running -> waiting ----------------
    def requeue_ids(self, ids):
        if not ids:
            return
        qs = ",".join("?" for _ in ids)
        cur = self.conn.execute(
            f"SELECT id, payload_bytes FROM tasks WHERE id IN ({qs}) AND state='running'", ids
        )
        rows = cur.fetchall()
        self.conn.execute(
            f"UPDATE tasks SET state='waiting', worker_pid=NULL, started=NULL WHERE id IN ({qs})",
            ids,
        )
        self.conn.commit()
        for _, pb in rows:
            self.counts["running"] -= 1
            self.counts["waiting"] += 1
            self.waiting_bytes += pb

    # ---- finalisation ---------------------------------------------------
    def done_rows_in_seq(self):
        cur = self.conn.execute(
            "SELECT id, seq, layer, block, count, result_path FROM tasks "
            "WHERE state='done' ORDER BY seq"
        )
        return cur.fetchall()

    def all_tasks_rows(self):
        cur = self.conn.execute("SELECT id, state, payload_path, result_path FROM tasks")
        return cur.fetchall()

    def pending_by_layer(self):
        cur = self.conn.execute(
            "SELECT layer, COUNT(*) FROM tasks WHERE state != 'done' GROUP BY layer"
        )
        return {layer: n for layer, n in cur.fetchall()}

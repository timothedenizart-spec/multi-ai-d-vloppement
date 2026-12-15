"""Boucle de régulation : ajuste concurrence, taille des lots, pauses selon les ressources.

Budget cible = safety_fraction * plafond mesuré (6,21 Gio). La régulation utilise :
- le RSS agrégé de l'arbre de processus (parent + workers),
- la RAM système réellement disponible (MemAvailable),
- l'occupation CPU,
- l'espace disque.
"""
from dataclasses import asdict, dataclass


@dataclass
class RegSnapshot:
    concurrency: int = 1
    batch_tasks: int = 1
    paused: bool = False
    throttle_ms: int = 0
    pressure: str = "low"
    reason: str = "init"
    budget_bytes: int = 0
    high_watermark_bytes: int = 0
    tree_rss: int = 0
    mem_available: int = 0
    cpu_busy_pct: float = 0.0


class Regulator:
    def __init__(
        self,
        ceiling_bytes,
        safety_fraction=0.80,
        max_workers=4,
        max_batch_tasks=16,
        min_batch_tasks=1,
        worker_base_bytes=90 * 2**20,
        per_task_bytes=5 * 2**20,
        main_reserve_bytes=150 * 2**20,
        system_reserve_bytes=int(3.2 * 2**30),
        system_pause_bytes=int(2.6 * 2**30),
        cpu_high_pct=85.0,
        cpu_low_pct=60.0,
        adapt_interval=0.30,
        grow_interval=0.40,
    ):
        self.ceiling_bytes = int(ceiling_bytes)
        self.safety_fraction = safety_fraction
        self.budget_bytes = int(ceiling_bytes * safety_fraction)
        self.high_watermark_bytes = int(self.budget_bytes * 0.85)
        self.low_watermark_bytes = int(self.budget_bytes * 0.55)
        self.max_workers = max(1, int(max_workers))
        self.max_batch_tasks = max(1, int(max_batch_tasks))
        self.min_batch_tasks = max(1, int(min_batch_tasks))
        self.worker_base_bytes = int(worker_base_bytes)
        self.per_task_bytes = int(per_task_bytes)
        self.main_reserve_bytes = int(main_reserve_bytes)
        self.system_reserve_bytes = int(system_reserve_bytes)
        self.system_pause_bytes = int(system_pause_bytes)
        self.cpu_high_pct = cpu_high_pct
        self.cpu_low_pct = cpu_low_pct
        self.adapt_interval = adapt_interval
        self.grow_interval = grow_interval

        self.concurrency = 1
        self.batch_tasks = 1
        self.paused = False
        self.throttle_ms = 0
        self.pressure = "low"
        self.reason = "init"
        self._last_shrink = 0.0
        self._last_grow = 0.0
        self._last_cpu_shrink = 0.0
        self.events = []
        self.state_since = None

    # ---- estimations ----------------------------------------------------
    def worker_cost(self, batch_tasks):
        return self.worker_base_bytes + batch_tasks * self.per_task_bytes

    def projected_rss(self, sample, concurrency, batch_tasks):
        main = sample["main_rss"] if sample else 0
        return main + self.main_reserve_bytes + concurrency * self.worker_cost(batch_tasks)

    def can_add_worker(self, sample, n_workers_total, batch_tasks):
        if self.projected_rss(sample, n_workers_total, batch_tasks) > self.budget_bytes:
            return False
        need = n_workers_total * self.worker_cost(batch_tasks)
        if sample["mem_available"] - need < self.system_reserve_bytes:
            return False
        return True

    def _event(self, now, field_name, old, new, reason, sample):
        self.events.append(
            {
                "t": now,
                "field": field_name,
                "old": old,
                "new": new,
                "reason": reason,
                "pressure": self.pressure,
                "mem_available": sample["mem_available"],
                "tree_rss": sample["tree_rss"],
                "cpu_busy_pct": round(sample["cpu_busy_pct"], 1),
            }
        )

    def update(self, sample, now):
        tree = sample["tree_rss"]
        mem_av = sample["mem_available"]
        cpu = sample["cpu_busy_pct"]

        # ---- niveau de pression ----------------------------------------
        external_pause = mem_av < self.system_pause_bytes
        external_pressure = mem_av < self.system_reserve_bytes
        own_pause = (tree + self.main_reserve_bytes + self.worker_cost(1)) > self.budget_bytes
        own_pressure = (
            tree > self.high_watermark_bytes
            or self.projected_rss(sample, max(1, self.concurrency), self.batch_tasks)
            > self.budget_bytes
        )
        if own_pause:
            own_pressure = True
        cpu_pressure = cpu > self.cpu_high_pct

        old_state = (self.concurrency, self.batch_tasks, self.paused, self.throttle_ms)
        if external_pause or own_pause:
            self.pressure = "high"
            self.paused = True
            self.reason = "own_mem_pause" if own_pause else "external_mem_pause"
        elif external_pressure or own_pressure:
            self.pressure = "high"
            self.paused = False
            self.reason = "own_mem_pressure" if own_pressure else "external_mem_pressure"
        elif cpu_pressure:
            self.pressure = "cpu"
            self.paused = False
            self.reason = "cpu_pressure"
        else:
            self.pressure = "low"
            self.paused = False
            self.reason = "ok"

        # ---- freinage (immédiat à la première pression) ----------------
        shrinking = False
        if self.pressure == "high":
            if now - self._last_shrink >= self.adapt_interval or (
                self.concurrency == self.max_workers and self.batch_tasks == self.max_batch_tasks
            ):
                shrinking = True
            if shrinking:
                new_b = max(self.min_batch_tasks, self.batch_tasks // 2)
                if new_b != self.batch_tasks:
                    self._event(now, "batch_tasks", self.batch_tasks, new_b, self.reason, sample)
                    self.batch_tasks = new_b
                new_c = max(1, self.concurrency - 1)
                if new_c != self.concurrency:
                    self._event(now, "concurrency", self.concurrency, new_c, self.reason, sample)
                    self.concurrency = new_c
                new_th = min(500, max(50, self.throttle_ms * 2))
                if new_th != self.throttle_ms:
                    self.throttle_ms = new_th
                self._last_shrink = now
        elif self.pressure == "cpu":
            if now - self._last_cpu_shrink >= self.adapt_interval:
                new_c = max(1, self.concurrency - 1)
                if new_c != self.concurrency:
                    self._event(now, "concurrency", self.concurrency, new_c, self.reason, sample)
                    self.concurrency = new_c
                new_th = min(100, self.throttle_ms + 10)
                if new_th != self.throttle_ms:
                    self.throttle_ms = new_th
                self._last_cpu_shrink = now
        else:
            # ressources revenues : on remet le throttle à zéro
            if self.throttle_ms != 0:
                self._event(now, "throttle_ms", self.throttle_ms, 0, "recover", sample)
                self.throttle_ms = 0
            if now - self._last_grow >= self.grow_interval:
                grew = False
                # croissance du lot si la marge mémoire le permet
                if self.batch_tasks < self.max_batch_tasks:
                    nb = min(self.max_batch_tasks, self.batch_tasks * 2)
                    if (
                        self.projected_rss(sample, self.concurrency, nb) <= self.budget_bytes
                        and cpu < self.cpu_high_pct
                        and sample["mem_available"]
                        - self.concurrency * self.worker_cost(nb)
                        >= self.system_reserve_bytes
                    ):
                        self._event(now, "batch_tasks", self.batch_tasks, nb, "grow", sample)
                        self.batch_tasks = nb
                        grew = True
                # croissance de la concurrence si CPU et mémoire le permettent
                if self.concurrency < self.max_workers and cpu < self.cpu_low_pct:
                    if self.can_add_worker(sample, self.concurrency + 1, self.batch_tasks):
                        new_c = self.concurrency + 1
                        self._event(now, "concurrency", self.concurrency, new_c, "grow", sample)
                        self.concurrency = new_c
                        grew = True
                    else:
                        self.reason = "mem_limit_workers"
                if grew:
                    self._last_grow = now

        # ---- plafonds durs mémoire -------------------------------------
        # Ne jamais laisser la projection dépasser le budget.
        while self.concurrency > 1 and self.projected_rss(
            sample, self.concurrency, self.batch_tasks
        ) > self.budget_bytes:
            new_c = self.concurrency - 1
            self._event(now, "concurrency", self.concurrency, new_c, "budget_cap", sample)
            self.concurrency = new_c
        while self.batch_tasks > self.min_batch_tasks and self.projected_rss(
            sample, self.concurrency, self.batch_tasks
        ) > self.budget_bytes:
            new_b = max(self.min_batch_tasks, self.batch_tasks // 2)
            self._event(now, "batch_tasks", self.batch_tasks, new_b, "budget_cap", sample)
            self.batch_tasks = new_b

        # ---- pause : pas de nouvelle tâche si mémoire système trop basse
        if self.paused:
            self.throttle_ms = max(self.throttle_ms, 200)

        return asdict(RegSnapshot(
            concurrency=self.concurrency,
            batch_tasks=self.batch_tasks,
            paused=self.paused,
            throttle_ms=self.throttle_ms,
            pressure=self.pressure,
            reason=self.reason,
            budget_bytes=self.budget_bytes,
            high_watermark_bytes=self.high_watermark_bytes,
            tree_rss=tree,
            mem_available=mem_av,
            cpu_busy_pct=cpu,
        ))

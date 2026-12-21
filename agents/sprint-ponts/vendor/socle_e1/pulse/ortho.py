"""Module 4/6 — anti catastrophic forgetting: orthogonal subspaces + replay.

Two protections:

* ``OrthoSubspaces`` — each task gets its own orthonormal block, built by
  Gram-Schmidt against every block taken before it. A new task therefore writes
  only in directions the previous tasks never used. ``project_out`` removes the
  components of a vector that belong to already locked subspaces.
* ``ReplayBuffer`` — bounded, deterministic storage of past examples, replayed
  with the current batch.

The pair is measured on 6 chained toy tasks in experiment E2.
"""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["gram_schmidt", "OrthoSubspaces", "ReplayBuffer"]


def gram_schmidt(vectors: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Orthonormal rows from the rows of ``vectors`` (two passes, stable).

    Degenerate directions (already spanned) are replaced by zeros, so the
    result never contains NaN.
    """
    if vectors.dim() != 2:
        raise ValueError("gram_schmidt expects a 2D tensor (rows = vectors)")
    basis: list[torch.Tensor] = []
    for row in vectors:
        v = row.clone()
        for _ in range(2):  # re-orthogonalisation pass
            for b in basis:
                v = v - torch.dot(v, b) * b
        norm = float(v.norm())
        # relative threshold: a direction already spanned has a residual near 0
        keep = norm > eps * max(float(row.norm()), 1.0)
        basis.append(v / norm if keep else torch.zeros_like(v))
    return torch.stack(basis, dim=0)


class OrthoSubspaces(nn.Module):
    """Disjoint orthonormal blocks, one per task, orthogonalised against the past."""

    def __init__(self, d_model: int = 32, n_subspaces: int = 4, seed: int = 0):
        super().__init__()
        if d_model < 1 or n_subspaces < 1:
            raise ValueError("d_model and n_subspaces must be positive")
        if d_model % n_subspaces != 0:
            raise ValueError("d_model must be divisible by n_subspaces")
        self.d_model = d_model
        self.n_subspaces = n_subspaces
        self.block = d_model // n_subspaces
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        raw = torch.randn(d_model, d_model, generator=generator)
        # Gram-Schmidt once: every next block is orthogonal to the previous ones
        q = gram_schmidt(raw)
        self.register_buffer("basis", q.view(n_subspaces, self.block, d_model))
        self._locked: list[int] = []

    # -- acquisition -------------------------------------------------------
    def acquire(self) -> int:
        """Lock the next free subspace and return its index."""
        if len(self._locked) >= self.n_subspaces:
            raise RuntimeError("all subspaces are already locked")
        index = len(self._locked)
        self._locked.append(index)
        return index

    def lock(self, k: int) -> None:
        if not 0 <= k < self.n_subspaces:
            raise IndexError(f"subspace {k} out of range")
        if k not in self._locked:
            self._locked.append(k)

    @property
    def locked(self) -> list[int]:
        return list(self._locked)

    def subspace(self, k: int) -> torch.Tensor:
        return self.basis[k]

    # -- geometry ----------------------------------------------------------
    def overlap(self, i: int, j: int) -> float:
        """Largest singular value between two blocks (0 = disjoint, 1 = same)."""
        cross = self.basis[i] @ self.basis[j].transpose(0, 1)
        return float(torch.linalg.svdvals(cross).max())

    def project_out(self, x: torch.Tensor, n_locked: int | None = None) -> torch.Tensor:
        """Remove the components of ``x`` that belong to locked subspaces.

        ``x`` can be (d,) or (B, d). ``n_locked`` overrides the locked list.
        """
        count = len(self._locked) if n_locked is None else int(n_locked)
        if count <= 0:
            return x
        rows = torch.cat([self.basis[k] for k in self._locked[:count]], dim=0)
        coeffs = x @ rows.transpose(0, 1)  # (..., n_rows)
        return x - coeffs @ rows

    def orthogonalize(self, v: torch.Tensor) -> torch.Tensor:
        """Unit vector orthogonal to every locked subspace (Gram-Schmidt)."""
        out = self.project_out(v).detach()
        norm = out.norm()
        return out / norm if float(norm) > 1e-8 else out


class ReplayBuffer:
    """Bounded circular buffer of past examples, sampled deterministically."""

    def __init__(self, capacity: int = 32, d_model: int = 32):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = int(capacity)
        self.d_model = int(d_model)
        self._x: list[torch.Tensor] = []
        self._y: list[int] = []
        self._task: list[int] = []
        self._cursor = 0

    def __len__(self) -> int:
        return len(self._x)

    def add(self, x: torch.Tensor, y: int | torch.Tensor, task_id: int = 0) -> None:
        x = x.detach().reshape(-1, self.d_model)
        y = torch.as_tensor(y).detach().reshape(-1)
        if x.shape[0] != y.shape[0]:
            raise ValueError("x and y must have the same number of rows")
        for row, target in zip(x, y):
            item = (row.clone(), int(target), int(task_id))
            if len(self._x) < self.capacity:
                self._x.append(item[0])
                self._y.append(item[1])
                self._task.append(item[2])
            else:
                self._x[self._cursor] = item[0]
                self._y[self._cursor] = item[1]
                self._task[self._cursor] = item[2]
                self._cursor = (self._cursor + 1) % self.capacity

    def sample(self, n: int, seed: int | None = None) -> dict:
        if not self._x:
            raise RuntimeError("empty replay buffer")
        generator = torch.Generator(device="cpu").manual_seed(int(seed or 0))
        idx = torch.randint(0, len(self._x), (int(n),), generator=generator)
        x = torch.stack([self._x[i] for i in idx])
        y = torch.tensor([self._y[i] for i in idx], dtype=torch.long)
        task = torch.tensor([self._task[i] for i in idx], dtype=torch.long)
        return {"x": x, "y": y, "task": task}

    def mix(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        ratio: float = 0.5,
        seed: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Concatenate the current batch with ``ratio`` x its size of replayed examples."""
        x = x.reshape(-1, self.d_model)
        y = torch.as_tensor(y).reshape(-1)
        n_replay = int(ratio * x.shape[0])
        if n_replay <= 0 or len(self) == 0:
            return x, y
        past = self.sample(n_replay, seed=seed)
        return torch.cat([x, past["x"]], dim=0), torch.cat([y, past["y"]], dim=0)

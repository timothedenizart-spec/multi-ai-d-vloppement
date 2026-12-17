"""P.U.L.S.E. — experimental code.

Six modules, each separate and testable:

1. ``pulse.ctm``      — continuous-time recurrent core (temporal synchronization state)
2. ``pulse.refine``   — iterative refinement loop (TRM/HRM style, 1-step gradient)
3. ``pulse.memory``   — associative memory (DeltaNet + causal n-gram pooling)
4. ``pulse.ortho``    — orthogonal subspaces + replay (anti catastrophic forgetting)
5. ``pulse.bytes``    — byte-level latent tokenization (BLT entropy patches)
6. ``pulse.model``    — assembly of the six modules + bounded growth

``pulse.tasks`` generates the deterministic toy tasks used by experiment E1.
"""

__version__ = "0.1.0"

MODULES = ("ctm", "refine", "memory", "ortho", "bytes", "model")

__all__ = ["__version__", "MODULES"]

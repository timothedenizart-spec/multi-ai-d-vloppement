"""Chat layer for P.U.L.S.E.: text in, real forward pass, text out.

P.U.L.S.E. is **not** a language model. This layer is deliberately thin:

* it maps ``A-Z`` and space to the model's 32-symbol vocabulary;
* it routes a message to one of two trained checkpoints (copy, compose);
* it decodes the tokens produced by the model back to text.

Every answer in a conversation comes from a forward pass of a checkpoint. Only
help and routing errors are canned text, and they are labelled ``interface``.

Launch the trainer / build the checkpoints::

    OMP_NUM_THREADS=1 .venv/bin/python -m chat.brain --out results
"""

from __future__ import annotations

import argparse
import csv
import re
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F

from pulse import tasks
from pulse.model import PULSE

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT_DIR = ROOT / "data" / "chat"
DEFAULT_RESULTS = ROOT / "results"

TEXT_LEN = 16
SEED = 0
BATCH = 32
LR = 5e-3
COPY_AUX = 0.5
COPY_STEPS = 400
COMPOSE_STEPS = 600
CHAIN_DEPTH = 3

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CHAR_TO_SYMBOL = {ch: 4 + i for i, ch in enumerate(LETTERS)}
CHAR_TO_SYMBOL[" "] = 30
SYMBOL_TO_CHAR = {symbol: ch for ch, symbol in CHAR_TO_SYMBOL.items()}

COPY_CONFIG = {
    "vocab_size": tasks.VOCAB_SIZE,
    "d_model": 64,
    "n_heads": 4,
    "n_ticks": 2,
    "n_steps": 3,
    "key_shift": 1,
    "copy_head": True,
    "copy_window": 40,
}
COMPOSE_CONFIG = {
    "vocab_size": tasks.VOCAB_SIZE,
    "d_model": 64,
    "n_heads": 4,
    "n_ticks": 2,
    "n_steps": 1,
    "copy_head": False,
    "refiner": "residual",
}

HELP_RE = re.compile(
    r"^(?:aide|help|capacites?|missions?)\b|"
    r"que sais[- ]tu|tu sais faire|qui es[- ]tu|comment (?:ca )?marche|mode d'emploi",
    re.IGNORECASE,
)
COPY_RE = re.compile(
    r"^(?:repete[sz]?|copie|dis|echo|ecoute)\b[\s:,-]*(?P<body>.*)$",
    re.IGNORECASE | re.DOTALL,
)
COMPOSE_RE = re.compile(
    r"^(?:chaine|compose|applique)\b(?P<rest>.*)$", re.IGNORECASE | re.DOTALL
)


class NotReady(RuntimeError):
    """Raised when a message arrives before the checkpoints are loaded."""


@dataclass(frozen=True)
class Intent:
    kind: str  # "copy" | "compose" | "help" | "error"
    text: str = ""
    rules: tuple[int, ...] = ()
    letter: str = ""
    note: str = ""


@dataclass
class ChatReply:
    reply: str
    skill: str
    label: str
    detail: str
    confidence: float | None
    latency_ms: float
    trace: dict = field(default_factory=dict)
    truncated: bool = False
    warning: str | None = None


# -- text <-> symbols -------------------------------------------------------


def fold(text: str) -> str:
    """Strip accents and uppercase, but keep digits and punctuation for routing."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return text.upper()


def normalise(text: str) -> str:
    """Fold to the 27 readable symbols the model knows: A-Z and space."""
    text = fold(text)
    chars = [ch if ch in CHAR_TO_SYMBOL else " " for ch in text]
    return re.sub(r" +", " ", "".join(chars)).strip()


def encode_text(text: str, length: int = TEXT_LEN) -> tuple[list[int], str, bool]:
    """Text -> exactly ``length`` symbols, padded with spaces.

    Returns ``(symbols, normalised_text, truncated)``. Padding uses the space
    symbol, not PAD: the copy model was trained on the 28 payload symbols, so a
    space is something it has actually seen.
    """
    clean = normalise(text)
    symbols = [CHAR_TO_SYMBOL[ch] for ch in clean]
    truncated = len(symbols) > length
    symbols = symbols[:length]
    symbols += [CHAR_TO_SYMBOL[" "]] * (length - len(symbols))
    return symbols, clean[:length], truncated


def decode_symbols(symbols) -> str:
    return "".join(SYMBOL_TO_CHAR.get(int(symbol), "") for symbol in symbols)


# -- intent parsing ---------------------------------------------------------


def parse_intent(message: str) -> Intent:
    """Route a raw chat message. Unknown text is copied, never invented."""
    raw = message.strip()
    if not raw:
        return Intent(kind="help", note="empty")
    folded = fold(raw)
    lowered = folded.lower()
    if HELP_RE.search(lowered) or raw in {"?", "？"}:
        return Intent(kind="help")
    compose = COMPOSE_RE.match(folded)
    if compose:
        rest = compose.group("rest")
        query = re.search(r"(?:puis|sur|vers|avec|donne|a)\s+([A-Za-z])\s*[.!?]*$",
                          rest, re.IGNORECASE)
        if not query:
            return Intent(
                kind="error",
                note="Dites-moi quelle lettre transformer. Exemple : "
                     "« Chaîne 1 2 3 puis A ».",
            )
        letter = query.group(1).upper()
        rules_text = rest[: query.start()]
        numbers = re.findall(r"\d+", rules_text)
        if len(numbers) != CHAIN_DEPTH or any(not 1 <= int(n) <= 3 for n in numbers):
            return Intent(
                kind="error",
                note="Je suis entraîné pour exactement trois règles, numérotées "
                     "1 à 3. Exemple : « Chaîne 1 2 3 puis A ».",
            )
        return Intent(
            kind="compose",
            letter=letter,
            rules=tuple(int(n) - 1 for n in numbers),
        )
    copy = COPY_RE.match(folded)
    body = copy.group("body") if copy else folded
    if not normalise(body):
        return Intent(kind="error", note="Écrivez au moins une lettre à répéter.")
    return Intent(kind="copy", text=body)


# -- generation -------------------------------------------------------------


@torch.no_grad()
def copy_generate(model: PULSE, symbols: list[int], length: int = TEXT_LEN):
    """Free-running copy: the model re-reads only its own output.

    Returns ``(text, probabilities)``. ``probabilities`` is the probability the
    model gave to each token it chose, one value per generated position.
    """
    tokens = torch.tensor([[tasks.BOS, *symbols, tasks.SEP]], dtype=torch.long)
    chars: list[str] = []
    probs: list[float] = []
    for _ in range(length):
        logp = model(tokens)["logits"][:, -1]
        prob, index = logp[0].max(dim=-1)
        tokens = torch.cat([tokens, index.view(1, 1)], dim=1)
        chars.append(SYMBOL_TO_CHAR.get(int(index), "?"))
        probs.append(float(prob.exp()))
    return "".join(chars), probs


@torch.no_grad()
def compose_generate(model: PULSE, rules: tuple[int, ...], letter: str):
    """Apply the three fixed rules. Returns ``(symbol_id, probability)``."""
    query = CHAR_TO_SYMBOL[letter] - 4
    tokens = torch.tensor(
        [[tasks.BOS, *(rule + 4 for rule in rules), tasks.SEP, query + 4]],
        dtype=torch.long,
    )
    probs = torch.softmax(model(tokens)["logits"][:, -1], dim=-1)[0]
    prob, index = probs.max(dim=-1)
    return int(index), float(prob)


def describe_compose_symbol(symbol: int) -> tuple[str, str | None]:
    """Turn a compose output into a displayable answer plus an honest warning.

    The model has 28 payload symbols; the chat alphabet has 26 letters. Symbols
    30 (space) and 31 are valid model answers but cannot be shown as a letter,
    so the interface says so instead of showing a blank bubble.
    """
    if 4 <= symbol <= 29:
        return chr(ord("A") + symbol - 4), None
    if symbol == 30:
        return "espace", (
            "Le modèle répond l'espace (symbole 30) : la chaîne est peut-être "
            "juste, mais elle ne s'écrit pas avec une lettre."
        )
    return f"symbole {symbol}", (
        f"Le modèle répond le symbole {symbol} : la chaîne est peut-être juste, "
        "mais il n'a pas de lettre dans l'interface."
    )


def _masked_ce(logits: torch.Tensor, batch: tasks.Batch) -> torch.Tensor:
    flat = logits.reshape(-1, logits.shape[-1])
    mask = batch.mask.reshape(-1)
    return F.cross_entropy(flat[mask], batch.y.reshape(-1)[mask])


def _percent(value: float) -> str:
    return f"{value:.0%}".replace("%", " %")


class ChatBrain:
    """Holds the two checkpoints and answers messages with real passes."""

    def __init__(
        self,
        checkpoint_dir: str | Path = DEFAULT_CHECKPOINT_DIR,
        copy_steps: int = COPY_STEPS,
        compose_steps: int = COMPOSE_STEPS,
        seed: int = SEED,
        log: Callable[[str], None] | None = None,
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        if not self.checkpoint_dir.is_absolute():
            self.checkpoint_dir = ROOT / self.checkpoint_dir
        self.copy_steps = int(copy_steps)
        self.compose_steps = int(compose_steps)
        self.seed = int(seed)
        self.log = log
        self._infer_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._state = {
            "ready": False,
            "phase": "idle",
            "progress": 0.0,
            "message": "Démarrage",
            "error": None,
        }
        self.meta: dict[str, dict] = {}
        self._copy_model: PULSE | None = None
        self._compose_model: PULSE | None = None
        self._thread: threading.Thread | None = None

    # -- status -----------------------------------------------------------
    def _set_state(self, phase: str, progress: float, message: str) -> None:
        with self._state_lock:
            self._state.update(
                phase=phase,
                progress=float(max(0.0, min(1.0, progress))),
                message=message,
            )

    def _log(self, message: str) -> None:
        if self.log is not None:
            self.log(message)

    def status(self) -> dict:
        with self._state_lock:
            payload = dict(self._state)
        payload["model"] = self._model_info()
        return payload

    def _model_info(self) -> dict:
        models = {}
        for name in ("copy", "compose"):
            meta = self.meta.get(name, {})
            models[name] = {
                "steps": meta.get("steps"),
                "params": meta.get("params"),
                "score": meta.get("score"),
                "score_label": meta.get("score_label"),
                "free_acc": meta.get("free_acc"),
                "seconds": meta.get("seconds"),
            }
        params = [entry["params"] for entry in models.values() if entry["params"]]
        return {
            "total_params": max(params) if params else None,
            "copy": models["copy"],
            "compose": models["compose"],
        }

    # -- lifecycle --------------------------------------------------------
    def start(self) -> "ChatBrain":
        """Load or train in a background thread; the HTTP server stays live."""
        if self._thread is None:
            self._thread = threading.Thread(target=self._boot, name="pulse-chat", daemon=True)
            self._thread.start()
        return self

    def _boot(self) -> None:
        try:
            self.load()
        except Exception as exc:  # surface the error in the UI, do not crash the server
            with self._state_lock:
                self._state.update(phase="error", error=str(exc), message="Échec du chargement")
            self._log(f"chat: erreur au démarrage : {exc}")

    def load(self, force: bool = False) -> "ChatBrain":
        """Synchronously load the checkpoints, training missing ones once."""
        with self._infer_lock:
            if self._state["ready"] and not force:
                return self
            self._set_state("load", 0.02, "Lecture des points de contrôle")
            copy_model = None if force else self._try_load("copy")
            compose_model = None if force else self._try_load("compose")
            if copy_model is None:
                copy_model = self._train_copy()
            if compose_model is None:
                compose_model = self._train_compose()
            self._copy_model = copy_model
            self._compose_model = compose_model
            self._set_state("ready", 1.0, "Prêt")
            with self._state_lock:
                self._state["ready"] = True
            self._log(
                "chat: prêt | copie {:,} paramètres | chaîne {:,} paramètres".format(
                    self.meta["copy"]["params"], self.meta["compose"]["params"]
                )
            )
            return self

    def _try_load(self, name: str) -> PULSE | None:
        path = self.checkpoint_dir / f"{name}.pt"
        if not path.exists():
            return None
        try:
            blob = torch.load(path, map_location="cpu", weights_only=False)
            model = PULSE(**blob["config"]).eval()
            model.load_state_dict(blob["state"])
        except Exception as exc:
            self._log(f"chat: checkpoint {name} illisible ({exc}), réentraînement")
            return None
        self.meta[name] = dict(blob.get("meta", {}))
        self._log(f"chat: {name} chargé depuis {path}")
        return model

    def _save(self, name: str, model: PULSE, meta: dict) -> Path:
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        path = self.checkpoint_dir / f"{name}.pt"
        torch.save({"config": meta["config"], "state": model.state_dict(), "meta": meta}, path)
        return path

    # -- training ---------------------------------------------------------
    def _progress(self, phase: str, span: tuple[float, float], done: int, total: int,
                  label: str) -> None:
        low, high = span
        self._set_state(phase, low + (high - low) * done / max(1, total),
                        f"{label} — pas {done}/{total}")
        if done % 50 == 0 or done == total:
            self._log(f"chat: {label} {done}/{total}")

    def _train_copy(self) -> PULSE:
        self._log(f"chat: entraînement copie ({self.copy_steps} pas)")
        torch.manual_seed(self.seed)
        model = PULSE(**COPY_CONFIG)
        optimiser = torch.optim.Adam(model.parameters(), lr=LR)
        started = time.time()
        for step in range(1, self.copy_steps + 1):
            batch = tasks.make(
                "copy", seed=7_000_000 + self.seed * 100_000 + step,
                batch_size=BATCH, length=33,
            )
            model.train()
            optimiser.zero_grad()
            out = model(batch.x, return_aux=True)
            loss = _masked_ce(out["logits"], batch)
            prob = model.copy_distribution(batch.x, out["hidden"]).reshape(-1, tasks.VOCAB_SIZE)
            mask = batch.mask.reshape(-1)
            loss = loss + COPY_AUX * F.nll_loss(
                torch.log(prob[mask].clamp(min=1e-9)), batch.y.reshape(-1)[mask]
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            self._progress("copy", (0.04, 0.62), step, self.copy_steps, "copie")
        model.eval()
        free_acc = self._copy_free_accuracy(model)
        exact = self._copy_text_accuracy(model)
        seconds = time.time() - started
        meta = {
            "name": "copy",
            "config": COPY_CONFIG,
            "steps": self.copy_steps,
            "params": model.num_parameters(),
            "free_acc": free_acc,
            "chat_exact": exact,
            "score": exact,
            "score_label": "textes exacts, 16 symboles",
            "seconds": round(seconds, 1),
            "seed": self.seed,
        }
        path = self._save("copy", model, meta)
        self.meta["copy"] = meta
        self._log(
            f"chat: copie prête | free {free_acc:.3f} | texte exact {exact:.3f} | {seconds:.1f}s | {path}"
        )
        return model

    def _train_compose(self) -> PULSE:
        self._log(f"chat: entraînement chaîne ({self.compose_steps} pas)")
        torch.manual_seed(self.seed)
        model = PULSE(**COMPOSE_CONFIG)
        optimiser = torch.optim.Adam(model.parameters(), lr=LR)
        started = time.time()
        for step in range(1, self.compose_steps + 1):
            batch = tasks.make(
                "compose", seed=7_000_000 + self.seed * 100_000 + step,
                batch_size=BATCH, depth=CHAIN_DEPTH,
            )
            model.train()
            optimiser.zero_grad()
            logits = model(batch.x)["logits"]
            loss = _masked_ce(logits, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            self._progress("compose", (0.62, 0.97), step, self.compose_steps, "chaîne")
        model.eval()
        accuracy = self._compose_accuracy(model)
        seconds = time.time() - started
        meta = {
            "name": "compose",
            "config": COMPOSE_CONFIG,
            "steps": self.compose_steps,
            "params": model.num_parameters(),
            "eval_acc": accuracy,
            "score": accuracy,
            "score_label": "chaînes tenues à l'écart",
            "seconds": round(seconds, 1),
            "seed": self.seed,
        }
        path = self._save("compose", model, meta)
        self.meta["compose"] = meta
        self._log(
            f"chat: chaîne prête | exactitude {accuracy:.3f} | {seconds:.1f}s | {path}"
        )
        return model

    # -- evaluation -------------------------------------------------------
    @torch.no_grad()
    def _copy_free_accuracy(self, model: PULSE) -> float:
        correct = total = 0
        for index in range(4):
            batch = tasks.make("copy", seed=9_000_000 + index, batch_size=16, length=33)
            prefix = batch.x[:, : TEXT_LEN + 2]
            generated = prefix
            for _ in range(TEXT_LEN):
                logits = model(generated)["logits"][:, -1]
                generated = torch.cat([generated, logits.argmax(-1, keepdim=True)], dim=1)
            expected = batch.y[:, TEXT_LEN + 1 : TEXT_LEN + 1 + TEXT_LEN]
            correct += int((generated[:, TEXT_LEN + 2 :] == expected).sum())
            total += expected.numel()
        return correct / max(1, total)

    @torch.no_grad()
    def _copy_text_accuracy(self, model: PULSE) -> float:
        generator = torch.Generator().manual_seed(2026)
        alphabet = LETTERS + " "
        exact = 0
        for _ in range(32):
            length = int(torch.randint(3, TEXT_LEN + 1, (1,), generator=generator))
            text = "".join(
                alphabet[int(torch.randint(0, len(alphabet), (1,), generator=generator))]
                for _ in range(length)
            )
            symbols, clean, _ = encode_text(text)
            generated, _ = copy_generate(model, symbols)
            exact += int(generated.rstrip() == clean.rstrip())
        return exact / 32

    @torch.no_grad()
    def _compose_accuracy(self, model: PULSE) -> float:
        correct = total = 0
        for index in range(4):
            batch = tasks.make("compose", seed=9_000_000 + index, batch_size=32,
                               depth=CHAIN_DEPTH)
            prediction = model(batch.x)["logits"].argmax(-1)
            correct += int(((prediction == batch.y) & batch.mask).sum())
            total += int(batch.mask.sum())
        return correct / max(1, total)

    # -- conversation -----------------------------------------------------
    def help_text(self) -> str:
        copy = self.meta.get("copy", {})
        compose = self.meta.get("compose", {})
        exact = copy.get("score")
        chain = compose.get("score")
        lines = [
            "Je suis P.U.L.S.E. Je ne comprends pas le sens des phrases. Je ne sais "
            "faire que deux choses, et je les fais pour de vrai.",
            "",
            "• Répète <texte> — je recopie jusqu'à 16 lettres, une par une. "
            + (f"Mesure : {_percent(exact)} de textes exacts sur 32 essais."
               if exact is not None else ""),
            "• Chaîne 1 2 3 puis A — j'applique trois règles fixes à une lettre. "
            + (f"Mesure : {_percent(chain)} sur 128 chaînes tenues à l'écart."
               if chain is not None else ""),
            "",
            "La probabilité affichée n'est pas une garantie : je peux me tromper "
            "avec assurance. Le reste, je le répète. C'est ma seule réponse possible.",
            "Je n'ai pas de connaissances, pas de mémoire de la conversation, "
            "et aucun accès à Internet.",
        ]
        return "\n".join(line for line in lines if line != "")

    def chat(self, message: str) -> ChatReply:
        started = time.perf_counter()
        intent = parse_intent(message)
        if intent.kind == "help":
            return ChatReply(
                reply=self.help_text(),
                skill="interface",
                label="Interface",
                detail="aide · pas de passage dans le modèle",
                confidence=None,
                latency_ms=0.0,
            )
        if intent.kind == "error":
            return ChatReply(
                reply=intent.note,
                skill="interface",
                label="Interface",
                detail="consigne incomprise",
                confidence=None,
                latency_ms=0.0,
            )
        if not self._state["ready"]:
            raise NotReady("les points de contrôle ne sont pas prêts")
        with self._infer_lock:
            if intent.kind == "compose":
                symbol, probability = compose_generate(
                    self._compose_model, intent.rules, intent.letter
                )
                reply, warning = describe_compose_symbol(symbol)
                glyph = reply if len(reply) == 1 else ("␣" if symbol == 30 else "?")
                latency = (time.perf_counter() - started) * 1000
                return ChatReply(
                    reply=reply,
                    skill="chaine",
                    label="Chaîne de 3 règles",
                    detail="règles {} → {} → {} · entrée {}".format(
                        *(rule + 1 for rule in intent.rules), intent.letter
                    ),
                    confidence=probability,
                    latency_ms=latency,
                    warning=warning,
                    trace={
                        "input": intent.letter,
                        "rules": [rule + 1 for rule in intent.rules],
                        "tokens": [{"char": glyph, "p": probability}],
                    },
                )
            symbols, clean, truncated = encode_text(intent.text)
            text, probabilities = copy_generate(self._copy_model, symbols)
            latency = (time.perf_counter() - started) * 1000
            shown = text.rstrip()
            return ChatReply(
                reply=shown,
                skill="copie",
                label="Copie fidèle",
                detail=f"{(TEXT_LEN if truncated else len(clean))}/{TEXT_LEN} lettres lues · génération libre",
                confidence=sum(probabilities) / len(probabilities),
                latency_ms=latency,
                truncated=truncated,
                trace={
                    "input": clean,
                    "tokens": [
                        {"char": char if char != " " else "␣", "p": probability}
                        for char, probability in zip(text, probabilities)
                    ],
                },
            )


# -- command line -----------------------------------------------------------


def write_csv(brain: ChatBrain, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / "chat_eval.csv"
    rows = []
    for name in ("copy", "compose"):
        meta = brain.meta.get(name, {})
        for metric in ("free_acc", "chat_exact", "eval_acc"):
            if meta.get(metric) is not None:
                rows.append(
                    {
                        "model": name,
                        "steps": meta.get("steps"),
                        "params": meta.get("params"),
                        "metric": metric,
                        "value": f"{meta[metric]:.4f}",
                        "seconds": meta.get("seconds"),
                    }
                )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["model", "steps", "params", "metric", "value", "seconds"]
        )
        writer.writeheader()
        writer.writerows(rows)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build or check the P.U.L.S.E. chat checkpoints.")
    parser.add_argument("--checkpoint-dir", default=str(DEFAULT_CHECKPOINT_DIR))
    parser.add_argument("--copy-steps", type=int, default=COPY_STEPS)
    parser.add_argument("--compose-steps", type=int, default=COMPOSE_STEPS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--force", action="store_true", help="retrain even if checkpoints exist")
    parser.add_argument("--out", default=str(DEFAULT_RESULTS))
    args = parser.parse_args(argv)

    torch.set_num_threads(1)
    brain = ChatBrain(
        checkpoint_dir=args.checkpoint_dir,
        copy_steps=args.copy_steps,
        compose_steps=args.compose_steps,
        seed=args.seed,
        log=lambda message: print(message, flush=True),
    )
    started = time.time()
    brain.load(force=args.force)
    path = write_csv(brain, Path(args.out))

    copy = brain.meta["copy"]
    compose = brain.meta["compose"]
    print()
    print(
        f"copie    : {copy['steps']} pas | {copy['params']:,} paramètres | "
        f"libre {copy['free_acc']:.3f} | texte exact {copy['chat_exact']:.3f} | "
        f"{copy['seconds']} s"
    )
    print(
        f"chaîne 3 : {compose['steps']} pas | {compose['params']:,} paramètres | "
        f"exactitude {compose['eval_acc']:.3f} | {compose['seconds']} s"
    )
    print(f"csv: {path} | total {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

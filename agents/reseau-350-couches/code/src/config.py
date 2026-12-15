"""Global constants. Every number marked MEASURED comes from a run in this repo."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# --- structure (spec sections 2, 3, 15) ---
LAYERS = 350                 # spec: 350 layers, no exception
DIM_INTERNAL = 350           # spec: internal dimension 350, no exception
N_NEURONS = 4096             # MEASURED: largest N with capacity for growth under 3 GB (2.968 GB)
CAPACITY = 5120              # N + 25 % growth reserve, preallocated
POS_DIM = 8                  # position of a neuron in the neuronal space
N_OUTPUTS = 3                # spec section 6: each active neuron emits exactly 3 signals
NEIGHBOR_FRACTION = 0.25     # spec sections 10 and 11.C
GROWTH_SLOTS = 8             # neurons created per growth event

# --- encoding (spec section 2) ---
LETTERS = "abcdefghijklmnopqrstuvwxyz"
SPACE = " "
PUNCT = ".,'!?;"
CHARS = list(LETTERS) + [SPACE] + list(PUNCT) + ["<unk>"]
CHAR_ID = {c: i for i, c in enumerate(CHARS)}
UNK_ID = CHAR_ID["<unk>"]
SPACE_ID = CHAR_ID[SPACE]
N_CHARS = len(CHARS)                       # 34

# --- tasks (spec section 16: at least 3 different tasks) ---
TASK_LANGUE = 0
TASK_COMPTE = 1
TASK_ASSOC = 2
TASKS = [TASK_LANGUE, TASK_COMPTE, TASK_ASSOC]
# fourth task, never seen by the network: which of two words is the longer one.
# The two classes reuse output units 40 and 41 (the joint output has 44 units and no free
# block); the symbolic identity, not the unit, separates it from the other tasks.
TASK_PAIRE = 3
# fifth task: word length in three classes, straight from the characters.
# court <= 4 letters, moyen 5 to 7, long >= 8. Labels 40/41/42, shared output units again.
TASK_TAILLE = 4
TASK_NAMES = {TASK_LANGUE: "langue", TASK_COMPTE: "compte", TASK_ASSOC: "assoc",
              TASK_PAIRE: "paire", TASK_TAILLE: "taille"}
TASK_SYMBOL = {TASK_LANGUE: "Lambda", TASK_COMPTE: "Kappa", TASK_ASSOC: "Alpha",
               TASK_PAIRE: "Delta", TASK_TAILLE: "Epsilon"}
TAILLE_BOUNDS = (4, 7)          # court <= 4 ; 5 <= moyen <= 7 ; long >= 8
GENRES = ["roman", "conte", "poesie", "aventure"]
N_VOWEL_BUCKETS = 6
LABEL_OFFSET = {TASK_LANGUE: 0, TASK_COMPTE: 34, TASK_ASSOC: 40, TASK_PAIRE: 40,
                TASK_TAILLE: 40}
PAIRE_CLASSES = 2
TAILLE_CLASSES = 3
K_JOINT = 44                               # 34 chars + 6 vowel buckets + 4 genres

# --- first phase (spec section 4) ---
PHASE1_CYCLES = 30
PHASE1_BATCH = 64
HARMONIZE_BATCH = 96

# --- learning ---
LR_PHASE1 = 0.10
LR_SELECTIVE = 0.03
MOMENTUM = 0.9
REWARD_WEIGHTS = (2.0, 1.0)               # R = (2*Rglobal + Rindiv)/3  (spec section 5)

# --- communication (spec section 6) ---
COMM_CANDIDATES = 48
COMM_SIGMA2 = 0.05
POS_STEP = 0.02
DENSITY_CELLS = 12
DENSITY_MAX = 30

# --- selection (spec section 11) ---
NEIGHBOR_NORM_BATCH = 64
SCORE_WEIGHTS = {
    "relevant": 0.30,
    "history": 0.20,
    "proximity": 0.20,
    "potential": 0.15,
    "uncertainty": 0.15,
}
EXPLORATION_SHARE = 0.15
BUDGET_BASE = 6000
BUDGET_MAX = 24000
PHASE2_CYCLES = 24
EVOLVE_EVERY = 6
EVOLVE_DROP_FRACTION = 0.10

# --- growth conditions, measured during phase 2 (spec section 7) ---
GROWTH_STAGNATION_EPS = 0.005      # accuracy range over 10 cycles below this = stagnation
GROWTH_OVERLOAD = 0.85             # fraction of active neurons above this = overload
GROWTH_OVERLOAD_WINDOW = 5
STAGNATION_SCAN = (0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.2)
OVERLOAD_SCAN = (0.85, 0.7, 0.5, 0.3, 0.2, 0.1)

# --- symbolic identities: a group must be better than this before it names anything ---
# chance on the joint output is 1/44 = 0.023, the worst measured real task is 0.17 (langue),
# so 0.10 sits 4 times above chance and below every task that actually works.
IDENTITY_MIN_ACCURACY = 0.10
NEWGROUP_BUDGET = 6000
NEWGROUP_LRS = (0.10, 0.03, 0.001)

# --- router (spec section 9) ---
ROUTER_HIDDEN = 48
ROUTER_LR = 0.25
ROUTER_EPOCHS = 400
ROUTER_THRESHOLD = 0.60
ROUTER_REJECT_PERCENTILE = 99.5   # rejection threshold read on the validation split

# --- LSTM corrector (spec section 13) ---
LSTM_INPUT = K_JOINT + len(TASKS)
LSTM_HIDDEN = 32
LSTM_EPOCHS = 60
LSTM_SEQ_LEN = 12
LSTM_BATCH = 24
LSTM_LR = 0.02
LSTM_INIT = 0.35
LSTM_VAL_SHARE = 0.2               # internal validation used by the guard
LSTM_ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5)   # correction strength tried by the guard

# --- state paths ---
STATE = os.path.join(ROOT, "state")
REPORTS = os.path.join(ROOT, "reports")
SEED = 20261214

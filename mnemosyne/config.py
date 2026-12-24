DEFAULT_DATA_DIR = "./mnemosyne_data"
SQLITE_DB_NAME = "mnemosyne.db"
ZVEC_COLLECTION_DIR = "zvec_notes"
ZVEC_COLLECTION_NAME = "mnemosyne_notes"

EMBEDDING_MODEL = "nomic-ai/nomic-embed-text-v1.5"
EMBEDDING_DIM = 384
EMBEDDING_QUERY_PREFIX = "search_query: "
EMBEDDING_DOC_PREFIX = "search_document: "

RRF_K = 60
SCHEMA_VERSION = 1

PROVENANCE_ORGANIC = "organic"
PROVENANCE_AGENT_PROMPTED = "agent_prompted"
PROVENANCE_USER_CONFIRMED = "user_confirmed"
PROVENANCE_INFERRED = "inferred"

NOTE_TYPE_OBSERVATION = "observation"
NOTE_TYPE_INFERENCE = "inference"

DURABILITY_PERMANENT = "permanent"
DURABILITY_CONTEXTUAL = "contextual"
DURABILITY_EPHEMERAL = "ephemeral"

LINK_TYPES = ["semantic", "causal", "temporal", "contradicts", "supports", "derived_from"]

DEFAULT_CONFIDENCE_OBSERVATION = 0.8
DEFAULT_CONFIDENCE_INFERENCE = 0.6
DEFAULT_CONFIDENCE_USER_SET = 1.0
DEFAULT_EMOTIONAL_WEIGHT = 0.5

# Deriver API (Phase 2)
NOUSRESEARCH_BASE_URL = "https://inference-api.nousresearch.com/v1"
NOUSRESEARCH_MODEL = "deepseek/deepseek-v3.2"
DERIVER_EXTRACT_TEMPERATURE = 0.1
DERIVER_SCORE_TEMPERATURE = 0.1
DERIVER_MAX_RETRIES = 3
DERIVER_RETRY_DELAYS = [1.0, 2.0, 4.0]
WORKER_POLL_INTERVAL = 2.0
TASK_DERIVE = "derive"                      # LLM splits the message into facts
TASK_DERIVE_VERBATIM = "derive_verbatim"    # message stored as one note, no LLM

# Phase 3: Retrieval scoring
DECAY_LAMBDA_BASE = 0.1
DECAY_IMPORTANCE_FACTOR = 0.8
DECAY_ACCESS_BOOST = 0.15
DECAY_MEMORY_THRESHOLD = 100        # disabled below this count
DECAY_RAMP_MAX = 1000               # full effect at this count
DECAY_HIGH_IMPORTANCE_THRESHOLD = 0.7
DECAY_HIGH_IMPORTANCE_FLOOR = 0.3

PROVENANCE_WEIGHTS = {
    "organic": 1.0,
    "user_confirmed": 0.8,
    "agent_prompted": 0.5,
    "inferred": 0.3,
}

SURFACING_FATIGUE_RATE = 0.1

INFERENCE_DISCOUNT = 0.7            # inferences weighted lower than observations

MMR_SIMILARITY_THRESHOLD = 0.90

RETRIEVAL_FTS_LIMIT = 30
RETRIEVAL_VECTOR_LIMIT = 30
RETRIEVAL_FINAL_LIMIT = 10

# --- Phase 4: Intelligence layer ---

# ColBERT reranking
COLBERT_MODEL = "answerdotai/answerai-colbert-small-v1"
COLBERT_RERANK_CANDIDATES = 30
COLBERT_TOP_N = 10

# A-MEM link generation
LINK_SIMILARITY_THRESHOLD = 0.75
LINK_MAX_CANDIDATES = 10
LINK_DEFAULT_STRENGTH = 0.5
LINK_STRENGTH_FROM_SIMILARITY = True

# Link expansion in retrieval
LINK_EXPANSION_DEPTH = 1
LINK_EXPANSION_MAX = 5
LINK_EXPANSION_TOP_SEEDS = 5

# Static profile
PROFILE_MAX_FACTS = 30
PROFILE_MAX_TOKENS = 400
PROFILE_SECTIONS = ["identity", "professional", "communication_style", "relationships"]
PROFILE_MIN_NOTES = 5
PROFILE_REGENERATE_INTERVAL_HOURS = 24

# --- Phase 5: Background processes ---

# ColBERT token dimensions
COLBERT_TOKEN_DIM = 96

# Batch dedup
DEDUP_COSINE_THRESHOLD = 0.85
DEDUP_MIN_CLUSTER_SIZE = 2

# Dreamer — Gemini Batch API
GEMINI_MODEL = "gemini-3-flash-preview"
DREAMER_TEMPERATURE = 0.3
DREAMER_POLL_INTERVAL = 30.0
DREAMER_MAX_POLL_TIME = 86400
DREAMER_LINK_TEMPERATURE = 0.3
DREAMER_PATTERN_TEMPERATURE = 0.3
DREAMER_CONTRADICTION_TEMPERATURE = 0.1
DREAMER_PROFILE_TEMPERATURE = 0.1

# MAGMA graph names
ENTITY_GRAPH_NAME = "entity"
TEMPORAL_GRAPH_NAME = "temporal"
CAUSAL_GRAPH_NAME = "causal"

# --- Phase 6: Refinement layer ---

# MemRL Q-value tracking
QVALUE_DEFAULT = 0.0
QVALUE_LEARNING_RATE = 0.1            # alpha in the temporal-difference update
QVALUE_POSITIVE_REWARD = 1.0          # explicit thumbs up
QVALUE_NEGATIVE_REWARD = -0.5         # explicit thumbs down (asymmetric by design)
QVALUE_IMPLICIT_POSITIVE = 0.05       # engaged response
QVALUE_IMPLICIT_NEGATIVE = -0.05      # topic change
QVALUE_WEIGHT_IN_COMPOSITE = 0.15     # scales the normalized Q into the composite score
QVALUE_ZSCORE_WINDOW = 100            # notes considered for z-score normalization
QVALUE_ZSCORE_MIN_SAMPLES = 10        # below this, Q-values are used unnormalized
QVALUE_BOOST_CLAMP = 0.3              # boost is clamped to [-clamp, +clamp]
QVALUE_STD_EPSILON = 1e-8             # guards against division by zero std

# Feedback ingestion
FEEDBACK_TYPE_THUMBS_UP = "thumbs_up"
FEEDBACK_TYPE_THUMBS_DOWN = "thumbs_down"
FEEDBACK_TYPE_CORRECTION = "correction"
FEEDBACK_TYPE_IMPLICIT_POSITIVE = "implicit_positive"
FEEDBACK_TYPE_IMPLICIT_NEGATIVE = "implicit_negative"
FEEDBACK_SIGNAL_POSITIVE = "positive"
FEEDBACK_SIGNAL_NEGATIVE = "negative"
FEEDBACK_CORRECTION_CONFIDENCE = 0.3  # confidence the invalidated note drops to
FEEDBACK_REPLACEMENT_PROVENANCE = "user_confirmed"
FEEDBACK_REPLACEMENT_CONFIDENCE = 1.0
FEEDBACK_SESSION_WINDOW = 10
FEEDBACK_HISTORY_LIMIT = 50

# Memory correction detection (pure heuristic — no LLM call)
CORRECTION_SIMILARITY_THRESHOLD = 0.6
CORRECTION_SIGNAL_WORDS = [
    "no",
    "actually",
    "that's wrong",
    "that's not right",
    "i meant",
    "correction",
    "wrong",
    "incorrect",
]

# Adaptive retrieval routing
ROUTER_SIMPLE_THRESHOLD = 0.6         # score spread below this is a complex signal
ROUTER_COMPLEX_BUDGET = 3             # max reflective iterations a complex query may spend
ROUTER_DISTANCE_PERCENTILE = 75       # cosine-distance percentile treated as "far"
ROUTER_MIN_CANDIDATES = 3             # fewer scoring candidates than this is a complex signal
ROUTER_MIN_CANDIDATE_SCORE = 0.0      # a candidate counts only if its score exceeds this
ROUTER_COMPLEX_SIGNAL_COUNT = 2       # signals that must fire to route as complex
ROUTER_DISTANCE_TOP_K = 5             # top results embedded for the distance signal
ROUTER_SIMPLE = "simple"
ROUTER_COMPLEX = "complex"

# MemR3 reflective loop
MEMR3_MAX_ITERATIONS = 3
MEMR3_EVIDENCE_CONFIDENCE_THRESHOLD = 0.7
MEMR3_MASK_THRESHOLD = 0.85           # cosine above this means "already retrieved"
MEMR3_REFLECT_MODEL = "deepseek/deepseek-v3.2"
MEMR3_REFLECT_TEMPERATURE = 0.1
MEMR3_REFLECT_MAX_RETRIES = 2
MEMR3_REFLECT_RETRY_DELAYS = [1.0, 2.0]
MEMR3_ACTION_RETRIEVE = "retrieve"
MEMR3_ACTION_ANSWER = "answer"

# Anti-sycophancy — agent-topic decay flagging
ANTISYC_TOPIC_CLUSTER_CAP = 0.4
ANTISYC_EPSILON = 0.1
ANTISYC_AGENT_TOPIC_DECAY_SESSIONS = 3
ANTISYC_CLUSTER_SIMILARITY = 0.75
AGENT_TOPIC_PENALTY = 0.5             # multiplier applied to notes on flagged topics

# --- Web app ---

WEB_PEER_NAME = "me"                  # the single peer the web app reads and writes
WEB_WORKER_POLL_INTERVAL = 0.5        # snappier than the default; someone is watching
WEB_MAX_TEXT_CHARS = 4000
WEB_NOTES_LIMIT = 100
WEB_MIN_TOKEN_CHARS = 16
WEB_TOKEN_FILE = "access_token"       # in the data dir; used when MNEMOSYNE_TOKEN is unset
WEB_SHUTDOWN_GRACE_SECONDS = 45.0     # must stay under stop_grace_period in deploy/compose.yaml

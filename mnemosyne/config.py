DEFAULT_DATA_DIR = "./mnemosyne_data"
SQLITE_DB_NAME = "mnemosyne.db"
ZVEC_COLLECTION_DIR = "zvec_notes"
ZVEC_COLLECTION_NAME = "mnemosyne_notes"
ZVEC_MESSAGES_DIR = "zvec_messages"
ZVEC_MESSAGES_NAME = "mnemosyne_messages"
ZVEC_OPTIMIZE_EVERY = 1000            # new vectors. Each optimize() leaves a file that stays open
ZVEC_MAX_FILES = 200                  # of those. With more, a collection is written anew at start
MIGRATION_BACKUP_DAYS = 14            # a backup older than this is deleted at startup

EMBEDDING_MODEL = "nomic-ai/nomic-embed-text-v1.5"
EMBEDDING_DIM = 384
EMBEDDING_QUERY_PREFIX = "search_query: "
EMBEDDING_DOC_PREFIX = "search_document: "

RRF_K = 60
SCHEMA_VERSION = 10                   # one step per entry in db/migrations.py

PROVENANCE_ORGANIC = "organic"
PROVENANCE_AGENT_PROMPTED = "agent_prompted"
PROVENANCE_USER_CONFIRMED = "user_confirmed"
PROVENANCE_INFERRED = "inferred"

NOTE_TYPE_OBSERVATION = "observation"
NOTE_TYPE_INFERENCE = "inference"

DURABILITY_PERMANENT = "permanent"
DURABILITY_CONTEXTUAL = "contextual"
DURABILITY_EPHEMERAL = "ephemeral"

TRUST_USER = "user"                   # typed by the user
TRUST_AGENT = "agent"                 # written by an agent on their behalf
TRUST_EXTERNAL = "external"           # documents, web pages, pasted text

STATEMENT_FACT = "fact"
STATEMENT_RULE = "rule"
STATEMENT_PATTERN = "pattern"

LINK_TYPES = [
    "semantic", "causal", "temporal", "contradicts", "supports", "derived_from", "supersedes",
]
# The ones a model may choose. The others are created by code that has checked them.
OFFERED_LINK_TYPES = ["semantic", "causal", "temporal", "supports"]
# Expansion brings in related notes. What these lead to is not that: it is shown for
# its own reason or not at all.
UNEXPANDED_LINK_TYPES = ["contradicts", "supersedes", "derived_from"]

DEFAULT_CONFIDENCE_OBSERVATION = 0.8
DEFAULT_CONFIDENCE_INFERENCE = 0.6
DEFAULT_CONFIDENCE_USER_SET = 1.0
DEFAULT_EMOTIONAL_WEIGHT = 0.5

# LLM providers — all OpenAI-compatible chat completions endpoints
PROVIDER_NOUSRESEARCH = "nousresearch"
PROVIDER_INWORLD = "inworld"
PROVIDER_TINKER = "tinker"
PROVIDER_GEMINI = "gemini"            # Dreamer only: the one provider with a batch API
LLM_DEFAULT_PROVIDER = PROVIDER_NOUSRESEARCH
LLM_PROVIDER_ENV = "MNEMOSYNE_LLM_PROVIDER"
LLM_MODEL_ENV = "MNEMOSYNE_LLM_MODEL"
LLM_REASONING_EFFORT_ENV = "MNEMOSYNE_LLM_REASONING_EFFORT"
LLM_MAX_CONCURRENCY_ENV = "MNEMOSYNE_LLM_MAX_CONCURRENCY"
DREAMER_PROVIDER_ENV = "MNEMOSYNE_DREAMER_PROVIDER"
DREAMER_MODEL_ENV = "MNEMOSYNE_DREAMER_MODEL"

NOUSRESEARCH_BASE_URL = "https://inference-api.nousresearch.com/v1"
NOUSRESEARCH_MODEL = "deepseek/deepseek-v3.2"
NOUSRESEARCH_MAX_CONCURRENCY = 4

INWORLD_BASE_URL = "https://api.inworld.ai/v1"
INWORLD_MODEL = "inworld/models/deepseek-v3.2"
INWORLD_MAX_CONCURRENCY = 2           # the free tier's limit; paid tiers allow more

TINKER_BASE_URL = "https://serving.thinkingmachines.dev/prod/oai/api/v1"
TINKER_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1214:peft:262144:serving"
TINKER_MAX_CONCURRENCY = 4
TINKER_REASONING_EFFORT = "none"      # extraction needs no reasoning; default is "high"

# Which model does which job when the choice is left to the app (web Settings tab).
# Facts are stored for good, so extraction gets the stronger model; labels do not
# need it. Only the Dreamer reasons first: nobody is waiting for it.
LLM_JOB_EXTRACT = "extract"
LLM_JOB_SCORE = "score"
LLM_JOB_REFLECT = "reflect"
LLM_JOB_DREAM = "dream"
_DEEPSEEK = {
    PROVIDER_INWORLD: "inworld/models/deepseek-v4.1-flash-1214",
    PROVIDER_TINKER: TINKER_MODEL,
}
LLM_JOB_MODELS = {
    LLM_JOB_EXTRACT: _DEEPSEEK,
    LLM_JOB_SCORE: {
        PROVIDER_INWORLD: "inworld/models/qwen4-35b-a3b",
        PROVIDER_TINKER: "Qwen/Qwen4-35B-A3B:peft:262144:serving",
    },
    LLM_JOB_REFLECT: _DEEPSEEK,
    LLM_JOB_DREAM: _DEEPSEEK,
}
LLM_JOB_REASONING = {
    LLM_JOB_EXTRACT: "none",
    LLM_JOB_SCORE: "none",
    LLM_JOB_REFLECT: "none",
    LLM_JOB_DREAM: "high",
}
# Tinker answers 400 to a level a model lacks; Inworld maps it to the nearest one.
TINKER_REASONING_SUBSTITUTES = {
    "zai-org/GLM-5.3": {"none": "low"},
    "Qwen/Qwen3.8-27B": {"high": "xhigh"},
}
TINKER_MODELS_URL = "https://tinker-docs.thinkingmachines.ai/tinker/serverless.json"
LLM_SETTINGS_FILE = "llm_settings.json"
LLM_CHECK_TIMEOUT = 60.0              # a model that reasons first can take a while
LLM_ERROR_DETAIL_CHARS = 200

# Deriver API (Phase 2)
LLM_REQUEST_TIMEOUT = 30.0
LLM_RETRY_AFTER_MAX = 60.0            # cap on a server-requested Retry-After, seconds
LLM_RETRY_JITTER = 0.25               # up to this fraction is added to each delay
DERIVER_EXTRACT_TEMPERATURE = 0.1
CLEAR_CHECK_TEMPERATURE = 0.0
CLEAR_CHECK_RETRIES = 1               # times it is asked again about a version it left out
DERIVER_SCORE_TEMPERATURE = 0.1
DERIVER_MAX_RETRIES = 3
DERIVER_RETRY_DELAYS = [1.0, 2.0, 4.0]
WORKER_POLL_INTERVAL = 2.0
LLM_PAUSE_SECONDS = 300.0             # derive tasks wait this long after 401, 402, 403 or 429
LLM_REFUSED_EXTRA_SECONDS = 5.0       # the refused one waits longer, so that others go first
LLM_REFUSAL_STATUSES = frozenset({401, 402, 403, 429})   # about the account, not the message
TASK_DERIVE = "derive"                      # LLM splits the message into facts
TASK_DERIVE_VERBATIM = "derive_verbatim"    # message stored as one note, no LLM
TASK_INDEX_MESSAGE = "index_message"        # raw message search, no LLM
TASK_INDEX_NOTES = "index_notes"            # vectors, tokens, links of stored notes, no LLM
BACKFILL_PRIORITY = -1                # work on old data waits for new messages
INDEX_NOTES_BATCH = 20                # notes per index_notes task

# Import
IMPORT_SOURCES = ["claude", "chatgpt", "jsonl"]
IMPORT_TASK_PRIORITY = -1             # live messages always go first

# Behavioral memory: what the agent did and how the user reacted
BEHAVIOR_CONFIRMATION_WEIGHTS = {
    "explicit_feedback": 1.0,
    "clear_reaction": 0.8,
    "inferred_reaction": 0.5,
    "implicit_signal": 0.25,
}
BEHAVIOR_CONTEXTS = ["coding", "research", "writing", "school", "planning", "personal", "other"]
BEHAVIOR_SESSION_IDLE_HOURS = 6       # a session is reviewable after this much silence
BEHAVIOR_REVIEW_MAX_AGE_DAYS = 730    # a review costs less than a cent; a long history has hundreds
BEHAVIOR_REVIEWS_PER_CYCLE = 20
BEHAVIOR_RETRY_DAYS = 1               # after a failed review; doubles with each further one
BEHAVIOR_REVIEW_CHUNK_CHARS = 80_000
BEHAVIOR_REVIEW_OVERLAP = 6           # messages repeated between chunks, and before new ones
BEHAVIOR_ASSISTANT_CHARS = 8_000      # of an answer: cut out, what the user means cannot be quoted
BEHAVIOR_USER_CHARS = 6_000           # so do user turns: one pasted log can be longer than all else
BEHAVIOR_REVIEW_TEMPERATURE = 0.1
BEHAVIOR_REACTION_CHECK_TEMPERATURE = 0.0
BEHAVIOR_MAX_PER_SESSION = 8
BEHAVIOR_FIELD_MAX_CHARS = 200
BEHAVIOR_QUOTE_MAX_CHARS = 500        # as the model gives it, before it is widened
BEHAVIOR_ECHO_MIN_WORDS = 4           # a reaction this long that the agent said before is its own
BEHAVIOR_DISTILL_DIRECT_LIMIT = 100   # reactions shown to the distiller at once
BEHAVIOR_DISTILL_TEMPERATURE = 0.1
BEHAVIOR_MATCH_TEMPERATURE = 0.0
BEHAVIOR_MATCHES_PER_REQUEST = 20     # reactions compared with what is known
BEHAVIOR_CHECK_TEMPERATURE = 0.0
BEHAVIOR_CHECKS_PER_REQUEST = 6
BEHAVIOR_SIMILAR_SHOWN = 15           # per kind. Opposites are nearer than paraphrases, so not few
BEHAVIOR_MIN_SESSIONS = 2             # for an inference without a standing instruction
BEHAVIOR_HALF_LIFE_DAYS = 45          # of a single reaction, when search ranks it
BEHAVIOR_CONTRADICTION_WEIGHT = 1.5
BEHAVIOR_STRENGTH_RATE = 0.5
STANDING_INSTRUCTION_FLOOR = 0.7
BEHAVIOR_SIMILARITY_FLOOR = 0.45      # removes only what is clearly unrelated
# From this many notes on, one is shown beside a message only when it is this much nearer to
# the message than to the other notes.
BEHAVIOR_CROWD = 50
BEHAVIOR_MIN_LEAD = 0.0
BEHAVIOR_MIN_LEAD_INFERENCE = -0.1    # worded for many situations, so near to everything
BEHAVIOR_MAX_RESULTS = 5
BEHAVIOR_MAX_DIRECT = 3
BEHAVIOR_MAX_INFERENCES = 2
BEHAVIOR_MAX_SUCCESSES = 2            # a mistake says more about what to do than praise
BEHAVIOR_SEARCH_LIMIT = 10
GUIDELINE_MAX = 10                    # beside those the user confirmed, which have no limit
GUIDELINE_MAX_CHARS = 120
GUIDELINE_MIN_SESSIONS = 2
GUIDELINE_MIN_CONTEXTS = 2
GUIDELINE_ENTER = 0.6
GUIDELINE_EXIT = 0.4                  # for one that is a guideline already
GUIDELINE_HALF_LIFE_DAYS = 180        # of support, and only against a contradiction
GUIDELINE_STALE_DAYS = 30
SIGNAL_GAP_MIN_SECONDS = 600
SIGNAL_GAP_MAX_SECONDS = 43_200       # longer means the user went away
SIGNAL_GAP_BASELINE_MULTIPLE = 4.0
SIGNAL_GAP_DEFAULT_BASELINE = 300     # with fewer gaps than the next line says
SIGNAL_GAP_MIN_GAPS = 4
SIGNAL_REPEAT_SIMILARITY = 0.85
SIGNAL_REPEAT_LOOKBACK = 3            # user messages
SIGNAL_REPEAT_MIN_WORDS = 4           # "yes" after "yes" is no repeated request
SIGNAL_RESTART_SECONDS = 1_800
SIGNAL_RESTART_SIMILARITY = 0.75
SIGNAL_EMBED_CHARS = 1_000

# Forgetting. The mark takes the place of every character, so that the positions of other
# notes stay right. Not "█": people paste progress bars, but nobody types this one.
FORGOTTEN_CHAR = "␡"
FORGOTTEN_SHOWN = "[forgotten]"       # what a model and the user see of a run of them
FORGET_MIN_SQLITE = (3, 42, 0)        # the first whose FTS5 can overwrite what it deletes
FORGET_PREVIEW_LINES = 10             # items per list in a preview's text; its data has all
FORGET_SIMILAR_SHOWN = 5              # memories that say nearly the same and stay

# Raw messages
MESSAGE_CHUNK_CHARS = 1_000           # indexed in pieces of whole sentences
RAW_MESSAGE_RESULTS = 3
WHEN_VECTOR_SUFFIX = "#when"          # a note's second vector, for its "when it matters" line
CORRECTED_MIN_WORDS = 3               # a shorter corrected note is found in too many messages
FOLLOW_UP_WINDOW = 3                  # user messages after a found one that may take it back
# A sentence that opens like this may take back the one before it, and a message
# the one before that. Phrases are matched in lower case, after a filler such as
# "well" or "anyway" if there is one. A bare "no" is too common ("no one came",
# "no problem"), so it needs a comma or a word that restates.
RETRACTION_OPENINGS = (
    "no,", "no.", "no -", "no it's", "no its", "no i", "no that", "no wait", "no sorry", "nope",
    "actually", "i meant", "correction", "oops", "scratch that", "strike that",
    "that's wrong", "that's not right", "that's incorrect", "i take that back",
    "never mind", "nevermind", "nvm", "kidding", "just kidding", "joking",
    "just joking", "jk",
)

# Exact quotes
EXTRACT_MAX_CHARS = 12_000            # longer messages keep their head and tail for the LLM
CONTEXT_TURN_MAX_CHARS = 1_500        # same, for each preceding turn
QUOTE_RETRIES = 1                     # times the Extractor is told which quote failed
CONTEXT_QUOTE_MAX_CHARS = 300
REPLY_MAX_CHARS = 3_000               # of the assistant's reply, searched for the outcome of a request
OUTCOME_QUOTE_MAX_CHARS = 300
TITLE_MAX_CHARS = 100                 # of a conversation's title, for a model or the user
UNCLEAR_WORD_MAX_WORDS = 4            # "it", "the other one"
UNCLEAR_MEANING_MAX_CHARS = 80
UNCLEAR_ANSWER_MAX_CHARS = 120
SHORT_REPLY_MAX_WORDS = 8             # one whose context fails gets the end of the last answer
PASSAGE_MAX_CHARS = 800
TIMEZONE_ENV = "MNEMOSYNE_TIMEZONE"   # used when a message carries no timezone
DEFAULT_TIMEZONE = "UTC"

# Task retries: the wait before each re-attempt of a failed derive task. Together
# with DERIVE_MAX_ATTEMPTS this rides out roughly seven hours of provider outage
# before a task is parked as dead_letter, from where it can still be requeued.
DERIVE_MAX_ATTEMPTS = 6
TASK_RETRY_DELAYS = [30.0, 120.0, 600.0, 3600.0, 21600.0]

# Phase 3: Retrieval scoring
DECAY_HALF_LIFE_DAYS = 90           # since the user said it; longer for what is important
DECAY_FLOOR = 0.7                   # what age leaves at least, so that it only nudges
DECAY_IMPORTANCE_FACTOR = 0.8
DECAY_MEMORY_THRESHOLD = 100        # disabled below this count
DECAY_RAMP_MAX = 1000               # full effect at this count

PROVENANCE_WEIGHTS = {
    "organic": 1.0,
    "user_confirmed": 0.8,
    "agent_prompted": 0.5,
    "inferred": 0.3,
}

# A correction is stored as user_confirmed but is the user's own statement, not
# agreement with the agent, so it is not discounted. Fused rank scores are so
# close together that 0.8 would push a top-ranked correction down ~15 places.
CORRECTION_PROVENANCE_WEIGHT = 1.0

INFERENCE_DISCOUNT = 0.7            # inferences weighted lower than observations

MMR_SIMILARITY_THRESHOLD = 0.90

# Newest first among statements of the same thing. A newer note moves up to an
# older one only if their embeddings are this alike AND the query finds it about
# as relevant. Similarity alone cannot tell an update ("vacation in Cuba" after
# "in Miami", 0.89) from a second true fact ("I like bananas", 0.87); relevance
# can, so both are required. Nothing is removed, only reordered.
RECENCY_SIMILARITY_THRESHOLD = 0.78
RECENCY_RELEVANCE_RATIO = 0.992       # newer ColBERT score / older ColBERT score
RECENCY_FALLBACK_RATIO = 0.95         # same, on composite scores without ColBERT

RETRIEVAL_FTS_LIMIT = 30
RETRIEVAL_VECTOR_LIMIT = 30
RETRIEVAL_FINAL_LIMIT = 10
RETRIEVAL_POOL_LIMIT = 30             # best candidates kept once relevance is known

# --- Phase 4: Intelligence layer ---

# ColBERT reranking
COLBERT_MODEL = "answerdotai/answerai-colbert-small-v1"
COLBERT_TOP_N = 10
COLBERT_LOAD_RETRY_SECONDS = 300.0    # wait before retrying a model that failed to load
# Share of the final score taken by ColBERT relevance; the rest is the composite
# score (rank fusion x decay x provenance x ...), both scaled to [0, 1].
COLBERT_BLEND_WEIGHT = 0.7
# Smallest ColBERT spread, as a fraction of the best score, stretched to the full
# [0, 1] range. Keeps near-ties near-tied so that feedback can still reorder them.
# This model puts 30 unrelated notes within 0.01 to 0.04 of the best score, so a
# larger value would flatten real differences and let the composite decide.
COLBERT_MIN_SPREAD = 0.02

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
PROFILE_MAX_FACTS = 30                # limits are always included and do not count
SECTION_LIMITS = "limits"
SECTION_LIMITS_OF_OTHERS = "limits_of_others"  # the people and pets around the user
PROFILE_LIMIT_SECTIONS = [SECTION_LIMITS, SECTION_LIMITS_OF_OTHERS]
# What kind of limit it is, in the order of the card. It is kept in the statement's tags.
LIMIT_PROMISE = "promise"
LIMIT_MONEY = "money"
LIMIT_KINDS = ["body", "fear", "diet", "house", LIMIT_PROMISE, LIMIT_MONEY]
# A missed one of these can hurt somebody, so either model may name it. The checker alone
# decides about the others.
LIMIT_KINDS_THAT_HURT = ["body", "fear", "diet"]
BUDGET_ON_CARD_DAYS = 180             # after that it was for something bought long ago
LIMITS_WITH_QUOTES = 30               # with more, an agent's card shows the lines alone
PROFILE_SECTIONS = [
    *PROFILE_LIMIT_SECTIONS, "preferences", "identity", "professional", "relationships",
]

# --- Phase 5: Background processes ---

# ColBERT token dimensions
COLBERT_TOKEN_DIM = 96

# Relations between similar notes
RELATION_SIMILARITY_FLOOR = 0.70
RELATION_MAX_NEIGHBORS = 5
RELATION_PRECEDING_MESSAGES = 3       # a short correction rarely resembles what it corrects
RELATION_MAX_RECENT = 6               # the most similar notes from around the message, no floor
RELATION_PAIRS_PER_REQUEST = 15
RELATION_SAME_MIN_SHARED = 0.5        # of the telling words of the note with more of them
RELATION_SAID_BEFORE_CHARS = 300      # of the turn before a note that points at something

# Dreamer statements and their verification
DREAM_NOTES_PER_CYCLE = 200
DREAM_SKIP_EPHEMERAL_DAYS = 30        # what was over in days is not dreamed about if it was said longer ago
# Only below this emotional weight. "My eyes were streaming while we mowed" is over by
# evening and still tells of an allergy. Of 20 such messages the lowest had 0.3.
DREAM_SKIP_EPHEMERAL_MAX_WEIGHT = 0.25
STATEMENT_NEW_NOTES = 20              # waiting notes per request; each is in exactly one
STATEMENT_GROUP_NOTES = 40            # with the known notes most like them
STATEMENT_NEIGHBOR_SIMILARITY = 0.60
STATEMENT_KNOWN_SHOWN = 15            # existing statements per request
STATEMENT_REPLY_CHARS = 500           # of the assistant reply that followed a note
STATEMENT_MAX_CHARS = 200
STATEMENT_WHEN_MAX_CHARS = 300
STATEMENT_QUOTE_MIN_WORDS = 3         # unless the note is shorter
PATTERN_MIN_OCCASIONS = 2             # facts and rules need one quote
VERIFY_CLAIMS_PER_REQUEST = 10
VERIFY_SIMILAR_SHOWN = 8              # other statements that may say the same
VERIFY_QUOTES_SHOWN = 12              # the newest ones behind a statement
EVIDENCE_SHOWN = 3                    # quotes under a statement in results

# Importance = emotional weight and how often it came up
IMPORTANCE_EMOTIONAL_WEIGHT = 0.6
IMPORTANCE_FREQUENCY_WEIGHT = 0.4
IMPORTANCE_FREQUENCY_RATE = 0.15

# Dreamer — Gemini Batch API, or concurrent chat requests on another provider
DREAMER_REQUEST_TIMEOUT = 300.0       # chat providers only; Dreamer prompts are long
DREAMER_POLL_MAX_ERRORS = 5           # consecutive failed polls before giving up
GEMINI_MODEL = "gemini-3-flash-preview"
DREAMER_TEMPERATURE = 0.3
DREAMER_POLL_INTERVAL = 30.0
DREAMER_MAX_POLL_TIME = 86400
DREAMER_LINK_TEMPERATURE = 0.3
LINK_NOTES_PER_REQUEST = 20
# For requests that do not reason. Now and then a model repeats itself without end; the
# reply is then cut off here, cannot be read, and is asked for again.
DREAMER_MAX_OUTPUT_TOKENS = 8_000
THINKING_MINIMAL = "minimal"          # Gemini's name for hardly any reasoning
DREAMER_STATEMENT_TEMPERATURE = 0.3
DREAMER_RELATION_TEMPERATURE = 0.1
DREAMER_VERIFY_TEMPERATURE = 0.0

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
# A rating given on a recalled memory counts only for questions like the one it
# was given on, so that "Useful" for one question does not lift the memory in all.
QVALUE_QUERY_SIMILARITY = 0.86        # rewordings score about this and up, other questions below
QVALUE_QUERY_WEIGHT = 0.15            # boost per thumbs up; clamped to +/- QVALUE_BOOST_CLAMP
QVALUE_QUERY_EVENT_LIMIT = 500        # newest rated questions considered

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
MEMR3_REFLECT_MODEL = "deepseek/deepseek-v3.2"
MEMR3_REFLECT_TEMPERATURE = 0.1
MEMR3_REFLECT_MAX_RETRIES = 2
MEMR3_REFLECT_RETRY_DELAYS = [1.0, 2.0]
MEMR3_ACTION_RETRIEVE = "retrieve"
MEMR3_ACTION_ANSWER = "answer"
MEMR3_ACTION_NOT_FOUND = "not_found"
MEMR3_NOT_FOUND_MIN_SEARCHES = 2      # one search can simply have missed it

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
WEB_DREAM_FILE = "last_dream.json"       # in the data dir
WEB_DREAM_INTERVAL_HOURS = 24
WEB_DREAM_CHECK_SECONDS = 600
WEB_DREAM_AFTER_CORRECTION_SECONDS = 180.0  # after the last of a burst of corrections
WEB_SHUTDOWN_GRACE_SECONDS = 45.0     # must stay under stop_grace_period in deploy/compose.yaml

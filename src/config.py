import os
from dotenv import load_dotenv

load_dotenv()

# OpenAI
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", None)  # None = используем дефолтный OpenAI endpoint
LLM_MODEL = "openai/google/gemini-2.5-flash-lite"
EMBEDDING_MODEL = "openai/text-embedding-3-small"
EMBEDDING_DIM = 1536

# Qdrant
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "analytical_knowledge")

# Chunking
CHUNK_SIZE = 512        # слов
CHUNK_OVERLAP = 128     # слов

# Search
TOP_K = 10
HYBRID_ALPHA = 0.7      # доля векторного поиска (0.0 = только BM25, 1.0 = только вектор)
MIN_RELEVANCE_SCORE = 0.6
MIN_RELEVANT_CHUNKS = 5

# Hypothesis evaluation
LAMBDA_PENALTY = 1.5
CONFIRMED_THRESHOLD = 0.75
UNCERTAIN_THRESHOLD = 0.45

# Limits
MAX_FEEDBACK_ITERATIONS = int(os.getenv("MAX_FEEDBACK_ITERATIONS", "2"))
MAX_HYPOTHESES = 5

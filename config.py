
import os
from dotenv import load_dotenv
from supabase import create_client, Client
from sentence_transformers import SentenceTransformer

load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_KEY")

supabase: Client = create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)

# HuggingFace sentence-transformers model
# You can swap to any other model from https://huggingface.co/sentence-transformers
MODEL_NAME = "all-mpnet-base-v2"
model = SentenceTransformer(MODEL_NAME)  # 768-dim embeddings[web:25][web:29]

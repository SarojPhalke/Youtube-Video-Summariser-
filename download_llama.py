import os
from dotenv import load_dotenv
from huggingface_hub import snapshot_download

# Load environment variables from .env file
load_dotenv()

# Retrieve the token from .env
HF_TOKEN = os.getenv("HF_TOKEN")

# Verify the token is loaded (optional sanity check)
if not HF_TOKEN:
    raise ValueError("HF_TOKEN not found. Please ensure it’s defined in your .env file.")

# Download the model
snapshot_download(
    repo_id="meta-llama/Llama-2-7b",
    local_dir="./LLaMA-2-7b",
    resume_download=True,
    max_workers=2,
    token=HF_TOKEN
)

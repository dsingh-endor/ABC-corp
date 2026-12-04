# app.py
from transformers import AutoModel, pipeline
from huggingface_hub import hf_hub_download

AutoModel.from_pretrained("bert-base-uncased")
pipeline("text-generation", model="Qwen/Qwen3-0.6B")
hf_hub_download(repo_id="sentence-transformers/all-MiniLM-L6-v2", filename="config.json")

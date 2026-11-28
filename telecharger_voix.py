"""Télécharge les voix MMS utilisées pour la lecture à voix haute (une seule fois, ~145 Mo par voix)."""
import os
from huggingface_hub import snapshot_download

HERE = os.path.dirname(os.path.abspath(__file__))
for code in ["tap", "kin", "run", "fra"]:   # kitaabwa, mashi (voix kinyarwanda), kihavu (voix kirundi), français
    dest = os.path.join(HERE, "model", "tts", f"mms-tts-{code}")
    if not os.path.exists(os.path.join(dest, "config.json")):
        print("Téléchargement de la voix", code, "...")
        snapshot_download(f"facebook/mms-tts-{code}", local_dir=dest,
                          allow_patterns=["*.json", "*.safetensors", "README.md"])
print("Voix prêtes.")

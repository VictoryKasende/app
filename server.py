"""Application web Kongo MT (IndabaX RDC 2026) : serveur local, fonctionne sans internet.

Lancement :  python server.py      puis ouvrir http://localhost:8000
Modèle attendu dans  app/model/kongo_ct2/  (ou variable d'environnement KONGO_MODEL).
"""
import os
import threading

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from kongo_text import LANGS, KongoTranslator
from kongo_tts import KongoTTS

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.environ.get("KONGO_MODEL", os.path.join(HERE, "model", "kongo_ct2"))
TTS_DIR = os.environ.get("KONGO_TTS", os.path.join(HERE, "model", "tts"))
MAX_CHARS = 3000

app = FastAPI(title="Kongo MT", docs_url="/api/docs")
app.mount("/static", StaticFiles(directory=os.path.join(HERE, "static")), name="static")

translator, load_error = None, None
lock = threading.Lock()   # une traduction à la fois : le processeur est déjà utilisé à fond

try:
    translator = KongoTranslator(MODEL_DIR)
    print(f"Modèle chargé : {MODEL_DIR}")
except Exception as e:   # l'interface s'affiche quand même et explique le problème
    load_error = f"Modèle introuvable ou illisible dans {MODEL_DIR} ({e.__class__.__name__}: {e})"
    print("ATTENTION :", load_error)


tts = KongoTTS(TTS_DIR)
print("Voix disponibles :", tts.voices() or "aucune")


def _warm_up_tts():
    """Charge les voix en arrière-plan au démarrage : le premier clic sur 🔊 n'attend pas."""
    for lang in tts.voices():
        if lang == "fr":   # le français est lu par le navigateur
            continue
        try:
            tts.synth("a", lang)
        except Exception as e:
            print("Voix", lang, "non chargée :", e)
    print("Voix prêtes.", flush=True)


threading.Thread(target=_warm_up_tts, daemon=True).start()


class TranslateRequest(BaseModel):
    text: str = Field(max_length=MAX_CHARS)
    src: str
    tgt: str


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "static", "index.html"))


@app.get("/api/status")
def status():
    return {"ready": translator is not None, "error": load_error, "langs": LANGS, "max_chars": MAX_CHARS,
            "voices": tts.voices(),
            "model": (translator.info.get("source_model", "") if translator else "")}


@app.post("/api/translate")
def translate(req: TranslateRequest):
    if translator is None:
        raise HTTPException(503, load_error)
    if not req.text.strip():
        return {"translation": "", "seconds": 0, "sentences": 0}
    try:
        with lock:
            return translator.translate(req.text, req.src, req.tgt)
    except ValueError as e:
        raise HTTPException(400, str(e))


class SpeakRequest(BaseModel):
    text: str = Field(max_length=MAX_CHARS)
    lang: str


@app.post("/api/speak")
def speak(req: SpeakRequest):
    """Lecture à voix haute : renvoie un fichier WAV."""
    try:
        return Response(tts.synth(req.text, req.lang), media_type="audio/wav")
    except ValueError as e:
        raise HTTPException(400, str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8000)))

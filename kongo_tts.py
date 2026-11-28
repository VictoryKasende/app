"""Lecture à voix haute (synthèse vocale MMS de Meta, modèles VITS, sur CPU et sans internet).

Voix disponibles : kitaabwa (vraie voix taabwa), mashi et kihavu (voix empruntées à des langues voisines),
français (secours si le navigateur n'a pas de voix française). Pas de voix pour le lingombe et le kiyansi.
"""
import io
import os
import threading
import unicodedata
import wave

from kongo_text import split_sentences

# langue de l'application -> (code de la voix MMS, libellé affiché)
TTS_VOICE = {
    "tap": ("tap", "Voix kitaabwa"),
    "shr": ("kin", "Voix kinyarwanda (approximative)"),
    "hav": ("run", "Voix kirundi (approximative)"),
    "fr":  ("fra", "Voix française"),
}


class KongoTTS:
    def __init__(self, root, threads=4):
        self.root = root
        self.threads = threads
        self.models = {}
        self.lock = threading.Lock()

    def path(self, code):
        return os.path.join(self.root, f"mms-tts-{code}")

    def voices(self):
        """Langues lisibles (voix présente sur le disque) -> libellé."""
        return {lang: label for lang, (code, label) in TTS_VOICE.items()
                if os.path.exists(os.path.join(self.path(code), "config.json"))}

    def _load(self, code):
        if code not in self.models:
            import torch
            from transformers import AutoTokenizer, VitsModel
            torch.set_num_threads(self.threads)
            tok = AutoTokenizer.from_pretrained(self.path(code))
            model = VitsModel.from_pretrained(self.path(code)).eval()
            self.models[code] = (tok, model, set(tok.get_vocab()))
        return self.models[code]

    @staticmethod
    def _prepare(text, vocab):
        """Garde les caractères connus de la voix ; â, î, ɛ… sont ramenés à leur lettre de base si besoin."""
        out = []
        for ch in unicodedata.normalize("NFC", text.lower()):
            if ch in vocab:
                out.append(ch)
            elif ch.isspace():
                out.append(" ")
            else:
                base = unicodedata.normalize("NFD", ch)[0]
                base = {"ɛ": "e", "ɔ": "o"}.get(base, base)
                if base in vocab:
                    out.append(base)
                elif ch in ",;:.!?«»\"()-–—":
                    out.append(",") if "," in vocab else out.append(" ")
        return " ".join("".join(out).split())

    def synth(self, text, lang):
        """Renvoie un fichier WAV (bytes) avec la lecture du texte."""
        import numpy as np
        import torch
        if lang not in TTS_VOICE or lang not in self.voices():
            raise ValueError("pas de voix pour cette langue")
        code = TTS_VOICE[lang][0]
        with self.lock:
            tok, model, vocab = self._load(code)
            rate = model.config.sampling_rate
            pieces = []
            for para in text.replace("\r\n", "\n").split("\n"):
                for sent in split_sentences(para):
                    clean = self._prepare(sent, vocab)
                    if not clean.strip():
                        continue
                    inputs = tok(clean, return_tensors="pt")
                    if inputs["input_ids"].shape[1] == 0:
                        continue
                    torch.manual_seed(0)   # même texte -> même audio
                    with torch.no_grad():
                        wav = model(**inputs).waveform[0].numpy()
                    pieces += [wav, np.zeros(int(rate * 0.35), dtype=np.float32)]
            if not pieces:
                raise ValueError("rien à lire")
            audio = np.concatenate(pieces)
        audio = np.clip(audio / max(1e-6, float(np.abs(audio).max())) * 0.9, -1, 1)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
            w.writeframes((audio * 32767).astype("<i2").tobytes())
        return buf.getvalue()

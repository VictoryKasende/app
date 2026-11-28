"""Traduction Kongo MT avec le modèle compressé (CTranslate2 int8).

Reprend exactement le prétraitement et le post-traitement du notebook d'entraînement
(notebooks/kongo_nllb.py) : sans eux, la qualité baisse.
"""
import json
import os
import re
import time
import unicodedata

LANGS = {
    "fr":  {"name": "Français", "native": "Français", "region": "Langue officielle"},
    "shr": {"name": "Shi", "native": "Mashi", "region": "Sud-Kivu, autour de Bukavu"},
    "ngc": {"name": "Ngombe", "native": "Lingombe", "region": "Équateur, Mongala"},
    "yns": {"name": "Yansi", "native": "Kiyansi", "region": "Kwilu, Mai-Ndombe"},
    "tap": {"name": "Taabwa", "native": "Kitaabwa", "region": "Tanganyika, Haut-Katanga"},
    "hav": {"name": "Havu", "native": "Kihavu", "region": "Sud-Kivu, île d'Idjwi"},
}
# Étiquette NLLB réutilisée pour chaque langue (identique à l'entraînement)
LANG_TAG = {"fr": "fra_Latn", "shr": "kin_Latn", "hav": "run_Latn", "ngc": "lin_Latn",
            "yns": "kon_Latn", "tap": "bem_Latn"}

CHAR_MAP = {"­": "", "ԑ": "ɛ", "Ԑ": "Ɛ", "ↄ": "ɔ", "Ↄ": "Ɔ"}
PLACEHOLDER = {"«": "<<", "»": ">>", "–": "~", "—": "|", "…": "..."}


def clean(s):
    s = unicodedata.normalize("NFC", str(s))
    for a, b in {**CHAR_MAP, **PLACEHOLDER}.items():
        s = s.replace(a, b)
    return re.sub(r"\s+", " ", s).strip()


def collapse_runs(text, min_run=3):
    """« alinda alinda alinda alinda » -> « alinda » (boucles de répétition du modèle)."""
    words, out, i = text.split(), [], 0
    while i < len(words):
        j = i
        while j + 1 < len(words) and words[j + 1] == words[i]:
            j += 1
        out += [words[i]] if j - i + 1 >= min_run else words[i:j + 1]
        i = j + 1
    return " ".join(out)


def postprocess(text, lang):
    for a, b in PLACEHOLDER.items():
        text = text.replace(b, a)
    text = collapse_runs(re.sub(r"\s+", " ", text).strip())
    return unicodedata.normalize("NFD" if lang == "yns" else "NFC", text)


def split_sentences(paragraph):
    """Le modèle a appris sur des versets : on traduit phrase par phrase."""
    parts = re.split(r"(?<=[.!?;])\s+(?=[«\"'(\[A-ZÀ-ÖØ-ÞƐƆ0-9])", paragraph.strip())
    out = []
    for p in parts:   # coupe encore les phrases très longues sur les deux-points / virgules
        while len(p) > 400:
            cut = max(p.rfind(", ", 0, 400), p.rfind(": ", 0, 400))
            if cut < 100:
                break
            out.append(p[:cut + 1]); p = p[cut + 2:]
        out.append(p)
    return [p for p in out if p.strip()]


class KongoTranslator:
    def __init__(self, model_dir, threads=None, beam_size=4):
        import ctranslate2
        from tokenizers import Tokenizer
        self.model_dir = model_dir
        self.tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        self.tr = ctranslate2.Translator(model_dir, device="cpu", compute_type="int8", inter_threads=1,
                                         intra_threads=threads or max(1, (os.cpu_count() or 4) // 2))
        self.beam_size = beam_size
        info = os.path.join(model_dir, "kongo_info.json")
        self.info = json.load(open(info, encoding="utf-8")) if os.path.exists(info) else {}
        for tag in LANG_TAG.values():
            assert self.tok.token_to_id(tag) is not None, f"étiquette {tag} absente du tokenizer"

    def _encode(self, text, src):
        return [LANG_TAG[src]] + self.tok.encode(clean(text), add_special_tokens=False).tokens + ["</s>"]

    def translate(self, text, src, tgt):
        if src not in LANG_TAG or tgt not in LANG_TAG or src == tgt:
            raise ValueError("paire de langues non prise en charge")
        if (src == "fr") == (tgt == "fr"):
            raise ValueError("le modèle traduit du français vers une langue locale, ou l'inverse")
        t0 = time.time()
        paragraphs = text.replace("\r\n", "\n").split("\n")
        sents, where = [], []
        for pi, para in enumerate(paragraphs):
            for s in split_sentences(para):
                where.append(pi); sents.append(s)
        out_par = [[] for _ in paragraphs]
        if sents:
            batch = [self._encode(s, src) for s in sents]
            res = self.tr.translate_batch(
                batch, target_prefix=[[LANG_TAG[tgt]]] * len(batch), beam_size=self.beam_size,
                max_batch_size=8, max_decoding_length=min(400, int(max(map(len, batch)) * 1.6) + 10))
            for pi, r in zip(where, res):
                ids = [self.tok.token_to_id(t) for t in r.hypotheses[0][1:]]
                out_par[pi].append(postprocess(self.tok.decode([i for i in ids if i is not None],
                                                               skip_special_tokens=True), tgt))
        translation = "\n".join(" ".join(p) for p in out_par)
        return {"translation": translation, "seconds": round(time.time() - t0, 2), "sentences": len(sents)}

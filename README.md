# Kongo MT — application web de traduction

Traduction français ⇄ mashi, lingombe, kiyansi, kitaabwa, kihavu avec le modèle du Kongo MT Challenge
(NLLB-200 1.3B affiné, compressé en int8). Tout tourne **sur le PC, sans internet**.

## Lancer

Dans PowerShell, depuis ce dossier :

```powershell
.\lancer.ps1
```

Le navigateur s'ouvre sur http://localhost:8000. Pour arrêter : `Ctrl + C` dans la fenêtre PowerShell.

Le premier lancement installe les dépendances dans `.venv` (connexion internet nécessaire une seule fois).

## Le modèle

Il doit se trouver dans `model/kongo_ct2/` (fichiers `model.bin`, `tokenizer.json`, `config.json`…).
Il est produit par le notebook Kaggle `notebooks/kongo_ct2_export.ipynb` (`kongo_ct2.zip` à décompresser
dans `model/`). Pour passer à un autre modèle, remplacer ce dossier : l'application ne change pas.

## Lecture à voix haute (🔊)

| Langue | Voix |
|---|---|
| Français | voix française de Windows (via le navigateur) ; secours : voix MMS française |
| Kitaabwa | voix MMS taabwa (vraie voix de la langue) |
| Mashi | voix MMS kinyarwanda : **approximative** (langue voisine) |
| Kihavu | voix MMS kirundi : **approximative** (langue voisine) |
| Lingombe, Kiyansi | aucune voix disponible : le bouton n'apparaît pas |

Les voix sont dans `model/tts/` (`telecharger_voix.py` les télécharge si besoin). Elles sont préchargées au
démarrage du serveur. Voix MMS de Meta : licence CC-BY-NC 4.0. Faire écouter les voix approximatives par un
locuteur natif avant une démonstration publique.

## Fichiers

| Fichier | Rôle |
|---|---|
| `server.py` | Serveur FastAPI : page web + API `/api/translate` |
| `kongo_tts.py` | Lecture à voix haute (voix MMS, API `/api/speak`) |
| `kongo_text.py` | Nettoyage du texte (identique à l'entraînement), découpage en phrases, traduction |
| `static/index.html` | Interface (une seule page, sans dépendance internet) |
| `static/examples.json` | Exemples tirés de la validation (versets jamais vus à l'entraînement) |

## Limites

Modèle appris sur des textes bibliques : le vocabulaire moderne est moins bien traduit. Faire relire par un
locuteur natif avant toute diffusion. Modèle dérivé de NLLB-200 : licence CC-BY-NC 4.0 (usage non commercial).

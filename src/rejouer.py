import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
orig, rejeu = ROOT / "artifacts", ROOT / "artifacts" / "rejeu"

r = subprocess.run([sys.executable, str(ROOT / "src" / "entrainement.py"), "--out", str(rejeu)],
                   capture_output=True, text=True)
if r.returncode:
    sys.exit(r.stderr)

m1 = json.loads((orig / "manifeste_reproductibilite.json").read_text(encoding="utf-8"))
m2 = json.loads((rejeu / "manifeste_reproductibilite.json").read_text(encoding="utf-8"))
cmp1 = pd.read_csv(orig / "comparaison_modeles.csv").drop(columns="fit_s")
cmp2 = pd.read_csv(rejeu / "comparaison_modeles.csv").drop(columns="fit_s")
p1 = pd.read_csv(orig / "predictions_reference_avant_sauvegarde.csv")
p2 = pd.read_csv(rejeu / "predictions_reference_avant_sauvegarde.csv")

print("Même empreinte de données        :", m1["donnees"]["sha256"] == m2["donnees"]["sha256"])
print("Même modèle retenu               :", m1["modele_retenu"] == m2["modele_retenu"])
print("Même seuil                       :", m1["seuil_decision"] == m2["seuil_decision"], m1["seuil_decision"])
print("Tableau de métriques identique   :", cmp1.equals(cmp2))
print("Écart max des probabilités       :", f"{np.abs(p1.proba_retard - p2.proba_retard).max():.3e}")
print("Même empreinte du fichier joblib :", m1["artefacts"]["sha256_pipeline"] == m2["artefacts"]["sha256_pipeline"],
      "(un pickle peut différer sans que le modèle diffère, les probabilités font foi)")

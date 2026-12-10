import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
dossier = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "artifacts"

sortie = dossier / "predictions_apres_rechargement.csv"
cmd = [sys.executable, str(ROOT / "src" / "predict.py"), "--csv", str(dossier / "entrees_reference.csv"),
       "--artefacts", str(dossier), "--sortie", str(sortie)]
print("Processus indépendant :", " ".join(cmd))
r = subprocess.run(cmd, capture_output=True, text=True)
print(r.stdout, r.stderr)
if r.returncode:
    sys.exit("Échec du script de prédiction")

avant = pd.read_csv(dossier / "predictions_reference_avant_sauvegarde.csv")
apres = pd.read_csv(sortie)
assert (avant["colis_id"] == apres["colis_id"]).all(), "Ordre / identifiants différents"
ecart = np.abs(avant["proba_retard"] - apres["proba_retard"])
print(f"Entrées comparées            : {len(avant)}")
print(f"Écart absolu max des probas  : {ecart.max():.3e}")
print(f"Probabilités identiques (1e-12) : {bool(np.allclose(avant.proba_retard, apres.proba_retard, atol=1e-12, rtol=0))}")
import json
seuil = json.loads((dossier / "manifeste_reproductibilite.json").read_text(encoding="utf-8"))["seuil_decision"]
alertes_ok = bool(((avant["proba_retard"] >= seuil).astype(int) == apres["alerte"]).all())
print(f"Alertes identiques (seuil {seuil:.4f}) : {alertes_ok}")

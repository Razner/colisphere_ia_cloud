import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  
from colisphere_features import ARTIFACTS, REQUEST_COLUMNS  


def charger(dossier: Path = ARTIFACTS):
    pipe = joblib.load(dossier / "pipeline_retard.joblib")
    manifeste = json.loads((dossier / "manifeste_reproductibilite.json").read_text(encoding="utf-8"))
    return pipe, manifeste["seuil_decision"], manifeste


def predire(demandes: pd.DataFrame, pipe, seuil: float) -> pd.DataFrame:
    manquantes = [c for c in REQUEST_COLUMNS if c not in demandes.columns]
    if manquantes:
        raise SystemExit(f"Demande incompatible, colonnes manquantes : {manquantes}")
    proba = pipe.predict_proba(demandes[REQUEST_COLUMNS])[:, 1]
    sortie = pd.DataFrame({"proba_retard": proba, "alerte": (proba >= seuil).astype(int)}, index=demandes.index)
    if "colis_id" in demandes.columns:
        sortie.insert(0, "colis_id", demandes["colis_id"])
    return sortie


def lire_entree(args) -> pd.DataFrame:
    if args.json:
        brut = args.json
        texte = brut if brut.lstrip().startswith(("{", "[")) else Path(brut).read_text(encoding="utf-8")
        obj = json.loads(texte)
        return pd.DataFrame(obj if isinstance(obj, list) else [obj])
    return pd.read_csv(args.csv, dtype={"code_postal": "string"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--json", help="chemin d'un fichier JSON ou chaîne JSON (une demande ou une liste)")
    g.add_argument("--csv", help="fichier CSV de demandes")
    ap.add_argument("--artefacts", default=str(ARTIFACTS))
    ap.add_argument("--sortie", help="CSV de sortie (sinon affichage)")
    a = ap.parse_args()
    pipe, seuil, _ = charger(Path(a.artefacts))
    res = predire(lire_entree(a), pipe, seuil)
    if a.sortie:
        res.to_csv(a.sortie, index=False)
        print(f"{len(res)} prédictions écrites dans {a.sortie}")
    else:
        print(res.to_string(index=False))
    print(f"(seuil de décision : {seuil:.4f})", file=sys.stderr)

"""M03 A : décide si le challenger peut devenir champion.

Les règles chiffrées ci-dessous sont des hypothèses métier. Elles sont
justifiées dans docs/J2.md.
"""
import json

import mlflow
import pandas as pd
from mlflow import MlflowClient

from src.registry.outils import REQUEST_COLUMNS, SORTIE, charger_modele

uri = "http://127.0.0.1:5000"
mlflow.set_tracking_uri(uri)
client = MlflowClient(tracking_uri=uri)
name = "Colisphere-Retard"

# ---- Règles de promotion (hypothèses métier) --------------------------------
GAIN_RAPPEL_MIN = 0.01        # le challenger doit trouver au moins 1 point de retards en plus
PRECISION_MIN = 0.50          # même contrainte qu'en J1 : une alerte sur deux doit être juste
PERTE_AUC_MAX = 0.005         # le classement des colis ne doit pas se dégrader
PERTE_RAPPEL_SEGMENT_MAX = 0.05   # aucun segment ne perd plus de 5 points de rappel
SEGMENT_EFFECTIF_MIN = 100    # segments trop petits ignorés...
SEGMENT_RETARDS_MIN = 30      # ...ou avec trop peu de retards pour mesurer un rappel
HAUSSE_ALERTES_MAX = 0.03     # +3 points de taux d'alertes au maximum
TAUX_ALERTES_MAX = 0.55       # plafond absolu de charge pour les équipes
# -----------------------------------------------------------------------------


def decision(controles):
    refus = [nom for nom, ok in controles.items() if not ok]
    return not refus, refus


assert decision({"qualite": True}) == (True, [])
assert decision({"qualite": False}) == (False, ["qualite"])


def controles_performance(champ: dict, chall: dict, segs_champ, segs_chall) -> dict:
    """champ, chall : lignes du tableau global (seuil propre).
    segs_* : liste de dicts du tableau par segment."""
    cles = ("recall", "precision", "roc_auc", "taux_alertes")
    manquantes = any(d is None or any(pd.isna(d.get(k)) for k in cles)
                     for d in (champ, chall))
    if manquantes or not segs_champ or not segs_chall:
        # Données absentes : on bloque, on ne devine pas.
        return {"metriques_disponibles": False}

    qualite = (chall["recall"] >= champ["recall"] + GAIN_RAPPEL_MIN
               and chall["precision"] >= PRECISION_MIN
               and chall["roc_auc"] >= champ["roc_auc"] - PERTE_AUC_MAX)

    base = {(s["segment"], s["valeur"]): s for s in segs_champ}
    segments_ok = True
    for s in segs_chall:
        ref = base.get((s["segment"], s["valeur"]))
        if ref is None or s["effectif"] < SEGMENT_EFFECTIF_MIN or s["retards"] < SEGMENT_RETARDS_MIN:
            continue
        if s["rappel"] < ref["rappel"] - PERTE_RAPPEL_SEGMENT_MAX:
            segments_ok = False

    charge = (chall["taux_alertes"] <= champ["taux_alertes"] + HAUSSE_ALERTES_MAX
              and chall["taux_alertes"] <= TAUX_ALERTES_MAX)

    return {"metriques_disponibles": True, "qualite_globale": bool(qualite),
            "protection_segments": bool(segments_ok), "charge_alertes": bool(charge)}


def controles_contrat(version_champ: str, version_chall: str) -> dict:
    """Signature, variables, préparation, classes, seuil, rechargement."""
    res = {}
    try:
        mc = charger_modele(f"models:/{name}/{version_champ}")
        mn = charger_modele(f"models:/{name}/{version_chall}")
        res["rechargeable"] = True
    except Exception as e:
        print("Rechargement impossible :", e)
        return {"rechargeable": False}

    def signature(v):
        info = mlflow.models.get_model_info(f"models:/{name}/{v}")
        return [(c.name, str(c.type)) for c in info.signature.inputs] if info.signature else None

    sc, sn = signature(version_champ), signature(version_chall)
    res["signature_identique"] = sc is not None and sc == sn
    res["variables_attendues"] = sn is not None and [n for n, _ in sn] == REQUEST_COLUMNS

    def prep(m):  # même étape de préparation des variables
        f = m.named_steps.get("features")
        return list(getattr(f, "OUT_COLS", [])) if f is not None else None

    res["preparation_identique"] = prep(mc) is not None and prep(mc) == prep(mn)
    res["classes_identiques"] = list(mc.classes_) == list(mn.classes_) == [0, 1]

    def seuil(v):
        t = client.get_model_version(name, v).tags.get("seuil")
        return float(t) if t else None

    s = seuil(version_chall)
    res["seuil_documente"] = s is not None and 0 < s < 1
    return res


def appliquer(champ_v: str, chall_v: str):
    g = pd.read_csv(SORTIE / "comparaison_globale.csv", dtype={"version": str})
    s = pd.read_csv(SORTIE / "comparaison_segments.csv", dtype={"version": str})
    g, s = g[g.seuil_mode == "propre"], s[s.seuil_mode == "propre"]

    def ligne(v):
        r = g[g.version == v]
        return r.iloc[0].to_dict() if len(r) else None

    controles = {}
    controles.update(controles_contrat(champ_v, chall_v))
    controles.update(controles_performance(
        ligne(champ_v), ligne(chall_v),
        s[s.version == champ_v].to_dict("records"),
        s[s.version == chall_v].to_dict("records")))
    return controles


if __name__ == "__main__":
    # --- Tests de la fonction avec des valeurs FICTIVES (pas des résultats réels)
    fictif_champ = {"recall": 0.80, "precision": 0.52, "roc_auc": 0.84, "taux_alertes": 0.45}
    fictif_ok = {"recall": 0.83, "precision": 0.52, "roc_auc": 0.84, "taux_alertes": 0.46}
    seg = [{"segment": "meteo", "valeur": "normal", "effectif": 500, "retards": 100, "rappel": 0.80}]
    seg_ok = [{**seg[0], "rappel": 0.82}]
    seg_ko = [{**seg[0], "rappel": 0.60}]
    acc, _ = decision(controles_performance(fictif_champ, fictif_ok, seg, seg_ok))
    ref, motifs = decision(controles_performance(fictif_champ, fictif_ok, seg, seg_ko))
    manq, motifs_m = decision(controles_performance(fictif_champ, {"recall": None}, seg, seg_ok))
    assert acc is True
    assert ref is False and motifs == ["protection_segments"]
    assert manq is False and motifs_m == ["metriques_disponibles"]
    print("Tests fictifs : cas accepté OK, cas refusé OK, métriques manquantes bloquées OK\n")

    # --- Application aux vrais résultats
    champ = client.get_model_version_by_alias(name, "champion").version
    chall = client.get_model_version_by_alias(name, "challenger").version
    print(f"Champion actuel : version {champ} | challenger : version {chall}")
    controles = appliquer(champ, chall)
    for k, ok in controles.items():
        print(f"  {'OK ' if ok else 'NON'}  {k}")
    autorise, refus = decision(controles)

    if autorise:
        client.set_registered_model_alias(name, "previous", champ)
        client.set_registered_model_alias(name, "champion", chall)
        print(f"\nPROMOTION : champion = version {chall} (previous = version {champ})")
    else:
        print(f"\nPAS DE PROMOTION. Motifs : {refus}")
        print(f"Le champion reste la version {champ}.")

    (SORTIE / "promotion.json").write_text(json.dumps({
        "champion_avant": champ, "challenger": chall, "controles": controles,
        "autorise": autorise, "motifs_refus": refus,
        "champion_apres": client.get_model_version_by_alias(name, "champion").version,
    }, indent=2), encoding="utf-8")

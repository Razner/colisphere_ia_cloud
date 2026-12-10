import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from colisphere_features import (ARTIFACTS, DATA, LEAK_COL, TARGET, charger_demandes,  # noqa: E402
                                 decouper_chronologiquement, sha256_file, TRAIN_END, VAL_END)

OUT = ARTIFACTS / "exploration"
OUT.mkdir(parents=True, exist_ok=True)

df = charger_demandes()
rapport = {}

rapport["volume"] = {"lignes": len(df), "colonnes": df.shape[1]}
rapport["types"] = {c: str(t) for c, t in df.dtypes.items()}
rapport["valeurs_manquantes"] = df.isna().sum().to_dict()
rapport["doublons_lignes"] = int(df.duplicated().sum())
rapport["doublons_colis_id"] = int(df["colis_id"].duplicated().sum())
rapport["codes_postaux_longueur"] = df["code_postal"].str.len().value_counts().to_dict()
rapport["modalites"] = {c: df[c].value_counts().to_dict() for c in ["depot_id", "meteo_zone", "code_postal"]}
rapport["numeriques"] = df[["poids_kg", "distance_km", "indice_congestion", "charge_depot_pct"]].describe().round(2).to_dict()
rapport["codes_postaux_par_depot"] = df.groupby("depot_id")["code_postal"].unique().apply(sorted).to_dict()
rapport["cible"] = {"effectifs": df[TARGET].value_counts().to_dict(),
                    "taux_retard": round(df[TARGET].mean(), 4)}
recalcul = (df[LEAK_COL] > df["creneau_fin"]).astype(int)
incoh = df[recalcul != df[TARGET]]
rapport["coherence_cible"] = {
    "regle": "is_late == (actual_delivery_at > creneau_fin)",
    "incoherences": len(incoh),
    "livraisons_exactement_a_la_fin_du_creneau": int((df[LEAK_COL] == df["creneau_fin"]).sum()),
    "livraisons_avant_debut_creneau": int((df[LEAK_COL] < df["creneau_debut"]).sum()),
    "creneau_fin_apres_debut": bool((df["creneau_fin"] > df["creneau_debut"]).all()),
    "creneau_debut_apres_demande": bool((df["creneau_debut"] > df["date_demande"]).all()),
    "fichier_trie_par_date_demande": bool(df["date_demande"].is_monotonic_increasing),
}

df["mois"] = df["date_demande"].dt.strftime("%Y-%m")
df["duree_creneau_min"] = (df["creneau_fin"] - df["creneau_debut"]).dt.total_seconds() / 60
mensuel = df.groupby("mois").agg(n=(TARGET, "size"), taux_retard=(TARGET, "mean"),
                                 charge_moy=("charge_depot_pct", "mean"),
                                 congestion_moy=("indice_congestion", "mean"),
                                 distance_moy=("distance_km", "mean"),
                                 poids_moy=("poids_kg", "mean")).round(3)
mensuel.to_csv(OUT / "dynamique_mensuelle.csv")
rapport["dynamique_mensuelle"] = mensuel.reset_index().to_dict("records")
rapport["taux_retard_par_modalite"] = {
    c: df.groupby(c)[TARGET].mean().round(3).to_dict()
    for c in ["depot_id", "meteo_zone", "code_postal", "duree_creneau_min"]}
rapport["taux_retard_par_mois_et_depot"] = (df.groupby(["mois", "depot_id"])[TARGET].mean().round(3)
                                            .unstack().reset_index().to_dict("records"))

df["periode"] = pd.cut(df["date_demande"], [pd.Timestamp("2000-01-01", tz="UTC"), TRAIN_END, pd.Timestamp("2100-01-01", tz="UTC")],
                       labels=["jan-avr", "mai-juin"], right=False)
df["tranche_charge"] = pd.cut(df["charge_depot_pct"], [0, 55, 63, 70, 79, 100])
croise = df.groupby(["periode", "tranche_charge"], observed=True)[TARGET].mean().unstack().round(3)
rapport["retard_par_tranche_de_charge_et_periode"] = {str(k): v for k, v in croise.to_dict("index").items()}

tr, va, te = decouper_chronologiquement(df)
rapport["periodes"] = {}
for nom, p in [("entrainement", tr), ("validation", va), ("test_final", te)]:
    rapport["periodes"][nom] = {
        "debut": str(p["date_demande"].min()), "fin": str(p["date_demande"].max()),
        "effectif": len(p), "retards": int(p[TARGET].sum()), "taux_retard": round(p[TARGET].mean(), 4),
        "charge_depot_moy": round(p["charge_depot_pct"].mean(), 2)}
rapport["periodes"]["bornes"] = {"train_strictement_avant": str(TRAIN_END), "validation_strictement_avant": str(VAL_END)}
rapport["empreinte_donnees_sha256"] = sha256_file(DATA)

def _propre(o):
    """Rend le rapport sérialisable : clés en chaînes, scalaires numpy en types Python."""
    if isinstance(o, dict):
        return {str(k): _propre(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_propre(v) for v in o]
    if hasattr(o, "item") and not hasattr(o, "__len__"):
        return o.item()
    return o


(OUT / "exploration.json").write_text(json.dumps(_propre(rapport), indent=2, default=str, ensure_ascii=False), encoding="utf-8")

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
mensuel["taux_retard"].plot(marker="o", ax=ax[0], title="Taux de retard par mois")
ax[0].set_ylim(0, 0.35)
mensuel["charge_moy"].plot(marker="o", ax=ax[1], color="tab:red", title="Charge dépôt moyenne (%) par mois")
for a in ax[:2]:
    a.axvline(3.5, ls="--", c="grey"); a.axvline(4.5, ls="--", c="grey"); a.set_xlabel("")
for nom, p in [("entraînement", tr), ("validation", va), ("test", te)]:
    ax[2].hist(p["charge_depot_pct"], bins=30, alpha=.5, density=True, label=nom)
ax[2].set_title("Distribution de charge_depot_pct"); ax[2].legend()
plt.tight_layout(); plt.savefig(OUT / "derive_temporelle.png", dpi=120); plt.close()

fig, ax = plt.subplots(2, 3, figsize=(15, 7))
for a, c in zip(ax.ravel(), ["charge_depot_pct", "indice_congestion", "distance_km", "poids_kg"]):
    df.groupby(pd.qcut(df[c], 10, duplicates="drop"), observed=True)[TARGET].mean().plot(ax=a, marker="o", title=f"Retard vs {c} (déciles)")
    a.set_xlabel("")
    a.tick_params(axis="x", labelrotation=60, labelsize=7)
df.groupby("meteo_zone")[TARGET].mean().plot.bar(ax=ax[1, 1], title="Retard vs meteo_zone")
df.groupby("depot_id")[TARGET].mean().plot.bar(ax=ax[1, 2], title="Retard vs depot_id")
plt.tight_layout(); plt.savefig(OUT / "retard_vs_variables.png", dpi=110); plt.close()

print(json.dumps({k: rapport[k] for k in ["volume", "valeurs_manquantes", "doublons_lignes", "doublons_colis_id", "cible",
                                          "coherence_cible", "periodes", "empreinte_donnees_sha256"]},
                 indent=2, default=str, ensure_ascii=False))
print(mensuel)
print(croise)

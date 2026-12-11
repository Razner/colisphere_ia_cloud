import json
from pathlib import Path
from statistics import median
from time import perf_counter
from urllib.request import Request, urlopen
from math import isclose


BASE_URL = "http://127.0.0.1:8001"


def post(route, payload):
    req = Request(
        BASE_URL + route,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )

    with urlopen(req, timeout=30) as response:
        return json.load(response)


def mesurer_individuel(demandes):
    debut = perf_counter()

    resultats = [
        post("/predict", demande)
        for demande in demandes
    ]

    duree = perf_counter() - debut
    return duree, resultats


def mesurer_batch(demandes):
    debut = perf_counter()

    resultat = post(
        "/predict/batch",
        {"observations": demandes},
    )

    duree = perf_counter() - debut
    return duree, resultat["predictions"]


def main():
    chemin = Path("tests/demande.json")

    if not chemin.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {chemin}. "
            "Vérifie son emplacement."
        )

    with chemin.open(encoding="utf-8") as fichier:
        demande = json.load(fichier)

    demandes = [demande.copy() for _ in range(100)]

    print("Nombre de demandes :", len(demandes))

    # Échauffement
    print("\nÉchauffement...")
    for _ in range(3):
        post("/predict", demande)

    post("/predict/batch", {"observations": demandes})

    temps_individuels = []
    temps_batch = []

    # Trois répétitions des mesures
    for repetition in range(1, 4):
        print(f"\nRépétition {repetition}/3")

        duree_individuel, resultats_individuels = (
            mesurer_individuel(demandes)
        )

        duree_batch, resultats_batch = mesurer_batch(demandes)

        temps_individuels.append(duree_individuel)
        temps_batch.append(duree_batch)

        print(f"100 appels individuels : {duree_individuel:.4f} s")
        print(f"1 appel batch           : {duree_batch:.4f} s")

        # Vérification des scores
        coherents = len(resultats_individuels) == len(resultats_batch)

        if coherents:
            for individuel, batch in zip(
                resultats_individuels, resultats_batch
            ):
                if not (
                    isclose(
                        individuel["probability_late"],
                        batch["probability_late"],
                        rel_tol=1e-9,
                        abs_tol=1e-9,
                    )
                    and individuel["is_late_predicted"]
                    == batch["is_late_predicted"]
                ):
                    coherents = False
                    break

        print("Résultats identiques :", coherents)

    # Calcul des médianes
    mediane_individuel = median(temps_individuels)
    mediane_batch = median(temps_batch)

    print("\n========== RÉSULTATS FINAUX ==========")
    print(f"Médiane 100 appels individuels : {mediane_individuel:.4f} s")
    print(f"Médiane 1 appel batch          : {mediane_batch:.4f} s")

    if mediane_batch > 0:
        facteur = mediane_individuel / mediane_batch
        print(f"Le batch est environ {facteur:.2f} fois plus rapide.")

    print("======================================")


if __name__ == "__main__":
    main()
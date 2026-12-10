"""Point de départ facultatif. Compléter votre travail dans ce fichier."""
from pathlib import Path

import pandas as pd

DATA = Path("data/livraisons.csv")


def charger_demandes() -> pd.DataFrame:
    """Lire le fichier en conservant les zéros initiaux des codes postaux."""
    return pd.read_csv(DATA, dtype={"code_postal": "string"})


if __name__ == "__main__":
    demandes = charger_demandes()
    print(f"{len(demandes)} demandes chargées")
    print(", ".join(demandes.columns))
    # À compléter au fil de J1 : exploration, découpage, entraînement,
    # sauvegarde et suivi des essais. Prévoir un point d'entrée de prédiction.

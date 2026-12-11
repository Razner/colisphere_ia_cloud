from typing import Any

import numpy as np
import pandas as pd

from colisphere_features import REQUEST_COLUMNS


def calculer_predictions(
    modele: Any, demandes: list[dict[str, Any]], seuil: float
) -> list[dict[str, float | int]]:
    """Calcule les probabilités et décisions sans réajuster les transformations."""
    if not demandes:
        raise ValueError("La liste de demandes ne peut pas être vide.")
    if not np.isfinite(seuil) or not 0 <= seuil <= 1:
        raise ValueError("Le seuil doit être compris entre 0 et 1.")

    tableau = pd.DataFrame(demandes)
    champs_manquants = [
        champ for champ in REQUEST_COLUMNS if champ not in tableau.columns
    ]
    if champs_manquants:
        raise ValueError(
            f"Champs requis manquants : {', '.join(champs_manquants)}."
        )

    classes = [int(classe) for classe in modele.classes_]
    if classes != [0, 1]:
        raise ValueError("Le modèle doit exposer les classes binaires 0 et 1.")
    colonne_retard = classes.index(1)
    variables = tableau.loc[:, list(REQUEST_COLUMNS)]
    probabilites = np.asarray(modele.predict_proba(variables), dtype=float)
    if probabilites.shape != (len(tableau), len(classes)):
        raise ValueError("La sortie predict_proba ne correspond pas aux demandes.")
    probabilites_retard = probabilites[:, colonne_retard]
    if not np.isfinite(probabilites_retard).all():
        raise ValueError("Le modèle a retourné une probabilité non finie.")

    return [
        {
            "probability_late": float(probabilite),
            "is_late_predicted": int(probabilite >= seuil),
        }
        for probabilite in probabilites_retard
    ]
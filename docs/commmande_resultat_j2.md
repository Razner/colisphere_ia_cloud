# J2 · Registre MLflow : mes résultats et mes choix

Périmètre : M01 à M03. Tout tourne en local, sans Docker ni cloud.

## Environnement

- Python 3.12, MLflow 3.18.1, scikit-learn 1.7.2.
- Serveur MLflow : `http://127.0.0.1:5000`.
- Base : `artifacts/mlflow/tracking.db` (SQLite).
- Artefacts : `artifacts/mlflow/files/`.
- Données : `data/livraisons.csv`, empreinte sha256 `16232d09df04…`.
- Validation : mai 2026, 4 267 lignes, 1 221 retards. Le test final de juin n'est pas utilisé.

---

## M01 · Reprendre les modèles

### Les trois candidats

J'ai gardé le meilleur de chaque famille, mesuré sur la validation de J1. Je n'ai pas relancé de recherche.

| Famille | Essai | Run | Model ID |
|---|---|---|---|
| Régression logistique | `logreg_C_0.1` | `b03a5347b2224d0cb009006c2fde8078` | `m-4c07623a9d0143dabbbc7bdb3aa02e8e` |
| Gradient boosting | `hgb_200` | `28f0d5cd7d844caebb30dac55a5754fc` | `m-62508e729e474dc8bf1a74f761a23e6a` |
| Random forest | `rf_300_leaf10` | `77c10d2f1018429f81b85ff37feb9f63` | `m-69240018417946b2876ed466e3d60da4` |

La base contient trois lancements de l'entraînement J1. Certains runs sont en `FAILED`. J'ai pris uniquement le dernier lot, tout en `FINISHED`.

### Prédiction sans réentraînement

`python -m src.inference.reload_j2` recharge la version 1 et prédit sur le premier colis de mai (`CP-J1-016665`).

- Classe prédite : 0.
- Probabilité de retard : 0,040349.
- Retard réel : 0.

La même entrée donne la même prédiction avec le Model ID et avec l'URI de version.

### Enregistrement

- Registered Model : `Colisphere-Retard`.
- Versions 1, 2 et 3 : un candidat chacune, dans l'ordre du tableau ci-dessus.
- Alias provisoire : `champion` sur la version 1.

### Stockage

| Élément | Chemin |
|---|---|
| Base du registre | `artifacts/mlflow/tracking.db` |
| Fichiers des modèles | `artifacts/mlflow/files/1/models/<model_id>/artifacts/` |
| Fichiers des runs | `artifacts/mlflow/files/1/<run_id>/artifacts/` |

### Run, Logged Model, Registered Model

- Un run, c'est un essai d'entraînement. Il garde les paramètres et les métriques.
- Un Logged Model, c'est le modèle sauvegardé par ce run. Il a son Model ID (`m-…`).
- Un Registered Model, c'est un nom métier dans le registre. Il regroupe des versions.
- Une version pointe vers un Logged Model. Elle ne copie pas le modèle.

### Sauvegarde

Je copie `tracking.db` et `files/` ensemble, après avoir arrêté le serveur. Une base sans ses fichiers casse les liens vers les modèles.

---

## M02 · Registre par Python et comparaison

### Versions, alias et seuils

| Version | Run | URI | Famille | Seuil | Alias |
|---|---|---|---|---|---|
| 1 | `b03a5347…` | `models:/Colisphere-Retard/1` | régression logistique | 0,2100 | champion, previous |
| 2 | `28f0d5cd…` | `models:/Colisphere-Retard/2` | gradient boosting | 0,2304 | challenger |
| 3 | `77c10d2f…` | `models:/Colisphere-Retard/3` | random forest | 0,2506 | |

Chaque version a une description et quatre tags : famille, provenance, seuil, période de validation.

`register.py` vérifie la source avant de créer une version. Relancé deux fois, il ne crée aucun doublon.

### Version fixe ou alias

Même colis, même entrée.

| URI | Probabilité de retard |
|---|---|
| `models:/Colisphere-Retard/1` | 0,040349 |
| `models:/Colisphere-Retard@challenger` | 0,019570 |

Les deux valeurs sont différentes. C'est normal : l'alias `challenger` désigne la version 2, qui est un autre modèle.

### Segments choisis

Je ne garde que ce qu'on connaît au moment de la demande. La priorité de livraison n'existe pas dans les données.

| Segment | Bornes | Pourquoi |
|---|---|---|
| Charge du dépôt | ≤ 63, 64 à 79, > 79 | Tranches de J1. Au-dessus de 79, le retard dépasse 40 %. |
| Congestion | ≤ 35, 36 à 49, > 49 | Terciles de l'entraînement. Trois groupes de même taille. |
| Météo | normal, pluie, fortes pluies | Catégories du jeu. |
| Dépôt | LYN, LIL, MRS | Catégories du jeu. |

Seul `fortes_pluies` a un petit effectif (225 lignes, 113 retards). Il reste exploitable, mais je le lis avec prudence. Aucun segment n'est sans retard.

### Résultats globaux, seuil propre à chaque modèle

| Version | Rappel | Précision | F1 | ROC-AUC | Retards manqués | Fausses alertes | Taux d'alertes |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0,848 | 0,500 | 0,629 | 0,841 | 186 | 1 035 | 48,5 % |
| 2 | 0,833 | 0,502 | 0,626 | 0,836 | 204 | 1 010 | 47,5 % |
| 3 | 0,808 | 0,502 | 0,619 | 0,822 | 235 | 977 | 46,0 % |

### Résultats globaux, seuil commun 0,2100

Les seuils sont différents. Je compare donc aussi avec le seuil du champion provisoire pour tous.

| Version | Rappel | Précision | Retards manqués | Fausses alertes | Taux d'alertes |
|---|---:|---:|---:|---:|---:|
| 1 | 0,848 | 0,500 | 186 | 1 035 | 48,5 % |
| 2 | 0,854 | 0,485 | 178 | 1 109 | 50,4 % |
| 3 | 0,856 | 0,456 | 176 | 1 245 | 53,7 % |

### Ce que je retiens

- Au seuil propre, le classement est 1, 2, 3. La version 1 trouve le plus de retards pour la même précision.
- Au seuil commun, les versions 2 et 3 trouvent un peu plus de retards : 8 et 10 de plus que la version 1.
- Pour ça, elles ajoutent 74 et 210 fausses alertes.
- Le gain est faible et la précision passe sous 50 %. Je ne le juge pas intéressant.
- Par segment, la version 1 est meilleure presque partout. La version 2 fait un peu mieux seulement quand la congestion est basse et quand la charge dépasse 79.
- Le tableau complet est dans `artifacts/j2/comparaison_segments.csv`.

Ce classement n'est pas encore une décision de promotion.

---

## M03 · Promotion et rollback

### Règles de promotion

Ce sont des hypothèses métier. Je les ai fixées avant de lire les résultats du challenger.

| Contrôle | Règle | Justification |
|---|---|---|
| Qualité globale | Rappel ≥ celui du champion + 1 point. Précision ≥ 0,50. ROC-AUC pas plus bas de 0,005. | Changer de modèle a un coût. Il faut un vrai gain. La précision de 0,50 vient de J1. |
| Protection des segments | Aucun segment (≥ 100 lignes et ≥ 30 retards) ne perd plus de 5 points de rappel. | Un gain moyen ne doit pas cacher une zone qui se dégrade, comme un dépôt ou une météo. |
| Charge d'alertes | Taux d'alertes ≤ celui du champion + 3 points, et ≤ 55 %. | Les équipes traitent chaque alerte. Plus d'alertes, plus de travail. |

Contrôles de contrat : signature, variables, préparation, classes, seuil documenté, rechargement. Une métrique manquante bloque la promotion.

### Tests de la fonction `decision`

Ces tests utilisent des valeurs fictives. Ce ne sont pas des résultats du projet.

- Cas accepté : tout passe, la décision est `True`.
- Cas refusé : un segment perd 20 points, la décision est `False` avec le motif `protection_segments`.
- Métriques manquantes : refus avec le motif `metriques_disponibles`.

### Application aux vrais résultats

Champion : version 1. Challenger : version 2.

| Contrôle | Résultat |
|---|---|
| Rechargeable | OK |
| Signature | OK |
| Variables | OK |
| Préparation | OK |
| Classes | OK |
| Seuil documenté | OK |
| Métriques disponibles | OK |
| Qualité globale | NON |
| Protection des segments | NON |
| Charge d'alertes | OK |

Motifs du refus :

- Le rappel de la version 2 est plus bas que celui du champion (0,833 contre 0,848), au lieu d'être plus haut d'un point.
- Dans le segment charge 64 à 79, le rappel passe de 0,785 à 0,722. C'est 6,3 points de perte, pour 5 permis.

Décision : pas de promotion. Le champion reste la version 1.

Limites du champion : il fait 1 035 fausses alertes sur 4 267 colis, donc une alerte sur deux est fausse. Il rate 186 retards. Son rappel est plus faible quand la charge est basse (0,587) et quand la congestion est basse (0,719). Les retards y sont rares, ils sont durs à prévoir.

### Rollback

La version 3 simule la régression.

| Moment | Alias `champion` | Probabilités des 3 premiers colis |
|---|---|---|
| Avant | version 1 | 0,0403 / 0,5151 / 0,2505 |
| Pendant | version 3 | 0,0258 / 0,3178 / 0,2853 |
| Après | version 1 | 0,0403 / 0,5151 / 0,2505 |

- Pendant la régression, le modèle rechargé donne des probabilités différentes. L'écart maximal est de 0,33 sur 200 colis.
- L'ancien objet resté en mémoire donne toujours la référence.
- Après le rollback, les 200 prédictions sont identiques à la référence.
- Le bloc `finally` remet toujours la version 1, même en cas d'erreur.
- L'alias `previous` pointe sur la version 1.
- Le journal est dans `artifacts/j2/rollback.json`.

### Pourquoi un alias modifié ne change pas un objet déjà chargé

Un alias est une étiquette dans le registre. Elle sert à retrouver un modèle au moment du chargement. Une fois le modèle chargé, l'objet vit dans la mémoire du programme. Il n'est plus relié à l'alias. Si l'alias bouge, l'objet reste le même. Il faut recharger pour obtenir la nouvelle version.

---

## Effet métier et métriques

Un rappel qui monte d'un point ne veut pas dire un gain pour l'entreprise. Ici, 8 retards trouvés en plus coûtent 74 fausses alertes de plus. Le bon critère reste le coût d'un retard raté face au coût d'une fausse alerte. Les données ne le donnent pas.

## Limites

- Les données sont synthétiques.
- Le seuil de chaque modèle a été choisi sur mai, puis les modèles sont comparés sur mai. L'écart entre eux est petit.
- Le test de juin a été regardé en J1 sur la régression logistique. Il ne sert pas à choisir en J2.
- Les règles de promotion sont mes choix, pas des valeurs imposées.

# Colisphère

Je prédis si un colis va arriver en retard. La prédiction se fait dès que la demande est créée.

Les données sont dans `data/livraisons.csv`. Elles sont synthétiques. Les champs sont décrits dans `docs/DICTIONNAIRE_DONNEES.md`.

## Où j'en suis

- J1 : un modèle entraîné, sauvegardé, rejouable. Suivi des essais avec MLflow.
- J2 : un registre de modèles, un champion choisi, un rollback testé.

Mes résultats et mes décisions sont dans `docs/J2.md`.

## Lancer le projet

Tout se fait depuis la racine du dépôt.

```
uv sync --locked --python 3.12
```

Je démarre MLflow dans un premier terminal. Je le laisse ouvert.

```
uv run --locked mlflow server --host 127.0.0.1 --port 5000 --workers 1 \
  --backend-store-uri sqlite:///artifacts/mlflow/tracking.db \
  --serve-artifacts --artifacts-destination ./artifacts/mlflow/files
```

L'interface est sur http://127.0.0.1:5000.

Si le port 5000 est pris, j'en prends un autre. Je le change dans les scripts et dans le navigateur. Dans les scripts, l'adresse est la variable `uri` en haut de chaque fichier.

## Les données

- 25 000 livraisons, de janvier à juin 2026.
- Cible : `is_late`. Elle vaut 1 si la livraison dépasse la fin du créneau.
- `actual_delivery_at` n'est jamais utilisée comme variable. On ne la connaît pas au moment de la demande.

Le découpage suit le temps. Je ne mélange pas les lignes.

| Période | Mois | Lignes |
|---|---|---|
| Entraînement | janvier à avril | 16 664 |
| Validation | mai | 4 267 |
| Test final | juin | 4 069 |

Le test final ne sert pas à choisir un modèle.

## Les trois candidats

Je prends le meilleur de chaque famille, mesuré sur la validation de J1.

| Famille | Essai MLflow | Seuil |
|---|---|---|
| Régression logistique | `logreg_C_0.1` | 0,2100 |
| Gradient boosting | `hgb_200` | 0,2304 |
| Random forest | `rf_300_leaf10` | 0,2506 |

Chaque modèle a son propre seuil. Il vient de la règle J1 : rappel maximal, avec une précision d'au moins 50 %.

Les seuils sont différents. Je compare donc aussi les trois modèles avec un seuil commun.

## Le registre

Le modèle s'appelle `Colisphere-Retard`. Chaque candidat devient une version.

| Version | Candidat |
|---|---|
| 1 | régression logistique |
| 2 | gradient boosting |
| 3 | random forest |

J'utilise des alias pour désigner les versions.

- `champion` : la version en service.
- `challenger` : celle qui peut la remplacer.
- `previous` : l'ancien champion, gardé pour revenir en arrière.

On peut charger un modèle par son alias.

```python
model = mlflow.sklearn.load_model("models:/Colisphere-Retard@champion")
```

Un alias déplacé ne change pas un modèle déjà chargé en mémoire. Il faut recharger.

## Organisation du code

```
src/
  colisphere_features.py   préparation des données (J1)
  entrainement_mlflow.py   entraînement des 9 configurations (J1)
  inference/
    reload_j2.py           recharge un modèle et prédit
  registry/
    outils.py              fonctions communes
    register.py            enregistre les versions
    inspect.py             liste versions, runs, params, métriques
    aliases.py             descriptions, tags, alias
    compare.py             compare les versions sur la validation
    promote.py             décide si on change de champion
    rollback.py            simule une régression et revient
docs/
  J2.md                    mes résultats et mes choix
artifacts/j2/              tableaux et journaux produits
```

## Commandes J2

Le serveur MLflow doit tourner. Je lance tout depuis la racine.

```bash
uv run --locked python -m src.registry.register
uv run --locked python -m src.registry.inspect
uv run --locked python -m src.registry.aliases
uv run --locked python -m src.inference.reload_j2
uv run --locked python -m src.inference.reload_j2 models:/Colisphere-Retard@challenger
uv run --locked python -m src.registry.compare
uv run --locked python -m src.registry.promote
uv run --locked python -m src.registry.rollback
```

L'ordre compte. `register` crée les versions. `aliases` les documente. `compare` les mesure. `promote` décide. `rollback` teste le retour en arrière.

Relancer `register` ne crée pas de doublon.

Les tableaux et les journaux sortent dans `artifacts/j2/`.

## Comparer les modèles

- Mêmes lignes de validation pour tout le monde.
- Les modèles sont rechargés depuis le registre. Aucun réentraînement.
- La probabilité de retard vient de la colonne de la classe 1. Je la trouve avec `classes_`.
- Métriques : accuracy, précision, rappel, F1, ROC-AUC, matrice de confusion.
- Je compte aussi les alertes et leur taux.

Je produis deux tableaux CSV.

1. `comparaison_globale.csv` : une ligne par version, au seuil propre et au seuil commun.
2. `comparaison_segments.csv` : une ligne par version et par segment. Effectif, retards, rappel, alertes.

Segments : charge du dépôt, congestion, météo, dépôt. Je n'utilise que ce qu'on connaît à la demande. La priorité de livraison n'existe pas dans les données.

Je ne calcule pas de rappel sur un segment sans retard. Je signale les petits effectifs.

## Promouvoir un champion

Un modèle devient champion seulement si tous les contrôles passent.

- Qualité globale : rappel en hausse d'au moins 1 point, précision d'au moins 0,50.
- Segments : aucun segment ne perd plus de 5 points de rappel.
- Charge : le taux d'alertes monte de 3 points au plus et reste sous 55 %.
- Contrat : mêmes variables, même préparation, mêmes classes, seuil connu.
- Le modèle se recharge sans erreur.

Une métrique manquante bloque la promotion. Un contrat différent aussi.

Ces règles sont mes hypothèses. Je les justifie dans `docs/J2.md`.

Si un contrôle échoue, le champion ne bouge pas. Aujourd'hui, la version 2 est refusée et la version 1 reste champion.

## Rollback

Le script `rollback.py` fait ceci :

1. Il charge le champion actuel et calcule une prédiction de référence.
2. Il pose l'alias `previous` sur cette version.
3. Il met `champion` sur une autre version, pour simuler une régression.
4. Il recharge le modèle et compare les prédictions.
5. Il remet toujours le champion d'origine, même si une erreur survient.

À la fin, `champion` pointe de nouveau sur la bonne version. Je le vérifie dans Model Registry.

## Sauvegarde

La base SQLite et le dossier d'artefacts vont ensemble. Je les copie après avoir arrêté le serveur.

- `artifacts/mlflow/tracking.db`
- `artifacts/mlflow/files/`

Sans l'un des deux, le registre est cassé.

## Limites

- Les données sont synthétiques.
- La charge des dépôts monte en mai. Le taux de retard passe de 18 % à 29 %. Les modèles sont entraînés surtout sur la période calme.
- Le seuil donne beaucoup de fausses alertes, environ une sur deux. C'est un choix : rater un retard coûte plus cher.

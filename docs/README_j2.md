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

---

## M04 · Créer le service et charger le champion

### Objectif

Créer un service FastAPI capable de charger automatiquement le modèle associé à l'alias `champion` au démarrage.

### Configuration

Le service utilise les variables d'environnement suivantes.

| Variable | Valeur |
|---|---|
| `MLFLOW_TRACKING_URI` | `http://127.0.0.1:5000` |
| `MODEL_NAME` | `Colisphere-Retard` |

Le serveur FastAPI écoute sur `http://127.0.0.1:8001`.

### Chargement du modèle

Le chargement est effectué au démarrage du service avec la fonction `lifespan`.

Le service récupère la version associée à l'alias `champion`, charge le modèle en mémoire et conserve ses informations dans `app.state`.

Le modèle chargé est la version 1.

- Run ID : `b03a5347b2224d0cb009006c2fde8078`
- Alias : `champion`
- Seuil : 0,5

Le modèle n'est pas rechargé à chaque requête.

### Routes disponibles

| Route | Méthode | Fonction |
|---|---|---|
| `/health` | GET | Vérifier que le service répond |
| `/model/info` | GET | Consulter les informations du modèle chargé |

Les deux routes ont été testées avec succès.

---

## M05 · Valider les demandes et exposer les prédictions

### Validation des demandes

Les classes Pydantic `Demande` et `Lot` permettent de contrôler les données reçues.

La demande contient dix champs correspondant aux informations disponibles au moment de la livraison.

Les contrôles portent notamment sur les types, les valeurs autorisées, les dates avec fuseau horaire et la cohérence du créneau.

Les champs supplémentaires sont interdits. Un lot doit contenir entre 1 et 1 000 observations.

### Fonction d'inférence

La fonction d'inférence construit un DataFrame à partir des demandes reçues.

Elle réutilise le pipeline chargé depuis le registre, sans réajuster les transformations.

La méthode `predict_proba` est appelée une seule fois pour les observations du lot. La colonne correspondant à la classe 1 est identifiée à partir de `classes_`.

Le seuil enregistré dans MLflow est appliqué. Une probabilité égale au seuil est considérée comme un retard prédit.

Les résultats sont retournés dans le même ordre que les demandes.

### Routes de prédiction

| Route | Méthode | Fonction |
|---|---|---|
| `/predict` | POST | Prédire le retard d'une demande |
| `/predict/batch` | POST | Prédire le retard de plusieurs demandes |

La route individuelle et la route groupée ont été testées.

Un premier test groupé a retourné une réponse HTTP 200 avec une probabilité de retard de 0,38117 et une décision de 0.

### Gestion des erreurs

Les erreurs de validation sont rejetées avant l'inférence avec un statut HTTP 422.
Les erreurs internes pendant l'inférence sont journalisées côté serveur et retournent un message générique avec un statut HTTP 500.
Les routes inexistantes retournent un statut 404. Une méthode non autorisée retourne un statut 405.

---

## M06 · Tester le service et documenter son fonctionnement

### A. Dépendance à MLflow

Le service a été testé avec MLflow actif, puis après l'arrêt du serveur MLflow.
Lorsque le modèle est déjà chargé, le service continue à répondre aux demandes même si MLflow est arrêté. Les informations du modèle restent accessibles avec `/model/info` et les prédictions continuent à fonctionner.
La modification de l'alias `champion` dans le registre ne modifie pas automatiquement le modèle déjà chargé en mémoire.
Sans redémarrage de FastAPI, le service continue donc à utiliser la version précédemment chargée.
Après redémarrage de FastAPI, le service relit l'alias dans le registre et charge la version qui lui est associée.
Le retour de l'alias `champion` vers la version 1, suivi du redémarrage du service, permet de restaurer le modèle retenu.
Cette expérience confirme qu'un changement d'alias ne suffit pas à modifier un modèle déjà chargé. Un redémarrage du service est nécessaire pour prendre en compte la nouvelle version.

---

### B. Comparaison des performances

Le script `src/api/benchmark.py` compare les prédictions individuelles et les prédictions groupées.
Le test utilise 100 demandes identiques issues de `tests/demande.json`.
Quelques requêtes d'échauffement sont effectuées avant les mesures. Chaque série est ensuite répétée trois fois
Les temps sont mesurés avec `perf_counter`.

---

### Résultats

| Répétition | 100 appels individuels | 1 appel groupé |
|---|---:|---:|
| 1 | 0,7428 s | 0,0122 s |
| 2 | 0,9686 s | 0,0105 s |
| 3 | 0,7720 s | 0,0108 s |
| Médiane | 0,7720 s | 0,0108 s |

Le traitement groupé est environ 71,54 fois plus rapide sur ce test.
Les résultats des prédictions individuelles et groupées ont été comparés à chaque répétition.
Les trois comparaisons ont retourné `True`.
Les probabilités et les décisions sont donc cohérentes entre les deux modes de traitement pour les 100 demandes testées.

---

### Interprétation

Le traitement groupé réduit le nombre d'échanges HTTP. Au lieu d'envoyer 100 requêtes distinctes, le client envoie une seule requête contenant les 100 observations.
Le gain mesuré est important dans cet environnement de test.
Ces résultats dépendent de la machine, de la charge du service et du nombre de demandes. Ils ne garantissent pas le même gain dans toutes les conditions d'utilisation.

---

### C. Recette finale

Les éléments suivants doivent être conservés pour permettre la reprise du projet :

- Le code source du service.
- Le fichier `uv.lock`.
- Les identifiants des modèles et des runs.
- La base de suivi MLflow.
- Les fichiers des modèles et des runs.
- Le journal de promotion et de rollback.
- Les résultats des tests et du benchmark.

La base et les artefacts MLflow doivent être conservés ensemble.
Les dossiers `.venv` et les éventuels secrets ne doivent pas être transmis.
La recette finale doit également permettre de vérifier le redémarrage des deux services à partir du README.
Les quatre routes doivent être testées après redémarrage, ainsi qu'au moins un cas de demande invalide.

---

### Bilan de M06

Le service a été testé avec un registre indisponible après le chargement du modèle, avec un changement d'alias et avec un redémarrage.
La comparaison des performances confirme l'intérêt du traitement groupé.
La suite du travail consiste à finaliser les instructions de démarrage dans le README et à refaire une recette complète après arrêt des deux services.
# Colisphère · Kit étudiant J1

Votre mission est de prédire le risque de retard de livraison au moment où la demande est créée. Travaillez sur le CSV synthétique fourni. Vous trouverez les champs et unités dans le [dictionnaire](docs/DICTIONNAIRE_DONNEES.md).

Depuis la racine du kit, vérifier l’environnement local puis charger les données.

```bash
uv sync --locked --python 3.12
uv run --locked python -V
uv run --locked python src/travail.py
```

Si Python 3.12 est absent, `uv python install 3.12` l’installe dans l’espace utilisateur de uv. Utiliser les scripts Python, VS Code ou `uv run --locked jupyter lab`. Dans VS Code, choisir le noyau de l’environnement `.venv`. Le script fourni est un point de départ facultatif.

## S1 · Rendre une prédiction rejouable

Explorer le CSV, vérifier la cible et justifier quelles variables sont disponibles au score. Réserver des périodes distinctes à l’entraînement, à la validation et au test final. Entraîner un modèle simple, évaluer ses performances, construire et persister un pipeline, puis lancer sa prédiction dans un autre processus. Consigner données, versions, graines et modalités de découpage. Utiliser `artifacts/` pour les fichiers produits et garder le CSV source intact.

## S2 · Rattacher les résultats aux essais

Démarrer un serveur MLflow local au premier plan, dans un terminal ouvert ici.

```bash
mkdir -p artifacts/mlflow/files
uv run --locked mlflow server --host 127.0.0.1 --port 5000 --workers 1 \
  --backend-store-uri sqlite:///artifacts/mlflow/tracking.db \
  --serve-artifacts --artifacts-destination ./artifacts/mlflow/files
```

Dans un autre terminal et à la même racine, configurer l’adresse et vérifier le serveur.

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
curl -fsS "$MLFLOW_TRACKING_URI/health"
```

Ouvrir cette adresse dans le navigateur. Si le port est occupé, choisir le même port alternatif dans les deux terminaux et le navigateur. **Ctrl+C** arrête le serveur au premier plan.

Créer une expérience Colisphère, instrumenter plusieurs essais et consigner paramètres, métriques, fichiers et version de données. Comparer les configurations sur la validation et argumenter le choix avant d’évaluer le test final. Journaliser le modèle retenu avec son contrat d’entrée, le recharger dans un autre processus et vérifier ses prédictions. S’appuyer sur les manipulations Maintena pour mettre en œuvre ces étapes dans votre propre code.

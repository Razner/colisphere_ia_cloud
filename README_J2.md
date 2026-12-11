# Colisphère · Évolution J2

Continuer dans votre projet J1 avec votre environnement, vos modèles et votre organisation. Les fichiers JSON de ce dossier sont des entrées de recette. Placez-les où vous le souhaitez. Le [dispositif de reprise](REPRISE_J1.md) décrit les prérequis minimaux.

## Installer et vérifier

Dans votre projet, conserver Python 3.12, votre fichier `pyproject.toml` et votre verrou. Vérifier les versions et ajouter les trois dépendances à votre environnement existant.

```bash
uv run --locked python -V
uv run --locked mlflow --version
uv add 'fastapi==0.166.0' 'uvicorn==0.56.0' 'pydantic==2.14.4'
uv run --locked python -c "from importlib.metadata import version; print({x:version(x) for x in ('mlflow','fastapi','uvicorn','pydantic')})"
```

Démarrer MLflow avec la commande et les chemins de votre J1. Avant toute manipulation, vérifier le serveur avec `curl -fsS http://127.0.0.1:5000/health` en remplaçant le port si nécessaire. Dans l’interface, retrouver votre expérience et ouvrir les modèles journalisés. Vérifier que le serveur utilise un backend SQLite et retrouve les artefacts correspondants. Conserver base et fichiers ensemble si vous faites une copie pour vos exercices.

## S3 · Protéger la qualité de service

Réutiliser vos essais J1 et enregistrer au moins trois versions. Comparer les résultats globaux et par segments observables au moment de la demande. Les colonnes et conditions disponibles sont décrites dans votre dictionnaire J1. Une priorité de livraison n’est pas déclarée dans le jeu fourni. Justifier les segments choisis et les critères de promotion, puis présenter un champion, un challenger, une régression simulée et un rollback. Documenter la provenance et le résultat de chaque action. Conserver le test final indépendant et distinguer l’évolution d’une métrique de l’effet métier attendu.

## S4 · Servir les prédictions

| Route | Fonction |
|---|---|
| GET `/health` | Vérifier l’état du service |
| GET `/model/info` | Identifier la version, le run et le seuil effectivement chargés |
| POST `/predict` | Scorer une demande JSON |
| POST `/predict/batch` | Scorer un objet contenant le tableau `observations` |

Concevoir votre service et son organisation. Charger le champion ou une version configurée une fois au démarrage de chaque processus. Préserver votre préparation des variables et votre pipeline J1. Retourner probabilité et décision selon le seuil retenu dans votre projet. Valider le contrat, traiter les lots en un seul passage du modèle et préserver l’ordre. Le lot doit contenir de 1 à 1 000 observations. Expliquer votre traitement des erreurs, de l’arrêt de MLflow, de la modification d’un alias et du redémarrage. Externaliser la configuration et documenter les commandes de démarrage et d’arrêt.

Utiliser la [recette manuelle](RECETTE_J2.md) avec votre implémentation.

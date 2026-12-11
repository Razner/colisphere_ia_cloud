# Recette manuelle étudiante

Configurer `API_URL` selon le port de votre service. Depuis le dossier où se trouvent les exemples JSON :

```bash
export API_URL=http://127.0.0.1:8001
curl -i "$API_URL/health"
curl -i "$API_URL/model/info"
curl -i "$API_URL/predict" -H 'Content-Type: application/json' --data @demande.json
curl -i "$API_URL/predict/batch" -H 'Content-Type: application/json' --data @lot.json
```

Pour soumettre les corps invalides, remplacer le fichier dans la commande et utiliser la route indiquée. Comparer les statuts à ceux documentés dans votre service.

| Cas | Action et résultat à vérifier |
|---|---|
| 1 | `demande.json` vers `/predict`. Comparer la probabilité et la décision à votre inférence J1 avec la même version |
| 2 | `lot.json` vers `/predict/batch`. Vérifier l’ordre et la concordance avec les scores unitaires |
| 3 | `champ_manquant.json` vers `/predict`. Vérifier que le champ manquant est signalé |
| 4 | `type_invalide.json` vers `/predict`. Vérifier le rejet du type |
| 5 | `creneau_invalide.json` vers `/predict`. Vérifier le rejet du créneau |
| 6 | `lot_vide.json` vers `/predict/batch`. Vérifier le rejet du lot vide |
| 7 | Préparer localement un corps contenant 1 001 fois une demande valide. Vérifier le rejet avant l’inférence |
| 8 | Arrêter MLflow après le démarrage de l’API. Vérifier la prédiction puis remettre MLflow en service |
| 9 | Modifier l’alias champion et appeler `/model/info` avant tout redémarrage. Retrouver la version en mémoire |
| 10 | Mettre en place la promotion, redémarrer l’API et vérifier la version et les prédictions |
| 11 | Effectuer le rollback, redémarrer et vérifier la version et les prédictions restaurées |
| 12 | Arrêter puis redémarrer MLflow et l’API avec les mêmes chemins. Vérifier les versions, l’alias et les quatre routes |

Noter l’ordre des opérations, la version observée et le résultat. Utiliser uniquement vos modèles journalisés et des données de test.

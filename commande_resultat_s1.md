# Colisphère · S1 — Commandes, résultats et ce qu'on en tire

Objectif : prédire si un colis sera en retard, dès la création de la demande.
Tout a été lancé depuis la racine du projet. 
Les données sont propres. Un modèle simple (régression logistique) repère environ 84 % des retards, au prix d'une alerte sur deux qui se trompe. Le modèle est sauvegardé, rechargé dans un autre processus, et donne exactement les mêmes résultats.

---

## 0. Installer l'environnement

```
uv sync --locked --python 3.12
```
```
Resolved 170 packages in 37ms
Checked 164 packages in 1ms
```

L'environnement est bon. Les versions sont celles du `uv.lock`, donc tout le monde travaille avec les mêmes versions.

---

## 1. Explorer les données

```
uv run --locked python src/exploration.py
```
```
{
  "volume": {
    "lignes": 25000,
    "colonnes": 13
  },
  "valeurs_manquantes": {
    "colis_id": 0,
    "date_demande": 0,
    "depot_id": 0,
    "code_postal": 0,
    "poids_kg": 0,
    "distance_km": 0,
    "creneau_debut": 0,
    "creneau_fin": 0,
    "meteo_zone": 0,
    "indice_congestion": 0,
    "charge_depot_pct": 0,
    "actual_delivery_at": 0,
    "is_late": 0
  },
  "doublons_lignes": 0,
  "doublons_colis_id": 0,
  "cible": {
    "effectifs": {
      "0": 19631,
      "1": 5369
    },
    "taux_retard": 0.2148
  },
  "coherence_cible": {
    "regle": "is_late == (actual_delivery_at > creneau_fin)",
    "incoherences": 0,
    "livraisons_exactement_a_la_fin_du_creneau": 89,
    "livraisons_avant_debut_creneau": 0,
    "creneau_fin_apres_debut": true,
    "creneau_debut_apres_demande": true,
    "fichier_trie_par_date_demande": true
  },
  "periodes": {
    "entrainement": {
      "debut": "2026-01-01 00:00:00+00:00",
      "fin": "2026-04-30 23:45:00+00:00",
      "effectif": 16664,
      "retards": 2978,
      "taux_retard": 0.1787,
      "charge_depot_moy": 62.64
    },
    "validation": {
      "debut": "2026-05-01 00:05:00+00:00",
      "fin": "2026-05-31 23:55:00+00:00",
      "effectif": 4267,
      "retards": 1221,
      "taux_retard": 0.2861,
      "charge_depot_moy": 75.65
    },
    "test_final": {
      "debut": "2026-06-01 00:11:00+00:00",
      "fin": "2026-06-30 23:54:00+00:00",
      "effectif": 4069,
      "retards": 1170,
      "taux_retard": 0.2875,
      "charge_depot_moy": 74.94
    },
    "bornes": {
      "train_strictement_avant": "2026-05-01 00:00:00+00:00",
      "validation_strictement_avant": "2026-06-01 00:00:00+00:00"
    }
  },
  "empreinte_donnees_sha256": "16232d09df044f1434e7e6efbe5e523250ef255e36d11aef9f1da019d049d281"
}
            n  taux_retard  charge_moy  congestion_moy  distance_moy  poids_moy
mois                                                                           
2026-01  4297        0.178      62.518          42.637        38.929      3.514
2026-02  3896        0.176      62.510          42.083        38.299      3.475
2026-03  4283        0.184      62.871          42.260        38.119      3.476
2026-04  4188        0.176      62.653          42.356        38.304      3.502
2026-05  4267        0.286      75.647          42.577        38.274      3.515
2026-06  4069        0.288      74.938          42.497        38.659      3.535
tranche_charge  (0, 55]  (55, 63]  (63, 70]  (70, 79]  (79, 100]
periode                                                         
jan-avr           0.089     0.133     0.181     0.261      0.404
mai-juin          0.083     0.131     0.174     0.267      0.435
```

- Les données sont propres : rien de manquant, aucun doublon.
- La cible est fiable. `is_late` correspond toujours à « livré après la fin du créneau ». Zéro erreur sur 25 000 lignes.
- 21,5 % des colis sont en retard. Ce n'est pas trop déséquilibré.
- Le retard grimpe en mai. Il passe de 18 % à 29 %.
- La cause est la charge des dépôts. Elle passe de 63 % à 75 %.
- La règle ne change pas. À charge égale, le taux de retard reste le même avant et après mai.
- On a donc coupé le temps ainsi : entraînement en janvier-avril, validation en mai, test en juin.
- Comme ça, la validation ressemble à la réalité actuelle. Et juin reste intact pour S2.
- Le `actual_delivery_at` est exclu des variables.

---

## 2. Entraîner, comparer et sauvegarder

```
uv run --locked python src/entrainement.py
```
```
train=16664  validation=4267  test(final, non utilisé)=4069
naif_majoritaire           fit   0.1s  AUC train=0.500 val=0.500
logreg                     fit   0.4s  AUC train=0.846 val=0.841
random_forest              fit   0.5s  AUC train=0.892 val=0.822
random_forest_profonde     fit   0.6s  AUC train=1.000 val=0.810
hist_gradient_boosting     fit   0.2s  AUC train=0.883 val=0.836
                modele  auc_cv_chrono_moy  auc_cv_chrono_std  auc_train  auc_validation  ecart_train_cv  ecart_cv_validation
                logreg             0.8390             0.0050     0.8458          0.8406          0.0068              -0.0016
         random_forest             0.8132             0.0076     0.8922          0.8220          0.0790              -0.0088
random_forest_profonde             0.8025             0.0078     1.0000          0.8100          0.1975              -0.0075
hist_gradient_boosting             0.8283             0.0133     0.8827          0.8357          0.0544              -0.0074

Classement (rappel à précision >= 50 % sur validation) :
                 modele  rappel  precision     f1     f2  roc_auc  taux_alerte
                logreg  0.8419     0.5020 0.6289 0.7415   0.8406        0.480
hist_gradient_boosting  0.8329     0.5017 0.6262 0.7358   0.8357        0.475
         random_forest  0.8124     0.5000 0.6190 0.7222   0.8220        0.465
==> meilleur provisoire : logreg  seuil=0.2088

Profil moyen par type de décision :
       proba  charge_depot_pct  indice_congestion  distance_km  poids_kg  duree_creneau_min     n
type                                                                                            
FN     0.13             75.87              38.54        35.38      3.34             128.24   193
FP     0.40             78.15              46.27        40.87      3.75             110.26  1020
VN     0.08             70.46              37.83        33.73      3.16             139.75  2026
VP     0.55             83.36              49.03        45.21      4.01             109.03  1028
Calibration globale : {'proba_moyenne_validation': 0.2728, 'taux_retard_reel_validation': 0.2861, 'proba_moyenne_train': 0.1787, 'taux_retard_reel_train': 0.1787}
             variable  perte_auc  ecart_type
          distance_km     0.2243      0.0047
delai_avant_creneau_h     0.1307      0.0041
    duree_creneau_min     0.1065      0.0087
     charge_depot_pct     0.0935      0.0039
    indice_congestion     0.0408      0.0022
           meteo_zone     0.0170      0.0032
             depot_id     0.0089      0.0017
             poids_kg     0.0072      0.0010
  heure_creneau_debut     0.0015      0.0007
    heure_creneau_fin     0.0011      0.0005
          code_postal     0.0004      0.0003
        heure_demande    -0.0004      0.0007

Pipeline sauvegardé : /home/asterion/Bureau/Data/Indus de l'IA dans le cloud/colisphere_ia_cloud/artifacts/pipeline_retard.joblib
```

- Le modèle naïf "jamais en retard" ne trouve aucun retard. C'est notre point de comparaison.
- Trois familles testées : régression logistique, random forest, gradient boosting. Leurs scores sont proches.
- Notre critère : trouver un maximum de retards, tout en gardant au moins une alerte juste sur deux.
- Choix du modèle : la régression logistique. Elle repère 84 % des retards.
- Son avance sur le boosting est petite (84,2 % contre 83,3 %).
- On la garde aussi parce qu'elle est simple, rapide et facile à expliquer.

- Le seuil est de 0,21. Au-dessus, on alerte.
- Résultat : 48 % des colis déclenchent une alerte.
- Sur ces alertes, 1 020 sont de fausses alertes. Mais seulement 193 retards passent à travers.
- C'est voulu : rater un retard coûte plus cher qu'une fausse alerte.

- La forêt "profonde" apprend tout par cœur (score de 1,00 en entraînement, 0,81 en validation).
- La régression logistique, elle, est stable : 0,846 en entraînement, 0,841 en validation. Pas de surapprentissage.
- La dérive de mai ne gêne pas le classement des colis. Le score en validation n'est pas pire qu'en entraînement.

- Les variables importantes : la distance, le délai avant le créneau, la durée du créneau et la charge du dépôt.
- L'heure et le code postal comptent très peu.
- Les retards ratés sont surtout des colis à créneau long, avec peu de signaux. Ils sont durs à deviner.

---

## 3. Réutiliser le modèle sans le réentraîner

```
uv run --locked python src/predict.py --json artifacts/exemple_demande.json
uv run --locked python src/verifier_persistance.py
```
```
proba_retard  alerte
     0.089548       0
(seuil de décision : 0.2088)
Processus indépendant : /home/asterion/Bureau/Data/Indus de l'IA dans le cloud/colisphere_ia_cloud/.venv/bin/python /home/asterion/Bureau/Data/Indus de l'IA dans le cloud/colisphere_ia_cloud/src/predict.py --csv /home/asterion/Bureau/Data/Indus de l'IA dans le cloud/colisphere_ia_cloud/artifacts/entrees_reference.csv --artefacts /home/asterion/Bureau/Data/Indus de l'IA dans le cloud/colisphere_ia_cloud/artifacts --sortie /home/asterion/Bureau/Data/Indus de l'IA dans le cloud/colisphere_ia_cloud/artifacts/predictions_apres_rechargement.csv
200 prédictions écrites dans /home/asterion/Bureau/Data/Indus de l'IA dans le cloud/colisphere_ia_cloud/artifacts/predictions_apres_rechargement.csv
 (seuil de décision : 0.2088)

Entrées comparées            : 200
Écart absolu max des probas  : 0.000e+00
Probabilités identiques (1e-12) : True
Alertes identiques (seuil 0.2088) : True
```

- Le modèle vit dans un fichier (`pipeline_retard.joblib`). On n'a plus besoin du script d'entraînement.
- Le script `predict.py` tourne dans un autre processus et recharge ce fichier.
- Pour une nouvelle demande, il donne une probabilité de retard et une alerte oui/non.
- Sur 200 demandes, les résultats sont identiques au bit près avant et après sauvegarde. L'écart maximal est de zéro.
- Les transformations sont rangées dans le même fichier que le modèle. Une nouvelle demande est donc traitée exactement comme à l'entraînement.
- Dans l'exemple, la probabilité de retard est de 9 %. Sous le seuil de 21 %, donc pas d'alerte.

---

## 4. Rejouer l'entraînement

```
uv run --locked python src/rejouer.py
```
```
Même empreinte de données        : True
Même modèle retenu               : True
Même seuil                       : True 0.2088
Tableau de métriques identique   : True
Écart max des probabilités       : 0.000e+00
Même empreinte du fichier joblib : True (un pickle peut différer sans que le modèle diffère, les probabilités font foi)
```

- On a relancé tout l'entraînement depuis zéro. On retrouve exactement les mêmes résultats.
- Ce n'est pas un hasard. Les données sont verrouillées (empreinte SHA-256), la graine est fixée (42) et les versions des bibliothèques sont figées.
- Le fichier `manifeste_reproductibilite.json` garde tout ça : données, périodes, variables, réglages, versions.
- Quelqu'un d'autre peut donc refaire le même travail et obtenir les mêmes chiffres.

---

# Colisphère · S2 — Optimisation, comparaison et suivi avec MLflow

Objectif : comparer plusieurs configurations de modèles, sélectionner le meilleur sur la validation, puis assurer son suivi et sa réutilisation avec MLflow.

La S1 avait retenu provisoirement la régression logistique. En S2, on a approfondi la comparaison avec neuf configurations réparties sur trois familles de modèles. Le meilleur modèle reste la régression logistique, avec `C = 0.1`.

---

## 5. Lancer le serveur MLflow

Dans un premier terminal, depuis la racine du projet :

```bash
mkdir -p artifacts/mlflow/files

uv run --locked mlflow server --host 127.0.0.1 --port 5000 --workers 1 --backend-store-uri sqlite:///artifacts/mlflow/tracking.db --serve-artifacts --artifacts-destination ./artifacts/mlflow/files
```

Dans un deuxième terminal :

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
curl -fsS "$MLFLOW_TRACKING_URI/health"
```

Interface MLflow :

```text
http://127.0.0.1:5000
```

Le serveur MLflow fonctionne localement. Les expériences et les exécutions sont enregistrées dans une base SQLite, tandis que les artefacts sont stockés dans `artifacts/mlflow/files`.

---

## 6. Entraîner et comparer neuf configurations

Commande :

```bash
uv run --locked python src/entrainement_mlflow.py
```

Neuf configurations ont été testées :

| Famille | Configurations |
|---|---|
| Régression logistique | C = 0.1, 1 et 10 |
| Random Forest | 150 arbres ; 300 arbres ; 300 arbres avec feuilles plus petites |
| HistGradientBoosting | 100 itérations ; 200 itérations ; 150 itérations avec un taux d'apprentissage de 0.08 |

Les trois familles utilisent le même découpage chronologique :

- Entraînement : janvier à avril, 16 664 lignes.
- Validation : mai, 4 267 lignes.
- Test : juin, 4 069 lignes.

Empreinte SHA-256 des données :

```text
16232d09df044f1434e7e6efbe5e523250ef255e36d11aef9f1da019d049d281
```

Résultats sur la validation :

| Modèle | Rappel | Précision | F2 | Faux négatifs | Fausses alertes |
|---|---:|---:|---:|---:|---:|
| LogReg C = 0.1 | 84.8 % | 50.0 % | 74.4 % | 186 | 1 035 |
| LogReg C = 1 | 84.2 % | 50.2 % | 74.1 % | 193 | 1 020 |
| LogReg C = 10 | 84.3 % | 50.2 % | 74.2 % | 192 | 1 019 |
| Random Forest 150 | 79.8 % | 50.2 % | 71.3 % | 247 | 968 |
| Random Forest 300 | 80.7 % | 50.2 % | 71.9 % | 236 | 978 |
| Random Forest 300, feuilles 10 | 80.8 % | 50.2 % | 72.0 % | 235 | 977 |
| HistGradientBoosting 100 | 80.9 % | 50.3 % | 72.1 % | 233 | 975 |
| HistGradientBoosting 200 | 83.3 % | 50.2 % | 73.6 % | 204 | 1 010 |
| HistGradientBoosting 150, lr = 0.08 | 83.3 % | 50.2 % | 73.6 % | 204 | 1 010 |

Le meilleur modèle est :

```text
Modèle : logreg_C_0.1
Run ID : b03a5347b2224d0cb009006c2fde8078
URI : runs:/b03a5347b2224d0cb009006c2fde8078/model
Seuil : 0.20996905971023438
```

Ce choix suit le critère défini : maximiser le rappel tout en conservant une précision d'au moins 50 %.

- La régression logistique avec C = 0.1 obtient le meilleur rappel et le meilleur F2.
- Les modèles Random Forest sont moins performants sur la validation.
- HistGradientBoosting se rapproche de la régression logistique, mais ne la dépasse pas.
- Le seuil retenu est proche de 0.21, comme en S1.

Les paramètres, métriques, informations sur les données, matrices de confusion et modèles ont été enregistrés dans MLflow.

---

## 7. Évaluer le modèle sélectionné sur le test final

Le jeu de test de juin n'a pas servi à choisir le modèle ni son seuil. Il est utilisé une seule fois pour mesurer les performances finales.

Résultats :

| Métrique | Résultat |
|---|---:|
| Accuracy | 70.90 % |
| Précision | 49.64 % |
| Rappel | 82.22 % |
| F1-score | 61.90 % |
| F2-score | 72.68 % |
| ROC-AUC | 83.24 % |
| PR-AUC | 67.17 % |

Matrice de confusion :

| | Prédit sans retard | Prédit en retard |
|---|---:|---:|
| Réel sans retard | 1 923 | 976 |
| Réel en retard | 208 | 962 |

Sur les 1 170 retards réels du jeu de test :

- 962 retards sont détectés.
- 208 retards ne sont pas détectés.
- 976 colis sans retard déclenchent une fausse alerte.

Le rappel reste élevé : le modèle détecte environ 82 % des retards. En contrepartie, il génère un nombre important de fausses alertes.

Ce compromis correspond à notre objectif : mieux vaut détecter un maximum de retards, même si certaines alertes sont incorrectes.

---

## 8. Recharger le modèle sans réentraînement

Commande :

```bash
uv run --locked python src/verifier_mlflow.py
```

Résultat :

```text
Chargement du modèle : runs:/b03a5347b2224d0cb009006c2fde8078/model

==============================
VERIFICATION DU MODELE
==============================
Run ID : b03a5347b2224d0cb009006c2fde8078
URI : runs:/b03a5347b2224d0cb009006c2fde8078/model
Nombre de prédictions : 200
Probabilités identiques : True
Alertes identiques : True

SUCCES : modèle correctement rechargé.
```

Le modèle est chargé directement depuis MLflow.

- Aucune étape d'entraînement n'est relancée.
- Les 200 probabilités obtenues sont identiques aux probabilités de référence.
- Les 200 alertes sont également identiques.
- Le modèle peut donc être réutilisé dans un autre processus.

Cette vérification confirme que le modèle enregistré dans MLflow est exploitable indépendamment du script d'entraînement.

---

## 9. Vérifier la persistance après redémarrage de MLflow

Pour vérifier que les résultats ne disparaissent pas à l'arrêt du serveur :

1. Arrêter le serveur MLflow avec `Ctrl + C`.
2. Relancer le serveur avec la même commande que dans la section 5.
3. Dans un deuxième terminal, relancer la vérification :

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000

uv run --locked python src/verifier_mlflow.py
```

Résultat après redémarrage :

```text
Chargement du modèle : runs:/b03a5347b2224d0cb009006c2fde8078/model

==============================
VERIFICATION DU MODELE
==============================
Run ID : b03a5347b2224d0cb009006c2fde8078
URI : runs:/b03a5347b2224d0cb009006c2fde8078/model
Nombre de prédictions : 200
Probabilités identiques : True
Alertes identiques : True

SUCCES : modèle correctement rechargé.
```

Le modèle est toujours disponible après le redémarrage du serveur.

- L'expérience MLflow a été conservée.
- Le Run ID est resté identique.
- Le modèle a été retrouvé sans nouvel entraînement.
- Les probabilités et les alertes sont restées identiques.

La base SQLite et le stockage des artefacts assurent donc la persistance des résultats.

---

## 10. Bilan de la S2

La S2 est terminée et les vérifications ont réussi.

Ce qui a été réalisé :
- Neuf configurations testées sur trois familles de modèles.
- Comparaison des performances sur le jeu de validation.
- Sélection de la régression logistique avec C = 0.1.
- Seuil de décision retenu : environ 0.210.
- Évaluation finale sur le jeu de test de juin.
- Enregistrement des expériences, paramètres, métriques et modèles dans MLflow.
- Rechargement du modèle sans réentraînement.
- Vérification de l'identité de 200 prédictions.
- Vérification de la persistance après redémarrage du serveur MLflow.

Le modèle final obtient un rappel de 82.22 % et un ROC-AUC de 83.24 % sur le jeu de test.

La S1 avait permis de construire un premier modèle reproductible. La S2 a permis d'approfondir la comparaison, de sélectionner une configuration optimisée et de mettre en place un suivi expérimental avec MLflow.

Conclusion : le modèle est entraîné, évalué, enregistré, rechargeable et persistant après redémarrage de MLflow.
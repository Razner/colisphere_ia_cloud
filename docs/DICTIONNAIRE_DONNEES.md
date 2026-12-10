# Dictionnaire des données · Colisphère J1

`data/livraisons.csv` représente 25 000 demandes et leurs livraisons simulées, de janvier à juin 2026 pour les dates de demande. Une ligne correspond à un colis. Les dépôts et contraintes d’exploitation sont fictifs dans ce jeu. Les conditions météo, trafic et charge représentent des informations simulées disponibles lors de la demande. Les horodatages du fichier sont en UTC.

| Champ | Type ou unité | Description |
|---|---|---|
| `colis_id` | Chaîne | Identifiant unique de la demande dans le jeu |
| `date_demande` | Date-heure UTC | Création de la demande et instant de prédiction |
| `depot_id` | Catégorie | Dépôt d’affectation LYN, LIL ou MRS |
| `code_postal` | Chaîne de cinq chiffres | Code postal de destination. Conserver les zéros initiaux |
| `poids_kg` | Décimal en kg | Poids déclaré du colis |
| `distance_km` | Décimal en km | Estimation de la distance à la demande |
| `creneau_debut` | Date-heure UTC | Début du créneau promis à la demande |
| `creneau_fin` | Date-heure UTC | Fin du créneau promis à la demande |
| `meteo_zone` | Catégorie | Condition connue à la demande, parmi `normal`, `pluie` et `fortes_pluies` |
| `indice_congestion` | Entier de 0 à 100 | Indice de circulation connu à la demande |
| `charge_depot_pct` | Entier en % | Charge opérationnelle estimée du dépôt à la demande |
| `actual_delivery_at` | Date-heure UTC | Heure effective, observée après la demande. Réservée à la construction ou à la vérification de la cible |
| `is_late` | Entier binaire | 1 si la livraison survient après `creneau_fin`, 0 si elle survient au plus tard à cette heure |

Chaque colis a une livraison effective dans le scénario. L’affectation et le créneau promis sont stables pour la demande. Les conditions et le rythme des demandes évoluent au cours de la période. Le jeu porte sur le retard des colis livrés.

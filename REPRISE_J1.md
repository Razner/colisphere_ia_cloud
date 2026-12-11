# Reprendre J1 avant de poursuivre J2

1. Dans votre projet, vérifier Python 3.12 et restaurer l’environnement depuis votre verrou avec `uv sync --locked --python 3.12`.
2. Vérifier la présence du CSV et la lecture correcte des codes postaux comme chaînes. Consulter le dictionnaire et vérifier la cible par comparaison de l’heure de livraison et de la fin de créneau.
3. Vérifier votre séparation temporelle et la disponibilité des variables au score. Terminer l’entraînement et la sauvegarde du pipeline si nécessaire. Tester la prédiction sur une demande dans un processus indépendant et noter la classe, le seuil et la probabilité.
4. Redémarrer votre serveur local avec les chemins J1 habituels. Retrouver votre expérience, des runs terminés, paramètres, métriques, artefacts et modèles journalisés. Un run terminé peut exister avec des artefacts manquants si les chemins de stockage ont changé.
5. Pour compléter une étape manquante, reprendre le kit J1 et les manipulations Maintena sur la persistance et le suivi. Enregistrer plusieurs configurations dans votre propre expérience et vérifier le rechargement d’un modèle avant la création des versions J2.

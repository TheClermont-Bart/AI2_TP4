# Discussion MCP — SAMVA

## 1. Cycle de vie du modèle

Au démarrage du serveur (`serveur_mcp.py`), le modèle entraîné est chargé une seule fois depuis `model.keras` via `charger_modele()`. 
Il reste ensuite en mémoire dans la variable globale `model`. Les appels à `analyser_panneau` réutilisent ce même réseau déjà chargé : 
on évite de relire le fichier à chaque prédiction.

Quand `entrainer_panneau` est appelé, le serveur passe en état « non prêt » (`modele_pret = False`). 
Pendant cet intervalle, `analyser_panneau` refuse les nouvelles images. 
L’entraînement se fait sur un seul exemple (1 époque), puis le modèle est sauvegardé immédiatement sur disque. 
Le bloc `finally` remet toujours `modele_pret` à `True`, même en cas d’erreur (fichier manquant, image illisible, catégorie invalide).

### Impacts sur la performance

- **Démarrage plus lent** : TensorFlow et le chargement de `model.keras` coûtent cher au lancement, mais une seule fois.
- **Inférence rapide** : une fois le modèle en mémoire, `predict` reste léger.
- **Blocage temporaire** : pendant `fit`, le serveur ne peut plus analyser d’image. Sur un véhicule, cela créerait un trou de disponibilité.
- **Écriture disque** : chaque entraînement réécrit `model.keras`. C’est lent et risqué (on écrase la version précédente).
- **Oublie catastrophique** : une seule image peut déplacer les poids et dégrader les 43 classes déjà apprises.

En résumé, le cycle de vie privilégie la simplicité (un modèle global, un drapeau d’état) au prix d’une disponibilité réduite pendant l’entraînement et d’un risque de dégradation du modèle.

## 2. Sécurité et fiabilité

Dans un véhicule autonome, laisser un LLM appeler directement le modèle de vision via MCP introduit des risques importants. Deux risques majeurs et leurs atténuations déterministes :

### Risque 1 — Accès arbitraire aux fichiers (Path Traversal)

L’outil reçoit un chemin libre (`chemin_image`). 
Un LLM (ou un prompt malveillant) pourrait demander des chemins hors du dossier prévu, par exemple `../../Documents/secret.png` ou un fichier système. 
Même si OpenCV échoue souvent sur un non-image, le serveur tente quand même d’ouvrir le chemin.

**Atténuation déterministe :**
- Accepter uniquement des chemins situés sous un dossier autorisé (ex. `assets/`).
- Résoudre le chemin réel (`Path.resolve()`) et refuser tout fichier hors de cette racine.
- Optionnel : n’accepter que certaines extensions (`.ppm`, `.png`, `.jpg`).

### Risque 2 — Décision critique sur une prédiction peu fiable

`analyser_panneau` renvoie toujours une catégorie, même si la confiance est faible (ex. 35 %). 
Dans un véhicule, le LLM pourrait freiner, tourner ou continuer sur cette base. 
Une mauvaise classification à faible confiance est dangereuse.

**Atténuation déterministe :**
- Définir un seuil minimal de confiance (ex. 80 %).
- Si la confiance est sous le seuil, retourner un refus explicite du type :  
  `Confiance insuffisante (35.2%). Aucune décision de conduite ne doit être prise.`
- Ne jamais laisser le LLM interpréter seul une confiance faible comme un panneau « probable ».

### Autres précautions utiles

- Valider strictement la catégorie reçue par `entrainer_panneau` (déjà fait : entier entre 0 et 42).
- Empêcher l’analyse pendant l’entraînement (`modele_pret`) pour éviter des réponses incohérentes.
- Éviter tout `print` / log TensorFlow sur stdout, sinon le transport MCP stdio est corrompu.

## Conclusion

Le serveur MCP expose correctement l’inférence, la liste des catégories et un entraînement protégé par un état interne. 
Le point fragile reste la confiance accordée au LLM : 
sans contrôle de chemin et sans seuil de confiance, une mauvaise requête ou une prédiction incertaine peut devenir une décision dangereuse.

Commande pour exécuter dans un navigateur : uv run fastmcp dev inspector serveur_mcp.py --inspector-version 0.16.4 
Celui dans le TP me donnait des erreurs inconnu.
# Discussion MCP

## 1. Cycle de vie

Au démarrage du serveur (serveur_mcp.py), le modèle entraîné est chargé une seule fois depuis model.keras via charger_modele(). 
Il reste ensuite en mémoire dans la variable globale model. 
Les appels à analyser_panneau réutilisent ce même réseau déjà chargé comme ca on évite de relire le fichier à chaque prédiction.

Quand entrainer_panneau est appelé, le serveur passe en état non prêt (modele_pret = False). 
Pendant ce temps, analyser_panneau refuse les nouvelles images. 
L’entraînement se fait sur un seul exemple (1 epochs), puis le modèle est sauvegardé.
Le bloc finally remet toujours modele_pret à True, même en cas d’erreur.

### Impacts sur la performance

- **Démarrage plus lent** : TensorFlow et le chargement de model.keras coûtent cher au lancement, mais une seule fois.
- **Inférence rapide** : une fois le modèle en mémoire, predict reste léger.
- **Blocage temporaire** : pendant fit, le serveur ne peut plus analyser d’image.
- **Écriture** : chaque entraînement réécrit model.keras.

Le cycle de vie est simple (un modèle global, un drapeau d’état) mais cause une disponibilité réduite pendant l’entraînement.

## 2. Sécurité et fiabilité

Deux risques majeurs et leurs atténuations déterministes :

### Risque 1 — Accès aux fichiers

L’outil reçoit un chemin libre (chemin_image). 
Un LLM (ou un prompt malveillant) pourrait demander des chemins hors du dossier prévu, par exemple ../Documents/secret.png
ou un fichier système. Même si OpenCV échoue sur un non-image, le serveur tente quand même d’ouvrir le chemin.

**Atténuation :**

- Accepter uniquement des chemins situés sous un dossier autorisé (ex: assets/).
- Résoudre le chemin réel (Path.resolve()) et refuser tout fichier hors de cette racine.
- Autre : n’accepter que certaines extensions (.ppm,.png,.jpg).

### Risque 2 — Décision critique sur une prédiction peu fiable

analyser_panneau renvoie toujours une catégorie, même si la confiance est faible (ex. 35 %).  
Une mauvaise classification à faible confiance est dangereuse.

**Atténuation :**

- Définir un seuil minimal de confiance (ex. 80 %).
- Si la confiance est sous le seuil, retourner un refus explicite du type :  
  Confiance insuffisante

**Autres précautions**

- Valider strictement la catégorie reçue par entrainer_panneau (entier entre 0 et 42).
- Empêcher l’analyse pendant l’entraînement (modele_pret) pour éviter des réponses incohérentes.
- Éviter tout print / log TensorFlow sur stdout, sinon le transport MCP stdio est corrompu.

## Conclusion

Le serveur MCP expose l’inférence, la liste des catégories et un entraînement protégé par un état interne. 
Le point fragile reste la confiance accordée : 
sans contrôle de chemin et sans seuil de confiance, une mauvaise requête ou une prédiction incertaine peut devenir une mauvaise décision.

Commande pour exécuter dans un navigateur : uv run fastmcp dev inspector serveur_mcp.py --inspector-version 0.16.4 

![fonctionnel](fonctionnel.png)

Celui dans le TP me donnait des erreurs inconnu.

![non-fonctionnel](erreur_browser.png)
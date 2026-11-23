from pathlib import Path
import cv2
import numpy as np
import tensorflow as tf
from fastmcp import FastMCP
import samva

mcp = FastMCP("samva-serveur") #Creer le serveur et lui donne le nom de samva-serveur

MODEL_PATH = Path("model.keras") #Chemin du fichier du modele deja entrainer
model: tf.keras.Model | None = None #Variable globale qui contient le model une fois charger_modele

def charger_modele()->None:
    global model #Modifier la variable model du fichier, pas en créer une locale à la fonction
    model = tf.keras.models.load_model(MODEL_PATH) #Lit model.keras et place le réseau de neurones dans model

charger_modele()

def preparer_image(chemin: str) -> np.ndarray | str:
    """Retourne l'image prête pour predict, ou un message d'erreur."""
    path = Path(chemin)
    if not path.is_file():
        return f"Erreur : le fichier '{chemin}' n'existe pas."
    img = cv2.imread(str(path), 1)
    if img is None:
        return f"Erreur : impossible de lire l'image '{chemin}'."
    img = samva.normaliser_image(img)
    return np.expand_dims(img, axis=0) #Ajoute une dimension de taille 1 à index 0 indiqué par axis.

@mcp.tool()
def analyser_panneau(chemin_image: str) -> str:
    """Analyse une image de panneau et retourne la catégorie prédite avec sa confiance."""
    resultat = preparer_image(chemin_image)
    if isinstance(resultat, str):
        return resultat  # message d'erreur
    predictions = model.predict(resultat, verbose=0)
    # predictions.shape == (1, 43)
    proba = predictions[0]
    categorie = int(np.argmax(proba))
    confiance = float(proba[categorie]) * 100
    return (
        f"Panneau détecté : catégorie {categorie} "
        f"(confiance {confiance:.1f}%).\n"
    )

@mcp.resource("categories://liste")
def categories() -> str:
    """Liste des 43 catégories de panneaux reconnues par SAMVA."""
    lignes = [f"{i}: Catégorie {i}" for i in range(samva.NUM_CATEGORIES)]
    return "\n".join(lignes)

if __name__ == "__main__":
    mcp.run()  # transport stdio par défaut




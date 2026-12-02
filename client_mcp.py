import asyncio
from pathlib import Path
from fastmcp import Client

async def verifier() -> None:
    async with Client(Path("serveur_mcp.py")) as client:

        ressources = await client.list_resources()
        contenu = await client.read_resource("categories://liste")
        print(contenu[0].text.strip())

        outils = await client.list_tools()
        print("Outils :", [o.name for o in outils])

        resultat_entrainement = await client.call_tool(
            "entrainer_panneau",
            {"chemin_image": "assets/14/00000_00000.ppm", "categorie": 14},
        )
        print(resultat_entrainement.content[0].text.strip())

        resultat_analyse = await client.call_tool(
            "analyser_panneau",
            {"chemin_image": "assets/14/00000_00000.ppm"},
        )
        print("Réponse :", resultat_analyse.content[0].text.strip())

asyncio.run(verifier())

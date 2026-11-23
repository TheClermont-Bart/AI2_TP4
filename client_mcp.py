import asyncio
from fastmcp import Client

async def verifier() -> None:
    async with Client("serveur_mcp.py") as client:

        outils = await client.list_tools()
        print("Outils :", [o.name for o in outils])

        resultat = await client.call_tool(
            "analyser_panneau",
            {"chemin_image": "assets/14/00000_00000.ppm"},
        )
        print("Réponse :", resultat)

asyncio.run(verifier())
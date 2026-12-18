"""The words of the files made for the user, in their language.

English is in the code; the others are here. The 3D view has its own list (viewer/page.html).
"""

from __future__ import annotations

from typing import Any

LANGUAGES = {
    "en": {},
    "fr": {
        # list of materials
        "Item": "Désignation", "Quantity": "Quantité", "Status": "Statut",
        "Reference": "Référence", "Supplier": "Fournisseur", "Unit price": "Prix unitaire",
        "Currency": "Devise", "Link": "Lien", "Process": "Fabrication", "Material": "Matière",
        "Mass (g)": "Masse (g)", "Role": "Rôle", "Datasheet": "Fiche technique",
        "Source of the CAD": "Source de la CAO", "Parts": "Pièces", "Note": "Remarque",
        "to make": "à fabriquer", "to buy": "à acheter", "already there": "déjà là",
        "wiring": "câblage", "estimated total length {0} cm": "longueur totale estimée {0} cm",
        "{0} to measure": "{0} à mesurer",
        # columns to tick
        "Connected": "Branché", "Ordered": "Commandé", "Received": "Reçu",
        "File ready": "Fichier prêt", "Made": "Fabriqué",
        # wires
        "No.": "N°", "From": "De", "To": "Vers", "Colour": "Couleur", "Type": "Type",
        "Size": "Section", "Length": "Longueur", "Length (mm)": "Longueur (mm)",
        "Connector": "Connecteur", "Wire {0}": "Fil {0}", ": ": " : ",
        "wire": "fil", "cut wire": "fil coupé", "jumper": "jumper", "cable": "câble",
        "male-male": "mâle-mâle", "male-female": "mâle-femelle",
        "female-male": "mâle-femelle", "female-female": "femelle-femelle",
        "red": "rouge", "black": "noir", "orange": "orange", "yellow": "jaune", "green": "vert",
        "blue": "bleu", "purple": "violet", "brown": "marron", "pink": "rose",
        "cyan": "turquoise", "grey": "gris", "white": "blanc",
        # diagram
        "Wiring": "Câblage", "Grounds": "Masses", "Power supply": "Alimentation",
        "Motors and loads": "Moteurs et charges", "Signals": "Signaux",
        "DO NOT CONNECT: errors to correct ({0}).":
            "NE PAS BRANCHER : erreurs à corriger ({0}).",
        "Not checked: {0}. See the list before you connect.":
            "Points non vérifiés : {0}. Voir la liste avant de brancher.",
        "free: ": "libres : ",
        "seen from above": "vue de dessus", "seen from below": "vue de dessous",
        "seen from the front": "vue de face", "seen from the back": "vue de derrière",
        "seen from the left": "vue de gauche", "seen from the right": "vue de droite",
        "Paths of the wires, to correct": "Passage des fils, à corriger",
        "Not checked yet": "Pas encore vérifié", "Precautions": "Précautions",
        "Print or save as PDF": "Imprimer ou enregistrer en PDF",
        "Before the first power-up": "Avant la première mise sous tension",
        "batteries out, connect and tick each wire; check with a multimeter that there is no short"
        " circuit between + and ground; check the polarity; then put the batteries in. This"
        " diagram does not guarantee that the circuit is safe.":
            "piles retirées, branche et coche chaque fil ; contrôle au multimètre qu'il n'y a pas"
            " de court-circuit entre le + et la masse ; vérifie la polarité ; puis mets les piles."
            " Ce schéma ne garantit pas que le montage est sans danger.",
    },
}  # fmt: skip
LANGUAGE = {
    "type": "string",
    "enum": list(LANGUAGES),
    "description": "Language of the words in csv, html, svg and wires: the user's if it is there."
    " Default 'en'.",
}


def say(text: str, language: str = "en", *values: Any) -> str:
    """`text` (English) in this language, with its {0}, {1}... filled."""
    out = LANGUAGES[language].get(text, text)
    for i, v in enumerate(values):
        out = out.replace(f"{{{i}}}", str(v))
    return out


def told(message: str, language: str) -> str:
    """A message of the checks, which has its translations with it (circuit_check.Told)."""
    return str(getattr(message, language, message))

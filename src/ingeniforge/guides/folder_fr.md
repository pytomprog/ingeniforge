# Dossier de conception 3D

- Pour construire, modifier ou mesurer une pièce, utilise uniquement les outils du serveur MCP `ingeniforge`. N'écris pas de script et ne
  passe pas par le terminal pour faire de la CAO. Si un outil manque ou échoue, dis-le clairement.
- Si l'utilisateur décrit un objet complet plutôt qu'une pièce avec ses cotes, suis le guide `concevoir`.
- Au début, donne un nom au projet avec `name_project`. Pour modifier une pièce existante, préfère `edit_step` à une reconstruction.
- Dès la première pièce, ouvre la vue 3D dans ton navigateur intégré si tu en as un, sinon donne le lien. Prends celui que donne le
  serveur `ingeniforge` : il ouvre le modèle de cette conversation. Elle se met à jour seule : inutile de la rouvrir ensuite.
- L'utilisateur peut citer le nom d'une face ou d'une arête lu dans cette vue, par exemple `base.top`.
- Avant de dire que c'est fini, vérifie les cotes demandées avec `get_state` ou `measure`.
- Le modèle est sauvegardé tout seul après chaque changement. Pour reprendre celui d'une autre conversation : `list_files`, puis
  `load_model`. Pour un fichier STEP, 3MF ou STL : `export_model` (avec `language: "fr"` pour les listes et le câblage).
- Pièce achetée (moteur, capteur…) : l'utilisateur dépose son fichier STEP dans le dossier `imports/`, puis tu utilises `import_model`.
- Réponds en français, brièvement, en mm.

<h1 align="center"><img src="docs/images/banner.png" alt="IngeniForge: from idea to reality" width="100%"></h1>

*[English version](README.md)*

**Décris un objet à une IA et obtiens un vrai objet : des pièces 3D à imprimer ou à découper, la liste des achats, le câblage et le montage.**

IngeniForge donne à Claude ou à Codex les outils d'un vrai logiciel de CAO. L'IA ne devine pas la géométrie : elle demande une boîte, un trou, une
charnière, et le noyau CAO ([build123d](https://github.com/gumyr/build123d) / OpenCascade) les calcule, les vérifie et répond. Tu vois le modèle
se construire dans une vue 3D, tu le modifies à la souris et tu discutes.

![Un petit robot dans la vue 3D : pièces, notes, matériel](docs/images/robot.png)

- **Des pièces** qui restent modifiables : « allonge la base à 120 mm », et les trous suivent.
- **Des assemblages qui bougent** : pivots, glissières, engrenages, avec détection des collisions.
- **De vrais projets** : composants achetés, liste du matériel, couleurs, listes à cocher.
- **De l'électronique** : schéma de câblage, vérification des tensions et des courants, fils à leur vraie longueur dans le modèle 3D.
- **Des fichiers pour fabriquer** : STL et 3MF (pièces posées à plat), STEP, DXF, fiche de câblage à imprimer.

| Le schéma de câblage de ce robot | Un mécanisme qui bouge |
|---|---|
| ![Schéma de câblage](docs/images/wiring.png) | ![Bielle-manivelle](docs/images/crank.png) |

> C'est une première version : elle fait des erreurs. Elle ne calcule pas la solidité et ne prouve jamais qu'un circuit est sans danger. Vérifie
> avant de fabriquer, d'acheter ou de brancher.

> Essayé dans de vraies conversations avec Claude sous Linux. Codex devrait marcher : sa connexion au serveur est testée, mais aucune vraie
> conversation n'a encore été essayée. De même pour Claude sous Windows et Mac. Dis-nous ce que ça donne.

## Installer

Il faut Linux, Windows ou macOS, environ 2 Go de disque, et [Claude](https://claude.com/download) (onglet Code, ou Claude Code) ou
[Codex](https://developers.openai.com/codex).

1. Installe [uv](https://docs.astral.sh/uv/getting-started/installation/), qui installe les programmes Python. Puis ouvre un nouveau terminal.
2. Installe IngeniForge :

   ```bash
   uv tool install --python 3.12 git+https://github.com/pytomprog/ingeniforge
   uv tool update-shell
   ```
3. Dans un nouveau terminal, crée un dossier pour tes objets et vérifie que tout marche :

   ```bash
   ingeniforge setup mes-objets
   ingeniforge check mes-objets
   ```

`setup` n'écrit que dans ce dossier. Il ne change aucun réglage de Claude ni de Codex.

## Utiliser

1. Ouvre le dossier `mes-objets` dans Claude (onglet Code) ou Codex. Accepte le dossier, puis le serveur `ingeniforge` : les deux le demandent la
   première fois.
2. Dis ce que tu veux :
   - une pièce : *« Une plaque de 80 × 50 × 8 mm avec un trou de 12 mm au milieu et les coins arrondis. »*
   - un objet complet : *« Je voudrais concevoir un petit robot qui suit une ligne. »* On te pose quelques questions, puis tu choisis entre deux
     ou trois maquettes. Pour lancer ce guide toi-même : `/concevoir` dans Claude, `$concevoir` dans Codex.
   - un exemple pour commencer : *« Ouvre example_robot. »* Il y en a trois, en anglais : `example_bracket` (une équerre à curseurs),
     `example_crank` (un mécanisme) et `example_robot` (64 pièces, avec son câblage).
3. La vue 3D s'ouvre sur `http://127.0.0.1:8765`, sur ton ordinateur seulement. Clique sur une face pour copier son nom et t'en servir dans ta
   demande.

Tes fichiers sont dans le dossier : modèles dans `saves/`, fichiers à imprimer dans `exports/`, objets complets dans `projets/`. Mets les
fichiers STEP des pièces achetées dans `imports/`.

## Mettre à jour, enlever

```bash
uv tool upgrade ingeniforge
ingeniforge setup mes-objets
uv tool uninstall ingeniforge
```

Relance `setup` après une mise à jour, ou si tu déplaces le dossier. Ce que tu as écrit est gardé.

## En cas de problème

- `ingeniforge check mes-objets` dit quelle étape échoue.
- *« This computer cannot draw images »* : le pilote graphique n'a pas OpenGL. Tout le reste marche, mais l'IA ne peut pas regarder d'images de la pièce.
- La vue 3D ne s'ouvre pas : lance `ingeniforge view`.

## En savoir plus

Travailler sur le code : [docs/development.md](docs/development.md). Licence : [Apache 2.0](LICENSE).

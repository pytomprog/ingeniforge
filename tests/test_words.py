"""Each text for the user has its translation, in the files and in the 3D view."""

import re
from pathlib import Path

import pytest

import ingeniforge.viewer
from ingeniforge.mcp_server import materials, wiring
from ingeniforge.mcp_server.wiring_svg import COLORS, KINDS, color_of
from ingeniforge.mcp_server.words import LANGUAGES, say

PAGE = (Path(ingeniforge.viewer.__file__).parent / "page.html").read_text(encoding="utf-8")
TEXT = r'"((?:[^"\\]|\\.)*)"'


def known() -> set[str]:
    block = PAGE[PAGE.index("const WORDS") : PAGE.index("const LANG")]
    return {m[0] for m in re.findall(TEXT + r': ("|$)', block)}


def test_the_page():
    script = PAGE[PAGE.index("const LANG") :]
    asked = set(re.findall(r"\btx\(" + TEXT, script))
    for pair in re.findall(rf"\bmany\([^\"]*{TEXT}, {TEXT}", script):
        asked |= {*pair}
    static = re.sub(r"<select id=\"lang\".*?</select>", "", PAGE[PAGE.index("<body") :])
    static = static[: static.index("<script>")]
    asked |= {x.strip() for x in re.findall(r">([^<>]*[a-z]{2}[^<>]*)<", static)}
    asked |= {x for _, x in re.findall(r' (title|aria-label)="([^"]+)"', static)}
    same = {"Iso", "notes", ": "}
    assert len(asked) > 150 and not asked - known() - same
    assert not re.search("[éèêàçù]", re.sub("Français", "", script))


@pytest.mark.parametrize("language", [x for x in LANGUAGES if x != "en"])
def test_the_files(language):
    asked = {*wiring.HEADS, *wiring.SIDES.values(), wiring.CARE, *COLORS, *KINDS.values(),
             *materials.COLUMNS.values(), *materials.STATUS_SAID.values(),
             *(t.capitalize() for t in materials.TICKS)}  # fmt: skip
    code = "".join(Path(m.__file__).read_text(encoding="utf-8") for m in (wiring, materials))
    asked |= set(re.findall(r"\bsay\(\s*" + TEXT, code))
    assert not asked - {*LANGUAGES[language]}
    assert say("Wire {0}", language, 3) != say("Wire {0}", "en", 3) == "Wire 3"
    assert all(color_of(say(c, language))[1] == c for c in COLORS)


def test_the_two_guides_say_the_same():
    """Same steps, and the same tools and arguments."""
    folder = Path(ingeniforge.viewer.__file__).parents[1] / "guides"
    texts = [(folder / n / "SKILL.md").read_text(encoding="utf-8")
             for n in ("design-object", "concevoir")]  # fmt: skip
    marks = [re.findall(r"^(#+|\d+\.|\|)", x, re.M) for x in texts]
    assert marks[0] == marks[1]
    tools = [set(re.findall(r"`([a-z]+(?:_[a-z]+)+)", x)) for x in texts]
    names = {"nano_pins", "broches_nano", "wheel_rim", "roue_jante", "board_1", "carte_1",
             "header_1", "barrette_1"}  # fmt: skip
    assert tools[0] - names == tools[1] - names

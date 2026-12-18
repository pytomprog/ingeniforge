import json
import sys
import tomllib

import pytest

from ingeniforge.cli import check, main, setup
from ingeniforge.mcp_server.files import FileTools
from ingeniforge.mcp_server.tools import CadToolbox


def test_setup(tmp_path, capsys):
    folder = tmp_path / "mes projets é"
    main(["setup", str(folder), "--language", "fr"])
    assert "Ready" in capsys.readouterr().out
    ours = json.loads((folder / ".mcp.json").read_text("utf-8"))["mcpServers"]["ingeniforge"]
    codex = tomllib.loads((folder / ".codex/config.toml").read_text("utf-8"))
    codex = codex["mcp_servers"]["ingeniforge"]
    assert ours["command"] == codex["command"] == sys.executable
    assert ours["args"] == codex["args"] and ours["args"][-1] == str(folder)
    assert codex["startup_timeout_sec"] > 10
    for place in (".claude", ".agents"):
        for guide in ("concevoir", "design-object"):
            text = (folder / place / "skills" / guide / "SKILL.md").read_text("utf-8")
            assert text.startswith(f"---\nname: {guide}\n")
    assert "Réponds en français" in (folder / "AGENTS.md").read_text("utf-8")
    assert setup(folder, "fr") == []  # nothing to do the second time
    (folder / "saves/example_robot.json").unlink()
    assert setup(folder, "fr") == []  # an example that was removed does not come back


@pytest.mark.slow
def test_the_examples_open(tmp_path):
    setup(tmp_path, "en")
    tb = CadToolbox(
        workdir=tmp_path, named=True, relations=True, assembly=True, parameters=True,
        electronics=True,
    )  # fmt: skip
    FileTools(tb, tmp_path)
    for name, parts in (("bracket", 1), ("crank", 4), ("robot", 30)):
        out = tb.call("load_model", {"name": f"example_{name}", "replace": True})
        assert out["ok"] and not out.get("warnings"), out
        assert len(tb.session.names) == parts
    assert tb.call("get_assembly", {})["overlaps"] == []


def test_what_the_user_wrote_is_kept(tmp_path):
    (tmp_path / ".codex").mkdir()
    (tmp_path / ".mcp.json").write_text('{"mcpServers": {"other": {"command": "x"}}, "a": 1}')
    toml = tmp_path / ".codex/config.toml"
    toml.write_text('model = "m"\n[mcp_servers.ingeniforge]\ncommand = "old"\nargs = [\n  "a",\n]\n'
                    '\n[mcp_servers.ingeniforge.env]\nA = "1"\n'
                    '[mcp_servers.other]\ncommand = "x"\n')  # fmt: skip
    (tmp_path / "CLAUDE.md").write_text("mine")
    guide = tmp_path / ".claude/skills/concevoir/SKILL.md"
    guide.parent.mkdir(parents=True)
    guide.write_text("changed by hand")
    said = setup(tmp_path, "en")
    assert "kept as it is: CLAUDE.md" in said and (tmp_path / "CLAUDE.md").read_text() == "mine"
    assert guide.with_name("SKILL.md.old1").read_text() == "changed by hand"
    data = json.loads((tmp_path / ".mcp.json").read_text("utf-8"))
    assert data["a"] == 1 and set(data["mcpServers"]) == {"other", "ingeniforge"}
    data = tomllib.loads(toml.read_text("utf-8"))
    assert data["model"] == "m" and data["mcp_servers"]["other"] == {"command": "x"}
    assert data["mcp_servers"]["ingeniforge"]["command"] == sys.executable
    assert data["mcp_servers"]["ingeniforge"]["env"] == {"A": "1"}


@pytest.mark.parametrize("place", [".mcp.json", ".codex/config.toml"])
def test_a_broken_file_stops_everything(tmp_path, place):
    (tmp_path / place).parent.mkdir(exist_ok=True)
    (tmp_path / place).write_text("{ [")
    with pytest.raises(SystemExit, match="cannot be read"):
        setup(tmp_path, "en")
    assert [p.name for p in tmp_path.rglob("*") if p.is_file()] == [place.split("/")[-1]]


@pytest.mark.slow
def test_check(tmp_path):
    with pytest.raises(SystemExit, match="not ready"):
        check(tmp_path)
    setup(tmp_path, "en")
    said = check(tmp_path)
    assert len(said) == 4 and not any("FAILED" in x for x in said), said
    assert not list((tmp_path / "exports").iterdir())
    assert len(list((tmp_path / "saves").iterdir())) == 3 and not list(
        tmp_path.glob(".installation*")
    )


def test_a_folder_with_the_old_name(tmp_path):
    (tmp_path / ".mcp.json").write_text('{"mcpServers": {"cadagent": {"command": "x"}}}')
    (tmp_path / "CLAUDE.md").write_text("mine, with `cadagent` in it")
    setup(tmp_path, "fr")
    data = json.loads((tmp_path / ".mcp.json").read_text("utf-8"))
    assert set(data["mcpServers"]) == {"ingeniforge"}
    assert (tmp_path / "CLAUDE.md").read_text() == "mine, with `ingeniforge` in it"
    assert (tmp_path / "CLAUDE.md.old1").exists() and (tmp_path / ".mcp.json.old1").exists()

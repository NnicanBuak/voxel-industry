"""Keeps docs/code-map.md and AGENTS.md honest: every file path they name must exist.

Map entries are written loosely (`vi_core/src/units.rs`, `chunk.rs`,
`machines/{flat,ground,rocket}.rs`), so a token passes if it resolves from a
known root or any repo file ends with it. Moving a file breaks this test until
the map is updated.
"""
import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAPS = ("docs/code-map.md", "AGENTS.md", "docs/agent-brief.md", "docs/workflow.md", "docs/perf-rules.md")
EXTENSIONS = (".rs", ".wgsl", ".md", ".ron", ".py", ".toml", ".yml", ".mask", ".glb", ".ogg")
# Generated or local-only paths the map mentions on purpose.
IGNORED = {"graphics.user.ron", "assets/graphics.user.ron", "world.sav", "shot.png",
           "target/", "dist/", "dist/vX.Y.Z/", "shots/", "assets/saves/", "logs/"}
TOKEN = re.compile(r"`([^`\s]+)`")


def expand(token: str) -> list[str]:
    match = re.search(r"\{([^}]+)\}", token)
    if not match:
        return [token]
    return [token[:match.start()] + part + token[match.end():] for part in match.group(1).split(",")]


def repo_files() -> list[str]:
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"],
                         cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [line.replace("\\", "/") for line in out.splitlines()]


def candidates(text: str) -> set[str]:
    found = set()
    for raw in TOKEN.findall(text):
        token = raw.strip("()+,").split("::")[0]
        if "*" in token or "<" in token or "$" in token or token.startswith(("-", "http")):
            continue
        token = re.sub(r"\(\.exe\)$", "", token)
        for path in expand(token):
            if path.rstrip("/").endswith(EXTENSIONS) or (path.endswith("/") and len(path) > 1):
                found.add(path)
    return found - IGNORED


class CodeMapTests(unittest.TestCase):
    def test_paths_in_maps_exist(self):
        files = repo_files()
        dirs = {str(Path(f).parent).replace("\\", "/") for f in files}
        missing = []
        for map_name in MAPS:
            text = (ROOT / map_name).read_text(encoding="utf-8")
            for path in sorted(candidates(text)):
                clean = path.rstrip("/")
                if path.endswith("/"):
                    ok = any(d == clean or d.endswith("/" + clean) or d.startswith(clean + "/")
                             or ("/" + clean + "/") in ("/" + d + "/") for d in dirs)
                else:
                    ok = any(f == clean or f.endswith("/" + clean) for f in files)
                if not ok:
                    missing.append(f"{map_name}: {path}")
        self.assertEqual(missing, [], "paths named in the code map do not exist:\n" + "\n".join(missing))

    def test_token_parsing(self):
        text = "`vi_game/src/hud.rs` (`rocket_menu`), `machines/{flat,ground}.rs`, `shaders/*.wgsl`, `--scenario`"
        self.assertEqual(candidates(text), {"vi_game/src/hud.rs", "machines/flat.rs", "machines/ground.rs"})


if __name__ == "__main__":
    unittest.main()

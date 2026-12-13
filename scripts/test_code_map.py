"""Regression tests for the generated source index and semantic navigation."""
import unittest

from changed_tests import crate_graph
from generate_code_map import INDEX, MAP, navigation_errors, render_index, repository_files, source_paths


class CodeMapTests(unittest.TestCase):
    def test_exact_repository_index(self):
        files = repository_files()
        self.assertEqual(navigation_errors(MAP.read_text(encoding="utf-8"), files), [])
        self.assertEqual(INDEX.read_text(encoding="utf-8"), render_index(files, crate_graph()))

    def test_new_removed_and_renamed_sources_change_index(self):
        files = {"Cargo.toml", "crates/vi_a/src/lib.rs", "docs/old.md"}
        graph = {"vi_a": set()}
        old = render_index(files, graph)
        added = files | {"crates/vi_a/src/new.rs"}
        self.assertNotEqual(old, render_index(added, graph))
        self.assertNotEqual(old, render_index(files - {"crates/vi_a/src/lib.rs"}, graph))
        self.assertNotEqual(old, render_index((files - {"crates/vi_a/src/lib.rs"}) | {"crates/vi_a/src/main.rs"}, graph))
        self.assertEqual(source_paths(files), ["Cargo.toml", "crates/vi_a/src/lib.rs"])

    def test_graph_changes_index(self):
        files = {"Cargo.toml"}
        self.assertNotEqual(render_index(files, {"vi_a": set()}), render_index(files, {"vi_a": {"vi_b"}}))

    def test_navigation_uses_exact_paths(self):
        files = {"crates/vi_a/src/main.rs", "crates/vi_b/src/main.rs", "docs/other.md"}
        self.assertEqual(navigation_errors("[a](../crates/vi_a/src/main.rs) [b](other.md)", files), [])
        self.assertTrue(navigation_errors("[a](../crates/vi_c/src/main.rs)", files))
        self.assertTrue(navigation_errors("[a](main.rs)", files))


if __name__ == "__main__":
    unittest.main()

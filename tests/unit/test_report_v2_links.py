"""The links of a text, as seen from another file (hmrec.report_v2.links; v2-s7-m3)."""

import pytest

from hmrec.report_v2.links import moved, path_from_root, pictures, seen_from

DESIGN = "docs/v2/design.md"


@pytest.mark.parametrize(
    ("target", "path"),
    [
        ("report.md", "docs/v2/report.md"),
        ("../v1/report.md#5-results", "docs/v1/report.md#5-results"),
        ("../../configs/v2/", "configs/v2/"),  # a folder keeps its sign
        ("../../README.md", "README.md"),
    ],
)
def test_a_link_leads_to_a_path_from_the_root_and_back(target: str, path: str) -> None:
    assert path_from_root(target, DESIGN) == path
    assert seen_from(path, DESIGN) == target


def test_a_text_that_moves_keeps_what_its_links_lead_to() -> None:
    text = """[the report](v2/report.md), ![a picture](v2/figures/a.png), [the rules](../AGENTS.md),
[a heading here](#install), [the web](https://example.org/a.md)

```bash
echo "[no link](v2/report.md)"
```

[after the block](README.md)
"""
    assert (
        moved(text, "docs/readme.source.md", "README.md")
        == """\
[the report](docs/v2/report.md), ![a picture](docs/v2/figures/a.png), [the rules](AGENTS.md),
[a heading here](#install), [the web](https://example.org/a.md)

```bash
echo "[no link](v2/report.md)"
```

[after the block](docs/README.md)
"""
    )
    assert moved(text, "docs/readme.source.md", "docs/other.md") == text  # the same folder
    assert pictures(text) == ["v2/figures/a.png"]
    assert pictures("```\n![no picture](b.png)\n```\n") == []

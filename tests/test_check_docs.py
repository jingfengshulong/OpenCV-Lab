from pathlib import Path
from urllib.parse import quote

import pytest

from tools import check_docs


def write(root, relative, content):
    p = root / relative
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return p


def test_chinese_duplicate_headings_and_encoded_spaces(tmp_path):
    write(
        tmp_path,
        "docs/中文 文件.md",
        "# 形状 · 匹配\n# 形状 · 匹配\n# 示例\n# 示例-1\n# 示例\n"
        "检查 标定\n===\n## [配方](../recipe.json) 与 `K/D` ###",
    )
    write(tmp_path, "recipe.json", "{}")
    write(tmp_path, "docs/images/图 1.png", "image placeholder")
    target = quote("docs/中文 文件.md")
    encoded_fragment = quote("形状--匹配-1")
    write(
        tmp_path,
        "README.md",
        "# 首页\n[本文](#首页)\n"
        '[空格](<docs/中文 文件.md#形状--匹配> "标题")\n'
        f"[编码]({target}#{encoded_fragment})\n"
        "[重复](<docs/中文 文件.md#示例-2>)\n"
        "[setext](<docs/中文 文件.md#检查-标定>)\n"
        "[格式](<docs/中文 文件.md#配方-与-kd>)\n"
        "![示例](docs/images/%E5%9B%BE%201.png)\n"
        "[目录](docs/images)\n",
    )
    checked, external, errors = check_docs.check(
        tmp_path, ("README.md", "docs/中文 文件.md")
    )
    assert (checked, external, errors) == (9, 0, [])
    assert check_docs.anchors("# A &amp; B\n# A & B") == {"a--b", "a--b-1"}


def test_broken_file_and_fragment_have_source_lines(tmp_path):
    write(tmp_path, "docs/a.md", "# 真实标题\n")
    write(
        tmp_path,
        "README.md",
        "# 首页\n[missing](missing.md)\n[broken](docs/a.md#旧标题)\n"
        "[self](#无此节)\n![bad](docs)\n[ok](docs/a.md#真实标题)",
    )
    checked, external, errors = check_docs.check(tmp_path, ("README.md",))
    assert checked == 5 and external == 0 and len(errors) == 4
    for line, part in (
        (2, "missing target"),
        (3, "#旧标题"),
        (4, "#无此节"),
        (5, "image destination"),
    ):
        assert any(
            error.startswith(f"README.md:{line}:") and part in error for error in errors
        )


def test_external_and_code_are_not_checked(tmp_path):
    content = r"""# Real
[external](https://example.invalid/no-page)
[protocol](//example.invalid/no-page)
[mail](mailto:test@example.invalid)
[file uri](file:///never/read)
`[inline](missing.md)`
``Example [nested](missing.md) `some``
````markdown
# pretend
[code](missing.md)
```
[still code](missing.md)
````
~~~sh
[other fence](missing.md)
~~~
    [indented](missing.md)
<!-- [comment](missing.md)
# pretend2
-->
\[escaped](missing.md)
[real](#real)
"""
    write(tmp_path, "README.md", content)
    assert check_docs.anchors(content) == {"real"}
    assert check_docs.check(tmp_path, ("README.md",)) == (1, 4, [])


def test_relative_paths_escape_absolute_encoded_and_missing_doc(tmp_path):
    write(tmp_path, "README.md", "# 标题")
    write(
        tmp_path,
        "docs/guide.md",
        "[root](../README.md#标题)\n[escape](../../outside.md)\n"
        "[encoded](%2E%2E/%2E%2E/outside.md)\n"
        "[absolute](%2Fetc/passwd)\n[drive](C:%5Csecret.md)\n"
        "[backslash](..%5CREADME.md)\n",
    )
    checked, external, errors = check_docs.check(
        tmp_path, ("docs/guide.md", "missing-source.md")
    )
    assert checked == 6 and len(errors) == 6 and external == 0
    assert any("escapes project root" in e and "docs/guide.md:2" in e for e in errors)
    assert any("escapes project root" in e and "docs/guide.md:3" in e for e in errors)
    assert any(
        "absolute or non-portable" in e and "docs/guide.md:4" in e for e in errors
    )
    assert any(
        "absolute or non-portable" in e and "docs/guide.md:5" in e for e in errors
    )
    assert any(
        "absolute or non-portable" in e and "docs/guide.md:6" in e for e in errors
    )
    assert any(e.startswith("missing-source.md:1:") for e in errors)


def test_symlink_file_directory_and_document_not_followed(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    outside = write(tmp_path, "outside.md", "# secret")
    (tmp_path / "outside_dir").mkdir()
    write(tmp_path, "outside_dir/secret.md", "# secret")
    try:
        (root / "file.md").symlink_to(outside)
        (root / "dir").symlink_to(tmp_path / "outside_dir", target_is_directory=True)
    except OSError:
        pytest.skip("symlinks not available")
    write(root, "README.md", "[file](file.md#secret)\n[folder](dir/secret.md#secret)")
    count, external, errors = check_docs.check(root, ("README.md", "file.md"))
    assert count == 2 and external == 0 and len(errors) == 3
    assert all("not followed" in e for e in errors)


def test_non_markdown_fragments_and_current_repo():
    # Source-line anchors and non-Markdown fragment semantics are deliberately
    # not interpreted by the checker. Project docs themselves must be clean.
    checked, external, errors = check_docs.check()
    assert checked > 0 and external > 0 and not errors
    assert check_docs.local_destination("engine.py#L10", Path("README.md")) == (
        Path("engine.py"),
        "L10",
    )


def test_main_reports_failure_and_line(monkeypatch, capsys):
    monkeypatch.setattr(
        check_docs,
        "check",
        lambda: (1, 2, ["README.md:17: missing.md: missing target"]),
    )
    assert check_docs.main() == 1
    out = capsys.readouterr()
    assert "README.md:17:" in out.err and "1 error(s)" in out.out


def test_comment_markers_inside_code_do_not_hide_following_links(tmp_path):
    write(
        tmp_path,
        "README.md",
        "# 首页\n```html\n<!-- unclosed demonstration\n```\n`<!--`\n[broken](missing.md)\n[good](#首页)",
    )
    checked, external, errors = check_docs.check(tmp_path, ("README.md",))
    assert checked == 2 and external == 0
    assert len(errors) == 1 and errors[0].startswith("README.md:6:")

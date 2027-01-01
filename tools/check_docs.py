"""Offline, intentionally small checker for project-owned inline Markdown links."""

import html
import os
import re
import stat
import sys
import unicodedata
from pathlib import Path, PurePosixPath, PureWindowsPath
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
DOCS = (
    "README.md",
    "HANDOFF.md",
    "PROGRESS.md",
    "OPERATORS.md",
    "docs/DEVELOPMENT.md",
    "docs/WORKFLOWS.md",
)
# Ordinary inline links/images, including <angle-delimited file names>, URL-encoded
# paths, and an optional quoted title. Not a complete Markdown parser.
LINK = re.compile(
    r"(?<!\\)(?P<image>!)?\[(?P<label>[^\[\]\n]*)\]\(\s*"
    r"(?P<url><[^<>\n]+>|[^\s()<>]+)"
    r'(?:[ \t]+(?:"[^"\n]*"|\x27[^\x27\n]*\x27))?[ \t]*\)'
)
ATX = re.compile(r"^ {0,3}#{1,6}[ \t]+(.*)$")
SETEXT = re.compile(r"^ {0,3}(?:=+|-+)[ \t]*$")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")
BACKTICKS = re.compile(r"`+")


def visible_lines(text):
    """Skip comments, fenced code and indented code examples; keep line numbers."""
    fence = None
    comment = False
    for n, line in enumerate(text.splitlines(), 1):
        if fence:
            if re.fullmatch(
                r" {0,3}" + re.escape(fence[0]) + "{" + str(len(fence)) + r",}[ \t]*",
                line,
            ):
                fence = None
            continue
        if not comment:
            match = FENCE.match(line)
            if match:
                fence = match[1]
                continue
            if line.startswith(("    ", "\t")):
                continue
        # Do not interpret a literal <!-- inside fenced or inline code as the
        # start of a real comment, which could hide every link after the example.
        masked = list(line)
        probe = without_code_spans(line)
        pos = 0
        while pos < len(line):
            if comment:
                closing = line.find("-->", pos)
                end = len(line) if closing < 0 else closing + 3
                masked[pos:end] = " " * (end - pos)
                pos = end
                comment = closing < 0
            else:
                opening = probe.find("<!--", pos)
                if opening < 0:
                    break
                pos = opening
                comment = True
        yield n, "".join(masked)


def without_code_spans(line):
    """Mask inline backtick-delimited code, preserving other text and positions."""
    runs = list(BACKTICKS.finditer(line))
    result = list(line)
    i = 0
    while i < len(runs):
        opening = runs[i]
        closing = next(
            (j for j in range(i + 1, len(runs)) if len(runs[j][0]) == len(opening[0])),
            None,
        )
        if closing is None:
            i += 1
            continue
        begin, end = opening.start(), runs[closing].end()
        result[begin:end] = " " * (end - begin)
        i = closing + 1
    return "".join(result)


def slug(heading):
    """GitHub-style subset: lowercased Unicode letters/numbers/marks, - and _."""
    heading = LINK.sub(lambda m: m["label"], heading)
    heading = re.sub(r"</?[A-Za-z][^>]*>", "", heading)
    heading = html.unescape(heading).strip().lower()
    return "".join(
        "-" if char.isspace() else char
        for char in heading
        if char.isspace() or char in "-_" or unicodedata.category(char)[0] in "LMN"
    )


def anchors(text):
    """ATX and Setext headings, with duplicate suffixes (-1, -2, ...)."""
    used = set()
    previous = None
    for n, line in visible_lines(text):
        atx = ATX.match(line)
        name = None
        if atx:
            name = re.sub(r"[ \t]+#+[ \t]*$", "", atx[1])
        elif SETEXT.fullmatch(line) and previous and previous[0] == n - 1:
            name = previous[1]
        if name is not None:
            base = slug(name)
            candidate, index = base, 1
            while candidate in used:
                candidate = f"{base}-{index}"
                index += 1
            used.add(candidate)
            previous = None
        else:
            previous = (n, line) if line.strip() else None
    return used


def is_external(url):
    url = url.removeprefix("<").removesuffix(">")
    return url.startswith("//") or bool(
        SCHEME.match(url) and not PureWindowsPath(url).drive
    )


def local_destination(url, document):
    """Normalize lexically; never resolve/follow a path that escapes the root."""
    if is_external(url):
        return None
    url = url.removeprefix("<").removesuffix(">")
    path, _, fragment = url.partition("#")
    path = unquote(path.partition("?")[0], errors="strict")
    fragment = unquote(fragment, errors="strict")
    if (
        "\\" in path
        or "\x00" in path
        or PureWindowsPath(path).drive
        or path.startswith("/")
    ):
        raise ValueError("absolute or non-portable path")
    if not path:
        return document, fragment
    parts = list(document.parent.parts)
    for component in PurePosixPath(path).parts:
        if component == "..":
            if not parts:
                raise ValueError("link escapes project root")
            parts.pop()
        elif component != ".":
            parts.append(component)
    return Path(*parts), fragment


def safe_kind(root, relative):
    """Check components with lstat, refusing links, junctions and special files."""
    if relative.is_absolute() or relative.drive or ".." in relative.parts:
        raise ValueError("link escapes project root")
    target = root
    is_file = False
    for part in relative.parts:
        target /= part
        try:
            info = target.lstat()
        except FileNotFoundError as exc:
            raise ValueError("missing target") from exc
        except OSError as exc:
            raise ValueError("cannot inspect target") from exc
        reparse = getattr(info, "st_file_attributes", 0) & getattr(
            stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0
        )
        if stat.S_ISLNK(info.st_mode) or reparse:
            raise ValueError("symbolic link or reparse point not followed")
        if not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode)):
            raise ValueError("not a regular file or directory")
        is_file = stat.S_ISREG(info.st_mode)
    return is_file


def check(root=ROOT, documents=DOCS):
    errors = []
    checked = external = 0
    texts = {}
    heading_cache = {}

    def read(relative):
        if relative not in texts:
            if not safe_kind(root, relative):
                raise ValueError("Markdown document is not a file")
            try:
                flags = (
                    os.O_RDONLY
                    | getattr(os, "O_NOFOLLOW", 0)
                    | getattr(os, "O_NONBLOCK", 0)
                )
                with os.fdopen(
                    os.open(root / relative, flags | getattr(os, "O_BINARY", 0)),
                    "r",
                    encoding="utf-8",
                ) as stream:
                    if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                        raise ValueError("Markdown document is not a regular file")
                    texts[relative] = stream.read()
            except (OSError, UnicodeError) as exc:
                raise ValueError("cannot read UTF-8 document") from exc
        return texts[relative]

    for filename in documents:
        doc = Path(filename)
        try:
            source = read(doc)
        except ValueError as exc:
            errors.append(f"{doc.as_posix()}:1: {exc}")
            continue
        for n, line in visible_lines(source):
            for link in LINK.finditer(without_code_spans(line)):
                raw = link["url"]
                if is_external(raw):
                    external += 1
                    continue
                checked += 1
                try:
                    target, fragment = local_destination(raw, doc)
                    is_file = safe_kind(root, target)
                    if link["image"] and not is_file:
                        raise ValueError("image destination is not a file")
                    if (
                        fragment
                        and is_file
                        and target.suffix.lower() in (".md", ".markdown")
                    ):
                        if target not in heading_cache:
                            heading_cache[target] = anchors(read(target))
                        if fragment not in heading_cache[target]:
                            raise ValueError(f"missing Markdown heading #{fragment}")
                except (ValueError, UnicodeError) as exc:
                    errors.append(f"{doc.as_posix()}:{n}: {raw}: {exc}")
    return checked, external, errors


def main():
    checked, external, errors = check()
    for error in errors:
        print(error, file=sys.stderr)
    print(
        f"Docs: {checked} local link(s) checked, {external} external link(s) skipped, {len(errors)} error(s)"
    )
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())

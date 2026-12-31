"""Load reStructuredText docs and split them into section chunks."""
import re
from dataclasses import dataclass
from pathlib import Path

ADORN = re.compile(r"^([=\-~^\"'`#*+._:])\1{2,}\s*$")


@dataclass(frozen=True)
class Chunk:
    id: str
    doc: str
    title: str
    text: str


def _clean(text: str) -> str:
    text = re.sub(r"^\.\. (?:_[^\n]*|currentmodule|module|autofunction|autoclass|automodule|"
                  r"autoattribute|automethod|autodata|toctree|versionadded|versionchanged|"
                  r"deprecated|attribute|data|function|class|method|decorator|"
                  r"decoratormethod|testsetup|testcode|doctest|code-block|sourcecode|"
                  r"literalinclude|admonition|note|warning|image|figure|contents|"
                  r"seealso|tabs|tab)::?[^\n]*$", "", text, flags=re.M)
    text = re.sub(r":(?:class|func|meth|attr|data|mod|doc|ref|exc|http:method|envvar|"
                  r"rfc|pep|file|command|option|samp|kbd):`~?([^`<]*?)(?:\s*<[^>]*>)?`",
                  lambda m: m.group(1).lstrip("."), text)
    text = re.sub(r"(?<![\w`])`\.([A-Za-z_][\w.]*)`", r"\1", text)
    text = re.sub(r"``([^`]+)``", r"\1", text)
    text = re.sub(r"`([^`<]+?)(?:\s*<[^>]*>)?`_{1,2}", r"\1", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"(?<![\w*])\*([^*\s][^*\n]*?)\*(?![\w*])", r"\1", text)
    text = re.sub(r"^\s*:[A-Za-z-]+:.*$", "", text, flags=re.M)
    text = re.sub(r"^\.\. \|[^|]+\| replace::.*$", "", text, flags=re.M)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_sections(raw: str):
    lines = raw.splitlines()
    out, title, buf = [], "Introduction", []
    i = 0
    while i < len(lines):
        if i + 1 < len(lines) and lines[i].strip() and ADORN.match(lines[i + 1]) \
                and len(lines[i + 1].strip()) >= len(lines[i].strip()) - 1 \
                and not ADORN.match(lines[i]):
            if buf:
                out.append((title, "\n".join(buf)))
            title, buf = lines[i].strip(), []
            i += 2
            continue
        buf.append(lines[i])
        i += 1
    out.append((title, "\n".join(buf)))
    return out


def load_chunks(root: str | Path, min_words: int = 25, max_words: int = 220):
    root = Path(root)
    chunks = []
    for path in sorted(root.rglob("*.rst")):
        rel = str(path.relative_to(root))
        for n, (title, body) in enumerate(split_sections(path.read_text(encoding="utf-8"))):
            body = _clean(body)
            paras = [p for p in body.split("\n\n") if p.strip()]
            cur, cnt, part = [], 0, 0
            def flush():
                nonlocal cur, cnt, part
                text = "\n\n".join(cur).strip()
                if len(text.split()) >= min_words:
                    chunks.append(Chunk(f"{rel}#{n}.{part}", rel, title, text))
                    part += 1
                cur, cnt = [], 0
            for p in paras:
                w = len(p.split())
                if cnt + w > max_words and cur:
                    flush()
                cur.append(p)
                cnt += w
            flush()
    return chunks

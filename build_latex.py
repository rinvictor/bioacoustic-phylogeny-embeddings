"""
Build the preprint from Markdown: preprint_EN.md -> preprint_EN.tex -> preprint_EN.pdf.

  python build_latex.py preprint_EN.md          # full build (tex + pdf)
  python build_latex.py preprint_EN.md --tex    # only regenerate the .tex

Extracts the YAML header (title, author, abstract, keywords) from the Markdown,
maps Unicode symbols that pdfTeX cannot render to LaTeX-safe forms, calls
pandoc with the custom template `latex_template.tex`, then runs pdflatex twice
so figure and section references settle. Auxiliary files are cleaned at the end.

Requires: pandoc, pdflatex, and `latex_template.tex` in the working directory.
"""
import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

# Unicode -> LaTeX-safe form. Kept small on purpose.
SUB = {
    "×": r"$\times$", "≈": r"$\approx$", "→": r"$\rightarrow$",
    "≤": r"$\leq$", "≥": r"$\geq$", "−": "-", "Δ": r"$\Delta$",
    "·": r"$\cdot$", "²": r"$^2$", "₂": r"$_2$", "ᵢ": r"$_i$",
    "ⱼ": r"$_j$", "…": "...",
}


def _sub(text: str) -> str:
    for k, v in SUB.items():
        text = text.replace(k, v)
    return text


def build_pre_md(src: Path) -> Path:
    """Extract YAML header and rewrite the body into a pandoc-ready .pre.md."""
    raw = src.read_text(encoding="utf-8")
    lines = raw.split("\n")

    title = email = keywords = ""
    for ln in lines[:12]:
        if ln.startswith("# "):
            title = ln[2:].strip()
        elif re.match(r"\*\*(Corresponding author|Correo)", ln):
            email = ln.split(":", 1)[1].strip().strip("*").strip()
        elif ln.startswith("**Keywords") or ln.startswith("**Palabras clave"):
            keywords = ln.split(":", 1)[1].strip()

    m_abs = re.search(r"## (?:Abstract|Resumen)\s*\n+(.+?)\n+---", raw, re.S)
    abstract = _sub(m_abs.group(1).strip()) if m_abs else ""

    m_body = re.search(r"^## 1\. Introduc", raw, re.M)
    if m_body is None:
        raise RuntimeError("Body start (## 1. Introduc...) not found in " + str(src))
    body = raw[m_body.start():]

    # Manual section numbers -> plain headings so LaTeX numbers them
    body = re.sub(r"(?m)^(#{2,4})\s+\d+(?:\.\d+)*\.?\s+", r"\1 ", body)
    body = _sub(body)

    kw = f"\n\n**Keywords:** {_sub(keywords)}" if keywords else ""
    yaml = (
        "---\n"
        f'title: "{title}"\n'
        f'author: "Victor Rincon^[Independent Researcher; {email}]"\n'
        'date: ""\n'
        "abstract: |\n"
    )
    ab_indented = "\n".join("  " + line for line in (abstract + kw).split("\n"))

    out = src.with_suffix(".pre.md")
    out.write_text(yaml + ab_indented + "\n---\n\n" + body, encoding="utf-8")
    return out


def run(cmd: list) -> None:
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print("Command failed:", " ".join(cmd), file=sys.stderr)
        print(result.stdout[-1000:] + result.stderr[-1000:], file=sys.stderr)
        sys.exit(result.returncode)


def main(argv: list) -> None:
    ap = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    ap.add_argument("source", help="path to preprint_EN.md")
    ap.add_argument("--tex", action="store_true", help="only regenerate the .tex")
    args = ap.parse_args(argv)

    src = Path(args.source)
    if not src.exists():
        sys.exit(f"Source not found: {src}")
    template = Path("latex_template.tex")
    if not template.exists():
        sys.exit(f"Template not found: {template}")
    if not shutil.which("pandoc"):
        sys.exit("pandoc not on PATH")

    pre_md = build_pre_md(src)
    tex = src.with_suffix(".tex")
    run(["pandoc", str(pre_md), "-s", "-t", "latex",
         "--template", str(template), "-o", str(tex)])
    pre_md.unlink()
    print(f"[build] {src} -> {tex}")

    if args.tex:
        return

    if not shutil.which("pdflatex"):
        sys.exit("pdflatex not on PATH")

    for _ in range(2):
        run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", str(tex)])
    pdf = src.with_suffix(".pdf")
    print(f"[build] {src} -> {pdf}")

    # clean up LaTeX aux files
    stem = src.with_suffix("").name
    for ext in ("aux", "log", "out", "synctex.gz"):
        Path(f"{stem}.{ext}").unlink(missing_ok=True)


if __name__ == "__main__":
    main(sys.argv[1:])

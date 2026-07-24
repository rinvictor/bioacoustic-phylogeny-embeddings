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
            keywords = ln.split(":", 1)[1].strip().strip("*").strip()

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
        f'author: "Víctor Rincón Yepes^[Independent Researcher; {email}]"\n'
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


def clean_tables(tex_path: Path) -> None:
    """Rewrite pandoc's p{...}+minipage tables into plain booktabs longtables.

    Pandoc wraps every header cell in a \\begin{minipage}...\\end{minipage} and
    declares fractional-width columns whenever any cell is long. That produces
    the visible cell borders the endorser flagged. We collapse those blocks to
    simple @{}lllll...@{} columns (booktabs already present in the header/foot).
    """
    text = tex_path.read_text(encoding="utf-8")

    def _rewrite(match):
        block = match.group(0)
        n_cols = block.count(r">{\raggedright\arraybackslash}p{")
        header_cells = re.findall(
            r"\\begin\{minipage\}\[b\]\{\\linewidth\}\\raggedright\s*(.+?)\s*\\end\{minipage\}",
            block, re.S)
        header = " & ".join(c.strip() for c in header_cells) + r" \\"

        preamble = "@{}" + "l" * n_cols + "@{}"
        new_open = r"\begin{longtable}[]{" + preamble + "}"
        new_head = "\\toprule\\noalign{}\n" + header + "\n\\midrule\\noalign{}"

        # Rebuild the block with plain string operations (avoids re.sub escape headaches)
        old_open = re.search(r"\\begin\{longtable\}\[\]\{@\{\}.*?@\{\}\}", block, re.S).group(0)
        block = block.replace(old_open, new_open, 1)
        old_head = re.search(r"\\toprule\\noalign\{\}.*?\\midrule\\noalign\{\}", block, re.S).group(0)
        block = block.replace(old_head, new_head, 1)
        return block

    # Match longtable blocks that use the p{...}+minipage layout.
    # The `p{...}` contains nested braces (e.g. \real{0.1667}), so we scan for
    # the raggedright signature and take everything up to \end{longtable}.
    pattern = re.compile(
        r"\\begin\{longtable\}\[\]\{@\{\}\s*"
        r"(?:>\{\\raggedright\\arraybackslash\}p\{\(\\columnwidth[^\n]+\}\s*)+"
        r"@\{\}\}.*?\\end\{longtable\}",
        re.S)
    text = pattern.sub(_rewrite, text)

    # Group each longtable followed by a "\textbf{Table N.} caption" paragraph
    # into a single `table` environment. The tabular sits centred at the top
    # and the caption flows flush-left below it (figure-like convention: the
    # legend goes under the visual).
    table_group = re.compile(
        r"(\\begin\{longtable\}\[\]"
        r"(?:(?!\\begin\{longtable\}).)*?"              # no crossing into another table
        r"\\end\{longtable\})"
        r"\n\n(\\textbf\{Table\s+S?\d+\.\}(?:.*?))"     # caption paragraph
        r"(?=\n\n)",                                    # ends at blank line
        re.S)

    def _wrap(m):
        table = m.group(1).replace("\\begin{longtable}[]", "\\begin{tabular}") \
                          .replace("\\end{longtable}", "\\end{tabular}")
        table = re.sub(r"\\noalign\{\}", "", table)
        table = re.sub(r"\n\\endhead\b", "", table)
        table = re.sub(r"\n\\endlastfoot\b", "", table)
        table = re.sub(r"\n\\bottomrule\n", "\n", table)
        table = table.replace("\\end{tabular}", "\\bottomrule\n\\end{tabular}")
        caption = m.group(2).strip().replace("\n", " ")
        is_supp = bool(re.match(r"\\textbf\{Table\s+S\d", caption))
        size_open = "{\\small\n" if is_supp else ""
        size_close = "\n}" if is_supp else ""
        return (
            "\\begin{table}[!ht]\n"
            "\\begingroup\\centering\n"
            f"{size_open}{table}{size_close}\n"
            "\\par\\endgroup\n"
            "\\smallskip\n"
            f"{caption}\n"
            "\\end{table}"
        )

    text = table_group.sub(_wrap, text)

    # Force figures and tables to appear exactly where they are declared in
    # the source (option [H] from the `float` package). Without this LaTeX
    # treats them as floats and often pushes them to a page far from the
    # paragraph that introduces them.
    text = text.replace(r"\begin{figure}", r"\begin{figure}[H]")
    text = re.sub(r"\\begin\{figure\}\[H\]\[[^\]]*\]", r"\\begin{figure}[H]", text)
    text = re.sub(r"\\begin\{table\}\[[^\]]*\]", r"\\begin{table}[H]", text)

    # Long identifiers wrapped in \texttt{...} cannot be hyphenated and cause
    # overfull hboxes (e.g. "watkins-marine-mammal-sound-database-full-cuts").
    # Convert any \texttt{...} whose payload is longer than 20 chars into
    # \path{...} from the `url` package (loaded by hyperref), which does allow
    # line breaks after "-" and "/".
    def _long_ttt(m):
        payload = m.group(1)
        if len(payload) > 20 and ("/" in payload or "-" in payload):
            return "\\path{" + payload + "}"
        return m.group(0)
    text = re.sub(r"\\texttt\{([^{}]+)\}", _long_ttt, text)

    # Any longtable that survived without being wrapped in a `table` env is a
    # supplementary/appendix table. Shrink to \small so the wider ones (S2
    # bird orders) fit within \textwidth without overfull hboxes.
    text = re.sub(
        r"(\\begin\{longtable\}\[\]\{@\{\}[^\n]*\n(?:.*?)\\end\{longtable\})",
        r"{\\small\n\1\n}",
        text, flags=re.S,
    )

    tex_path.write_text(text, encoding="utf-8")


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
         "--shift-heading-level-by=-1",
         "--template", str(template), "-o", str(tex)])
    pre_md.unlink()
    clean_tables(tex)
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

"""A tiny document model rendered to both Markdown and an A4 PDF.

The master report is a sequence of blocks — headings, paragraphs, bullet
lists, tables and figures.  Markdown gets them verbatim; the PDF lays text out
on A4 pages with matplotlib (the same CJK-capable fonts as the figures) and
inserts every figure as its own page at the point where it is referenced, so
the PDF reads in the same order as the Markdown.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import textwrap
import unicodedata
from typing import Any, Sequence

import matplotlib.pyplot as plt


@dataclass
class Block:
    kind: str                 # h1 h2 h3 p bullets table figure pagebreak note
    text: str = ""
    items: Sequence[str] = ()
    columns: Sequence[str] = ()
    rows: Sequence[Sequence[str]] = ()
    widths: Sequence[float] = ()
    figure: Any = None
    path: Path | None = None
    caption: str = ""


@dataclass
class Document:
    blocks: list[Block] = field(default_factory=list)
    figure_count: int = 0
    table_count: int = 0

    def h1(self, text: str) -> None:
        self.blocks.append(Block("h1", text))

    def h2(self, text: str) -> None:
        self.blocks.append(Block("h2", text))

    def h3(self, text: str) -> None:
        self.blocks.append(Block("h3", text))

    def p(self, text: str) -> None:
        if text:
            self.blocks.append(Block("p", text))

    def note(self, text: str) -> None:
        if text:
            self.blocks.append(Block("note", text))

    def bullets(self, items: Sequence[str]) -> None:
        items = [item for item in items if item]
        if items:
            self.blocks.append(Block("bullets", items=list(items)))

    def table(
        self,
        columns: Sequence[str],
        rows: Sequence[Sequence[Any]],
        *,
        caption: str = "",
        widths: Sequence[float] = (),
    ) -> str:
        self.table_count += 1
        label = f"Table {self.table_count}"
        text_rows = [[_cell(value) for value in row] for row in rows]
        self.blocks.append(
            Block(
                "table",
                columns=list(columns),
                rows=text_rows,
                widths=list(widths),
                caption=f"{label}. {caption}" if caption else label,
            )
        )
        return label

    def figure(self, figure: Any, path: Path, caption: str) -> str:
        self.figure_count += 1
        label = f"Figure {self.figure_count}"
        self.blocks.append(Block("figure", figure=figure, path=path, caption=f"{label}. {caption}"))
        return label

    def pagebreak(self) -> None:
        self.blocks.append(Block("pagebreak"))

    # ------------------------------------------------------------ markdown
    def markdown(self, base: Path | None = None) -> str:
        lines: list[str] = []
        for block in self.blocks:
            if block.kind == "h1":
                lines.extend([f"# {block.text}", ""])
            elif block.kind == "h2":
                lines.extend([f"## {block.text}", ""])
            elif block.kind == "h3":
                lines.extend([f"### {block.text}", ""])
            elif block.kind == "p":
                lines.extend([block.text, ""])
            elif block.kind == "note":
                lines.extend([f"> {block.text}", ""])
            elif block.kind == "bullets":
                lines.extend([f"- {item}" for item in block.items])
                lines.append("")
            elif block.kind == "table":
                lines.append(f"**{block.caption}**")
                lines.append("")
                lines.append("| " + " | ".join(_md(c) for c in block.columns) + " |")
                lines.append("| " + " | ".join("---" for _ in block.columns) + " |")
                for row in block.rows:
                    lines.append("| " + " | ".join(_md(c) for c in row) + " |")
                lines.append("")
            elif block.kind == "figure" and block.path is not None:
                try:
                    reference = block.path.relative_to(base).as_posix() if base is not None else block.path.name
                except ValueError:
                    reference = block.path.name
                lines.extend([f"![{_md(block.caption)}]({reference})", "", f"*{block.caption}*", ""])
        return "\n".join(lines)

    # ----------------------------------------------------------------- pdf
    def render_pdf(self, pdf: Any) -> None:
        writer = _PageWriter(pdf)
        for block in self.blocks:
            if block.kind == "figure":
                writer.flush()
                if block.figure is not None:
                    width = float(block.figure.get_figwidth())
                    lines = _wrap(block.caption, width * 72.0 / (8.0 * 0.5))
                    block.figure.text(
                        0.0, -0.012, "\n".join(lines), fontsize=8, color="#333333",
                        ha="left", va="top", linespacing=1.35,
                    )
                    pdf.savefig(block.figure, bbox_inches="tight", pad_inches=0.35)
                    plt.close(block.figure)
                continue
            if block.kind == "pagebreak":
                writer.flush()
                continue
            writer.add(block)
        writer.flush()


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if value != value:  # NaN
            return "n/a"
        return f"{value:.4g}"
    return str(value)


def _md(value: str) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _display_width(text: str) -> float:
    width = 0.0
    for character in text:
        width += 1.9 if unicodedata.east_asian_width(character) in {"W", "F"} else 1.0
    return width


def _wrap(text: str, width: float) -> list[str]:
    """Wrap by display width so CJK characters count double."""

    lines: list[str] = []
    for paragraph in str(text).split("\n"):
        if not paragraph:
            lines.append("")
            continue
        if all(unicodedata.east_asian_width(ch) not in {"W", "F"} for ch in paragraph):
            lines.extend(textwrap.wrap(paragraph, width=int(width)) or [""])
            continue
        current = ""
        for token in paragraph.split(" "):
            candidate = f"{current} {token}".strip() if current else token
            if _display_width(candidate) <= width:
                current = candidate
                continue
            if current:
                lines.append(current)
            current = ""
            for character in token:
                if _display_width(current + character) > width:
                    lines.append(current)
                    current = character
                else:
                    current += character
        if current:
            lines.append(current)
    return lines


class _PageWriter:
    """Flows text blocks down A4 pages."""

    WIDTH_IN, HEIGHT_IN = 8.27, 11.69
    LEFT, RIGHT, TOP, BOTTOM = 0.08, 0.92, 0.95, 0.06

    STYLE = {
        "h1": (15.0, "bold", 1.9),
        "h2": (12.0, "bold", 1.7),
        "h3": (10.5, "bold", 1.6),
        "p": (9.0, "normal", 1.45),
        "note": (8.5, "normal", 1.45),
        "bullet": (9.0, "normal", 1.45),
        "table": (7.2, "normal", 1.35),
        "caption": (8.0, "bold", 1.5),
    }

    def __init__(self, pdf: Any) -> None:
        self.pdf = pdf
        self.figure: Any = None
        self.y = self.TOP

    def _line_height(self, size: float, spacing: float) -> float:
        return size * spacing / 72.0 / self.HEIGHT_IN

    def _chars(self, size: float, indent: float = 0.0) -> float:
        usable = (self.RIGHT - self.LEFT - indent) * self.WIDTH_IN * 72.0
        return usable / (size * 0.52)

    def _ensure(self, height: float) -> None:
        if self.figure is None:
            self.figure = plt.figure(figsize=(self.WIDTH_IN, self.HEIGHT_IN))
            self.y = self.TOP
        if self.y - height < self.BOTTOM:
            self.flush()
            self.figure = plt.figure(figsize=(self.WIDTH_IN, self.HEIGHT_IN))
            self.y = self.TOP

    def _text(self, x: float, text: str, size: float, weight: str, spacing: float, color: str = "#111111") -> None:
        height = self._line_height(size, spacing)
        self._ensure(height)
        self.figure.text(x, self.y, text, fontsize=size, weight=weight, va="top", ha="left", color=color)
        self.y -= height

    def add(self, block: Block) -> None:
        if block.kind in {"h1", "h2", "h3"}:
            size, weight, spacing = self.STYLE[block.kind]
            gap = self._line_height(size, 0.6)
            # keep a heading with at least three lines of what follows
            self._ensure(self._line_height(size, spacing) + gap + 3 * self._line_height(9.0, 1.45))
            self.y -= gap
            for line in _wrap(block.text, self._chars(size)):
                self._text(self.LEFT, line, size, weight, spacing, "#1d3557" if block.kind == "h1" else "#111111")
            return
        if block.kind in {"p", "note"}:
            size, weight, spacing = self.STYLE[block.kind]
            indent = 0.02 if block.kind == "note" else 0.0
            color = "#444444" if block.kind == "note" else "#111111"
            for line in _wrap(block.text, self._chars(size, indent)):
                self._text(self.LEFT + indent, line, size, weight, spacing, color)
            self.y -= self._line_height(size, 0.5)
            return
        if block.kind == "bullets":
            size, weight, spacing = self.STYLE["bullet"]
            for item in block.items:
                wrapped = _wrap(item, self._chars(size, 0.025))
                for index, line in enumerate(wrapped):
                    if index == 0:
                        self._ensure(self._line_height(size, spacing))
                        self.figure.text(self.LEFT + 0.005, self.y, "•", fontsize=size, va="top")
                    self._text(self.LEFT + 0.025, line, size, weight, spacing)
            self.y -= self._line_height(size, 0.5)
            return
        if block.kind == "table":
            self._table(block)

    def _table(self, block: Block) -> None:
        size, _weight, spacing = self.STYLE["table"]
        columns = list(block.columns)
        count = len(columns)
        widths = list(block.widths) if block.widths and len(block.widths) == count else [1.0] * count
        total = sum(widths)
        usable = self.RIGHT - self.LEFT
        fractions = [usable * w / total for w in widths]
        positions = [self.LEFT + sum(fractions[:i]) for i in range(count)]
        chars = [max(4.0, f * self.WIDTH_IN * 72.0 / (size * 0.55)) for f in fractions]
        line_height = self._line_height(size, spacing)
        caption_size, caption_weight, caption_spacing = self.STYLE["caption"]

        header_chars = [max(4.0, f * self.WIDTH_IN * 72.0 / (size * 0.66)) for f in fractions]

        def header() -> None:
            wrapped = [_wrap(c, header_chars[i]) for i, c in enumerate(columns)]
            height = max(len(w) for w in wrapped) * line_height
            self._ensure(height + line_height)
            top = self.y
            for i, lines in enumerate(wrapped):
                for j, line in enumerate(lines):
                    self.figure.text(positions[i], top - j * line_height, line, fontsize=size, weight="bold", va="top")
            self.y = top - height
            self.figure.add_artist(
                plt.Line2D([self.LEFT, self.RIGHT], [self.y + line_height * 0.15] * 2,
                           transform=self.figure.transFigure, color="#333333", linewidth=0.6)
            )

        caption_lines = _wrap(block.caption, self._chars(caption_size))
        self._ensure(len(caption_lines) * self._line_height(caption_size, caption_spacing) + 4 * line_height)
        for line in caption_lines:
            self._text(self.LEFT, line, caption_size, caption_weight, caption_spacing)
        header()
        for row_index, row in enumerate(block.rows):
            wrapped = [_wrap(str(row[i]) if i < len(row) else "", chars[i]) for i in range(count)]
            height = max(len(w) for w in wrapped) * line_height
            if self.y - height < self.BOTTOM:
                self.flush()
                self._ensure(height)
                header()
            top = self.y
            if row_index % 2 == 1:
                self.figure.add_artist(
                    plt.Rectangle((self.LEFT, top - height), usable, height, transform=self.figure.transFigure,
                                  facecolor="#f1f4f8", edgecolor="none", zorder=-1)
                )
            for i, lines in enumerate(wrapped):
                for j, line in enumerate(lines):
                    self.figure.text(positions[i], top - j * line_height, line, fontsize=size, va="top")
            self.y = top - height
        self.figure.add_artist(
            plt.Line2D([self.LEFT, self.RIGHT], [self.y] * 2, transform=self.figure.transFigure,
                       color="#333333", linewidth=0.6)
        )
        self.y -= self._line_height(9.0, 1.2)

    def flush(self) -> None:
        if self.figure is not None:
            self.pdf.savefig(self.figure)
            plt.close(self.figure)
            self.figure = None
            self.y = self.TOP

"""Genera tarjetas de código con resaltado de sintaxis real (vía pygments) para
mostrar en historias de Instagram. El código es un recorte fiel de los archivos
del proyecto, no un fragmento inventado para que se vea bien.
"""
from __future__ import annotations

from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pygments import lex
from pygments.lexers import PythonLexer
from pygments.token import Token

OUT_DIR = Path(__file__).resolve().parent
STORY_SIZE = (9, 16)
DPI = 120

BG_TOP = "#0A0E27"
BG_BOTTOM = "#161B3D"
CARD_BG = "#0D1117"          # fondo estilo "GitHub dark"
CARD_BORDER = "#2A2F45"
INK = "#F5F6FA"
MUTED = "#9AA3C4"
CYAN = "#22D3EE"
PURPLE = "#C678DD"
ORANGE = "#F7931A"
GREEN = "#98C379"
ROSE = "#FB7185"
LINE_NUM = "#4B5270"

plt.rcParams["font.family"] = "DejaVu Sans"

# Paleta de resaltado por tipo de token (estilo "One Dark" adaptado a la marca)
TOKEN_COLORS = {
    Token.Keyword: PURPLE,
    Token.Keyword.Constant: PURPLE,
    Token.Keyword.Namespace: PURPLE,
    Token.Name.Function: CYAN,
    Token.Name.Builtin: CYAN,
    Token.Name.Builtin.Pseudo: ORANGE,
    Token.Name.Decorator: ORANGE,
    Token.Literal.String: GREEN,
    Token.Literal.String.Doc: MUTED,
    Token.Literal.Number: ORANGE,
    Token.Comment: MUTED,
    Token.Comment.Single: MUTED,
    Token.Operator: ROSE,
    Token.Punctuation: INK,
}


def _color_for(token_type):
    while token_type is not None:
        if token_type in TOKEN_COLORS:
            return TOKEN_COLORS[token_type]
        token_type = token_type.parent
    return INK


def _two_color_cmap(c1, c2):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("bg", [c1, c2])


def _gradient_bg(ax, top=BG_TOP, bottom=BG_BOTTOM):
    grad = np.linspace(0, 1, 256).reshape(-1, 1)
    ax.imshow(grad, extent=[0, 1, 0, 1], aspect="auto",
              cmap=_two_color_cmap(top, bottom), zorder=0, origin="lower")


def _wrap(text, width):
    return "\n".join(textwrap.wrap(text, width))


def _tokenize_lines(code: str):
    """Devuelve una lista de líneas, cada una una lista de (texto, color)."""
    lines, current = [], []
    for ttype, value in lex(code, PythonLexer()):
        color = _color_for(ttype)
        parts = value.split("\n")
        for i, part in enumerate(parts):
            if part:
                current.append((part, color))
            if i < len(parts) - 1:
                lines.append(current)
                current = []
    if current:
        lines.append(current)
    return lines


def code_card(code: str, out_name: str, eyebrow: str, headline: str, caption: str,
               filename: str, accent=CYAN):
    fig = plt.figure(figsize=STORY_SIZE, dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    _gradient_bg(ax)
    fig_h_px = STORY_SIZE[1] * DPI
    renderer = fig.canvas.get_renderer()

    def text_top(x, y, s, fontsize, color=INK, bold=True, wrap_lines=None,
                  linespacing=1.3, ha="center"):
        t = ax.text(x, y, s, color=color, fontsize=fontsize,
                     fontweight="bold" if bold else "normal", ha=ha, va="top",
                     linespacing=linespacing, zorder=3)
        bbox = t.get_window_extent(renderer)
        inv = ax.transData.inverted()
        (_, y0), (_, y1) = inv.transform(bbox)
        return y0

    y = 0.90
    y = text_top(0.5, y, eyebrow, 13, accent) - 0.022
    y = text_top(0.5, y, headline, 22, INK, wrap_lines=2, linespacing=1.25) - 0.035

    # --- tarjeta de código ---
    lines = _tokenize_lines(code.rstrip("\n"))
    n_lines = len(lines)
    card_x0, card_w = 0.05, 0.90
    gutter_frac = 0.075          # espacio reservado para el número de línea
    side_pad_frac = 0.03         # margen a la derecha del código
    code_area_frac = card_w - gutter_frac - side_pad_frac
    code_area_px = code_area_frac * fig.get_figwidth() * DPI

    # Tamaño de fuente dinámico: se mide la línea más larga a un tamaño de
    # referencia y se escala para que quepa dentro de la tarjeta.
    longest = max((line_tokens for line_tokens in lines),
                   key=lambda lt: sum(len(t) for t, _ in lt))
    longest_str = "".join(t for t, _ in longest) or "x"
    ref_fs = 20
    probe = ax.text(0, 0, longest_str, fontsize=ref_fs, family="monospace", alpha=0)
    probe_w_px = probe.get_window_extent(renderer).width
    probe.remove()
    code_fontsize = min(16, max(9, ref_fs * code_area_px / probe_w_px * 0.97))

    line_h = code_fontsize / 72 * DPI * 1.55 / fig_h_px
    pad_top, pad_bottom = 0.075, 0.035
    card_h = n_lines * line_h + pad_top + pad_bottom
    card_top = y
    card_bottom = card_top - card_h

    ax.add_patch(mpatches.FancyBboxPatch(
        (card_x0, card_bottom), card_w, card_h,
        boxstyle="round,pad=0,rounding_size=0.022",
        facecolor=CARD_BG, edgecolor=CARD_BORDER, linewidth=1.3, zorder=2))

    # barra de título estilo editor (semáforo + nombre de archivo)
    dot_y = card_top - 0.028
    for i, c in enumerate(["#FF5F56", "#FFBD2E", "#27C93F"]):
        ax.add_patch(mpatches.Circle((card_x0 + 0.028 + i * 0.026, dot_y), 0.008,
                     facecolor=c, zorder=4))
    ax.text(card_x0 + card_w / 2, dot_y, filename, color=MUTED, fontsize=11.5,
             ha="center", va="center", family="monospace", zorder=4)
    ax.plot([card_x0, card_x0 + card_w], [card_top - 0.05, card_top - 0.05],
             color=CARD_BORDER, linewidth=1, zorder=3)

    # líneas de código
    code_y0 = card_top - 0.05 - 0.03
    num_x = card_x0 + 0.022
    code_x0 = card_x0 + gutter_frac
    for i, line_tokens in enumerate(lines):
        ln_y = code_y0 - i * line_h
        ax.text(num_x, ln_y, str(i + 1), color=LINE_NUM, fontsize=code_fontsize * 0.85,
                 family="monospace", ha="left", va="top", zorder=4)
        x = code_x0
        for text, color in line_tokens:
            tt = ax.text(x, ln_y, text, color=color, fontsize=code_fontsize,
                          family="monospace", ha="left", va="top", zorder=4)
            bbox = tt.get_window_extent(renderer)
            inv = ax.transData.inverted()
            (x0_, _), (x1_, _) = inv.transform(bbox)
            x = x1_ if text.strip() else x + (x1_ - x0_)

    y = card_bottom - 0.05
    y = text_top(0.5, y, _wrap(caption, 42), 14.5, MUTED, bold=False, linespacing=1.55)

    ax.text(0.5, 0.045, "CRIPTOLENS", color=MUTED, fontsize=13, fontweight="bold",
             ha="center", va="center", alpha=0.85, zorder=3)
    ax.text(0.5, 0.023, "github.com/Davidsolano12/criptolens-btc-trend", color=MUTED,
             fontsize=10, ha="center", va="center", alpha=0.65, zorder=3)

    fig.savefig(OUT_DIR / out_name, dpi=DPI)
    plt.close(fig)


LEAKAGE_CODE = '''def leakage_sanity_check(model_fn, X, y, splits) -> float:
    """Prueba de etiquetas aleatorias: con la etiqueta permutada,
    el modelo no debería poder hacerlo mejor que el azar."""
    rng = np.random.default_rng(42)
    y_shuffled = pd.Series(rng.permutation(y.values), index=y.index)
    results = evaluate_model(model_fn, X, y_shuffled, splits)
    return results["accuracy"].mean()
'''

VOTES_CODE = '''def _votes(row: pd.Series) -> int:
    """Vota entre 3 indicadores independientes entre sí."""
    v = 0
    v += 1 if row["ma_ratio_7_21"] > 0 else -1
    v += 1 if row["macd_hist"] > 0 else -1
    if row["rsi_14"] < 30:
        v += 1
    elif row["rsi_14"] > 70:
        v -= 1
    return v
'''


def main():
    code_card(
        LEAKAGE_CODE, "historia_6_codigo_fuga.png",
        eyebrow="LA PRUEBA DEL RIGOR",
        headline="¿Cómo sé que el\nmodelo no hizo trampa?",
        caption="Le doy al modelo etiquetas al azar. Si igual "
                "\"acierta\" mejor que 50%, hay fuga de datos. "
                "Aquí dio ≈50% — limpio.",
        filename="models/train.py",
        accent=ROSE,
    )
    code_card(
        VOTES_CODE, "historia_7_codigo_reglas.png",
        eyebrow="EL SISTEMA DE REGLAS",
        headline="No opina si los\nindicadores no coinciden",
        caption="Tendencia + momentum + reversión votan. Solo si "
                "≥2 de 3 concuerdan, el sistema se anima a decir algo.",
        filename="models/rules.py",
        accent=CYAN,
    )
    print(f"Guardado en {OUT_DIR}")


if __name__ == "__main__":
    main()

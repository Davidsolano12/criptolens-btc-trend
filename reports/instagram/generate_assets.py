"""Genera las piezas gráficas para Instagram (historias + carrusel de post) de CriptoLens.

Usa únicamente los números reales obtenidos en el proyecto (reports/*.csv). No se
inventan cifras: el objetivo es que la publicación se vea "épica" por el diseño y por
la honestidad del hallazgo, no por exagerar resultados que no existen.
"""
from __future__ import annotations

from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

OUT_DIR = Path(__file__).resolve().parent
STORY_SIZE = (9, 16)     # x120dpi = 1080x1920
POST_SIZE = (9, 11.25)   # x120dpi = 1080x1350
DPI = 120

BG_TOP = "#0A0E27"
BG_BOTTOM = "#161B3D"
INK = "#F5F6FA"
MUTED = "#9AA3C4"
CYAN = "#22D3EE"
PURPLE = "#8B5CF6"
ORANGE = "#F7931A"
ROSE = "#FB7185"
GREEN = "#34D399"

plt.rcParams["font.family"] = "DejaVu Sans"


def _two_color_cmap(c1, c2):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("bg", [c1, c2])


def _gradient_bg(ax, top=BG_TOP, bottom=BG_BOTTOM):
    grad = np.linspace(0, 1, 256).reshape(-1, 1)
    ax.imshow(grad, extent=[0, 1, 0, 1], aspect="auto",
              cmap=_two_color_cmap(top, bottom), zorder=0, origin="lower")


def _new_fig(size):
    fig = plt.figure(figsize=size, dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    _gradient_bg(ax)
    fig_height_px = size[1] * DPI
    return fig, ax, fig_height_px


def _wrap(text, width):
    return "\n".join(textwrap.wrap(text, width))


class Cursor:
    """Apila bloques de texto de arriba hacia abajo sin superposición."""

    def __init__(self, ax, fig_height_px, start=0.92):
        self.ax = ax
        self.fig_height_px = fig_height_px
        self.y = start

    def text(self, content, fontsize, color=INK, bold=True, linespacing=1.28,
              gap_after=0.028, wrap=None, align="center", x=None):
        text = _wrap(content, wrap) if wrap else content
        n_lines = text.count("\n") + 1
        line_h = fontsize / 72 * DPI * linespacing / self.fig_height_px
        total_h = line_h * n_lines
        if x is None:
            x = {"center": 0.5, "left": 0.08, "right": 0.92}[align]
        ha = align if align in ("left", "right") else "center"
        self.ax.text(x, self.y, text, color=color, fontsize=fontsize,
                      fontweight="bold" if bold else "normal", ha=ha, va="top",
                      linespacing=linespacing, zorder=3)
        self.y -= total_h + gap_after
        return self.y

    def badge(self, content, color, fontsize=13, gap_after=0.035):
        y = self.y - fontsize / 72 * DPI / self.fig_height_px * 0.65
        t = self.ax.text(0.5, y, content, color=color, fontsize=fontsize, fontweight="bold",
                          ha="center", va="center", zorder=3)
        bbox = t.get_window_extent(self.ax.figure.canvas.get_renderer())
        inv = self.ax.transData.inverted()
        (x0, y0), (x1, y1) = inv.transform(bbox)
        w, h = (x1 - x0) / 2, (y1 - y0) / 2
        pad = 0.016
        box = mpatches.FancyBboxPatch(
            (0.5 - w - pad, y - h - pad), (w + pad) * 2, (h + pad) * 2,
            boxstyle="round,pad=0,rounding_size=0.022",
            linewidth=1.4, edgecolor=color, facecolor=color, alpha=0.14, zorder=2)
        self.ax.add_patch(box)
        self.y = y - h - pad - gap_after
        return self.y

    def space(self, amount):
        self.y -= amount
        return self.y


def _footer(ax, y=0.045):
    ax.text(0.5, y, "CRIPTOLENS", color=MUTED, fontsize=13, fontweight="bold",
             ha="center", va="center", alpha=0.85, zorder=3)
    ax.text(0.5, y - 0.022, "Maestría en Ciencia de Datos · UNAB", color=MUTED,
             fontsize=9.5, ha="center", va="center", alpha=0.65, zorder=3)


# ---------------------------------------------------------------------------
# HISTORIAS (1080 x 1920)
# ---------------------------------------------------------------------------

def story_1_hook():
    fig, ax, h = _new_fig(STORY_SIZE)
    c = Cursor(ax, h, start=0.60)
    c.badge("PROYECTO DE CIENCIA DE DATOS", CYAN, fontsize=14, gap_after=0.05)
    c.text("¿Puede la IA\npredecir\nBitcoin?", 52, INK, linespacing=1.15, gap_after=0.045)
    c.text("Lo probé con el mismo rigor con el que se valida un modelo financiero real. "
           "Esto encontré.", 17, MUTED, bold=False, linespacing=1.5, wrap=32)
    ax.text(0.5, 0.145, "Desliza para ver el proceso completo →", color=ORANGE,
             fontsize=14, fontweight="bold", ha="center", va="center", zorder=3)
    _footer(ax)
    fig.savefig(OUT_DIR / "historia_1_hook.png", dpi=DPI)
    plt.close(fig)


def story_2_pipeline():
    fig, ax, h = _new_fig(STORY_SIZE)
    c = Cursor(ax, h, start=0.90)
    c.text("EL PROCESO", 15, CYAN, align="left", gap_after=0.018)
    c.text("Construí un pipeline real,\nno un notebook de una\nsola corrida.", 23, INK,
           align="left", linespacing=1.3, gap_after=0.05)

    items = [
        ("20", "activos analizados\n(15 cripto + 5 tradicionales)"),
        ("3", "años de historia diaria\n(≈22.000 registros)"),
        ("3", "modelos comparados\nReg. Logística · Random Forest · XGBoost"),
        ("12", "ventanas de validación walk-forward,\nsin fuga temporal"),
    ]
    y0 = c.y
    row_h = 0.125
    for i, (num, label) in enumerate(items):
        y = y0 - i * row_h
        ax.add_patch(mpatches.FancyBboxPatch((0.08, y - row_h + 0.028), 0.84, row_h - 0.02,
                     boxstyle="round,pad=0,rounding_size=0.018",
                     facecolor="white", alpha=0.045, edgecolor=PURPLE, linewidth=1.2, zorder=2))
        y_center = y - (row_h - 0.02) / 2 + 0.028
        ax.text(0.155, y_center, num, color=PURPLE, fontsize=27, fontweight="bold",
                 ha="center", va="center", zorder=3)
        ax.text(0.255, y_center, label, color=INK, fontsize=13.5, ha="left", va="center",
                 linespacing=1.35, zorder=3)
    c.y = y0 - len(items) * row_h - 0.05

    c.text("Validación temporal estricta: nada de mirar al futuro por accidente.", 13.5,
           MUTED, bold=False, wrap=40, linespacing=1.5)
    _footer(ax)
    fig.savefig(OUT_DIR / "historia_2_pipeline.png", dpi=DPI)
    plt.close(fig)


def story_3_reveal():
    fig, ax, h = _new_fig(STORY_SIZE)
    _gradient_bg(ax, "#1A0E2E", "#0A0E27")
    c = Cursor(ax, h, start=0.80)
    c.badge("EL HALLAZGO", ROSE, fontsize=13, gap_after=0.05)
    c.text("3 métodos independientes. 2 conjuntos de features distintos (incluyendo "
           "sentimiento de mercado). 2 horizontes de tiempo.", 15, MUTED, bold=False,
           wrap=34, linespacing=1.55, gap_after=0.02)
    c.text("Los 3 convergen en la misma conclusión.", 15.5, CYAN, wrap=30,
           linespacing=1.4, gap_after=0.05)
    c.text("Ningún modelo\nle ganó al azar.", 40, INK, linespacing=1.2, gap_after=0.075)
    c.text("Y eso también\nes ciencia.", 30, INK, linespacing=1.25, gap_after=0.045)
    c.text("Un resultado negativo, obtenido con rigor, vale más que un modelo inflado "
           "con fuga de datos.", 14, MUTED, bold=False, wrap=38, linespacing=1.5)
    _footer(ax)
    fig.savefig(OUT_DIR / "historia_3_revelacion.png", dpi=DPI)
    plt.close(fig)


def story_4_cluster():
    fig, ax, h = _new_fig(STORY_SIZE)
    c = Cursor(ax, h, start=0.90)
    c.text("LO QUE SÍ FUNCIONÓ", 14.5, GREEN, align="left", gap_after=0.018)
    c.text("Segmentar el mercado por\nriesgo sí dio señal real.", 21, INK, align="left",
           linespacing=1.3, gap_after=0.03)

    gx = fig.add_axes([0.08, 0.40, 0.84, 0.27])
    gx.set_xlim(0, 1); gx.set_ylim(0, 1); gx.axis("off")
    clusters = [
        (0.18, 0.55, 850, "#60A5FA", "Tradicionales", "5 activos · vol. 17%"),
        (0.60, 0.55, 3000, PURPLE, "Núcleo cripto", "14 activos · vol. 75%"),
        (0.90, 0.55, 480, ORANGE, "TRX (atípico)", ""),
    ]
    for x, y, s, col, label, sub in clusters:
        gx.scatter([x], [y], s=s, color=col, alpha=0.32, edgecolor=col, linewidth=2, zorder=2)
        gx.text(x, y + 0.30, label, color=INK, fontsize=11.5, fontweight="bold",
                 ha="center", va="center", zorder=3)
        if sub:
            gx.text(x, y - 0.32, sub, color=MUTED, fontsize=9, ha="center", va="center", zorder=3)

    c2 = Cursor(ax, h, start=0.335)
    c2.badge("SILUETA = 0.549  (umbral del proyecto: 0.45)", GREEN, fontsize=12.5, gap_after=0.035)
    c2.text("3 grupos interpretables: activos refugio, núcleo cripto de alta volatilidad, "
            "y un atípico a revisar.", 13.5, MUTED, bold=False, wrap=42, linespacing=1.5)
    _footer(ax)
    fig.savefig(OUT_DIR / "historia_4_clustering.png", dpi=DPI)
    plt.close(fig)


def story_5_cta():
    fig, ax, h = _new_fig(STORY_SIZE)
    c = Cursor(ax, h, start=0.66)
    c.text("“La ciencia de\ndatos real no es\nmagia.\nEs rigor.”", 32, INK,
           linespacing=1.3, gap_after=0.05)
    ax.plot([0.32, 0.68], [c.y + 0.018, c.y + 0.018], color=ORANGE, linewidth=2, zorder=3)
    c.space(0.035)
    c.text("Pipeline completo: ingesta de datos, features sin fuga temporal, validación "
           "walk-forward, prueba de aleatorización y clustering — documentado de "
           "principio a fin.", 14.5, MUTED, bold=False, wrap=40, linespacing=1.6, gap_after=0.07)
    c.badge("CRIPTOLENS", ORANGE, fontsize=19, gap_after=0.02)
    c.text("Maestría en Ciencia de Datos — UNAB", 13, MUTED, bold=False)
    fig.savefig(OUT_DIR / "historia_5_cta.png", dpi=DPI)
    plt.close(fig)


# ---------------------------------------------------------------------------
# POST / CARRUSEL (1080 x 1350)
# ---------------------------------------------------------------------------

def post_1_cover():
    fig, ax, h = _new_fig(POST_SIZE)
    c = Cursor(ax, h, start=0.68)
    c.badge("ESTUDIO DE CASO · ML EN MERCADOS FINANCIEROS", CYAN, fontsize=11.5, gap_after=0.05)
    c.text("¿Puede la IA\npredecir Bitcoin?", 38, INK, linespacing=1.2, gap_after=0.04)
    c.text("Construí, validé y auditoré un modelo de Machine Learning con el mismo "
           "rigor que exige la industria. Esto fue lo que encontré.", 15, MUTED,
           bold=False, wrap=42, linespacing=1.6)
    ax.text(0.5, 0.07, "1 / 4", color=MUTED, fontsize=12, ha="center", zorder=3)
    _footer(ax, y=0.03)
    fig.savefig(OUT_DIR / "post_1_portada.png", dpi=DPI)
    plt.close(fig)


def post_2_models():
    fig, ax, h = _new_fig(POST_SIZE)
    c = Cursor(ax, h, start=0.92)
    c.text("PASO 1", 13, CYAN, align="left", gap_after=0.015)
    c.text("3 modelos, validados con datos\nque nunca vieron el futuro", 20, INK,
           align="left", linespacing=1.3, gap_after=0.03)

    bx = fig.add_axes([0.10, 0.36, 0.80, 0.34])
    modelos = ["Línea base\n(azar)", "Reg.\nLogística", "XGBoost", "Random\nForest"]
    valores = [48.4, 48.4, 48.0, 46.8]
    colors = [MUTED, CYAN, PURPLE, ROSE]
    bars = bx.bar(modelos, valores, color=colors, width=0.55, zorder=3)
    bx.axhline(48.4, color=MUTED, linewidth=1, linestyle="--", alpha=0.6, zorder=2)
    bx.set_ylim(40, 55)
    bx.set_facecolor("none")
    for spine in bx.spines.values():
        spine.set_visible(False)
    bx.set_yticks([])
    for b, v in zip(bars, valores):
        bx.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", color=INK,
                 fontsize=13, fontweight="bold", ha="center")
    for label in bx.get_xticklabels():
        label.set_color(INK)
        label.set_fontweight("bold")
        label.set_fontsize(11.5)

    c2 = Cursor(ax, h, start=0.30)
    c2.text("Ninguno supera de forma confiable la línea base (predecir siempre "
            "“sube”). La diferencia es ruido, no señal.", 13.5, MUTED, bold=False,
            wrap=46, linespacing=1.55)
    ax.text(0.5, 0.055, "2 / 4", color=MUTED, fontsize=12, ha="center", zorder=3)
    fig.savefig(OUT_DIR / "post_2_modelos.png", dpi=DPI)
    plt.close(fig)


def post_3_rigor():
    fig, ax, h = _new_fig(POST_SIZE)
    c = Cursor(ax, h, start=0.92)
    c.text("PASO 2", 13, PURPLE, align="left", gap_after=0.015)
    c.text("¿Y si el problema son las\nfeatures? Lo intenté 2 veces más.", 19, INK,
           align="left", linespacing=1.3, gap_after=0.04)

    rows = [
        ("+ Sentimiento de mercado", "Fear & Greed Index, Bollinger, ATR, estocástico", "0.0 pp", ROSE),
        ("Reglas · horizonte 1 día", "Solo opina si ≥2 de 3 indicadores coinciden", "+2.4 pp", "#FBBF24"),
        ("Reglas · horizonte 5 días", "Mismo sistema, ventana semanal", "-2.2 pp", ROSE),
    ]
    y0 = c.y
    row_h = 0.135
    for i, (title, sub, val, col) in enumerate(rows):
        y = y0 - i * row_h
        ax.add_patch(mpatches.FancyBboxPatch((0.08, y - row_h + 0.028), 0.84, row_h - 0.02,
                     boxstyle="round,pad=0,rounding_size=0.016",
                     facecolor="white", alpha=0.045, edgecolor=col, linewidth=1.2, zorder=2))
        y_center = y - (row_h - 0.02) / 2 + 0.028
        ax.text(0.13, y_center + 0.017, title, color=INK, fontsize=14, fontweight="bold",
                 va="center", zorder=3)
        ax.text(0.13, y_center - 0.020, sub, color=MUTED, fontsize=10, va="center", zorder=3)
        ax.text(0.85, y_center, val, color=col, fontsize=15.5, fontweight="bold",
                 ha="right", va="center", zorder=3)
    c.y = y0 - len(rows) * row_h - 0.04

    c.text("Umbral necesario para “funcionar”: +3 puntos porcentuales sostenidos. "
           "Nunca se alcanzó.", 13, MUTED, bold=False, wrap=46, linespacing=1.5)
    ax.text(0.5, 0.055, "3 / 4", color=MUTED, fontsize=12, ha="center", zorder=3)
    fig.savefig(OUT_DIR / "post_3_rigor.png", dpi=DPI)
    plt.close(fig)


def post_4_conclusion():
    fig, ax, h = _new_fig(POST_SIZE)
    _gradient_bg(ax, "#1A0E2E", "#0A0E27")
    c = Cursor(ax, h, start=0.90)
    c.badge("CONCLUSIÓN", GREEN, fontsize=12, gap_after=0.04)
    c.text("No lancé el modelo.\nY esa fue la decisión\ncorrecta.", 25, INK,
           linespacing=1.3, gap_after=0.035)
    c.text("3 enfoques independientes convergieron: no hay señal explotable en "
           "indicadores técnicos + sentimiento para predecir Bitcoin día a día. "
           "Seguir intentando hasta que “ganara” por azar habría sido data "
           "snooping, no ciencia.", 13, MUTED, bold=False, wrap=48, linespacing=1.55,
           gap_after=0.045)
    c.text("Lo que sí se quedó:", 13.5, CYAN, gap_after=0.015)
    c.text("Segmentación de 20 activos por riesgo\n(silueta 0.549 — supera el umbral "
           "del proyecto)", 13, INK, bold=False, linespacing=1.45, gap_after=0.05)
    c.text("Saber cuándo NO desplegar un modelo es tan valioso como saber "
           "construirlo.", 14, ORANGE, wrap=38, linespacing=1.4)
    ax.text(0.5, 0.045, "4 / 4 · CriptoLens · Maestría en Ciencia de Datos, UNAB",
             color=MUTED, fontsize=10, ha="center", zorder=3)
    fig.savefig(OUT_DIR / "post_4_conclusion.png", dpi=DPI)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for fn in [story_1_hook, story_2_pipeline, story_3_reveal, story_4_cluster, story_5_cta,
               post_1_cover, post_2_models, post_3_rigor, post_4_conclusion]:
        fn()
        print(f"Generado: {fn.__name__}")
    print(f"\nTodo guardado en {OUT_DIR}")


if __name__ == "__main__":
    main()

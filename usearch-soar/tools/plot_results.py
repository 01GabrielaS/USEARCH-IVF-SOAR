"""Grafica recall@k vs consultas por segundo a partir del CSV que escribe `bench`.

Uso:
    python tools/plot_results.py results.csv            -> results.png
    python tools/plot_results.py results.csv salida.png

Cada punto es un valor del parametro de busqueda (ef en HNSW, nprobe en IVF).
Arriba y a la derecha es mejor: mas recall con mas consultas por segundo.
"""
import csv
import math
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Color y marcador fijos por estructura (no por orden de aparicion), para que
# las graficas de distintos datasets se lean igual.
STYLE = {
    "HNSW": {"color": "#2a78d6", "marker": "o"},
    "IVF": {"color": "#eb6834", "marker": "s"},
    "IVF+SOAR": {"color": "#1baf7a", "marker": "^"},
}
INK = "#0b0b0b"
MUTED = "#52514e"
SURFACE = "#fcfcfb"


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    source = sys.argv[1]
    target = sys.argv[2] if len(sys.argv) > 2 else source.rsplit(".", 1)[0] + ".png"

    with open(source, newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        print("El CSV esta vacio:", source)
        return 1

    first = rows[0]
    k = first["k"]
    figure, axis = plt.subplots(figsize=(8, 5.2), dpi=150)
    figure.patch.set_facecolor(SURFACE)
    axis.set_facecolor(SURFACE)

    # El eje X usa -log10(1 - recall): estira la zona 0.9 - 0.999, que es donde se decide la
    # comparacion. Un recall de 1.0 exacto se dibuja en el menor error medible con estas consultas.
    floor = 0.5 / (int(first["queries"]) * int(k))

    def position(recall):
        return -math.log10(max(1.0 - recall, floor))

    for method, style in STYLE.items():
        points = [row for row in rows if row["method"] == method]
        if not points:
            continue
        points.sort(key=lambda row: (float(row["recall"]), -float(row["qps"])))
        xs = [position(float(row["recall"])) for row in points]
        speeds = [float(row["qps"]) for row in points]
        axis.plot(xs, speeds, color=style["color"], marker=style["marker"], linewidth=2,
                  markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.2, label=method)
        # Etiqueta directa con el parametro (ef / nprobe) solo al inicio de cada curva.
        row = points[0]
        axis.annotate(f'{row["parameter"]}={row["value"]}', (xs[0], speeds[0]),
                      textcoords="offset points", xytext=(6, 6), fontsize=7.5, color=MUTED)

    ticks = [0.0, 0.5, 0.9, 0.99, 0.999, 0.9999]
    ticks = [tick for tick in ticks if 1.0 - tick > floor * 2]
    axis.set_xticks([position(tick) for tick in ticks] + [position(1.0)])
    axis.set_xticklabels([f"{tick:g}" for tick in ticks] + ["1.0\n(exacto)"])
    axis.set_yscale("log")
    axis.set_xlabel(f"recall@{k} (escala logaritmica del error)", color=INK)
    axis.set_ylabel("consultas por segundo (escala log)", color=INK)
    axis.set_title(
        f'recall@{k} vs velocidad: {int(first["vectors"]):,} vectores, {first["dimensions"]} dims, '
        f'{first["metric"]}, nlist={first["nlist"]}',
        fontsize=10.5, color=INK, loc="left")
    axis.grid(True, which="major", color="#e4e3df", linewidth=0.8)
    axis.grid(True, which="minor", axis="y", color="#efeeea", linewidth=0.5)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color("#c9c8c2")
    axis.tick_params(colors=MUTED, labelsize=8.5)
    axis.legend(frameon=False, fontsize=9, loc="lower left", labelcolor=INK)
    figure.tight_layout()
    figure.savefig(target, facecolor=SURFACE)
    print("Grafica guardada en", target)
    return 0


if __name__ == "__main__":
    sys.exit(main())

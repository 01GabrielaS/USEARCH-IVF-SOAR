"""
sample_queries.py - Elige N consultas aleatorias (distintas, sin repetir) de un dataset
y guarda esas consultas con sus vecinos exactos en archivos nuevos.

Uso:
    python tools/sample_queries.py query.fvecs groundtruth.ivecs carpeta_salida [--n 50] [--seed 42]

Crea en carpeta_salida:
    query_<n>.fvecs        las N consultas elegidas
    groundtruth_<n>.ivecs  sus vecinos exactos (mismas filas, mismo orden)
    indices_<n>.txt        que filas del archivo original se eligieron
"""
import argparse
import os

import numpy as np


def leer_xvecs(ruta, tipo):
    """Lee un .fvecs (tipo float32) o .ivecs (tipo int32). Cada fila: dimension + valores."""
    crudo = np.fromfile(ruta, dtype=np.int32)
    dim = crudo[0]
    filas = crudo.reshape(-1, dim + 1)
    return filas[:, 1:].copy().view(tipo)


def escribir_xvecs(ruta, matriz):
    """Escribe en formato .fvecs / .ivecs: cada fila empieza con su dimension (int32)."""
    n, dim = matriz.shape
    salida = np.empty((n, dim + 1), dtype=np.int32)
    salida[:, 0] = dim
    salida[:, 1:] = matriz.view(np.int32)
    salida.tofile(ruta)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("query")
    p.add_argument("groundtruth")
    p.add_argument("salida")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    consultas = leer_xvecs(a.query, np.float32)
    exactos = leer_xvecs(a.groundtruth, np.int32)

    # Algunos datasets (SIFT-100K) traen vecinos exactos solo para las primeras consultas.
    disponibles = min(len(consultas), len(exactos))

    rng = np.random.default_rng(a.seed)
    elegidas = np.sort(rng.choice(disponibles, size=a.n, replace=False))  # sin repetir

    os.makedirs(a.salida, exist_ok=True)
    escribir_xvecs(os.path.join(a.salida, f"query_{a.n}.fvecs"), consultas[elegidas])
    escribir_xvecs(os.path.join(a.salida, f"groundtruth_{a.n}.ivecs"), exactos[elegidas])
    np.savetxt(os.path.join(a.salida, f"indices_{a.n}.txt"), elegidas, fmt="%d")

    print(f"{a.n} consultas elegidas de {disponibles} (semilla {a.seed})")
    print(f"vecinos exactos por consulta: {exactos.shape[1]}")
    print(f"archivos guardados en {a.salida}")


if __name__ == "__main__":
    main()

"""Convierte un dataset de ann-benchmarks (.hdf5) a los archivos .fvecs/.ivecs que lee `bench`.

Uso:
    pip install h5py numpy
    python tools/hdf5_to_fvecs.py glove-100-angular.hdf5 [carpeta_salida]

Genera <nombre>_base.fvecs, <nombre>_query.fvecs y <nombre>_groundtruth.ivecs.
Los .hdf5 de ann-benchmarks traen: `train` (base), `test` (consultas) y `neighbors`
(los 100 vecinos exactos de cada consulta, con la metrica indicada en el nombre).
"""
import os
import sys

import h5py
import numpy as np


def write_vecs(path, matrix, dtype):
    """Formato TEXMEX: por cada vector, [int32 dimension][valores de 4 bytes]."""
    matrix = np.ascontiguousarray(matrix, dtype=dtype)
    rows, dimension = matrix.shape
    with open(path, "wb") as handle:
        step = 100_000
        for start in range(0, rows, step):
            block = matrix[start:start + step]
            out = np.empty((block.shape[0], dimension + 1), dtype=np.int32)
            out[:, 0] = dimension
            out[:, 1:] = block.view(np.int32)
            out.tofile(handle)
    print(f"{path}: {rows} x {dimension}")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    source = sys.argv[1]
    folder = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(source))
    name = os.path.splitext(os.path.basename(source))[0]
    os.makedirs(folder, exist_ok=True)
    with h5py.File(source, "r") as data:
        write_vecs(os.path.join(folder, name + "_base.fvecs"), data["train"][:], np.float32)
        write_vecs(os.path.join(folder, name + "_query.fvecs"), data["test"][:], np.float32)
        write_vecs(os.path.join(folder, name + "_groundtruth.ivecs"), data["neighbors"][:], np.int32)
    return 0


if __name__ == "__main__":
    sys.exit(main())

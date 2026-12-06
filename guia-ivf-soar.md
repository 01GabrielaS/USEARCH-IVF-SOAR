# IVF + SOAR sobre USearch

Proyecto final: reemplazar el HNSW de USearch por IVF-Flat con asignación SOAR.

Estado al 16-nov-2026: la estructura está implementada, probada y con benchmark funcionando. Falta correr SIFT-1M y GloVe-100 en Windows nativo (y confirmar que compila con MSVC).

## Estructura

```
D:\UNI\EDA\PROYECTO_FINAL\
├── USearch/                              <- repo oficial (v2.26.6), sin modificar
│   └── include/usearch/
│       ├── index.hpp, index_dense.hpp, index_plugins.hpp   (originales)
│       └── ivf_soar.hpp                  <- la estructura nueva: index_ivf_soar_t
└── usearch-soar/                         <- main propio
    ├── src/main.cpp        <- benchmark: HNSW (index_dense_t) vs IVF vs IVF+SOAR
    ├── src/test.cpp        <- pruebas de correctitud
    ├── src/datasets.hpp    <- lector .fvecs/.ivecs, datos sintéticos, fuerza bruta
    ├── tools/plot_results.py, tools/hdf5_to_fvecs.py
    ├── build_msvc.bat, get_sift1m.bat, CMakeLists.txt, README.md
    ├── data/sift100k/      <- muestra real de SIFT (100 000 vectores)
    ├── resultados/         <- CSV, salida y gráfica de la primera corrida
    └── respaldo/ivf_soar_borrador_original.hpp
```

## Qué reutiliza de USearch (`index_plugins.hpp`)

| Pieza | Uso |
|---|---|
| `metric_punned_t` | Todas las distancias (mismo kernel que HNSW). |
| `casts_punned_t` | Preprocesamiento de embeddings: conversión al tipo almacenado, igual que `index_dense_gt`. |
| `kmeans_clustering_t` | Entrenamiento de centroides. |
| `executor_default_t` | Paralelismo de entrenamiento y asignación. |

Del grafo HNSW no se usa nada; `index_dense_t` solo aparece como línea base en el benchmark.

## Cómo funciona

- `add()` acumula vectores; `train()` corre k-means sobre una muestra y reparte todo en las listas.
- Lista primaria: centroide más cercano. Lista SOAR: `argmin ‖r'‖² + λ·⟨r', r̂⟩²` con `r = x − c₁`.
  La búsqueda del mínimo es exacta: se podan los centroides cuya distancia ya supera la mejor pérdida.
- Dentro de cada lista las copias SOAR van agrupadas por lista primaria (`run_t`). Al buscar, si la lista
  primaria de un grupo también se recorre, el grupo se salta: ningún vector se calcula dos veces.
- `nprobe == nlist` da búsqueda exacta.

## Compilar y correr (Windows)

```bat
cd D:\UNI\EDA\PROYECTO_FINAL\usearch-soar
build_msvc.bat
build\test_ivf_soar.exe
build\bench.exe data\sift100k\base.fvecs data\sift100k\query.fvecs data\sift100k\groundtruth.ivecs --out resultados\sift100k.csv
get_sift1m.bat
build\bench.exe data\sift\sift_base.fvecs data\sift\sift_query.fvecs data\sift\sift_groundtruth.ivecs --out resultados\sift1m.csv
python tools\plot_results.py resultados\sift1m.csv
```

GloVe-100: descargar `http://ann-benchmarks.com/glove-100-angular.hdf5`, convertir con
`python tools\hdf5_to_fvecs.py glove-100-angular.hdf5 data\glove` y correr con `--metric cos`.

## Primera corrida (SIFT-100K, 1000 consultas, recall@10)

Hecha en la VM Linux de la laptop (2 hilos, g++ 11), no en Windows nativo: los QPS absolutos no son los definitivos.

| Estructura | Recall máximo | QPS con recall ≥ 0.99 | QPS con recall ≥ 0.999 | Build | Memoria |
|---|---|---|---|---|---|
| HNSW (M=16) | 0.9999 | 2394 | 1418 | 20.5 s | 80.8 MB |
| IVF (nlist=256) | 1.0000 | 1420 | 716 | 3.2 s | 50.1 MB |
| IVF+SOAR (λ=1) | 1.0000 | 1643 | 921 | 3.3 s | 99.5 MB |

A igual `nprobe`, SOAR sube el recall (0.8878 → 0.9669 con nprobe=8) calculando cerca del doble de distancias.

## Pendiente

| Fase | Estado |
|------|--------|
| IVF-Flat + SOAR en `ivf_soar.hpp` | hecho |
| Benchmark y pruebas | hecho |
| Compilar con MSVC en Windows | por confirmar |
| SIFT-1M y GloVe-100, curvas recall@10 vs QPS | por correr |
| Barrer `--nlist` (1024, 2048, 4096) y `--lambda` (0, 1, 1.5) | por correr |
| (opcional) cuantización int8 / RaBitQ, `save`/`load` | — |

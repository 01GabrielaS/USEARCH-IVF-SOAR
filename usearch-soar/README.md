# usearch-soar: benchmark de IVF + SOAR contra el HNSW de USearch

Compara tres estructuras sobre los mismos datos y con la misma métrica de USearch. Las tres se
usan con **la misma clase de USearch, `index_dense_t`**; solo cambia el motor elegido en la
configuración:

| Estructura | Configuración de `index_dense_t` | Parámetro de búsqueda |
|---|---|---|
| HNSW (línea base) | por defecto (`engine = hnsw_k`) | `ef` |
| IVF-Flat | `engine = ivf_soar_k`, `ivf.use_soar = false` | `nprobe` |
| IVF-Flat + SOAR | `engine = ivf_soar_k`, `ivf.use_soar = true` | `nprobe` |

En los tres casos el parámetro se cambia con `change_expansion_search(valor)`.

## Cómo se conecta con USearch

En USearch, `index_dense_t` (en `index_dense.hpp`) es la clase que usa un programa normal.
Hace el trabajo común (convertir tipos, manejar hilos, llaves, memoria) y le pasa la búsqueda
a un **motor**. Originalmente el único motor era el grafo HNSW (`index_gt`, en `index.hpp`).
Ahora `index_dense_t` tiene dos motores y elige uno al crearse:

```
                    index_dense_t  (index_dense.hpp)
         conversión de tipos (casts_), hilos, métrica, llaves
                              │
                  config.engine decide el motor
               ┌──────────────┴──────────────┐
           hnsw_k                         ivf_soar_k
     index_gt  (index.hpp)        index_ivf_soar_t  (ivf_soar.hpp)
     grafo HNSW                   listas invertidas + SOAR
```

Uso desde cualquier programa:

```cpp
#include <usearch/index_dense.hpp>   // ya trae el motor IVF+SOAR

index_dense_config_t config;
config.engine = index_dense_engine_t::ivf_soar_k;
config.ivf.nlist = 1024;
config.ivf.use_soar = true;

metric_punned_t metrica(dimensiones, metric_kind_t::l2sq_k, scalar_kind_t::f32_k);
index_dense_t indice = index_dense_t::make(metrica, config);
indice.reserve(n);
for (...) indice.add(llave, vector);           // igual que con HNSW
indice.train();                                // k-means + listas (en HNSW no hace nada)
indice.change_expansion_search(16);            // nprobe
indice.search_into(consulta, 10, llaves, distancias);
```

Qué se agregó en `index_dense.hpp` (cada cambio tiene el comentario `[IVF+SOAR]`):

| Dónde | Qué hace |
|---|---|
| `index_dense_engine_t` | Enum con los dos motores: `hnsw_k` (por defecto) e `ivf_soar_k`. |
| `index_dense_config_t::engine`, `::ivf` | Elegir el motor y sus parámetros (`nlist`, `nprobe`, `use_soar`, `soar_lambda`...). |
| `make()` | Si el motor es IVF, crea un `index_ivf_soar_t`. |
| `add_()` | Mismo camino que HNSW (hilo + conversión de tipos con `casts_`); al final guarda el vector en IVF. |
| `train()` | Nueva. En IVF corre k-means y arma las listas; en HNSW no hace nada. |
| `search_into()` | Nueva. Busca con el motor que tenga el índice y escribe llaves y distancias. |
| `size()`, `memory_usage()`, `change_expansion_search()`, `try_reserve()`, `clear()`, `reset()` | Responden según el motor. |
| `search()`, `save`/`load`/`view`, `copy`/`fork` | Con IVF devuelven un error claro (no implementado), en vez de fallar en silencio. |

Si no se toca `config.engine`, `index_dense_t` se comporta exactamente como el USearch original:
su suite de pruebas (`USearch/cpp/test.cpp`) pasa sin cambios.

## Archivos

```
PROYECTO_FINAL/
├── USearch/include/usearch/
│   ├── index_dense.hpp   <- MODIFICADO: elige entre el motor HNSW y el motor IVF+SOAR
│   └── ivf_soar.hpp      <- IVF + SOAR (el motor nuevo)
└── usearch-soar/
    ├── src/main.cpp        <- benchmark (recall@k, QPS, build, memoria), todo vía index_dense_t
    ├── src/test.cpp        <- pruebas de correctitud de index_ivf_soar_t
    ├── src/test_dense.cpp  <- pruebas de la conexión con index_dense_t
    ├── src/datasets.hpp    <- lector .fvecs/.ivecs, datos sintéticos, fuerza bruta
    ├── tools/plot_results.py   <- gráfica recall vs QPS desde el CSV
    ├── tools/hdf5_to_fvecs.py  <- convierte los .hdf5 de ann-benchmarks (GloVe)
    ├── build_msvc.bat      <- compila con Visual Studio sin CMake
    ├── get_sift1m.bat      <- descarga SIFT-1M
    └── data/sift100k/      <- muestra real de SIFT (100 000 vectores) para empezar
```

## Compilar (Windows)

Opción A, sin CMake: doble clic en `build_msvc.bat` (o ejecutarlo desde una terminal).
Deja `build\bench.exe`, `build\test_ivf_soar.exe` y `build\test_dense.exe`.

Opción B, con CMake:

```bat
cmake -S . -B build
cmake --build build --config Release
```

Con el generador de Visual Studio los ejecutables quedan en `build\Release\`.

En Linux / WSL: `cmake -S . -B build && cmake --build build -j`.

## Ejecutar

```bat
rem 1. Pruebas de correctitud (unos segundos)
build\test_ivf_soar.exe
build\test_dense.exe

rem 2. Muestra real SIFT-100K, ya incluida
build\bench.exe data\sift100k\base.fvecs data\sift100k\query.fvecs data\sift100k\groundtruth.ivecs --out results_sift100k.csv

rem 3. SIFT-1M (primero get_sift1m.bat)
build\bench.exe data\sift\sift_base.fvecs data\sift\sift_query.fvecs data\sift\sift_groundtruth.ivecs --out results_sift1m.csv

rem 4. GloVe-100 (angular): descargar http://ann-benchmarks.com/glove-100-angular.hdf5 y convertir
python tools\hdf5_to_fvecs.py glove-100-angular.hdf5 data\glove
build\bench.exe data\glove\glove-100-angular_base.fvecs data\glove\glove-100-angular_query.fvecs data\glove\glove-100-angular_groundtruth.ivecs --metric cos --out results_glove.csv

rem 5. Gráfica
python tools\plot_results.py results_sift1m.csv
```

Sin datasets también corre: `build\bench.exe --synthetic 100000`.

## Opciones del benchmark

| Opción | Por defecto | Qué hace |
|---|---|---|
| `--metric l2sq\|cos\|ip` | `l2sq` | Métrica. Usar `cos` con GloVe. |
| `--k` | 10 | Vecinos por consulta (recall@k). |
| `--limit N` | todo | Usar solo los primeros N vectores base (recalcula el ground truth). |
| `--nlist` | potencia de 2 cercana a √N | Particiones de IVF (1024 para 1 M). |
| `--lambda` | 1.0 | λ de SOAR. `0` = segundo centroide más cercano. |
| `--nprobe 1,2,4,...` | 1 … 256 | Valores de `nprobe` a probar. |
| `--ef 16,32,...` | 16 … 1024 | Valores de `ef` (HNSW) a probar. |
| `--repeats` | 1 | Repite cada medición y se queda con la más rápida. |
| `--only hnsw,ivf,soar` | las tres | Qué índices correr. |
| `--out` | `results.csv` | CSV de salida. |

Las búsquedas se hacen desde un solo hilo (se mide la latencia por consulta, como en ann-benchmarks).

## Cómo leer la salida

- **recall**: fracción de los k vecinos exactos que se encontraron.
- **QPS**: consultas por segundo. Depende de la máquina: comparar solo corridas hechas en la misma.
- **dist/query**: distancias calculadas por consulta; mide el trabajo sin depender del hardware.
- Tabla final "Mejor QPS alcanzando al menos cierto recall": es la comparación justa entre
  estructuras, porque `ef` y `nprobe` no son equivalentes entre sí.

## Qué reutiliza el motor IVF + SOAR de USearch

| Pieza de USearch | Uso en IVF + SOAR |
|---|---|
| `index_dense_t` | La clase que lo usa: conversión de tipos de entrada, hilos, llaves, configuración. |
| `metric_punned_t` | Todas las distancias (l2sq, cos, ip): el mismo kernel que usa HNSW. |
| `casts_punned_t` | Convierte la entrada (f64, f16, i8...) a f32. |
| `kmeans_clustering_t` | Entrena los centroides. |
| `executor_default_t` | Reparte el entrenamiento entre hilos. |

Del grafo HNSW (`index_gt`) no se usa nada para buscar: con IVF queda vacío y solo administra los hilos.

## Límites actuales

- Primero se agregan todos los vectores (`add`) y luego se entrena una vez (`train`); agregar después devuelve error.
- Los vectores se guardan en f32 (la métrica del índice debe ser `f32_k`).
- `add` y `search_into` con IVF se pueden llamar desde varios hilos, pero se atienden de a uno (hay un mutex).
- Con IVF, `search()` no sirve (su tipo de resultado es del grafo HNSW): se usa `search_into()`.
- No hay `save` / `load` / `copy` ni borrado para IVF, y no está conectado a los bindings de USearch (Python, C...).
- Con SOAR cada vector se guarda dos veces, así que el índice ocupa cerca del doble que IVF-Flat.

La versión anterior, más completa (multihilo, varios tipos de almacenamiento, agregar después de
entrenar), quedó en `respaldo/ivf_soar_v1_completo.hpp`.

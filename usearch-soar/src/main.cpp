/**
 *  main.cpp - Benchmark: HNSW de USearch vs IVF vs IVF+SOAR
 *
 *  Los tres metodos se corren con la MISMA clase de USearch, index_dense_t. Lo unico que
 *  cambia es el motor elegido en la configuracion:
 *
 *      index_dense_config_t config;                           // HNSW (por defecto)
 *      config.engine = index_dense_engine_t::ivf_soar_k;      // IVF / IVF+SOAR
 *      config.ivf.use_soar = true;                            // con SOAR
 *
 *  Que hace, en orden:
 *    1. Carga el dataset (o genera uno sintetico).
 *    2. Obtiene los vecinos exactos de cada consulta (ground truth).
 *    3. Construye cada indice y prueba varios valores de su parametro de busqueda
 *       (ef en HNSW, nprobe en IVF; los dos se cambian con change_expansion_search)
 *       y mide recall@k y consultas por segundo (QPS).
 *    4. Guarda todo en un CSV e imprime un resumen.
 *
 *  Uso:
 *    bench base.fvecs query.fvecs groundtruth.ivecs [opciones]
 *    bench --synthetic 100000 [opciones]
 *
 *  Opciones:
 *    --metric l2sq|cos|ip   metrica (l2sq por defecto; cos para GloVe)
 *    --k 10                 vecinos por consulta
 *    --limit N              usar solo los primeros N vectores base
 *    --nlist N              particiones de IVF (por defecto ~ sqrt(N))
 *    --lambda 1.0           lambda de SOAR
 *    --nprobe 1,2,4,...     valores de nprobe a probar
 *    --ef 16,32,...         valores de ef (HNSW) a probar
 *    --repeats 1            repetir cada medicion y quedarse con la mas rapida
 *    --only hnsw,ivf,soar   que indices correr
 *    --out results.csv      archivo de salida
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <usearch/index_dense.hpp> // trae tambien el motor IVF+SOAR (ivf_soar.hpp)

#include "datasets.hpp"

using namespace unum::usearch;
using namespace bench;
using std::cerr;
using std::cout;
using std::string;
using std::vector;

// ============================================================================
// Parametros del programa
// ============================================================================

struct Opciones {
    string base_path, query_path, truth_path;
    std::size_t synthetic = 0; // > 0: generar este numero de vectores sinteticos

    string metric = "l2sq";
    std::size_t k = 10;
    std::size_t limit = 0;
    std::size_t nlist = 0; // 0 = calcular a partir de N
    float soar_lambda = 1.0f;
    vector<std::size_t> nprobes = {1, 2, 4, 8, 16, 32, 64, 128, 256};
    vector<std::size_t> efs = {16, 32, 64, 128, 256, 512, 1024};
    std::size_t repeats = 1;
    string only = "hnsw,ivf,soar";
    string out = "results.csv";
};

/// Una fila de resultados: un indice con un valor de su parametro de busqueda.
struct Medicion {
    string metodo;    // "HNSW", "IVF" o "IVF+SOAR"
    string parametro; // "ef" o "nprobe"
    std::size_t valor = 0;
    double recall = 0;
    double qps = 0;
    double distancias_por_consulta = 0;
    double segundos_construccion = 0;
    double memoria_mb = 0;
};

/// "1,2,4" -> {1, 2, 4}
vector<std::size_t> leer_lista(string const& texto) {
    vector<std::size_t> valores;
    std::stringstream ss(texto);
    string parte;
    while (std::getline(ss, parte, ','))
        if (!parte.empty())
            valores.push_back(std::stoul(parte));
    return valores;
}

bool leer_opciones(int argc, char** argv, Opciones& op) {
    vector<string> archivos;
    for (int i = 1; i < argc; ++i) {
        string nombre = argv[i];
        if (nombre.rfind("--", 0) != 0) { // no empieza con "--": es un archivo
            archivos.push_back(nombre);
            continue;
        }
        if (i + 1 >= argc) {
            cerr << "Falta el valor de " << nombre << "\n";
            return false;
        }
        string valor = argv[++i];

        if (nombre == "--synthetic") op.synthetic = std::stoul(valor);
        else if (nombre == "--metric") op.metric = valor;
        else if (nombre == "--k") op.k = std::stoul(valor);
        else if (nombre == "--limit") op.limit = std::stoul(valor);
        else if (nombre == "--nlist") op.nlist = std::stoul(valor);
        else if (nombre == "--lambda") op.soar_lambda = std::stof(valor);
        else if (nombre == "--nprobe") op.nprobes = leer_lista(valor);
        else if (nombre == "--ef") op.efs = leer_lista(valor);
        else if (nombre == "--repeats") op.repeats = std::max<std::size_t>(1, std::stoul(valor));
        else if (nombre == "--only") op.only = valor;
        else if (nombre == "--out") op.out = valor;
        else {
            cerr << "Opcion desconocida: " << nombre << "\n";
            return false;
        }
    }
    if (archivos.size() > 0) op.base_path = archivos[0];
    if (archivos.size() > 1) op.query_path = archivos[1];
    if (archivos.size() > 2) op.truth_path = archivos[2];

    bool hay_datos = op.synthetic > 0 || (!op.base_path.empty() && !op.query_path.empty());
    bool metrica_valida = op.metric == "l2sq" || op.metric == "cos" || op.metric == "ip";
    if (!metrica_valida)
        cerr << "Metrica no soportada: " << op.metric << " (usa l2sq, cos o ip)\n";
    return hay_datos && metrica_valida;
}

// ============================================================================
// Medicion de recall y velocidad
// ============================================================================

/// Busca los k vecinos de la consulta numero `q`, los escribe en `llaves`
/// y devuelve cuantos encontro. En `distancias` deja cuantas distancias calculo.
using FuncionBusqueda = std::function<std::size_t(std::size_t q, default_key_t* llaves, std::size_t& distancias)>;

double segundos_desde(std::chrono::steady_clock::time_point inicio) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - inicio).count();
}

/// Corre todas las consultas con `buscar` y calcula recall@k y QPS.
Medicion medir(vectors_t const& consultas, neighbors_t const& exactos, std::size_t k, std::size_t repeticiones,
               FuncionBusqueda const& buscar) {
    std::size_t n = consultas.rows;
    vector<default_key_t> encontrados(n * k);
    vector<std::size_t> cuantos(n), distancias(n);

    // Tiempo: se repite la pasada completa y se queda con la mas rapida.
    double mejor_tiempo = 1e30;
    for (std::size_t r = 0; r < repeticiones; ++r) {
        auto inicio = std::chrono::steady_clock::now();
        for (std::size_t q = 0; q < n; ++q)
            cuantos[q] = buscar(q, &encontrados[q * k], distancias[q]);
        mejor_tiempo = std::min(mejor_tiempo, segundos_desde(inicio));
    }

    // Recall: cuantos de los k vecinos exactos aparecen entre los encontrados.
    std::size_t aciertos = 0, total_distancias = 0;
    for (std::size_t q = 0; q < n; ++q) {
        std::uint32_t const* exacto = exactos.row(q);
        for (std::size_t i = 0; i < cuantos[q]; ++i) {
            auto llave = static_cast<std::uint32_t>(encontrados[q * k + i]);
            if (std::find(exacto, exacto + k, llave) != exacto + k)
                aciertos++;
        }
        total_distancias += distancias[q];
    }

    Medicion m;
    m.recall = double(aciertos) / double(n * k);
    m.qps = double(n) / mejor_tiempo;
    m.distancias_por_consulta = double(total_distancias) / double(n);
    return m;
}

// ============================================================================
// Impresion
// ============================================================================

void imprimir_encabezado() {
    cout << std::left << std::setw(10) << "metodo" << std::setw(8) << "param" << std::right << std::setw(6)
         << "valor" << " |" << std::setw(9) << "recall" << std::setw(11) << "QPS" << std::setw(12) << "dist/query"
         << "\n"
         << string(58, '-') << "\n";
}

void imprimir_medicion(Medicion const& m) {
    cout << std::left << std::setw(10) << m.metodo << std::setw(8) << m.parametro << std::right << std::setw(6)
         << m.valor << " |" << std::fixed << std::setprecision(4) << std::setw(9) << m.recall << std::setprecision(0)
         << std::setw(11) << m.qps << std::setw(12) << m.distancias_por_consulta << "\n"
         << std::flush;
}

void guardar_csv(string const& ruta, vector<Medicion> const& mediciones, Opciones const& op, std::size_t n_vectores,
                 std::size_t dimensiones, std::size_t n_consultas, std::size_t nlist) {
    std::ofstream archivo(ruta);
    if (!archivo) {
        cerr << "No se pudo escribir " << ruta << "\n";
        return;
    }
    archivo << "method,parameter,value,k,recall,qps,distances_per_query,build_seconds,memory_mb,"
               "vectors,dimensions,queries,metric,nlist,soar_lambda\n";
    archivo << std::fixed;
    for (Medicion const& m : mediciones)
        archivo << m.metodo << ',' << m.parametro << ',' << m.valor << ',' << op.k << ',' << std::setprecision(6)
                << m.recall << ',' << std::setprecision(2) << m.qps << ',' << std::setprecision(1)
                << m.distancias_por_consulta << ',' << std::setprecision(3) << m.segundos_construccion << ','
                << std::setprecision(2) << m.memoria_mb << ',' << n_vectores << ',' << dimensiones << ','
                << n_consultas << ',' << op.metric << ',' << nlist << ',' << std::setprecision(3) << op.soar_lambda
                << '\n';
    cout << "Resultados guardados en " << ruta << "\n\n";
}

/// Para cada metodo: el mejor QPS que logra llegando al menos a cierto recall.
/// Es la comparacion justa, porque ef y nprobe no son equivalentes entre si.
void imprimir_resumen(vector<Medicion> const& mediciones) {
    vector<double> metas = {0.90, 0.95, 0.99, 0.995, 0.999};
    cout << "Mejor QPS alcanzando al menos cierto recall ('-' = no llega):\n";
    cout << std::left << std::setw(10) << "recall>=" << std::right << std::setprecision(3);
    for (double meta : metas)
        cout << std::setw(9) << meta;
    cout << "\n" << std::setprecision(0);

    for (string metodo : {"HNSW", "IVF", "IVF+SOAR"}) {
        bool aparece = false;
        for (Medicion const& m : mediciones)
            aparece = aparece || m.metodo == metodo;
        if (!aparece)
            continue;

        cout << std::left << std::setw(10) << metodo << std::right;
        for (double meta : metas) {
            double mejor_qps = 0;
            for (Medicion const& m : mediciones)
                if (m.metodo == metodo && m.recall >= meta)
                    mejor_qps = std::max(mejor_qps, m.qps);
            if (mejor_qps > 0)
                cout << std::setw(9) << mejor_qps;
            else
                cout << std::setw(9) << "-";
        }
        cout << "\n";
    }
}

// ============================================================================
// Un solo camino para los tres indices: index_dense_t de USearch
// ============================================================================

/**
 *  Construye un index_dense_t con la configuracion dada y lo mide con cada valor de su
 *  parametro de busqueda. Sirve igual para HNSW, IVF e IVF+SOAR: el motor lo decide
 *  `config.engine`, no este codigo.
 */
vector<Medicion> correr_indice(string const& nombre, index_dense_config_t const& config,
                               vector<std::size_t> const& valores, vectors_t const& base, vectors_t const& consultas,
                               neighbors_t const& exactos, metric_punned_t const& metrica, Opciones const& op) {
    bool es_hnsw = config.engine == index_dense_engine_t::hnsw_k;

    auto creado = index_dense_t::make(metrica, config);
    if (!creado) {
        cerr << "No se pudo crear " << nombre << ": " << creado.error.release() << "\n";
        return {};
    }
    index_dense_t indice = std::move(creado.index);
    indice.reserve(base.rows);

    // Construccion.
    //   HNSW arma el grafo en cada add(), asi que se reparte entre hilos.
    //   IVF solo guarda el vector en add(); el trabajo pesado (k-means) lo hace train().
    cout << "[" << nombre << "] construyendo..." << std::flush;
    auto inicio = std::chrono::steady_clock::now();
    if (es_hnsw) {
        executor_default_t executor;
        executor.dynamic(base.rows, [&](std::size_t hilo, std::size_t i) {
            indice.add(default_key_t(i), base.row(i), hilo);
            return true;
        });
    } else {
        for (std::size_t i = 0; i < base.rows; ++i)
            indice.add(default_key_t(i), base.row(i));
    }
    auto entrenado = indice.train(); // HNSW: no hace nada. IVF: k-means + listas (+ SOAR).
    double segundos = segundos_desde(inicio);
    if (!entrenado) {
        cerr << "\nFallo el entrenamiento: " << entrenado.error << "\n";
        return {};
    }
    double memoria_mb = indice.memory_usage() / (1024.0 * 1024.0);
    cout << std::fixed << std::setprecision(1) << " " << segundos << " s, " << memoria_mb << " MB\n\n";

    // Busqueda: change_expansion_search cambia ef (HNSW) o nprobe (IVF).
    imprimir_encabezado();
    vector<Medicion> resultados;
    vector<float> distancias(op.k);
    for (std::size_t valor : valores) {
        if (valor == 0 || (!es_hnsw && valor > config.ivf.nlist))
            continue;
        indice.change_expansion_search(valor);
        Medicion m = medir(consultas, exactos, op.k, op.repeats,
                           [&](std::size_t q, default_key_t* llaves, std::size_t& calculadas) {
                               auto r = indice.search_into(consultas.row(q), op.k, llaves, distancias.data());
                               calculadas = r.computed_distances;
                               return r.count;
                           });
        m.metodo = nombre, m.parametro = es_hnsw ? "ef" : "nprobe", m.valor = valor;
        m.segundos_construccion = segundos, m.memoria_mb = memoria_mb;
        imprimir_medicion(m);
        resultados.push_back(m);
    }
    cout << "\n";
    return resultados;
}

// ============================================================================
// Programa principal
// ============================================================================

int main(int argc, char** argv) {
    std::ios_base::sync_with_stdio(false);

    Opciones op;
    if (!leer_opciones(argc, argv, op)) {
        cout << "Uso:\n"
                "  bench base.fvecs query.fvecs groundtruth.ivecs [opciones]\n"
                "  bench --synthetic 100000 [opciones]\n"
                "Las opciones estan descritas al inicio de src/main.cpp\n";
        return 1;
    }

    // 1. Datos
    vectors_t base, consultas;
    neighbors_t exactos;
    bool tengo_exactos = false;
    if (op.synthetic > 0) {
        make_synthetic(op.synthetic, 1000, 64, 200, 0.7f, 42, base, consultas);
    } else {
        if (!read_xvecs(op.base_path, base, op.limit) || !read_xvecs(op.query_path, consultas))
            return 1;
        // Con --limit el ground truth del archivo ya no sirve: se recalcula.
        if (!op.truth_path.empty() && op.limit == 0)
            tengo_exactos = read_xvecs(op.truth_path, exactos);
    }
    if (base.cols != consultas.cols) {
        cerr << "Base y consultas tienen dimensiones distintas\n";
        return 1;
    }

    // La metrica de USearch: la usan los tres indices y el calculo de vecinos exactos.
    metric_kind_t tipo_metrica = metric_from_name(op.metric.c_str());
    metric_punned_t metrica(base.cols, tipo_metrica, scalar_kind_t::f32_k);

    // 2. Vecinos exactos (ground truth)
    if (tengo_exactos && exactos.rows < consultas.rows) {
        // SIFT-100K trae 10 000 consultas pero vecinos exactos solo para 1 000.
        consultas.rows = exactos.rows;
        consultas.data.resize(consultas.rows * consultas.cols);
    }
    if (!tengo_exactos) {
        cout << "Calculando vecinos exactos por fuerza bruta..." << std::flush;
        executor_default_t executor;
        exactos = exact_neighbors(base, consultas, op.k, metrica, executor);
        cout << " listo\n";
    }
    if (exactos.cols < op.k) {
        cerr << "El ground truth tiene " << exactos.cols << " vecinos por consulta; se piden " << op.k << "\n";
        return 1;
    }

    // nlist por defecto: la potencia de 2 mas cercana a sqrt(N).
    std::size_t nlist = op.nlist;
    if (nlist == 0) {
        nlist = 16;
        while (nlist * 1.41421356 < std::sqrt(double(base.rows)))
            nlist *= 2;
    }

    cout << "Vectores: " << base.rows << " x " << base.cols << " dims | consultas: " << consultas.rows
         << " | k = " << op.k << " | metrica: " << op.metric << "\n\n";

    // 3. Las tres configuraciones. Solo cambia el motor y sus parametros.
    index_dense_config_t config_hnsw; // motor por defecto: HNSW

    index_dense_config_t config_ivf;
    config_ivf.engine = index_dense_engine_t::ivf_soar_k;
    config_ivf.ivf.nlist = nlist;
    config_ivf.ivf.use_soar = false;

    index_dense_config_t config_soar = config_ivf;
    config_soar.ivf.use_soar = true;
    config_soar.ivf.soar_lambda = op.soar_lambda;

    vector<Medicion> todas;
    auto agregar = [&](vector<Medicion> const& nuevas) { todas.insert(todas.end(), nuevas.begin(), nuevas.end()); };
    if (op.only.find("hnsw") != string::npos)
        agregar(correr_indice("HNSW", config_hnsw, op.efs, base, consultas, exactos, metrica, op));
    if (op.only.find("ivf") != string::npos)
        agregar(correr_indice("IVF", config_ivf, op.nprobes, base, consultas, exactos, metrica, op));
    if (op.only.find("soar") != string::npos)
        agregar(correr_indice("IVF+SOAR", config_soar, op.nprobes, base, consultas, exactos, metrica, op));

    // 4. Guardar e imprimir resumen
    guardar_csv(op.out, todas, op, base.rows, base.cols, consultas.rows, nlist);
    imprimir_resumen(todas);
    return 0;
}

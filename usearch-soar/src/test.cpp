/**
 *  test.cpp - Pruebas de correctitud de index_ivf_soar_t (no miden velocidad).
 *
 *  Comprueba que:
 *    1. Con nprobe == nlist la busqueda da lo mismo que la fuerza bruta (l2sq, cos e ip).
 *    2. Con SOAR cada vector esta en exactamente dos listas: la del centroide mas cercano
 *       y la que minimiza la perdida SOAR (recalculada aqui en doble precision).
 *    3. Los resultados salen ordenados, sin llaves repetidas, y subir nprobe nunca empeora.
 *    4. El preprocesamiento de USearch funciona: se puede agregar y buscar con vectores double.
 */
#include <cmath>
#include <iostream>
#include <limits>
#include <set>
#include <vector>

#include <usearch/ivf_soar.hpp>

#include "datasets.hpp"

using namespace unum::usearch;
using namespace bench;
using std::cout;
using std::vector;

int fallos = 0;

void revisar(bool condicion, char const* mensaje) {
    if (!condicion) {
        cout << "  FALLO: " << mensaje << "\n";
        fallos++;
    }
}

index_ivf_soar_t construir(vectors_t const& base, metric_kind_t metrica, bool con_soar, float lambda = 1.0f) {
    ivf_soar_config_t config;
    config.nlist = 64;
    config.use_soar = con_soar;
    config.soar_lambda = lambda;
    index_ivf_soar_t indice(base.cols, metrica, config);
    for (std::size_t i = 0; i < base.rows; ++i)
        indice.add(i, base.row(i));
    auto entrenado = indice.train();
    revisar(bool(entrenado), "train() devolvio error");
    return indice;
}

// ---------------------------------------------------------------------------
void prueba_busqueda_exacta(vectors_t const& base, vectors_t const& consultas, metric_kind_t tipo, bool con_soar) {
    cout << "- nprobe == nlist vs fuerza bruta (" << metric_kind_name(tipo) << ", soar = " << con_soar << ")\n";
    std::size_t const k = 10;
    metric_punned_t metrica(base.cols, tipo, scalar_kind_t::f32_k);
    index_ivf_soar_t indice = construir(base, tipo, con_soar);

    executor_default_t executor;
    neighbors_t exactos = exact_neighbors(base, consultas, k, metrica, executor);
    std::size_t errores = 0, trabajo_incorrecto = 0;
    for (std::size_t q = 0; q < consultas.rows; ++q) {
        auto r = indice.search(consultas.row(q), k, indice.nlist());
        // Con todas las listas, cada vector debe compararse exactamente una vez (SOAR no duplica).
        trabajo_incorrecto += r.computed_distances != base.rows;
        if (r.size() != k) {
            errores++;
            continue;
        }
        // Se comparan distancias, no llaves, para no depender del orden entre empates.
        for (std::size_t i = 0; i < k; ++i) {
            auto a = reinterpret_cast<byte_t const*>(consultas.row(q));
            auto b = reinterpret_cast<byte_t const*>(base.row(exactos.row(q)[i]));
            float esperada = metrica(a, b);
            errores += std::fabs(r[i].distance - esperada) > 1e-4f * (1 + std::fabs(esperada));
        }
    }
    revisar(errores == 0, "la busqueda exhaustiva no coincide con la fuerza bruta");
    revisar(trabajo_incorrecto == 0, "con nprobe == nlist cada vector debe calcularse una sola vez");
}

// ---------------------------------------------------------------------------
void prueba_asignacion_soar(vectors_t const& base, float lambda) {
    cout << "- listas primaria y SOAR contra el calculo directo (lambda = " << lambda << ")\n";
    std::size_t const dims = base.cols;
    index_ivf_soar_t indice = construir(base, metric_kind_t::l2sq_k, true, lambda);
    std::size_t const nlist = indice.nlist(), ninguna = nlist;

    // Reconstruir desde las listas en que lista primaria y secundaria quedo cada vector.
    vector<std::size_t> primaria(base.rows, ninguna), secundaria(base.rows, ninguna);
    std::size_t repetidos = 0;
    for (std::size_t lista = 0; lista < nlist; ++lista) {
        auto const& slots = indice.list_slots(lista);
        std::size_t i = 0;
        for (auto const& tramo : indice.list_runs(lista))
            for (std::size_t j = 0; j < tramo.count; ++j, ++i) {
                std::size_t& destino = tramo.origin == lista ? primaria[slots[i]] : secundaria[slots[i]];
                repetidos += destino != ninguna;
                destino = lista;
            }
        revisar(i == slots.size(), "los tramos no cubren toda la lista");
    }
    std::size_t sin_listas = 0;
    for (std::size_t v = 0; v < base.rows; ++v)
        sin_listas += primaria[v] == ninguna || secundaria[v] == ninguna || primaria[v] == secundaria[v];
    revisar(repetidos == 0, "un vector aparece dos veces como primario o como secundario");
    revisar(sin_listas == 0, "cada vector debe tener dos listas distintas");

    // Recalcular en double el centroide mas cercano y el minimo de la perdida SOAR.
    std::size_t mala_primaria = 0, mala_secundaria = 0;
    for (std::size_t v = 0; v < base.rows; ++v) {
        float const* x = base.row(v);
        vector<double> dist(nlist);
        std::size_t cercano = 0;
        for (std::size_t c = 0; c < nlist; ++c) {
            double suma = 0;
            for (std::size_t d = 0; d < dims; ++d)
                suma += (double(x[d]) - indice.centroid(c)[d]) * (double(x[d]) - indice.centroid(c)[d]);
            dist[c] = suma;
            if (suma < dist[cercano])
                cercano = c;
        }
        // Tolerancia: el indice trabaja en float y puede desempatar distinto.
        mala_primaria += dist[primaria[v]] > dist[cercano] * (1 + 1e-4);

        std::size_t p = primaria[v];
        auto perdida = [&](std::size_t c) {
            double paralelo = 0; // <x - c, x - c1> / ||x - c1||
            for (std::size_t d = 0; d < dims; ++d)
                paralelo += (double(x[d]) - indice.centroid(c)[d]) * (double(x[d]) - indice.centroid(p)[d]);
            paralelo = dist[p] > 0 ? paralelo / std::sqrt(dist[p]) : 0;
            return dist[c] + lambda * paralelo * paralelo;
        };
        double mejor = std::numeric_limits<double>::max();
        for (std::size_t c = 0; c < nlist; ++c)
            if (c != p)
                mejor = std::min(mejor, perdida(c));
        mala_secundaria += perdida(secundaria[v]) > mejor * (1 + 1e-3);
    }
    revisar(mala_primaria == 0, "la lista primaria no es el centroide mas cercano");
    revisar(mala_secundaria == 0, "la lista secundaria no minimiza la perdida SOAR");
}

// ---------------------------------------------------------------------------
void prueba_resultados_limpios(vectors_t const& base, vectors_t const& consultas) {
    cout << "- resultados ordenados, sin duplicados y mejores con mas nprobe\n";
    std::size_t const k = 20;
    index_ivf_soar_t indice = construir(base, metric_kind_t::l2sq_k, true);

    std::size_t desordenados = 0, duplicados = 0, empeora = 0;
    for (std::size_t q = 0; q < consultas.rows; ++q) {
        float kesimo_anterior = std::numeric_limits<float>::max();
        for (std::size_t nprobe : {1, 2, 5, 17, 64}) {
            auto r = indice.search(consultas.row(q), k, nprobe);
            std::set<default_key_t> vistas;
            for (std::size_t i = 0; i < r.size(); ++i) {
                desordenados += i > 0 && r[i].distance < r[i - 1].distance;
                duplicados += !vistas.insert(r[i].key).second;
            }
            if (r.size() == k) { // revisar mas listas nunca puede empeorar al k-esimo vecino
                empeora += r[k - 1].distance > kesimo_anterior;
                kesimo_anterior = r[k - 1].distance;
            }
        }
    }
    revisar(desordenados == 0, "resultados fuera de orden");
    revisar(duplicados == 0, "llaves repetidas en un resultado (fallo la deduplicacion SOAR)");
    revisar(empeora == 0, "subir nprobe empeoro el resultado");
}

// ---------------------------------------------------------------------------
void prueba_entrada_double(vectors_t const& base, vectors_t const& consultas) {
    cout << "- preprocesamiento de USearch: vectores double\n";
    ivf_soar_config_t config;
    config.nlist = 64;
    config.use_soar = true;
    index_ivf_soar_t con_float = construir(base, metric_kind_t::l2sq_k, true);
    index_ivf_soar_t con_double(base.cols, metric_kind_t::l2sq_k, config);

    vector<double> v(base.cols);
    for (std::size_t i = 0; i < base.rows; ++i) {
        for (std::size_t d = 0; d < base.cols; ++d)
            v[d] = base.row(i)[d];
        con_double.add(i, v.data());
    }
    revisar(bool(con_double.train()), "train() con double devolvio error");

    std::size_t distintos = 0;
    for (std::size_t q = 0; q < consultas.rows; ++q) {
        for (std::size_t d = 0; d < base.cols; ++d)
            v[d] = consultas.row(q)[d];
        auto a = con_float.search(consultas.row(q), 10, 8);
        auto b = con_double.search(v.data(), 10, 8);
        for (std::size_t i = 0; i < a.size(); ++i)
            distintos += a[i].key != b[i].key;
    }
    revisar(distintos == 0, "agregar como double debe dar lo mismo que como float");
}

int main() {
    vectors_t base, consultas;
    make_synthetic(20000, 200, 32, 50, 1.0f, 7, base, consultas);

    for (metric_kind_t tipo : {metric_kind_t::l2sq_k, metric_kind_t::cos_k, metric_kind_t::ip_k})
        for (bool con_soar : {false, true})
            prueba_busqueda_exacta(base, consultas, tipo, con_soar);
    prueba_asignacion_soar(base, 1.0f);
    prueba_asignacion_soar(base, 4.0f);
    prueba_asignacion_soar(base, 0.0f);
    prueba_resultados_limpios(base, consultas);
    prueba_entrada_double(base, consultas);

    if (fallos > 0)
        cout << "\n" << fallos << " prueba(s) fallaron\n";
    else
        cout << "\nTodas las pruebas pasaron\n";
    return fallos > 0 ? 1 : 0;
}

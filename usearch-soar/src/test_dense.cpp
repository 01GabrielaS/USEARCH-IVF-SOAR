/**
 *  test_dense.cpp - Pruebas del motor IVF+SOAR conectado a index_dense_t.
 */
#include <iostream>
#include <vector>

#include <usearch/index_dense.hpp>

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

/// index_dense_t con motor IVF (con o sin SOAR), ya entrenado.
index_dense_t crear_dense_ivf(vectors_t const& base, bool con_soar) {
    index_dense_config_t config;
    config.engine = index_dense_engine_t::ivf_soar_k;
    config.ivf.nlist = 64;
    config.ivf.use_soar = con_soar;
    metric_punned_t metrica(base.cols, metric_kind_t::l2sq_k, scalar_kind_t::f32_k);

    index_dense_t indice = index_dense_t::make(metrica, config);
    indice.reserve(base.rows);
    for (std::size_t i = 0; i < base.rows; ++i)
        indice.add(1000 + i, base.row(i)); // llaves que no coinciden con la posicion, a proposito
    revisar(bool(indice.train()), "train() devolvio error");
    return indice;
}

// ---------------------------------------------------------------------------
void prueba_ivf_igual_que_directo(vectors_t const& base, vectors_t const& consultas, bool con_soar) {
    cout << "- index_dense (IVF) == index_ivf_soar_t directo (soar = " << con_soar << ")\n";
    index_dense_t dense = crear_dense_ivf(base, con_soar);

    ivf_soar_config_t config;
    config.nlist = 64;
    config.use_soar = con_soar;
    index_ivf_soar_t directo(base.cols, metric_kind_t::l2sq_k, config);
    for (std::size_t i = 0; i < base.rows; ++i)
        directo.add(1000 + i, base.row(i));
    directo.train();

    revisar(dense.size() == base.rows, "size() no coincide con los vectores agregados");
    revisar(dense.engine() == index_dense_engine_t::ivf_soar_k, "engine() deberia ser ivf_soar_k");

    std::size_t const k = 10;
    vector<default_key_t> llaves(k);
    vector<float> distancias(k);
    std::size_t distintos = 0, trabajo_distinto = 0;
    for (std::size_t nprobe : {1, 4, 16, 64}) {
        dense.change_expansion_search(nprobe);
        for (std::size_t q = 0; q < consultas.rows; ++q) {
            auto a = dense.search_into(consultas.row(q), k, llaves.data(), distancias.data());
            auto b = directo.search(consultas.row(q), k, nprobe);
            distintos += a.count != b.size();
            trabajo_distinto += a.computed_distances != b.computed_distances;
            for (std::size_t i = 0; i < a.count && i < b.size(); ++i)
                distintos += llaves[i] != b[i].key || distancias[i] != b[i].distance;
        }
    }
    revisar(distintos == 0, "los resultados por index_dense difieren de la clase directa");
    revisar(trabajo_distinto == 0, "computed_distances difiere de la clase directa");
}

// ---------------------------------------------------------------------------
void prueba_hnsw_sin_cambios(vectors_t const& base, vectors_t const& consultas) {
    cout << "- motor HNSW: search_into() == search() original\n";
    metric_punned_t metrica(base.cols, metric_kind_t::l2sq_k, scalar_kind_t::f32_k);
    index_dense_t indice = index_dense_t::make(metrica); // sin config: HNSW, como siempre
    indice.reserve(base.rows);
    for (std::size_t i = 0; i < base.rows; ++i)
        indice.add(i, base.row(i));
    revisar(bool(indice.train()), "train() en HNSW deberia no hacer nada y no fallar");
    revisar(indice.engine() == index_dense_engine_t::hnsw_k, "el motor por defecto deberia ser HNSW");

    std::size_t const k = 10;
    vector<default_key_t> llaves(k), llaves_originales(k);
    vector<float> distancias(k), distancias_originales(k);
    std::size_t distintos = 0;
    for (std::size_t q = 0; q < consultas.rows; ++q) {
        auto nuevo = indice.search_into(consultas.row(q), k, llaves.data(), distancias.data());
        auto original = indice.search(consultas.row(q), k);
        std::size_t n = original.dump_to(llaves_originales.data(), distancias_originales.data());
        distintos += nuevo.count != n;
        for (std::size_t i = 0; i < n; ++i)
            distintos += llaves[i] != llaves_originales[i];
    }
    revisar(distintos == 0, "search_into() con HNSW deberia dar lo mismo que search()");
}

// ---------------------------------------------------------------------------
void prueba_conversion_double(vectors_t const& base, vectors_t const& consultas) {
    cout << "- conversion de tipos de index_dense: agregar double == agregar float\n";
    index_dense_t con_float = crear_dense_ivf(base, true);

    index_dense_config_t config;
    config.engine = index_dense_engine_t::ivf_soar_k;
    config.ivf.nlist = 64;
    config.ivf.use_soar = true;
    metric_punned_t metrica(base.cols, metric_kind_t::l2sq_k, scalar_kind_t::f32_k);
    index_dense_t con_double = index_dense_t::make(metrica, config);
    con_double.reserve(base.rows);

    vector<double> v(base.cols);
    for (std::size_t i = 0; i < base.rows; ++i) {
        for (std::size_t d = 0; d < base.cols; ++d)
            v[d] = base.row(i)[d];
        con_double.add(1000 + i, v.data()); // index_dense lo convierte a f32 con casts_
    }
    revisar(bool(con_double.train()), "train() con double devolvio error");

    std::size_t const k = 10;
    vector<default_key_t> a(k), b(k);
    vector<float> da(k), db(k);
    std::size_t distintos = 0;
    for (std::size_t q = 0; q < consultas.rows; ++q) {
        for (std::size_t d = 0; d < base.cols; ++d)
            v[d] = consultas.row(q)[d];
        std::size_t na = con_float.search_into(consultas.row(q), k, a.data(), da.data()).count;
        std::size_t nb = con_double.search_into(v.data(), k, b.data(), db.data()).count;
        distintos += na != nb;
        for (std::size_t i = 0; i < na && i < nb; ++i)
            distintos += a[i] != b[i];
    }
    revisar(distintos == 0, "agregar como double debe dar lo mismo que como float");
}

// ---------------------------------------------------------------------------
void prueba_errores(vectors_t const& base, vectors_t const& consultas) {
    cout << "- usos incorrectos devuelven error\n";
    index_dense_config_t config;
    config.engine = index_dense_engine_t::ivf_soar_k;
    config.ivf.nlist = 64;

    // Metrica en f16: IVF solo trabaja en f32.
    auto en_f16 = index_dense_t::make(metric_punned_t(base.cols, metric_kind_t::l2sq_k, scalar_kind_t::f16_k), config);
    revisar(!en_f16, "make() con f16 deberia fallar en IVF");
    en_f16.error.release();

    metric_punned_t metrica(base.cols, metric_kind_t::l2sq_k, scalar_kind_t::f32_k);
    index_dense_t indice = index_dense_t::make(metrica, config);
    indice.reserve(base.rows);
    for (std::size_t i = 0; i < base.rows; ++i)
        indice.add(i, base.row(i));

    std::size_t const k = 10;
    vector<default_key_t> llaves(k);
    vector<float> distancias(k);

    // Buscar antes de entrenar.
    revisar(!indice.search_into(consultas.row(0), k, llaves.data(), distancias.data()),
            "search_into() antes de train() deberia fallar");

    revisar(bool(indice.train()), "train() devolvio error");

    // Agregar despues de entrenar.
    auto agregado = indice.add(999999, base.row(0));
    revisar(!agregado, "add() despues de train() deberia fallar");
    agregado.error.release();

    // search() es del grafo HNSW.
    auto viejo = indice.search(consultas.row(0), k);
    revisar(!viejo, "search() con IVF deberia pedir usar search_into()");
    viejo.error.release();
}

int main() {
    vectors_t base, consultas;
    make_synthetic(20000, 200, 32, 50, 1.0f, 7, base, consultas);

    prueba_ivf_igual_que_directo(base, consultas, false);
    prueba_ivf_igual_que_directo(base, consultas, true);
    prueba_hnsw_sin_cambios(base, consultas);
    prueba_conversion_double(base, consultas);
    prueba_errores(base, consultas);

    if (fallos > 0)
        cout << "\n" << fallos << " prueba(s) fallaron\n";
    else
        cout << "\nTodas las pruebas pasaron\n";
    return fallos > 0 ? 1 : 0;
}

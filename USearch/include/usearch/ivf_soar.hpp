/**
 *  ivf_soar.hpp - IVF-Flat con asignacion SOAR, construido sobre USearch.
 *
 *  IDEA
 *    - Entrenar: k-means agrupa los vectores en `nlist` listas (una por centroide).
 *    - Indexar:  cada vector va a la lista de su centroide mas cercano (lista primaria).
 *                Con SOAR va ademas a una segunda lista, elegida asi (Sun et al., NeurIPS 2023):
 *
 *                    c2 = argmin  ||r'||^2 + lambda * <r', r/||r||>^2
 *
 *                con r = x - c1 (residuo primario) y r' = x - c' (residuo con el candidato).
 *                El segundo termino castiga a los c' cuyo residuo es paralelo a r: asi la
 *                segunda lista cubre justo las consultas que la primera atiende mal.
 *    - Buscar:   se revisan solo las `nprobe` listas cuyos centroides estan mas cerca de la
 *                consulta, comparando contra todos sus vectores (Flat). nprobe == nlist es exacto.
 *
 *  QUE SE REUTILIZA DE USEARCH (index_plugins.hpp)
 *    - metric_punned_t      todas las distancias (l2sq, cos, ip): el mismo kernel que usa HNSW.
 *    - casts_punned_t       convierte la entrada (f64, f16, i8, ...) a f32, como index_dense.
 *    - kmeans_clustering_t  entrena los centroides.
 *    - executor_default_t   reparte el entrenamiento entre hilos.
 *
 *  COMO SE USA DESDE USEARCH
 *    Esta clase es el "motor" IVF+SOAR. Normalmente no se usa directo: index_dense_t la crea
 *    cuando config.engine == index_dense_engine_t::ivf_soar_k (ver index_dense.hpp), igual
 *    que crea el grafo index_gt cuando el motor es HNSW.
 *
 *  LIMITES (para que el codigo sea corto)
 *    - Primero se agregan todos los vectores (`add`) y luego se entrena una vez (`train`).
 *    - Los vectores se guardan en f32.
 *    - `search` no se puede llamar desde varios hilos a la vez.
 *
 *  USO DIRECTO
 *      ivf_soar_config_t config;
 *      config.nlist = 1024;
 *      config.use_soar = true;
 *      index_ivf_soar_t index(dimensiones, metric_kind_t::l2sq_k, config);
 *      for (...) index.add(llave, vector);
 *      index.train();
 *      auto resultado = index.search(consulta, 10);   // usa config.nprobe
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <usearch/index_plugins.hpp>

#if defined(_MSC_VER)
#include <xmmintrin.h> // _mm_prefetch
#endif

namespace unum {
namespace usearch {

struct ivf_soar_config_t {
    std::size_t nlist = 1024;       // numero de listas (centroides)
    std::size_t nprobe = 16;        // listas revisadas por consulta
    std::size_t kmeans_iters = 20;  // iteraciones maximas de k-means
    std::size_t train_sample = 0;   // vectores para k-means; 0 = 128 por lista
    bool use_soar = false;          // guardar cada vector tambien en una segunda lista
    float soar_lambda = 1.0f;       // peso de la penalizacion SOAR; 0 = segundo centroide mas cercano
    std::uint64_t seed = 42;
};

class index_ivf_soar_t {
  public:
    using key_t = default_key_t;

    struct match_t {
        key_t key;
        float distance;
    };

    struct search_result_t {
        std::vector<match_t> matches;       // ordenados de menor a mayor distancia
        std::size_t computed_distances = 0; // trabajo hecho (sin contar los centroides)

        std::size_t size() const { return matches.size(); }
        match_t const& operator[](std::size_t i) const { return matches[i]; }
        std::size_t dump_to(key_t* keys) const {
            for (std::size_t i = 0; i < matches.size(); ++i)
                keys[i] = matches[i].key;
            return matches.size();
        }
    };

    struct train_result_t {
        std::string error; // vacio = todo bien
        std::size_t kmeans_iterations = 0;
        explicit operator bool() const { return error.empty(); }
    };

    /// Tramo de una lista: `count` vectores seguidos cuya lista primaria es `origin`.
    /// Si `origin` es la propia lista son copias primarias; si no, son copias SOAR.
    struct run_t {
        std::uint32_t origin;
        std::uint32_t count;
    };

    index_ivf_soar_t(std::size_t dimensions, metric_kind_t metric_kind, ivf_soar_config_t config = {})
        : config_(config), dims_(dimensions), metric_kind_(metric_kind),
          metric_(dimensions, metric_kind, scalar_kind_t::f32_k),
          l2_(dimensions, metric_kind_t::l2sq_k, scalar_kind_t::f32_k),
          to_f32_(casts_punned_t::make<f32_t>()) {}

    std::size_t size() const { return keys_.size(); }
    std::size_t dimensions() const { return dims_; }
    std::size_t nlist() const { return config_.nlist; }
    bool trained() const { return !lists_.empty(); }
    void change_nprobe(std::size_t nprobe) { config_.nprobe = nprobe; }

    // Acceso de solo lectura, para pruebas y graficas.
    float const* centroid(std::size_t list) const { return &centroids_[list * dims_]; }
    std::vector<std::uint32_t> const& list_slots(std::size_t list) const { return lists_[list].slots; }
    std::vector<run_t> const& list_runs(std::size_t list) const { return lists_[list].runs; }

    std::size_t memory_usage() const {
        std::size_t bytes = (centroids_.size() + staged_.size()) * sizeof(float) + keys_.size() * sizeof(key_t);
        for (list_t const& list : lists_)
            bytes += list.vectors.size() * sizeof(float) + list.slots.size() * 4 + list.runs.size() * sizeof(run_t);
        return bytes;
    }

    void reserve(std::size_t n) {
        keys_.reserve(n);
        staged_.reserve(n * dims_);
    }

    // ------------------------------------------------------------------------
    // 1. Agregar (antes de entrenar)
    // ------------------------------------------------------------------------

    /// Guarda el vector para el entrenamiento. Acepta cualquier tipo que USearch sepa convertir.
    template <typename scalar_at> void add(key_t key, scalar_at const* vector) {
        std::size_t offset = staged_.size();
        staged_.resize(offset + dims_);
        to_f32(vector, &staged_[offset]);
        keys_.push_back(key);
    }

    // ------------------------------------------------------------------------
    // 2. Entrenar: k-means + asignar cada vector a su(s) lista(s)
    // ------------------------------------------------------------------------

    template <typename executor_at = executor_default_t>
    train_result_t train(executor_at&& executor = executor_at{}) {
        train_result_t result;
        std::size_t const n = keys_.size(), nlist = config_.nlist;
        if (!lists_.empty()) {
            result.error = "El indice ya esta entrenado";
            return result;
        }
        if (nlist < 2 || n <= nlist) {
            result.error = "Se necesitan al menos 2 listas y mas vectores que listas";
            return result;
        }

        // (a) Muestra aleatoria para k-means. Con coseno se normaliza, para que
        //     "centroide mas cercano" en L2 sea lo mismo que "mayor coseno".
        if (metric_kind_ == metric_kind_t::cos_k)
            for (std::size_t i = 0; i < n; ++i)
                normalize(&staged_[i * dims_]);

        std::size_t sample = config_.train_sample ? config_.train_sample : nlist * 128;
        sample = std::min(sample, n);
        std::vector<std::uint32_t> order(n);
        for (std::size_t i = 0; i < n; ++i)
            order[i] = static_cast<std::uint32_t>(i);
        std::mt19937_64 rng(config_.seed);
        std::shuffle(order.begin(), order.end(), rng);

        std::vector<float> sample_vectors(sample * dims_);
        for (std::size_t i = 0; i < sample; ++i)
            std::memcpy(&sample_vectors[i * dims_], &staged_[order[i] * dims_], dims_ * sizeof(float));

        // (b) k-means de USearch.
        kmeans_clustering_t kmeans(config_.seed);
        kmeans.metric_kind = metric_kind_ == metric_kind_t::cos_k ? metric_kind_t::cos_k : metric_kind_t::l2sq_k;
        kmeans.quantization_kind = scalar_kind_t::f32_k;
        kmeans.max_iterations = config_.kmeans_iters;
        kmeans.max_seconds = 0;       // sin limite de tiempo
        kmeans.inertia_threshold = 0; // que mande kmeans_iters
        kmeans.min_shifts = 0.001;    // o parar si casi ningun punto cambia de grupo

        centroids_.assign(nlist * dims_, 0.f);
        std::vector<std::size_t> sample_cluster(sample);
        std::vector<float> sample_distance(sample);
        auto km = kmeans(matrix_slice_gt<f32_t const>(sample_vectors.data(), dims_, sample),
                         matrix_slice_gt<f32_t>(centroids_.data(), dims_, nlist),
                         span_gt<std::size_t>(sample_cluster.data(), sample),
                         span_gt<float>(sample_distance.data(), sample), executor);
        if (!km) {
            result.error = km.error.release();
            return result;
        }
        result.kmeans_iterations = km.iterations;

        // (c) Lista primaria y secundaria de cada vector, en paralelo.
        std::vector<std::uint32_t> primary(n), secondary(n);
        std::vector<std::vector<float>> scratch(executor.size(), std::vector<float>(nlist + dims_));
        executor.dynamic(n, [&](std::size_t thread, std::size_t i) {
            assign(&staged_[i * dims_], scratch[thread], primary[i], secondary[i]);
            return true;
        });

        // (d) Llenar las listas. Primero todas las copias primarias; despues las copias SOAR
        //     ordenadas por (lista secundaria, lista primaria), para que en cada lista queden
        //     agrupadas por origen y la busqueda pueda saltarse un grupo entero.
        lists_.assign(nlist, list_t{});
        for (std::size_t i = 0; i < n; ++i)
            append(primary[i], primary[i], static_cast<std::uint32_t>(i));
        if (config_.use_soar) {
            std::sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
                return std::make_pair(secondary[a], primary[a]) < std::make_pair(secondary[b], primary[b]);
            });
            for (std::uint32_t i : order)
                append(secondary[i], primary[i], i);
        }
        std::vector<float>().swap(staged_); // los vectores ya viven en las listas
        return result;
    }

    // ------------------------------------------------------------------------
    // 3. Buscar
    // ------------------------------------------------------------------------

    /// Los `k` vecinos de `query` revisando `nprobe` listas (0 = config.nprobe).
    template <typename scalar_at>
    search_result_t search(scalar_at const* query, std::size_t k, std::size_t nprobe = 0) const {
        search_result_t result;
        std::size_t const nlist = config_.nlist;
        if (lists_.empty() || k == 0)
            return result;
        nprobe = std::min(nprobe ? nprobe : config_.nprobe, nlist);

        query_.resize(dims_);
        to_f32(query, query_.data());
        byte_t const* q = as_bytes(query_.data());

        // (a) Los nprobe centroides mas cercanos a la consulta.
        auto& closest = closest_;
        closest.resize(nlist);
        for (std::uint32_t c = 0; c < nlist; ++c)
            closest[c] = {metric_(q, as_bytes(centroid(c))), c};
        std::partial_sort(closest.begin(), closest.begin() + nprobe, closest.end());

        // (b) Marcar las listas que se van a revisar. Una copia SOAR cuya lista primaria
        //     tambien se revisa se salta: ese vector ya se compara en su lista primaria.
        probed_.assign(nlist, 0);
        for (std::size_t p = 0; p < nprobe; ++p)
            probed_[closest[p].second] = 1;

        // (c) Comparar contra todos los vectores de esas listas, guardando los k mejores
        //     en un max-heap (en la cima esta el peor de los k).
        std::vector<std::pair<float, std::uint32_t>> heap;
        for (std::size_t p = 0; p < nprobe; ++p) {
            std::uint32_t const list_id = closest[p].second;
            list_t const& list = lists_[list_id];
            std::size_t i = 0;
            for (run_t const& run : list.runs) {
                bool duplicated = run.origin != list_id && probed_[run.origin];
                if (duplicated) {
                    i += run.count;
                    continue;
                }
                for (std::size_t end = i + run.count; i < end; ++i) {
                    prefetch(list, i + 4); // pedir a cache un vector que viene despues
                    float d = metric_(q, as_bytes(&list.vectors[i * dims_]));
                    if (heap.size() < k) {
                        heap.emplace_back(d, list.slots[i]);
                        std::push_heap(heap.begin(), heap.end());
                    } else if (d < heap.front().first) {
                        std::pop_heap(heap.begin(), heap.end());
                        heap.back() = {d, list.slots[i]};
                        std::push_heap(heap.begin(), heap.end());
                    }
                }
                result.computed_distances += run.count;
            }
        }

        // (d) Ordenar de menor a mayor distancia.
        std::sort_heap(heap.begin(), heap.end());
        for (auto const& entry : heap)
            result.matches.push_back({keys_[entry.second], entry.first});
        return result;
    }

  private:
    struct list_t {
        std::vector<float> vectors;        // vectores seguidos: size() * dims floats
        std::vector<std::uint32_t> slots;  // posicion de insercion de cada vector (para su llave)
        std::vector<run_t> runs;           // tramos por lista primaria
    };

    ivf_soar_config_t config_;
    std::size_t dims_;
    metric_kind_t metric_kind_;
    metric_punned_t metric_; // metrica del indice
    metric_punned_t l2_;     // L2 al cuadrado, para asignar a listas
    casts_punned_t to_f32_;  // conversiones de USearch hacia f32

    std::vector<float> centroids_; // nlist * dims
    std::vector<list_t> lists_;
    std::vector<key_t> keys_;      // llave de cada posicion de insercion
    std::vector<float> staged_;    // vectores agregados antes de entrenar

    // Memoria de trabajo de search(), reutilizada entre consultas (por eso search no es multihilo).
    mutable std::vector<float> query_;
    mutable std::vector<std::pair<float, std::uint32_t>> closest_;
    mutable std::vector<std::uint8_t> probed_;

    static byte_t const* as_bytes(float const* p) { return reinterpret_cast<byte_t const*>(p); }

    /// Preprocesamiento de USearch: cualquier tipo de entrada -> f32.
    template <typename scalar_at> void to_f32(scalar_at const* input, float* output) const {
        cast_punned_t cast = to_f32_.from[scalar_kind<scalar_at>()];
        if (!cast || !cast(reinterpret_cast<byte_t const*>(input), dims_, reinterpret_cast<byte_t*>(output)))
            std::memcpy(output, input, dims_ * sizeof(float)); // ya era f32
    }

    void normalize(float* v) const {
        double norm = 0;
        for (std::size_t d = 0; d < dims_; ++d)
            norm += double(v[d]) * v[d];
        if (norm > 0)
            for (std::size_t d = 0; d < dims_; ++d)
                v[d] = float(v[d] / std::sqrt(norm));
    }

    float dot(float const* a, float const* b) const {
        float sum = 0;
        for (std::size_t d = 0; d < dims_; ++d)
            sum += a[d] * b[d];
        return sum;
    }

    /**
     *  Elige la lista primaria (centroide mas cercano) y la secundaria (minimo de la perdida SOAR).
     *  `scratch` guarda nlist distancias + el residuo r.
     *
     *  Truco para que sea rapido: la perdida SOAR nunca es menor que ||r'||^2 (la distancia
     *  al centroide), asi que un centroide cuya distancia ya supera la mejor perdida encontrada
     *  no puede ganar y se salta sin calcular nada. El resultado sigue siendo el minimo exacto.
     */
    void assign(float const* x, std::vector<float>& scratch, std::uint32_t& primary,
                std::uint32_t& secondary) const {
        std::size_t const nlist = config_.nlist;
        float* dist = scratch.data();
        float* r = scratch.data() + nlist;

        // Distancia a cada centroide, y los dos mas cercanos.
        for (std::uint32_t c = 0; c < nlist; ++c)
            dist[c] = l2_(as_bytes(x), as_bytes(centroid(c)));
        std::uint32_t first = 0;
        for (std::uint32_t c = 0; c < nlist; ++c)
            if (dist[c] < dist[first])
                first = c;
        std::uint32_t second = first == 0 ? 1 : 0;
        for (std::uint32_t c = 0; c < nlist; ++c)
            if (c != first && dist[c] < dist[second])
                second = c;
        primary = first;
        secondary = second; // sin SOAR o con lambda = 0, la segunda lista es la segunda mas cercana
        if (!config_.use_soar || config_.soar_lambda <= 0 || dist[first] <= 0)
            return;

        // Residuo primario r = x - c1.
        float const* c1 = centroid(first);
        for (std::size_t d = 0; d < dims_; ++d)
            r[d] = x[d] - c1[d];
        float const r_norm2 = dist[first]; // ||r||^2
        float const x_dot_r = dot(x, r);

        // perdida(c') = ||x - c'||^2 + lambda * <x - c', r>^2 / ||r||^2
        auto loss = [&](std::uint32_t c) {
            float parallel = x_dot_r - dot(centroid(c), r); // <x - c', r>
            return dist[c] + config_.soar_lambda * parallel * parallel / r_norm2;
        };
        float best = loss(second);
        for (std::uint32_t c = 0; c < nlist; ++c) {
            if (c == first || dist[c] >= best) // poda: no puede mejorar
                continue;
            float l = loss(c);
            if (l < best)
                best = l, secondary = c;
        }
    }

    /// Agrega el vector `slot` al final de `list_id`; `origin` es su lista primaria.
    void append(std::uint32_t list_id, std::uint32_t origin, std::uint32_t slot) {
        list_t& list = lists_[list_id];
        float const* v = &staged_[std::size_t(slot) * dims_];
        list.vectors.insert(list.vectors.end(), v, v + dims_);
        list.slots.push_back(slot);
        if (!list.runs.empty() && list.runs.back().origin == origin)
            list.runs.back().count++;
        else
            list.runs.push_back({origin, 1});
    }

    /// Pide al procesador que traiga a cache el vector `i` de la lista (si existe).
    void prefetch(list_t const& list, std::size_t i) const {
        if (i >= list.slots.size())
            return;
        char const* p = reinterpret_cast<char const*>(&list.vectors[i * dims_]);
        for (std::size_t b = 0; b < dims_ * sizeof(float); b += 64) {
#if defined(_MSC_VER)
            _mm_prefetch(p + b, _MM_HINT_T0);
#else
            __builtin_prefetch(p + b);
#endif
        }
    }
};

} // namespace usearch
} // namespace unum

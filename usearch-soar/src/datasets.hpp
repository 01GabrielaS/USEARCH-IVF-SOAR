/**
 *  @file   datasets.hpp
 *  @brief  Carga de datasets .fvecs/.ivecs, datos sinteticos y ground truth por fuerza bruta
 *          para el benchmark HNSW vs IVF vs IVF+SOAR.
 */
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <usearch/index_plugins.hpp>

namespace bench {

using namespace unum::usearch;

/// Matriz densa por filas (una fila = un vector).
template <typename scalar_at> struct matrix_gt {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::vector<scalar_at> data;

    scalar_at const* row(std::size_t i) const noexcept { return data.data() + i * cols; }
    scalar_at* row(std::size_t i) noexcept { return data.data() + i * cols; }
};

using vectors_t = matrix_gt<float>;
using neighbors_t = matrix_gt<std::uint32_t>;

/**
 *  @brief  Lee un archivo .fvecs (float32) o .ivecs (int32) del formato TEXMEX:
 *          cada vector es [int32 dimension][dimension valores de 4 bytes].
 *  @param  limit  Maximo de vectores a leer; 0 = todos.
 */
template <typename scalar_at>
bool read_xvecs(std::string const& path, matrix_gt<scalar_at>& matrix, std::size_t limit = 0) {
    static_assert(sizeof(scalar_at) == 4, "fvecs/ivecs guardan valores de 4 bytes");
    std::FILE* file = std::fopen(path.c_str(), "rb");
    if (!file) {
        std::cerr << "No se pudo abrir " << path << "\n";
        return false;
    }
    matrix.rows = matrix.cols = 0;
    matrix.data.clear();
    std::int32_t dimension = 0;
    while ((!limit || matrix.rows < limit) && std::fread(&dimension, sizeof(dimension), 1, file) == 1) {
        if (dimension <= 0 || (matrix.cols && static_cast<std::size_t>(dimension) != matrix.cols)) {
            std::cerr << "Formato invalido en " << path << " (dimension " << dimension << ")\n";
            std::fclose(file);
            return false;
        }
        matrix.cols = static_cast<std::size_t>(dimension);
        std::size_t const offset = matrix.data.size();
        matrix.data.resize(offset + matrix.cols);
        if (std::fread(matrix.data.data() + offset, 4, matrix.cols, file) != matrix.cols) {
            std::cerr << "Archivo truncado: " << path << "\n";
            std::fclose(file);
            return false;
        }
        matrix.rows++;
    }
    std::fclose(file);
    return matrix.rows != 0;
}

/**
 *  @brief  Datos sinteticos: mezcla de gaussianas (datos agrupados, como los embeddings reales).
 *          Base y consultas salen de la misma distribucion.
 */
inline void make_synthetic(std::size_t count, std::size_t queries_count, std::size_t dimensions, std::size_t clusters,
                           float spread, std::uint64_t seed, vectors_t& base, vectors_t& queries) {
    std::mt19937_64 random_engine(seed);
    std::normal_distribution<float> normal(0.f, 1.f);
    std::vector<float> centers(clusters * dimensions);
    for (float& value : centers)
        value = normal(random_engine);

    auto fill = [&](vectors_t& matrix, std::size_t rows) {
        matrix.rows = rows, matrix.cols = dimensions;
        matrix.data.resize(rows * dimensions);
        for (std::size_t i = 0; i != rows; ++i) {
            float const* center = centers.data() + (random_engine() % clusters) * dimensions;
            float* row = matrix.row(i);
            for (std::size_t d = 0; d != dimensions; ++d)
                row[d] = center[d] + spread * normal(random_engine);
        }
    };
    fill(base, count);
    fill(queries, queries_count);
}

/**
 *  @brief  Vecinos exactos por fuerza bruta con la misma metrica de USearch.
 *          Solo se usa cuando el dataset no trae su propio ground truth.
 */
template <typename executor_at>
neighbors_t exact_neighbors(vectors_t const& base, vectors_t const& queries, std::size_t wanted,
                            metric_punned_t const& metric, executor_at& executor) {
    neighbors_t result;
    wanted = (std::min)(wanted, base.rows);
    result.rows = queries.rows, result.cols = wanted;
    result.data.resize(queries.rows * wanted);
    executor.dynamic(queries.rows, [&](std::size_t, std::size_t q) {
        std::vector<std::pair<float, std::uint32_t>> heap;
        heap.reserve(wanted);
        byte_t const* query = reinterpret_cast<byte_t const*>(queries.row(q));
        for (std::size_t i = 0; i != base.rows; ++i) {
            float const distance = metric(query, reinterpret_cast<byte_t const*>(base.row(i)));
            if (heap.size() < wanted) {
                heap.emplace_back(distance, static_cast<std::uint32_t>(i));
                std::push_heap(heap.begin(), heap.end());
            } else if (distance < heap.front().first) {
                std::pop_heap(heap.begin(), heap.end());
                heap.back() = std::make_pair(distance, static_cast<std::uint32_t>(i));
                std::push_heap(heap.begin(), heap.end());
            }
        }
        std::sort_heap(heap.begin(), heap.end());
        for (std::size_t i = 0; i != wanted; ++i)
            result.row(q)[i] = heap[i].second;
        return true;
    });
    return result;
}

} // namespace bench

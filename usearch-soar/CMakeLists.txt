cmake_minimum_required(VERSION 3.15)
project(usearch_soar LANGUAGES CXX)

# Benchmark y pruebas de IVF + SOAR sobre USearch.
# USearch en C++ es header-only: solo hace falta apuntar los includes a <USearch>/include.
set(USEARCH_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../USearch" CACHE PATH "Carpeta del repositorio de USearch")
if (NOT EXISTS "${USEARCH_DIR}/include/usearch/ivf_soar.hpp")
    message(FATAL_ERROR "No se encontro ${USEARCH_DIR}/include/usearch/ivf_soar.hpp. "
                        "Pasa -DUSEARCH_DIR=<ruta a USearch>")
endif ()

if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif ()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
find_package(Threads REQUIRED)

function (setup_target TARGET_NAME)
    target_include_directories(${TARGET_NAME} PRIVATE "${USEARCH_DIR}/include")
    target_link_libraries(${TARGET_NAME} PRIVATE Threads::Threads)
    # Mismas opciones para HNSW e IVF: kernels autovectorizados de USearch, sin NumKong ni OpenMP.
    target_compile_definitions(${TARGET_NAME} PRIVATE USEARCH_USE_NUMKONG=0 USEARCH_USE_OPENMP=0)
    if (MSVC)
        target_compile_options(${TARGET_NAME} PRIVATE /O2 /fp:fast /arch:AVX2 /EHsc /W1 /wd4068 /wd4996)
        target_compile_definitions(${TARGET_NAME} PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
    else ()
        target_compile_options(${TARGET_NAME} PRIVATE -O3 -march=native -ffast-math -Wall -Wextra
                                                      -Wno-unknown-pragmas -Wno-unused-parameter)
    endif ()
endfunction ()

add_executable(bench src/main.cpp)
setup_target(bench)

add_executable(test_ivf_soar src/test.cpp)
setup_target(test_ivf_soar)

# Pruebas de la conexion: IVF+SOAR usado a traves de index_dense_t.
add_executable(test_dense src/test_dense.cpp)
setup_target(test_dense)

enable_testing()
add_test(NAME test_ivf_soar COMMAND test_ivf_soar)
add_test(NAME test_dense COMMAND test_dense)

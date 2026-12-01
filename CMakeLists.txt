cmake_minimum_required(VERSION 3.20)
project(hydrodynamics LANGUAGES CXX OBJCXX)

if(NOT APPLE)
    message(FATAL_ERROR "The Metal solver requires macOS on Apple silicon.")
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(HYDRO_METALLIB "${CMAKE_CURRENT_BINARY_DIR}/hydro.metallib")
add_custom_command(
    OUTPUT "${HYDRO_METALLIB}"
    COMMAND xcrun -sdk macosx metal -std=metal3.1 -O3 -fno-fast-math
            -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
            -c "${CMAKE_CURRENT_SOURCE_DIR}/src/solver.metal"
            -o "${CMAKE_CURRENT_BINARY_DIR}/solver.air"
    COMMAND xcrun -sdk macosx metallib "${CMAKE_CURRENT_BINARY_DIR}/solver.air"
            -o "${HYDRO_METALLIB}"
    DEPENDS src/solver.metal src/muscl.metal include/hydro/muscl.hpp include/hydro/physics.hpp include/hydro/types.hpp
    BYPRODUCTS "${CMAKE_CURRENT_BINARY_DIR}/solver.air"
    VERBATIM
)
add_custom_target(hydro_shaders DEPENDS "${HYDRO_METALLIB}")

find_package(Threads REQUIRED)
add_library(hydro_runtime STATIC
    src/model.cpp
    src/cases.cpp
    src/cpu.cpp
    src/metal.mm
)
target_include_directories(hydro_runtime PUBLIC include)
target_compile_features(hydro_runtime PUBLIC cxx_std_20)
set_target_properties(hydro_runtime PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    OBJCXX_STANDARD 20
    OBJCXX_STANDARD_REQUIRED YES)
target_compile_options(hydro_runtime PRIVATE -Wall -Wextra -Wpedantic
    $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
target_link_libraries(hydro_runtime PRIVATE Threads::Threads "-framework Metal" "-framework Foundation")

add_library(hydro_c SHARED src/c_api.cpp)
target_compile_options(hydro_c PRIVATE -Wall -Wextra -Wpedantic)
target_compile_definitions(hydro_c PRIVATE HYDRO_DEFAULT_METALLIB="${HYDRO_METALLIB}")
target_link_libraries(hydro_c PRIVATE hydro_runtime)
add_dependencies(hydro_c hydro_shaders)

add_executable(hydro src/main.cpp tests/verification.cpp)
target_compile_options(hydro PRIVATE -Wall -Wextra -Wpedantic)
target_compile_definitions(hydro PRIVATE HYDRO_METALLIB="${HYDRO_METALLIB}")
target_link_libraries(hydro PRIVATE hydro_runtime)
add_dependencies(hydro hydro_shaders)

add_executable(hydro_observed src/observed.cpp)
target_compile_options(hydro_observed PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(hydro_observed PRIVATE hydro_runtime)
add_dependencies(hydro_observed hydro_shaders)

set(reference_sources benchmarks/accuracy/race.cpp src/cpu.cpp src/model.cpp
    include/hydro/model.hpp include/hydro/muscl.hpp include/hydro/physics.hpp include/hydro/types.hpp)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${reference_sources})
set(reference_fingerprint "${CMAKE_CXX_COMPILER_VERSION}/${CMAKE_SYSTEM_PROCESSOR}/${CMAKE_BUILD_TYPE}")
foreach(source IN LISTS reference_sources)
    file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/${source}" digest)
    string(APPEND reference_fingerprint "/${digest}")
endforeach()
string(SHA256 reference_id "${reference_fingerprint}")
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/hydro-reference.id" CONTENT "${reference_id}\n")

add_executable(hydro_accuracy benchmarks/accuracy/race.cpp)
target_compile_options(hydro_accuracy PRIVATE -Wall -Wextra -Wpedantic)
target_compile_definitions(hydro_accuracy PRIVATE HYDRO_REFERENCE_ID="${reference_id}")
target_link_libraries(hydro_accuracy PRIVATE hydro_runtime)
add_dependencies(hydro_accuracy hydro_shaders)

enable_testing()
add_test(NAME hydro_verification COMMAND hydro verify)
add_test(NAME hydro_cpu_verification COMMAND hydro verify --backend cpu)
add_test(NAME hydro_second_order_verification COMMAND hydro verify --scheme second)
add_test(NAME hydro_cpu_second_order_verification COMMAND hydro verify --backend cpu --scheme second)
add_test(NAME hydro_order_convergence COMMAND hydro_accuracy convergence "${HYDRO_METALLIB}")
add_test(NAME hydro_cpu_order_convergence COMMAND hydro_accuracy convergence --cpu)
set_tests_properties(hydro_cpu_verification hydro_cpu_second_order_verification hydro_cpu_order_convergence
    PROPERTIES LABELS "cpu")
set_tests_properties(hydro_verification hydro_second_order_verification hydro_order_convergence
    PROPERTIES LABELS "metal")

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct HydroCell {
    double bed;
    double width;
    double side_slope;
    double dx;
    double manning;
    double cfl_dx;
    double storage_depth;
    double storage_slope;
} HydroCell;

typedef struct HydroState {
    double area;
    double discharge;
} HydroState;

typedef struct HydroLinks {
    uint32_t left;
    uint32_t right;
} HydroLinks;

typedef struct HydroPort {
    uint32_t cell;
    uint32_t end;
} HydroPort;

typedef struct HydroJunction {
    uint32_t ports[3];
} HydroJunction;

typedef struct HydroBoundary {
    uint32_t port;
    uint32_t kind;
    double base;
    double amplitude;
    double start;
    double duration;
    uint32_t first_sample;
    uint32_t sample_count;
} HydroBoundary;

typedef struct HydroBoundarySample {
    double time;
    double value;
} HydroBoundarySample;

typedef struct HydroLateralSource {
    uint32_t cell;
    uint32_t reserved;
    double base;
    double amplitude;
    double start;
    double duration;
    double scale;
    uint32_t first_sample;
    uint32_t sample_count;
} HydroLateralSource;

typedef struct HydroSample {
    double stage;
    double discharge;
} HydroSample;

typedef struct HydroCaseView {
    const HydroCell* cells;
    size_t cell_count;
    const HydroState* initial;
    size_t initial_count;
    const HydroLinks* links;
    size_t link_count;
    const HydroPort* ports;
    size_t port_count;
    const HydroJunction* junctions;
    size_t junction_count;
    const HydroBoundary* boundaries;
    size_t boundary_count;
    const uint32_t* gauges;
    size_t gauge_count;
    const HydroBoundarySample* boundary_samples;
    size_t boundary_sample_count;
    const HydroLateralSource* sources;
    size_t source_count;
} HydroCaseView;

enum HydroBackend {
    HYDRO_BACKEND_METAL = 0,
    HYDRO_BACKEND_CPU_FP64 = 1,
    HYDRO_BACKEND_CPU_FP32 = 2,
};

enum HydroScheme {
    HYDRO_SCHEME_FIRST_ORDER = 0,
    HYDRO_SCHEME_SECOND_ORDER = 1,
};

typedef struct HydroSolveOptions {
    double duration;
    double sample_interval;
    double max_step;
    double cfl;
    uint32_t cpu_threads;
    uint32_t batch_steps;
    int32_t backend;
    int32_t scheme;
    const char* metallib_path;
} HydroSolveOptions;

typedef struct HydroStats {
    uint64_t steps;
    double gpu_seconds;
    double boundary_volume;
    double gross_boundary_volume;
    char device[128];
} HydroStats;

int hydro_sample_times(double duration, double sample_interval,
                       size_t* out_count, double* out_times,
                       char* err_buf, size_t err_cap);

int hydro_compute_cfl_lengths(size_t cell_count, HydroCell* cells,
                              size_t link_count, const HydroLinks* links,
                              size_t port_count, const HydroPort* ports,
                              size_t junction_count, const HydroJunction* junctions,
                              char* err_buf, size_t err_cap);

int hydro_solve(const HydroCaseView* case_view,
                const HydroSolveOptions* options,
                HydroSample* out_samples, size_t out_sample_capacity,
                HydroState* out_final, size_t out_final_capacity,
                HydroStats* out_stats,
                char* err_buf, size_t err_cap);

#ifdef __cplusplus
}
#endif

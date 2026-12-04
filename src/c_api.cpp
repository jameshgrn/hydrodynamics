#include "hydro/c_api.h"
#include "hydro/model.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

static_assert(sizeof(HydroCell) == 64 && sizeof(HydroCell) == sizeof(hydro::Cell<double>) &&
              alignof(HydroCell) == alignof(hydro::Cell<double>));
static_assert(sizeof(HydroState) == 16 && sizeof(HydroState) == sizeof(hydro::State<double>) &&
              alignof(HydroState) == alignof(hydro::State<double>));
static_assert(sizeof(HydroLinks) == 8 && sizeof(HydroLinks) == sizeof(hydro::Links) &&
              alignof(HydroLinks) == alignof(hydro::Links));
static_assert(sizeof(HydroPort) == 8 && sizeof(HydroPort) == sizeof(hydro::Port) &&
              alignof(HydroPort) == alignof(hydro::Port));
static_assert(sizeof(HydroJunction) == 12 && sizeof(HydroJunction) == sizeof(hydro::Junction) &&
              alignof(HydroJunction) == alignof(hydro::Junction));
static_assert(sizeof(HydroBoundary) == 48 && sizeof(HydroBoundary) == sizeof(hydro::Boundary<double>) &&
              alignof(HydroBoundary) == alignof(hydro::Boundary<double>));
static_assert(sizeof(HydroBoundarySample) == 16 &&
              sizeof(HydroBoundarySample) == sizeof(hydro::BoundarySample<double>) &&
              alignof(HydroBoundarySample) == alignof(hydro::BoundarySample<double>));
static_assert(sizeof(HydroLateralSource) == 56 &&
              sizeof(HydroLateralSource) == sizeof(hydro::LateralSource<double>) &&
              alignof(HydroLateralSource) == alignof(hydro::LateralSource<double>));
static_assert(sizeof(HydroSample) == 16 && sizeof(HydroSample) == sizeof(hydro::Sample) &&
              alignof(HydroSample) == alignof(hydro::Sample));

static_assert(std::is_trivially_copyable_v<HydroCell> &&
              std::is_trivially_copyable_v<hydro::Cell<double>>);
static_assert(std::is_trivially_copyable_v<HydroState> &&
              std::is_trivially_copyable_v<hydro::State<double>>);
static_assert(std::is_trivially_copyable_v<HydroLinks> &&
              std::is_trivially_copyable_v<hydro::Links>);
static_assert(std::is_trivially_copyable_v<HydroPort> &&
              std::is_trivially_copyable_v<hydro::Port>);
static_assert(std::is_trivially_copyable_v<HydroJunction> &&
              std::is_trivially_copyable_v<hydro::Junction>);
static_assert(std::is_trivially_copyable_v<HydroBoundary> &&
              std::is_trivially_copyable_v<hydro::Boundary<double>>);
static_assert(std::is_trivially_copyable_v<HydroBoundarySample> &&
              std::is_trivially_copyable_v<hydro::BoundarySample<double>>);
static_assert(std::is_trivially_copyable_v<HydroLateralSource> &&
              std::is_trivially_copyable_v<hydro::LateralSource<double>>);
static_assert(std::is_trivially_copyable_v<HydroSample> &&
              std::is_trivially_copyable_v<hydro::Sample>);

void clear_error(char* err_buf, size_t err_cap) noexcept {
    if (err_buf != nullptr && err_cap > 0) {
        err_buf[0] = '\0';
    }
}

void write_error(char* err_buf, size_t err_cap, const char* message) noexcept {
    if (err_buf == nullptr || err_cap == 0) {
        return;
    }
    const std::size_t len = message != nullptr ? std::strlen(message) : 0;
    const std::size_t copy_len = std::min(len, err_cap - 1);
    if (copy_len > 0) {
        std::memcpy(err_buf, message, copy_len);
    }
    err_buf[copy_len] = '\0';
}

template <class Dst, class Src>
void copy_array(std::vector<Dst>& dst, const Src* src, std::size_t count, const char* label) {
    static_assert(sizeof(Dst) == sizeof(Src) && alignof(Dst) == alignof(Src));
    if (count == 0) {
        dst.clear();
        return;
    }
    if (src == nullptr) {
        throw std::invalid_argument(std::string(label) + " must not be null when count > 0");
    }
    dst.resize(count);
    std::memcpy(dst.data(), src, count * sizeof(Dst));
}

template <class Fn>
int guarded_call(char* err_buf, size_t err_cap, Fn&& fn) noexcept {
    clear_error(err_buf, err_cap);
    try {
        fn();
        return 0;
    } catch (const std::invalid_argument& e) {
        write_error(err_buf, err_cap, e.what());
        return 1;
    } catch (const std::exception& e) {
        write_error(err_buf, err_cap, e.what());
        return 2;
    } catch (...) {
        write_error(err_buf, err_cap, "unknown C++ exception");
        return 2;
    }
}

} // namespace

int hydro_sample_times(double duration, double sample_interval,
                       size_t* out_count, double* out_times,
                       char* err_buf, size_t err_cap) {
    return guarded_call(err_buf, err_cap, [&]() {
        if (out_count == nullptr) {
            throw std::invalid_argument("out_count must not be null");
        }
        hydro::Options opts;
        opts.duration = duration;
        opts.sample_interval = sample_interval;
        const auto times = hydro::sample_times(opts);
        *out_count = times.size();
        if (out_times != nullptr && !times.empty()) {
            std::memcpy(out_times, times.data(), times.size() * sizeof(double));
        }
    });
}

int hydro_compute_cfl_lengths(size_t cell_count, HydroCell* cells,
                              size_t link_count, const HydroLinks* links,
                              size_t port_count, const HydroPort* ports,
                              size_t junction_count, const HydroJunction* junctions,
                              char* err_buf, size_t err_cap) {
    return guarded_call(err_buf, err_cap, [&]() {
        hydro::Case input;
        copy_array(input.cells, cells, cell_count, "cells");
        copy_array(input.links, links, link_count, "links");
        copy_array(input.ports, ports, port_count, "ports");
        copy_array(input.junctions, junctions, junction_count, "junctions");
        hydro::set_cfl_lengths(input);
        for (std::size_t i = 0; i < cell_count; ++i) {
            cells[i].cfl_dx = input.cells[i].cfl_dx;
        }
    });
}

int hydro_solve(const HydroCaseView* case_view,
                const HydroSolveOptions* options,
                HydroSample* out_samples, size_t out_sample_capacity,
                HydroState* out_final, size_t out_final_capacity,
                HydroStats* out_stats,
                char* err_buf, size_t err_cap) {
    return guarded_call(err_buf, err_cap, [&]() {
        if (case_view == nullptr) {
            throw std::invalid_argument("case_view must not be null");
        }
        if (options == nullptr) {
            throw std::invalid_argument("options must not be null");
        }
        if (out_stats == nullptr) {
            throw std::invalid_argument("out_stats must not be null");
        }

        hydro::Scheme scheme;
        if (options->scheme == HYDRO_SCHEME_FIRST_ORDER) {
            scheme = hydro::Scheme::first_order;
        } else if (options->scheme == HYDRO_SCHEME_SECOND_ORDER) {
            scheme = hydro::Scheme::second_order;
        } else {
            throw std::invalid_argument("invalid solver scheme");
        }

        if (options->backend != HYDRO_BACKEND_METAL &&
            options->backend != HYDRO_BACKEND_CPU_FP64 &&
            options->backend != HYDRO_BACKEND_CPU_FP32) {
            throw std::invalid_argument("invalid solver backend");
        }

        hydro::Case input;
        copy_array(input.cells, case_view->cells, case_view->cell_count, "cells");
        copy_array(input.initial, case_view->initial, case_view->initial_count, "initial");
        copy_array(input.links, case_view->links, case_view->link_count, "links");
        copy_array(input.ports, case_view->ports, case_view->port_count, "ports");
        copy_array(input.junctions, case_view->junctions, case_view->junction_count, "junctions");
        copy_array(input.boundaries, case_view->boundaries, case_view->boundary_count, "boundaries");
        copy_array(input.gauges, case_view->gauges, case_view->gauge_count, "gauges");
        copy_array(input.boundary_samples, case_view->boundary_samples,
                   case_view->boundary_sample_count, "boundary_samples");
        copy_array(input.sources, case_view->sources, case_view->source_count, "sources");

        hydro::Options opts;
        opts.duration = options->duration;
        opts.sample_interval = options->sample_interval;
        opts.max_step = options->max_step;
        opts.cfl = options->cfl;
        opts.cpu_threads = options->cpu_threads;
        opts.batch_steps = options->batch_steps;

        hydro::validate(input, opts);
        const auto times = hydro::sample_times(opts);
        if (!input.gauges.empty() &&
            times.size() > std::numeric_limits<std::size_t>::max() / input.gauges.size()) {
            throw std::invalid_argument("hydrograph sample buffer size overflow");
        }
        const std::size_t expected_samples = times.size() * input.gauges.size();
        if (out_sample_capacity != expected_samples) {
            throw std::invalid_argument("out_sample_capacity does not match expected sample count");
        }
        if (expected_samples > 0 && out_samples == nullptr) {
            throw std::invalid_argument("out_samples must not be null when sample count > 0");
        }
        if (out_final_capacity != input.cells.size()) {
            throw std::invalid_argument("out_final_capacity does not match cell count");
        }
        if (!input.cells.empty() && out_final == nullptr) {
            throw std::invalid_argument("out_final must not be null when cell count > 0");
        }

        const std::filesystem::path metallib =
            (options->metallib_path != nullptr && options->metallib_path[0] != '\0')
                ? std::filesystem::path(options->metallib_path)
                : std::filesystem::path(HYDRO_DEFAULT_METALLIB);

        hydro::Result result;
        if (options->backend == HYDRO_BACKEND_METAL) {
            result = hydro::solve_metal(input, opts, metallib, scheme);
        } else if (options->backend == HYDRO_BACKEND_CPU_FP64) {
            result = hydro::solve_cpu(input, opts, scheme);
        } else {
            result = hydro::solve_cpu_fp32(input, opts, scheme);
        }

        if (result.samples.size() != expected_samples || result.final.size() != input.cells.size()) {
            throw std::runtime_error("solver returned unexpected output array sizes");
        }
        if (expected_samples > 0) {
            std::memcpy(out_samples, result.samples.data(), expected_samples * sizeof(HydroSample));
        }
        if (!result.final.empty()) {
            std::memcpy(out_final, result.final.data(), result.final.size() * sizeof(HydroState));
        }

        out_stats->steps = result.steps;
        out_stats->gpu_seconds = result.gpu_seconds;
        out_stats->boundary_volume = result.boundary_volume;
        out_stats->gross_boundary_volume = result.gross_boundary_volume;
        const std::size_t dev_len = std::min(result.device.size(), sizeof(out_stats->device) - 1);
        if (dev_len > 0) {
            std::memcpy(out_stats->device, result.device.data(), dev_len);
        }
        out_stats->device[dev_len] = '\0';
    });
}

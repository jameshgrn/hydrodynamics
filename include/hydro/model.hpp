#pragma once

#include "hydro/types.hpp"

#include <filesystem>
#include <string>
#include <vector>

namespace hydro {

struct Case {
    std::vector<Cell<double>> cells;
    std::vector<State<double>> initial;
    std::vector<Links> links;
    std::vector<Port> ports;
    std::vector<Junction> junctions;
    std::vector<Boundary<double>> boundaries;
    std::vector<Index> gauges;
    std::vector<BoundarySample<double>> boundary_samples;
    std::vector<LateralSource<double>> sources;
};

struct Options {
    double duration = 72.0 * 3600.0;
    double sample_interval = 900.0;
    double max_step = 180.0;
    double cfl = 0.45;
    unsigned cpu_threads = 0;
    unsigned batch_steps = 0;
};

struct Sample {
    double stage;
    double discharge;
};

struct Result {
    std::string device;
    double gpu_seconds = 0.0;
    std::uint64_t steps = 0;
    double boundary_volume = 0.0; // Time integral of inward flow over external ports.
    double gross_boundary_volume = 0.0; // Time integral of absolute flow at each external port.
    std::vector<Sample> samples; // Time-major, then in Case::gauges order, including t=0.
    std::vector<State<double>> final;
};

// Run only validated cases. Both implementations clip steps at output times.
void set_cfl_lengths(Case& input);
void validate(const Case& input, const Options& options);
std::string describe_flux_failure(const Case& input, const std::vector<State<double>>& state, double time);
std::vector<double> sample_times(const Options& options);
enum class Scheme { first_order, second_order };
Result solve_cpu(const Case& input, const Options& options, Scheme scheme = Scheme::first_order);
Result solve_cpu_fp32(const Case& input, const Options& options, Scheme scheme = Scheme::first_order);
Result solve_metal(const Case& input, const Options& options,
                   const std::filesystem::path& metallib,
                   Scheme scheme = Scheme::first_order);

Case make_network(Index cell_count, std::uint64_t seed, double duration);
Case make_split_rejoin(Index cell_count, std::uint64_t seed, double duration);
void verify(const std::filesystem::path& metallib, bool use_metal);
void verify_second_order(const std::filesystem::path& metallib, bool use_metal);

} // namespace hydro

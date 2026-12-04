#include "hydro/model.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace hydro {
namespace {

void require(bool passed, std::string_view check) {
    if (!passed) {
        throw std::runtime_error("verification failed: " + std::string(check));
    }
}

double stage(const Cell<double>& cell, const State<double>& state) {
    // Independent stable inversion of the piecewise trapezoidal cross-section formula.
    if (cell.storage_slope > 0.0) {
        const double a_thresh = cell.storage_depth * (cell.width + cell.side_slope * cell.storage_depth);
        if (state.area > a_thresh) {
            const double da = state.area - a_thresh;
            const double b_thresh = cell.width + 2.0 * cell.side_slope * cell.storage_depth;
            const double z_tot = cell.side_slope + cell.storage_slope;
            return cell.bed + cell.storage_depth +
                   2.0 * da / (b_thresh + std::sqrt(b_thresh * b_thresh + 4.0 * z_tot * da));
        }
    }
    return cell.bed + 2.0 * state.area
        / (cell.width + std::sqrt(cell.width * cell.width + 4.0 * cell.side_slope * state.area));
}

double mass_error(const Case& input, const Result& result) {
    require(std::isfinite(result.boundary_volume) && std::isfinite(result.gross_boundary_volume)
            && result.gross_boundary_volume >= 0.0, "finite boundary volumes");
    long double start = 0.0;
    long double finish = 0.0;
    require(result.final.size() == input.cells.size(), "final state count");
    for (std::size_t i = 0; i < input.cells.size(); ++i) {
        const double dx = input.cells[i].dx;
        const State<double>& state = result.final[i];
        require(state.area >= 0.0 && std::isfinite(state.area) && std::isfinite(state.discharge),
                "finite, nonnegative hydraulic state");
        start += static_cast<long double>(input.initial[i].area) * dx;
        finish += static_cast<long double>(state.area) * dx;
    }
    return static_cast<double>(
        std::abs(finish - start - result.boundary_volume)
        / std::max({start, static_cast<long double>(result.gross_boundary_volume), 1.0L}));
}

Case closed_reach(Index count, double dx) {
    Case input;
    input.cells.resize(count, {0.0, 1.0, 0.0, dx, 0.0, dx});
    input.initial.resize(count);
    input.links.resize(count);
    for (Index i = 0; i < count; ++i) {
        input.links[i] = {i == 0 ? port_bit : i - 1, i + 1 == count ? port_bit | 1 : i + 1};
    }
    input.ports = {{0, left_end}, {count - 1, right_end}};
    input.boundaries = {{0, wall_boundary, 0, 0, 0, 0}, {1, wall_boundary, 0, 0, 0, 0}};
    input.gauges = {count / 2};
    return input;
}

Case sampled_inflow() {
    Case input = closed_reach(48, 50.0);
    for (auto& cell : input.cells) cell.width = 10.0;
    for (auto& state : input.initial) state.area = 30.0;
    input.boundaries[0] = {0, discharge_boundary, 0, 0, 0, 0, 1, 4};
    input.boundary_samples = {{0, 999}, {0, 0}, {90, 10}, {240, 6}, {600, 0}};
    return input;
}

void check_sampled_inflow(const Case& input, const Result& result, bool gpu) {
    // Integral of the three linear segments, with a reflecting outlet.
    const double expected = 0.5 * (90 * 10 + 150 * (10 + 6) + 360 * 6);
    require(std::abs(result.boundary_volume - expected) < (gpu ? 0.02 : 1e-8),
            "tabulated discharge integral");
    require(mass_error(input, result) < (gpu ? 1e-5 : 1e-12), "tabulated inflow water balance");
}

Case lake_at_rest() {
    Case input = closed_reach(193, 32.0);
    for (Index i = 0; i < input.cells.size(); ++i) {
        const double x = (static_cast<double>(i) - 96.0) / 22.0;
        Cell<double>& cell = input.cells[i];
        cell.bed = 0.60 + 1.65 * std::exp(-x * x) + 0.18 * std::cos(0.71 * i);
        cell.width = 9.0 + 2.3 * std::sin(0.13 * i);
        cell.side_slope = 0.7 + 0.3 * std::cos(0.21 * i);
        cell.manning = 0.033;
        const double h = std::max(0.0, 1.9 - cell.bed);
        input.initial[i].area = h * (cell.width + cell.side_slope * h);
    }
    return input;
}

void check_lake(const Case& input, const Result& result, bool gpu) {
    const double budget = mass_error(input, result);
    double stage_error = 0.0;
    double discharge_error = 0.0;
    for (std::size_t i = 0; i < input.cells.size(); ++i) {
        stage_error = std::max(stage_error, std::abs(stage(input.cells[i], result.final[i])
                                                    - stage(input.cells[i], input.initial[i])));
        discharge_error = std::max(discharge_error, std::abs(result.final[i].discharge));
    }
    std::cout << (gpu ? "Metal" : "FP64") << " lake max stage drift " << stage_error
              << " m, max |Q| " << discharge_error << " m3/s, water balance " << budget << '\n';
    require(stage_error < (gpu ? 2e-5 : 1e-11), "lake at rest stage");
    require(discharge_error < (gpu ? 4e-4 : 1e-10), "lake at rest discharge");
    require(budget < (gpu ? 1e-6 : 1e-12), "lake at rest water balance");
}

void check_ritter(const Case& input, const Result& result, double time, bool gpu) {
    constexpr double g = 9.80665;
    const double c0 = std::sqrt(g);
    const double budget = mass_error(input, result);
    const double dx = input.cells.front().dx;
    double depth_error = 0.0;
    double discharge_error = 0.0;
    double front = 0.0;
    for (Index i = 0; i < input.cells.size(); ++i) {
        const double x = (static_cast<double>(i) + 0.5 - input.cells.size() / 2.0) * dx;
        const double similarity = x / time;
        double h = similarity <= -c0 ? 1.0 : 0.0;
        double velocity = 0.0;
        // SWASHES §4.1.2, Ritter's frictionless dry-bed dam break.
        if (similarity > -c0 && similarity < 2.0 * c0) {
            const double c = (2.0 * c0 - similarity) / 3.0;
            h = c * c / g;
            velocity = 2.0 / 3.0 * (c0 + similarity);
        }
        const State<double>& actual = result.final[i];
        depth_error += std::abs(actual.area - h) * dx;
        discharge_error += std::abs(actual.discharge - h * velocity) * dx;
        if (actual.area > 0.001) {
            front = x;
        }
    }
    const double fan_length = 3.0 * c0 * time;
    const double reference_front = time * (2.0 * c0 - 3.0 * std::sqrt(g * 0.001));
    const double front_error = std::abs(front - reference_front);
    depth_error /= fan_length;
    discharge_error /= fan_length * c0;
    std::cout << (gpu ? "Metal" : "FP64") << " Ritter scaled L1 depth " << depth_error
              << ", discharge " << discharge_error << ", 1 mm front error " << front_error
              << " m, water balance " << budget << '\n';
    require(depth_error < 0.025, "Ritter analytical depth");
    require(discharge_error < 0.035, "Ritter analytical discharge");
    require(front_error < 10.0, "Ritter wetting front");
    require(budget < (gpu ? 5e-6 : 1e-12), "Ritter water balance");
}

Case refine(const Case& coarse) {
    constexpr Index factor = 3;
    Case fine;
    fine.cells.reserve(coarse.cells.size() * factor);
    fine.initial.reserve(coarse.initial.size() * factor);
    fine.links.reserve(coarse.links.size() * factor);
    for (Index i = 0; i < coarse.cells.size(); ++i) {
        Cell<double> cell = coarse.cells[i];
        cell.dx /= factor;
        const auto [left, right] = coarse.links[i];
        for (Index j = 0; j < factor; ++j) {
            const Index index = i * factor + j;
            const Index new_left = j != 0 ? index - 1 : ((left & port_bit) ? left : left * factor + factor - 1);
            const Index new_right = j + 1 != factor ? index + 1 : ((right & port_bit) ? right : right * factor);
            cell.cfl_dx = cell.dx;
            fine.cells.push_back(cell);
            fine.initial.push_back(coarse.initial[i]);
            fine.links.push_back({new_left, new_right});
        }
    }
    fine.ports = coarse.ports;
    for (Port& port : fine.ports) {
        port.cell = port.cell * factor + (port.end == left_end ? 0 : factor - 1);
    }
    fine.junctions = coarse.junctions;
    fine.boundaries = coarse.boundaries;
    for (Index i : coarse.gauges) {
        fine.gauges.push_back(i * factor + factor / 2);
    }
    set_cfl_lengths(fine);
    return fine;
}

struct HydrographErrors {
    double stage = 0.0;
    double discharge = 0.0;
    double peak_stage = 0.0;
    double peak_discharge = 0.0;
    std::size_t arrival = 0;
};

std::size_t arrival(const Result& result, std::size_t gauges, std::size_t gauge, double threshold,
                    std::size_t frame_limit) {
    for (std::size_t t = 0; t < frame_limit; ++t) {
        if (result.samples[t * gauges + gauge].stage >= threshold) {
            return t;
        }
    }
    return frame_limit;
}

HydrographErrors compare_hydrographs(const Result& actual, const Result& reference, std::size_t gauges,
                                     std::size_t arrival_frames) {
    require(actual.samples.size() == reference.samples.size() && gauges >= 2
            && actual.samples.size() % gauges == 0 && arrival_frames > 1
            && arrival_frames <= actual.samples.size() / gauges, "same output schedule");
    HydrographErrors errors;
    for (std::size_t gauge = 0; gauge < gauges; ++gauge) {
        double reference_peak_stage = reference.samples[gauge].stage;
        double actual_peak_stage = actual.samples[gauge].stage;
        double reference_peak_discharge = reference.samples[gauge].discharge;
        double actual_peak_discharge = actual.samples[gauge].discharge;
        double discharge_scale = 1.0;
        double discharge_error = 0.0;
        for (std::size_t i = gauge; i < reference.samples.size(); i += gauges) {
            const Sample a = actual.samples[i];
            const Sample b = reference.samples[i];
            require(std::isfinite(a.stage) && std::isfinite(a.discharge)
                    && std::isfinite(b.stage) && std::isfinite(b.discharge), "finite hydrographs");
            errors.stage = std::max(errors.stage, std::abs(a.stage - b.stage));
            discharge_scale = std::max(discharge_scale, std::abs(b.discharge));
            discharge_error = std::max(discharge_error, std::abs(a.discharge - b.discharge));
            reference_peak_stage = std::max(reference_peak_stage, b.stage);
            actual_peak_stage = std::max(actual_peak_stage, a.stage);
            reference_peak_discharge = std::max(reference_peak_discharge, b.discharge);
            actual_peak_discharge = std::max(actual_peak_discharge, a.discharge);
        }
        errors.discharge = std::max(errors.discharge, discharge_error / discharge_scale);
        errors.peak_stage = std::max(errors.peak_stage, std::abs(actual_peak_stage - reference_peak_stage));
        errors.peak_discharge = std::max(errors.peak_discharge, std::abs(actual_peak_discharge - reference_peak_discharge)
                                                               / discharge_scale);
    }

    // Measure the early tailwater wave at the interior gauge just upstream of
    // the outlet. Later headwater pulses generate distinct hydrograph crests.
    const std::size_t gauge = gauges - 2;
    const double base = reference.samples[gauge].stage;
    double peak = base;
    for (std::size_t t = 1; t < arrival_frames; ++t) {
        peak = std::max(peak, reference.samples[t * gauges + gauge].stage);
    }
    require(peak - base > 0.20, "early tailwater wave at interior gauge");
    const double threshold = base + 0.4 * (peak - base);
    const std::size_t a = arrival(actual, gauges, gauge, threshold, arrival_frames);
    const std::size_t b = arrival(reference, gauges, gauge, threshold, arrival_frames);
    require(a < arrival_frames, "tailwater wave crossed threshold");
    errors.arrival = std::max(a, b) - std::min(a, b);
    return errors;
}

void report_comparison(std::string_view label, const HydrographErrors& error) {
    std::cout << label << " max stage error " << error.stage << " m, max relative Q error "
              << error.discharge << ", peak errors " << error.peak_stage << " m and "
              << error.peak_discharge << " relative Q, arrival " << error.arrival << " samples\n";
}

void check_backwater(const Case& input, const Result& forced, const Result& control, bool gpu) {
    const std::size_t gauges = input.gauges.size();
    require(forced.samples.size() == control.samples.size() && gauges >= 2
            && forced.samples.size() >= 2 * gauges && forced.samples.size() % gauges == 0,
            "backwater test gauges");
    double min_outlet = std::numeric_limits<double>::infinity();
    double rise = 0.0;
    for (std::size_t i = gauges - 2; i + 1 < forced.samples.size(); i += gauges) {
        rise = std::max(rise, forced.samples[i].stage - control.samples[i].stage);
        min_outlet = std::min(min_outlet, forced.samples[i + 1].discharge);
    }
    const double budget = mass_error(input, forced);
    std::cout << (gpu ? "Metal" : "FP64") << " network upstream backwater rise " << rise
              << " m, minimum outlet Q " << min_outlet << " m3/s, water balance " << budget << '\n';
    require(min_outlet < -0.10 * input.initial[input.gauges.back()].discharge, "signed outlet flow reversal");
    require(rise > 0.25, "backwater propagation upstream of outlet gauge");
    require(budget < (gpu ? 2e-5 : 1e-12), "network water balance");
}

void compare_final_states(const Case& input, const Result& actual, const Result& reference) {
    double stage_error = 0.0;
    double discharge_error = 0.0;
    for (std::size_t i = 0; i < input.cells.size(); ++i) {
        stage_error = std::max(stage_error, std::abs(stage(input.cells[i], actual.final[i])
                                                    - stage(input.cells[i], reference.final[i])));
        const double scale = std::max({std::abs(reference.final[i].discharge),
                                       std::abs(input.initial[i].discharge), 1.0});
        discharge_error = std::max(discharge_error, std::abs(actual.final[i].discharge
                                                             - reference.final[i].discharge) / scale);
    }
    std::cout << "Metal final state against FP64 max stage error " << stage_error
              << " m, max relative Q error " << discharge_error << '\n';
    require(stage_error < 0.02 && discharge_error < 0.01, "Metal FP64 final network state");
}

Case reverse_storage(Case input) {
    const auto last = static_cast<Index>(input.cells.size() - 1);
    std::reverse(input.cells.begin(), input.cells.end());
    std::reverse(input.initial.begin(), input.initial.end());
    std::reverse(input.links.begin(), input.links.end());
    for (auto& links : input.links) {
        if (!(links.left & port_bit)) links.left = last - links.left;
        if (!(links.right & port_bit)) links.right = last - links.right;
    }
    for (auto& port : input.ports) port.cell = last - port.cell;
    for (auto& gauge : input.gauges) gauge = last - gauge;
    return input;
}

void check_split(const Case& input, const Result& result, bool gpu) {
    const auto gauges = input.gauges.size();
    double stage_error = 0.0;
    double flow_error = 0.0;
    for (std::size_t i = gauges - 3; i + 1 < result.samples.size(); i += gauges) {
        const auto a = result.samples[i];
        const auto b = result.samples[i + 1];
        stage_error = std::max(stage_error, std::abs(a.stage - b.stage));
        flow_error = std::max(flow_error, std::abs(a.discharge - b.discharge));
    }
    const auto budget = mass_error(input, result);
    std::cout << (gpu ? "Metal" : "FP64") << " split/rejoin branch difference " << stage_error
              << " m, " << flow_error << " m3/s, water balance " << budget << '\n';
    require(stage_error < (gpu ? 1e-4 : 1e-11), "symmetric split/rejoin stage");
    require(flow_error < (gpu ? 1e-3 : 1e-10), "symmetric split/rejoin discharge");
    require(budget < (gpu ? 2e-5 : 1e-12), "split/rejoin water balance");
}

void check_validation_and_port_errors(const std::filesystem::path& metallib, bool use_metal) {
    Options opts;
    opts.duration = 60.0;
    opts.sample_interval = 30.0;
    opts.cpu_threads = 1;

    Case junction_case;
    junction_case.cells = {
        {0.0, 10.0, 0.0, 100.0, 0.03, 100.0},
        {0.0, 10.0, 0.0, 100.0, 0.03, 100.0},
        {0.0, 10.0, 0.0, 25.0, 0.03, 25.0},
    };
    junction_case.initial = {{20.0, 0.0}, {20.0, 0.0}, {20.0, 0.0}};
    junction_case.links = {
        {port_bit | 0, port_bit | 1},
        {port_bit | 2, port_bit | 3},
        {port_bit | 4, port_bit | 5},
    };
    junction_case.ports = {
        {0, left_end}, {0, right_end},
        {1, left_end}, {1, right_end},
        {2, left_end}, {2, right_end},
    };
    junction_case.junctions = {{{1, 3, 4}}};
    junction_case.boundaries = {
        {0, wall_boundary, 0.0, 0.0, 0.0, 0.0},
        {2, wall_boundary, 0.0, 0.0, 0.0, 0.0},
        {5, wall_boundary, 0.0, 0.0, 0.0, 0.0},
    };

    bool rejected = false;
    try {
        validate(junction_case, opts);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "validate rejects unpropagated cross-junction cfl_dx");
    set_cfl_lengths(junction_case);
    require(junction_case.cells[0].cfl_dx == 25.0 && junction_case.cells[1].cfl_dx == 25.0 &&
            junction_case.cells[2].cfl_dx == 25.0, "cross-junction cfl_dx minimum");
    validate(junction_case, opts);

    const auto expect_port_error = [&](const Case& input, std::string_view label) {
        validate(input, opts);
        bool threw_cpu = false;
        try {
            solve_cpu(input, opts);
        } catch (const std::runtime_error& error) {
            threw_cpu = std::string_view(error.what()).find("boundary or junction flux") !=
                        std::string_view::npos;
        }
        require(threw_cpu, label);
        if (use_metal) {
            bool threw_metal = false;
            try {
                solve_metal(input, opts, metallib);
            } catch (const std::runtime_error& error) {
                threw_metal = std::string_view(error.what()).find("boundary or junction flux") !=
                              std::string_view::npos;
            }
            require(threw_metal, label);
        }
    };

    Case dry_stage = closed_reach(4, 50.0);
    dry_stage.initial = {{0.0, 0.0}, {2.0, 0.0}, {2.0, 0.0}, {2.0, 0.0}};
    dry_stage.boundaries[0] = {0, stage_boundary, 2.0, 0.0, 0.0, 0.0};
    expect_port_error(dry_stage, "dry stage boundary port error");

    Case dry_discharge = closed_reach(4, 50.0);
    dry_discharge.initial = {{0.0, 0.0}, {2.0, 0.0}, {2.0, 0.0}, {2.0, 0.0}};
    dry_discharge.boundaries[0] = {0, discharge_boundary, 1.0, 0.0, 0.0, 0.0};
    expect_port_error(dry_discharge, "dry discharge boundary port error");

    Case all_dry_stage = closed_reach(4, 50.0);
    all_dry_stage.boundaries[0] = {0, stage_boundary, 1.0, 0.0, 0.0, 0.0};
    expect_port_error(all_dry_stage, "all-dry boundary cannot swallow bad open-port flux");

    Case super_stage = closed_reach(4, 50.0);
    super_stage.initial.assign(4, {1.0, 5.0});
    super_stage.boundaries[0] = {0, stage_boundary, 1.0, 0.0, 0.0, 0.0};
    expect_port_error(super_stage, "supercritical stage boundary port error");

    Case super_discharge = closed_reach(4, 50.0);
    super_discharge.initial.assign(4, {1.0, 5.0});
    super_discharge.boundaries[0] = {0, discharge_boundary, 5.0, 0.0, 0.0, 0.0};
    expect_port_error(super_discharge, "supercritical discharge boundary port error");

    Case dry_junction = junction_case;
    dry_junction.initial[0] = {0.0, 0.0};
    expect_port_error(dry_junction, "dry junction port error");

    const auto expect_invalid_case = [&](const Case& bad, std::string_view label) {
        bool threw = false;
        try {
            validate(bad, opts);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, label);
    };

    Case bad_src_cell = closed_reach(4, 50.0);
    bad_src_cell.sources = {{4, 0, 1.0, 0.0, 0.0, 0.0, 1.0, 0, 0}};
    expect_invalid_case(bad_src_cell, "validate rejects out-of-range lateral source cell");

    Case bad_src_pulse = closed_reach(4, 50.0);
    bad_src_pulse.sources = {{0, 0, 0.0, 1.0, 0.0, 0.0, 1.0, 0, 0}};
    expect_invalid_case(bad_src_pulse, "validate rejects lateral pulse with zero duration");

    Case bad_src_series = closed_reach(4, 50.0);
    bad_src_series.boundary_samples = {{0.0, 1.0}, {30.0, 2.0}};
    bad_src_series.sources = {{0, 0, 0.0, 0.0, 0.0, 0.0, 1.0, 0, 2}};
    expect_invalid_case(bad_src_series, "validate rejects lateral series not covering duration");

    Case bad_storage_depth = closed_reach(4, 50.0);
    bad_storage_depth.cells[1].storage_depth = -0.1;
    expect_invalid_case(bad_storage_depth, "validate rejects negative storage_depth");

    Case bad_storage_slope = closed_reach(4, 50.0);
    bad_storage_slope.cells[2].storage_slope = -1.0;
    expect_invalid_case(bad_storage_slope, "validate rejects negative storage_slope");
}

void check_lateral_sources(const std::filesystem::path& metallib, bool use_metal, Scheme scheme) {
    Options opts;
    opts.duration = 600.0;
    opts.sample_interval = 60.0;
    opts.max_step = 2.0;
    opts.cpu_threads = 1;

    Case lat_case = closed_reach(64, 50.0);
    for (auto& cell : lat_case.cells) {
        cell.width = 10.0;
        cell.side_slope = 0.5;
        cell.manning = 0.03;
    }
    for (auto& state : lat_case.initial) {
        state.area = 25.0;
    }
    lat_case.boundary_samples = {{0.0, 0.0}, {120.0, 8.0}, {360.0, 4.0}, {600.0, 0.0}};
    lat_case.sources = {
        {10, 0, 0.0, 0.0, 0.0, 0.0, 1.5, 0, 4},
        {10, 0, 0.5, 3.0, 60.0, 300.0, 1.0, 0, 0},
        {20, 0, -0.5, -2.0, 90.0, 360.0, 1.0, 0, 0},
    };
    validate(lat_case, opts);

    const Result cpu = solve_cpu(lat_case, opts, scheme);
    const Result cpu_fp32 = solve_cpu_fp32(lat_case, opts, scheme);
    const double cpu_budget = mass_error(lat_case, cpu);
    const double fp32_budget = mass_error(lat_case, cpu_fp32);
    std::cout << "FP64 " << (scheme == Scheme::second_order ? "second-order" : "first-order")
              << " lateral inflow/diversion water balance " << cpu_budget << '\n';
    require(cpu_budget < 1e-12, "FP64 lateral inflow/diversion water balance");
    require(fp32_budget < 1e-5, "FP32 lateral inflow/diversion water balance");
    require(cpu.gross_boundary_volume > std::abs(cpu.boundary_volume),
            "lateral gross volume exceeds net volume with inflow and diversion");
    if (use_metal) {
        const Result gpu = solve_metal(lat_case, opts, metallib, scheme);
        const double gpu_budget = mass_error(lat_case, gpu);
        std::cout << "Metal " << (scheme == Scheme::second_order ? "second-order" : "first-order")
                  << " lateral inflow/diversion water balance " << gpu_budget << '\n';
        require(gpu_budget < 1e-5, "Metal lateral inflow/diversion water balance");
        require(std::abs(gpu.boundary_volume - cpu.boundary_volume)
                    / std::max(1.0, std::abs(cpu.boundary_volume)) < 1e-4,
                "Metal FP64 lateral volume agreement");
        compare_final_states(lat_case, gpu, cpu);
    }

    Case tank = closed_reach(20, 25.0);
    for (auto& cell : tank.cells) {
        cell.width = 10.0;
        cell.manning = 0.03;
    }
    for (auto& state : tank.initial) {
        state.area = 5.0;
    }
    for (Index i = 0; i < 20; ++i) {
        tank.sources.push_back({i, 0, -5.0, 0.0, 0.0, 120.0, 1.0, 0, 0});
    }
    Options drain_opts;
    drain_opts.duration = 120.0;
    drain_opts.sample_interval = 30.0;
    drain_opts.max_step = 2.0;
    drain_opts.cpu_threads = 1;
    validate(tank, drain_opts);

    const auto check_tank_dry = [&](const Result& res, bool fp32) {
        const double budget = mass_error(tank, res);
        for (const auto& st : res.final) {
            if (scheme == Scheme::first_order) {
                require(st.area == 0.0 && st.discharge == 0.0, "drained tank cell reaches exact zero");
            } else {
                require(st.area >= 0.0 && st.area < 1e-8 && st.discharge == 0.0,
                        "second-order drained tank cell decays below dry film");
            }
        }
        require(std::abs(res.boundary_volume - (-2500.0)) < (fp32 ? 1e-2 : 1e-6),
                "drained tank realized lateral sink volume");
        require(budget < (fp32 ? 1e-5 : 1e-12), "drained tank water balance");
    };
    check_tank_dry(solve_cpu(tank, drain_opts, scheme), false);
    check_tank_dry(solve_cpu_fp32(tank, drain_opts, scheme), true);
    if (use_metal) {
        check_tank_dry(solve_metal(tank, drain_opts, metallib, scheme), true);
    }

    Case partial_tank = closed_reach(20, 25.0);
    for (auto& cell : partial_tank.cells) {
        cell.width = 10.0;
        cell.manning = 0.03;
    }
    for (auto& state : partial_tank.initial) {
        state.area = 10.0;
    }
    for (Index i : {8u, 9u, 10u}) {
        partial_tank.sources.push_back({i, 0, -40.0, 0.0, 0.0, 120.0, 1.0, 0, 0});
    }
    validate(partial_tank, drain_opts);
    require(mass_error(partial_tank, solve_cpu(partial_tank, drain_opts, scheme)) < 1e-12,
            "FP64 localized strong sink water balance");
    require(mass_error(partial_tank, solve_cpu_fp32(partial_tank, drain_opts, scheme)) < 1e-5,
            "FP32 localized strong sink water balance");
    if (use_metal) {
        require(mass_error(partial_tank, solve_metal(partial_tank, drain_opts, metallib, scheme)) < 1e-5,
                "Metal localized strong sink water balance");
    }
}

void check_discordant_junction(const std::filesystem::path& metallib, bool use_metal) {
    Case closed;
    struct ReachSpec {
        Index count;
        double dx;
        double bed;
        double width;
    };
    const ReachSpec specs[3] = {
        {24, 40.0, 0.6, 8.0},
        {36, 25.0, 0.3, 14.0},
        {30, 50.0, 0.0, 22.0},
    };
    constexpr double initial_stage = 2.5;
    constexpr double side_slope = 0.5;
    constexpr double manning = 0.03;

    for (Index r = 0; r < 3; ++r) {
        const auto& spec = specs[r];
        const auto first = static_cast<Index>(closed.cells.size());
        const auto left_port = static_cast<Index>(closed.ports.size());
        closed.ports.push_back({first, left_end});
        closed.ports.push_back({first + spec.count - 1, right_end});
        const double h = initial_stage - spec.bed;
        const double a = h * (spec.width + side_slope * h);
        for (Index j = 0; j < spec.count; ++j) {
            const Index cell = first + j;
            closed.cells.push_back({spec.bed, spec.width, side_slope, spec.dx, manning, spec.dx});
            closed.initial.push_back({a, 0.0});
            closed.links.push_back({j == 0 ? port_bit | left_port : cell - 1,
                                    j + 1 == spec.count ? port_bit | (left_port + 1) : cell + 1});
        }
        closed.gauges.push_back(first + spec.count / 2);
    }
    closed.junctions.push_back({{1, 3, 4}});
    closed.boundaries = {
        {0, wall_boundary, 0.0, 0.0, 0.0, 0.0},
        {2, wall_boundary, 0.0, 0.0, 0.0, 0.0},
        {5, wall_boundary, 0.0, 0.0, 0.0, 0.0},
    };
    set_cfl_lengths(closed);
    require(closed.cells[23].cfl_dx == 25.0 && closed.cells[59].cfl_dx == 25.0 &&
            closed.cells[60].cfl_dx == 25.0, "discordant junction cross-reach cfl_dx");

    Options opts;
    opts.duration = 600.0;
    opts.sample_interval = 120.0;
    opts.cpu_threads = 1;
    validate(closed, opts);

    auto check_still = [&](const Result& result, bool gpu) {
        double stage_drift = 0.0;
        for (std::size_t i = 0; i < closed.cells.size(); ++i) {
            stage_drift = std::max(stage_drift, std::abs(stage(closed.cells[i], result.final[i]) - initial_stage));
        }
        const double budget = mass_error(closed, result);
        std::cout << (gpu ? "Metal" : "FP64") << " discordant junction still-water drift "
                  << stage_drift << " m, water balance " << budget << '\n';
        require(stage_drift < (gpu ? 2e-5 : 1e-12), "discordant junction lake at rest stage");
        require(budget < (gpu ? 1e-6 : 1e-12), "discordant junction lake at rest water balance");
    };

    check_still(solve_cpu(closed, opts), false);
    if (use_metal) {
        check_still(solve_metal(closed, opts, metallib), true);
    }

    Case forced = closed;
    forced.boundaries = {
        {0, discharge_boundary, 0.0, 8.0, 60.0, 300.0},
        {2, discharge_boundary, 0.0, 12.0, 120.0, 360.0},
        {5, stage_boundary, initial_stage, 0.4, 30.0, 420.0},
    };
    validate(forced, opts);

    auto check_forced = [&](const Result& result, bool gpu) {
        const double budget = mass_error(forced, result);
        std::cout << (gpu ? "Metal" : "FP64") << " discordant junction forced water balance "
                  << budget << '\n';
        require(result.gross_boundary_volume > 0.0, "discordant junction nonzero boundary exchange");
        require(budget < (gpu ? 2e-5 : 1e-12), "discordant junction forced water balance");
    };

    check_forced(solve_cpu(forced, opts), false);
    if (use_metal) {
        check_forced(solve_metal(forced, opts, metallib), true);
    }
}

void check_steady_manning(const std::filesystem::path& metallib, bool use_metal, Scheme scheme) {
    constexpr Index count = 50;
    constexpr double dx = 25.0;
    constexpr double width = 12.0;
    constexpr double side_slope = 0.5;
    constexpr double manning = 0.030;
    constexpr double slope = 5e-4;
    constexpr double normal_depth = 2.0;

    const double a0 = normal_depth * (width + side_slope * normal_depth);
    const double perimeter = width + 2.0 * normal_depth * std::sqrt(1.0 + side_slope * side_slope);
    const double q0 = a0 * std::pow(a0 / perimeter, 2.0 / 3.0) * std::sqrt(slope) / manning;

    Case input;
    input.cells.reserve(count);
    input.initial.reserve(count);
    input.links.reserve(count);
    for (Index i = 0; i < count; ++i) {
        const double bed = slope * (count - (static_cast<double>(i) + 0.5)) * dx;
        input.cells.push_back({bed, width, side_slope, dx, manning, dx});
        input.initial.push_back({a0, q0});
        input.links.push_back({i == 0 ? port_bit : i - 1,
                               i + 1 == count ? port_bit | 1 : i + 1});
    }
    input.ports = {{0, left_end}, {count - 1, right_end}};
    input.boundaries = {
        {0, discharge_boundary, q0, 0.0, 0.0, 0.0},
        {1, stage_boundary, normal_depth, 0.0, 0.0, 0.0},
    };
    input.gauges = {count / 2};

    Options opts;
    opts.duration = 600.0;
    opts.sample_interval = 120.0;
    opts.cpu_threads = 1;
    validate(input, opts);

    const auto check = [&](const Result& result, bool gpu) {
        const double budget = mass_error(input, result);
        double depth_error = 0.0;
        double q_error = 0.0;
        for (std::size_t i = 0; i < input.cells.size(); ++i) {
            const double h = stage(input.cells[i], result.final[i]) - input.cells[i].bed;
            depth_error = std::max(depth_error, std::abs(h - normal_depth));
            q_error = std::max(q_error, std::abs(result.final[i].discharge - q0));
        }
        std::cout << (gpu ? "Metal" : "FP64") << ' '
                  << (scheme == Scheme::second_order ? "second-order" : "first-order")
                  << " steady Manning max depth drift " << depth_error
                  << " m, max |dQ| " << q_error << " m3/s, water balance " << budget << '\n';
        require(budget < (gpu ? 2e-5 : 1e-12), "steady Manning water balance");
        require(depth_error < (scheme == Scheme::second_order ? 0.002 : 0.015),
                "steady Manning depth preservation");
    };

    check(solve_cpu(input, opts, scheme), false);
    if (use_metal) {
        check(solve_metal(input, opts, metallib, scheme), true);
    }
}

void check_compound_storage(const std::filesystem::path& metallib, bool use_metal, Scheme scheme) {
    Options lake_opts;
    lake_opts.duration = 600.0;
    lake_opts.sample_interval = 120.0;
    lake_opts.cpu_threads = 1;

    Case compound_lake = lake_at_rest();
    for (Index i = 0; i < compound_lake.cells.size(); ++i) {
        Cell<double>& cell = compound_lake.cells[i];
        cell.storage_depth = 0.25 + 0.15 * std::sin(0.19 * i);
        cell.storage_slope = (i % 3 == 0) ? 0.0 : (8.0 + 4.0 * std::cos(0.11 * i));
        const double h = std::max(0.0, 1.9 - cell.bed);
        const double over = std::max(0.0, h - cell.storage_depth);
        compound_lake.initial[i].area =
            h * (cell.width + cell.side_slope * h) + cell.storage_slope * over * over;
    }
    validate(compound_lake, lake_opts);
    check_lake(compound_lake, solve_cpu(compound_lake, lake_opts, scheme), false);
    if (use_metal) {
        check_lake(compound_lake, solve_metal(compound_lake, lake_opts, metallib, scheme), true);
    }

    constexpr Index count = 40;
    constexpr double dx = 100.0;
    constexpr double width = 20.0;
    constexpr double side_slope = 1.0;
    constexpr double manning = 0.030;
    constexpr double slope = 4e-4;
    constexpr double base_depth = 1.5;
    const double a0 = base_depth * (width + side_slope * base_depth);
    const double perim0 = width + 2.0 * base_depth * std::hypot(1.0, side_slope);
    const double q0 = a0 * std::pow(a0 / perim0, 2.0 / 3.0) * std::sqrt(slope) / manning;

    auto make_flood_case = [&](double stor_slope) {
        Case c;
        c.cells.reserve(count);
        c.initial.reserve(count);
        c.links.reserve(count);
        for (Index i = 0; i < count; ++i) {
            const double bed = slope * (count - (static_cast<double>(i) + 0.5)) * dx;
            c.cells.push_back({bed, width, side_slope, dx, manning, dx, 1.55, stor_slope});
            c.initial.push_back({a0, q0});
            c.links.push_back({i == 0 ? port_bit : i - 1,
                               i + 1 == count ? port_bit | 1 : i + 1});
        }
        c.ports = {{0, left_end}, {count - 1, right_end}};
        c.boundaries = {
            {0, discharge_boundary, q0, 3.0 * q0, 60.0, 900.0},
            {1, stage_boundary, base_depth + 0.5 * slope * dx, 0.0, 0.0, 0.0},
        };
        c.gauges = {32};
        return c;
    };

    Options flood_opts;
    flood_opts.duration = 7200.0;
    flood_opts.sample_interval = 30.0;
    flood_opts.cpu_threads = 1;

    const Case base_case = make_flood_case(0.0);
    const Case stor_case = make_flood_case(45.0);
    validate(base_case, flood_opts);
    validate(stor_case, flood_opts);

    const Result cpu_base = solve_cpu(base_case, flood_opts, scheme);
    const Result cpu_stor = solve_cpu(stor_case, flood_opts, scheme);
    require(mass_error(stor_case, cpu_stor) < 1e-12, "FP64 compound storage flood water balance");

    double peak_base = 0.0;
    double peak_stor = 0.0;
    for (const auto& s : cpu_base.samples) peak_base = std::max(peak_base, s.discharge);
    for (const auto& s : cpu_stor.samples) peak_stor = std::max(peak_stor, s.discharge);
    require(peak_stor < 0.85 * peak_base, "compound dead storage attenuates downstream flood peak");

    if (use_metal) {
        const Result gpu_stor = solve_metal(stor_case, flood_opts, metallib, scheme);
        require(mass_error(stor_case, gpu_stor) < 2e-5, "Metal compound storage flood water balance");
        compare_final_states(stor_case, gpu_stor, cpu_stor);
    }
}

} // namespace

void verify(const std::filesystem::path& metallib, bool use_metal) {
    check_validation_and_port_errors(metallib, use_metal);
    check_discordant_junction(metallib, use_metal);
    check_steady_manning(metallib, use_metal, Scheme::first_order);
    check_compound_storage(metallib, use_metal, Scheme::first_order);
    check_lateral_sources(metallib, use_metal, Scheme::first_order);
    Options options;
    options.cpu_threads = 1;
    const Case inflow = sampled_inflow();
    Options forcing_options = options;
    forcing_options.duration = 600.0;
    forcing_options.sample_interval = 30.0;
    forcing_options.max_step = 1.0;
    validate(inflow, forcing_options);
    check_sampled_inflow(inflow, solve_cpu(inflow, forcing_options), false);
    if (use_metal) {
        check_sampled_inflow(inflow, solve_metal(inflow, forcing_options, metallib), true);
    }

    options.duration = 1'200.0;
    options.sample_interval = 120.0;
    const Case lake = lake_at_rest();
    validate(lake, options);
    check_lake(lake, solve_cpu(lake, options), false);
    if (use_metal) {
        check_lake(lake, solve_metal(lake, options, metallib), true);
    }

    Case dam = closed_reach(4800, 1.0 / 12.0);
    for (std::size_t i = 0; i < dam.cells.size() / 2; ++i) {
        dam.initial[i].area = 1.0;
    }
    options.duration = 15.0;
    options.sample_interval = 5.0;
    validate(dam, options);
    check_ritter(dam, solve_cpu(dam, options), options.duration, false);
    if (use_metal) {
        check_ritter(dam, solve_metal(dam, options, metallib), options.duration, true);
    }

    options.duration = 12.0 * 3600.0;
    options.sample_interval = 120.0;
    const Case network = refine(make_network(768, 149, options.duration));
    const std::size_t arrival_frames = static_cast<std::size_t>(0.40 * options.duration
                                                               / options.sample_interval) + 1;
    validate(network, options);
    const Result cpu = solve_cpu(network, options);
    Case control = network;
    control.boundaries.back().amplitude = 0.0;
    validate(control, options);
    const Result cpu_control = solve_cpu(control, options);
    check_backwater(network, cpu, cpu_control, false);

    const Case refined = refine(network);
    validate(refined, options);
    const Result cpu_refined = solve_cpu(refined, options);
    require(mass_error(refined, cpu_refined) < 1e-12, "refined network water balance");
    const HydrographErrors grid_error = compare_hydrographs(cpu, cpu_refined, network.gauges.size(),
                                                           arrival_frames);
    report_comparison("FP64 network against 3x spatial refinement", grid_error);
    require(grid_error.stage < 0.45 && grid_error.peak_stage < 0.25, "network stage under grid refinement");
    require(grid_error.discharge < 0.25 && grid_error.peak_discharge < 0.15, "network discharge under grid refinement");
    require(grid_error.arrival <= 5, "network flood arrival under grid refinement");

    if (use_metal) {
        const Result gpu = solve_metal(network, options, metallib);
        const Result gpu_control = solve_metal(control, options, metallib);
        check_backwater(network, gpu, gpu_control, true);
        const HydrographErrors gpu_error = compare_hydrographs(gpu, cpu, network.gauges.size(),
                                                              arrival_frames);
        report_comparison("Metal network against same-grid FP64", gpu_error);
        require(gpu_error.stage < 0.02 && gpu_error.peak_stage < 0.01, "Metal FP64 network stage agreement");
        require(gpu_error.discharge < 0.01 && gpu_error.peak_discharge < 0.005, "Metal FP64 network discharge agreement");
        require(gpu_error.arrival <= 1, "Metal FP64 network flood arrival agreement");
        compare_final_states(network, gpu, cpu);
    }

    const Case loop = make_split_rejoin(480, 149, options.duration);
    validate(loop, options);
    const Result cpu_loop = solve_cpu(loop, options);
    check_split(loop, cpu_loop, false);
    if (use_metal) {
        // Reverse cell storage to force the general-link kernel path. An odd
        // command batch also exercises both final state-buffer parities.
        const Case reversed = reverse_storage(loop);
        options.batch_steps = 17;
        validate(reversed, options);
        auto gpu = solve_metal(reversed, options, metallib);
        check_split(reversed, gpu, true);
        std::reverse(gpu.final.begin(), gpu.final.end());
        compare_final_states(loop, gpu, cpu_loop);
    }
}

void verify_second_order(const std::filesystem::path& metallib, bool use_metal) {
    Options options;
    options.duration = 1'200.0;
    options.sample_interval = 120.0;
    const Case lake = lake_at_rest();
    validate(lake, options);
    check_lake(lake, solve_cpu(lake, options, Scheme::second_order), false);
    if (use_metal) {
        check_lake(lake, solve_metal(lake, options, metallib, Scheme::second_order), true);
    }

    const Case inflow = sampled_inflow();
    options.duration = 600.0;
    options.sample_interval = 30.0;
    options.max_step = 1.0;
    validate(inflow, options);
    check_sampled_inflow(inflow, solve_cpu(inflow, options, Scheme::second_order), false);
    if (use_metal) {
        check_sampled_inflow(inflow, solve_metal(inflow, options, metallib, Scheme::second_order), true);
    }

    Case dam = closed_reach(4800, 1.0 / 12.0);
    for (std::size_t i = 0; i < dam.cells.size() / 2; ++i) {
        dam.initial[i].area = 1.0;
    }
    options.duration = 15.0;
    options.sample_interval = 5.0;
    options.max_step = Options{}.max_step;
    validate(dam, options);
    check_ritter(dam, solve_cpu(dam, options, Scheme::second_order), options.duration, false);
    if (use_metal) {
        check_ritter(dam, solve_metal(dam, options, metallib, Scheme::second_order), options.duration, true);
    }

    check_steady_manning(metallib, use_metal, Scheme::second_order);
    check_compound_storage(metallib, use_metal, Scheme::second_order);
    check_lateral_sources(metallib, use_metal, Scheme::second_order);

    options.duration = 12.0 * 3600.0;
    options.sample_interval = 120.0;
    const Case loop = make_split_rejoin(480, 149, options.duration);
    const Case reversed = reverse_storage(loop);
    Options reversed_options = options;
    reversed_options.batch_steps = 17; // An odd batch also exercises both final state-buffer parities.
    validate(loop, options);
    validate(reversed, reversed_options);

    const auto check_loop = [&](const Result& forward, Result backward, bool gpu) {
        check_split(reversed, backward, gpu);
        double minimum_outlet_flow = 0.0;
        for (std::size_t i = reversed.gauges.size() - 1; i < backward.samples.size();
             i += reversed.gauges.size()) {
            minimum_outlet_flow = std::min(minimum_outlet_flow, backward.samples[i].discharge);
        }
        require(minimum_outlet_flow < -0.10 * loop.initial[loop.gauges.back()].discharge,
                "signed outlet flow reversal with a split and rejoin");

        std::reverse(backward.final.begin(), backward.final.end());
        require(forward.steps == backward.steps &&
                forward.boundary_volume == backward.boundary_volume &&
                forward.gross_boundary_volume == backward.gross_boundary_volume,
                "second-order storage and batch invariance of clock and budget");
        require(std::equal(forward.final.begin(), forward.final.end(), backward.final.begin(),
                           backward.final.end(), [](const auto& a, const auto& b) {
                               return a.area == b.area && a.discharge == b.discharge;
                           }), "second-order storage invariance of final state");
        require(std::equal(forward.samples.begin(), forward.samples.end(), backward.samples.begin(),
                           backward.samples.end(), [](const auto& a, const auto& b) {
                               return a.stage == b.stage && a.discharge == b.discharge;
                           }), "second-order storage invariance of gauge outputs");
        std::cout << (gpu ? "Metal" : "FP64")
                  << " MUSCL split/rejoin storage and batch invariant, min outlet Q "
                  << minimum_outlet_flow << " m3/s\n";
    };

    const Result cpu_forward = solve_cpu(loop, options, Scheme::second_order);
    check_loop(cpu_forward, solve_cpu(reversed, reversed_options, Scheme::second_order), false);
    if (use_metal) {
        const Result gpu_forward = solve_metal(loop, options, metallib, Scheme::second_order);
        check_loop(gpu_forward, solve_metal(reversed, reversed_options, metallib, Scheme::second_order), true);
        compare_final_states(loop, gpu_forward, cpu_forward);
    }
}

} // namespace hydro

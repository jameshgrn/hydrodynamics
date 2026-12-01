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
    // Independent stable inversion of the trapezoidal cross-section formula.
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
            if (j == 0 && !(left & port_bit)) {
                cell.cfl_dx = std::min(cell.cfl_dx, coarse.cells[left].dx / factor);
            }
            if (j + 1 == factor && !(right & port_bit)) {
                cell.cfl_dx = std::min(cell.cfl_dx, coarse.cells[right].dx / factor);
            }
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

} // namespace

void verify(const std::filesystem::path& metallib, bool use_metal) {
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

void verify_second_order(const std::filesystem::path& metallib) {
    Options options;
    options.duration = 1'200.0;
    options.sample_interval = 120.0;
    const auto run = [&](const Case& input) {
        validate(input, options);
        return solve_metal(input, options, metallib, MetalScheme::second_order);
    };
    const Case lake = lake_at_rest();
    check_lake(lake, run(lake), true);

    const Case inflow = sampled_inflow();
    options.duration = 600.0;
    options.sample_interval = 30.0;
    options.max_step = 1.0;
    check_sampled_inflow(inflow, run(inflow), true);

    Case dam = closed_reach(4800, 1.0 / 12.0);
    for (std::size_t i = 0; i < dam.cells.size() / 2; ++i) {
        dam.initial[i].area = 1.0;
    }
    options.duration = 15.0;
    options.sample_interval = 5.0;
    options.max_step = Options{}.max_step;
    check_ritter(dam, run(dam), options.duration, true);

    options.duration = 12.0 * 3600.0;
    options.sample_interval = 120.0;
    const Case loop = make_split_rejoin(480, 149, options.duration);
    const Result forward = run(loop);
    options.batch_steps = 17; // An odd batch also exercises both final state-buffer parities.
    const Case reversed = reverse_storage(loop);
    Result backward = run(reversed);
    check_split(reversed, backward, true);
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
    std::cout << "MUSCL split/rejoin storage and batch invariant, min outlet Q "
              << minimum_outlet_flow << " m3/s\n";
}

} // namespace hydro

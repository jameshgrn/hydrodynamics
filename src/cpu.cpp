#include "hydro/model.hpp"
#include "hydro/physics.hpp"

#include <dispatch/dispatch.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <thread>
#include <type_traits>

namespace hydro {
namespace {

template<class Function>
void run_tiles(std::size_t count, Function function) {
    if (count == 1) {
        function(0);
        return;
    }
    dispatch_apply_f(count, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                     &function, [](void* context, std::size_t tile) {
                         (*static_cast<Function*>(context))(tile);
                     });
}

bool is_port(Index link) { return (link & port_bit) != 0; }

template<class T>
void sample(const Case& input, const std::vector<Cell<T>>& cells,
            const std::vector<State<T>>& state, Result& output) {
    for (const Index i : input.gauges) {
        output.samples.push_back({cells[i].bed + depth(cells[i], state[i].area),
                                  state[i].discharge});
    }
}

template<class T>
Result solve(const Case& input, const Options& options, const std::vector<Cell<T>>& cells,
             std::vector<State<T>> current, const std::vector<Boundary<T>>& boundaries,
             const std::vector<BoundarySample<T>>& boundary_samples) {
    const auto times = sample_times(options);
    const auto count = cells.size();
    const auto requested = options.cpu_threads == 0 ? std::thread::hardware_concurrency() :
                                                      options.cpu_threads;
    // Small networks run inline to keep dispatch overhead out of the time loop.
    const std::size_t tiles = std::min<std::size_t>(std::max(1u, requested),
                                                   (count + 1023) / 1024);
    std::vector<State<T>> next(count);
    std::vector<InterfaceFlux<T>> faces(count); // Each cell owns its right face.
    std::vector<PortFlux<T>> ports(input.ports.size());
    std::vector<T> max_rates(tiles);
    std::vector<std::size_t> invalid_cells(tiles, count);

    Result output;
    output.device = (std::is_same_v<T, double> ? "CPU FP64 (" : "CPU FP32 (") +
                    std::to_string(tiles) + " tiles)";
    output.samples.reserve(times.size() * input.gauges.size());
    sample(input, cells, current, output);

    double time = 0;
    for (std::size_t frame = 1; frame < times.size(); ++frame) {
        const double target = times[frame];
        while (time < target) {
            run_tiles(tiles, [&](std::size_t tile) {
                const auto begin = tile * count / tiles;
                const auto end = (tile + 1) * count / tiles;
                T max_rate = 0;
                Index cached_index = port_bit;
                detail::Water<T> cached_water{};
                for (auto i = begin; i < end; ++i) {
                    const auto& cell = cells[i];
                    const auto water = i == cached_index ? cached_water : detail::water(cell, current[i]);
                    max_rate = std::max(max_rate, detail::rate(cell, water));
                    const Index right = input.links[i].right;
                    if (!is_port(right)) {
                        const auto& neighbor = cells[right];
                        cached_water = detail::water(neighbor, current[right]);
                        faces[i] = detail::reconstructed_flux(cell, water, neighbor, cached_water);
                    }
                    cached_index = right;
                }
                max_rates[tile] = max_rate;

                const auto boundary_count = boundaries.size();
                for (auto i = tile * boundary_count / tiles;
                     i < (tile + 1) * boundary_count / tiles; ++i) {
                    const auto boundary = boundaries[i];
                    const auto port = input.ports[boundary.port];
                    ports[boundary.port] = boundary_flux(cells[port.cell], current[port.cell],
                        port, boundary, static_cast<T>(time), boundary_samples.data());
                }

                const auto junction_count = input.junctions.size();
                for (auto i = tile * junction_count / tiles;
                     i < (tile + 1) * junction_count / tiles; ++i) {
                    const auto junction = input.junctions[i];
                    const auto first = input.ports[junction.ports[0]];
                    const auto second = input.ports[junction.ports[1]];
                    const auto third = input.ports[junction.ports[2]];
                    const auto flux = junction_flux(cells[first.cell], current[first.cell], first,
                                                    cells[second.cell], current[second.cell], second,
                                                    cells[third.cell], current[third.cell], third);
                    ports[junction.ports[0]] = flux.first;
                    ports[junction.ports[1]] = flux.second;
                    ports[junction.ports[2]] = flux.third;
                }
            });

            const double max_rate = *std::max_element(max_rates.begin(), max_rates.end());
            const double remaining = target - time;
            double dt = std::min(remaining, options.max_step);
            if (max_rate > 0) {
                dt = std::min(dt, options.cfl / max_rate);
            }
            if (!(dt > 0 && time + dt > time)) {
                throw std::runtime_error("CPU time step underflow at t=" + std::to_string(time));
            }
            const T state_dt = static_cast<T>(dt);

            run_tiles(tiles, [&](std::size_t tile) {
                const auto begin = tile * count / tiles;
                const auto end = (tile + 1) * count / tiles;
                for (auto i = begin; i < end; ++i) {
                    const auto links = input.links[i];
                    const auto left = is_port(links.left) ? ports[links.left & ~port_bit] :
                        PortFlux<T>{faces[links.left].mass, faces[links.left].right_momentum};
                    const auto right = is_port(links.right) ? ports[links.right & ~port_bit] :
                        PortFlux<T>{faces[i].mass, faces[i].left_momentum};
                    const auto updated = advance(cells[i], current[i], left, right, state_dt);
                    if (!(updated.area >= 0 && std::isfinite(updated.area) &&
                          std::isfinite(updated.discharge))) {
                        invalid_cells[tile] = i;
                        return;
                    }
                    next[i] = updated;
                }
            });
            const auto invalid = *std::min_element(invalid_cells.begin(), invalid_cells.end());
            if (invalid != count) {
                throw std::runtime_error("Invalid CPU state at cell " + std::to_string(invalid) +
                                         ", t=" + std::to_string(time + dt));
            }

            double inward = 0;
            double gross = 0;
            for (const auto& boundary : input.boundaries) {
                const auto mass = ports[boundary.port].mass;
                inward += input.ports[boundary.port].end == left_end ? mass : -mass;
                gross += std::abs(mass);
            }
            output.boundary_volume += state_dt * inward;
            output.gross_boundary_volume += state_dt * gross;

            time = dt == remaining ? target : time + dt;
            ++output.steps;
            current.swap(next);
        }
        sample(input, cells, current, output);
    }

    if constexpr (std::is_same_v<T, double>) {
        output.final = std::move(current);
    } else {
        output.final.reserve(count);
        for (const auto state : current) output.final.push_back({state.area, state.discharge});
    }
    return output;
}

} // namespace

Result solve_cpu(const Case& input, const Options& options) {
    return solve(input, options, input.cells, input.initial, input.boundaries, input.boundary_samples);
}

Result solve_cpu_fp32(const Case& input, const Options& options) {
    std::vector<Cell<float>> cells;
    std::vector<State<float>> initial;
    std::vector<Boundary<float>> boundaries;
    std::vector<BoundarySample<float>> samples;
    cells.reserve(input.cells.size());
    initial.reserve(input.initial.size());
    boundaries.reserve(input.boundaries.size());
    for (const auto cell : input.cells) {
        cells.emplace_back(cell.bed, cell.width, cell.side_slope, cell.dx, cell.manning, cell.cfl_dx);
    }
    for (const auto state : input.initial) initial.emplace_back(state.area, state.discharge);
    for (const auto bc : input.boundaries) {
        boundaries.emplace_back(bc.port, bc.kind, bc.base, bc.amplitude, bc.start, bc.duration,
                                bc.first_sample, bc.sample_count);
    }
    samples.reserve(input.boundary_samples.size());
    for (const auto point : input.boundary_samples) {
        const BoundarySample<float> sample{static_cast<float>(point.time), static_cast<float>(point.value)};
        if (!std::isfinite(sample.time) || !std::isfinite(sample.value)) {
            throw std::invalid_argument("boundary series exceeds FP32 range");
        }
        samples.push_back(sample);
    }
    for (const auto bc : boundaries) {
        for (Index j = 1; j < bc.sample_count; ++j) {
            const Index i = bc.first_sample + j;
            if (!(samples[i].time > samples[i - 1].time)) {
                throw std::invalid_argument("boundary series times are indistinguishable in FP32");
            }
        }
    }
    return solve(input, options, cells, std::move(initial), boundaries, samples);
}

} // namespace hydro

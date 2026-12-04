#include "hydro/model.hpp"
#include "hydro/muscl.hpp"
#include "hydro/physics.hpp"

#include <dispatch/dispatch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>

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
std::pair<State<T>, T> advance_inviscid_lateral(const Cell<T>& cell, State<T> state,
                                                PortFlux<T> left, PortFlux<T> right,
                                                T q_lat, T dt) {
    const T ratio = dt / cell.dx;
    const T delta_a_face = ratio * (left.mass - right.mass);
    const T delta_q_face = ratio * (left.momentum - right.momentum);
    const T u = detail::water(cell, state).u;
    const T a_avail = std::max(T(0), state.area + delta_a_face);
    const auto lat = detail::resolve_lateral(cell, u, a_avail, q_lat, dt);
    const T a = lat.clamped_to_dry ? T(0) : (state.area + delta_a_face + lat.delta_area);
    T q = state.discharge + delta_q_face + lat.delta_discharge;
    if (a >= T(0) && a <= area(cell, detail::dry_depth<T>())) {
        q = T(0);
    }
    return {{a, q}, lat.volume};
}

template<class T>
Result solve(const Case& input, const Options& options, Scheme scheme,
             const std::vector<Cell<T>>& cells, std::vector<State<T>> current,
             const std::vector<Boundary<T>>& boundaries,
             const std::vector<BoundarySample<T>>& boundary_samples,
             const std::vector<LateralSource<T>>& sources) {
    const auto times = sample_times(options);
    const auto count = cells.size();
    const bool second_order = scheme == Scheme::second_order;
    const double effective_cfl = second_order ? std::min(options.cfl, 0.40) : options.cfl;
    const auto requested = options.cpu_threads == 0 ? std::thread::hardware_concurrency() :
                                                      options.cpu_threads;
    // Small networks run inline to keep dispatch overhead out of the time loop.
    const std::size_t tiles = std::min<std::size_t>(std::max(1u, requested),
                                                   (count + 1023) / 1024);
    std::vector<State<T>> next(count);
    std::vector<InterfaceFlux<T>> faces(count); // Each cell owns its right face.
    std::vector<PortFlux<T>> ports(input.ports.size());
    std::vector<State<T>> stage;
    std::vector<RKCarry<T>> carries;
    std::vector<CellReconstruction<T>> reconstructions;
    if (second_order) {
        stage.resize(count);
        carries.resize(count);
        reconstructions.resize(count);
    }
    std::vector<std::uint32_t> source_bits;
    std::vector<SourceSpan> source_spans;
    std::vector<LateralSource<T>> sorted_sources;
    if (!sources.empty()) {
        source_bits.assign((count + 31) / 32, 0);
        source_spans.assign(count, {0, 0, 0});
        for (const auto& src : sources) {
            source_spans[src.cell].count += 1;
            source_bits[src.cell >> 5] |= (1u << (src.cell & 31u));
        }
        Index offset = 0;
        Index active_source_cells = 0;
        for (std::size_t c = 0; c < count; ++c) {
            if (source_spans[c].count != 0) {
                source_spans[c].first = offset;
                source_spans[c].volume_slot = active_source_cells++;
                offset += source_spans[c].count;
                source_spans[c].count = 0;
            }
        }
        sorted_sources.resize(sources.size());
        for (const auto& src : sources) {
            auto& span = source_spans[src.cell];
            sorted_sources[span.first + span.count] = src;
            span.count += 1;
        }
    }
    std::vector<double> tile_lat_net(tiles, 0.0);
    std::vector<double> tile_lat_gross(tiles, 0.0);
    std::vector<T> max_rates(tiles);
    std::vector<std::size_t> invalid_cells(tiles, count);
    std::vector<unsigned char> invalid_ports(tiles, 0);
    std::vector<unsigned char> invalid_rk_cells(second_order ? tiles : 0, 0);

    Result output;
    output.device = (std::is_same_v<T, double> ? "CPU FP64 (" : "CPU FP32 (") +
                    std::to_string(tiles) + " tiles)";
    if (second_order) {
        output.device += " (MUSCL SSPRK2)";
    }
    output.samples.reserve(times.size() * input.gauges.size());
    sample(input, cells, current, output);

    const auto is_finite_flux = [](PortFlux<T> flux) {
        return std::isfinite(flux.mass) && std::isfinite(flux.momentum);
    };

    const auto throw_flux_failure = [&](const std::vector<State<T>>& state_in,
                                        double failure_time) -> void {
        std::vector<State<double>> state_double;
        const std::vector<State<double>>* state_ptr = nullptr;
        if constexpr (std::is_same_v<T, double>) {
            state_ptr = &state_in;
        } else {
            state_double.reserve(state_in.size());
            for (const auto& s : state_in) {
                state_double.push_back({static_cast<double>(s.area),
                                        static_cast<double>(s.discharge)});
            }
            state_ptr = &state_double;
        }
        throw std::runtime_error(
            "CPU solver found an unsupported or nonfinite boundary or junction flux (" +
            describe_flux_failure(input, *state_ptr, failure_time) + ")");
    };

    const auto cell_fluxes = [&](std::size_t i) -> std::pair<PortFlux<T>, PortFlux<T>> {
        const auto links = input.links[i];
        const auto left = is_port(links.left) ? ports[links.left & ~port_bit] :
            PortFlux<T>{faces[links.left].mass, faces[links.left].right_momentum};
        const auto right = is_port(links.right) ? ports[links.right & ~port_bit] :
            PortFlux<T>{faces[i].mass, faces[i].left_momentum};
        return {left, right};
    };

    const auto has_source = [&](std::size_t cell_idx) -> bool {
        return !sorted_sources.empty() &&
               (source_bits[cell_idx >> 5] & (1u << (cell_idx & 31u))) != 0u;
    };

    const auto cell_lateral_q = [&](std::size_t cell_idx, T forcing_time) -> T {
        if (!has_source(cell_idx)) {
            return T(0);
        }
        const auto span = source_spans[cell_idx];
        T q_lat = T(0);
        for (Index k = 0; k < span.count; ++k) {
            q_lat += detail::lateral_discharge(sorted_sources[span.first + k], forcing_time,
                                               boundary_samples.data());
        }
        return q_lat;
    };

    const auto accumulate_volumes = [&](double weight) {
        double inward = 0;
        double gross = 0;
        for (const auto& boundary : input.boundaries) {
            const auto mass = ports[boundary.port].mass;
            inward += input.ports[boundary.port].end == left_end ? mass : -mass;
            gross += std::abs(mass);
        }
        output.boundary_volume += weight * inward;
        output.gross_boundary_volume += weight * gross;
    };

    const auto choose_dt = [&](double time, double target) -> double {
        const double max_rate = *std::max_element(max_rates.begin(), max_rates.end());
        const double remaining = target - time;
        double dt = std::min(remaining, options.max_step);
        if (max_rate > 0) {
            dt = std::min(dt, effective_cfl / max_rate);
        }
        if (!(dt > 0 && time + dt > time)) {
            throw std::runtime_error("CPU time step underflow at t=" + std::to_string(time));
        }
        return dt;
    };

    const auto compute_reconstructions = [&](const std::vector<State<T>>& state_in) {
        run_tiles(tiles, [&](std::size_t tile) {
            const auto begin = tile * count / tiles;
            const auto end = (tile + 1) * count / tiles;
            for (auto i = begin; i < end; ++i) {
                const auto link = input.links[i];
                const bool has_left = !is_port(link.left);
                const bool has_right = !is_port(link.right);
                const auto& cell = cells[i];
                const auto state = state_in[i];
                reconstructions[i] = reconstruct_cell(
                    cell, state,
                    has_left, has_left ? cells[link.left] : cell,
                    has_left ? state_in[link.left] : state,
                    has_right, has_right ? cells[link.right] : cell,
                    has_right ? state_in[link.right] : state);
            }
        });
    };

    const auto compute_muscl_fluxes = [&](const std::vector<State<T>>& state_in,
                                            T forcing_time, double forcing_time_d, T state_dt) {
        std::fill(invalid_ports.begin(), invalid_ports.end(), 0);
        run_tiles(tiles, [&](std::size_t tile) {
            const auto begin = tile * count / tiles;
            const auto end = (tile + 1) * count / tiles;
            for (auto i = begin; i < end; ++i) {
                const Index right = input.links[i].right;
                if (!is_port(right)) {
                    faces[i] = muscl_flux(reconstructions[i].right, reconstructions[right].left);
                }
            }

            const auto boundary_count = boundaries.size();
            for (auto i = tile * boundary_count / tiles;
                 i < (tile + 1) * boundary_count / tiles; ++i) {
                const auto boundary = boundaries[i];
                const auto port = input.ports[boundary.port];
                const auto face = endpoint_face(port, reconstructions[port.cell]);
                auto flux = boundary_flux(face_geometry(face), face_state(face), port,
                                          boundary, forcing_time, boundary_samples.data());
                flux.momentum += face.pressure_correction;
                if (!is_finite_flux(flux)) {
                    invalid_ports[tile] = 1;
                }
                ports[boundary.port] = flux;
            }

            const auto junction_count = input.junctions.size();
            for (auto i = tile * junction_count / tiles;
                 i < (tile + 1) * junction_count / tiles; ++i) {
                const auto junction = input.junctions[i];
                const auto first = input.ports[junction.ports[0]];
                const auto second = input.ports[junction.ports[1]];
                const auto third = input.ports[junction.ports[2]];
                const auto f1 = endpoint_face(first, reconstructions[first.cell]);
                const auto f2 = endpoint_face(second, reconstructions[second.cell]);
                const auto f3 = endpoint_face(third, reconstructions[third.cell]);
                auto flux = junction_flux(face_geometry(f1), face_state(f1), first,
                                          face_geometry(f2), face_state(f2), second,
                                          face_geometry(f3), face_state(f3), third);
                flux.first.momentum += f1.pressure_correction;
                flux.second.momentum += f2.pressure_correction;
                flux.third.momentum += f3.pressure_correction;
                if (!is_finite_flux(flux.first) || !is_finite_flux(flux.second) ||
                    !is_finite_flux(flux.third)) {
                    invalid_ports[tile] = 1;
                }
                ports[junction.ports[0]] = flux.first;
                ports[junction.ports[1]] = flux.second;
                ports[junction.ports[2]] = flux.third;
            }
        });
        if (std::any_of(invalid_ports.begin(), invalid_ports.end(),
                        [](unsigned char v) { return v != 0; })) {
            throw_flux_failure(state_in, forcing_time_d);
        }
        accumulate_volumes(0.5 * state_dt);
    };

    if (second_order) {
        run_tiles(tiles, [&](std::size_t tile) {
            const auto begin = tile * count / tiles;
            const auto end = (tile + 1) * count / tiles;
            T max_rate = 0;
            for (auto i = begin; i < end; ++i) {
                max_rate = std::max(max_rate, cfl_rate(cells[i], current[i]));
            }
            max_rates[tile] = max_rate;
        });
    }

    double time = 0;
    for (std::size_t frame = 1; frame < times.size(); ++frame) {
        const double target = times[frame];
        while (time < target) {
            const double remaining = target - time;
            double dt = 0;
            if (second_order) {
                dt = choose_dt(time, target);
                const T state_dt = static_cast<T>(dt);

                compute_reconstructions(current);
                compute_muscl_fluxes(current, static_cast<T>(time), time, state_dt);

                std::fill(invalid_rk_cells.begin(), invalid_rk_cells.end(), 0);
                run_tiles(tiles, [&](std::size_t tile) {
                    const auto begin = tile * count / tiles;
                    const auto end = (tile + 1) * count / tiles;
                    double lat_net = 0.0;
                    double lat_gross = 0.0;
                    for (auto i = begin; i < end; ++i) {
                        const auto& cell = cells[i];
                        const auto u0 = current[i];
                        const auto [left, right] = cell_fluxes(i);
                        const T ratio = state_dt / cell.dx;
                        const T delta_a_face = ratio * (left.mass - right.mass);
                        const T dq1_face = ratio * (left.momentum - right.momentum);
                        detail::LateralIncrement<T> lat1{};
                        if (has_source(i)) {
                            const T q_lat = cell_lateral_q(i, static_cast<T>(time));
                            const T a_avail = std::max(T(0), u0.area + delta_a_face);
                            const T u = detail::water(cell, u0).u;
                            lat1 = detail::resolve_lateral(cell, u, a_avail, q_lat, state_dt);
                            lat_net += 0.5 * static_cast<double>(lat1.volume);
                            lat_gross += 0.5 * std::abs(static_cast<double>(lat1.volume));
                        }
                        const T a1 = lat1.clamped_to_dry ? T(0) : (u0.area + delta_a_face + lat1.delta_area);
                        const T dq1 = dq1_face + lat1.delta_discharge;
                        const auto s1 = imex_stage1(cell, u0, a1, dq1, state_dt);
                        const State<T> updated{a1, s1.q1};
                        if (!valid_state(updated)) {
                            invalid_rk_cells[tile] = 1;
                            return;
                        }
                        stage[i] = updated;
                        carries[i] = {T(0), s1.q_part, s1.theta};
                    }
                    tile_lat_net[tile] += lat_net;
                    tile_lat_gross[tile] += lat_gross;
                });
                if (std::any_of(invalid_rk_cells.begin(), invalid_rk_cells.end(),
                                [](unsigned char v) { return v != 0; })) {
                    throw std::runtime_error("CPU SSPRK2 stage produced a nonfinite hydraulic state or negative area");
                }

                compute_reconstructions(stage);
                compute_muscl_fluxes(stage, static_cast<T>(time + dt), time + dt, state_dt);

                std::fill(invalid_rk_cells.begin(), invalid_rk_cells.end(), 0);
                std::fill(invalid_cells.begin(), invalid_cells.end(), count);
                run_tiles(tiles, [&](std::size_t tile) {
                    const auto begin = tile * count / tiles;
                    const auto end = (tile + 1) * count / tiles;
                    T max_rate = 0;
                    double lat_net = 0.0;
                    double lat_gross = 0.0;
                    for (auto i = begin; i < end; ++i) {
                        const auto& cell = cells[i];
                        const auto u0 = current[i];
                        const auto u1 = stage[i];
                        const auto carry = carries[i];
                        const auto [left, right] = cell_fluxes(i);
                        const T ratio = state_dt / cell.dx;
                        const T delta_a_face2 = ratio * (left.mass - right.mass);
                        detail::LateralIncrement<T> lat2{};
                        if (has_source(i)) {
                            const T q_lat2 = cell_lateral_q(i, static_cast<T>(time + dt));
                            const T a_avail2 = std::max(T(0), u1.area + delta_a_face2);
                            const T u2 = detail::water(cell, u1).u;
                            lat2 = detail::resolve_lateral(cell, u2, a_avail2, q_lat2, state_dt);
                            lat_net += 0.5 * static_cast<double>(lat2.volume);
                            lat_gross += 0.5 * std::abs(static_cast<double>(lat2.volume));
                        }
                        const T euler_area = lat2.clamped_to_dry ? T(0) : (u1.area + delta_a_face2 + lat2.delta_area);
                        const T dq2 = ratio * (left.momentum - right.momentum) + lat2.delta_discharge;
                        if (!(euler_area >= T(0) && std::isfinite(euler_area) && std::isfinite(dq2))) {
                            invalid_rk_cells[tile] = 1;
                            return;
                        }
                        const T a2 = T(0.5) * u0.area + T(0.5) * euler_area;
                        const auto upd2 = imex_stage2<true>(
                            cell, u0, carry.q_part, carry.theta, a2, euler_area, dq2, state_dt);
                        const State<T> updated = upd2.state;
                        const T rate = detail::rate(cell, detail::water(cell, upd2.h, updated));
                        if (!valid_state(updated) || !std::isfinite(rate) || rate < T(0)) {
                            invalid_cells[tile] = i;
                            return;
                        }
                        max_rate = std::max(max_rate, rate);
                        next[i] = updated;
                    }
                    max_rates[tile] = max_rate;
                    tile_lat_net[tile] += lat_net;
                    tile_lat_gross[tile] += lat_gross;
                });
                if (std::any_of(invalid_rk_cells.begin(), invalid_rk_cells.end(),
                                [](unsigned char v) { return v != 0; })) {
                    throw std::runtime_error("CPU SSPRK2 stage produced a nonfinite hydraulic state or negative area");
                }
                const auto invalid = *std::min_element(invalid_cells.begin(), invalid_cells.end());
                if (invalid != count) {
                    throw std::runtime_error("Invalid CPU state at cell " + std::to_string(invalid) +
                                             ", t=" + std::to_string(time + dt));
                }
            } else {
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
                        const auto flux = boundary_flux(cells[port.cell], current[port.cell],
                            port, boundary, static_cast<T>(time), boundary_samples.data());
                        if (!is_finite_flux(flux)) {
                            invalid_ports[tile] = 1;
                        }
                        ports[boundary.port] = flux;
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
                        if (!is_finite_flux(flux.first) || !is_finite_flux(flux.second) ||
                            !is_finite_flux(flux.third)) {
                            invalid_ports[tile] = 1;
                        }
                        ports[junction.ports[0]] = flux.first;
                        ports[junction.ports[1]] = flux.second;
                        ports[junction.ports[2]] = flux.third;
                    }
                });

                if (std::any_of(invalid_ports.begin(), invalid_ports.end(),
                                [](unsigned char v) { return v != 0; })) {
                    throw_flux_failure(current, time);
                }

                dt = choose_dt(time, target);
                const T state_dt = static_cast<T>(dt);

                run_tiles(tiles, [&](std::size_t tile) {
                    const auto begin = tile * count / tiles;
                    const auto end = (tile + 1) * count / tiles;
                    double lat_net = 0.0;
                    double lat_gross = 0.0;
                    for (auto i = begin; i < end; ++i) {
                        const auto [left, right] = cell_fluxes(i);
                        State<T> updated;
                        if (has_source(i)) {
                            const auto& cell = cells[i];
                            const T q_lat = cell_lateral_q(i, static_cast<T>(time));
                            auto [st, vol] = advance_inviscid_lateral(
                                cell, current[i], left, right, q_lat, state_dt);
                            if (cell.manning != T(0) && st.discharge != T(0) && st.area > T(0)) {
                                st.discharge = detail::manning_discharge(
                                    cell, st.discharge, depth(cell, st.area), state_dt);
                            }
                            updated = st;
                            lat_net += static_cast<double>(vol);
                            lat_gross += std::abs(static_cast<double>(vol));
                        } else {
                            updated = advance(cells[i], current[i], left, right, state_dt);
                        }
                        if (!valid_state(updated)) {
                            invalid_cells[tile] = i;
                            return;
                        }
                        next[i] = updated;
                    }
                    tile_lat_net[tile] += lat_net;
                    tile_lat_gross[tile] += lat_gross;
                });
                const auto invalid = *std::min_element(invalid_cells.begin(), invalid_cells.end());
                if (invalid != count) {
                    throw std::runtime_error("Invalid CPU state at cell " + std::to_string(invalid) +
                                             ", t=" + std::to_string(time + dt));
                }

                accumulate_volumes(state_dt);
            }

            time = dt == remaining ? target : time + dt;
            ++output.steps;
            current.swap(next);
        }
        sample(input, cells, current, output);
    }

    for (std::size_t tile = 0; tile < tiles; ++tile) {
        output.boundary_volume += tile_lat_net[tile];
        output.gross_boundary_volume += tile_lat_gross[tile];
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

Result solve_cpu(const Case& input, const Options& options, Scheme scheme) {
    return solve(input, options, scheme, input.cells, input.initial, input.boundaries,
                 input.boundary_samples, input.sources);
}

Result solve_cpu_fp32(const Case& input, const Options& options, Scheme scheme) {
    std::vector<Cell<float>> cells;
    std::vector<State<float>> initial;
    std::vector<Boundary<float>> boundaries;
    std::vector<BoundarySample<float>> samples;
    std::vector<LateralSource<float>> sources;
    cells.reserve(input.cells.size());
    initial.reserve(input.initial.size());
    boundaries.reserve(input.boundaries.size());
    sources.reserve(input.sources.size());
    for (const auto cell : input.cells) {
        cells.emplace_back(cell.bed, cell.width, cell.side_slope, cell.dx, cell.manning, cell.cfl_dx,
                           cell.storage_depth, cell.storage_slope);
    }
    for (const auto state : input.initial) initial.emplace_back(state.area, state.discharge);
    for (const auto bc : input.boundaries) {
        boundaries.emplace_back(bc.port, bc.kind, bc.base, bc.amplitude, bc.start, bc.duration,
                                bc.first_sample, bc.sample_count);
    }
    for (const auto src : input.sources) {
        sources.push_back({src.cell, src.reserved, static_cast<float>(src.base),
                           static_cast<float>(src.amplitude), static_cast<float>(src.start),
                           static_cast<float>(src.duration), static_cast<float>(src.scale),
                           src.first_sample, src.sample_count});
        if (!std::isfinite(sources.back().base) || !std::isfinite(sources.back().amplitude) ||
            !std::isfinite(sources.back().start) || !std::isfinite(sources.back().duration) ||
            !std::isfinite(sources.back().scale)) {
            throw std::invalid_argument("lateral source exceeds FP32 range");
        }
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
    for (const auto src : sources) {
        for (Index j = 1; j < src.sample_count; ++j) {
            const Index i = src.first_sample + j;
            if (!(samples[i].time > samples[i - 1].time)) {
                throw std::invalid_argument("lateral source series times are indistinguishable in FP32");
            }
        }
    }
    return solve(input, options, scheme, cells, std::move(initial), boundaries, samples, sources);
}

} // namespace hydro

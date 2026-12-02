#include <metal_stdlib>
#include "hydro/physics.hpp"

using namespace metal;
using namespace hydro;

// Buffer indices and wire types match metal.mm.
enum BufferSlot : uint {
    cell_slot, link_slot, port_slot, boundary_slot, junction_slot,
    state_in_slot, state_out_slot, flux_slot, options_slot, clock_slot,
    partial_slot, interval_slot, volume_slot, gauge_slot, sample_slot, error_slot,
    rk_base_slot, rk_stage_slot, boundary_sample_slot,
    area_err_in_slot, area_err_out_slot, rk_delta_area_slot,
    source_bits_slot, source_span_slot, source_slot,
    rk_phase_slot
};

struct DeviceOptions {
    float cfl;
    float max_step;
    uint cells;
    uint boundaries;
    uint junctions;
    uint gauges;
    uint intervals;
    uint partials;
    uint sources;
};

struct Clock {
    float elapsed;
    float dt;
    float forcing_time;
    uint interval;
    uint write_sample;
    uint steps;
};

struct Interval {
    float start;
    float duration;
};

struct Volume {
    float net;
    float net_error;
    float gross;
    float gross_error;
};

constant uint invalid_state = 1;
constant uint invalid_flux = 2;
constant uint invalid_step = 4;
constant uint invalid_rk_stage = 8;

inline float group_max(float value, threadgroup float* wave_max, uint lane,
                       uint wave, uint wave_width, uint group_width) {
    const float reduced = simd_max(value);
    if (lane == 0) {
        wave_max[wave] = reduced;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Only lane zero of wave zero consumes the result.
    if (wave == 0) {
        return simd_max(lane < group_width / wave_width ? wave_max[lane] : 0.0f);
    }
    return 0.0f;
}

inline float checked_rate(State<float> state, float rate, device atomic_uint& errors) {
    if (!isfinite(rate) || !isfinite(state.area) || !isfinite(state.discharge) ||
        state.area < 0.0f || rate < 0.0f) {
        atomic_fetch_or_explicit(&errors, invalid_state, memory_order_relaxed);
        return 0.0f;
    }
    return rate;
}

kernel void initial_cfl(device const Cell<float>* cells [[buffer(cell_slot)]],
                        device const State<float>* input [[buffer(state_in_slot)]],
                        constant DeviceOptions& options [[buffer(options_slot)]],
                        device float* partials [[buffer(partial_slot)]],
                        device atomic_uint& errors [[buffer(error_slot)]],
                        uint gid [[thread_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint group [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint wave [[simdgroup_index_in_threadgroup]],
                        uint wave_width [[threads_per_simdgroup]],
                        uint group_width [[threads_per_threadgroup]]) {
    float rate = 0.0f;
    if (gid < options.cells) {
        const auto state = input[gid];
        rate = checked_rate(state, cfl_rate(cells[gid], state), errors);
    }
    threadgroup float wave_max[32];
    const float maximum = group_max(rate, wave_max, lane, wave, wave_width, group_width);
    if (tid == 0) {
        partials[group] = maximum;
    }
}

kernel void choose_step(constant DeviceOptions& options [[buffer(options_slot)]],
                        device Clock& clock [[buffer(clock_slot)]],
                        device const float* partials [[buffer(partial_slot)]],
                        device const Interval* intervals [[buffer(interval_slot)]],
                        device atomic_uint& errors [[buffer(error_slot)]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint wave [[simdgroup_index_in_threadgroup]],
                        uint wave_width [[threads_per_simdgroup]],
                        uint group_width [[threads_per_threadgroup]]) {
    // Keep this condition uniform across the group. A previous dispatch wrote errors.
    if (clock.interval == options.intervals ||
        atomic_load_explicit(&errors, memory_order_relaxed) != 0) {
        if (tid == 0) {
            clock.dt = 0.0f;
            clock.write_sample = 0;
        }
        return;
    }
    float rate = 0.0f;
    for (uint i = tid; i < options.partials; i += group_width) {
        rate = max(rate, partials[i]);
    }
    threadgroup float wave_max[32];
    const float maximum = group_max(rate, wave_max, lane, wave, wave_width, group_width);
    if (tid == 0) {
        const auto interval = intervals[clock.interval];
        const float limit = maximum > 0.0f ? min(options.max_step, options.cfl / maximum)
                                          : options.max_step;
        const float remaining = interval.duration - clock.elapsed;
        const float dt = min(remaining, limit);
        const float next = clock.elapsed + dt;
        if (!(dt > 0.0f) || !(next > clock.elapsed) || clock.steps == 0xffffffffu) {
            atomic_fetch_or_explicit(&errors, invalid_step, memory_order_relaxed);
            clock.dt = 0.0f;
            clock.write_sample = 0;
            return;
        }
        clock.dt = dt;
        clock.forcing_time = interval.start + clock.elapsed;
        clock.write_sample = dt == remaining || next >= interval.duration;
        clock.elapsed = clock.write_sample ? 0.0f : next;
        clock.interval += clock.write_sample;
        clock.steps += 1;
    }
}

inline bool finite_flux(PortFlux<float> flux) {
    return isfinite(flux.mass) && isfinite(flux.momentum);
}

inline void accumulate(float value, thread float& total, thread float& error) {
    const float adjusted = value - error;
    const float next = total + adjusted;
    error = (next - total) - adjusted;
    total = next;
}

kernel void endpoint_series_fluxes(device const Cell<float>* cells [[buffer(cell_slot)]],
                            device const Port* ports [[buffer(port_slot)]],
                            device const Boundary<float>* boundaries [[buffer(boundary_slot)]],
                            device const BoundarySample<float>* samples [[buffer(boundary_sample_slot)]],
                            device const Junction* junctions [[buffer(junction_slot)]],
                            device const State<float>* input [[buffer(state_in_slot)]],
                            device PortFlux<float>* fluxes [[buffer(flux_slot)]],
                            constant DeviceOptions& options [[buffer(options_slot)]],
                            device const Clock& clock [[buffer(clock_slot)]],
                            device Volume* volumes [[buffer(volume_slot)]],
                            device atomic_uint& errors [[buffer(error_slot)]],
                            uint gid [[thread_position_in_grid]]) {
    const float dt = clock.dt;
    if (dt <= 0.0f) {
        return;
    }
    if (gid < options.boundaries) {
        const auto boundary = boundaries[gid];
        const auto port = ports[boundary.port];
        const auto flux = boundary_flux(cells[port.cell], input[port.cell], port,
                                        boundary, clock.forcing_time, samples);
        if (!finite_flux(flux)) {
            atomic_fetch_or_explicit(&errors, invalid_flux, memory_order_relaxed);
        }
        fluxes[boundary.port] = flux;
        auto volume = volumes[gid];
        const float inward = port.end == left_end ? flux.mass : -flux.mass;
        accumulate(inward * dt, volume.net, volume.net_error);
        accumulate(abs(inward) * dt, volume.gross, volume.gross_error);
        volumes[gid] = volume;
    } else if (gid - options.boundaries < options.junctions) {
        const auto junction = junctions[gid - options.boundaries];
        const auto first = ports[junction.ports[0]];
        const auto second = ports[junction.ports[1]];
        const auto third = ports[junction.ports[2]];
        const auto flux = junction_flux(cells[first.cell], input[first.cell], first,
                                        cells[second.cell], input[second.cell], second,
                                        cells[third.cell], input[third.cell], third);
        if (!finite_flux(flux.first) || !finite_flux(flux.second) || !finite_flux(flux.third)) {
            atomic_fetch_or_explicit(&errors, invalid_flux, memory_order_relaxed);
        }
        fluxes[junction.ports[0]] = flux.first;
        fluxes[junction.ports[1]] = flux.second;
        fluxes[junction.ports[2]] = flux.third;
    }
}

inline PortFlux<float> left_face(uint left, Cell<float> cell, hydro::detail::Water<float> water,
                                device const Cell<float>* cells, device const State<float>* input,
                                device const PortFlux<float>* fluxes) {
    if (left & port_bit) {
        return fluxes[left & ~port_bit];
    }
    const auto section = cells[left];
    const auto neighbor = hydro::detail::water(section, input[left]);
    const auto face = hydro::detail::reconstructed_flux(section, neighbor, cell, water);
    return {face.mass, face.right_momentum};
}

inline InterfaceFlux<float> right_face(uint right, Cell<float> cell, hydro::detail::Water<float> water,
                                       device const Cell<float>* cells, device const State<float>* input,
                                       device const PortFlux<float>* fluxes) {
    if (right & port_bit) {
        const auto flux = fluxes[right & ~port_bit];
        return {flux.mass, flux.momentum, 0.0f};
    }
    const auto section = cells[right];
    const auto neighbor = hydro::detail::water(section, input[right]);
    return hydro::detail::reconstructed_flux(cell, water, section, neighbor);
}

inline bool has_cell_source(uint cell_index, uint source_count, device const uint* source_bits) {
    return source_count != 0 && (source_bits[cell_index >> 5] & (1u << (cell_index & 31u))) != 0u;
}

inline float cell_lateral_q(uint cell_index, float time, uint source_count,
                            device const uint* source_bits,
                            device const SourceSpan* source_spans,
                            device const LateralSource<float>* sources,
                            device const BoundarySample<float>* samples) {
    if (!has_cell_source(cell_index, source_count, source_bits)) {
        return 0.0f;
    }
    const auto span = source_spans[cell_index];
    float q_lat = 0.0f;
    for (uint k = 0; k < span.count; ++k) {
        q_lat += hydro::detail::lateral_discharge(sources[span.first + k], time, samples);
    }
    return q_lat;
}

template<bool KeepDepth>
inline hydro::detail::UpdatedCell<float> advance_compensated(
    Cell<float> cell, State<float> state, thread float& area_err,
    PortFlux<float> left, PortFlux<float> right, float dt) {
    const float ratio = dt / cell.dx;
    float a = state.area;
    accumulate(ratio * (left.mass - right.mass), a, area_err);
    float q = state.discharge + ratio * (left.momentum - right.momentum);
    if (a >= 0.0f && a <= area(cell, hydro::detail::dry_depth<float>())) {
        return {{a, 0.0f}, KeepDepth ? depth(cell, a) : 0.0f};
    }
    const bool has_drag = cell.manning != 0.0f && q != 0.0f && a > 0.0f;
    const float h = KeepDepth || has_drag ? depth(cell, a) : 0.0f;
    if (has_drag) {
        q = hydro::detail::manning_discharge(cell, a, q, h, dt);
    }
    return {{a, q}, h};
}

template<bool KeepDepth>
inline hydro::detail::UpdatedCell<float> advance_compensated_lateral(
    Cell<float> cell, State<float> state, float u_streamwise, thread float& area_err,
    PortFlux<float> left, PortFlux<float> right, float q_lat, float dt,
    thread hydro::detail::LateralIncrement<float>& lat_out) {
    const float ratio = dt / cell.dx;
    const float delta_a_face = ratio * (left.mass - right.mass);
    const float true_start_a = max(0.0f, state.area - area_err);
    const float a_avail = max(0.0f, true_start_a + delta_a_face);
    lat_out = hydro::detail::resolve_lateral(cell, u_streamwise, a_avail, q_lat, dt);
    float a = state.area;
    if (lat_out.clamped_to_dry) {
        a = 0.0f;
        area_err = 0.0f;
    } else {
        accumulate(delta_a_face, a, area_err);
        accumulate(lat_out.delta_area, a, area_err);
    }
    float q = state.discharge + ratio * (left.momentum - right.momentum) + lat_out.delta_discharge;
    if (a >= 0.0f && a <= area(cell, hydro::detail::dry_depth<float>())) {
        return {{a, 0.0f}, KeepDepth ? depth(cell, a) : 0.0f};
    }
    const bool has_drag = cell.manning != 0.0f && q != 0.0f && a > 0.0f;
    const float h = KeepDepth || has_drag ? depth(cell, a) : 0.0f;
    if (has_drag) {
        q = hydro::detail::manning_discharge(cell, a, q, h, dt);
    }
    return {{a, q}, h};
}

inline State<float> step_cell(uint index, Cell<float> cell, float dt, float forcing_time,
                              uint source_count, device const Cell<float>* cells,
                              device const Links* links, device const State<float>* input,
                              device const float* area_err_in, device const PortFlux<float>* fluxes,
                              device const uint* source_bits, device const SourceSpan* source_spans,
                              device const LateralSource<float>* sources,
                              device const BoundarySample<float>* samples) {
    const auto state = input[index];
    const auto water = hydro::detail::water(cell, state);
    const auto link = links[index];
    const auto left = left_face(link.left, cell, water, cells, input, fluxes);
    const auto right = right_face(link.right, cell, water, cells, input, fluxes);
    float err = area_err_in[index];
    if (source_count != 0 && has_cell_source(index, source_count, source_bits)) {
        const float q_lat = cell_lateral_q(index, forcing_time, source_count,
                                           source_bits, source_spans, sources, samples);
        hydro::detail::LateralIncrement<float> lat{};
        return advance_compensated_lateral<false>(
            cell, state, water.u, err, left, {right.mass, right.left_momentum}, q_lat, dt, lat).state;
    }
    return advance_compensated<false>(cell, state, err, left, {right.mass, right.left_momentum}, dt).state;
}

inline float2 hydrograph_sample(Cell<float> cell, State<float> state) {
    return {cell.bed + depth(cell, state.area), state.discharge};
}

kernel void update_cells(device const Cell<float>* cells [[buffer(cell_slot)]],
                         device const Links* links [[buffer(link_slot)]],
                         device const State<float>* input [[buffer(state_in_slot)]],
                         device State<float>* output [[buffer(state_out_slot)]],
                         device const float* area_err_in [[buffer(area_err_in_slot)]],
                         device float* area_err_out [[buffer(area_err_out_slot)]],
                         device const PortFlux<float>* fluxes [[buffer(flux_slot)]],
                         constant DeviceOptions& options [[buffer(options_slot)]],
                         device const Clock& clock [[buffer(clock_slot)]],
                         device float* partials [[buffer(partial_slot)]],
                         device const uint* gauges [[buffer(gauge_slot)]],
                         device float2* samples [[buffer(sample_slot)]],
                         device const uint* source_bits [[buffer(source_bits_slot)]],
                         device const SourceSpan* source_spans [[buffer(source_span_slot)]],
                         device const LateralSource<float>* sources [[buffer(source_slot)]],
                         device const BoundarySample<float>* boundary_samples [[buffer(boundary_sample_slot)]],
                         device Volume* volumes [[buffer(volume_slot)]],
                         device atomic_uint& errors [[buffer(error_slot)]],
                         uint gid [[thread_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint group [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint wave [[simdgroup_index_in_threadgroup]],
                         uint wave_width [[threads_per_simdgroup]],
                         uint group_width [[threads_per_threadgroup]]) {
    const float dt = clock.dt;
    if (dt <= 0.0f) {
        return;
    }
    // Lane zero computes the preceding cell's right face as a halo. The other
    // lanes advance cells, including at SIMD-group edges, without a second flux.
    const uint cell_index = gid - gid / wave_width - 1;
    const bool valid_cell = cell_index < options.cells;
    Cell<float> cell{};
    State<float> state{};
    Links link{};
    hydro::detail::Water<float> water{};
    InterfaceFlux<float> right{};
    if (valid_cell) {
        cell = cells[cell_index];
        state = input[cell_index];
        link = links[cell_index];
        water = hydro::detail::water(cell, state);
        right = right_face(link.right, cell, water, cells, input, fluxes);
    }
    const float2 preceding = simd_shuffle_up(float2(right.mass, right.right_momentum), 1);

    float rate = 0.0f;
    if (lane != 0 && valid_cell) {
        // A reciprocal contiguous link guarantees that the previous lane's
        // right face belongs to this cell. Other links follow the index table.
        const auto left = cell_index > 0 && link.left == cell_index - 1
                              ? PortFlux<float>{preceding.x, preceding.y}
                              : left_face(link.left, cell, water, cells, input, fluxes);
        float err = area_err_in[cell_index];
        hydro::detail::UpdatedCell<float> update;
        if (options.sources != 0 && has_cell_source(cell_index, options.sources, source_bits)) {
            const float q_lat = cell_lateral_q(cell_index, clock.forcing_time, options.sources,
                                               source_bits, source_spans, sources, boundary_samples);
            hydro::detail::LateralIncrement<float> lat{};
            update = advance_compensated_lateral<true>(
                cell, state, water.u, err, left, {right.mass, right.left_momentum}, q_lat, dt, lat);
            const auto span = source_spans[cell_index];
            const uint vol_idx = options.boundaries + span.volume_slot;
            auto vol = volumes[vol_idx];
            accumulate(lat.volume, vol.net, vol.net_error);
            accumulate(abs(lat.volume), vol.gross, vol.gross_error);
            volumes[vol_idx] = vol;
        } else {
            update = advance_compensated<true>(cell, state, err, left,
                                               {right.mass, right.left_momentum}, dt);
        }
        const auto next = update.state;
        rate = checked_rate(next, hydro::detail::rate(cell, hydro::detail::water(update.h, next)), errors);
        output[cell_index] = next;
        area_err_out[cell_index] = err;
        if (clock.write_sample) {
            // Recompute the sparse gauge updates from the old state without reading
            // another thread's new state. Each output gauge has exactly one writer.
            for (ulong j = cell_index; j < options.gauges; j += options.cells) {
                const uint gauge = gauges[j];
                const auto section = cells[gauge];
                const auto gauge_state = gauge == cell_index
                                             ? next
                                             : step_cell(gauge, section, dt, clock.forcing_time, options.sources,
                                                         cells, links, input, area_err_in, fluxes,
                                                         source_bits, source_spans, sources, boundary_samples);
                samples[clock.interval * options.gauges + j] = hydrograph_sample(section, gauge_state);
            }
        }
    }
    threadgroup float wave_max[32];
    const float maximum = group_max(rate, wave_max, lane, wave, wave_width, group_width);
    if (tid == 0) {
        partials[group] = maximum;
    }
}

kernel void initial_samples(device const Cell<float>* cells [[buffer(cell_slot)]],
                            device const State<float>* input [[buffer(state_in_slot)]],
                            constant DeviceOptions& options [[buffer(options_slot)]],
                            device const uint* gauges [[buffer(gauge_slot)]],
                            device float2* samples [[buffer(sample_slot)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid < options.gauges) {
        const auto cell = gauges[gid];
        samples[gid] = hydrograph_sample(cells[cell], input[cell]);
    }
}

#include "muscl.metal"

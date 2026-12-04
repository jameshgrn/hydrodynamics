#include "hydro/muscl.hpp"

using Face = ReconstructedFace<float>;
using Reconstruction = CellReconstruction<float>;

inline Reconstruction reconstruct(uint gid, device const Cell<float>* cells,
                                  device const Links* links, device const State<float>* input) {
    const auto cell = cells[gid];
    const auto state = input[gid];
    const auto link = links[gid];
    const bool has_left = (link.left & port_bit) == 0;
    const bool has_right = (link.right & port_bit) == 0;
    const auto left = has_left ? cells[link.left] : cell;
    const auto left_state = has_left ? input[link.left] : state;
    const auto right = has_right ? cells[link.right] : cell;
    const auto right_state = has_right ? input[link.right] : state;
    return hydro::reconstruct_cell(cell, state, has_left, left, left_state,
                                   has_right, right, right_state);
}

inline Face endpoint(Port port, device const Cell<float>* cells,
                     device const Links* links, device const State<float>* input) {
    return hydro::endpoint_face(port, reconstruct(port.cell, cells, links, input));
}

inline void store_port_flux(uint port, PortFlux<float> flux, float correction,
                            device PortFlux<float>* fluxes, device atomic_uint& errors) {
    flux.momentum += correction;
    if (!finite_flux(flux)) {
        atomic_fetch_or_explicit(&errors, invalid_flux, memory_order_relaxed);
    }
    fluxes[port] = flux;
}

kernel void rk_series_endpoints(device const Cell<float>* cells [[buffer(cell_slot)]],
                         device const Links* links [[buffer(link_slot)]],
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
                         constant uint& phase [[buffer(rk_phase_slot)]],
                         uint gid [[thread_position_in_grid]]) {
    const float dt = clock.dt;
    if (dt <= 0.0f) {
        return;
    }
    if (gid < options.boundaries) {
        const auto boundary = boundaries[gid];
        const auto port = ports[boundary.port];
        const auto face = endpoint(port, cells, links, input);
        const float time = clock.forcing_time + (phase == 0 ? 0.0f : dt);
        const auto flux = boundary_flux(hydro::face_geometry(face), hydro::face_state(face),
                                        port, boundary, time, samples);
        store_port_flux(boundary.port, flux, face.pressure_correction, fluxes, errors);
        // The RK combination uses both endpoint mass fluxes with equal weight.
        auto volume = volumes[gid];
        const float inward = port.end == left_end ? flux.mass : -flux.mass;
        accumulate(inward * (0.5f * dt), volume.net, volume.net_error);
        accumulate(abs(inward) * (0.5f * dt), volume.gross, volume.gross_error);
        volumes[gid] = volume;
    } else if (gid - options.boundaries < options.junctions) {
        const auto junction = junctions[gid - options.boundaries];
        const auto first = ports[junction.ports[0]];
        const auto second = ports[junction.ports[1]];
        const auto third = ports[junction.ports[2]];
        const auto f1 = endpoint(first, cells, links, input);
        const auto f2 = endpoint(second, cells, links, input);
        const auto f3 = endpoint(third, cells, links, input);
        const auto flux = junction_flux(hydro::face_geometry(f1), hydro::face_state(f1), first,
                                        hydro::face_geometry(f2), hydro::face_state(f2), second,
                                        hydro::face_geometry(f3), hydro::face_state(f3), third);
        store_port_flux(junction.ports[0], flux.first, f1.pressure_correction, fluxes, errors);
        store_port_flux(junction.ports[1], flux.second, f2.pressure_correction, fluxes, errors);
        store_port_flux(junction.ports[2], flux.third, f3.pressure_correction, fluxes, errors);
    }
}

kernel void rk_predict(device const Cell<float>* cells [[buffer(cell_slot)]],
                       device const Links* links [[buffer(link_slot)]],
                       device const State<float>* input [[buffer(state_in_slot)]],
                       device State<float>* output [[buffer(rk_stage_slot)]],
                       device const PortFlux<float>* fluxes [[buffer(flux_slot)]],
                       constant DeviceOptions& options [[buffer(options_slot)]],
                       device const Clock& clock [[buffer(clock_slot)]],
                       device const float* area_err_in [[buffer(area_err_in_slot)]],
                       device RKCarry<float>* carry_out [[buffer(rk_delta_area_slot)]],
                       device const uint* source_bits [[buffer(source_bits_slot)]],
                       device const SourceSpan* source_spans [[buffer(source_span_slot)]],
                       device const LateralSource<float>* sources [[buffer(source_slot)]],
                       device const BoundarySample<float>* samples [[buffer(boundary_sample_slot)]],
                       device Volume* volumes [[buffer(volume_slot)]],
                       device atomic_uint& errors [[buffer(error_slot)]],
                       uint gid [[thread_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint wave_width [[threads_per_simdgroup]],
                       uint group_width [[threads_per_threadgroup]]) {
    const float dt = clock.dt;
    if (dt <= 0.0f) {
        return;
    }
    threadgroup Face shared_left[256];
    const uint cell_index = gid - gid / wave_width - 1;
    const bool valid_cell = cell_index < options.cells;
    Cell<float> cell{};
    State<float> stage_state{};
    Links link{};
    Reconstruction recon{};
    if (valid_cell) {
        cell = cells[cell_index];
        stage_state = input[cell_index];
        link = links[cell_index];
        const bool has_left = (link.left & port_bit) == 0;
        const bool has_right = (link.right & port_bit) == 0;
        recon = hydro::reconstruct_cell(
            cell, stage_state,
            has_left, has_left ? cells[link.left] : cell,
            has_left ? input[link.left] : stage_state,
            has_right, has_right ? cells[link.right] : cell,
            has_right ? input[link.right] : stage_state);
        shared_left[tid] = recon.left;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    InterfaceFlux<float> right{};
    if (valid_cell) {
        if (link.right & port_bit) {
            const auto flux = fluxes[link.right & ~port_bit];
            right = {flux.mass, flux.momentum, 0.0f};
        } else {
            const uint next_tid = lane + 1 < wave_width ? tid + 1 : tid + 2;
            const Face right_left = link.right == cell_index + 1 && next_tid < group_width
                                        ? shared_left[next_tid]
                                        : reconstruct(link.right, cells, links, input).left;
            right = hydro::muscl_flux(recon.right, right_left);
        }
    }
    const float2 preceding = simd_shuffle_up(float2(right.mass, right.right_momentum), 1);

    if (lane != 0 && valid_cell) {
        PortFlux<float> left;
        if (cell_index > 0 && link.left == cell_index - 1) {
            left = {preceding.x, preceding.y};
        } else if (link.left & port_bit) {
            left = fluxes[link.left & ~port_bit];
        } else {
            const Face left_right = reconstruct(link.left, cells, links, input).right;
            const auto face = hydro::muscl_flux(left_right, recon.left);
            left = {face.mass, face.right_momentum};
        }
        const float ratio = dt / cell.dx;
        const float delta_a_face = ratio * (left.mass - right.mass);
        float a = stage_state.area;
        float err = area_err_in[cell_index];
        float delta_a_total = delta_a_face;
        float dq1 = ratio * (left.momentum - right.left_momentum);
        if (options.sources != 0 && has_cell_source(cell_index, options.sources, source_bits)) {
            const float q_lat = cell_lateral_q(cell_index, clock.forcing_time, options.sources,
                                               source_bits, source_spans, sources, samples);
            const float true_start_a = max(0.0f, stage_state.area - err);
            const float a_avail = max(0.0f, true_start_a + delta_a_face);
            const float u = hydro::detail::water(cell, stage_state).u;
            const auto lat = hydro::detail::resolve_lateral(cell, u, a_avail, q_lat, dt);
            if (lat.clamped_to_dry) {
                a = 0.0f;
                delta_a_total = -true_start_a;
            } else {
                delta_a_total = delta_a_face + lat.delta_area;
                accumulate(delta_a_total, a, err);
            }
            dq1 += lat.delta_discharge;
            const auto span = source_spans[cell_index];
            const uint vol_idx = options.boundaries + span.volume_slot;
            auto vol = volumes[vol_idx];
            accumulate(0.5f * lat.volume, vol.net, vol.net_error);
            accumulate(0.5f * abs(lat.volume), vol.gross, vol.gross_error);
            volumes[vol_idx] = vol;
        } else {
            accumulate(delta_a_total, a, err);
        }
        const auto s1 = hydro::imex_stage1(cell, stage_state, a, dq1, dt);
        const State<float> next{a, s1.q1};
        if (!hydro::valid_state(next)) {
            atomic_fetch_or_explicit(&errors, invalid_rk_stage, memory_order_relaxed);
        }
        output[cell_index] = next;
        carry_out[cell_index] = {delta_a_total, s1.q_part, s1.theta};
    }
}

kernel void rk_finish(device const Cell<float>* cells [[buffer(cell_slot)]],
                      device const Links* links [[buffer(link_slot)]],
                      device const State<float>* start_states [[buffer(state_in_slot)]],
                      device const State<float>* stage [[buffer(rk_stage_slot)]],
                      device State<float>* output [[buffer(state_out_slot)]],
                      device const PortFlux<float>* fluxes [[buffer(flux_slot)]],
                      constant DeviceOptions& options [[buffer(options_slot)]],
                      device const Clock& clock [[buffer(clock_slot)]],
                      device const float* area_err_in [[buffer(area_err_in_slot)]],
                      device float* area_err_out [[buffer(area_err_out_slot)]],
                      device const RKCarry<float>* carry_in [[buffer(rk_delta_area_slot)]],
                      device float* partials [[buffer(partial_slot)]],
                      device const uint* source_bits [[buffer(source_bits_slot)]],
                      device const SourceSpan* source_spans [[buffer(source_span_slot)]],
                      device const LateralSource<float>* sources [[buffer(source_slot)]],
                      device const BoundarySample<float>* samples [[buffer(boundary_sample_slot)]],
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
    threadgroup Face shared_left[256];
    const uint cell_index = gid - gid / wave_width - 1;
    const bool valid_cell = cell_index < options.cells;
    Cell<float> cell{};
    State<float> stage_state{};
    Links link{};
    Reconstruction recon{};
    if (valid_cell) {
        cell = cells[cell_index];
        stage_state = stage[cell_index];
        link = links[cell_index];
        const bool has_left = (link.left & port_bit) == 0;
        const bool has_right = (link.right & port_bit) == 0;
        recon = hydro::reconstruct_cell(
            cell, stage_state,
            has_left, has_left ? cells[link.left] : cell,
            has_left ? stage[link.left] : stage_state,
            has_right, has_right ? cells[link.right] : cell,
            has_right ? stage[link.right] : stage_state);
        shared_left[tid] = recon.left;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    InterfaceFlux<float> right{};
    if (valid_cell) {
        if (link.right & port_bit) {
            const auto flux = fluxes[link.right & ~port_bit];
            right = {flux.mass, flux.momentum, 0.0f};
        } else {
            const uint next_tid = lane + 1 < wave_width ? tid + 1 : tid + 2;
            const Face right_left = link.right == cell_index + 1 && next_tid < group_width
                                        ? shared_left[next_tid]
                                        : reconstruct(link.right, cells, links, stage).left;
            right = hydro::muscl_flux(recon.right, right_left);
        }
    }
    const float2 preceding = simd_shuffle_up(float2(right.mass, right.right_momentum), 1);

    float rate = 0.0f;
    if (lane != 0 && valid_cell) {
        PortFlux<float> left;
        if (cell_index > 0 && link.left == cell_index - 1) {
            left = {preceding.x, preceding.y};
        } else if (link.left & port_bit) {
            left = fluxes[link.left & ~port_bit];
        } else {
            const Face left_right = reconstruct(link.left, cells, links, stage).right;
            const auto face = hydro::muscl_flux(left_right, recon.left);
            left = {face.mass, face.right_momentum};
        }
        const float ratio = dt / cell.dx;
        const float delta_a_face2 = ratio * (left.mass - right.mass);
        float delta_a2 = delta_a_face2;
        float euler_area = stage_state.area + delta_a2;
        float dq2 = ratio * (left.momentum - right.left_momentum);
        if (options.sources != 0 && has_cell_source(cell_index, options.sources, source_bits)) {
            const float q_lat2 = cell_lateral_q(cell_index, clock.forcing_time + dt, options.sources,
                                                source_bits, source_spans, sources, samples);
            const float a_avail2 = max(0.0f, stage_state.area + delta_a_face2);
            const float u2 = hydro::detail::water(cell, stage_state).u;
            const auto lat2 = hydro::detail::resolve_lateral(cell, u2, a_avail2, q_lat2, dt);
            delta_a2 = lat2.clamped_to_dry ? -max(0.0f, stage_state.area) : (delta_a_face2 + lat2.delta_area);
            euler_area = lat2.clamped_to_dry ? 0.0f : (stage_state.area + delta_a2);
            dq2 += lat2.delta_discharge;
            const auto span = source_spans[cell_index];
            const uint vol_idx = options.boundaries + span.volume_slot;
            auto vol = volumes[vol_idx];
            accumulate(0.5f * lat2.volume, vol.net, vol.net_error);
            accumulate(0.5f * abs(lat2.volume), vol.gross, vol.gross_error);
            volumes[vol_idx] = vol;
        }
        if (!(euler_area >= 0.0f && isfinite(euler_area) && isfinite(dq2))) {
            atomic_fetch_or_explicit(&errors, invalid_rk_stage, memory_order_relaxed);
        }
        const auto u0 = start_states[cell_index];
        const auto carry = carry_in[cell_index];
        float combined_area = u0.area;
        float err = area_err_in[cell_index];
        accumulate(0.5f * (carry.delta_area + delta_a2), combined_area, err);
        const auto upd2 = hydro::imex_stage2<true>(
            cell, u0, carry.q_part, carry.theta, combined_area, euler_area, dq2, dt);
        const State<float> next = upd2.state;
        rate = checked_rate(next, hydro::detail::rate(cell, hydro::detail::water(cell, upd2.h, next)), errors);
        output[cell_index] = next;
        area_err_out[cell_index] = err;
    }
    threadgroup float wave_max[32];
    const float maximum = group_max(rate, wave_max, lane, wave, wave_width, group_width);
    if (tid == 0) {
        partials[group] = maximum;
    }
}

kernel void rk_samples(device const Cell<float>* cells [[buffer(cell_slot)]],
                       device const State<float>* output [[buffer(state_out_slot)]],
                       constant DeviceOptions& options [[buffer(options_slot)]],
                       device const Clock& clock [[buffer(clock_slot)]],
                       device const uint* gauges [[buffer(gauge_slot)]],
                       device float2* samples [[buffer(sample_slot)]],
                       uint gid [[thread_position_in_grid]]) {
    if (clock.write_sample && gid < options.gauges) {
        const auto cell = gauges[gid];
        samples[clock.interval * options.gauges + gid] = hydrograph_sample(cells[cell], output[cell]);
    }
}

using Face = ReconstructedFace<float>;
using Reconstruction = CellReconstruction<float>;
using Water = hydro::detail::Water<float>;

inline bool valid_state(State<float> state) {
    return state.area >= 0.0f && isfinite(state.area) && isfinite(state.discharge);
}

inline State<float> drag_half_step(Cell<float> cell, State<float> state, float dt) {
    if (state.area <= area(cell, hydro::detail::dry_depth<float>())) {
        state.discharge = 0.0f;
    } else if (cell.manning != 0.0f && state.discharge != 0.0f) {
        state.discharge = hydro::detail::manning_discharge(cell, state.area, state.discharge,
                                                           depth(cell, state.area), 0.5f * dt);
    }
    return state;
}

kernel void rk_prepare(device const Cell<float>* cells [[buffer(cell_slot)]],
                       device const State<float>* input [[buffer(state_in_slot)]],
                       device State<float>* base [[buffer(rk_base_slot)]],
                       constant DeviceOptions& options [[buffer(options_slot)]],
                       device const Clock& clock [[buffer(clock_slot)]],
                       uint gid [[thread_position_in_grid]]) {
    if (clock.dt > 0.0f && gid < options.cells) {
        base[gid] = drag_half_step(cells[gid], input[gid], clock.dt);
    }
}

inline float limited_slope(float from_left, float to_right, float left_dx, float right_dx) {
    if (left_dx == 0.0f) {
        return right_dx == 0.0f ? 0.0f : to_right / right_dx;
    }
    if (right_dx == 0.0f) {
        return from_left / left_dx;
    }
    const float left = from_left / left_dx;
    const float right = to_right / right_dx;
    const float centered = (from_left + to_right) / (left_dx + right_dx);
    if (left > 0.0f && right > 0.0f) {
        return min(centered, 2.0f * min(left, right));
    }
    if (left < 0.0f && right < 0.0f) {
        return max(centered, 2.0f * max(left, right));
    }
    return 0.0f;
}

struct Slopes {
    float bed;
    float width;
    float side_slope;
    float stage;
    float velocity;
};

inline Face extrapolate(Cell<float> cell, Water water, Slopes slopes, float offset) {
    const float bed = cell.bed + slopes.bed * offset;
    const float width = cell.width + slopes.width * offset;
    const float side = cell.side_slope + slopes.side_slope * offset;
    const float equilibrium_depth = max(0.0f, water.h - (bed - cell.bed));
    const float h = water.h - (bed - cell.bed) + slopes.stage * offset;
    // Factored difference of pressure integrals at the reconstructed stage and
    // at the center stage, evaluated with the same side geometry.
    const float delta_p = hydro::detail::gravity<float>() * (h - equilibrium_depth) *
        (0.5f * width * (h + equilibrium_depth) +
         (side / 3.0f) * (h * h + h * equilibrium_depth + equilibrium_depth * equilibrium_depth));
    return {bed, width, side, h, water.u + slopes.velocity * offset, delta_p};
}

inline bool safe_face(Face face, Water center, float max_velocity_change) {
    return face.width > 0.0f && face.side_slope >= 0.0f &&
        face.depth > hydro::detail::dry_depth<float>() && face.depth <= 2.0f * center.h &&
        abs(face.velocity - center.u) <= max_velocity_change &&
        isfinite(face.pressure_correction);
}

inline Cell<float> face_geometry(Face face) {
    return {face.bed, face.width, face.side_slope, 0.0f, 0.0f, 0.0f};
}

inline State<float> face_state(Face face) {
    const float a = face.depth * (face.width + face.side_slope * face.depth);
    return {a, a * face.velocity};
}

inline Reconstruction reconstruct(uint gid, device const Cell<float>* cells,
                                  device const Links* links, device const State<float>* input) {
    const auto cell = cells[gid];
    const auto state = input[gid];
    const auto water = hydro::detail::water(cell, state);
    const Face center{cell.bed, cell.width, cell.side_slope, water.h, water.u, 0.0f};
    const auto link = links[gid];
    const bool has_left = (link.left & port_bit) == 0;
    const bool has_right = (link.right & port_bit) == 0;
    const auto left = has_left ? cells[link.left] : cell;
    const auto right = has_right ? cells[link.right] : cell;
    const auto wl = has_left ? hydro::detail::water(left, input[link.left]) : water;
    const auto wr = has_right ? hydro::detail::water(right, input[link.right]) : water;
    const float wet_limit = 10.0f * hydro::detail::dry_depth<float>();
    if (min(water.h, min(wl.h, wr.h)) <= wet_limit) {
        return {center, center};
    }
    const float dxl = has_left ? 0.5f * (left.dx + cell.dx) : 0.0f;
    const float dxr = has_right ? 0.5f * (right.dx + cell.dx) : 0.0f;
    const float bed_left = cell.bed - left.bed;
    const float bed_right = right.bed - cell.bed;
    const Slopes slopes{
        limited_slope(bed_left, bed_right, dxl, dxr),
        limited_slope(cell.width - left.width, right.width - cell.width, dxl, dxr),
        limited_slope(cell.side_slope - left.side_slope, right.side_slope - cell.side_slope, dxl, dxr),
        limited_slope(bed_left + (water.h - wl.h), bed_right + (wr.h - water.h), dxl, dxr),
        limited_slope(water.u - wl.u, wr.u - water.u, dxl, dxr),
    };
    const auto fl = extrapolate(cell, water, slopes, -0.5f * cell.dx);
    const auto fr = extrapolate(cell, water, slopes, 0.5f * cell.dx);
    // Bound the area available for Rusanov transport and the reconstructed wave
    // speed relative to the cell-center CFL estimate. Use a robust low-order
    // state for abrupt sections, wetting fronts and under-resolved end slopes.
    const float max_du = 0.5f * sqrt(hydro::detail::gravity<float>() * water.h);
    if (!safe_face(fl, water, max_du) || !safe_face(fr, water, max_du) ||
        face_state(fl).area + face_state(fr).area > 2.25f * state.area) {
        return {center, center};
    }
    return {fl, fr};
}

kernel void rk_reconstruct(device const Cell<float>* cells [[buffer(cell_slot)]],
                           device const Links* links [[buffer(link_slot)]],
                           device const State<float>* input [[buffer(state_in_slot)]],
                           device Reconstruction* reconstructions [[buffer(reconstruction_slot)]],
                           constant DeviceOptions& options [[buffer(options_slot)]],
                           device const Clock& clock [[buffer(clock_slot)]],
                           uint gid [[thread_position_in_grid]]) {
    if (clock.dt > 0.0f && gid < options.cells) {
        reconstructions[gid] = reconstruct(gid, cells, links, input);
    }
}

inline Face endpoint(Port port, device const Reconstruction* reconstructions) {
    const auto recon = reconstructions[port.cell];
    return port.end == left_end ? recon.left : recon.right;
}

inline void store_port_flux(uint port, PortFlux<float> flux, float correction,
                            device PortFlux<float>* fluxes, device atomic_uint& errors) {
    flux.momentum += correction;
    if (!finite_flux(flux)) {
        atomic_fetch_or_explicit(&errors, invalid_flux, memory_order_relaxed);
    }
    fluxes[port] = flux;
}

kernel void rk_series_endpoints(device const Port* ports [[buffer(port_slot)]],
                         device const Boundary<float>* boundaries [[buffer(boundary_slot)]],
                         device const BoundarySample<float>* samples [[buffer(boundary_sample_slot)]],
                         device const Junction* junctions [[buffer(junction_slot)]],
                         device const Reconstruction* reconstructions [[buffer(reconstruction_slot)]],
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
        const auto face = endpoint(port, reconstructions);
        const float time = clock.forcing_time + (phase == 0 ? 0.0f : dt);
        const auto flux = boundary_flux(face_geometry(face), face_state(face), port, boundary, time, samples);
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
        const auto f1 = endpoint(first, reconstructions);
        const auto f2 = endpoint(second, reconstructions);
        const auto f3 = endpoint(third, reconstructions);
        const auto flux = junction_flux(face_geometry(f1), face_state(f1), first,
                                        face_geometry(f2), face_state(f2), second,
                                        face_geometry(f3), face_state(f3), third);
        store_port_flux(junction.ports[0], flux.first, f1.pressure_correction, fluxes, errors);
        store_port_flux(junction.ports[1], flux.second, f2.pressure_correction, fluxes, errors);
        store_port_flux(junction.ports[2], flux.third, f3.pressure_correction, fluxes, errors);
    }
}

inline InterfaceFlux<float> muscl_flux(Face left, Face right) {
    auto flux = hydro::detail::reconstructed_flux(face_geometry(left), Water{left.depth, left.velocity},
                                                  face_geometry(right), Water{right.depth, right.velocity});
    flux.left_momentum += left.pressure_correction;
    flux.right_momentum += right.pressure_correction;
    return flux;
}

inline State<float> rk_euler(uint gid, float dt, Cell<float> cell, State<float> state,
                             device const Links* links, device const Reconstruction* reconstructions,
                             device const PortFlux<float>* fluxes) {
    const auto link = links[gid];
    const auto recon = reconstructions[gid];
    PortFlux<float> left;
    PortFlux<float> right;
    if (link.left & port_bit) {
        left = fluxes[link.left & ~port_bit];
    } else {
        const auto f = muscl_flux(reconstructions[link.left].right, recon.left);
        left = {f.mass, f.right_momentum};
    }
    if (link.right & port_bit) {
        right = fluxes[link.right & ~port_bit];
    } else {
        const auto f = muscl_flux(recon.right, reconstructions[link.right].left);
        right = {f.mass, f.left_momentum};
    }
    cell.manning = 0.0f; // Drag is advanced separately by two exact half steps.
    return advance(cell, state, left, right, dt);
}

kernel void rk_predict(device const Cell<float>* cells [[buffer(cell_slot)]],
                       device const Links* links [[buffer(link_slot)]],
                       device const State<float>* input [[buffer(rk_base_slot)]],
                       device State<float>* output [[buffer(rk_stage_slot)]],
                       device const Reconstruction* reconstructions [[buffer(reconstruction_slot)]],
                       device const PortFlux<float>* fluxes [[buffer(flux_slot)]],
                       constant DeviceOptions& options [[buffer(options_slot)]],
                       device const Clock& clock [[buffer(clock_slot)]],
                       device atomic_uint& errors [[buffer(error_slot)]],
                       uint gid [[thread_position_in_grid]]) {
    if (clock.dt > 0.0f && gid < options.cells) {
        const auto next = rk_euler(gid, clock.dt, cells[gid], input[gid], links, reconstructions, fluxes);
        if (!valid_state(next)) {
            atomic_fetch_or_explicit(&errors, invalid_rk_stage, memory_order_relaxed);
        }
        output[gid] = next;
    }
}

kernel void rk_finish(device const Cell<float>* cells [[buffer(cell_slot)]],
                      device const Links* links [[buffer(link_slot)]],
                      device const State<float>* base [[buffer(rk_base_slot)]],
                      device const State<float>* stage [[buffer(rk_stage_slot)]],
                      device State<float>* output [[buffer(state_out_slot)]],
                      device const Reconstruction* reconstructions [[buffer(reconstruction_slot)]],
                      device const PortFlux<float>* fluxes [[buffer(flux_slot)]],
                      constant DeviceOptions& options [[buffer(options_slot)]],
                      device const Clock& clock [[buffer(clock_slot)]],
                      device float* partials [[buffer(partial_slot)]],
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
    float rate = 0.0f;
    if (gid < options.cells) {
        const auto cell = cells[gid];
        const auto euler = rk_euler(gid, dt, cell, stage[gid], links, reconstructions, fluxes);
        if (!valid_state(euler)) {
            atomic_fetch_or_explicit(&errors, invalid_rk_stage, memory_order_relaxed);
        }
        const auto start = base[gid];
        const State<float> combined{0.5f * start.area + 0.5f * euler.area,
                                    0.5f * start.discharge + 0.5f * euler.discharge};
        const auto next = drag_half_step(cell, combined, dt);
        rate = checked_rate(next, cfl_rate(cell, next), errors);
        output[gid] = next;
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

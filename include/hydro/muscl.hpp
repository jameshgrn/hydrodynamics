#pragma once

#include "hydro/physics.hpp"

namespace hydro {

template<class T> inline bool valid_state(State<T> state) {
    return state.area >= T(0) && detail::isfinite_val(state.area) &&
           detail::isfinite_val(state.discharge);
}

template<class T> inline State<T> drag_half_step(Cell<T> cell, State<T> state, T dt) {
    if (state.area <= area(cell, detail::dry_depth<T>())) {
        state.discharge = T(0);
    } else if (cell.manning != T(0) && state.discharge != T(0)) {
        state.discharge = detail::manning_discharge(cell, state.area, state.discharge,
                                                    depth(cell, state.area), T(0.5) * dt);
    }
    return state;
}

template<class T>
inline T limited_slope(T from_left, T to_right, T left_dx, T right_dx) {
    if (left_dx == T(0)) {
        return right_dx == T(0) ? T(0) : to_right / right_dx;
    }
    if (right_dx == T(0)) {
        return from_left / left_dx;
    }
    const T left = from_left / left_dx;
    const T right = to_right / right_dx;
    const T centered = (from_left + to_right) / (left_dx + right_dx);
    if (left > T(0) && right > T(0)) {
        return detail::smaller(centered, T(2) * detail::smaller(left, right));
    }
    if (left < T(0) && right < T(0)) {
        return detail::larger(centered, T(2) * detail::larger(left, right));
    }
    return T(0);
}

template<class T> struct Slopes {
    T bed;
    T width;
    T side_slope;
    T stage;
    T velocity;
};

template<class T>
inline ReconstructedFace<T> extrapolate(Cell<T> cell, detail::Water<T> water,
                                        Slopes<T> slopes, T offset) {
    const T bed = cell.bed + slopes.bed * offset;
    const T width = cell.width + slopes.width * offset;
    const T side = cell.side_slope + slopes.side_slope * offset;
    const T equilibrium_depth = detail::larger(T(0), water.h - (bed - cell.bed));
    const T h = water.h - (bed - cell.bed) + slopes.stage * offset;
    // Factored difference of pressure integrals at the reconstructed stage and
    // at the center stage, evaluated with the same side geometry.
    const T delta_p = detail::gravity<T>() * (h - equilibrium_depth) *
        (T(0.5) * width * (h + equilibrium_depth) +
         (side / T(3)) * (h * h + h * equilibrium_depth + equilibrium_depth * equilibrium_depth));
    return {bed, width, side, h, water.u + slopes.velocity * offset, delta_p};
}

template<class T>
inline bool safe_face(ReconstructedFace<T> face, detail::Water<T> center,
                      T max_velocity_change) {
    return face.width > T(0) && face.side_slope >= T(0) &&
        face.depth > detail::dry_depth<T>() && face.depth <= T(2) * center.h &&
        detail::fabs(face.velocity - center.u) <= max_velocity_change &&
        detail::isfinite_val(face.pressure_correction);
}

template<class T> inline Cell<T> face_geometry(ReconstructedFace<T> face) {
    return {face.bed, face.width, face.side_slope, T(0), T(0), T(0)};
}

template<class T> inline State<T> face_state(ReconstructedFace<T> face) {
    const T a = face.depth * (face.width + face.side_slope * face.depth);
    return {a, a * face.velocity};
}

template<class T>
inline CellReconstruction<T> reconstruct_cell(Cell<T> cell, State<T> state,
                                              bool has_left, Cell<T> left, State<T> left_state,
                                              bool has_right, Cell<T> right, State<T> right_state) {
    const auto water = detail::water(cell, state);
    const ReconstructedFace<T> center{cell.bed, cell.width, cell.side_slope,
                                      water.h, water.u, T(0)};
    const auto wl = has_left ? detail::water(left, left_state) : water;
    const auto wr = has_right ? detail::water(right, right_state) : water;
    const T wet_limit = T(10) * detail::dry_depth<T>();
    if (detail::smaller(water.h, detail::smaller(wl.h, wr.h)) <= wet_limit) {
        return {center, center};
    }
    const T dxl = has_left ? T(0.5) * (left.dx + cell.dx) : T(0);
    const T dxr = has_right ? T(0.5) * (right.dx + cell.dx) : T(0);
    const T bed_left = cell.bed - left.bed;
    const T bed_right = right.bed - cell.bed;
    const Slopes<T> slopes{
        limited_slope(bed_left, bed_right, dxl, dxr),
        limited_slope(cell.width - left.width, right.width - cell.width, dxl, dxr),
        limited_slope(cell.side_slope - left.side_slope,
                      right.side_slope - cell.side_slope, dxl, dxr),
        limited_slope(bed_left + (water.h - wl.h), bed_right + (wr.h - water.h), dxl, dxr),
        limited_slope(water.u - wl.u, wr.u - water.u, dxl, dxr),
    };
    const auto fl = extrapolate(cell, water, slopes, -T(0.5) * cell.dx);
    const auto fr = extrapolate(cell, water, slopes, T(0.5) * cell.dx);
    // Bound the area available for Rusanov transport and the reconstructed wave
    // speed relative to the cell-center CFL estimate. Use a robust low-order
    // state for abrupt sections, wetting fronts and under-resolved end slopes.
    const T g = detail::gravity<T>();
    const T max_du = T(0.5) * detail::sqrt(g * water.h);
    const T al = face_state(fl).area;
    const T ar = face_state(fr).area;
    const T center_speed = detail::fabs(water.u) + detail::sqrt(g * water.h);
    const T left_speed = detail::fabs(fl.velocity) + detail::sqrt(g * fl.depth);
    const T right_speed = detail::fabs(fr.velocity) + detail::sqrt(g * fr.depth);
    const T face_speed = detail::larger(left_speed, right_speed);
    if (!safe_face(fl, water, max_du) || !safe_face(fr, water, max_du) ||
        (al + ar) * face_speed > T(2.15) * state.area * center_speed) {
        return {center, center};
    }
    return {fl, fr};
}

template<class T>
inline InterfaceFlux<T> muscl_flux(ReconstructedFace<T> left, ReconstructedFace<T> right) {
    auto flux = detail::reconstructed_flux(
        face_geometry(left), detail::Water<T>{left.depth, left.velocity},
        face_geometry(right), detail::Water<T>{right.depth, right.velocity});
    flux.left_momentum += left.pressure_correction;
    flux.right_momentum += right.pressure_correction;
    return flux;
}

template<class T>
inline ReconstructedFace<T> endpoint_face(Port port, CellReconstruction<T> recon) {
    return port.end == left_end ? recon.left : recon.right;
}

} // namespace hydro

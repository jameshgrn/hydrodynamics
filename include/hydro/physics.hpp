#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <cmath>
#include <limits>
#endif

#include "hydro/types.hpp"

namespace hydro {

namespace detail {

#ifdef __METAL_VERSION__
using metal::fabs;
using metal::sqrt;
#else
using std::fabs;
using std::sqrt;
#endif

template<class T> inline T smaller(T a, T b) { return a < b ? a : b; }
template<class T> inline T larger(T a, T b) { return a > b ? a : b; }
template<class T> inline bool isfinite_val(T value) {
#ifdef __METAL_VERSION__
    return metal::isfinite(value);
#else
    return std::isfinite(value);
#endif
}
template<class T> inline T gravity() { return T(9.80665); }
template<class T> inline T dry_depth() { return T(1e-5); }

template<class T> inline T positive_cbrt(T value) {
#ifdef __METAL_VERSION__
    return metal::powr(value, T(1) / T(3));
#else
    return std::cbrt(value);
#endif
}

template<class T> inline PortFlux<T> invalid_port() {
#ifdef __METAL_VERSION__
    const T nan = as_type<float>(0x7fc00000u);
#else
    const T nan = std::numeric_limits<T>::quiet_NaN();
#endif
    return {nan, nan};
}

template<class T> inline T pressure(T width, T side_slope, T h) {
    // Hydrostatic pressure integral per unit density.
    return gravity<T>() * h * h * (T(0.5) * width + (side_slope * h) / T(3));
}

template<class T> inline T wave_speed(T a, T width, T side_slope, T h) {
    return sqrt(gravity<T>() * a / (width + T(2) * side_slope * h));
}

template<class T> struct Water {
    T h;
    T u;
};

} // namespace detail

template<class T> inline T area(Cell<T> cell, T h) {
    return h * (cell.width + cell.side_slope * h);
}

template<class T> inline T depth(Cell<T> cell, T a) {
    // Rationalized positive root of m*h^2 + b*h - A = 0, also valid for m=0.
    return T(2) * a / (cell.width + detail::sqrt(cell.width * cell.width +
                                                T(4) * cell.side_slope * a));
}

namespace detail {

template<class T> inline Water<T> water(T h, State<T> state) {
    return {h, h > dry_depth<T>() ? state.discharge / state.area : T(0)};
}

template<class T> inline Water<T> water(Cell<T> cell, State<T> state) {
    return water(depth(cell, state.area), state);
}

template<class T> inline T rate(Cell<T> cell, Water<T> w) {
    // The face is no deeper than either reconstructed cell. sqrt(g*h) bounds its
    // gravity wave speed regardless of the two section shapes.
    return (fabs(w.u) + sqrt(gravity<T>() * w.h)) / cell.cfl_dx;
}

template<class T>
inline InterfaceFlux<T> reconstructed_flux(Cell<T> left, Water<T> wl,
                                           Cell<T> right, Water<T> wr) {
    const T bed_step = right.bed - left.bed;
    const T hl = larger(T(0), wl.h - larger(T(0), bed_step));
    const T hr = larger(T(0), wr.h - larger(T(0), -bed_step));
    const bool wet_l = hl > dry_depth<T>();
    const bool wet_r = hr > dry_depth<T>();
    if (!wet_l && !wet_r) {
        return {T(0), T(0), T(0)};
    }
    const T width = smaller(left.width, right.width);
    const T side_slope = smaller(left.side_slope, right.side_slope);
    const T al = hl * (width + side_slope * hl);
    const T ar = hr * (width + side_slope * hr);
    const T ul = wet_l ? wl.u : T(0);
    const T ur = wet_r ? wr.u : T(0);
    const T ql = ul * al;
    const T qr = ur * ar;
    const T cl = wet_l ? wave_speed(al, width, side_slope, hl) : T(0);
    const T cr = wet_r ? wave_speed(ar, width, side_slope, hr) : T(0);

    const T a_minus = (wet_l && wet_r) ? smaller(ul - cl, ur - cr) : (wet_l ? ul - cl : ur - cr);
    const T a_plus  = (wet_l && wet_r) ? larger(ul + cl, ur + cr)  : (wet_l ? ul + cl : ur + cr);
    const T sl = smaller(T(0), a_minus);
    const T sr = larger(T(0), a_plus);
    const T span = sr - sl;
    if (!(span > T(0))) {
        return {T(0), T(0), T(0)};
    }
    const T inv_span = T(1) / span;
    const T sl_sr = sl * sr;
    const T mass = (sr * ql - sl * qr + sl_sr * (ar - al)) * inv_span;
    const T advection = (sr * ql * ul - sl * qr * ur + sl_sr * (qr - ql)) * inv_span;
    const T dp = pressure(width, side_slope, hr) - pressure(width, side_slope, hl);
    // Subtract each side's hydrostatic pressure in factored form so lake-at-rest cancels to exact zero:
    // F_Q^HLL - P_L = advection - (sl / (sr - sl)) * (P_R - P_L)
    // F_Q^HLL - P_R = advection - (sr / (sr - sl)) * (P_R - P_L)
    return {mass, advection - (sl * inv_span) * dp, advection - (sr * inv_span) * dp};
}

template<class T> inline T outward_sign(Port port) {
    return port.end == right_end ? T(1) : T(-1);
}

template<class T> inline T impedance(Cell<T> cell, State<T> state, Water<T> w, T sign) {
    const T top_width = cell.width + T(2) * cell.side_slope * w.h;
    const T c = sqrt(gravity<T>() * state.area / top_width);
    // One incoming and one outgoing characteristic are required at open ports.
    return w.h > dry_depth<T>() && fabs(w.u) < c ? top_width * (c - sign * w.u) : T(0);
}

template<class T> inline PortFlux<T> open_port(Cell<T> cell, Water<T> w, T h, T q) {
    if (!(h > dry_depth<T>())) {
        return invalid_port<T>();
    }
    return {q, q * (q / area(cell, h)) + pressure(cell.width, cell.side_slope, h) -
                                           pressure(cell.width, cell.side_slope, w.h)};
}

template<class T>
inline T eval_hydrograph(T base, T amplitude, T start, T duration,
                         Index first_sample, Index sample_count, T time,
#ifdef __METAL_VERSION__
                         device
#endif
                         const BoundarySample<T>* samples) {
    if (sample_count != 0) {
        Index lo = first_sample;
        Index hi = lo + sample_count - 1;
        if (time <= samples[lo].time) return samples[lo].value;
        if (time >= samples[hi].time) return samples[hi].value;
        while (hi - lo > 1) {
            const Index mid = lo + (hi - lo) / 2;
            if (time < samples[mid].time) hi = mid;
            else lo = mid;
        }
        const auto left = samples[lo];
        const auto right = samples[hi];
        const T fraction = (time - left.time) / (right.time - left.time);
        return left.value + fraction * (right.value - left.value);
    }
    if (amplitude == T(0) || time <= start || duration <= T(0)) {
        return base;
    }
    const T x = (time - start) / duration;
    if (x >= T(1)) {
        return base;
    }
    const T shape = T(4) * x * (T(1) - x);
    return base + amplitude * shape * shape;
}

template<class T> inline T forcing(Boundary<T> boundary, T time,
#ifdef __METAL_VERSION__
                                   device
#endif
                                   const BoundarySample<T>* samples) {
    return eval_hydrograph(boundary.base, boundary.amplitude, boundary.start, boundary.duration,
                           boundary.first_sample, boundary.sample_count, time, samples);
}

template<class T> inline T lateral_discharge(LateralSource<T> source, T time,
#ifdef __METAL_VERSION__
                                             device
#endif
                                             const BoundarySample<T>* samples) {
    return source.scale * eval_hydrograph(source.base, source.amplitude, source.start,
                                          source.duration, source.first_sample,
                                          source.sample_count, time, samples);
}

template<class T>
struct LateralIncrement {
    T delta_area;      // Realized lateral area change (m^2)
    T delta_discharge; // Realized lateral momentum/discharge change (m^3/s)
    T volume;          // Realized lateral volume entering domain (m^3)
    bool clamped_to_dry;
};

template<class T>
inline LateralIncrement<T> resolve_lateral(Cell<T> cell, T u_streamwise,
                                           T a_available, T q_lat, T dt) {
    if (q_lat == T(0)) {
        return {T(0), T(0), T(0), false};
    }
    const T raw_da = (dt / cell.dx) * q_lat;
    if (raw_da >= T(0)) {
        // Lateral inflow enters normal to bank with zero streamwise momentum.
        return {raw_da, T(0), dt * q_lat, false};
    }
    if (-raw_da < a_available) {
        // Lateral outflow leaves carrying the cell's streamwise velocity u.
        return {raw_da, u_streamwise * raw_da, dt * q_lat, false};
    }
    // Sink exceeds remaining water in cell: clamp area to 0 and record exact realized volume.
    const T da = -a_available;
    return {da, u_streamwise * da, -a_available * cell.dx, true};
}

} // namespace detail

template<class T> inline T cfl_rate(Cell<T> cell, State<T> state) {
    return detail::rate(cell, detail::water(cell, state));
}

template<class T>
inline InterfaceFlux<T> interior_flux(Cell<T> left, State<T> left_state,
                                      Cell<T> right, State<T> right_state) {
    return detail::reconstructed_flux(left, detail::water(left, left_state),
                                      right, detail::water(right, right_state));
}

template<class T>
inline PortFlux<T> boundary_flux(Cell<T> cell, State<T> state, Port port,
                                 Boundary<T> boundary, T time,
#ifdef __METAL_VERSION__
                                 device
#endif
                                 const BoundarySample<T>* samples) {
    const auto w = detail::water(cell, state);
    const T sign = detail::outward_sign<T>(port);
    if (boundary.kind == wall_boundary) {
        // The homogeneous flux with a mirror state gives zero mass flow.
        const T q = w.u * state.area;
        const T speed = detail::fabs(w.u) + detail::wave_speed(state.area, cell.width,
                                                             cell.side_slope, w.h);
        return {T(0), q * (w.u + sign * speed)};
    }

    const T k = detail::impedance(cell, state, w, sign);
    if (!(k > T(0))) {
        return detail::invalid_port<T>();
    }
    const T prescribed = detail::forcing(boundary, time, samples);
    if (boundary.kind == stage_boundary) {
        const T h = prescribed - cell.bed;
        const T q = state.discharge - sign * k * (h - w.h);
        return detail::open_port(cell, w, h, q);
    }
    const T h = w.h + sign * (state.discharge - prescribed) / k;
    return detail::open_port(cell, w, h, prescribed);
}

template<class T>
inline JunctionFlux<T> junction_flux(Cell<T> first, State<T> first_state, Port first_port,
                                     Cell<T> second, State<T> second_state, Port second_port,
                                     Cell<T> third, State<T> third_state, Port third_port) {
    const auto w1 = detail::water(first, first_state);
    const auto w2 = detail::water(second, second_state);
    const auto w3 = detail::water(third, third_state);
    const T s1 = detail::outward_sign<T>(first_port);
    const T s2 = detail::outward_sign<T>(second_port);
    const T s3 = detail::outward_sign<T>(third_port);
    const T k1 = detail::impedance(first, first_state, w1, s1);
    const T k2 = detail::impedance(second, second_state, w2, s2);
    const T k3 = detail::impedance(third, third_state, w3, s3);
    if (!(k1 > T(0) && k2 > T(0) && k3 > T(0))) {
        const auto invalid = detail::invalid_port<T>();
        return {invalid, invalid, invalid};
    }

    // Solve the sum of outward discharges for a common junction stage. Work
    // relative to the first cell's surface to retain small differences in FP32.
    const T difference2 = (first.bed - second.bed) + (w1.h - w2.h);
    const T difference3 = (first.bed - third.bed) + (w1.h - w3.h);
    const T base1 = s1 * first_state.discharge;
    const T base2 = s2 * second_state.discharge;
    const T base3 = s3 * third_state.discharge;
    const T shift1 = (base1 + base2 + base3 - k2 * difference2 - k3 * difference3) /
                     (k1 + k2 + k3);
    const T shift2 = shift1 + difference2;
    const T shift3 = shift1 + difference3;
    const T out1 = base1 - k1 * shift1;
    const T out2 = base2 - k2 * shift2;
    const T out3 = -(out1 + out2);
    return {detail::open_port(first, w1, w1.h + shift1, s1 * out1),
            detail::open_port(second, w2, w2.h + shift2, s2 * out2),
            detail::open_port(third, w3, w3.h + shift3, s3 * out3)};
}

namespace detail {

template<class T> struct UpdatedCell {
    State<T> state;
    T h;
};

template<class T> inline T manning_coeff(Cell<T> cell, T a, T h) {
    const T perimeter = cell.width + T(2) * h * sqrt(T(1) + cell.side_slope * cell.side_slope);
    const T radius = a / perimeter;
    return gravity<T>() * cell.manning * cell.manning / (a * radius * positive_cbrt(radius));
}

// Exact sign-preserving root of Q + alpha * |Q| * Q = rhs for alpha >= 0.
template<class T> inline T solve_quadratic_drag(T rhs, T alpha) {
    if (rhs == T(0) || alpha <= T(0)) {
        return rhs;
    }
    return (T(2) * rhs) / (T(1) + sqrt(T(1) + T(4) * alpha * fabs(rhs)));
}

template<class T> inline T manning_discharge(Cell<T> cell, T a, T q, T h, T dt) {
    return solve_quadratic_drag(q, dt * manning_coeff(cell, a, h));
}

// The fused Metal update needs the new depth for both drag and the next CFL bound.
template<bool KeepDepth, class T>
inline UpdatedCell<T> advance_cell(Cell<T> cell, State<T> state, PortFlux<T> left,
                                   PortFlux<T> right, T dt) {
    const T ratio = dt / cell.dx;
    const T a = state.area + ratio * (left.mass - right.mass);
    T q = state.discharge + ratio * (left.momentum - right.momentum);
    if (a >= T(0) && a <= area(cell, dry_depth<T>())) {
        // Preserve all mass while removing numerically unsupported dry momentum.
        return {{a, T(0)}, KeepDepth ? depth(cell, a) : T(0)};
    }
    const bool has_drag = cell.manning != T(0) && q != T(0) && a > T(0);
    const T h = KeepDepth || has_drag ? depth(cell, a) : T(0);
    if (has_drag) {
        q = manning_discharge(cell, a, q, h, dt);
    }
    return {{a, q}, h};
}

} // namespace detail

template<class T>
inline State<T> advance(Cell<T> cell, State<T> state, PortFlux<T> left,
                        PortFlux<T> right, T dt) {
    return detail::advance_cell<false>(cell, state, left, right, dt).state;
}

} // namespace hydro

#include "hydro/model.hpp"
#include "hydro/muscl.hpp"
#include "hydro/physics.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace hydro {

void set_cfl_lengths(Case& input) {
    const std::size_t count = input.cells.size();
    for (std::size_t i = 0; i < count; ++i) {
        auto& cell = input.cells[i];
        cell.cfl_dx = cell.dx;
        if (i >= input.links.size()) {
            continue;
        }
        const auto [left, right] = input.links[i];
        if (!(left & port_bit) && left < count) {
            cell.cfl_dx = std::min(cell.cfl_dx, input.cells[left].dx);
        }
        if (!(right & port_bit) && right < count) {
            cell.cfl_dx = std::min(cell.cfl_dx, input.cells[right].dx);
        }
    }
    for (const auto& junction : input.junctions) {
        bool valid = true;
        for (Index port_id : junction.ports) {
            if (port_id >= input.ports.size() || input.ports[port_id].cell >= count) {
                valid = false;
                break;
            }
        }
        if (!valid) {
            continue;
        }
        double min_dx = input.cells[input.ports[junction.ports[0]].cell].dx;
        min_dx = std::min(min_dx, input.cells[input.ports[junction.ports[1]].cell].dx);
        min_dx = std::min(min_dx, input.cells[input.ports[junction.ports[2]].cell].dx);
        for (Index port_id : junction.ports) {
            auto& cell = input.cells[input.ports[port_id].cell];
            cell.cfl_dx = std::min(cell.cfl_dx, min_dx);
        }
    }
}

std::vector<double> sample_times(const Options& options) {
    const double duration = options.duration;
    const double interval = options.sample_interval;
    if (!std::isfinite(duration) || !std::isfinite(interval) || duration <= 0 || interval <= 0) {
        throw std::invalid_argument("duration and sample interval must be finite and positive");
    }
    if (duration / interval > 1'000'000) {
        throw std::invalid_argument("too many hydrograph samples");
    }
    std::vector<double> times{0.0};
    for (std::size_t i = 1; i * interval < duration; ++i) {
        times.push_back(i * interval);
    }
    times.push_back(duration);
    return times;
}

void validate(const Case& input, const Options& options) {
    sample_times(options);
    if (!std::isfinite(options.cfl) || options.cfl <= 0 || options.cfl > 0.5 ||
        !std::isfinite(options.max_step) || options.max_step <= 0 ||
        options.batch_steps > 4096 || options.cpu_threads > 1024) {
        throw std::invalid_argument("invalid CFL, maximum step, batch size, or CPU thread count");
    }

    const std::size_t count = input.cells.size();
    if (count == 0 || count >= port_bit || input.ports.size() >= port_bit ||
        input.initial.size() != count || input.links.size() != count) {
        throw std::invalid_argument("inconsistent cell, state, or link tables");
    }
    for (Index i = 0; i < count; ++i) {
        const auto& cell = input.cells[i];
        const auto& state = input.initial[i];
        if (!std::isfinite(cell.bed) || !std::isfinite(cell.width) || cell.width <= 0 ||
            !std::isfinite(cell.side_slope) || cell.side_slope < 0 ||
            !std::isfinite(cell.dx) || cell.dx <= 0 ||
            !std::isfinite(cell.cfl_dx) || cell.cfl_dx <= 0 || cell.cfl_dx > cell.dx ||
            !std::isfinite(cell.manning) || cell.manning < 0 ||
            !std::isfinite(cell.storage_depth) || cell.storage_depth < 0 ||
            !std::isfinite(cell.storage_slope) || cell.storage_slope < 0 ||
            !std::isfinite(state.area) || state.area < 0 || !std::isfinite(state.discharge) ||
            (state.area == 0 && state.discharge != 0)) {
            throw std::invalid_argument("invalid section or initial state at cell " + std::to_string(i));
        }
        const auto links = input.links[i];
        for (Index end : {left_end, right_end}) {
            const Index link = end == left_end ? links.left : links.right;
            if (link & port_bit) {
                const Index port = link & ~port_bit;
                if (port >= input.ports.size() || input.ports[port].cell != i ||
                    input.ports[port].end != end) {
                    throw std::invalid_argument("cell link does not match its endpoint");
                }
                continue;
            }
            if (link >= count || link == i || cell.cfl_dx > input.cells[link].dx ||
                (end == left_end ? input.links[link].right : input.links[link].left) != i) {
                throw std::invalid_argument("invalid interior link or CFL length");
            }
        }
    }

    std::vector<bool> assigned(input.ports.size());
    const auto assign = [&](Index id) -> Port {
        if (id >= input.ports.size() || assigned[id]) {
            throw std::invalid_argument("invalid or duplicate endpoint assignment");
        }
        const auto port = input.ports[id];
        if (port.cell >= count || port.end > right_end ||
            (port.end == left_end ? input.links[port.cell].left : input.links[port.cell].right)
                != (port_bit | id)) {
            throw std::invalid_argument("endpoint is missing its cell link");
        }
        assigned[id] = true;
        return port;
    };
    for (const auto& junction : input.junctions) {
        unsigned right_ends = 0;
        for (Index port : junction.ports) {
            right_ends += assign(port).end == right_end;
        }
        if (right_ends == 0 || right_ends == 3) {
            throw std::invalid_argument("a three-way junction needs both left and right reach ends");
        }
        for (Index port_a : junction.ports) {
            const double cfl_dx = input.cells[input.ports[port_a].cell].cfl_dx;
            for (Index port_b : junction.ports) {
                if (cfl_dx > input.cells[input.ports[port_b].cell].dx) {
                    throw std::invalid_argument("invalid junction CFL length");
                }
            }
        }
    }
    for (const auto& boundary : input.boundaries) {
        assign(boundary.port);
        if (boundary.kind > wall_boundary || !std::isfinite(boundary.base) ||
            !std::isfinite(boundary.amplitude) || !std::isfinite(boundary.start) ||
            !std::isfinite(boundary.duration) || boundary.duration < 0 ||
            (boundary.amplitude != 0 && boundary.duration == 0)) {
            throw std::invalid_argument("invalid boundary hydrograph");
        }
        if (boundary.sample_count == 0) continue;
        const std::size_t first = boundary.first_sample;
        const std::size_t length = boundary.sample_count;
        if (boundary.kind == wall_boundary || boundary.amplitude != 0 || length < 2 ||
            input.boundary_samples.size() >= port_bit || first >= input.boundary_samples.size() ||
            length > input.boundary_samples.size() - first) {
            throw std::invalid_argument("invalid boundary series span");
        }
        const auto end = first + length;
        for (auto i = first; i < end; ++i) {
            const auto sample = input.boundary_samples[i];
            if (!std::isfinite(sample.time) || !std::isfinite(sample.value) ||
                (i != first && !(sample.time > input.boundary_samples[i - 1].time))) {
                throw std::invalid_argument("boundary series needs finite values and increasing times");
            }
        }
        if (input.boundary_samples[first].time > 0 || input.boundary_samples[end - 1].time < options.duration) {
            throw std::invalid_argument("boundary series must cover the simulation time");
        }
    }
    for (bool used : assigned) {
        if (!used) {
            throw std::invalid_argument("unassigned endpoint");
        }
    }
    for (Index gauge : input.gauges) {
        if (gauge >= count) {
            throw std::invalid_argument("gauge references an invalid cell");
        }
    }
    if (input.sources.size() >= port_bit) {
        throw std::invalid_argument("too many lateral sources");
    }
    for (const auto& src : input.sources) {
        if (src.cell >= count) {
            throw std::invalid_argument("lateral source references an invalid cell");
        }
        if (!std::isfinite(src.base) || !std::isfinite(src.amplitude) ||
            !std::isfinite(src.start) || !std::isfinite(src.duration) ||
            !std::isfinite(src.scale) || src.duration < 0 ||
            (src.amplitude != 0 && src.duration == 0)) {
            throw std::invalid_argument("invalid lateral source hydrograph");
        }
        if (src.sample_count == 0) continue;
        const std::size_t first = src.first_sample;
        const std::size_t length = src.sample_count;
        if (src.amplitude != 0 || length < 2 ||
            input.boundary_samples.size() >= port_bit ||
            first >= input.boundary_samples.size() ||
            length > input.boundary_samples.size() - first) {
            throw std::invalid_argument("invalid lateral source series span");
        }
        const auto end = first + length;
        for (auto i = first; i < end; ++i) {
            const auto sample = input.boundary_samples[i];
            if (!std::isfinite(sample.time) || !std::isfinite(sample.value) ||
                (i != first && !(sample.time > input.boundary_samples[i - 1].time))) {
                throw std::invalid_argument("lateral source series needs finite values and increasing times");
            }
        }
        if (input.boundary_samples[first].time > 0 || input.boundary_samples[end - 1].time < options.duration) {
            throw std::invalid_argument("lateral source series must cover the simulation time");
        }
    }
}

namespace {

std::string fmt6(double value) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(6) << value;
    return out.str();
}

const char* end_label(Index end) {
    return end == left_end ? "left" : "right";
}

const char* kind_label(Index kind) {
    if (kind == discharge_boundary) {
        return "discharge";
    }
    if (kind == stage_boundary) {
        return "stage";
    }
    return "wall";
}

template<class T>
bool is_finite_flux(PortFlux<T> flux) {
    return std::isfinite(flux.mass) && std::isfinite(flux.momentum);
}

template<class T>
std::string describe_adjacent_failure(Cell<T> cell, State<T> st, Port port) {
    if (!std::isfinite(st.area) || !std::isfinite(st.discharge) || st.area < T(0)) {
        return "has nonfinite or negative adjacent state (area=" +
               fmt6(static_cast<double>(st.area)) + ", discharge=" +
               fmt6(static_cast<double>(st.discharge)) + ")";
    }
    const auto w = detail::water(cell, st);
    if (!(w.h > detail::dry_depth<T>())) {
        return "has dry adjacent state (depth=" + fmt6(static_cast<double>(w.h)) +
               " m, bed=" + fmt6(static_cast<double>(cell.bed)) +
               " m); open ports require depth > 1e-5 m and Fr < 1";
    }
    const T a_conv = conveyance_area(cell, w.h);
    const T top_width = cell.width + T(2) * cell.side_slope * w.h;
    const T c = detail::sqrt(detail::gravity<T>() * a_conv / top_width);
    const T absu = detail::fabs(w.u);
    if (!std::isfinite(c) || !std::isfinite(w.u) || !(absu < c)) {
        const double fr = c > T(0) ? static_cast<double>(absu / c) :
                                     std::numeric_limits<double>::infinity();
        return "has supercritical adjacent state (depth=" + fmt6(static_cast<double>(w.h)) +
               " m, |u|=" + fmt6(static_cast<double>(absu)) +
               " m/s, c=" + fmt6(static_cast<double>(c)) +
               " m/s, Fr=" + fmt6(fr) + " >= 1)";
    }
    const T k = detail::impedance(cell, st, w, detail::outward_sign<T>(port));
    if (!std::isfinite(k) || !(k > T(0))) {
        return "has nonpositive characteristic impedance (k=" +
               fmt6(static_cast<double>(k)) + ")";
    }
    return {};
}

template<class T>
std::pair<Cell<T>, State<T>> port_face_state(const std::vector<Cell<T>>& cells,
                                             const std::vector<State<T>>& states,
                                             const std::vector<Links>& links,
                                             Port port, bool muscl_endpoint) {
    const auto cell = cells[port.cell];
    const auto st = states[port.cell];
    if (!muscl_endpoint || port.cell >= links.size()) {
        return {cell, st};
    }
    const auto link = links[port.cell];
    const bool has_left = (link.left & port_bit) == 0 && link.left < cells.size();
    const bool has_right = (link.right & port_bit) == 0 && link.right < cells.size();
    const auto recon = reconstruct_cell(
        cell, st,
        has_left, has_left ? cells[link.left] : cell,
        has_left ? states[link.left] : st,
        has_right, has_right ? cells[link.right] : cell,
        has_right ? states[link.right] : st);
    const auto face = endpoint_face(port, recon);
    return {face_geometry(face), face_state(face)};
}

template<class T>
std::string diagnose_in_precision(const Case& input, const std::vector<State<double>>& state_d,
                                  double time_d, bool fp32_note, bool muscl_endpoint) {
    const std::size_t cell_count = input.cells.size();
    if (state_d.size() != cell_count) {
        return "at t=" + fmt6(time_d) + " s: state vector size (" + std::to_string(state_d.size()) +
               ") does not match cell count (" + std::to_string(cell_count) + ")";
    }

    std::vector<Cell<T>> cells;
    std::vector<State<T>> states;
    std::vector<Boundary<T>> boundaries;
    std::vector<BoundarySample<T>> samples;
    cells.reserve(cell_count);
    states.reserve(cell_count);
    boundaries.reserve(input.boundaries.size());
    samples.reserve(input.boundary_samples.size());

    for (const auto& c : input.cells) {
        cells.push_back({static_cast<T>(c.bed), static_cast<T>(c.width),
                         static_cast<T>(c.side_slope), static_cast<T>(c.dx),
                         static_cast<T>(c.manning), static_cast<T>(c.cfl_dx),
                         static_cast<T>(c.storage_depth), static_cast<T>(c.storage_slope)});
    }
    for (const auto& s : state_d) {
        states.push_back({static_cast<T>(s.area), static_cast<T>(s.discharge)});
    }
    for (const auto& b : input.boundaries) {
        boundaries.push_back({b.port, b.kind, static_cast<T>(b.base), static_cast<T>(b.amplitude),
                              static_cast<T>(b.start), static_cast<T>(b.duration),
                              b.first_sample, b.sample_count});
    }
    for (const auto& pt : input.boundary_samples) {
        samples.push_back({static_cast<T>(pt.time), static_cast<T>(pt.value)});
    }

    const T time_t = static_cast<T>(time_d);
    const BoundarySample<T>* samples_ptr = samples.empty() ? nullptr : samples.data();
    std::string suffix;
    if (muscl_endpoint) {
        suffix += " [MUSCL endpoint face]";
    }
    if (fp32_note) {
        suffix += " [in FP32]";
    }

    for (std::size_t idx = 0; idx < boundaries.size(); ++idx) {
        const auto boundary = boundaries[idx];
        if (boundary.port >= input.ports.size()) {
            continue;
        }
        const auto port = input.ports[boundary.port];
        if (port.cell >= cell_count) {
            continue;
        }
        const auto [cell, st] = port_face_state(cells, states, input.links, port, muscl_endpoint);
        const auto flux = boundary_flux(cell, st, port, boundary, time_t, samples_ptr);
        if (is_finite_flux(flux)) {
            continue;
        }
        std::string prefix = "at t=" + fmt6(time_d) + " s: boundary " + std::to_string(idx) +
                             " (port " + std::to_string(boundary.port) + ", cell " +
                             std::to_string(port.cell) + " " + end_label(port.end) +
                             ", kind=" + kind_label(boundary.kind) + ") ";
        if (boundary.kind == wall_boundary) {
            return prefix + "produced nonfinite wall flux (area=" +
                   fmt6(static_cast<double>(st.area)) + ", discharge=" +
                   fmt6(static_cast<double>(st.discharge)) + ")" + suffix;
        }
        const std::string adj = describe_adjacent_failure(cell, st, port);
        if (!adj.empty()) {
            return prefix + adj + suffix;
        }
        const auto w = detail::water(cell, st);
        const T sign = detail::outward_sign<T>(port);
        const T k = detail::impedance(cell, st, w, sign);
        const T prescribed = detail::forcing(boundary, time_t, samples_ptr);
        if (boundary.kind == stage_boundary) {
            const T h = prescribed - cell.bed;
            return prefix + "prescribed depth=" + fmt6(static_cast<double>(h)) +
                   " m <= 1e-5 m (stage=" + fmt6(static_cast<double>(prescribed)) +
                   " m, bed=" + fmt6(static_cast<double>(cell.bed)) + " m)" + suffix;
        }
        const T h = w.h + sign * (st.discharge - prescribed) / k;
        return prefix + "prescribed discharge=" + fmt6(static_cast<double>(prescribed)) +
               " m^3/s yields port depth=" + fmt6(static_cast<double>(h)) +
               " m <= 1e-5 m (adjacent depth=" + fmt6(static_cast<double>(w.h)) + " m)" + suffix;
    }

    for (std::size_t idx = 0; idx < input.junctions.size(); ++idx) {
        const auto junction = input.junctions[idx];
        bool valid_ports = true;
        for (Index pid : junction.ports) {
            if (pid >= input.ports.size() || input.ports[pid].cell >= cell_count) {
                valid_ports = false;
                break;
            }
        }
        if (!valid_ports) {
            continue;
        }
        const Port p1 = input.ports[junction.ports[0]];
        const Port p2 = input.ports[junction.ports[1]];
        const Port p3 = input.ports[junction.ports[2]];
        const auto [c1, s1] = port_face_state(cells, states, input.links, p1, muscl_endpoint);
        const auto [c2, s2] = port_face_state(cells, states, input.links, p2, muscl_endpoint);
        const auto [c3, s3] = port_face_state(cells, states, input.links, p3, muscl_endpoint);
        const auto jflux = junction_flux(c1, s1, p1, c2, s2, p2, c3, s3, p3);
        if (is_finite_flux(jflux.first) && is_finite_flux(jflux.second) &&
            is_finite_flux(jflux.third)) {
            continue;
        }
        const Port ports_arr[3]{p1, p2, p3};
        const Cell<T> cells_arr[3]{c1, c2, c3};
        const State<T> states_arr[3]{s1, s2, s3};
        std::string details;
        for (int k = 0; k < 3; ++k) {
            const std::string adj = describe_adjacent_failure(cells_arr[k], states_arr[k], ports_arr[k]);
            if (!adj.empty()) {
                if (!details.empty()) {
                    details += "; ";
                }
                details += "port " + std::to_string(junction.ports[k]) + " (cell " +
                           std::to_string(ports_arr[k].cell) + " " + end_label(ports_arr[k].end) +
                           ") " + adj;
            }
        }
        if (details.empty()) {
            const auto w1 = detail::water(c1, s1);
            const auto w2 = detail::water(c2, s2);
            const auto w3 = detail::water(c3, s3);
            const T sig1 = detail::outward_sign<T>(p1);
            const T sig2 = detail::outward_sign<T>(p2);
            const T sig3 = detail::outward_sign<T>(p3);
            const T k1 = detail::impedance(c1, s1, w1, sig1);
            const T k2 = detail::impedance(c2, s2, w2, sig2);
            const T k3 = detail::impedance(c3, s3, w3, sig3);
            const T diff2 = (c1.bed - c2.bed) + (w1.h - w2.h);
            const T diff3 = (c1.bed - c3.bed) + (w1.h - w3.h);
            const T base1 = sig1 * s1.discharge;
            const T base2 = sig2 * s2.discharge;
            const T base3 = sig3 * s3.discharge;
            const T shift1 = (base1 + base2 + base3 - k2 * diff2 - k3 * diff3) / (k1 + k2 + k3);
            const T h_ports[3]{w1.h + shift1, w2.h + shift1 + diff2, w3.h + shift1 + diff3};
            for (int k = 0; k < 3; ++k) {
                if (!(h_ports[k] > detail::dry_depth<T>())) {
                    if (!details.empty()) {
                        details += "; ";
                    }
                    details += "port " + std::to_string(junction.ports[k]) + " (cell " +
                               std::to_string(ports_arr[k].cell) + " " + end_label(ports_arr[k].end) +
                               ") common-stage depth=" + fmt6(static_cast<double>(h_ports[k])) +
                               " m <= 1e-5 m (bed=" + fmt6(static_cast<double>(cells_arr[k].bed)) + " m)";
                }
            }
        }
        if (details.empty()) {
            details = "nonfinite port flux";
        }
        return "at t=" + fmt6(time_d) + " s: junction " + std::to_string(idx) +
               " (ports " + std::to_string(junction.ports[0]) + ", " +
               std::to_string(junction.ports[1]) + ", " + std::to_string(junction.ports[2]) +
               "; cells " + std::to_string(p1.cell) + ", " + std::to_string(p2.cell) + ", " +
               std::to_string(p3.cell) + ") failed common-stage subcritical closure (" +
               details + ")" + suffix;
    }

    return {};
}

} // namespace

std::string describe_flux_failure(const Case& input, const std::vector<State<double>>& state, double time) {
    for (bool muscl : {false, true}) {
        if (auto msg = diagnose_in_precision<double>(input, state, time, false, muscl); !msg.empty()) {
            return msg;
        }
        if (auto msg = diagnose_in_precision<float>(input, state, time, true, muscl); !msg.empty()) {
            return msg;
        }
    }
    return "at t=" + fmt6(time) + " s: no failing boundary or junction port identified for supplied state";
}

} // namespace hydro

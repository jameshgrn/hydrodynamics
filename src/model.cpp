#include "hydro/model.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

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
        options.batch_steps == 0 || options.batch_steps > 4096 || options.cpu_threads > 1024) {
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
}

} // namespace hydro

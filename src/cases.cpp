#include "hydro/model.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace hydro {
namespace {

struct Reach {
    Index first = 0;
    Index last = 0;
    Index inlet = 0;
    Index outlet = 0;
    Index leaf_count = 1;
    double discharge = 0.0;
    double inlet_stage = 0.0;
};

double unit_random(std::uint64_t& seed) {
    // SplitMix64 with an explicit integer-to-double mapping.
    seed += 0x9e3779b97f4a7c15ULL;
    std::uint64_t bits = seed;
    bits = (bits ^ (bits >> 30)) * 0xbf58476d1ce4e5b9ULL;
    bits = (bits ^ (bits >> 27)) * 0x94d049bb133111ebULL;
    return static_cast<double>((bits ^ (bits >> 31)) >> 11) * 0x1p-53;
}

void set_cfl_lengths(Case& input) {
    for (Index i = 0; i < input.cells.size(); ++i) {
        const auto [left, right] = input.links[i];
        auto& cell = input.cells[i];
        cell.cfl_dx = cell.dx;
        if (!(left & port_bit)) cell.cfl_dx = std::min(cell.cfl_dx, input.cells[left].dx);
        if (!(right & port_bit)) cell.cfl_dx = std::min(cell.cfl_dx, input.cells[right].dx);
    }
}

} // namespace

Case make_network(Index cell_count, std::uint64_t seed, double duration) {
    if (cell_count == 0 || cell_count >= port_bit || !std::isfinite(duration) || duration <= 0.0) {
        throw std::invalid_argument("synthetic network needs a positive cell count and duration");
    }

    // Every interior node has two upstream reaches. Growing the tree keeps the
    // number of cells per reach, and the proportion of junction work, comparable.
    const Index leaf_count = std::max(Index{1}, cell_count / 160);
    const Index first_leaf = leaf_count - 1;
    const Index reach_count = 2 * leaf_count - 1;
    std::vector<Reach> reaches(reach_count);
    for (Index r = reach_count; r-- > 0;) {
        Reach& reach = reaches[r];
        if (r >= first_leaf) {
            reach.discharge = 3.0 + 3.0 * unit_random(seed);
        } else {
            const Reach& a = reaches[2 * r + 1];
            const Reach& b = reaches[2 * r + 2];
            reach.discharge = a.discharge + b.discharge;
            reach.leaf_count = a.leaf_count + b.leaf_count;
        }
    }

    Case input;
    input.cells.resize(cell_count);
    input.initial.resize(cell_count);
    input.links.resize(cell_count);
    input.ports.reserve(2 * reach_count);
    input.junctions.reserve(first_leaf);
    input.boundaries.reserve(leaf_count + 1);

    constexpr double outlet_stage = 10.0;
    double outlet_depth = 0.0;
    Index next = 0;
    for (Index r = 0; r < reach_count; ++r) {
        Reach& reach = reaches[r];
        const Index count = cell_count / reach_count + (r < cell_count % reach_count);
        reach.first = next;
        reach.last = next + count - 1;
        next += count;
        reach.inlet = static_cast<Index>(input.ports.size());
        input.ports.push_back({reach.first, left_end});
        reach.outlet = static_cast<Index>(input.ports.size());
        input.ports.push_back({reach.last, right_end});

        const double h = 2.2 + 0.48 * std::log2(reach.leaf_count);
        const double v = 0.58 + 0.16 * unit_random(seed);
        const double side_slope = 0.35 + 0.35 * unit_random(seed);
        const double width = std::max(1.5, reach.discharge / (v * h) - side_slope * h);
        const double mean_manning = 0.026 + 0.009 * unit_random(seed);
        const double width_phase = 2.0 * unit_random(seed);
        if (r == 0) {
            outlet_depth = h;
        }

        // Integrate the initial water-surface slope upstream from the common
        // junction stage. Use the Manning slope for the local base discharge.
        double face_stage = r == 0 ? outlet_stage : reaches[(r - 1) / 2].inlet_stage;
        for (Index j = count; j-- > 0;) {
            const Index cell_index = reach.first + j;
            const double dx = 500.0 + 300.0 * unit_random(seed);
            const double fraction = static_cast<double>(j) / count;
            const double b = width * (1.0 + 0.07 * std::sin(7.0 * fraction + width_phase));
            const double n = mean_manning * (0.97 + 0.06 * unit_random(seed));
            const double a = h * (b + side_slope * h);
            const double perimeter = b + 2.0 * h * std::hypot(1.0, side_slope);
            const double manning_slope = n * reach.discharge / (a * std::pow(a / perimeter, 2.0 / 3.0));
            const double stage_drop = manning_slope * manning_slope * dx;
            input.cells[cell_index] = {face_stage + 0.5 * stage_drop - h, b, side_slope, dx, n, dx};
            input.initial[cell_index] = {a, reach.discharge};
            input.links[cell_index] = {
                j == 0 ? port_bit | reach.inlet : cell_index - 1,
                j + 1 == count ? port_bit | reach.outlet : cell_index + 1,
            };
            face_stage += stage_drop;
        }
        reach.inlet_stage = face_stage;
    }

    for (Index r = 0; r < first_leaf; ++r) {
        input.junctions.push_back({{reaches[2 * r + 1].outlet, reaches[2 * r + 2].outlet, reaches[r].inlet}});
    }
    for (Index r = first_leaf; r < reach_count; ++r) {
        const Reach& reach = reaches[r];
        const double start = duration * (0.32 + 0.20 * unit_random(seed));
        const double width = duration * (0.28 + 0.12 * unit_random(seed));
        const double amplitude = reach.discharge * (0.60 + 0.65 * unit_random(seed));
        input.boundaries.push_back({reach.inlet, discharge_boundary, reach.discharge, amplitude, start, width});
    }
    const double rise = std::clamp(0.8 + 0.56 * outlet_depth, 2.4, 6.0);
    input.boundaries.push_back({reaches.front().outlet, stage_boundary, outlet_stage,
                                rise, 0.05 * duration, 0.30 * duration});

    set_cfl_lengths(input);

    const Reach& root = reaches.front();
    const auto add_gauge = [&](Index cell) {
        if (cell != root.last && std::find(input.gauges.begin(), input.gauges.end(), cell) == input.gauges.end()) {
            input.gauges.push_back(cell);
        }
    };
    add_gauge(reaches.back().first);
    if (first_leaf != 0) {
        add_gauge(reaches[1].last);
        add_gauge(reaches[2].last);
    }
    add_gauge(root.first);
    add_gauge(root.first + (root.last - root.first) / 2);
    add_gauge(root.last - (root.last - root.first) / 5);
    input.gauges.push_back(root.last);
    return input;
}

Case make_split_rejoin(Index cell_count, std::uint64_t seed, double duration) {
    constexpr Index branch_cells = 24;
    if (cell_count < 100 || cell_count >= port_bit) {
        throw std::invalid_argument("the split/rejoin fixture needs at least 100 cells");
    }
    const Index bypass_first = cell_count - branch_cells;
    Case input = make_network(bypass_first, seed, duration);
    const Index outlet = input.gauges.back();
    const Index first = (outlet + 1) / 3;
    const Index last = first + branch_cells - 1;
    const Index bypass_last = cell_count - 1;

    input.cells.reserve(cell_count);
    input.initial.reserve(cell_count);
    input.links.resize(cell_count);
    for (Index i = 0; i < branch_cells; ++i) {
        // Identical branches let verification check the symmetry of the split.
        auto& cell = input.cells[first + i];
        auto& state = input.initial[first + i];
        cell.width *= 0.5;
        cell.side_slope *= 0.5;
        state.area *= 0.5;
        state.discharge *= 0.5;
        input.cells.push_back(cell);
        input.initial.push_back(state);
        input.links[bypass_first + i] = {bypass_first + i - 1, bypass_first + i + 1};
    }
    const auto endpoint = [&](Index cell, Index end) {
        const auto port = static_cast<Index>(input.ports.size());
        input.ports.push_back({cell, end});
        auto& links = input.links[cell];
        (end == left_end ? links.left : links.right) = port_bit | port;
        return port;
    };
    input.junctions.push_back({{endpoint(first - 1, right_end), endpoint(first, left_end),
                                endpoint(bypass_first, left_end)}});
    input.junctions.push_back({{endpoint(last, right_end), endpoint(bypass_last, right_end),
                                endpoint(last + 1, left_end)}});
    set_cfl_lengths(input);
    input.gauges.insert(input.gauges.end() - 1, {first + branch_cells / 2, bypass_first + branch_cells / 2});
    return input;
}

} // namespace hydro

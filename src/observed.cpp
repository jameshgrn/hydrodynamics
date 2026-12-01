#include "hydro/model.hpp"
#include "hydro/physics.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace {

using namespace hydro;
using Path = std::filesystem::path;

class CaseReader {
public:
    explicit CaseReader(const Path& file) : input(file) {
        if (!input) throw std::runtime_error("cannot open " + file.string());
    }

    template<class T> T read(std::string_view label) {
        T value{};
        if (!(input >> value)) throw std::runtime_error("missing or invalid " + std::string(label));
        return value;
    }

    void expect(std::string_view word) {
        if (read<std::string>(word) != word) throw std::runtime_error("expected " + std::string(word));
    }

    void finish() {
        std::string extra;
        if (input >> extra) throw std::runtime_error("unexpected input after gauges");
    }

private:
    std::ifstream input;
};

struct Reach {
    Index first;
    Index left_port;
    double length = 0;
    std::vector<double> centers;
};

struct Gauge {
    std::string name;
    double weight;
};

struct ObservedCase {
    Case input;
    Options options;
    std::vector<Gauge> gauges;
};

ObservedCase load_case(const Path& file) {
    CaseReader read(file);
    read.expect("hydro_case");
    if (read.read<unsigned>("version") != 1) throw std::runtime_error("unsupported case version");
    ObservedCase model;
    auto& input = model.input;
    read.expect("time");
    model.options.duration = read.read<double>("duration");
    model.options.sample_interval = read.read<double>("sample interval");
    model.options.max_step = read.read<double>("maximum step");
    std::unordered_map<std::string, Reach> reaches;
    read.expect("reaches");
    const auto reach_count = read.read<Index>("reach count");
    if (reach_count == 0 || reach_count >= port_bit / 2) throw std::runtime_error("invalid reach count");
    for (Index r = 0; r < reach_count; ++r) {
        const auto name = read.read<std::string>("reach name");
        const auto count = read.read<Index>("cells in reach");
        if (count == 0 || input.cells.size() + count >= port_bit || reaches.contains(name)) {
            throw std::runtime_error("invalid or duplicate reach " + name);
        }
        const auto first = static_cast<Index>(input.cells.size());
        const auto port = static_cast<Index>(input.ports.size());
        Reach reach{first, port, 0, {}};
        input.ports.push_back({first, left_end});
        input.ports.push_back({first + count - 1, right_end});
        for (Index j = 0; j < count; ++j) {
            const double dx = read.read<double>("cell length");
            const double bed = read.read<double>("bed elevation");
            const double width = read.read<double>("bottom width");
            const double side = read.read<double>("bank slope");
            const double manning = read.read<double>("Manning coefficient");
            const double stage = read.read<double>("initial elevation");
            const double q = read.read<double>("initial discharge");
            if (!(stage >= bed) || !(dx > 0) || !std::isfinite(dx)) {
                throw std::runtime_error("invalid initial elevation or cell length in " + name);
            }
            const Cell<double> cell{bed, width, side, dx, manning, dx};
            input.cells.push_back(cell);
            input.initial.push_back({area(cell, stage - bed), q});
            const Index i = first + j;
            input.links.push_back({j == 0 ? port_bit | port : i - 1,
                                   j + 1 == count ? port_bit | (port + 1) : i + 1});
            reach.centers.push_back(reach.length + 0.5 * dx);
            reach.length += dx;
        }
        for (Index j = 0; j < count; ++j) {
            auto& cell = input.cells[first + j];
            if (j != 0) cell.cfl_dx = std::min(cell.cfl_dx, input.cells[first + j - 1].dx);
            if (j + 1 != count) cell.cfl_dx = std::min(cell.cfl_dx, input.cells[first + j + 1].dx);
        }
        reaches.emplace(name, std::move(reach));
    }

    const auto read_reach = [&]() -> const Reach& {
        const auto name = read.read<std::string>("reach name");
        const auto reach = reaches.find(name);
        if (reach == reaches.end()) throw std::runtime_error("unknown reach " + name);
        return reach->second;
    };
    const auto read_port = [&]() {
        const auto& reach = read_reach();
        const auto side = read.read<std::string>("reach end");
        if (side == "left") return reach.left_port;
        if (side == "right") return reach.left_port + 1;
        throw std::runtime_error("reach end needs left or right");
    };
    read.expect("junctions");
    const auto junction_count = read.read<Index>("junction count");
    if (junction_count > input.ports.size() / 3) throw std::runtime_error("invalid junction count");
    for (Index i = 0; i < junction_count; ++i) {
        input.junctions.push_back({{read_port(), read_port(), read_port()}});
    }
    read.expect("boundaries");
    const auto boundary_count = read.read<Index>("boundary count");
    if (boundary_count > input.ports.size()) throw std::runtime_error("invalid boundary count");
    for (Index i = 0; i < boundary_count; ++i) {
        const auto port = read_port();
        const auto kind = read.read<std::string>("boundary type");
        const auto count = read.read<Index>("boundary sample count");
        if ((kind != "stage" && kind != "discharge") || count < 2 ||
            count + input.boundary_samples.size() >= port_bit) {
            throw std::runtime_error("invalid observed boundary type or sample count");
        }
        const Index type = kind == "stage" ? stage_boundary : discharge_boundary;
        input.boundaries.push_back({port, type, 0, 0, 0, 0,
                                    static_cast<Index>(input.boundary_samples.size()), count});
        for (Index j = 0; j < count; ++j) {
            input.boundary_samples.push_back({read.read<double>("boundary time"),
                                              read.read<double>("boundary value")});
        }
    }
    read.expect("gauges");
    const auto gauge_count = read.read<Index>("gauge count");
    if (gauge_count == 0 || gauge_count >= port_bit / 2) throw std::runtime_error("invalid gauge count");
    for (Index i = 0; i < gauge_count; ++i) {
        const auto name = read.read<std::string>("gauge name");
        const auto& reach = read_reach();
        const double distance = read.read<double>("gauge distance from the inlet");
        if (!(distance >= 0 && distance <= reach.length) || name.find(',') != std::string::npos ||
            std::any_of(model.gauges.begin(), model.gauges.end(),
                        [&](const Gauge& gauge) { return gauge.name == name; })) {
            throw std::runtime_error("invalid or duplicate gauge " + name);
        }
        const auto& centers = reach.centers;
        const auto upper = std::lower_bound(centers.begin(), centers.end(), distance);
        const auto right = std::min(static_cast<std::size_t>(upper - centers.begin()), centers.size() - 1);
        const auto left = right > 0 && distance < centers.back() ? right - 1 : right;
        const double weight = left == right ? 0 : (distance - centers[left]) / (centers[right] - centers[left]);
        input.gauges.push_back(reach.first + static_cast<Index>(left));
        input.gauges.push_back(reach.first + static_cast<Index>(right));
        model.gauges.push_back({name, weight});
    }
    read.finish();
    validate(input, model.options);
    return model;
}

void simulate(const ObservedCase& model, const Path& shader, const Path& output, MetalScheme scheme) {
    const auto times = sample_times(model.options);
    const auto start = std::chrono::steady_clock::now();
    const auto result = solve_metal(model.input, model.options, shader, scheme);
    const auto count = model.gauges.size();
    if (result.samples.size() != 2 * count * times.size() ||
        result.final.size() != model.input.cells.size()) {
        throw std::runtime_error("invalid observed result dimensions");
    }
    double change = 0;
    for (std::size_t i = 0; i < model.input.cells.size(); ++i) {
        change += (result.final[i].area - model.input.initial[i].area) * model.input.cells[i].dx;
    }
    const double mass_error = std::abs(change - result.boundary_volume) /
                              std::max(1., result.gross_boundary_volume);
    if (!(mass_error <= 0.001)) throw std::runtime_error("water balance exceeded 0.1% of gross boundary volume");
    std::ofstream file(output);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file << std::setprecision(12) << "time_s,gauge,stage_m,discharge_m3_s\n";
    for (std::size_t t = 0; t < times.size(); ++t) {
        for (std::size_t g = 0; g < count; ++g) {
            const auto& gauge = model.gauges[g];
            const auto i = 2 * (t * count + g);
            const auto a = result.samples[i];
            const auto b = result.samples[i + 1];
            file << times[t] << ',' << gauge.name << ',' << std::lerp(a.stage, b.stage, gauge.weight)
                 << ',' << std::lerp(a.discharge, b.discharge, gauge.weight) << '\n';
        }
    }
    file.close();
    const auto wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << result.device << " | " << model.input.cells.size() << " cells | " << result.steps
              << " steps | " << wall << " s wall | " << result.gpu_seconds << " s GPU | volume residual "
              << mass_error << " fraction of gross boundary volume\n";
}

} // namespace

int main(int argc, char** argv) {
    const std::string_view order = argc == 5 ? argv[4] : "first";
    if ((argc != 4 && argc != 5) || (order != "first" && order != "second")) {
        std::cerr << "usage: hydro_observed CASE METALLIB HYDROGRAPHS [first|second]\n";
        return 2;
    }
    try {
        const auto model = load_case(argv[1]);
        const auto scheme = order == "second" ? MetalScheme::second_order : MetalScheme::first_order;
        simulate(model, argv[2], argv[3], scheme);
    } catch (const std::exception& error) {
        std::cerr << "hydro_observed: " << error.what() << '\n';
        return 1;
    }
}

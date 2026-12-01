#include "hydro/model.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string_view>

namespace {

using namespace hydro;
using Clock = std::chrono::steady_clock;
using Path = std::filesystem::path;

constexpr double gravity = 9.80665;
constexpr double duration = 12 * 3600;
constexpr double sample_interval = 300;
constexpr Index reaches = 63;
constexpr Index first_leaf = (reaches - 1) / 2;
constexpr double stage_gate = 0.05;
constexpr double discharge_gate = 0.02;
constexpr double mass_gate = 0.001;
constexpr std::array resolutions{8u, 12u, 16u, 24u, 32u, 48u, 64u, 96u, 128u, 192u, 256u, 384u, 512u};

struct Station {
    Index reach;
    double fraction;
};

// The first station tracks the upstream arrival of the tailwater wave.
constexpr std::array stations{Station{0, .25}, Station{0, .50}, Station{0, .90},
                              Station{1, .85}, Station{2, .85}, Station{7, .60},
                              Station{31, .20}, Station{62, .20}};

struct Event {
    Case input;
    std::array<double, stations.size()> weights;
};

Options event_options() {
    Options options;
    options.duration = duration;
    options.sample_interval = sample_interval;
    return options;
}

Event make_event(Index resolution) {
    Event event;
    auto& input = event.input;
    std::array<Index, reaches> leaves{};
    std::array<double, reaches> inlet_bed{};
    for (Index r = reaches; r-- > 0;) {
        leaves[r] = r >= first_leaf ? 1 : leaves[2 * r + 1] + leaves[2 * r + 2];
    }
    for (Index r = 0; r < reaches; ++r) {
        const double phase = 0.83 * r;
        const double length = 15'000 + 4'000 * std::cos(phase);
        const double dx = length / resolution;
        const double downstream = r == 0 ? 0 : inlet_bed[(r - 1) / 2];
        const double rise = 0.24 + 0.08 * std::sin(phase);
        inlet_bed[r] = downstream + rise;
        const Index first = r * resolution;
        const Index last = first + resolution - 1;
        input.ports.push_back({first, left_end});
        input.ports.push_back({last, right_end});
        for (Index j = 0; j < resolution; ++j) {
            const double x = (j + 0.5) / resolution;
            const double theta = 2 * std::numbers::pi * x;
            const double bed = downstream + (1 - x) * rise + 0.055 * std::sin(theta);
            const double width = 22 * leaves[r] * (1 + 0.09 * std::sin(theta + phase));
            const double side = 1.1 + 0.22 * std::cos(theta + phase);
            const double manning = 0.030 + 0.003 * std::sin(theta + 0.5 * phase);
            const double h = 5.0 - bed;
            input.cells.push_back({bed, width, side, dx, manning, dx});
            input.initial.push_back({h * (width + side * h), 0});
            const Index cell = first + j;
            input.links.push_back({j == 0 ? port_bit | (2 * r) : cell - 1,
                                   j + 1 == resolution ? port_bit | (2 * r + 1) : cell + 1});
        }
        if (r >= first_leaf) {
            input.boundaries.push_back({2 * r, discharge_boundary, 0, 15 + 5 * std::cos(phase),
                                        (0.38 + 0.04 * std::sin(phase)) * duration, 0.48 * duration});
        } else {
            input.junctions.push_back({{2 * (2 * r + 1) + 1, 2 * (2 * r + 2) + 1, 2 * r}});
        }
    }
    set_cfl_lengths(event.input);
    input.boundaries.push_back({1, stage_boundary, 5.0, 0.82, 0.04 * duration, 0.40 * duration});
    for (std::size_t i = 0; i < stations.size(); ++i) {
        const auto station = stations[i];
        const double index = station.fraction * resolution - 0.5;
        const auto left = static_cast<Index>(index);
        if (index < 0 || left + 1 >= resolution) throw std::runtime_error("station outside cell centers");
        input.gauges.push_back(station.reach * resolution + left);
        input.gauges.push_back(station.reach * resolution + left + 1);
        event.weights[i] = index - left;
    }
    return event;
}

std::vector<Sample> hydrographs(const Event& event, const Result& result) {
    const std::size_t width = event.input.gauges.size();
    if (result.samples.size() != (duration / sample_interval + 1) * width) {
        throw std::runtime_error("invalid sample count");
    }
    std::vector<Sample> hydrographs;
    for (std::size_t frame = 0; frame < result.samples.size(); frame += width) {
        for (std::size_t i = 0; i < stations.size(); ++i) {
            const auto a = result.samples[frame + 2 * i];
            const auto b = result.samples[frame + 2 * i + 1];
            hydrographs.push_back({std::lerp(a.stage, b.stage, event.weights[i]),
                                    std::lerp(a.discharge, b.discharge, event.weights[i])});
        }
    }
    return hydrographs;
}

double water_balance(const Case& input, const Result& output) {
    if (output.final.size() != input.cells.size()) throw std::runtime_error("invalid final state count");
    long double delta = 0;
    for (std::size_t i = 0; i < input.cells.size(); ++i) {
        const auto state = output.final[i];
        if (!(state.area >= 0) || !std::isfinite(state.area) || !std::isfinite(state.discharge)) {
            throw std::runtime_error("invalid final state");
        }
        delta += (state.area - input.initial[i].area) * input.cells[i].dx;
    }
    const double error = std::abs(static_cast<double>(delta - output.boundary_volume)) /
                         std::max(1.0, output.gross_boundary_volume);
    if (!std::isfinite(error)) throw std::runtime_error("invalid water balance");
    return error;
}

void write_hydrographs(const Path& path, const std::vector<Sample>& data) {
    std::ofstream output(path);
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output << "time_s,station,stage_m,discharge_m3_s\n" << std::setprecision(17);
    for (std::size_t i = 0; i < data.size(); ++i) {
        output << (i / stations.size()) * sample_interval << ',' << i % stations.size() << ','
               << data[i].stage << ',' << data[i].discharge << '\n';
    }
    output.close();
}

void check_reference_id(const Path& directory, bool create) {
    const Path path = directory / "reference.id";
    std::ifstream input(path);
    std::string id;
    if (input >> id) {
        if (id != HYDRO_REFERENCE_ID) throw std::runtime_error("reference source mismatch, use a fresh directory");
    } else if (create && std::filesystem::is_empty(directory)) {
        std::ofstream output(path);
        output.exceptions(std::ios::failbit | std::ios::badbit);
        output << HYDRO_REFERENCE_ID << '\n';
        output.close();
    } else {
        throw std::runtime_error("missing reference source ID, generate the reference in a fresh directory");
    }
}

std::vector<Sample> read_hydrographs(const Path& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("missing reference " + path.string());
    std::string line;
    std::getline(input, line);
    std::vector<Sample> data;
    double time;
    std::size_t station;
    Sample sample;
    char c1, c2, c3;
    while (input >> time >> c1 >> station >> c2 >> sample.stage >> c3 >> sample.discharge) {
        if (c1 != ',' || c2 != ',' || c3 != ',' || station != data.size() % stations.size() ||
            time != (data.size() / stations.size()) * sample_interval ||
            !std::isfinite(sample.stage) || !std::isfinite(sample.discharge)) {
            throw std::runtime_error("invalid reference hydrograph " + path.string());
        }
        data.push_back(sample);
    }
    const auto expected = (static_cast<std::size_t>(duration / sample_interval) + 1) * stations.size();
    if (data.size() != expected) throw std::runtime_error("incomplete reference " + path.string());
    return data;
}

struct Errors {
    double stage = 0;
    double discharge = 0;
    double arrival = 0;
};

double arrival(const std::vector<Sample>& samples, double threshold) {
    const auto cutoff = static_cast<std::size_t>(0.44 * duration / sample_interval);
    for (std::size_t t = 1; t <= cutoff; ++t) {
        const double now = samples[t * stations.size()].stage;
        const double previous = samples[(t - 1) * stations.size()].stage;
        if (previous < threshold && now >= threshold) {
            return sample_interval * (t - 1 + (threshold - previous) / (now - previous));
        }
    }
    return std::numeric_limits<double>::infinity();
}

Errors compare(const std::vector<Sample>& reference, const std::vector<Sample>& data) {
    if (reference.size() != data.size()) throw std::runtime_error("inconsistent output schedule");
    Errors result;
    for (std::size_t g = 0; g < stations.size(); ++g) {
        double scale = 1;
        double diff = 0;
        for (std::size_t i = g; i < data.size(); i += stations.size()) {
            result.stage = std::max(result.stage, std::abs(reference[i].stage - data[i].stage));
            scale = std::max(scale, std::abs(reference[i].discharge));
            diff = std::max(diff, std::abs(reference[i].discharge - data[i].discharge));
        }
        result.discharge = std::max(result.discharge, diff / scale);
    }
    double crest = reference.front().stage;
    for (std::size_t i = 0; i / stations.size() * sample_interval <= 0.44 * duration; i += stations.size()) {
        crest = std::max(crest, reference[i].stage);
    }
    if (crest - reference.front().stage < 0.05) throw std::runtime_error("reference has no tailwater wave");
    const double threshold = std::lerp(reference.front().stage, crest, 0.25);
    const double ref = arrival(reference, threshold);
    result.arrival = std::isfinite(ref) ? std::abs(ref - arrival(data, threshold))
                                        : std::numeric_limits<double>::infinity();
    return result;
}

void reference(const Path& output, Index coarse, Index fine) {
    check_reference_id(output, true);
    auto capture = [&](Index resolution) {
        const auto path = output / ("fp64-" + std::to_string(resolution) + ".csv");
        if (std::filesystem::exists(path)) return read_hydrographs(path);
        const auto event = make_event(resolution);
        const auto options = event_options();
        validate(event.input, options);
        std::cout << "FP64 reference at " << resolution << " cells per reach" << std::endl;
        const auto result = solve_cpu(event.input, options);
        if (water_balance(event.input, result) > mass_gate) throw std::runtime_error("FP64 reference water balance");
        auto data = hydrographs(event, result);
        write_hydrographs(path, data);
        return data;
    };
    const auto a = capture(coarse);
    const auto b = capture(fine);
    const auto error = compare(b, a);
    std::cout << "FP64 reference refinement " << error.stage << " m, " << 100 * error.discharge
              << "% Q, " << error.arrival << " s arrival" << std::endl;
    if (error.stage > 0.2 * stage_gate || error.discharge > 0.2 * discharge_gate ||
        error.arrival > 0.2 * sample_interval) {
        throw std::runtime_error("refine the FP64 reference further before ranking candidates");
    }
    write_hydrographs(output / "reference.csv", b);
}

void race(const Path& metallib, const Path& output) {
    check_reference_id(output, false);
    const auto target = read_hydrographs(output / "reference.csv");
    const auto options = event_options();
    std::ofstream results(output / "race.csv");
    results.exceptions(std::ios::failbit | std::ios::badbit);
    const std::string_view header = "scheme,cells_per_reach,cells,repeat,steps,wall_s,gpu_s,stage_error_m,"
                                    "scaled_q_error,arrival_error_s,mass_error_fraction,min_outlet_q,pass\n";
    results << header;
    std::cout << header;
    const auto run = [&](const Event& event, Index resolution, Scheme scheme, unsigned repeat) {
        const std::string label = scheme == Scheme::first_order ? "first" : "second";
        const auto start = Clock::now();
        Result result;
        try {
            result = solve_metal(event.input, options, metallib, scheme);
        } catch (const std::runtime_error& error) {
            if (repeat != 0) throw;
            std::cerr << label << " order at " << resolution << " cells per reach failed: " << error.what() << '\n';
            return false;
        }
        const auto data = hydrographs(event, result);
        const auto errors = compare(target, data);
        const auto mass = water_balance(event.input, result);
        double min_outlet_q = 0;
        double max_outlet_q = 0;
        for (std::size_t i = 2; i < data.size(); i += stations.size()) {
            min_outlet_q = std::min(min_outlet_q, data[i].discharge);
            max_outlet_q = std::max(max_outlet_q, data[i].discharge);
        }
        const bool pass = errors.stage <= stage_gate && errors.discharge <= discharge_gate &&
                          errors.arrival <= sample_interval && mass <= mass_gate &&
                          min_outlet_q < 0 && max_outlet_q > 0;
        write_hydrographs(output / (label + '-' + std::to_string(resolution) + '-' +
                                    std::to_string(repeat) + ".csv"), data);
        const auto wall = std::chrono::duration<double>(Clock::now() - start).count();
        const auto row = [&](std::ostream& out) {
            out << std::setprecision(9) << label << ',' << resolution << ',' << event.input.cells.size() << ','
                << repeat << ',' << result.steps << ',' << wall << ',' << result.gpu_seconds << ','
                << errors.stage << ',' << errors.discharge << ',' << errors.arrival << ',' << mass
                << ',' << min_outlet_q << ',' << pass << std::endl;
        };
        row(results);
        row(std::cout);
        return pass;
    };
    std::array<std::vector<Index>, 2> passing;
    const std::array schemes{Scheme::first_order, Scheme::second_order};
    for (const Index resolution : resolutions) {
        const auto event = make_event(resolution);
        validate(event.input, options);
        for (std::size_t s = 0; s < schemes.size(); ++s) {
            if (passing[s].size() == 2) continue;
            if (run(event, resolution, schemes[s], 0)) passing[s].push_back(resolution);
        }
        if (passing[0].size() == 2 && passing[1].size() == 2) break;
    }
    if (passing[0].empty() || passing[1].empty()) throw std::runtime_error("both schemes need a passing resolution");
    std::array<std::vector<Event>, 2> events;
    for (std::size_t s = 0; s < schemes.size(); ++s) {
        for (const auto resolution : passing[s]) events[s].push_back(make_event(resolution));
    }
    for (unsigned repeat = 1; repeat <= 3; ++repeat) {
        for (std::size_t j = 0; j < schemes.size(); ++j) {
            const auto s = (j + (repeat - 1)) % schemes.size();
            for (std::size_t k = 0; k < passing[s].size(); ++k) {
                if (!run(events[s][k], passing[s][k], schemes[s], repeat)) {
                    throw std::runtime_error("timed repeat failed the accuracy gate");
                }
            }
        }
    }
}

constexpr double wavelength = 4'000;

template<class StateAt>
State<double> cell_average(StateAt state_at, double center, double dx) {
    const double offset = 0.5 * dx * std::sqrt(3.0 / 5.0);
    const auto left = state_at(center - offset);
    const auto middle = state_at(center);
    const auto right = state_at(center + offset);
    return {(5 * left.area + 8 * middle.area + 5 * right.area) / 18,
            (5 * left.discharge + 8 * middle.discharge + 5 * right.discharge) / 18};
}

State<double> wave(double x, double t) {
    constexpr double wave_number = 2 * std::numbers::pi / wavelength;
    constexpr double amplitude = 0.20;
    const double c0 = std::sqrt(gravity);
    // The constant invariant u - 2c = -2c0 leaves one nonlinear simple wave.
    const double origin = x - c0 * t;
    double foot = origin;
    for (int i = 0; i < 7; ++i) {
        const double phase = wave_number * foot;
        foot -= (foot + 3 * amplitude * t * std::sin(phase) - origin) /
                (1 + 3 * amplitude * t * wave_number * std::cos(phase));
    }
    const double c = c0 + amplitude * std::sin(wave_number * foot);
    const double area = c * c / gravity;
    return {area, area * 2 * (c - c0)};
}

struct SteadySection {
    double bed;
    double width;
    double side;
    State<double> state;
};

SteadySection steady_section(double x) {
    // Constant Bernoulli head and discharge solve the frictionless equations
    // on a smooth non-prismatic channel, with a variable trapezoidal section.
    const double phase = 2 * std::numbers::pi * x / wavelength;
    const double width = 8 + 1.2 * std::cos(phase);
    const double side = 0.8 + 0.15 * std::sin(phase);
    const double h = 2 + 0.25 * std::sin(phase);
    const double area = h * (width + side * h);
    constexpr double discharge = 12;
    const double velocity = discharge / area;
    const double stage = 3 - velocity * velocity / (2 * gravity);
    return {stage - h, width, side, {area, discharge}};
}

void convergence(bool use_metal, const Path& metallib) {
    Options options;
    options.duration = 240;
    options.sample_interval = options.duration;
    std::cout << "exact_case,scheme,cells,mean_area_error_m2,mean_q_error_m3_s,area_order,q_order\n";
    for (const bool steady : {false, true}) {
        for (const auto scheme : {Scheme::first_order, Scheme::second_order}) {
            double last_area = 0;
            double last_q = 0;
            double observed_area = 0;
            double observed_q = 0;
            for (const Index n : {48u, 96u, 192u, 384u}) {
                const double dx = wavelength / n;
                Case input;
                for (Index i = 0; i < n; ++i) {
                    const double x = (i + 0.5) * dx;
                    const auto geom = steady ? steady_section(x) : SteadySection{0, 1, 0, {}};
                    input.cells.push_back({geom.bed, geom.width, geom.side, dx, 0, dx});
                    input.initial.push_back(cell_average([&](double p) {
                        return steady ? steady_section(p).state : wave(p, 0);
                    }, x, dx));
                    input.links.push_back({(i + n - 1) % n, (i + 1) % n});
                }
                validate(input, options);
                const auto result = use_metal ? solve_metal(input, options, metallib, scheme)
                                              : solve_cpu(input, options, scheme);
                double area = 0;
                double discharge = 0;
                for (Index i = 0; i < n; ++i) {
                    const auto exact = cell_average([&](double p) {
                        return steady ? steady_section(p).state : wave(p, options.duration);
                    }, (i + 0.5) * dx, dx);
                    area += std::abs(exact.area - result.final[i].area) / n;
                    discharge += std::abs(exact.discharge - result.final[i].discharge) / n;
                }
                const auto area_order = last_area > 0 ? std::log2(last_area / area) : 0;
                const auto q_order = last_q > 0 ? std::log2(last_q / discharge) : 0;
                if (n == 192) {
                    observed_area = area_order;
                    observed_q = q_order;
                }
                std::cout << (steady ? "variable-section-steady" : "nonlinear-wave") << ','
                          << (scheme == Scheme::first_order ? "first" : "second") << ',' << n << ','
                          << area << ',' << discharge << ',' << area_order << ',' << q_order << std::endl;
                last_area = area;
                last_q = discharge;
            }
            if (scheme == Scheme::second_order && (observed_area < 1.6 || observed_q < 1.6)) {
                throw std::runtime_error("second-order convergence gate failed");
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        const std::string_view command = argc > 1 ? argv[1] : "";
        if (command == "reference" && (argc == 3 || argc == 5)) {
            const auto coarse = argc == 5 ? std::stoul(argv[3]) : 2048ul;
            const auto fine = argc == 5 ? std::stoul(argv[4]) : 4096ul;
            if (coarse < 8 || coarse > 4096 || fine != 2 * coarse) {
                throw std::invalid_argument("reference needs a twofold refinement of 8 to 8192 cells per reach");
            }
            std::filesystem::create_directories(argv[2]);
            reference(argv[2], static_cast<hydro::Index>(coarse), static_cast<hydro::Index>(fine));
        } else if (command == "convergence" && argc == 3) {
            const std::string_view target = argv[2];
            if (target == "--cpu") {
                convergence(false, {});
            } else {
                convergence(true, target);
            }
        } else if (command == "race" && argc == 4) {
            race(argv[2], argv[3]);
        } else {
            std::cerr << "usage: hydro_accuracy reference OUT [COARSE FINE]\n"
                      << "       hydro_accuracy convergence [--cpu|METALLIB]\n"
                      << "       hydro_accuracy race METALLIB OUT\n";
            return 2;
        }
    } catch (const std::exception& error) {
        std::cerr << "accuracy: " << error.what() << '\n';
        return 1;
    }
}

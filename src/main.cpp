#include "hydro/model.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <type_traits>

namespace {

using namespace hydro;
using Clock = std::chrono::steady_clock;
using Path = std::filesystem::path;

enum class Backend { metal, cpu, cpu_fp32, both, all };

struct Arguments {
    std::string_view command;
    Backend backend = Backend::metal;
    Scheme scheme = Scheme::first_order;
    std::vector<Index> sizes;
    std::uint64_t seed = 1;
    unsigned repeats = 1;
    bool split_rejoin = false;
    Options options;
    Path metallib = HYDRO_METALLIB;
    Path output;
    Path output_dir = "bench-results";
};

void usage(std::ostream& out) {
    out << R"(Usage:
  hydro verify [--backend metal|cpu] [--scheme first|second] [--metallib PATH]
  hydro run [--backend metal|cpu|cpu-fp32] [--cells N] [--output CSV] [case options]
  hydro benchmark [--backend both|all|metal|cpu|cpu-fp32] [--cells N ...]
                  [--repeats N] [--output-dir DIRECTORY] [case options]

Case options: --seed N --hours N --sample-seconds N --cpu-threads N
              --batch-steps N --metallib PATH --split-rejoin
              --scheme first|second
Defaults: 72 hours, seed 1, samples every 900 seconds. Run uses 100,000 cells.
          Benchmark uses 100,000 and 1,000,000 cells on both backends.
          Use --backend all to include the same-precision CPU FP32 baseline.
          Verification uses both solvers unless --backend cpu is supplied.
)";
}

template<class T> T number(std::string_view value, std::string_view flag) {
    if constexpr (std::is_floating_point_v<T>) {
        if (value.empty() || std::isspace(static_cast<unsigned char>(value.front()))) {
            throw std::invalid_argument("invalid value for " + std::string(flag));
        }
        const std::string copy(value);
        char* end_ptr = nullptr;
        errno = 0;
        const double raw = std::strtod(copy.c_str(), &end_ptr);
        if (errno != 0 || end_ptr != copy.c_str() + copy.size() || !std::isfinite(raw)) {
            throw std::invalid_argument("invalid value for " + std::string(flag));
        }
        return static_cast<T>(raw);
    } else {
        T parsed{};
        const auto end = value.data() + value.size();
        const auto [ptr, error] = std::from_chars(value.data(), end, parsed);
        if (error != std::errc{} || ptr != end) {
            throw std::invalid_argument("invalid value for " + std::string(flag));
        }
        return parsed;
    }
}

Arguments parse(int argc, char** argv) {
    Arguments args;
    args.command = argv[1];
    const bool benchmark = args.command == "benchmark";
    const bool run = args.command == "run";
    const bool verification = args.command == "verify";
    if (!(benchmark || run || verification)) {
        throw std::invalid_argument("unknown command " + std::string(args.command));
    }
    args.backend = benchmark ? Backend::both : Backend::metal;
    for (int i = 2; i < argc; ++i) {
        const std::string_view flag = argv[i];
        if (flag == "--split-rejoin" && !verification) {
            args.split_rejoin = true;
            continue;
        }
        if (i + 1 == argc) {
            throw std::invalid_argument("missing value for " + std::string(flag));
        }
        const std::string_view value = argv[++i];
        if (flag == "--backend") {
            if (value == "metal") args.backend = Backend::metal;
            else if (value == "cpu") args.backend = Backend::cpu;
            else if (value == "cpu-fp32" && !verification) args.backend = Backend::cpu_fp32;
            else if (value == "both" && benchmark) args.backend = Backend::both;
            else if (value == "all" && benchmark) args.backend = Backend::all;
            else throw std::invalid_argument("invalid backend for " + std::string(args.command));
        } else if (flag == "--metallib") {
            args.metallib = value;
        } else if (flag == "--scheme") {
            if (value == "first") args.scheme = Scheme::first_order;
            else if (value == "second") args.scheme = Scheme::second_order;
            else throw std::invalid_argument("invalid scheme");
        } else if (flag == "--cells" && !verification) {
            const auto cells = number<Index>(value, flag);
            if (cells < 3 || cells >= port_bit || (!benchmark && !args.sizes.empty()) ||
                std::find(args.sizes.begin(), args.sizes.end(), cells) != args.sizes.end()) {
                throw std::invalid_argument("invalid or repeated cell count");
            }
            args.sizes.push_back(cells);
        } else if (flag == "--seed" && !verification) {
            args.seed = number<std::uint64_t>(value, flag);
        } else if (flag == "--hours" && !verification) {
            args.options.duration = 3600.0 * number<double>(value, flag);
        } else if (flag == "--sample-seconds" && !verification) {
            args.options.sample_interval = number<double>(value, flag);
        } else if (flag == "--cpu-threads" && !verification) {
            args.options.cpu_threads = number<unsigned>(value, flag);
        } else if (flag == "--batch-steps" && !verification) {
            args.options.batch_steps = number<unsigned>(value, flag);
            if (args.options.batch_steps == 0) {
                throw std::invalid_argument("batch steps must be positive");
            }
        } else if (flag == "--output" && run) {
            args.output = value;
        } else if (flag == "--output-dir" && benchmark) {
            args.output_dir = value;
        } else if (flag == "--repeats" && benchmark) {
            args.repeats = number<unsigned>(value, flag);
            if (args.repeats < 1 || args.repeats > 100) {
                throw std::invalid_argument("repeats must be between 1 and 100");
            }
        } else {
            throw std::invalid_argument("unknown option " + std::string(flag));
        }
    }
    if (!verification && args.sizes.empty()) {
        args.sizes.push_back(100'000);
        if (benchmark) args.sizes.push_back(1'000'000);
    }
    return args;
}

void write_hydrographs(const Path& path, const Case& input, const std::vector<double>& times,
                       const Result& result) {
    std::ofstream file(path);
    if (!file) throw std::runtime_error("cannot open " + path.string());
    file << "time_s,gauge,cell,stage_m,discharge_m3_s\n" << std::setprecision(12);
    for (std::size_t t = 0; t < times.size(); ++t) {
        for (std::size_t g = 0; g < input.gauges.size(); ++g) {
            const auto sample = result.samples[t * input.gauges.size() + g];
            file << times[t] << ',' << g << ',' << input.gauges[g] << ','
                 << sample.stage << ',' << sample.discharge << '\n';
        }
    }
    file.close();
    if (!file) throw std::runtime_error("cannot write " + path.string());
}

struct TimedRun {
    Result result;
    double wall_seconds;
    double mass_error;
    double outlet_min;
};

constexpr double mass_tolerance = 0.001;
constexpr double stage_tolerance_m = 0.05;
constexpr double discharge_tolerance = 0.02;

std::string_view backend_name(Backend backend) {
    if (backend == Backend::metal) return "metal";
    if (backend == Backend::cpu_fp32) return "cpu-fp32";
    return "cpu";
}

TimedRun timed_run(const Arguments& args, const Case& input, const std::vector<double>& times,
                   Backend backend, const Path& output) {
    const auto start = Clock::now();
    Result result;
    if (backend == Backend::metal) result = solve_metal(input, args.options, args.metallib, args.scheme);
    else if (backend == Backend::cpu_fp32) result = solve_cpu_fp32(input, args.options, args.scheme);
    else result = solve_cpu(input, args.options, args.scheme);
    if (result.samples.size() != times.size() * input.gauges.size() ||
        result.final.size() != input.cells.size() || result.steps == 0 ||
        !std::isfinite(result.boundary_volume) || !std::isfinite(result.gross_boundary_volume) ||
        result.gross_boundary_volume < 0) {
        throw std::runtime_error("solver returned an invalid result shape or water budget");
    }
    long double volume_change = 0.0L;
    for (std::size_t i = 0; i < result.final.size(); ++i) {
        const auto state = result.final[i];
        if (!std::isfinite(state.area) || state.area < 0 || !std::isfinite(state.discharge)) {
            throw std::runtime_error("invalid final state at cell " + std::to_string(i));
        }
        volume_change += (static_cast<long double>(state.area) - input.initial[i].area) *
                         input.cells[i].dx;
    }
    double outlet_min = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < result.samples.size(); ++i) {
        const auto sample = result.samples[i];
        if (!std::isfinite(sample.stage) || !std::isfinite(sample.discharge)) {
            throw std::runtime_error("nonfinite value in hydrograph");
        }
        if (i % input.gauges.size() == input.gauges.size() - 1) {
            outlet_min = std::min(outlet_min, sample.discharge);
        }
    }
    const double mass_error = std::abs(static_cast<double>(volume_change - result.boundary_volume)) /
                              std::max(1.0, result.gross_boundary_volume);
    if (!std::isfinite(mass_error) || mass_error > mass_tolerance) {
        throw std::runtime_error("network water balance exceeded 0.1% of gross boundary volume");
    }
    if (!output.empty()) write_hydrographs(output, input, times, result);
    const double wall = std::chrono::duration<double>(Clock::now() - start).count();
    return {std::move(result), wall, mass_error, outlet_min};
}

double arrival_time(const std::vector<Sample>& values, const std::vector<double>& times,
                    std::size_t gauge, std::size_t gauges, double threshold) {
    for (std::size_t t = 1; t < times.size(); ++t) {
        const double next = values[t * gauges + gauge].stage;
        if (next >= threshold) {
            const double prev = values[(t - 1) * gauges + gauge].stage;
            if (prev >= threshold) return times[t - 1];
            return times[t - 1] + (times[t] - times[t - 1]) * (threshold - prev) / (next - prev);
        }
    }
    return std::numeric_limits<double>::infinity();
}

void compare(const TimedRun& cpu, const TimedRun& other, const std::vector<double>& times,
             std::size_t gauges, double sample_interval) {
    double stage_error = 0.0;
    double discharge_error = 0.0;
    double arrival_error = 0.0;
    for (std::size_t g = 0; g < gauges; ++g) {
        const auto& reference = cpu.result.samples;
        const auto& candidate = other.result.samples;
        double peak_stage = reference[g].stage;
        double peak_flow = 1.0;
        double flow_error = 0.0;
        for (std::size_t i = g; i < reference.size(); i += gauges) {
            peak_stage = std::max(peak_stage, reference[i].stage);
            peak_flow = std::max(peak_flow, std::abs(reference[i].discharge));
            stage_error = std::max(stage_error, std::abs(candidate[i].stage - reference[i].stage));
            flow_error = std::max(flow_error, std::abs(candidate[i].discharge - reference[i].discharge));
        }
        discharge_error = std::max(discharge_error, flow_error / peak_flow);
        if (peak_stage - reference[g].stage >= 0.1) {
            const double threshold = reference[g].stage + 0.25 * (peak_stage - reference[g].stage);
            const double ref = arrival_time(reference, times, g, gauges, threshold);
            const double candidate_time = arrival_time(candidate, times, g, gauges, threshold);
            arrival_error = std::max(arrival_error, std::abs(ref - candidate_time));
        }
    }
    std::cout << "  " << other.result.device << " vs FP64: max stage " << stage_error
              << " m, max normalized Q "
              << 100.0 * discharge_error << "%, max arrival delta " << arrival_error << " s\n";
    if (stage_error > stage_tolerance_m || discharge_error > discharge_tolerance ||
        arrival_error > sample_interval) {
        throw std::runtime_error(other.result.device + " exceeded the FP64 agreement thresholds");
    }
}

void print_run(Index size, std::string_view backend, const TimedRun& run) {
    std::cout << std::setprecision(8) << size << " cells | " << backend << " (" << run.result.device
              << ") | " << run.wall_seconds << " s wall | " << run.result.steps << " steps | "
              << 1e-6 * size * static_cast<double>(run.result.steps) / run.wall_seconds
              << " Mcell-updates/s";
    if (run.result.gpu_seconds > 0.0) std::cout << " | " << run.result.gpu_seconds << " s GPU";
    std::cout << " | mass error " << 100.0 * run.mass_error << "% | min outlet Q "
              << run.outlet_min << " m3/s" << std::endl;
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const auto mid = values.size() / 2;
    return values.size() % 2 == 0 ? (values[mid - 1] + values[mid]) / 2 : values[mid];
}

Case build_case(const Arguments& args, Index size) {
    auto make_case = args.split_rejoin ? make_split_rejoin : make_network;
    return make_case(size, args.seed, args.options.duration);
}

void benchmark(const Arguments& args, const std::vector<double>& times) {
    std::filesystem::create_directories(args.output_dir);
    const auto summary_path = args.output_dir / "timings.csv";
    std::ofstream summary(summary_path);
    if (!summary) throw std::runtime_error("cannot open " + summary_path.string());
    summary << "cells,topology,seed,duration_s,sample_s,repeat,backend,wall_s,gpu_s,steps,"
               "mass_error_fraction,outlet_min_m3_s\n" << std::setprecision(12);
    const std::string_view topology = args.split_rejoin ? "split-rejoin" : "confluences";
    for (const Index size : args.sizes) {
        const Case input = build_case(args, size);
        validate(input, args.options);
        std::vector<double> cpu_times;
        std::vector<double> cpu_fp32_times;
        std::vector<double> metal_times;
        for (unsigned i = 1; i <= args.repeats; ++i) {
            const auto prefix = std::to_string(size) + '-' + std::to_string(args.seed) + '-' +
                                std::to_string(i);
            auto run = [&](Backend backend, std::vector<double>& times_out) {
                const auto name = backend_name(backend);
                auto result = timed_run(args, input, times, backend,
                                        args.output_dir / (prefix + '-' + std::string(name) + ".csv"));
                times_out.push_back(result.wall_seconds);
                print_run(size, name, result);
                summary << size << ',' << topology << ',' << args.seed << ',' << args.options.duration << ','
                        << args.options.sample_interval << ',' << i << ',' << name << ','
                        << result.wall_seconds << ',' << result.result.gpu_seconds << ','
                        << result.result.steps << ',' << result.mass_error << ',' << result.outlet_min
                        << '\n' << std::flush;
                return result;
            };
            if (args.backend == Backend::both || args.backend == Backend::all) {
                const auto metal = run(Backend::metal, metal_times);
                const auto cpu = run(Backend::cpu, cpu_times);
                compare(cpu, metal, times, input.gauges.size(), args.options.sample_interval);
                if (args.backend == Backend::all) {
                    const auto fp32 = run(Backend::cpu_fp32, cpu_fp32_times);
                    compare(cpu, fp32, times, input.gauges.size(), args.options.sample_interval);
                }
            } else if (args.backend == Backend::metal) {
                run(Backend::metal, metal_times);
            } else if (args.backend == Backend::cpu_fp32) {
                run(Backend::cpu_fp32, cpu_fp32_times);
            } else {
                run(Backend::cpu, cpu_times);
            }
        }
        std::cout << "  " << args.repeats << " run(s), median";
        if (!metal_times.empty()) std::cout << " Metal " << median(metal_times) << " s";
        if (!cpu_times.empty()) std::cout << " CPU FP64 " << median(cpu_times) << " s";
        if (!cpu_fp32_times.empty()) std::cout << " CPU FP32 " << median(cpu_fp32_times) << " s";
        if (!metal_times.empty() && !cpu_times.empty()) {
            std::cout << " | " << median(cpu_times) / median(metal_times) << "x FP64 CPU/Metal wall";
        }
        if (!metal_times.empty() && !cpu_fp32_times.empty()) {
            std::cout << " | " << median(cpu_fp32_times) / median(metal_times) << "x FP32 CPU/Metal wall";
        }
        std::cout << std::endl;
    }
    summary.close();
    if (!summary) throw std::runtime_error("cannot write " + summary_path.string());
    std::cout << "Hydrographs and timings saved to " << args.output_dir << '\n';
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 1 || std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "help") {
        usage(std::cout);
        return 0;
    }
    try {
        const auto args = parse(argc, argv);
        if (args.command == "verify") {
            if (args.scheme == Scheme::second_order) verify_second_order(args.metallib, args.backend == Backend::metal);
            else verify(args.metallib, args.backend == Backend::metal);
            return 0;
        }
        const auto times = sample_times(args.options);
        if (args.command == "benchmark") {
            benchmark(args, times);
        } else {
            const Index size = args.sizes.front();
            const Case input = build_case(args, size);
            validate(input, args.options);
            const auto result = timed_run(args, input, times, args.backend, args.output);
            print_run(size, backend_name(args.backend), result);
        }
    } catch (const std::exception& error) {
        std::cerr << "hydro: " << error.what() << '\n';
        return 1;
    }
}

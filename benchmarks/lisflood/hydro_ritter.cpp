#include "hydro/model.hpp"

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
    using namespace hydro;
    if (argc != 3 && argc != 4) {
        std::cerr << "usage: hydro_ritter METALLIB OUTPUT_CSV [ADAPTIVE_END_S]\n";
        return 2;
    }
    constexpr double dx = 0.625;
    constexpr double width = 4 * dx;
    constexpr Index count = 3'200;
    Case input;
    input.cells.resize(count, {0, width, 0, dx, 0, dx});
    input.initial.resize(count);
    input.links.resize(count);
    input.ports = {{0, left_end}, {count - 1, right_end}};
    input.boundaries = {{0, wall_boundary, 0, 0, 0, 0}, {1, wall_boundary, 0, 0, 0, 0}};
    for (Index i = 0; i < count; ++i) {
        input.initial[i].area = i < count / 2 ? width : 0;
        input.links[i] = {i == 0 ? port_bit : i - 1, i + 1 == count ? port_bit | 1 : i + 1};
    }
    Options options;
    const bool adaptive = argc == 4;
    options.duration = adaptive ? std::stod(argv[3]) : 60;
    options.sample_interval = options.duration;
    options.max_step = adaptive ? 10.0 : 1.0 / 32;
    validate(input, options);
    const auto start = std::chrono::steady_clock::now();
    const auto result = solve_metal(input, options, argv[1]);
    const double solver_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if ((!adaptive && result.steps != 1'920) || result.final.size() != count) {
        throw std::runtime_error("unexpected Ritter result shape or step count");
    }
    std::ofstream out(argv[2]);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << std::setprecision(10) << "depth_m,unit_discharge_m2_s\n";
    for (const auto& cell : result.final) {
        out << cell.area / width << ',' << cell.discharge / width << '\n';
    }
    out.close();
    std::cout << std::setprecision(10) << "solver_seconds=" << solver_seconds << " gpu_seconds="
              << result.gpu_seconds << " steps=" << result.steps << '\n';
}

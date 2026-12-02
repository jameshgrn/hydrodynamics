#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "hydro/model.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace hydro {
namespace {

// Buffer indices and wire types match solver.metal.
enum BufferSlot : Index {
    cell_slot, link_slot, port_slot, boundary_slot, junction_slot,
    state_in_slot, state_out_slot, flux_slot, options_slot, clock_slot,
    partial_slot, interval_slot, volume_slot, gauge_slot, sample_slot, error_slot,
    rk_base_slot, rk_stage_slot, boundary_sample_slot,
    area_err_in_slot, area_err_out_slot, rk_delta_area_slot,
    source_bits_slot, source_span_slot, source_slot,
    buffer_count, rk_phase_slot = buffer_count
};

struct DeviceOptions {
    float cfl;
    float max_step;
    Index cells;
    Index boundaries;
    Index junctions;
    Index gauges;
    Index intervals;
    Index partials;
    Index sources;
};

struct Clock {
    float elapsed;
    float dt;
    float forcing_time;
    Index interval;
    Index write_sample;
    Index steps;
};

struct Interval {
    float start;
    float duration;
};

struct Volume {
    float net;
    float net_error;
    float gross;
    float gross_error;
};

struct DeviceSample {
    float stage;
    float discharge;
};

static_assert(sizeof(Index) == 4 && sizeof(float) == 4);
static_assert(sizeof(Cell<float>) == 24 && sizeof(State<float>) == 8);
static_assert(sizeof(Links) == 8 && sizeof(Port) == 8 && sizeof(Junction) == 12);
static_assert(sizeof(Boundary<float>) == 32 && sizeof(BoundarySample<float>) == 8);
static_assert(sizeof(LateralSource<float>) == 36 && sizeof(SourceSpan) == 12);
static_assert(sizeof(PortFlux<float>) == 8);
static_assert(sizeof(DeviceOptions) == 36 && sizeof(Clock) == 24);
static_assert(sizeof(Interval) == 8 && sizeof(Volume) == 16 && sizeof(DeviceSample) == 8);

std::string error_text(NSError* error) {
    if (const char* text = [[error localizedDescription] UTF8String]) {
        return text;
    }
    return "unknown Metal error";
}

id<MTLComputePipelineState> pipeline(id<MTLDevice> device, id<MTLLibrary> library, NSString* name) {
    id<MTLFunction> function = [library newFunctionWithName:name];
    if (!function) {
        throw std::runtime_error(std::string("missing Metal function ") + [name UTF8String]);
    }
    NSError* error = nil;
    id<MTLComputePipelineState> result = [device newComputePipelineStateWithFunction:function error:&error];
    if (!result) {
        throw std::runtime_error(std::string("Metal pipeline ") + [name UTF8String] + ": " + error_text(error));
    }
    return result;
}

template<class T>
id<MTLBuffer> buffer(id<MTLDevice> device, std::size_t count, NSString* label) {
    count = std::max(std::size_t{1}, count);
    if (count > [device maxBufferLength] / sizeof(T)) {
        throw std::runtime_error(std::string("Metal buffer exceeds device limit: ") + [label UTF8String]);
    }
    id<MTLBuffer> result = [device newBufferWithLength:count * sizeof(T)
                                              options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeTracked];
    if (!result) {
        throw std::runtime_error(std::string("could not allocate Metal buffer ") + [label UTF8String]);
    }
    [result setLabel:label];
    return result;
}

template<class T>
T* contents(id<MTLBuffer> buffer) {
    return static_cast<T*>([buffer contents]);
}

template<class T>
id<MTLBuffer> upload(id<MTLDevice> device, const std::vector<T>& input, NSString* label) {
    auto result = buffer<T>(device, input.size(), label);
    std::copy(input.begin(), input.end(), contents<T>(result));
    return result;
}

float as_float(double value) {
    const float result = static_cast<float>(value);
    if (!std::isfinite(result)) {
        throw std::invalid_argument("input exceeds Metal FP32 range");
    }
    return result;
}

float positive_float(double value) {
    const float result = as_float(value);
    if (!(result > 0.0f)) {
        throw std::invalid_argument("positive input is too small for Metal FP32");
    }
    return result;
}

Index as_index(std::size_t count) {
    if (count > std::numeric_limits<Index>::max()) {
        throw std::invalid_argument("Metal grid or sample count exceeds 32-bit indexing");
    }
    return static_cast<Index>(count);
}

NSUInteger threadgroup_width(id<MTLComputePipelineState> pipeline) {
    const NSUInteger wave_width = [pipeline threadExecutionWidth];
    const NSUInteger limit = std::min({NSUInteger{256}, [pipeline maxTotalThreadsPerThreadgroup],
                                         wave_width * std::min(wave_width, NSUInteger{32})});
    return limit / wave_width * wave_width;
}

NSUInteger groups_for(std::size_t count, NSUInteger width) {
    return count / width + (count % width != 0);
}

void dispatch(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline,
              NSUInteger groups, NSUInteger width) {
    [encoder setComputePipelineState:pipeline];
    [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
}

std::vector<State<double>> read_states_as_double(id<MTLBuffer> buf, std::size_t count) {
    const auto* raw = contents<State<float>>(buf);
    std::vector<State<double>> out;
    out.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        out.push_back({static_cast<double>(raw[i].area),
                       static_cast<double>(raw[i].discharge)});
    }
    return out;
}

void check_errors(Index errors) {
    if (errors & 8) {
        throw std::runtime_error("Metal SSPRK2 stage produced a nonfinite hydraulic state or negative area");
    }
    if (errors & 1) {
        throw std::runtime_error("Metal solver found a nonfinite hydraulic state or negative area");
    }
    if (errors & 4) {
        throw std::runtime_error("Metal solver time step did not advance the clock, or the step counter overflowed");
    }
}

} // namespace

Result solve_metal(const Case& input, const Options& options, const std::filesystem::path& metallib,
                   Scheme scheme) {
    @autoreleasepool {
        const bool second_order = scheme == Scheme::second_order;
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            throw std::runtime_error("no Metal device available");
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!queue) {
            throw std::runtime_error("could not create Metal command queue");
        }
        NSString* library_path = [NSString stringWithUTF8String:metallib.c_str()];
        if (!library_path) {
            throw std::invalid_argument("invalid Metal library path");
        }
        NSError* library_error = nil;
        id<MTLLibrary> library = [device newLibraryWithURL:[NSURL fileURLWithPath:library_path]
                                                     error:&library_error];
        if (!library) {
            throw std::runtime_error("could not load " + metallib.string() + ": " + error_text(library_error));
        }
        const auto reduction = pipeline(device, library, @"initial_cfl");
        const auto choose = pipeline(device, library, @"choose_step");
        const auto endpoints = pipeline(device, library,
            second_order ? @"rk_series_endpoints" : @"endpoint_series_fluxes");
        const auto update = pipeline(device, library, second_order ? @"rk_finish" : @"update_cells");
        const auto initial = pipeline(device, library, @"initial_samples");
        const auto prepare = second_order ? pipeline(device, library, @"rk_prepare") : nil;
        const auto predict = second_order ? pipeline(device, library, @"rk_predict") : nil;
        const auto sample = second_order ? pipeline(device, library, @"rk_samples") : nil;
        if (second_order && [predict threadExecutionWidth] != [update threadExecutionWidth]) {
            throw std::runtime_error("mismatched Metal SIMD width");
        }
        const NSUInteger choose_width = threadgroup_width(choose);
        const NSUInteger endpoint_width = threadgroup_width(endpoints);
        // Both reductions write one maximum per group. During the update, lane
        // zero in each SIMD group is a halo and does not advance a cell.
        const NSUInteger reduction_width = std::min(threadgroup_width(reduction), threadgroup_width(update));
        const NSUInteger update_width = second_order
            ? std::min({reduction_width, threadgroup_width(prepare), threadgroup_width(predict)})
            : reduction_width;
        const NSUInteger update_payload = update_width - update_width / [update threadExecutionWidth];
        const NSUInteger initial_width = threadgroup_width(initial);
        const NSUInteger sample_width = second_order ? threadgroup_width(sample) : initial_width;
        const NSUInteger endpoint_groups = groups_for(input.boundaries.size() + input.junctions.size(), endpoint_width);
        const NSUInteger update_groups = groups_for(input.cells.size(), update_payload);
        const NSUInteger initial_groups = groups_for(input.gauges.size(), initial_width);
        const NSUInteger sample_groups = groups_for(input.gauges.size(), sample_width);

        const auto times = sample_times(options);
        if (!input.gauges.empty() && times.size() > std::numeric_limits<Index>::max() / input.gauges.size()) {
            throw std::invalid_argument("too many Metal hydrograph samples");
        }
        const auto sample_count = times.size() * input.gauges.size();
        const auto interval_count = as_index(times.size() - 1);

        std::vector<Index> source_bits((input.cells.size() + 31) / 32, 0);
        std::vector<SourceSpan> source_spans(input.sources.empty() ? 1 : input.cells.size(), {0, 0, 0});
        std::vector<LateralSource<float>> sorted_sources(input.sources.size());
        Index active_source_cells = 0;
        if (!input.sources.empty()) {
            for (const auto& src : input.sources) {
                source_spans[src.cell].count += 1;
                source_bits[src.cell >> 5] |= (1u << (src.cell & 31u));
            }
            Index offset = 0;
            for (std::size_t c = 0; c < input.cells.size(); ++c) {
                if (source_spans[c].count != 0) {
                    source_spans[c].first = offset;
                    source_spans[c].volume_slot = active_source_cells++;
                    offset += source_spans[c].count;
                    source_spans[c].count = 0;
                }
            }
        }

        id<MTLBuffer> buffers[buffer_count]{};
        buffers[cell_slot] = buffer<Cell<float>>(device, input.cells.size(), @"Cell geometry");
        buffers[link_slot] = upload(device, input.links, @"Cell connectivity");
        buffers[port_slot] = upload(device, input.ports, @"Reach endpoints");
        buffers[boundary_slot] = buffer<Boundary<float>>(device, input.boundaries.size(), @"Boundary forcing");
        buffers[boundary_sample_slot] = buffer<BoundarySample<float>>(
            device, input.boundary_samples.size(), @"Boundary time series");
        buffers[junction_slot] = upload(device, input.junctions, @"Junctions");
        buffers[state_in_slot] = buffer<State<float>>(device, input.cells.size(), @"State A");
        buffers[state_out_slot] = buffer<State<float>>(device, input.cells.size(), @"State B");
        buffers[flux_slot] = buffer<PortFlux<float>>(device, input.ports.size(), @"Endpoint fluxes");
        buffers[options_slot] = buffer<DeviceOptions>(device, 1, @"Solver options");
        buffers[clock_slot] = buffer<Clock>(device, 1, @"Clock");
        buffers[partial_slot] = buffer<float>(device, update_groups, @"CFL partial maxima");
        buffers[interval_slot] = buffer<Interval>(device, interval_count, @"Output intervals");
        const std::size_t volume_count = input.boundaries.size() + active_source_cells;
        buffers[volume_slot] = buffer<Volume>(device, volume_count, @"Boundary volumes");
        buffers[gauge_slot] = upload(device, input.gauges, @"Gauge locations");
        buffers[sample_slot] = buffer<DeviceSample>(device, sample_count, @"Hydrograph samples");
        buffers[error_slot] = buffer<Index>(device, 1, @"Solver errors");
        buffers[area_err_in_slot] = buffer<float>(device, input.cells.size(), @"Area error A");
        buffers[area_err_out_slot] = buffer<float>(device, input.cells.size(), @"Area error B");
        buffers[source_bits_slot] = upload(device, source_bits, @"Lateral source bitset");
        if (second_order) {
            buffers[rk_base_slot] = buffer<State<float>>(device, input.cells.size(), @"RK drag half step");
            buffers[rk_stage_slot] = buffer<State<float>>(device, input.cells.size(), @"RK predictor");
            buffers[rk_delta_area_slot] = buffer<float>(device, input.cells.size(), @"RK predictor delta area");
        }

        auto* cells = contents<Cell<float>>(buffers[cell_slot]);
        auto* states = contents<State<float>>(buffers[state_in_slot]);
        auto* area_errs_in = contents<float>(buffers[area_err_in_slot]);
        auto* area_errs_out = contents<float>(buffers[area_err_out_slot]);
        for (std::size_t i = 0; i < input.cells.size(); ++i) {
            const auto cell = input.cells[i];
            const auto state = input.initial[i];
            cells[i] = {as_float(cell.bed), positive_float(cell.width), as_float(cell.side_slope),
                        positive_float(cell.dx), as_float(cell.manning), positive_float(cell.cfl_dx)};
            const float a0 = as_float(state.area);
            states[i] = {a0, as_float(state.discharge)};
            area_errs_in[i] = static_cast<float>(static_cast<double>(a0) - state.area);
            area_errs_out[i] = 0.0f;
        }
        auto* boundaries = contents<Boundary<float>>(buffers[boundary_slot]);
        auto* boundary_samples = contents<BoundarySample<float>>(buffers[boundary_sample_slot]);
        for (std::size_t i = 0; i < input.boundary_samples.size(); ++i) {
            const auto sample = input.boundary_samples[i];
            boundary_samples[i] = {as_float(sample.time), as_float(sample.value)};
        }
        auto* volumes = contents<Volume>(buffers[volume_slot]);
        for (std::size_t i = 0; i < volume_count; ++i) {
            volumes[i] = {};
        }
        for (std::size_t i = 0; i < input.boundaries.size(); ++i) {
            const auto boundary = input.boundaries[i];
            boundaries[i] = {boundary.port, boundary.kind, as_float(boundary.base), as_float(boundary.amplitude),
                             as_float(boundary.start), as_float(boundary.duration),
                             boundary.first_sample, boundary.sample_count};
            for (Index j = 1; j < boundary.sample_count; ++j) {
                const Index index = boundary.first_sample + j;
                if (!(boundary_samples[index].time > boundary_samples[index - 1].time)) {
                    throw std::invalid_argument("boundary series times are indistinguishable in Metal FP32");
                }
            }
        }
        for (const auto& src : input.sources) {
            auto& span = source_spans[src.cell];
            sorted_sources[span.first + span.count] = {
                src.cell, src.reserved, as_float(src.base), as_float(src.amplitude),
                as_float(src.start), as_float(src.duration), as_float(src.scale),
                src.first_sample, src.sample_count
            };
            span.count += 1;
            for (Index j = 1; j < src.sample_count; ++j) {
                const Index index = src.first_sample + j;
                if (!(boundary_samples[index].time > boundary_samples[index - 1].time)) {
                    throw std::invalid_argument("lateral source series times are indistinguishable in Metal FP32");
                }
            }
        }
        buffers[source_span_slot] = upload(device, source_spans, @"Lateral source spans");
        buffers[source_slot] = upload(device, sorted_sources, @"Lateral sources");
        auto* intervals = contents<Interval>(buffers[interval_slot]);
        for (Index i = 0; i < interval_count; ++i) {
            intervals[i] = {as_float(times[i]), positive_float(times[i + 1] - times[i])};
        }
        const float cfl = positive_float(options.cfl);
        *contents<DeviceOptions>(buffers[options_slot]) = {
            second_order ? std::min(cfl, 0.40f) : cfl, positive_float(options.max_step), as_index(input.cells.size()),
            as_index(input.boundaries.size()), as_index(input.junctions.size()), as_index(input.gauges.size()),
            interval_count, as_index(update_groups), as_index(input.sources.size())
        };
        auto* clock = contents<Clock>(buffers[clock_slot]);
        auto* errors = contents<Index>(buffers[error_slot]);
        *clock = {};
        *errors = 0;

        Result result;
        result.device = [[device name] UTF8String];
        if (second_order) {
            result.device += " (MUSCL SSPRK2)";
        }
        const unsigned batch_steps = options.batch_steps != 0
            ? options.batch_steps
            : static_cast<unsigned>(std::clamp<std::size_t>(
                  2'000'000 / std::max<std::size_t>(1, input.cells.size()), 64, 512));
        while (clock->interval < interval_count) {
            @autoreleasepool {
                id<MTLCommandBuffer> commands = [queue commandBuffer];
                id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
                if (!commands || !encoder) {
                    throw std::runtime_error("could not encode Metal command batch");
                }
                for (Index slot = 0; slot < buffer_count; ++slot) {
                    if (buffers[slot]) {
                        [encoder setBuffer:buffers[slot] offset:0 atIndex:slot];
                    }
                }
                const auto previous_steps = clock->steps;
                if (previous_steps == 0) {
                    dispatch(encoder, reduction, update_groups, update_width);
                    if (initial_groups != 0) {
                        dispatch(encoder, initial, initial_groups, initial_width);
                    }
                }
                for (unsigned step = 0; step < batch_steps; ++step) {
                    const bool alternate = (previous_steps ^ step) & 1;
                    [encoder setBuffer:buffers[alternate ? state_out_slot : state_in_slot]
                                offset:0 atIndex:state_in_slot];
                    [encoder setBuffer:buffers[alternate ? state_in_slot : state_out_slot]
                                offset:0 atIndex:state_out_slot];
                    [encoder setBuffer:buffers[alternate ? area_err_out_slot : area_err_in_slot]
                                offset:0 atIndex:area_err_in_slot];
                    [encoder setBuffer:buffers[alternate ? area_err_in_slot : area_err_out_slot]
                                offset:0 atIndex:area_err_out_slot];
                    // The previous update supplied the CFL partials for this step.
                    dispatch(encoder, choose, 1, choose_width);
                    if (second_order) {
                        dispatch(encoder, prepare, update_groups, update_width);
                        [encoder setBuffer:buffers[rk_base_slot] offset:0 atIndex:state_in_slot];
                        if (endpoint_groups != 0) {
                            const Index phase = 0;
                            [encoder setBytes:&phase length:sizeof(phase) atIndex:rk_phase_slot];
                            dispatch(encoder, endpoints, endpoint_groups, endpoint_width);
                        }
                        dispatch(encoder, predict, update_groups, update_width);
                        [encoder setBuffer:buffers[rk_stage_slot] offset:0 atIndex:state_in_slot];
                        if (endpoint_groups != 0) {
                            const Index phase = 1;
                            [encoder setBytes:&phase length:sizeof(phase) atIndex:rk_phase_slot];
                            dispatch(encoder, endpoints, endpoint_groups, endpoint_width);
                        }
                        dispatch(encoder, update, update_groups, update_width);
                        if (sample_groups != 0) {
                            dispatch(encoder, sample, sample_groups, sample_width);
                        }
                    } else {
                        if (endpoint_groups != 0) {
                            dispatch(encoder, endpoints, endpoint_groups, endpoint_width);
                        }
                        dispatch(encoder, update, update_groups, update_width);
                    }
                }
                [encoder endEncoding];
                [commands commit];
                [commands waitUntilCompleted];
                if ([commands status] != MTLCommandBufferStatusCompleted) {
                    throw std::runtime_error("Metal command batch failed: " + error_text([commands error]));
                }
                result.gpu_seconds += [commands GPUEndTime] - [commands GPUStartTime];
                if (*errors & 2) {
                    const Index failing_step = clock->steps > 0 ? clock->steps - 1 : 0;
                    id<MTLBuffer> active_in = buffers[(failing_step & 1) ? state_out_slot : state_in_slot];
                    const double t0 = static_cast<double>(clock->forcing_time);
                    std::string detail;
                    if (second_order) {
                        detail = describe_flux_failure(
                            input, read_states_as_double(buffers[rk_base_slot], input.cells.size()), t0);
                        if (detail.find("no failing boundary or junction port") != std::string::npos) {
                            detail = describe_flux_failure(
                                input, read_states_as_double(buffers[rk_stage_slot], input.cells.size()),
                                t0 + static_cast<double>(clock->dt));
                        }
                        if (detail.find("no failing boundary or junction port") != std::string::npos) {
                            detail = describe_flux_failure(
                                input, read_states_as_double(active_in, input.cells.size()), t0);
                        }
                    } else {
                        detail = describe_flux_failure(
                            input, read_states_as_double(active_in, input.cells.size()), t0);
                    }
                    throw std::runtime_error(
                        "Metal solver found an unsupported or nonfinite boundary or junction flux (" +
                        detail + ")");
                }
                check_errors(*errors);
                if (clock->interval < interval_count && clock->steps == previous_steps) {
                    throw std::runtime_error("Metal command batch did not advance the simulation");
                }
            }
        }
        result.steps = clock->steps;
        for (std::size_t i = 0; i < volume_count; ++i) {
            const auto volume = volumes[i];
            if (!std::isfinite(volume.net) || !std::isfinite(volume.gross)) {
                throw std::runtime_error("Metal boundary volume exceeds FP32 range");
            }
            result.boundary_volume += static_cast<double>(volume.net) - volume.net_error;
            result.gross_boundary_volume += static_cast<double>(volume.gross) - volume.gross_error;
        }
        const auto* samples = contents<DeviceSample>(buffers[sample_slot]);
        result.samples.reserve(sample_count);
        for (std::size_t i = 0; i < sample_count; ++i) {
            const auto sample = samples[i];
            if (!std::isfinite(sample.stage) || !std::isfinite(sample.discharge)) {
                throw std::runtime_error("Metal solver generated a nonfinite hydrograph sample");
            }
            result.samples.push_back({sample.stage, sample.discharge});
        }
        const auto* final = contents<State<float>>(buffers[(result.steps & 1) ? state_out_slot : state_in_slot]);
        const auto* final_err = contents<float>(buffers[(result.steps & 1) ? area_err_out_slot : area_err_in_slot]);
        result.final.reserve(input.cells.size());
        for (std::size_t i = 0; i < input.cells.size(); ++i) {
            if (!std::isfinite(final_err[i])) {
                throw std::runtime_error("Metal solver generated a nonfinite area compensation");
            }
            const double area = std::max(0.0, static_cast<double>(final[i].area) - final_err[i]);
            result.final.push_back({area, final[i].discharge});
        }
        return result;
    }
}

} // namespace hydro

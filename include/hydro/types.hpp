#pragma once

#ifndef __METAL_VERSION__
#include <cstdint>
#endif

namespace hydro {

#ifdef __METAL_VERSION__
using Index = uint;
#else
using Index = std::uint32_t;
#endif

// Link values with port_bit set index the endpoint table. Other values index cells.
enum : Index {
    port_bit = 0x80000000u,
    left_end = 0,
    right_end = 1,
    discharge_boundary = 0,
    stage_boundary = 1,
    wall_boundary = 2,
};

template<class T>
struct Cell {
    T bed;
    T width;
    T side_slope;
    T dx;
    T manning;
    T cfl_dx; // Minimum length of this cell and its adjacent cells, including across junctions.
#ifdef __METAL_VERSION__
    T storage_depth;
    T storage_slope;
#else
    T storage_depth = T(0);
    T storage_slope = T(0);
#endif
};

template<class T>
struct State {
    T area;
    T discharge; // Positive toward the right along the reach.
};

struct Links {
    Index left;
    Index right;
};

struct Port {
    Index cell;
    Index end;
};

struct Junction {
    Index ports[3];
};

template<class T>
struct Boundary {
    Index port;
    Index kind;
    T base;
    T amplitude;
    T start;
    T duration;
    Index first_sample = 0;
    Index sample_count = 0;
};

template<class T>
struct BoundarySample {
    T time;
    T value; // Elevation in metres or discharge in cubic metres per second.
};

template<class T>
struct LateralSource {
    Index cell;
    Index reserved = 0;
    T base = T(0);
    T amplitude = T(0);
    T start = T(0);
    T duration = T(0);
    T scale = T(1);
    Index first_sample = 0;
    Index sample_count = 0;
};

struct SourceSpan {
    Index first;
    Index count;
    Index volume_slot;
};

template<class T>
struct PortFlux {
    T mass;     // Along the reach, even at a left endpoint.
    T momentum; // Momentum flux less the adjacent cell's hydrostatic pressure.
};

template<class T>
struct InterfaceFlux {
    T mass;
    T left_momentum;
    T right_momentum;
};

template<class T>
struct JunctionFlux {
    PortFlux<T> first;
    PortFlux<T> second;
    PortFlux<T> third;
};

template<class T>
struct ReconstructedFace {
    T bed;
    T width;
    T side_slope;
    T depth;
    T velocity;
    T pressure_correction;
    T storage_depth;
    T storage_slope;
};

template<class T>
struct CellReconstruction {
    ReconstructedFace<T> left;
    ReconstructedFace<T> right;
};

} // namespace hydro

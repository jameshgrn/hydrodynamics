"""Sample surveyed channel sections along the SWOT project river route."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
from pyproj import Transformer
import rasterio
import requests
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point


BASE = "https://noaa-nos-coastal-lidar-pds.s3.us-east-1.amazonaws.com/dem/CoNED_NGOM2_DEM_2022_9562/"
VRT = "CoNED_NGOM2_DEM_2022_m9562_EPSG-6344.vrt"
BR = (-91.1915556, 30.44566667)
BELLE = (-89.97784705, 29.85715084)
HOP = (-89.254722, 29.151111)
JETTY = (-89.4075, 28.9322)
SW_SHEETS = ("SW_08_SWP_20131105", "SW_09_SWP_20130830",
             "SW_10_SWP_20130402", "SW_11_SWP_20130806")
US_FOOT = 1200. / 3937.


def project(coords, crs_from=4326):
    t = Transformer.from_crs(crs_from, 6344, always_xy=True)
    return np.column_stack(t.transform(*np.asarray(coords).T))


def southwest_soundings(project_dir):
    root = project_dir / "data/sources/bathy/ehydro/mississippi"
    values = []
    for name in SW_SHEETS:
        with ZipFile(root / (name + ".ZIP")) as archive:
            members = [s for s in archive.namelist() if s.lower().endswith(".xyz")]
            if len(members) != 1:
                raise ValueError(f"expected one thinned XYZ in {name}")
            with archive.open(members[0]) as file:
                xyz = np.loadtxt(file, usecols=(0, 1, 2))
        # USACE SW Pass chart at 01525 gives NAVD88 zero as +2.97 ft MLG.
        xy = project(xyz[:, :2], 3452)
        values.append(np.column_stack((xy, (xyz[:, 2] - 2.97) * US_FOOT)))
    return np.concatenate(values)


def route(project_dir, soundings):
    nodefile = project_dir / "data/derived/mississippi_v17c_nodes.geojson"
    with nodefile.open() as source:
        features = json.load(source)["features"]
    rows = sorted((f["properties"] for f in features if f["properties"]["dist_out"] < 420_000),
                  key=lambda f: f["dist_out"])
    points = project([(r["lon"], r["lat"]) for r in rows])
    # Extend the final SWORD reach to the along-channel East Jetty station.
    # Track the deep surveyed fairway across successive transverse slices.
    start = points[0]
    end = project([JETTY])[0]
    axis = (end - start) / np.linalg.norm(end - start)
    cross = np.array([-axis[1], axis[0]])
    along = (soundings[:, :2] - start) @ axis
    across = (soundings[:, :2] - start) @ cross
    offshore = []
    for s in np.arange(300., np.linalg.norm(end - start) + 1., 300.):
        keep = (np.abs(along - s) <= 220.) & (np.abs(across) <= 550.) & (soundings[:, 2] < -10.)
        if np.count_nonzero(keep) < 5:
            raise ValueError(f"insufficient deep channel soundings {s:.0f} m seaward of SWORD")
        offshore.append(start + s * axis + np.median(across[keep]) * cross)
    offshore = np.array(offshore)
    offset = (offshore - start) @ cross
    offset = np.convolve(np.pad(offset, (1, 1), mode="edge"), [0.25, 0.5, 0.25], mode="valid")
    offshore = start + np.arange(1, len(offshore) + 1)[:, None] * 300. * axis + offset[:, None] * cross
    line = LineString(np.vstack((offshore[::-1], points)))
    stations = {name: line.project(Point(xy)) for name, xy in
                zip(("baton_rouge", "belle_chasse", "head_of_passes"), project([BR, BELLE, HOP]))}
    return line, stations


def sample_coned(vrt, xy):
    tree = ET.parse(vrt).getroot()
    x0, dx, rx, y0, ry, dy = map(float, tree.findtext("GeoTransform").split(","))
    if (dx, rx, ry, dy) != (1., 0., 0., -1.):
        raise ValueError("unexpected CoNED VRT pixel geometry")
    tiles = {}
    for source in tree.findall(".//ComplexSource"):
        rect = source.find("DstRect")
        x, y, width, height = (int(rect.get(k)) for k in ("xOff", "yOff", "xSize", "ySize"))
        if x % 4096 or y % 4096 or max(width, height) > 4096:
            raise ValueError("unexpected CoNED tile layout")
        tiles[(x // 4096, y // 4096)] = source.findtext("SourceFilename")
    cols = np.floor(xy[:, 0] - x0).astype(int)
    rows = np.floor(y0 - xy[:, 1]).astype(int)
    groups = {}
    for i, key in enumerate(zip(cols // 4096, rows // 4096)):
        if key in tiles:
            groups.setdefault(key, []).append(i)

    def read(item):
        key, indices = item
        ids = np.array(indices)
        c, r = cols[ids] % 4096, rows[ids] % 4096
        url = BASE + tiles[key]
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="25",
                          CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_MAX_RETRY="2"):
            with rasterio.open("/vsicurl/" + url) as image:
                nr, nc = image.height // 4, image.width // 4
                block = image.read(1, out_shape=(nr, nc), masked=True)
                found = block[r * nr // image.height, c * nc // image.width].filled(np.nan)
        return ids, found

    elevations = np.full(len(xy), np.nan)
    print(f"Sampling {len(groups)} CoNED tiles", flush=True)
    with ThreadPoolExecutor(max_workers=12) as pool:
        for i, (indices, values) in enumerate(pool.map(read, groups.items()), start=1):
            elevations[indices] = values
            if i % 20 == 0:
                print(f"{i} / {len(groups)} tiles", flush=True)
    return elevations, sorted(tiles[k] for k in groups)


def sample(project_dir, out):
    out.mkdir(parents=True, exist_ok=True)
    vrt = out / VRT
    if not vrt.exists():
        response = requests.get(BASE + VRT, timeout=30)
        response.raise_for_status()
        vrt.write_bytes(response.content)
    soundings = southwest_soundings(project_dir)
    line, stations = route(project_dir, soundings)
    length = stations["baton_rouge"]
    chainage = np.linspace(0., length, round(length / 500.) + 1)
    centers = np.array([line.interpolate(s).coords[0] for s in chainage])
    upstream = np.array([line.interpolate(min(s + 260., line.length)).coords[0] for s in chainage])
    downstream = np.array([line.interpolate(max(s - 260., 0.)).coords[0] for s in chainage])
    direction = upstream - downstream
    normal = direction[:, ::-1] * np.array([-1., 1.]) / np.linalg.norm(direction, axis=1)[:, None]
    offset = np.arange(-1500., 1501., 5.)
    xy = centers[:, None, :] + normal[:, None, :] * offset[None, :, None]
    flat = xy.reshape(-1, 2)
    elevations, tiles = sample_coned(vrt, flat)
    survey = np.isfinite(elevations)
    # In the outer pass the CoNED mosaic ends before the East Jetty. Interpolate
    # only in the raw Southwest Pass sounding footprint there.
    outer = (chainage < stations["head_of_passes"])[:, None] & (~survey.reshape(xy.shape[:2]))
    if outer.any():
        selected = np.flatnonzero(outer.ravel())
        near, _ = cKDTree(soundings[:, :2]).query(flat[selected])
        inside = selected[near <= 175.]
        elevations[inside] = LinearNDInterpolator(soundings[:, :2], soundings[:, 2])(flat[inside])
    source = np.where(survey, 1, np.where(np.isfinite(elevations), 2, 0))
    np.savez_compressed(out / "transects.npz", chainage=chainage, offset=offset, xy=xy,
                        elevation=elevations.reshape(xy.shape[:2]), source=source.reshape(xy.shape[:2]))
    manifest = {"projection_epsg": 6344, "vertical_datum": "NAVD88", "chainage_m": stations,
                "route": str(project_dir / "data/derived/mississippi_v17c_nodes.geojson"),
                "coned_vrt": BASE + VRT, "coned_sampling_resolution_m": 4,
                "coned_tiles": tiles, "southwest_raw_sheets": SW_SHEETS,
                "southwest_raw_offset_ft": -2.97}
    (out / "survey.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{len(chainage)} sampled transects over {length / 1000:.1f} km", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("swot_backwater", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sample(args.swot_backwater, args.output)

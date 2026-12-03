"""Disaggregate one UTC daily fusion month to 3-hour precipitation totals."""
import argparse
import calendar
import logging
import os
import tempfile
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timedelta
from pathlib import Path

import netCDF4 as nc
import numpy as np


IMERG_ROOT = Path("/path/to/imerg_half_hourly")
ERA5_ROOT = Path("/path/to/era5_hourly")
GLOBAL_LAT = -89.95 + np.arange(1800) * 0.1
FIRST_KEPT_LAT = int(np.searchsorted(GLOBAL_LAT, -60.0))
LAT = GLOBAL_LAT[FIRST_KEPT_LAT:]
LON = -179.95 + np.arange(3600) * 0.1
HOUR = timedelta(hours=1)
TIME_UNITS = "hours since 1970-01-01 00:00:00"
CALENDAR = "proleptic_gregorian"
FILL = np.float32(-9999.0)
WET = 1e-6
ERA5_ZERO = 1e-5
PACK_STEP = 0.01
PACK_SLOT_TOL = 0.0101
PACKING_DTYPES = {"uint16": "u2", "uint32": "u4"}
GRID_ATOL = 2e-5
LOG = logging.getLogger(__name__)


def field(data):
    return np.array(np.ma.filled(data, np.nan), dtype=np.float32, copy=True)


def check_coords(actual, expected, label):
    if actual.shape != expected.shape or not np.allclose(actual, expected, atol=GRID_ATOL, rtol=0):
        raise ValueError(f"Unexpected {label} coordinates")


def latitude_slice(coords, label, allow_global=False):
    if allow_global and coords.shape == GLOBAL_LAT.shape:
        check_coords(coords, GLOBAL_LAT, label)
        return slice(FIRST_KEPT_LAT, None)
    check_coords(coords, LAT, label)
    return slice(None)


def datetimes(var):
    value = nc.num2date(var[:], var.units, getattr(var, "calendar", "standard"))
    return [datetime(t.year, t.month, t.day, t.hour, t.minute, t.second) for t in value]


def imerg_path(root, stamp):
    end = stamp + timedelta(minutes=30, seconds=-1)
    minute = stamp.hour * 60 + stamp.minute
    name = f"3B-HHR.MS.MRG.3IMERG.{stamp:%Y%m%d}-S{stamp:%H%M%S}-E{end:%H%M%S}.{minute:04d}.V07B.HDF5.nc4"
    return root / str(stamp.year) / name


def imerg_day(root, day):
    if day.year < 1998:
        return None, 0
    result = np.zeros((8, LAT.size, LON.size), dtype=np.float32)
    missing = 0
    for slot in range(8):
        paths = []
        absent = 0
        for i in range(6):
            stamp = day + timedelta(minutes=180 * slot + 30 * i)
            path = imerg_path(root, stamp)
            if not path.is_file():
                # The archive also contains the NASA subset download naming.
                path = path.with_suffix(".SUB.nc4")
                if not path.is_file():
                    absent += 1
                    continue
            paths.append(path)
        if absent:
            missing += absent
            result[slot].fill(np.nan)
            continue
        for path in paths:
            with nc.Dataset(path) as source:
                p = source["precipitation"]
                if p.shape[0] != 1 or p.units not in {"mm/hr", "mm/h", "mm h-1"}:
                    raise ValueError(f"{path}: unsupported IMERG variable")
                lat = np.asarray(source["lat"][:])
                lon = np.asarray(source["lon"][:])
                descending = lat[0] > lat[-1]
                rows = latitude_slice(lat[::-1] if descending else lat, f"{path} latitude",
                                      allow_global=True)
                source_rows = slice(None, lat.size - (rows.start or 0)) if descending else rows
                if p.dimensions == ("time", "lon", "lat"):
                    values = field(p[0, :, source_rows]).T
                elif p.dimensions == ("time", "lat", "lon"):
                    values = field(p[0, source_rows, :])
                else:
                    raise ValueError(f"{path}: unsupported IMERG dimensions {p.dimensions}")
                if descending:
                    values = values[::-1]
                if lon[0] >= 0 or lon[0] > lon[-1]:
                    wrapped = (lon.astype(np.float64) + 180) % 360 - 180
                    order = np.argsort(wrapped)
                    values, lon = values[:, order], wrapped[order]
                check_coords(lon, LON, f"{path} longitude")
                values[(~np.isfinite(values)) | (values < 0)] = np.nan
                values *= np.float32(0.5)
                result[slot] += values
    return result, missing


def nearest(axis, targets):
    right = np.clip(np.searchsorted(axis, targets), 1, len(axis) - 1)
    left = right - 1
    return np.where(targets - axis[left] <= axis[right] - targets, left, right)


class Era5:
    def __init__(self, root, resources, archive_1979=None):
        self.root = root
        self.archive_1979 = archive_1979
        self.resources = resources
        self.files = {}
        self.coordinates = None
        self.lat_index = self.lon_index = None

    def open_month(self, stamp):
        key = stamp.year, stamp.month
        if key not in self.files:
            root = self.archive_1979 if stamp.year == 1979 and self.archive_1979 else self.root
            path = root / str(stamp.year) / f"reanalysis-era5-single-levels_total_precipitation_{stamp:%Y_%m}.nc"
            source = self.resources.enter_context(nc.Dataset(path))
            precip = source["tp"]
            if precip.dimensions != ("valid_time", "latitude", "longitude") or precip.units != "m":
                raise ValueError(f"{path}: unexpected ERA5 dimensions or units")
            stamps = datetimes(source["valid_time"])
            if any(end - start != HOUR for start, end in zip(stamps, stamps[1:])):
                raise ValueError(f"{path}: non-contiguous hourly time axis")
            lat = np.asarray(source["latitude"][:])
            lon = np.asarray(source["longitude"][:])
            if self.coordinates is None:
                self.coordinates = lat, lon
                order_lat = np.argsort(lat)
                normalized = (lon + 180) % 360 - 180
                order_lon = np.argsort(normalized)
                sorted_lon = normalized[order_lon]
                if (np.any(np.diff(lat[order_lat]) <= 0) or np.any(np.diff(sorted_lon) <= 0)
                        or lat.min() > LAT[0] or lat.max() < LAT[-1]):
                    raise ValueError(f"{path}: unsupported ERA5 grid")
                padded_lon = np.r_[sorted_lon[-1] - 360, sorted_lon, sorted_lon[0] + 360]
                padded_idx = np.r_[order_lon[-1], order_lon, order_lon[0]]
                source_rows = order_lat[nearest(lat[order_lat], LAT)]
                first, last = int(source_rows.min()), int(source_rows.max())
                self.native_rows = slice(first, last + 1)
                self.lat_index = source_rows - first
                self.lon_index = padded_idx[nearest(padded_lon, LON)]
            elif any(not np.array_equal(a, b) for a, b in zip(self.coordinates, (lat, lon))):
                raise ValueError(f"{path}: ERA5 grid changes at month boundary")
            self.files[key] = precip, {stamp: i for i, stamp in enumerate(stamps)}
        return self.files[key]

    def day(self, day):
        begin, last = day + HOUR, day + 24 * HOUR
        precip, index = self.open_month(begin)
        first = index[begin]
        if last.month == begin.month:
            hourly = field(precip[first:index[last] + 1, self.native_rows, :])
        else:
            following, following_index = self.open_month(last)
            last_index = following_index[last]
            hourly = np.concatenate((
                field(precip[first:, self.native_rows, :]),
                field(following[last_index:last_index + 1, self.native_rows, :]),
            ))
        if hourly.shape[0] != 24:
            raise ValueError(f"{day:%Y-%m-%d}: expected 24 ERA5 hours")
        hourly[~np.isfinite(hourly)] = np.nan
        totals = hourly.reshape(8, 3, *hourly.shape[1:]).sum(axis=1) * 1000
        totals[totals <= -ERA5_ZERO] = np.nan
        totals[np.abs(totals) < ERA5_ZERO] = 0.0
        return totals


def disaggregate(daily, imerg, era, day):
    missing = np.isnan(daily)
    if np.any((~missing) & ((daily < 0) | (~np.isfinite(daily)))):
        raise ValueError(f"{day:%Y-%m-%d}: invalid daily fusion value")
    wet = daily >= WET
    if imerg is None:
        imerg_ready = np.zeros_like(wet)
    else:
        imerg_sum = imerg.sum(axis=0, dtype=np.float64)
        imerg_ready = wet & np.isfinite(imerg_sum) & (imerg_sum >= WET)
    fallback = wet & ~imerg_ready
    era_native = era.day(day) if fallback.any() else None
    out = np.zeros((8, *daily.shape), dtype=np.float32)
    counts = Counter(missing=int(missing.sum()), dry=int((~missing & ~wet).sum()),
                     imerg=int(imerg_ready.sum()), era5=0, uniform=0)
    for first in range(0, daily.shape[0], 100):
        rows = slice(first, first + 100)
        block = out[:, rows, :]
        totals = daily[rows]
        block[:, missing[rows]] = FILL
        selected = imerg_ready[rows]
        if selected.any():
            block[:, selected] = (imerg[:, rows, :][:, selected] / imerg_sum[rows][selected]) * totals[selected]
        y, x = np.nonzero(fallback[rows])
        if y.size:
            rain = era_native[:, era.lat_index[y + first], era.lon_index[x]]
            sums = rain.sum(axis=0, dtype=np.float64)
            valid = np.isfinite(sums) & (sums > WET)
            block[:, y[valid], x[valid]] = rain[:, valid] / sums[valid] * totals[y[valid], x[valid]]
            block[:, y[~valid], x[~valid]] = totals[y[~valid], x[~valid]] / 8
            counts["era5"] += int(valid.sum())
            counts["uniform"] += int((~valid).sum())
    if sum(counts.values()) != daily.size:
        raise RuntimeError(f"{day:%Y-%m-%d}: incomplete allocation")
    return out, counts


def validate_day(out, daily, day):
    missing = np.isnan(daily)
    if np.any(out[:, missing] != FILL):
        raise ValueError(f"{day:%Y-%m-%d}: daily missing value was not preserved")
    max_error = 0.0
    for first in range(0, daily.shape[0], 100):
        rows = slice(first, first + 100)
        available = ~missing[rows]
        data = out[:, rows, :][:, available]
        target = daily[rows][available]
        if np.any(~np.isfinite(data)) or np.any(data < 0):
            raise ValueError(f"{day:%Y-%m-%d}: invalid 3-hour precipitation")
        error = np.abs(data.sum(axis=0, dtype=np.float64) - target)
        tolerance = np.maximum(1e-5, 2 * np.finfo(np.float32).eps * target)
        if np.any(error > tolerance):
            raise ValueError(f"{day:%Y-%m-%d}: daily conservation failed, max={error.max()}")
        max_error = max(max_error, float(error.max(initial=0.0)))
    return max_error


def packing_fill(packing):
    return np.iinfo(np.dtype(PACKING_DTYPES[packing])).max


def pack_day(out, daily, day, packing):
    validate_day(out, daily, day)
    fill = packing_fill(packing)
    packed = np.full(out.shape, fill, dtype=PACKING_DTYPES[packing])
    for first in range(0, daily.shape[0], 100):
        rows = slice(first, first + 100)
        available = np.isfinite(daily[rows])
        rain = out[:, rows, :][:, available]
        target = np.rint(daily[rows][available].astype(np.float64) / PACK_STEP)
        cumulative = np.rint(np.cumsum(rain, axis=0, dtype=np.float64) / PACK_STEP)
        np.minimum(cumulative, target, out=cumulative)
        cumulative[-1] = target
        # Differencing rounded cumulative totals carries the rounding error forward.
        ticks = np.diff(cumulative, axis=0, prepend=0)
        if np.any(ticks < 0) or np.any(ticks >= fill):
            raise ValueError(f"{day:%Y-%m-%d}: values exceed {packing} range; use --packing uint32")
        if np.any(np.abs(ticks * PACK_STEP - rain) > PACK_SLOT_TOL):
            raise ValueError(f"{day:%Y-%m-%d}: packing exceeded the per-slot error bound")
        block = packed[:, rows, :]
        block[:, available] = ticks
    return packed


def validate_packed_day(out, daily, day, packing):
    fill = packing_fill(packing)
    max_error = 0.0
    for first in range(0, daily.shape[0], 100):
        rows = slice(first, first + 100)
        values = out[:, rows, :]
        available = np.isfinite(daily[rows])
        data = values[:, available]
        if np.any(values[:, ~available] != fill) or np.any(data == fill):
            raise ValueError(f"{day:%Y-%m-%d}: packed missing values do not match daily fusion")
        target = daily[rows][available].astype(np.float64)
        ticks = data.sum(axis=0, dtype=np.uint64)
        if not np.array_equal(ticks, np.rint(target / PACK_STEP)):
            raise ValueError(f"{day:%Y-%m-%d}: packed daily conservation failed")
        error = np.abs(ticks * PACK_STEP - target)
        max_error = max(max_error, float(error.max(initial=0.0)))
    return max_error


def write_axes(target, days, daily_variable_layout=False):
    starts = [day + 3 * slot * HOUR for day in days for slot in range(8)]
    target.createDimension("time", len(starts))
    target.createDimension("lat", LAT.size)
    target.createDimension("lon", LON.size)
    if not daily_variable_layout:
        target.createDimension("nv", 2)
    for name, coords, units in (("lat", LAT, "degrees_north"), ("lon", LON, "degrees_east")):
        var = target.createVariable(name, "f8", (name,))
        var[:] = coords
        var.units = units
    time = target.createVariable("time", "i8", ("time",))
    time.units, time.calendar = TIME_UNITS, CALENDAR
    time[:] = nc.date2num(starts, TIME_UNITS, CALENDAR)
    if daily_variable_layout:
        time.long_name = "UTC start of 3-hour accumulation interval"
        time.interval_hours = 3
    else:
        time.bounds = "time_bnds"
        bounds = target.createVariable("time_bnds", "i8", ("time", "nv"))
        bounds.units, bounds.calendar = TIME_UNITS, CALENDAR
        bounds[:] = np.column_stack((time[:], time[:] + 3))


def check_output_layout(result, days, packing, allow_global=False, daily_variable_layout=False):
    path = result.filepath()
    lat = np.asarray(result["lat"][:])
    rows = latitude_slice(lat, "output latitude", allow_global=allow_global)
    check_coords(np.asarray(result["lon"][:]), LON, "output longitude")
    expected = [day + 3 * slot * HOUR for day in days for slot in range(8)]
    if datetimes(result["time"]) != expected:
        raise ValueError(f"{path}: incorrect 3-hour timestamps")
    if daily_variable_layout:
        if set(result.variables) != {"lat", "lon", "time", "precipitation"} or result["time"].interval_hours != 3:
            raise ValueError(f"{path}: incorrect 3-hour intervals or variable layout")
    else:
        t, b = result["time"][:], result["time_bnds"][:]
        if not np.array_equal(b, np.column_stack((t, t + 3))):
            raise ValueError(f"{path}: incorrect 3-hour intervals")
    var = result["precipitation"]
    dtype = np.dtype(PACKING_DTYPES[packing]) if packing else np.dtype("f4")
    fill = packing_fill(packing) if packing else FILL
    scale = PACK_STEP if packing else 1.0
    if (var.dimensions != ("time", "lat", "lon") or var.dtype != dtype
            or var.shape != (len(expected), lat.size, LON.size) or var.units != "mm"
            or var._FillValue != fill or getattr(var, "scale_factor", 1.0) != scale
            or getattr(var, "add_offset", 0.0) != 0.0):
        raise ValueError(f"{path}: incorrect output precipitation format")
    var.set_auto_maskandscale(False)
    return var, rows


def validate_output(path, daily, daily_rows, days, packing, daily_variable_layout=False):
    last_error = 0.0
    with nc.Dataset(path) as result:
        var, _ = check_output_layout(result, days, packing, daily_variable_layout=daily_variable_layout)
        for i, day in enumerate(days):
            rain = var[i * 8:(i + 1) * 8]
            total = field(daily[i, daily_rows, :])
            if packing:
                error = validate_packed_day(rain, total, day, packing)
            else:
                error = validate_day(rain, total, day)
            last_error = max(last_error, error)
    return last_error


def process_month(month, daily_path, output_path, imerg_root, era_root, packing=None, repack_from=None,
                  daily_variable_layout=False, era_1979_root=None):
    days = [month.replace(day=i) for i in range(1, calendar.monthrange(month.year, month.month)[1] + 1)]
    if not output_path.parent.is_dir():
        raise FileNotFoundError(output_path.parent)
    if output_path.exists():
        raise FileExistsError(output_path)
    if repack_from is None and (not era_root.is_dir() or
            (month.year >= 1998 and not (imerg_root / str(month.year)).is_dir())):
        raise FileNotFoundError("Expected ERA5 root and, from 1998, IMERG year directory")
    with ExitStack() as stack:
        source = stack.enter_context(nc.Dataset(daily_path))
        daily = source["precipitation"]
        if daily.dimensions != ("time", "lat", "lon") or daily.units != "mm/day":
            raise ValueError(f"{daily_path}: unexpected daily dimensions or units")
        if datetimes(source["time"]) != days:
            raise ValueError(f"{daily_path}: daily time axis does not match {month:%Y-%m}")
        daily_rows = latitude_slice(np.asarray(source["lat"][:]), "daily latitude", allow_global=True)
        check_coords(np.asarray(source["lon"][:]), LON, "daily longitude")
        previous_rain = None
        stats = Counter()
        gaps = 0
        if repack_from is None:
            era = Era5(era_root, stack, era_1979_root)
        else:
            packing = packing or "uint16"
            previous = stack.enter_context(nc.Dataset(repack_from))
            previous_rain, previous_rows = check_output_layout(
                previous, days, None, allow_global=True, daily_variable_layout='time_bnds' not in previous.variables,
            )
            for name in ("imerg", "era5", "uniform", "dry", "missing"):
                value = getattr(previous, f"grid_days_{name}", None)
                if value is not None:
                    stats[name] = int(value)
            gaps = getattr(previous, "missing_imerg_half_hour_files", None)
        fd, temp = tempfile.mkstemp(prefix=f".{output_path.name}.", suffix=".partial", dir=output_path.parent)
        os.close(fd)
        try:
            with nc.Dataset(temp, "w", format="NETCDF4") as target:
                target.description = "Three-hourly precipitation disaggregated from daily fusion totals."
                target.source_daily = str(daily_path)
                target.geospatial_lat_min = float(LAT[0])
                target.geospatial_lat_max = float(LAT[-1])
                target.rain_pattern_priority = "IMERG; ERA5; uniform (ERA5 then uniform before 1998)"
                target.day_window = "Each labeled fusion day is assigned to 00:00 through 24:00 UTC."
                write_axes(target, days, daily_variable_layout)
                dtype = PACKING_DTYPES[packing] if packing else "f4"
                fill = packing_fill(packing) if packing else FILL
                var = target.createVariable("precipitation", dtype, ("time", "lat", "lon"),
                                            fill_value=fill, zlib=True, complevel=1, shuffle=True,
                                            chunksizes=(8, 100, 100))
                if packing:
                    var.scale_factor = np.float64(PACK_STEP)
                    var.add_offset = np.float64(0)
                    var.set_auto_maskandscale(False)
                    target.packing = f"{packing}; {PACK_STEP} mm per tick; daily totals rounded to nearest tick"
                if repack_from is not None:
                    target.repacked_from = str(repack_from)
                var.units = "mm"
                var.long_name = "Precipitation amount accumulated over each three-hour interval"
                var.cell_methods = "time: sum"
                for i, day in enumerate(days):
                    total = field(daily[i, daily_rows, :])
                    window = slice(i * 8, (i + 1) * 8)
                    if previous_rain is None:
                        imerg, absent = imerg_day(imerg_root, day)
                        out, counts = disaggregate(total, imerg, era, day)
                        del imerg
                        stats.update(counts)
                        gaps += absent
                        LOG.info("%s %s missing_imerg_files=%d", day.date(), dict(counts), absent)
                    else:
                        out = previous_rain[window, previous_rows, :]
                        LOG.info("%s repacking existing 3-hour amounts", day.date())
                    var[window] = pack_day(out, total, day, packing) if packing else out
                    del out
                for name, count in stats.items():
                    target.setncattr(f"grid_days_{name}", np.int64(count))
                if gaps is not None:
                    target.missing_imerg_half_hour_files = gaps
            max_error = validate_output(temp, daily, daily_rows, days, packing, daily_variable_layout)
            os.link(temp, output_path)
        finally:
            os.unlink(temp)
    LOG.info("COMPLETE %s shape=%s bytes=%d max_daily_error_mm=%.9g %s missing_imerg_files=%d",
             output_path, (len(days) * 8, LAT.size, LON.size), output_path.stat().st_size, max_error, dict(stats), gaps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--month", required=True, type=lambda value: datetime.strptime(value, "%Y-%m"))
    parser.add_argument("--daily", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--imerg-root", type=Path, default=IMERG_ROOT)
    parser.add_argument("--era5-root", type=Path, default=ERA5_ROOT)
    parser.add_argument("--era5-1979-root", type=Path,
                        help="Optional ERA5 archive root containing the 1979 directory")
    parser.add_argument("--packing", choices=PACKING_DTYPES,
                        help="Store precipitation as integers with 0.01 mm resolution")
    parser.add_argument("--repack-from", type=Path,
                        help="Pack an existing float32 3-hour file without rereading reference data")
    parser.add_argument('--daily-variable-layout', action='store_true',
                        help='Use the same four variable names as daily SUA files')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    process_month(args.month, args.daily, args.output, args.imerg_root, args.era5_root,
                  packing=args.packing, repack_from=args.repack_from,
                  daily_variable_layout=args.daily_variable_layout, era_1979_root=args.era5_1979_root)


if __name__ == "__main__":
    main()

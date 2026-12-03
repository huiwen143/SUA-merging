"""Prepared input I/O, uncompressed rainfall blocks, and monthly assembly."""
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
import os
import shutil
import netCDF4
import numpy as np
from .algorithms import ensure_complete
from .config import PRODUCTS, daily_path

LAT = -90 + (np.arange(1800) + 0.5) * 0.1
LON = -180 + (np.arange(3600) + 0.5) * 0.1
RAIN_START = int(np.searchsorted(LAT, -60.0))
TIME_UNITS = 'days since 1970-01-01 00:00:00'


def check_coordinates(dataset, ys=slice(None), xs=slice(None)):
    for name, expected, selection in (('lat', LAT, ys), ('lon', LON, xs)):
        variable = dataset.variables[name]
        if variable.dimensions != (name,) or variable.shape != expected.shape:
            raise ValueError(f'Invalid {name} coordinate dimensions: {dataset.filepath()}')
        actual = np.asarray(np.ma.filled(variable[selection], np.nan))
        if not np.allclose(actual, expected[selection], rtol=0, atol=2e-5):
            raise ValueError(f'Invalid {name} coordinate values: {dataset.filepath()}')


def check_daily_file(dataset, days):
    variable = dataset.variables['precipitation']
    if variable.dimensions != ('time', 'lat', 'lon') or variable.shape != (len(days), 1800, 3600):
        raise ValueError(f'Expected precipitation(time, lat, lon): {dataset.filepath()}')
    if getattr(variable, 'units', None) != 'mm/day':
        raise ValueError(f'Precipitation units must be mm/day: {dataset.filepath()}')
    time = dataset.variables['time']
    if time.dimensions != ('time',):
        raise ValueError(f'Invalid time coordinate: {dataset.filepath()}')
    calendar = getattr(time, 'calendar', 'standard')
    if calendar not in ('standard', 'gregorian', 'proleptic_gregorian'):
        raise ValueError(f'Unsupported calendar: {dataset.filepath()}')
    decoded = netCDF4.num2date(time[:], time.units, calendar)
    actual = [(d.year, d.month, d.day, d.hour, d.minute, d.second, d.microsecond) for d in decoded]
    expected = [(d.year, d.month, d.day, 0, 0, 0, 0) for d in days]
    if actual != expected:
        raise ValueError(f'Time must list every calendar day at midnight in order: {dataset.filepath()}')


def inspect_inputs(config):
    """Check every file header and date before creating outputs."""
    days = config.days
    for product in config.products:
        if product is None:
            continue
        for month, selection in zip(config.months, config.month_slices):
            if not config.required_input(product, month):
                continue
            with netCDF4.Dataset(daily_path(config, product, month)) as dataset:
                check_coordinates(dataset)
                check_daily_file(dataset, days[selection])


def load_tile(config, bounds):
    """Return float32 (grid, day, product), with longitude varying fastest."""
    y0, y1, x0, x1 = bounds
    ys, xs = slice(y0, y1), slice(x0, x1)
    count = (y1 - y0) * (x1 - x0)
    days = config.days
    inputs = np.full((count, len(days), 4), np.nan, np.float32)
    for column, product in enumerate(config.products):
        if product is None:
            continue
        for month, selection in zip(config.months, config.month_slices):
            if not config.required_input(product, month):
                continue
            with netCDF4.Dataset(daily_path(config, product, month)) as dataset:
                check_coordinates(dataset, ys, xs)
                check_daily_file(dataset, days[selection])
                values = dataset.variables['precipitation'][:, ys, xs]
                values = np.asarray(np.ma.filled(np.ma.asarray(values, dtype=np.float32), np.nan))
                values[~np.isfinite(values) | (values < 0)] = np.nan
                inputs[:, selection, column] = values.transpose(1, 2, 0).reshape(count, -1)
    coverage = np.isfinite(inputs[:, :, 3]).sum(1) >= config.min_samples
    return inputs, coverage


def final_path(config, month):
    return Path(config.output_root) / 'final' / 'merged' / f'SUA_{month.replace("-", "")}.nc'


def block_path(config, index):
    rank = index % config.compute_ranks
    return Path(config.output_root) / 'blocks' / f'rank_{rank}' / f'block_{index:03d}.nc'


def release_file_cache(path):
    """Flush and hint eviction of this job's output file pages only."""
    descriptor = os.open(path, os.O_RDWR)
    try:
        os.fsync(descriptor)
        if hasattr(os, 'posix_fadvise'):
            try:
                os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
    finally:
        os.close(descriptor)


def prepare_outputs(config):
    """Create empty final files once, before parallel compute and merge steps."""
    root = Path(config.output_root)
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise FileExistsError('Use a new or empty output directory')
    root.mkdir(parents=True, exist_ok=True)
    required = 1800 * 3600 * len(config.days) * 4 * 2 * 1.1
    if shutil.disk_usage(root).free < required:
        raise OSError('Reserve space for uncompressed blocks and final rainfall plus 10%')
    for rank in range(config.compute_ranks):
        (root / 'blocks' / f'rank_{rank}').mkdir(parents=True)
    (root / 'final' / 'merged').mkdir(parents=True)
    days = config.days
    for month, selection in zip(config.months, config.month_slices):
        current = days[selection]
        with netCDF4.Dataset(final_path(config, month), 'w', format='NETCDF4') as dataset:
            for name, size in (('time', len(current)), ('lat', len(LAT) - RAIN_START), ('lon', 3600)):
                dataset.createDimension(name, size)
            for name, values, units in (('lat', LAT[RAIN_START:], 'degrees_north'), ('lon', LON, 'degrees_east')):
                variable = dataset.createVariable(name, 'f8', (name,))
                variable[:] = values
                variable.units = units
                variable.standard_name = 'latitude' if name == 'lat' else 'longitude'
            time = dataset.createVariable('time', 'i4', ('time',))
            time.units = TIME_UNITS
            time.calendar = 'proleptic_gregorian'
            time.standard_name = 'time'
            time[:] = netCDF4.date2num([datetime(d.year, d.month, d.day) for d in current],
                                       time.units, time.calendar)
            rain = dataset.createVariable('precipitation', 'f4', ('time', 'lat', 'lon'),
                                          fill_value=-9999.0, zlib=True,
                                          complevel=config.compression,
                                          chunksizes=(1, config.tile_lat, config.tile_lon))
            rain.units = 'mm/day'
            rain.long_name = 'Daily accumulated precipitation'


def write_block(config, index, rainfall):
    """Each worker writes one contiguous block, avoiding large IPC arrays."""
    y0, y1, x0, x1 = config.tiles[index]
    height, width = y1 - y0, x1 - x0
    if rainfall.shape != (height * width, len(config.days)):
        raise ValueError('Unexpected block rainfall dimensions')
    ensure_complete(rainfall, f'Block {index} before writing')
    path = block_path(config, index)
    temporary = path.with_suffix('.nc.partial')
    if path.exists() or temporary.exists():
        raise FileExistsError(f'Block output already exists: {path}')
    with netCDF4.Dataset(temporary, 'w', format='NETCDF4') as dataset:
        for name, size in (('time', len(config.days)), ('lat', height), ('lon', width)):
            dataset.createDimension(name, size)
        dataset.tile_index = index
        dataset.bounds = np.array([y0, y1, x0, x1], np.int32)
        dataset.config_signature = config.signature()
        variable = dataset.createVariable('merged', 'f4', ('time', 'lat', 'lon'), contiguous=True)
        variable.units = 'mm/day'
        variable[:] = rainfall.reshape(height, width, -1).transpose(2, 0, 1)
    os.replace(temporary, path)
    release_file_cache(path)


def check_block(config, index, dataset):
    y0, y1, x0, x1 = config.tiles[index]
    if (int(dataset.tile_index) != index or tuple(dataset.bounds) != (y0, y1, x0, x1)
            or dataset.config_signature != config.signature()):
        raise ValueError(f'Block metadata differs: {dataset.filepath()}')
    variable = dataset.variables['merged']
    if variable.dimensions != ('time', 'lat', 'lon') or variable.shape != (
            len(config.days), y1 - y0, x1 - x0):
        raise ValueError(f'Block shape differs: {dataset.filepath()}')


def merge_months(config, rank, ranks):
    """Assign whole months to ranks; no two ranks write the same final file."""
    assigned = list(range(len(config.months)))[rank::ranks]
    if not assigned:
        return
    with ExitStack() as stack:
        blocks = {}
        for index in range(len(config.tiles)):
            dataset = stack.enter_context(netCDF4.Dataset(block_path(config, index)))
            check_block(config, index, dataset)
            blocks[index] = dataset
        for month_index in assigned:
            month, selection = config.months[month_index], config.month_slices[month_index]
            path = final_path(config, month)
            with netCDF4.Dataset(path, 'r+') as output:
                variable = output.variables['precipitation']
                variable.set_var_chunk_cache(size=1024**2, nelems=1009, preemption=0.75)
                for index, source in blocks.items():
                    y0, y1, x0, x1 = config.tiles[index]
                    values = np.asarray(np.ma.filled(source.variables['merged'][selection], np.nan))
                    ensure_complete(values, f'Month {month}, block {index} during assembly')
                    if y1 > RAIN_START:
                        start = max(y0, RAIN_START)
                        variable[:, start-RAIN_START:y1-RAIN_START, x0:x1] = values[:, start-y0:, :]
            release_file_cache(path)


def validate_outputs(config, rank, ranks):
    """Read back all final grid-days across ranks; write no audit artifacts."""
    assigned = list(range(len(config.tiles)))[rank::ranks]
    if not assigned:
        return
    days = config.days
    for month, selection in zip(config.months, config.month_slices):
        with netCDF4.Dataset(final_path(config, month)) as dataset:
            if not np.allclose(dataset['lat'][:], LAT[RAIN_START:], atol=2e-5, rtol=0):
                raise ValueError('Invalid final latitude')
            if not np.allclose(dataset['lon'][:], LON, atol=2e-5, rtol=0):
                raise ValueError('Invalid final longitude')
            rain = dataset['precipitation']
            if rain.dimensions != ('time', 'lat', 'lon') or rain.shape != (selection.stop-selection.start, len(LAT)-RAIN_START, 3600) or rain.units != 'mm/day':
                raise ValueError('Invalid final rainfall layout')
            t = dataset['time']
            actual = netCDF4.num2date(t[:], t.units, getattr(t, 'calendar', 'standard'))
            if [(d.year,d.month,d.day) for d in actual] != [(d.year,d.month,d.day) for d in days[selection]]:
                raise ValueError('Invalid final dates')
            if set(dataset.variables) != {'time', 'lat', 'lon', 'precipitation'}:
                raise ValueError('Unexpected final precipitation variables')
            variable = dataset.variables['precipitation']
            variable.set_var_chunk_cache(size=1024**2, nelems=1009, preemption=0.75)
            for index in assigned:
                y0, y1, x0, x1 = config.tiles[index]
                if y1 <= RAIN_START:
                    continue
                values = np.asarray(np.ma.filled(variable[:, max(y0,RAIN_START)-RAIN_START:y1-RAIN_START, x0:x1], np.nan))
                ensure_complete(values, f'Month {month}, block {index} final validation')

"""Optional pointwise GPCC/IMERG monthly correction."""
from pathlib import Path
import netCDF4
import numpy as np
from .storage import check_coordinates

def build_reference(config, raw, bounds):
    """Use valid GPCC, otherwise complete original IMERG monthly sums."""
    y0, y1, x0, x1 = bounds
    reference = np.full((len(raw), len(config.months)), np.nan)
    for j, (month, selection) in enumerate(zip(config.months, config.month_slices)):
        tag = month.replace('-', '')
        if config.gpcc_root:
            path = Path(config.gpcc_root) / f'gpcc_monthly_{tag}_0p1deg.nc'
            if path.is_file():
                with netCDF4.Dataset(path) as dataset:
                    check_coordinates(dataset, slice(y0, y1), slice(x0, x1))
                    variable = dataset.variables['precipitation']
                    if variable.dimensions != ('time', 'lat', 'lon') or variable.shape != (1, 1800, 3600):
                        raise ValueError(f'Invalid GPCC layout: {path}')
                    if getattr(variable, 'units', None) != 'mm/month':
                        raise ValueError(f'Invalid GPCC units: {path}')
                    t = dataset.variables['time']
                    dt = netCDF4.num2date(t[0], t.units, getattr(t, 'calendar', 'standard'))
                    if (dt.year, dt.month) != tuple(map(int, month.split('-'))):
                        raise ValueError(f'Invalid GPCC month: {path}')
                    values = np.asarray(np.ma.filled(variable[0, y0:y1, x0:x1], np.nan)).reshape(-1)
                    good = np.isfinite(values) & (values >= 0)
                    reference[good, j] = values[good]
        if not config.historical:
            daily = raw[:, selection, 0]
            complete = np.isfinite(daily).all(1) & (daily >= 0).all(1)
            use = ~np.isfinite(reference[:, j]) & complete
            reference[use, j] = daily[use].sum(1, dtype=np.float64)
    return reference

def apply_correction(values, reference, config):
    """Correct complete months; totals below the configured threshold stay unchanged."""
    if values.ndim == 3:
        for column, product in enumerate(config.products):
            if product:
                apply_correction(values[:, :, column], reference, config)
        return
    for j, selection in enumerate(config.month_slices):
        daily = values[:, selection]
        total = daily.sum(1, dtype=np.float64)
        target = reference[:, j]
        eligible = (np.isfinite(daily).all(1) & (daily >= 0).all(1) &
                    np.isfinite(target) & (target >= 0) &
                    (total >= config.monthly_small_total))
        factor = np.ones(len(values), np.float64)
        np.divide(target, total, out=factor, where=eligible & (total > 0))
        with np.errstate(over='ignore', invalid='ignore'):
            safe = np.isfinite(factor) & (factor >= 0) & (
                daily.max(1).astype(np.float64) * factor <= np.finfo(np.float32).max)
        factor[~safe] = 1
        values[:, selection] *= factor[:, None]

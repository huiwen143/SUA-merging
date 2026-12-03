"""Input paths, scientific settings, and spatial blocks."""
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
import calendar
import hashlib
import json
import math

PRODUCTS = ('imerg', 'cmorph', 'era5', 'cpc')
CTC_FILL = -127
CTC_NOT_APPLICABLE = -126


@dataclass
class Config:
    input_root: str
    output_root: str
    mask_file: str = ''
    gpcc_root: str = ''
    monthly_correction: bool = False
    monthly_correction_passes: int = 1
    mask_variable: str = 'land_mask'
    start_month: str = '2021-01'
    end_month: str = '2025-09'
    tile_lat: int = 100
    tile_lon: int = 100
    workers: int = 10
    compute_ranks: int = 4
    min_samples: int = 101
    max_missing_days: int = 100
    ctc_threshold: float = 0.5
    ctc_power: float = 1.5
    monthly_small_total: float = 5.0
    strict_monthly_complete: bool = True
    non_cpc_monthly_correction: bool = True
    min_correlation: float = 0.1
    reference_ratio_limit: float = 3.0
    reference_difference_limit_mm: float = 100.0
    reference_support_distance_limit: float = 0.4
    reference_support_distance_fraction: float = 0.5
    compression: int = 1

    @classmethod
    def read(cls, path):
        path = Path(path).expanduser().resolve()
        values = json.loads(path.read_text(encoding='utf-8'))
        for key in ('input_root', 'mask_file', 'output_root', 'gpcc_root'):
            if not values.get(key):
                continue
            value = Path(values[key]).expanduser()
            values[key] = str((path.parent / value).resolve())
        config = cls(**values)
        config.validate()
        return config

    def validate(self):
        integers = ('workers', 'compute_ranks', 'min_samples', 'tile_lat', 'tile_lon', 'max_missing_days', 'compression')
        if any(type(getattr(self, name)) is not int for name in integers):
            raise ValueError('Worker counts, block sizes, sample limits, and compression must be integers')
        if self.workers < 1 or self.compute_ranks < 1 or self.min_samples < 3 or self.max_missing_days < 0:
            raise ValueError('Require positive workers/ranks, min_samples >= 3, and max_missing_days >= 0')
        if not (1 <= self.tile_lat <= 1800 and 1 <= self.tile_lon <= 3600):
            raise ValueError('Invalid spatial block size')
        if not 0 <= self.compression <= 9:
            raise ValueError('Compression must be between 0 and 9')
        limits = (self.ctc_threshold, self.ctc_power, self.monthly_small_total,
                  self.min_correlation, self.reference_ratio_limit,
                  self.reference_difference_limit_mm, self.reference_support_distance_limit,
                  self.reference_support_distance_fraction)
        if not all(math.isfinite(value) for value in limits):
            raise ValueError('Scientific settings must be finite')
        if self.ctc_threshold < 0 or self.ctc_power <= 0 or self.monthly_small_total <= 0:
            raise ValueError('Invalid rain threshold, CTC exponent, or correction threshold')
        if not 0 <= self.min_correlation <= 1:
            raise ValueError('min_correlation must be between 0 and 1')
        if self.reference_ratio_limit <= 1 or self.reference_difference_limit_mm < 0:
            raise ValueError('Invalid monthly reference thresholds')
        if not (0 < self.reference_support_distance_limit < 2 and
                0 < self.reference_support_distance_fraction < 1):
            raise ValueError('Invalid auxiliary support thresholds')
        if type(self.strict_monthly_complete) is not bool or type(self.non_cpc_monthly_correction) is not bool:
            raise ValueError('Correction switches must be JSON booleans')
        if type(self.monthly_correction) is not bool or self.monthly_correction_passes not in (1, 2):
            raise ValueError('Use a boolean monthly_correction and passes 1 or 2')
        if not self.months:
            raise ValueError('The end month must not precede the start month')
        if int(self.start_month[:4]) < 1979 or int(self.start_month[:4]) < 1998 <= int(self.end_month[:4]):
            raise ValueError('Use dates from 1979 and split runs at 1998')
        if self.compute_ranks > len(self.tiles):
            raise ValueError('Each compute rank must receive at least one spatial block')
        output = Path(self.output_root).resolve()
        inputs = Path(self.input_root).resolve()

        if output == inputs or inputs in output.parents or output in inputs.parents:
            raise ValueError('Input and output directories must be separate')
        if self.gpcc_root:
            gpcc = Path(self.gpcc_root).resolve()
            if output == gpcc or output in gpcc.parents or gpcc in output.parents:
                raise ValueError('GPCC and output directories must be separate')

    @property
    def historical(self):
        return int(self.end_month[:4]) < 1998

    @property
    def products(self):
        return ('persiann', None, 'era5', 'cpc') if self.historical else PRODUCTS

    def required_input(self, product, month):
        return product is not None and not (product == 'persiann' and month < '1980-01')

    @property
    def months(self):
        first = date.fromisoformat(self.start_month + '-01')
        last = date.fromisoformat(self.end_month + '-01')
        result = []
        while first <= last:
            result.append(first.strftime('%Y-%m'))
            first = date(first.year + (first.month == 12), first.month % 12 + 1, 1)
        return result

    @property
    def days(self):
        result = []
        for month in self.months:
            year, number = map(int, month.split('-'))
            result.extend(date(year, number, day)
                          for day in range(1, calendar.monthrange(year, number)[1] + 1))
        return result

    @property
    def month_slices(self):
        start = 0
        result = []
        for month in self.months:
            year, number = map(int, month.split('-'))
            count = calendar.monthrange(year, number)[1]
            result.append(slice(start, start + count))
            start += count
        return result

    @property
    def tiles(self):
        return [(y, min(y + self.tile_lat, 1800), x, min(x + self.tile_lon, 3600))
                for y in range(0, 1800, self.tile_lat)
                for x in range(0, 3600, self.tile_lon)]

    def signature(self):
        values = asdict(self)
        values.pop('workers')
        return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def daily_path(config, product, month):
    tag = month.replace('-', '')
    return Path(config.input_root) / product / f'{product}_daily_{tag}_0p1deg.nc'

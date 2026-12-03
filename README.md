# SUPER precipitation fusion

Fuse prepared ERA5, CPC, IMERG, and CMORPH daily precipitation into global
0.1-degree NetCDF files. Each output file contains daily values for one month.
This repository starts from harmonized inputs; downloading, unit conversion,
and regridding are outside its scope.

## Files

| File | Purpose |
| --- | --- |
| `config.example.json` | Input paths, date range, workers, and scientific settings |
| `requirements.txt` | Python dependencies |
| `submit_fusion.sh` | Four-node Slurm compute, merge, and validation steps |
| `super_fusion/config.py` | Configuration, dates, filenames, and block bounds |
| `super_fusion/algorithms.py` | CTC-M, QC, TC, additive EIVD, correction, and fallbacks |
| `super_fusion/monthly_reference.py` | Complete daily sums and reference selection |
| `super_fusion/pipeline.py` | Slurm rank assignment and per-node worker pools |
| `super_fusion/storage.py` | Input validation, block writing, and monthly assembly |
| `super_fusion/__main__.py` | Command-line entry point |
| `super_fusion/__init__.py` | Python package marker; performs no computation |

The execution strategy follows the production run: compute spatial blocks across
four nodes, then assemble whole months in parallel. Uncompressed rainfall block
files are retained. No separate classification files, parameter files, NPY
diagnostics, performance logs, or memory monitors are included. Weights and
classification labels exist only in memory during computation.

## Prepared inputs

### Paths and filenames

Replace all `/path/to/...` values in the example configuration.

| Configuration key | Contents |
| --- | --- |
| `input_root` | Directory containing the four product subdirectories shown below |
| gpcc_root | Optional prepared 0.1-degree GPCC monthly directory |
| `output_root` | A new or empty directory for `blocks/` and `final/merged/` |
| monthly_correction | Boolean switch; passes selected by monthly_correction_passes |

Paths may be absolute or relative to the configuration file. Relative paths are
resolved against that file's directory, not the shell working directory.

```text
prepared_daily_inputs/
  era5/era5_daily_202101_0p1deg.nc
  cpc/cpc_daily_202101_0p1deg.nc
  imerg/imerg_daily_202101_0p1deg.nc
  cmorph/cmorph_daily_202101_0p1deg.nc
  ... one file per product per requested month
```

All four modern files must exist for every requested month, including products with no
coverage in part of the globe. Represent unavailable values as missing data in
those files. Official IMERG Monthly files are not required.

### Daily NetCDF format

| Variable | Dimensions | Required contents |
| --- | --- | --- |
| `precipitation` | `(time, lat, lon)` | Daily precipitation; `units="mm/day"`; float32 recommended |
| `lat` | `(lat,)` | 1800 centers, south to north, from -89.95 to 89.95 degrees |
| `lon` | `(lon,)` | 3600 centers, west to east, from -179.95 to 179.95 degrees |
| `time` | `(time,)` | Numeric CF dates for every day of the month, ordered, at midnight |

Use the standard, Gregorian, or proleptic Gregorian calendar. The pipeline expects
aligned daily accumulation periods; it does not shift timestamps or resample.
Files must cover complete calendar months, including leap days. Coordinate values
are checked with an absolute tolerance of 0.00002 degrees.

Valid precipitation is finite and nonnegative, including zero. Use NaN or a
properly declared `_FillValue`/`missing_value` for missing data. Negative sentinels
are treated as missing; infinities are also converted to missing.
Prepare all inputs with nearest-neighbor regridding onto the grid above before
running this package. No interpolation or unit conversion occurs here.

### Availability and monthly inputs

No static CPC mask is required. Legacy mask keys are accepted but unused.
CTC applies where CPC has at least min_samples valid days in the requested period.
Historical runs use ERA5, CPC, and PERSIANN. Use filenames
persiann/persiann_daily_YYYYMM_0p1deg.nc; omit PERSIANN for 1979.
Do not cross 1998 within one run.

Optional GPCC files belong under gpcc_root, named
gpcc_monthly_YYYYMM_0p1deg.nc, with precipitation(time=1, lat=1800, lon=3600),
units mm/month, and the same ascending coordinates as the daily inputs.
Prepare GPCC by bilinear interpolation before running this package.

## Fusion workflow

1. Read one block for the full sequence in slots satellite, CMORPH, ERA5, CPC.
   Before 1998 satellite is PERSIANN and CMORPH is unused.
2. Classify rain from ERA5, CPC, satellite. Failed classifications use CPC,
   satellite, ERA5. Zero all available products on classified dry days.
3. If enabled with two passes, correct the filtered inputs.
4. Fit modern candidates QC, TC, EIVD in order; historical candidates TC, IVD.
   Candidates require enough common samples and admissible errors and weights.
   A failed candidate proceeds to the next. Routing uses actual availability.
5. Merge fitted sources. EIVD needs all three same-day inputs; IVD needs both.
   Daily failures use ERA5, IMERG/PERSIANN, CPC, CMORPH. CMORPH is unused
   before 1998. No raw-IMERG restoration override is applied.
6. If enabled, correct final precipitation.
7. Reject missing/negative final values and restored rain on classified dry days.
   Exhausted fallbacks raise an error rather than inventing rainfall.
8. Retain rainfall blocks, assemble monthly files across ranks, and read back.

Monthly reference is valid 0.1-degree GPCC, otherwise complete original IMERG
daily monthly sums in modern runs. PERSIANN is never a monthly reference.
Missing references leave the month unchanged. Zero reference is valid.
Totals below monthly_small_total (5 mm), incomplete product-months, and unsafe
ratios stay unchanged. No ratio/difference anomaly screen or other reference is
used. References are derived before filtering or correction.

monthly_correction is a JSON boolean switch. monthly_correction_passes selects
1 (after fusion) or 2 (filtered inputs and after fusion). Example values are
editable settings, not advice to enable or disable correction.
Legacy reference-screening and non-CPC correction keys are accepted but unused.

TC uses native-unit errors. Additive EIVD/IVD use lag scales and mean offsets.
IVD uses adjacent calendar days, without compressing gaps. Guards cover sample
counts, correlations, error variances, and nonnegative normalized weights.
No new outlier clipping or independent scientific validation is introduced.

## Environment and execution

Use Linux, Slurm, shared storage, and Python 3.9-3.12 on every node. The repository,
configuration, environment, inputs, and outputs must be visible at the same paths
on all nodes. The dependency ranges target a NumPy 1.x environment;
they are not an exact lockfile of the original server environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp config.example.json config.json
# Edit config.json to set the three paths and requested months.
# Activate the same shared environment on all nodes through this Python path.
export PYTHON="$(command -v python)"
sbatch submit_fusion.sh config.json
```

Submit from the repository root. Add the cluster's partition/account options to
`sbatch` if required. The start and end months are inclusive. The default period
2021-01 through 2025-09 contains 57 months and 1734 days. No installation of the
original production package is required.

The script runs `prepare`, `compute`, `merge`, and `validate` sequentially via
`srun`. A failed step stops the job. The application writes no progress report;
Slurm retains its ordinary `slurm-JOBID.out` stream for errors. Existing nonempty
output directories are refused. This minimal release has no checkpoint/resume mode. If interrupted,
the output files may be incomplete: discard that output directory and rerun
with a new or empty directory. Do not use partially written files as final data.

## Resources

The default allocation matches the production global run:

| Setting | Allocation |
| --- | --- |
| Nodes | 4 |
| Compute ranks | 4; one per node |
| CPUs per compute rank | 12; 48 CPUs reserved in total |
| Compute workers | 10 per node; 40 in total |
| Memory | 64 GiB per node; 256 GiB reserved in total |
| Merge/validation ranks | 40; ten single-core ranks per node |
| Spatial blocks | 100 x 100; 648 blocks globally |

`workers` is the number of worker processes per compute rank, not the cluster
total. `compute_ranks` must equal the compute step's task count (4 by default).
Each compute rank needs at least `workers + 1` allocated CPUs; its parent uses a
separate CPU. Numerical-library threads are limited to one per process. Worker
CPU affinity, contiguous block writing, parallel month assembly, and output-page
cache eviction follow the production strategy. Cache hints affect this job's
output files only; system caches and shared inputs are not modified.

RAM scales with block area, sequence length, and concurrent workers. Budget
roughly 2-4 GiB per worker plus parent overhead and filesystem cache. The 64 GiB
per-node request includes headroom and is not a measured peak for this release.
Reduce workers or block size if necessary. A GPU is not required.

The four-product float32 input array alone uses about 265 MiB per 100 x 100 block
for 1734 days. Original values and temporary float64 statistics need extra memory.
NetCDF input chunking and shared-storage throughput can dominate runtime.
Merge ranks open all 648 block files: allow at least 1024 open files per process.
This cleaned release has not been benchmarked; production timings are not a
verified runtime estimate for it.

For 1734 days, rainfall blocks occupy about 41.9 GiB and uncompressed final
rainfall occupies another 41.9 GiB. Reserve at least 100 GiB of free output space;
compression reduces the final files' actual size. Blocks contain only merged
rainfall, unlike the production blocks that also stored diagnostic arrays.
Prepared inputs need separate storage (about 167.4 GiB for four uncompressed
float32 products, excluding metadata). Compression level 1 is lossless; higher
levels generally trade write speed for smaller files.

To change node counts, edit the allocation and every corresponding `srun` step
in `submit_fusion.sh`, and update `compute_ranks` in the configuration. To change
workers per node, update `workers`, the compute CPUs, and the merge/validation
task counts consistently. Do not change these settings between steps of a job.

## Outputs

```text
fusion_results/
  blocks/
    rank_0/block_000.nc
    rank_0/block_004.nc
    rank_1/block_001.nc
    ...
  final/merged/
    SUA_202101.nc
    SUA_202102.nc
    ...
```

Each final file contains only `lat`, `lon`, `time`, and
`precipitation(time, lat, lon)`. Precipitation is float32 in mm/day with lossless
compression. The `time` dimension contains the days of that file's month, not
monthly means or monthly totals. Final precipitation covers 60 S to 90 N
(1500 latitude centers); inputs and blocks remain global. No global attributes
are written. No time bounds, monthly-total
variable, or valid-day-count variable is written.

Each block file stores `merged(time, lat, lon)` for its full sequence, plus
`tile_index`, `bounds=[y0,y1,x0,x1]` (zero-based, end-exclusive), and a configuration
signature. Coordinates follow `lat=-89.95+0.1*row`, `lon=-179.95+0.1*column`; dates
follow the inclusive configuration period. These files are retained for assembly
and do not replace the final monthly products. They contain no weights or labels.

## Release scope

This standalone copy preserves the fusion equations and fallback order while
removing production monitoring and saved diagnostics. The multi-node block/merge
strategy is retained, while the block payload is reduced to rainfall only. The
production code is not modified. The publication copy has not been executed or
tested; numerical equivalence and performance have not been verified by a run.


## Daily-to-3-hourly conversion

The standalone daily_to_3hourly.py script disaggregates one daily fusion month
into eight 3-hour totals per UTC day. It is independent of the daily fusion
pipeline and reads daily files without modifying them.

Pass --month YYYY-MM, --daily /path/to/SUA_YYYYMM.nc,
--output /path/to/output/SUA_3hourly_YYYYMM.nc,
--imerg-root /path/to/imerg_half_hourly, and
--era5-root /path/to/era5_hourly. The output directory must already exist.
Reference roots contain year subdirectories: IMERG V07B half-hourly
3B-HHR...HDF5.nc4 (or .HDF5.SUB.nc4) files and ERA5 hourly
reanalysis-era5-single-levels_total_precipitation_YYYY_MM.nc files.
ERA5 needs the following month's first 00 UTC hour for the final day.
An optional --era5-1979-root selects a separate archive with a 1979 subdirectory.

Temporal fractions use IMERG, then ERA5, then uniform allocation; before 1998
only ERA5 and uniform allocation are used. Output covers 60 S to 90 N.
The default is float32 amounts in mm per 3 hours. Optional --packing uint16
or uint32 uses 0.01 mm ticks and conserves daily totals rounded to that step.
Existing output files are refused. This publication copy has not been run.

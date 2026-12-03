"""Slurm ranks compute blocks; separate ranks assemble distinct global months."""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict
import multiprocessing as mp
import os
import numpy as np
from . import algorithms as alg
from .config import Config
from .monthly_reference import build_reference, apply_correction
from .storage import (inspect_inputs, load_tile, prepare_outputs, write_block,
                      merge_months, validate_outputs)

_CONFIG = None


def initialize_worker(values, cpus):
    global _CONFIG
    _CONFIG = Config(**values)
    if cpus:
        worker = mp.current_process()._identity[-1] - 1
        os.sched_setaffinity(0, {cpus[worker % len(cpus)]})


def calculate(index):
    """Read the entire period once for a block and write its rainfall file."""
    config = _CONFIG
    inputs, coverage = load_tile(config, config.tiles[index])
    reference = build_reference(config, inputs, config.tiles[index]) if config.monthly_correction else None
    labels, _, _ = alg.ctc(inputs, coverage, config)
    filtered = inputs.copy()
    filtered[(labels == -1)[:, :, None] & np.isfinite(filtered)] = 0
    if config.monthly_correction and config.monthly_correction_passes == 2:
        apply_correction(filtered, reference, config)
    parameters = alg.fit(filtered, config)
    merged, flags, source_mask, reason = alg.merge(filtered, parameters, config)
    merged[labels == -1] = 0
    if config.monthly_correction:
        apply_correction(merged, reference, config)
    alg.ensure_complete(merged, 'Final daily fusion')
    if np.any(merged[labels == -1] != 0):
        raise ValueError('Monthly correction restored classified dry rainfall')
    del inputs, filtered, parameters, reference
    write_block(config, index, merged)
    return index


def compute_blocks(config, rank, ranks):
    """Use the production rank-strided block assignment and per-node workers."""
    if ranks != config.compute_ranks:
        raise ValueError('Compute task count must match compute_ranks in the configuration')
    affinity = sorted(os.sched_getaffinity(0))
    if len(affinity) < config.workers + 1:
        raise ValueError('Allocate at least workers + 1 CPUs to each compute rank')
    cpus = affinity[:config.workers]
    os.sched_setaffinity(0, {affinity[-1]})
    selected = list(range(len(config.tiles)))[rank::ranks]
    blocks = iter(selected)
    pool = ProcessPoolExecutor(max_workers=config.workers, mp_context=mp.get_context('spawn'),
                               initializer=initialize_worker, initargs=(asdict(config), cpus))
    futures = {}
    try:
        for _ in range(min(config.workers, len(selected))):
            index = next(blocks)
            futures[pool.submit(calculate, index)] = index
        while futures:
            ready, _ = wait(futures, return_when=FIRST_COMPLETED)
            while ready:
                future = ready.pop()
                index = futures.pop(future)
                returned = future.result()
                if returned != index:
                    raise ValueError('Unexpected block index')
                del future
                next_index = next(blocks, None)
                if next_index is not None:
                    futures[pool.submit(calculate, next_index)] = next_index
    finally:
        for future in futures:
            future.cancel()
        pool.shutdown(wait=True, cancel_futures=True)


def run_phase(config, phase):
    """Run a Slurm step without progress files or background monitors."""
    config.validate()
    if not hasattr(os, 'sched_getaffinity'):
        raise RuntimeError('This entry point requires a Linux Slurm cluster')
    if 'SLURM_PROCID' not in os.environ or 'SLURM_NTASKS' not in os.environ:
        raise RuntimeError('Launch phases with srun through submit_fusion.sh')
    rank, ranks = int(os.environ['SLURM_PROCID']), int(os.environ['SLURM_NTASKS'])
    if phase == 'prepare':
        if ranks != 1:
            raise ValueError('The prepare phase requires exactly one task')
        inspect_inputs(config)
        prepare_outputs(config)
    elif phase == 'compute':
        compute_blocks(config, rank, ranks)
    elif phase == 'merge':
        merge_months(config, rank, ranks)
    else:
        validate_outputs(config, rank, ranks)

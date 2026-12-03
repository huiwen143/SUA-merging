"""Command-line entry point."""
import argparse
import os

# Each worker uses one numerical-library thread.
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

from .config import Config


def main():
    parser = argparse.ArgumentParser(description='Fuse prepared daily precipitation inputs')
    parser.add_argument('--config', required=True, help='Path to the JSON configuration')
    parser.add_argument('phase', choices=('prepare', 'compute', 'merge', 'validate'))
    args = parser.parse_args()
    config = Config.read(args.config)
    from .pipeline import run_phase
    run_phase(config, args.phase)


if __name__ == '__main__':
    main()

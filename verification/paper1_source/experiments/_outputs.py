"""Experiment entry points and publication of generated results."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from threadpoolctl import threadpool_limits

PROJECT = Path(__file__).resolve().parents[1]
CATEGORIES = {
    '.csv': 'csv', '.json': 'csv', '.npz': 'csv',
    '.pdf': 'figures', '.png': 'figures', '.tex': 'tables',
}


def default_output(profile):
    return PROJECT / ('results' if profile == 'full' else 'quick_results')


def publish(staging, output, experiment):
    for source in sorted(staging.rglob('*')):
        if not source.is_file():
            continue
        category = CATEGORIES[source.suffix]
        destination = output / category / experiment / source.relative_to(staging)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.suffix == '.json':
            data = json.loads(source.read_text(encoding='utf-8'))
            if 'out' in data:
                data['out'] = (Path(category) / experiment / Path(data['out']).relative_to(staging)).as_posix()
            destination.write_text(json.dumps(data, indent=2)+'\n', encoding='utf-8')
        else:
            shutil.copyfile(source, destination)


def child(module, *arguments):
    environment = os.environ.copy()
    for option in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        environment[option] = '1'
    subprocess.run([sys.executable, '-m', module, *map(str, arguments)],
                   check=True, cwd=PROJECT, env=environment)


def execute(name, generate, profile, output):
    with TemporaryDirectory(prefix=f'{name}_') as directory, threadpool_limits(1):
        staging = Path(directory)
        generate(staging, profile)
        publish(staging, output, name)


def main(name, generate, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--profile', choices=('quick', 'full'), default='full')
    parser.add_argument('--output', type=Path, help='Results root')
    args = parser.parse_args()
    execute(name, generate, args.profile, args.output or default_output(args.profile))

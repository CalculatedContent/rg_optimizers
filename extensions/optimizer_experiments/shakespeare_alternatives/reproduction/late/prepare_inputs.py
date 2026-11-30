"""Extract the compact late-run inputs from the pinned SGDM analysis CSVs."""
from pathlib import Path
import argparse
import hashlib

import pandas as pd

HERE = Path(__file__).resolve().parent
HASHES = {
    'per_matrix.csv': '7d479cf83684becd10499a638cb9252e0fca6fe7ada1a1c0274ac996ade09a99',
    'per_seed.csv': '56bbe438c5046e31cd16a6b6c0f790b3ab4bf841f840ba1a0627ba1c5ab80557',
}
FIELDS = {
    'per_matrix.csv': {'matrix':'matrix', 'fit_alpha':'alpha', 'fit_D':'D',
                       'fit_num_pl_spikes':'k','fit_num_evals':'N'},
    'per_seed.csv': {'test_ce_nats_per_character':'test_ce','test_accuracy_percent':'test_accuracy',
                     'training_sampled_ce_nats_per_character':'sampled_train_ce',
                     'test_evaluated_targets':'test_targets','training_sampled_evaluated_targets':'train_targets'},
}
OUT = {'per_matrix.csv':'layer_fits.csv.gz','per_seed.csv':'evaluations.csv.gz'}

def main(source, dest):
    dest.mkdir(parents=True, exist_ok=True)
    for basename, expected in HASHES.items():
        path = source / basename
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, basename
        columns = FIELDS[basename]
        df = pd.read_csv(path, usecols=['seed','step',*columns])
        df = df.loc[df.step.between(20000,100000)].rename(columns=columns)
        df = df[['seed','step',*columns.values()]].sort_values(['seed','step'] + (['matrix'] if 'matrix' in df else []))
        df.to_csv(dest/OUT[basename], index=False, float_format='%.12g',
                  compression={'method':'gzip','mtime':0})

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path,help='analysis/ directory from the original SGDM run')
    parser.add_argument('--dest',type=Path,default=HERE/'data')
    args=parser.parse_args(); main(args.source,args.dest)

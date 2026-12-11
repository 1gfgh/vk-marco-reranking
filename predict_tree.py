import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd


def main():
    model_path, directory = map(Path, sys.argv[1:])
    model = lgb.Booster(model_file=str(model_path))
    features = model.feature_name()
    frame = pd.DataFrame.from_records(np.load(directory / 'features.npy', allow_pickle=False))
    if set(features) != set(frame.columns):
        raise ValueError('Tree and input feature names differ')
    if not np.isfinite(frame[features].to_numpy(dtype=float)).all():
        raise ValueError('Non-finite model feature')
    scores = model.predict(frame[features], num_threads=1)
    np.save(directory / 'scores.npy', scores, allow_pickle=False)


if __name__ == '__main__':
    main()

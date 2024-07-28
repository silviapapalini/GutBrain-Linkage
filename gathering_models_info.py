from pathlib import Path
import pandas as pd
import numpy as np
import utils
from scipy import stats
from tqdm import tqdm
import os
import re
import sys

data_folder = Path("/project/3033006.01/Silvia/HBS_output_folder")
folder = Path("/project/3033006.01/Silvia/hypertune_11052025/")

def pearsonr(y_true, y_pred):
    mask = ~y_true.isna()
    rv = stats.pearsonr(y_true[mask], y_pred[mask])
    return rv.statistic

def calc_pearsonr(output_folder):
    if not (output_folder / "pred.csv").exists():
        return pd.Series([np.nan, np.nan], index=pd.Series(['train', 'test'], name='set'), name='pearsonr')
    prediction = pd.read_csv(output_folder / "pred.csv", index_col=['ID','set'])
    nIDPs = pd.read_csv(data_folder / "nIDPs.csv", index_col="ID")
    nIDPs = nIDPs[prediction.columns]
    prediction = pd.merge(prediction, nIDPs, left_index=True, right_index=True, how='left', suffixes=('-pred', '-true'))
    prediction.columns = prediction.columns.str.rsplit('-', n=1, expand=True).rename(['variable', 'which'])
    x = prediction.stack(level='variable', future_stack=True)
    r = x.groupby(['set', 'variable']).apply(lambda x: pearsonr(x['true'], x['pred'])).groupby('set').agg(lambda x: x[x>0.1].sum())
    return r.rename('pearsonr')

def calc_mixture(output_folder):
    if not (output_folder / "modality_weights.csv").exists():
        return pd.Series(np.nan, index=['mixture'])
    modality_weights = pd.read_csv(output_folder / "modality_weights.csv", index_col=0)
    #N = modality_weights.shape[1] - 1 only activate this if you want to use line 34
    threshold = 0.15
    mixture = (
            #(modality_weights.iloc[:,0:-1] > threshold/N).any(axis=1) & use this only if you want devide the mixture among the networks
            (modality_weights.iloc[:,0:-1].sum(axis=1) > threshold) &
            (modality_weights.iloc[:,-1] > threshold)
        ).sum()
    return pd.Series(float(mixture), index=['mixture'])
    
def extract_metrics_from_log(log_file_path):
    with open(log_file_path, 'r') as f:
        last_line = None
        for line in f:
            if line.startswith("Best model:"):
                last_line = line
                break   
    if last_line is None:
        return {
            'loss_train': np.nan,
            'loss_test': np.nan,
            'test_corr': np.nan,
            'test_recon_IPD': np.nan,
            'test_sparse_IPD': np.nan,
            'test_recon_nIPD': np.nan,
            'test_sparse_nIPD': np.nan,
        }
    match = re.search(
            r"train loss: ([\d\.e-]+), test loss: ([\d\.e-]+), test Corr: ([\d\.e-]+), test losses \[([^\]]+)\]",
            last_line)
    assert match
    test_losses = [float(val.strip()) for val in match.group(4).split(',')]
    return {
        'loss_train': float(match.group(1)),
        'loss_test': float(match.group(2)),
        'test_corr': float(match.group(3)),
        'test_recon_IPD': test_losses[0],
        'test_sparse_IPD': test_losses[1],
        'test_recon_nIPD': test_losses[2],
        'test_sparse_nIPD': test_losses[3],
    }
    
def calc_info_models(output_folder):
    return pd.Series(extract_metrics_from_log(output_folder/"log"))

output_folders = [x for x in folder.iterdir() if x.is_dir()]
r = pd.concat((
        pd.concat((calc_mixture(folder),calc_pearsonr(folder),calc_info_models(folder)))
        for folder in tqdm(output_folders)
    ), axis=0, keys=[x.stem for x in output_folders], names=['model'])
r = r.unstack(level=1).sort_values("test", ascending=False)
r.to_csv('gathering_info_models.csv')

print(r.iloc[:10])

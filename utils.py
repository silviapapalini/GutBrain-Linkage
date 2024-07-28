import pandas as pd
from pathlib import Path
import numpy as np
import sys
import traceback
from functools import reduce
MISSING = np.nan

def check_qc(filename): # checks if the data has artifacts and it is usable
  QC = pd.read_csv(filename, sep=";")
  return QC["QCusable"].all()

def replace_exception(func, default=None, verbose=None):
  def no_exception(*args, **kwargs):
     try:
        return func(*args, **kwargs)
     except AssertionError as e:
        if verbose:
            if e.args:
                msg = str(e)
            else:
                tb = e.__traceback__
                tb_info = traceback.extract_tb(tb)
                filename, line, _, text = tb_info[-1]
                msg = f"assertion error on {filename}:{line}: {text}"

            print(f"Exception while processing {args}: {msg}", file=sys.stderr)
        return default
     except Exception as e:
        if verbose:
            print(f"Exception while processing {args}: {e}", file=sys.stderr)
        return default
  return no_exception

class NestedException(Exception):
    def __init__(self, message, nested_exception=None):
        super().__init__(message)
        self.nested_exception = nested_exception

    def __str__(self):
        msg = super().__str__()
        if self.nested_exception:
            msg += f" caused by {str(self.nested_exception)}"
        return msg

def first(elems):
   return next((x for x in elems), None)

def check_subject_assessment_2(folder): # change the name of the files in case you need the data from another assessment 
  T1_dir = folder / "mri_t1_1"
  assert T1_dir.exists()
  assert check_qc(T1_dir / "T1_QC.csv")
  assert (T1_dir / "T1_biascorr_defaced_brain.nii.gz").exists() # this is the high resolution anatomical image
  rs_dir = folder / "mri_resting_state_1" # you can change this if you are interested in another or more assessments
  assert rs_dir.exists()
  assert check_qc(rs_dir / "rfMRI_QC.csv")
  assert (rs_dir / "filtered_func_data_clean_MNI.nii.gz").exists() # these are the preprocessed fMRI data from OSF (HBS) that are not smoothed
  assert (rs_dir / "filtered_func_data_clean_MNI_4mm.nii.gz").exists() # these are the preprocessed fMRI data from OSF (HBS) that are not smoothed
  assert (folder / "bio_gut_microbiome_relative_abundance_1" / "bio_gut_microbiome_relative_abundance_1.csv").exists()
  assert (folder / "lab_task_food-auction_processed_1" / "lab-1_tsk_fat-2_processed.csv").exists()
  return True

# this function finds the subject subfolders to match the requested criteria (which have been specified in the function above, e.g. sassesment number 2 etc.)
def find_viable_subjects(data_folder, criteria): # criteria are the one above
    criteria_no_except = replace_exception(criteria)
    return list(map(lambda x: x.name, filter(lambda x: x.is_dir() and criteria_no_except(x), data_folder.iterdir())))

def load_from_subject_file(filename, colname='ID'):
    return list(pd.read_csv(filename)[colname])

def load_tabular_data(tabular_file, colnames=None, subjects=None, pivot_names=None, aggfunc=None, check_flag=False):
    df = pd.read_csv(tabular_file, index_col=['ID'])

    if isinstance(pivot_names, str):
        pivot_names = [pivot_names]

    # remove any potentially bad data, the flag is no zero
    if check_flag and ('flag' in df):
       df = df[df['flag'] == 0]

    if colnames is not None: # if there are colums that we need it takes those , if we need to rename them it renames them ...
        if isinstance(colnames, dict):
           mapping = colnames
           colnames = mapping.keys()
        else:
           mapping = {}

        if pivot_names:
            df = df[list(colnames) + pivot_names]
        else:
            df = df[colnames]

        df.rename(columns=mapping, inplace=True)
        colnames = mapping.values() if mapping else colnames

    if pivot_names is not None:
        assert aggfunc, "aggfunc needs to be specified when pivotting"
        df = pd.pivot_table(df, index='ID', columns=pivot_names, values=colnames, aggfunc=aggfunc)
        df.columns = ['_'.join(map(str,col)).rstrip('_') for col in df.columns.values]

    if aggfunc is not None:
        df = df.groupby(df.index).agg(aggfunc)

    # limit and extend to all requested subjects (selects onlly the subjects we want if we extend it
    if subjects is not None:
        df = df.reindex(index=subjects)

    return df

def combine_tabular(tabular_data, subjects=None):
    df = reduce(lambda left, right: pd.merge(left,right,left_index=True, right_index=True, how='outer'), tabular_data)

    if subjects is not None:
        df = df.reindex(index=subjects)

    return df

def mutate(df, _drop=None, inplace=False, **kwargs): # mutate nIDPs as defined in in 3_ (like dyplr in r-studio...
    result = df if inplace else df.copy()
    for (col, func_val) in kwargs.items():
        if callable(func_val):
            if col in df:
                value = func_val(df[col])
            else:
                value = func_val(df)
        else:
            value = func_val

        result[col] = value

    if _drop is not None:
        result.drop(columns=_drop, inplace=True)

    return result

def mask_outliers(x, alpha=1.5):
    Q1, Q3 = x.quantile([0.25, 0.75])
    lb = Q1 - alpha * (Q3 - Q1)
    ub = Q3 + alpha * (Q3 - Q1)
    return x.mask((x < lb) | (x > ub))

def rmse_score(y_true, y_pred, *, multioutput=False):
    scores = np.sqrt(np.nanmean((y_true - y_pred)**2, axis=0))
    if multioutput:
        return scores
    else:
        return np.mean(scores)

def r2_score(y_true, y_pred, *, multioutput=False):
    if y_true.ndim == 1:
        y_true = np.reshape(y_true, (-1,1))

    if y_pred.ndim == 1:
        y_pred = np.reshape(y_pred, (-1,1))

    numerator = np.nansum((y_true - y_pred) ** 2, axis=0, dtype=np.float64)
    denominator = np.nansum((y_true - np.nanmean(y_true)) ** 2, axis=0, dtype=np.float64)

    nonzero_numerator = numerator != 0
    nonzero_denominator = denominator != 0
    valid_score = nonzero_denominator & nonzero_numerator
    scores = np.ones(y_true.shape[1])
    scores[valid_score] = 1 - (numerator[valid_score] / denominator[valid_score])

    if multioutput:
        return scores
    else:
        return np.mean(scores)

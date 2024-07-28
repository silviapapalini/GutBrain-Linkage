import nibabel as nib
import numpy as np
import fsl
import pandas as pd
from pathlib import Path
from nilearn import image
from nilearn.maskers import NiftiMasker
from fsl.wrappers import flirt, fast, melodic, LOAD, fslmaths, fsl_glm
import tempfile
from functools import cache, reduce, partial
from utils import find_viable_subjects, check_subject_assessment_2, NestedException
from concurrent.futures import ProcessPoolExecutor as Pool

MNI152_REF = "/opt/fsl/6.0.6/data/standard/MNI152_T1_2mm_brain.nii.gz"

def fsl_resample(img, reference=MNI152_REF, out=LOAD):
  return flirt(img, reference, out=out, applyxfm=True)

# two standardizations necessary for Instantaneus connectivity (see ref. paper)
def standardize(X, axis=None):
  "Standardize an image across a given axis"
  mu = np.mean(X, axis=axis, keepdims=True)
  std = np.std(X, axis=axis, keepdims=True)
  X_demean = X - mu
  return np.divide(X_demean, std, out=np.zeros_like(X_demean), where=std!=0)

def instantaneous_connectivity(func, gray_matter_binary): # it calculates the instanteneus connectivity usging the gray matter mask
  nifti_masker = NiftiMasker(mask_img=gray_matter_binary, target_affine=func.affine, target_shape=func.shape[0:-1])
  masked_func = nifti_masker.fit_transform(func)
  mean_ts = standardize(masked_func.mean(axis=1, keepdims=True))
  masked_func_std = standardize(masked_func, axis=0)
  X = (masked_func_std * mean_ts)
  return nifti_masker.inverse_transform(X)

@cache
def load_mask(filename):
  return nib.load(filename=filename)

def run_icp(folder, output_folder, func_mni_4mm, graymatter_mask_file, skip_if_exists=True):
  output = (output_folder / "IC.nii.gz")
  if not skip_if_exists or not output.exists():
    func = nib.load(func_mni_4mm)
    graymatter_mask = load_mask(graymatter_mask_file)
    X = instantaneous_connectivity(func, graymatter_mask)
    nib.save(X, filename=output)
  return output

def mean_image(img, axis=None):
  klass = img.__class__
  affine = img.affine
  header = img.header
  mu = np.mean(img.get_fdata(), axis=axis)
  return klass(mu, affine, header)

def binarize_image(img, threshold):
  klass = img.__class__
  affine = img.affine
  header = img.header
  X = (img.get_fdata() >= threshold)
  return klass(X, affine, header)

def group_mask(subjects_masks, threshold=None):
  concat = nib.funcs.concat_images(subjects_masks)
  mu = mean_image(concat, axis=-1)
  if threshold is None:
    return mu
  else:
    return binarize_image(mu, threshold)

def segment_subject(folder, output_folder, threshold=0.2, skip_if_exists=True): # performs the segmentation first in the individual space. COregistreation to the MNI only after this step
  output = output_folder / "T1_MNI_seg_1.nii.gz"
  if not skip_if_exists or not output.exists():
    T1 = folder / "mri_t1_1" / "T1_biascorr_defaced_brain.nii.gz"
    fast(T1, out=output_folder / "T1", n_classes=3, segments=False, nopve=False)
    T1_MNI = output_folder / "T1_MNI.nii.gz"
    flirt(src=T1, ref=MNI152_REF, out=T1_MNI, omat=output_folder / "T1_MNI_omat.txt")
    flirt(src=output_folder / "T1_pve_1.nii.gz", ref=T1_MNI,
          init=output_folder / "T1_MNI_omat.txt", out=output_folder / "T1_MNI_pve_1.nii.gz",
          applyxfm=True)
    fslmaths(output_folder / "T1_MNI_pve_1.nii.gz").thr(threshold).bin().run(output=output)
  return output

def dual_regression(IC, input, out, variance_normalize=True, **kwargs):
  with tempfile.NamedTemporaryFile() as tf:
    # DR stage 1: regress spatial maps onto functional timeseries
    fsl_glm(input=input, design=IC, out=tf.name, demean=True, **kwargs)
    # DR stage 2: regress stage 1 timeseries onto functional timeseries
    fsl_glm(input=input, design=tf.name, out=out, demean=True, des_norm=variance_normalize, **kwargs)

def run_dr(folder, output_folder, func, graymatter_mask_file=None, IC=None, **kwargs):
  out = output_folder / "dr-IC_25.nii.gz"
  dual_regression(input=func, IC=IC, mask=graymatter_mask_file, out=out, **kwargs)
  return out

def parallel_reduce(pool, red_fn, xf_fn, *args, timeout=None, **kwargs):
    fn = partial(xf_fn, **kwargs) if kwargs else xf_fn
    v = pool.map(fn, *args, timeout=timeout)
    return reduce(red_fn, v)

def parallel_map(pool, func, *args, timeout=None, **kwargs):
    func = partial(func, **kwargs) if kwargs else func
    return pool.map(func, *args, timeout=timeout)

def run_subject(args, fn=None, **kwargs):
    if isinstance(args, tuple):
        subj, *args = args
    else:
        subj, args = args, tuple()

    try:
        subject_folder = data_folder / subj
        subj_out_folder = output_folder / subj[0:9]
        return fn(subject_folder, subj_out_folder, *args, **kwargs)
    except Exception as e:
        raise NestedException(f"error processing {subj}: ", e)

data_folder = Path("/project/3033006.01/HBS_data_release_19122024/pulled-data")
output_folder = Path("/project/3033006.01/Silvia/HBS_output_folder")

# finds all the subject subfolders that match the requested criteria (change assessment if needed)
subjects = find_viable_subjects(data_folder, criteria=check_subject_assessment_2)

# create a csv containing all subjects and input/preprocessed folders
subject_df = pd.DataFrame.from_dict({
    'ID': subjects,
    'input_folder' : map(lambda subj: data_folder / subj, subjects),
    'preprocess_folder' : map(lambda subj: output_folder / subj[0:9], subjects)
})
subject_df.to_csv(output_folder / "subjects.csv", index=False)

# then, it sets the workflow using the above described functions

def worker_init(data_folder_val, output_folder_val):
    global data_folder
    data_folder = data_folder_val
    global output_folder
    output_folder = output_folder_val

with Pool(max_workers=8, initializer=worker_init, initargs=(data_folder, output_folder)) as pool:
    print("#1 segmentation")
    subjects_masks = parallel_map(pool, run_subject, subjects, fn=segment_subject, skip_if_exists=True)

    print("#2) Smooth rs-fMRI images 4mm")
    subject_funcs = [(data_folder / x / "mri_resting_state_1" / "filtered_func_data_clean_MNI_4mm.nii.gz") for x in subjects]

    print("#3) creation of the gray matter mask at the group level")
    graymatter_mask_file = output_folder / "group_graymatter_mask.nii.gz"
    graymatter_mask = group_mask(subjects_masks, threshold=0.4)
    nib.save(graymatter_mask, filename=graymatter_mask_file)

    print("#4) Calculation of Instantaneus connectivities using 4mm smoothed rs fMRI images")
    subject_ics = parallel_map(pool, run_subject, zip(subjects, subject_funcs), fn=run_icp, graymatter_mask_file=graymatter_mask_file, skip_if_exists=True)

    IC = output_folder / "groupICA_25" / "melodic_IC.nii.gz"
    melodic_inputs = ",".join(map(str, subject_ics))
    
    print("#5) runs Melodic to find ICA components") # (change dim in case you aim to a different number of components)
    if not IC.exists():
      melodic(input=melodic_inputs, Oall=True, nobet=True, report=True,
        migp_factor=4, # more memory but faster
        mask=graymatter_mask_file, tr=1.0, approach='concat', dim=25, outdir=output_folder / "groupICA_25")
    else:
      print("skipping melodic")

    print("#6) it applys a dual regression to all the components found with Melodic")
    parallel_map(pool, run_subject, zip(subjects, subject_funcs), fn=run_dr, graymatter_mask_file=graymatter_mask_file, IC=IC)

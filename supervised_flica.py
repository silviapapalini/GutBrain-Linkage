#set things (split sample and folders,(n)IDPs, and functions) for SupBigFLICA
# go to the correct folder and in the terminal type python call_and_run_SuperBigFLICA
import nibabel as nib
import numpy as np
import pandas as pd
from pathlib import Path
from nilearn.maskers import NiftiMasker
import torch
from regfilt_unconfounding import regfilt
import utils
import pickle
import argparse
import sys

LAMBDAS = [0.78, 0.3, 0.6, 0.2]
LEARNING_RATE = 0.05
NUM_COMPONENTS = 70
MAX_ITERS = 300

def generate_split_train_test(size, train_percentage=0.8): # split the whole sample in training and test (the same subjects are selected for IDPs and nIDPs, consistently)
  train_size = int(train_percentage * size)
  ids = np.random.RandomState(seed=42).permutation(np.arange(size)) # if you use: np.random.permutation(np.arange(size)), then you always tell to the algoritm to take a random pool of individuals for the training and test set, so, in the end, this will result in different results everythime.
  # seed=42, 42 is a random number to make the selection of the sample for the training/test stable
  train_ids = ids[:train_size]
  test_ids = ids[train_size:]
  def split_train_test(X):
    if isinstance(X, list) or isinstance(X, tuple):
        return zip(*map(split_train_test, X))
    else:
        return X[train_ids], X[test_ids]
  return split_train_test

def as_torch(x):
   return list(map(lambda x: torch.tensor(x.astype(np.float32)),x))

if torch.cuda.is_available():
    device = 'cuda:0'
else:
    device = 'cpu'

def main(args):
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("out_folder", help="folder where to store model", type=Path)
    parser.add_argument("--learning_rate", help="learning rate", type=float, default=LEARNING_RATE) # Usually between 0.001 and 0.05
    parser.add_argument("--lambdas", help="lambdas", type=float, nargs=4, default=LAMBDAS)
    parser.add_argument("--max_iter", help="max number of epochs", type=int, default=MAX_ITERS)# Usually less than 30 but here needed to be higher becouse the loss rate
    parser.add_argument("--seed", help="random seed", type=int, default=666)
    parser.add_argument("--num_components", help="number of components", type=int, default=NUM_COMPONENTS)
    parser.add_argument("--params", help="parameter file", type=Path)
    parser.add_argument("--param_id", help="parameter id", type=int, default=None)
    args = parser.parse_args(args=args)

    output_folder = args.out_folder
    random_seed = args.seed
    maxiter = args.max_iter

    if args.param_id is not None:
        params = pd.read_csv(args.params).iloc[args.param_id]
        lambdas = [float(params["lambda0"]), float(params["lambda1"]), float(params["lambda2"]), float(params["lambda3"])]
        lr = float(params["lr"])
        nlat = int(params["nlat"])
    else:
        lambdas = args.lambdas# gives importance to 1) recostruts IDP? 2) use less or more sparse voxels 3) nIDPs more important? 4) trying to predict nIDPS but with as less components as possible
        lr = args.learning_rate
        nlat = args.num_components

    print(f'{lr=} {nlat=} {lambdas=}')

    data_folder = Path("/project/3033006.01/Silvia/HBS_output_folder")
    subjects = utils.load_from_subject_file(data_folder / "subjects.csv")

    # Takes all the voxels inside the GM and trows away all the rest
    graymatter_mask_file = data_folder / "group_graymatter_mask.nii.gz"
    graymatter_mask = nib.load(filename=graymatter_mask_file)
    nifti_masker = NiftiMasker(mask_img=graymatter_mask).fit()

    assert (data_folder / "IDPs.pickle").exists() # it allows to upload the IDPs so that we we re-run flica we do not need to wait long time to load them again and again
    with open(data_folder / "IDPs.pickle", "rb") as f:
        IDPs = pickle.load(f)

    Gut_Microbiome = pd.read_csv(data_folder / "gut_microbiome.csv", index_col="ID")
    Gut_Microbiome = Gut_Microbiome.loc[subjects, :]
    IDPs.append (Gut_Microbiome.to_numpy().astype(np.float32)) # it attaches gut microbiome data to the resting state IDPs

    nIDPs = pd.read_csv(data_folder / "nIDPs.csv", index_col="ID") # set the nIDPs. You can add as many nIDPs as you want
    nIDPs = nIDPs.loc[subjects, :]

    nIDPs = nIDPs[["STS","PSS","Fat_perc","Sys_BP","Dia_BP","ASI","kilocal","BMI","LE_Influence","CTQlog","SCO","Waist_Cir"]]

    confounders = pd.read_csv(data_folder / "confounders.csv", index_col="ID") # set the confounders. You can add as many confounders as you want
    confounders = confounders.loc[subjects, :]

    #IDPs_orig = IDPs
    #nIDPs_orig = nIDPs
    IDPs = [regfilt(confounders,y) for y in IDPs]
    nIDPs = regfilt(confounders,nIDPs)

    split_train_test = generate_split_train_test(size=len(subjects))
    x_train, x_test = split_train_test(IDPs)
    y_train, y_test = split_train_test(nIDPs.to_numpy())

    from SupBigFLICA_cpu import SupervisedFLICA, get_model_param

    # calls and run the SupBigFLICA function (SupBigFLICA_cpu.py)
    pred_valid, best_model, loss_all_test, best_corr, final_model = SupervisedFLICA(
        x_train=as_torch(x_train),
        y_train=y_train,

        nlat=nlat, # the number of components wanted
        x_test=as_torch(x_test),
        y_test=y_test,
        random_seed=random_seed,
        train_ind=None,
        init_method='random',
        dropout=0.25,
        auto_weight=[1,1,1,1],
        lambdas=lambdas, # gives importance to 1) recostruts IDP? 2) use less or more sparse voxels 3) nIDPs more important? 4) trying to use nIDPS but with as less components as possible
        lr=lr, # Usually between 0.001 and 0.05
        batch_size=600, 
        maxiter=maxiter, 
        device=device # you can choose between CPU and cuda
    )

    lat_train,lat_test, spatial_loadings, modality_weights, prediction_weights, pred_train, pred_test = get_model_param(
        x_train = as_torch(x_train), x_test = as_torch(x_test), y_train=y_train, best_model = best_model)

    output_folder.mkdir(exist_ok=True, parents=True)

    def save_masked_image(filename, img):
        Z = nifti_masker.inverse_transform(img)
        nib.save(Z, filename=filename)

    # save the spatial loadings
    for (i,x) in enumerate(spatial_loadings):
        if i == len(spatial_loadings) - 1:
          df = pd.DataFrame(x.T, columns=Gut_Microbiome.columns)
          df.to_csv(output_folder / f"ICA{i}.csv")
        else:
          save_masked_image(img=x.T, filename=output_folder / f"ICA{i}.nii.gz")

    # here are saved the subjects loadings, prediction weights (nIDPs), modality weights
    component_names = ['Comp' + str(i) for i in range(modality_weights.shape[0])]
    modality_names = ['Mod' + str(i) for i in range(modality_weights.shape[1])]
    subj_train, subj_test = split_train_test(np.array(subjects))
    # the subjective loadings for the training set and the test set are concatenated and saved. It also gives names to the columns and rows of the csv file.
    subject_loadings = pd.concat((
            pd.DataFrame(lat_train, columns=component_names, index=subj_train),
            pd.DataFrame(lat_test, columns=component_names, index=subj_test),
        ), keys=['train', 'test'], names=['set', 'ID']).reset_index(level=0)
    subject_loadings.to_csv(output_folder / "subject_loadings.csv")

    modality_weights = pd.DataFrame(modality_weights, columns=modality_names, index=component_names)
    modality_weights.to_csv(output_folder / "modality_weights.csv")

    prediction_weights = pd.DataFrame(prediction_weights, columns=nIDPs.columns, index=component_names)
    prediction_weights.to_csv(output_folder / "prediction_weights.csv")

    pred = pd.concat((
            pd.DataFrame(pred_train, columns=nIDPs.columns, index=subj_train),
            pd.DataFrame(pred_test, columns=nIDPs.columns, index=subj_test),
        ), keys=['train', 'test'], names=['set', 'ID']).reset_index(level=0)
    pred.to_csv(output_folder / "pred.csv")
    return 0

if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))

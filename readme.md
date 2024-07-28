# Multimodal Brain-Gut Fusion Pipeline

This repository implements a comprehensive pipeline for joint analysis of brain neuroimaging and gut microbiome data. It integrates and extends the Supervised FLICA method by Gong et al., aiming to discover latent components that link brain and microbiome modalities and relate these components to (food) value-based decision-making.

This repository links to the project preregistered on the Open Science Framework (OSF): [https://osf.io/eh869/](https://osf.io/eh869/) by Papalini Silvia, Esther Aarts, and Nils Kohn.

## Overview

- Built upon the Supervised FLICA multimodal fusion framework ([SuperBigFLICA github](https://github.com/weikanggong/SuperBigFLICA))
- Applied a minor correction to the original script: reported and fixed in the original repository, but not merged ([Issue](https://github.com/weikanggong/SuperBigFLICA/issues/2))
- Major additions and extensions:
	- Custom brain parcellation (ICP) for network extraction. This is an implementation built from the work of van Oort, E. S. B., Mennes, M., Navarro Schröder, T., Kumar, V. J., Zaragoza Jimenez, N. I., Grodd, W., Doeller, C. F., & Beckmann, C. F. (2018). Functional parcellation using time courses of instantaneous connectivity.  NeuroImage, 170, 31–40. https://doi.org/10.1016/j.neuroimage.2017.07.027
	- Extraction of confounder variables for unconfounding analyses (e.g. gender, age, etc.) 
	- Preparation of subject-level features including imaging-derived phenotypes (nIDPs, IDPs)
	- Integration of gut microbiome data as an additional modality into the fusion pipeline
	- Plotting and visualization tools for model interpretation
	- Incorporation of gut-brain mixture identification and k-means clustering for model selection and evaluation
	- Predictive modeling linking latent variables to (food) value-based decision behavior (using data from a Food Auction Task)
	- Utility scripts with helper functions to streamline data processing

## Pipeline Components

1. **Data Preparation**
2. **Supervised FLICA Fusion**
3. **Interpretation, Clustering , Model Selection**
4. **Prediction**


## Attribution and Citation

This project extends the work of Gong et al.:  
Gong, W., et al. (2021). A supervised multimodal fusion method for discovering disease foci in neuroimaging. NeuroImage, 234, 117967.  
[https://doi.org/10.1016/j.neuroimage.2021.117967](https://doi.org/10.1016/j.neuroimage.2021.117967)

Original Supervised FLICA code: [https://github.com/weikanggong/SuperBigFLICA](https://github.com/weikanggong/SuperBigFLICA)

## Acknowledgments

We thank Weikang Gong and collaborators for their foundational Supervised FLICA method and code. This work relies heavily on their contribution.


## Detailed Pipeline Description

### Data Preparation

#### ICP.py

Performs group-level analysis of resting-state fMRI data using FSL tools (FAST, FLIRT, MELODIC, dual regression) and Nilearn.

**Main steps:**
- T1-weighted image segmentation in subject space
- Registration to MNI standard space
- Creation of group-level gray matter mask
- Instantaneous connectivity computation restricted to gray matter
- Group Independent Component Analysis (default 25 components)
- Dual regression to extract subject-specific component time series and spatial maps

**Requirements:** Python with nibabel, numpy, nilearn, pandas, fslpy; FSL installed and configured

----------

#### find_confounders.py

Extracts subject-level confounders such as handedness, sex, and age, combining them into a single CSV for further analysis.

**Requirements:** Python (pandas), custom `utils.py` for data loading functions

----------

#### get_nIDPs_and_gut_microbiome.py

Prepares subject-level features from
- image-derived phenotypes (IDPs): neuroimaging and gut microbiome
- non-image derived phenotypes (nIDPs): behavioral, questionnaires and physiological

**Details for nIDPs:**
- Loads tabular data for each subject (e.g., state anxiety, perceived stress)
- Removes outliers using z-score–based thresholding via `mask_outliers()`
- Optionally applies Box-Cox transformation for normalization of skewed data

**Details for gut microbiome:**
- Loads microbiome relative abundance tables, removes species with excessive zero counts (threshold adjustable, e.g., 70%)
- Applies Centered Log-Ratio (CLR) transformation to microbiome data to handle compositional constraints

**Details for IDPs:**
- Loads subject-specific spatial maps from dual regression
- Selects user-defined ICA components
- Applies gray matter mask to focus on relevant tissue
- Extracts voxel values and reshapes into 1D feature vectors

**Outputs:**
- `IDPs.pickle`: pickle file containing the IDPs
- `nIDPs.csv`
- `gut_microbiome.csv`: CLR-transformed microbiome data

**Requirements:** Python (pandas, nilearn, nibabel, scipy, numpy), custom `utils.py` for data loading functions

----------

### Auction.py

Processes behavioral data from a food-related task to compute preference ratios for healthy vs. unhealthy (or reversed) foods across two tasks:

- **Auction task:** Calculates ratio of bids on healthy vs unhealthy foods
- **Decision-making task:** Calculates ratio of chosen items by category

Outputs: `ratio_bids.csv` and `ratio_choices.csv` for downstream analyses.

**Requires:** pandas and local `utils.py` functions

-----

### Supervised FLICA Fusion

#### supervised_flica.py

This script prepares and runs the Supervised FLICA pipeline with neuroimaging (IDPs), gut microbiome (IDP), and behavioral/physiological/subjective (nIDPs) data. It is designed to flexibly incorporate multiple data modalities, apply unconfounding, split samples, and execute the fusion model.

**Steps:**
- Sets parameters and paths
- Loads preprocessed gray matter-masked fMRI (IDPs)
- Integrates gut microbiome (IDP)
- Loads behavioral and other variables (nIDPs) and confounders
- Applies unconfounding
- Splits dataset into training and test sets
- Trains and evaluates SupBigFLICA using the specified number of components and regularization weights
- Outputs results including spatial maps, subject loadings, modality contributions, and prediction weights

**Outputs:**
- `subject_loadings.csv`: Individual latent scores per component
- `modality_weights.csv`: Modality contribution to each component
- `prediction_weights.csv`: Component weights predicting behavioral outcomes
- `pred.csv`: Predicted values for each subject and variable
- `ICA[0-N].nii.gz`: Component spatial maps for brain modalities
- `ICA[N].csv`: Gut microbiome spatial map

**Requirements:** 
- Python (`pandas`, `numpy`, `torch`, `nilearn`, `nibabel`, `argparse`), custom `utils.py` for data loading functions, ` regfilt_unconfounding.py` functions for unconfounding regression
- Uses GPU if available (`cuda:0`), else runs on CPU

#### SupBigFLICA_cpu.py

Core implementation of the Supervised FLICA multimodal fusion model adapted from Gong et al.

----------

### Interpretation, Clustering , Model Selection

#### plotting.py

Provides visualization and evaluation tools for interpreting Supervised FLICA outputs extended to include gut microbiome data.

**Features:**
- Computes Pearson correlations between predicted and actual target variables
- Heatmaps of subject loadings, prediction weights (component → targets), and modality weights (component → brain/gut)
- Barplots of individual component weights
- Scatterplots comparing predicted vs actual behavioral/clinical variables
- Gut microbiome component profiles (barplots or heatmaps)
- Component filtering to identify those with substantial joint brain-gut contributions (e.g., >15%) for further GLM analyses

**Requirements:** pandas, numpy, seaborn, matplotlib, scipy

----------

#### combo_parameters.py

Generates exhaustive combinations of specified hyperparameters for grid search.
- Accepts predefined parameter grids (e.g., learning rates, regularization terms)
- Computes Cartesian product of parameter values
- Saves all combinations to a CSV file for batch experiment management

**Requirements:** Python standard library (csv, itertools, os)

#### gathering_models_info.py

Aggregates performance metrics from multiple model runs:

- Computes Pearson correlations between predictions and true nIDPs
- Detects gut–brain mixture components based on modality weights
- Extracts loss metrics from training logs
- Outputs summarized CSV file: `gathering_info_models.csv`

**Requirements:** pandas, numpy, scipy, tqdm

----------

#### model_selection.py

Visualizes modality contributions and prediction weights for a user-selected model and FLICA component.

- Loads modality and prediction weights from CSVs
- Displays pie chart of modality contributions (brain, gut)
- Shows bar plot of prediction weights for behavioral/physiological/subjective variables
- Visualizes spatial maps of selected component using Nilearn

**Requirements:** pandas, matplotlib, seaborn, numpy, nilearn, nibabel

----------

#### model_summary.R

Processes model summary data to perform dimensionality reduction and clustering for interpretation:
- Filters model data and applies UMAP (customizable parameters)
- Runs k-means clustering (default k=5)
- Identifies models closest to cluster centers
- Produces a 2D UMAP plot with clusters and key models labeled

**Requires:** tidyverse, umap, ggrepel

----------
### Prediction

#### analysis_glm.R

Runs generalized linear models (quasibinomial family) to test whether subject loadings (FLICA components) predict:

- Auction behavior (using `ratio_bids.csv`)
- Choice behavior (using `ratio_choices.csv`)

Loads and merges data, fits models, and prints significant predictors (p < 0.05).

----

### Utility modules

#### utils.py

A set of custom helper functions used across scripts:
- `load_from_subject_file(file)`: Loads subject lists from CSV
- `load_tabular_data(path, columns, subjects=None)`: Loads selected columns and optionally filters by subject IDs
- `combine_tabular(list_of_dataframes, subjects=None)`: Horizontally merges multiple tables on subject ID
- `mutate(df, fn)`: Applies transformations to DataFrame
- `mask_outliers(df, alpha=2.0)`: Removes rows with values beyond alpha standard deviations from mean

#### regfilt_unconfounding.py

A set of helper function for unconfounding regression
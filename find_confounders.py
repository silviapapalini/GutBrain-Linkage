import pandas as pd
from pathlib import Path
from utils import load_from_subject_file, load_tabular_data, combine_tabular, mutate

tabular_folder = Path("/project/3033006.01/HBS_data_release_19122024/tabular-data")
output_folder = Path("/project/3033006.01/Silvia/HBS_output_folder")

subjects = load_from_subject_file(output_folder / "subjects.csv")

#gets the confounders from the folder
confounders = combine_tabular([

    load_tabular_data(tabular_folder / "handedness" / "qst-pre_handedness.csv", ["VAR101_left_right_handed"]),
    load_tabular_data(tabular_folder / "demographics_sex" / "qst-pre_sex.csv", ["Sex"]),
    load_tabular_data(tabular_folder / "demographics_age" / "qst-pre_age.csv", ["Age"]),
])

confounders.to_csv(output_folder / "confounders.csv")

# I think here you can add income, education, mestrual cicle, righ-left hand, smooking, drinking.

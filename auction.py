from utils import load_from_subject_file, load_tabular_data, combine_tabular, mutate, mask_outliers
import  pandas as pd
from pathlib import Path

tabular_folder = Path("/project/3033006.01/HBS_data_release_19122024/tabular-data")
output_folder = Path("/project/3033006.01/Silvia/HBS_output_folder")

#auction part
fat_au = load_tabular_data(tabular_folder / "lab_task_food-auction_processed_1" / "lab-1_tsk_fat-2_processed.csv")
fat_au = mutate(fat_au, healthy = fat_au["food_type"].str.split("_").str[0])

sum_bids = fat_au.groupby(['ID','healthy'])["bid"].sum().unstack()
ratio_bids = sum_bids.div(sum_bids.sum(axis=1), axis=0)
ratio_bids.to_csv(output_folder / "ratio_bids.csv")

#decision making part
fat_dm = load_tabular_data(tabular_folder / "lab_task_food-auction_processed_1" / "lab-1_tsk_fat-4_processed.csv")
fat_dm = mutate(fat_dm, healthy = fat_dm["chosen_item_type"].str.split("_", n=1).str[0])
sum_choices = fat_dm.groupby(['ID','healthy'])["chosen_item_type"].count().unstack()
ratio_choices = sum_choices.div(sum_choices.sum(axis=1), axis=0)
ratio_choices.to_csv(output_folder / "ratio_choices.csv")
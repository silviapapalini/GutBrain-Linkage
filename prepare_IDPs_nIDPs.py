import pandas as pd
import numpy as np
from pathlib import Path
from utils import load_from_subject_file, load_tabular_data, combine_tabular, mutate, mask_outliers
from scipy import stats
import pickle
import nibabel as nib
from nilearn.maskers import NiftiMasker

tabular_folder = Path("/project/3033006.01/HBS_data_release_19122024/tabular-data")
output_folder = Path("/project/3033006.01/Silvia/HBS_output_folder")

subjects = load_from_subject_file(output_folder / "subjects.csv")

# Takes all the voxels inside the GM and trows away all the rest
graymatter_mask_file = output_folder / "group_graymatter_mask.nii.gz"
graymatter_mask = nib.load(filename=graymatter_mask_file)
nifti_masker = NiftiMasker(mask_img=graymatter_mask).fit()

# read subject networks and combine them in one pickle file
def load_subject_IDPs(subj):
    ic_components = [0,1,17,24] # remember that if you use the single thresh_zatatNUMBER, and not the merged one, you need to subtract 1 since pythin starts from 0, 21 is the visual system and it is there to check if the model works
    subj_out_folder = output_folder / subj[0:9]
    IC = nib.load(subj_out_folder/"dr-IC_25.nii.gz")
    def transform_ic(n):
      component = IC.slicer[..., n]
      component_masked = nifti_masker.transform(component)
      return component_masked.reshape(-1)
    return map(transform_ic, ic_components)


IDPs = map(load_subject_IDPs, subjects)
IDPs = list(map(np.vstack, zip(*IDPs))) # takes the (rs-fMRI) modalities and collapses them across participants
with open(output_folder / "IDPs.pickle", "wb") as f:
    pickle.dump(IDPs, f)

# reads the files and loads them, then it combine them all together

nIDPs = combine_tabular([
    load_tabular_data(tabular_folder / "state-anxiety_1/qst-post-1_STS.csv", {"STS_sum": "STS"}),
    load_tabular_data(tabular_folder / "perceived-stress_1" / "qst-post-1_PSS.csv", {'PSS_sum': "PSS"}),
    load_tabular_data(tabular_folder / "food_processed" / "qst-pre-1_FFQ-processed.csv", {'kilocalorie': "kilocal"}),
    load_tabular_data(tabular_folder / "phy_bodycomposition-advanced_1" / "lab-1_phy_body-advanced.csv", {'BOD109_fat_percentage': 'Fat_perc'}),
    load_tabular_data(tabular_folder / "phy_bloodpressure_1" / "lab-1_phy_bp.csv",
        {'BOD107_systolic_blood_pressure' : 'Sys_BP', 'BOD108_diastolic_blood_pressure' : 'Dia_BP'},
        check_flag=True), # here it takes into account that there is a column called flag, and later the script asks to remove subjects who have a flag different from 0
    load_tabular_data(tabular_folder / "anxiety-sensitivity_1" / "qst-post-1_ASI.csv", {'ASI_sum': "ASI"}),
    load_tabular_data(tabular_folder / "phy_carotid-reactivity_1" / "lab-1_phy_car.csv", {'Max diameter change (%)': "Carotid_Diam"}),
    load_tabular_data(tabular_folder / "childhood-trauma_2" / "qst-post-2_CTQ.csv", {'CTQ_sum': "CTQ"}),
    load_tabular_data(tabular_folder / "life-events_1" / "qst-post-1_LIE.csv", {'sum_influence': "LE_Influence"}),
    load_tabular_data(tabular_folder / "phy_heartrate_1" / "lab-1_phy_cpt_comments.csv", {'CPT109b_hand_ice_water_duration': "CPT_duration", 'CPT115_cpt_completed': 'cpt_completed'}),
    load_tabular_data(tabular_folder / "phy_heartrate_1" / "lab-1_phy_hr.csv", {'CPT105e_saliva_1_heartrate': "HR1",'CPT113e_saliva_2_heartrate': "HR2",'CPT114e_saliva_3_heartrate': "HR3"}),
    load_tabular_data(tabular_folder / "phy_stress_subjective_1" / "lab-1_phy_stress-subj.csv", {'CPT105c_saliva_1_vas_stress': "subSTRESS1",'CPT113c_saliva_2_vas_stress': "subSTRESS2",'CPT114c_saliva_3_vas_stress': "subSTRESS3"}),
    load_tabular_data(tabular_folder / "bio_cortisol_saliva_1" / "lab-1_bio_cortisol_saliva_comments.csv", {'comment' : 'cortisol_comment'}),
    load_tabular_data(tabular_folder / "bio_cortisol_saliva_1" / "lab-1_bio_cortisol_saliva.csv", {'Cortisol_nmol_l': "Cortisol"}, pivot_names='sample', aggfunc='last'), # for the cortisol we have a different csv format thereby we pivot the data frame based on the sample
    load_tabular_data(tabular_folder / "phy_bodycomposition-basic_1" / "lab1_phy_body-basic.csv", {'BOD103_bmi_recalculated': 'BMI','BOD104_waist_circumference_rounded': 'Waist_Cir'}),
    load_tabular_data(tabular_folder / "self-control_1" / "qst-post-1_SCO.csv", {'SCO_sum': 'SCO'}),
    #load_tabular_data(tabular_folder / "covid-perceived-stress" / "covid_PSS.csv", {'PSS_sum': 'PSS_covid'}, aggfunc='mean'),
    #load_tabular_data(tabular_folder / "bio_cytokines_plasma_1" / "lab-1_bio_cytokines_plasma.csv", {'hIL-6 pg/mL': 'IL6'}), 
], subjects=subjects)

def boxcox(x, lmbda=None): #boxcox tranformation for no gaussian nIDPs
    y = stats.boxcox(x, lmbda=lmbda)
    return y if lmbda is not None else y[0]

# computes AUCg for HR, cortisol, and subjective stress during STRESS TASK:
# the mutate function creates new columns with the indexes for the AUCg and the last line drops all the values we used to create such indexes
#nIDPs = mutate(nIDPs,
#    AUCg_HR = nIDPs.apply(lambda x: np.trapezoid(x[['HR1','HR2','HR3']], x=[0.0, x['CPT_duration'], x['CPT_duration']+20*60.0]), axis=1),
#    AUCg_subSTRESS = nIDPs.apply(lambda x: np.trapezoid(x[['subSTRESS1','subSTRESS2','subSTRESS3']], x=[0.0, x['CPT_duration'], x['CPT_duration']+20*60.0]), axis=1),
#    AUCg_cortisol = nIDPs.apply(lambda x: np.trapezoid(x[['Cortisol_1','Cortisol_2','Cortisol_3']], x=[0.0, x['CPT_duration'], x['CPT_duration']+20*60.0]), axis=1),
#    _drop=['HR1','HR2','HR3', 'subSTRESS1','subSTRESS2','subSTRESS3', 'Cortisol_1','Cortisol_2','Cortisol_3','Cortisol_A', 'Cortisol_B', 'CPT_duration']
#)

cpt_completed = nIDPs['cpt_completed'] == 1
good_cortisol = nIDPs['cortisol_comment'].isna() | nIDPs['cortisol_comment'].str.contains('Sample A|Sample B')# based on this criteria we excluded 24 participants

nIDPs = mutate(nIDPs,
    CTQlog = np.log1p(nIDPs['CTQ']),
    T2_T1_HR = (nIDPs["HR2"] - nIDPs["HR1"]).where(cpt_completed),
    T2_T1_subSTRESS = nIDPs["subSTRESS2"] - nIDPs["subSTRESS1"],
    T2_T1_cortisol = (nIDPs["Cortisol_2"] - nIDPs["Cortisol_1"]).where(cpt_completed & good_cortisol),
    
    T3_T1_HR = (nIDPs["HR3"] - nIDPs["HR1"]).where(cpt_completed),
    T3_T1_subSTRESS = nIDPs["subSTRESS3"] - nIDPs["subSTRESS1"],
    T3_T1_cortisol = (nIDPs["Cortisol_3"] - nIDPs["Cortisol_1"]).where(cpt_completed & good_cortisol),
    _drop=['CTQ', 'CPT_duration', 'cortisol_comment', 'cpt_completed']

)

nIDPs = nIDPs.transform(lambda x: mask_outliers(x, alpha=2.0)) # here we remuve outliears in the nIDPs

# save it
nIDPs.to_csv(output_folder / "nIDPs.csv")

def centered_log_ratio(x, axis=None):
    if np.any(x == 0.0):
        minval = np.min(np.ma.masked_array(x, ~(x > 0)))
        x = x + minval / 2
    log_x = np.log(x)
    return log_x - np.nanmean(log_x, axis=axis)

gut_microbiome = load_tabular_data(tabular_folder / "bio_gut_microbiome_relative_abundance_1" / "bio_gut_microbiome_relative_abundance_1.csv", subjects=subjects)

zeros_ratio = (gut_microbiome == 0.0).mean(axis=0)
present_bacteria = zeros_ratio[zeros_ratio < 0.3].index
gut_microbiome = centered_log_ratio(gut_microbiome[present_bacteria], axis=0)
gut_microbiome.to_csv(output_folder / "gut_microbiome.csv")
print(zeros_ratio.sort_values()) #print subjects with zero values
print(nIDPs.isna().sum())



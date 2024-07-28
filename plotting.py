import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd

data_folder = Path("/project/3033006.01/Silvia/HBS_output_folder")
#output_folder = Path("/project/3033006.01/Silvia/hypertune_2052025/1297")
#output_folder = Path("/project/3033006.01/Silvia/hypertune_11052025/1297")
output_folder = Path("/project/3033006.01/Silvia/scripts/output_folder_Assessment_1")
#output_folder = Path("/project/3033006.01/Silvia/317")
#to plot the microbiome for each component:

microbiome = pd.read_csv(output_folder / "ICA4.csv", index_col=0)
# sns.heatmap(microbiome) or sns.barplot(microbiome.iloc[1,:])# this last index indicates component one -second row-, you can check the gut microbiome of the other components you change the index
# fig.show()

prediction_weights = pd.read_csv(output_folder / "prediction_weights.csv", index_col=0)
modality_weights = pd.read_csv(output_folder / "modality_weights.csv", index_col=0)
subject_loadings = pd.read_csv(output_folder / "subject_loadings.csv", index_col=['ID','set'])

prediction = pd.read_csv(output_folder / "pred.csv", index_col=['ID','set'])
nIDPs = pd.read_csv(data_folder / "nIDPs.csv", index_col="ID")
prediction = pd.merge(prediction, nIDPs, left_index=True, right_index=True, how='left', suffixes=('_pred', None))

fig, ax = plt.subplots(1,1)
sns.heatmap(subject_loadings, ax=ax)


fig, (ax1, ax2) = plt.subplots(1, 2)
sns.heatmap(prediction_weights, ax=ax2)
ax2.set_title('prediction_weights')
ax2.set_xlabel('nIDPs')
ax2.set_ylabel('components')
sns.heatmap(modality_weights, ax=ax1)
ax1.set_xlabel('modalities')
ax1.set_ylabel('components')
ax1.set_title('modality_weights')
fig.show()

fig, axs = plt.subplots(prediction_weights.shape[1])
for (ax,(name,data)) in zip(axs.flat, prediction_weights.items()):
   sns.barplot(data, ax=ax)
   ax.set_title(name)
fig.show()

# #plot those components and prediction weights that are significant (this change for each model)
# #list significant nIDPs
# selected_nIDPs = ["diastolic_blood_pressure","systolic_blood_pressure","ASI","PSS"]
# fig, axs = plt.subplots(len(selected_nIDPs), constrained_layout=True)
# for (ax,(name,data)) in zip(axs.flat, prediction_weights[selected_nIDPs].items()):
   # sns.barplot(data, ax=ax)
   # ax.set_title(name)
   # ax.set_xticks(rotation=90)
   # ax.tick_params(axis='x', labelrotation=90)
# fig.tight_layout()
# fig.show()

fig, axes = plt.subplots(2, 6)
sns.scatterplot(prediction, x="PSS", y="PSS_pred", hue="set", ax=axes[0,0])
sns.scatterplot(prediction, x="STS", y="STS_pred", hue="set", ax=axes[0,1])
sns.scatterplot(prediction, x="ASI", y="ASI_pred", hue="set", ax=axes[0,2])
sns.scatterplot(prediction, x="Dia_BP", y="Dia_BP_pred", hue="set", ax=axes[0,3])
sns.scatterplot(prediction, x="Sys_BP", y="Sys_BP_pred", hue="set", ax=axes[0,4])
sns.scatterplot(prediction, x="LE_Influence", y="LE_Influence_pred", hue="set", ax=axes[0,5])
sns.scatterplot(prediction, x="SCO", y="SCO_pred", hue="set", ax=axes[1,0])
sns.scatterplot(prediction, x="kilocal", y="kilocal_pred", hue="set", ax=axes[1,1])
sns.scatterplot(prediction, x="Fat_perc", y="Fat_perc_pred", hue="set", ax=axes[1,2])
sns.scatterplot(prediction, x="CTQlog", y="CTQlog_pred", hue="set", ax=axes[1,3])
sns.scatterplot(prediction, x="BMI", y="BMI_pred", hue="set", ax=axes[1,4])
sns.scatterplot(prediction, x="Waist_Cir", y="Waist_Cir_pred", hue="set", ax=axes[1,5])
plt.tight_layout() 
fig.show()

fig1, axes1 = plt.subplots(2, 3, figsize=(12, 6))
targets1 = ["PSS", "STS", "ASI", "Dia_BP", "Sys_BP", "LE_Influence"]

for ax, target in zip(axes1.flat, targets1):
    sns.scatterplot(prediction, x=target, y=f"{target}_pred", hue="set", ax=ax)
    ax.set_title(target)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.1f}'))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.1f}'))

fig1.tight_layout()
fig1.suptitle("Predicted vs True Values (Group 1)", fontsize=16)
fig1.subplots_adjust(top=0.9)  # Adjust space for title

# --- Second figure: 2x3 ---
fig2, axes2 = plt.subplots(2, 3, figsize=(12, 6))
targets2 = ["SCO", "kilocal", "Fat_perc", "CTQlog", "BMI", "Waist_Cir"]

for ax, target in zip(axes2.flat, targets2):
    sns.scatterplot(prediction, x=target, y=f"{target}_pred", hue="set", ax=ax)
    ax.set_title(target)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.1f}'))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.1f}'))

fig2.tight_layout()
fig2.suptitle("Predicted vs True Values (Group 2)", fontsize=16)
fig2.subplots_adjust(top=0.9)

plt.show()


# post-superBigFLICA processing (take the modality weights with a mixture -gut-brain- above 15%)
N = modality_weights.shape[1] - 1
threshold = 0.15
comp = modality_weights[
    (modality_weights.iloc[:,0:-1].sum(axis=1) > threshold) &
    (modality_weights.iloc[:,-1] > threshold)
].index
print(' + '.join(comp))
# to use for glm in r

plt.show()

# Visualize prediction weights from models:

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path

from nilearn import plotting
import nibabel as nib
import nilearn 
mni = nilearn.datasets.load_mni152_template(resolution=1)

# Set your folders here
data_folder = Path("/project/3033006.01/Silvia/HBS_output_folder")
output_folder = Path("/project/3033006.01/Silvia/hypertune_11052025/2293")  
#output_folder = Path("/project/3033006.01/Silvia/scripts/output_folder_manual_flica")  

# Load data
modality_weights = pd.read_csv(output_folder / "modality_weights.csv", index_col=0)

# Columns you want to keep from prediction weights
selected_vars = ['STS', 'PSS', 'Fat_perc', 'Sys_BP', 'Dia_BP', 'ASI', 'kilocal',
                 'BMI', 'LE_Influence', 'CTQlog', 'SCO', 'Waist_Cir']

# Load prediction weights
prediction = pd.read_csv(output_folder / "prediction_weights.csv", index_col=0)
# Keep only the selected columns that exist in prediction
prediction = prediction[selected_vars]

# Define component to visualize
component_id = 42      
component = 'Comp{id}'.format(id=component_id)

# Modality names and colors
modality_name_map = {
    0: "SN",
    1: "DMN",
    2: "ECN",
    3: "LN",
    4: "Microbiome"
}

modality_colors = {
    0: "#1f77b4",   # Blue
    1: "#2ca02c",   # Green
    2: "#bcbd22",   # Brown-yellowish
    3: "#d62728",   # Red
    4: "#9467bd"    # Purple
}

# Extract modality weights for the component
if component not in modality_weights.index:
    raise ValueError(f"Component '{component}' not found in modality_weights")

mod_weights = modality_weights.loc[component]
total = mod_weights.sum()
mod_indices = list(range(len(mod_weights)))

labels = [modality_name_map.get(i, f"Modality {i}") for i in mod_indices]
colors = [modality_colors.get(i, "#cccccc") for i in mod_indices]

# Plot setup
fig, axes = plt.subplots(1,2,figsize=(16, 7), constrained_layout=True)

# Pie chart — no gaps
wedges, _ = axes[0].pie(
    mod_weights,
    labels=None, #["{percent:.1f}%".format(percent=(w / total) * 100) for w in mod_weights],
    startangle=00,
    colors=colors,
    wedgeprops=dict(width=0.4, edgecolor='white')
)
axes[0].axis('equal')
axes[0].set_title(f"Modality Contribution – {component}", fontsize=14, pad=20)

# Legend for modalities
axes[0].legend(
    wedges,
    labels,
    title="Modalities",
    loc="center left",
    bbox_to_anchor=(1, 0.5),
    fontsize=11,
    title_fontsize=12
)

# Add percentage labels outside slices
angles = np.cumsum([0] + list(mod_weights / total * 360))

for i, value in enumerate(mod_weights):
    angle = (angles[i] + angles[i+1]) / 2
    x = np.cos(np.deg2rad(angle))
    y = np.sin(np.deg2rad(angle))
    percent = value / total * 100
    if percent >= 1:
        axes[0].text(x * 1.1, y * 1.1, f"{percent:.1f}%", ha='center', va='center', fontsize=11, color=colors[i])

# Prediction weights plot
if component not in prediction.index:
    axes[1].text(0.5, 0.5, f"Component '{component}' not found in prediction index", ha='center', va='center', fontsize=14)
    axes[1].axis('off')
else:
    pred_weights = prediction.loc[component]
    sns.barplot(x=pred_weights.index, y=pred_weights.values, ax=axes[1], palette="Blues_d")
    axes[1].set_title(f"Prediction Weights – {component}", fontsize=14, pad=15)
    axes[1].set_ylabel("Weight", fontsize=12)
    axes[1].set_xlabel("Features")
    axes[1].tick_params(axis='x', rotation=45, labelsize=10)
    axes[1].tick_params(axis='y', labelsize=10)
    axes[1].spines[['top', 'right']].set_visible(False)

fig = plt.figure()
ic = nib.load(output_folder / "ICA0.nii.gz")
x = ic.slicer
plotting.plot_stat_map(x[...,component_id], display_mode='mosaic', cut_coords=None, threshold=3, bg_img = mni, figure=fig)

fig.show()
plt.show()

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import utils
from pathlib import Path
import math
import os

data_folder = Path("/project/3033006.01/Silvia/HBS_output_folder")
subjects = utils.load_from_subject_file(data_folder / "subjects.csv")
nIDPs = pd.read_csv(data_folder / "nIDPs.csv", index_col="ID") 
nIDPs = nIDPs.loc[subjects, :]
Gut_Microbiome = pd.read_csv(data_folder / "gut_microbiome.csv", index_col="ID")
Gut_Microbiome = Gut_Microbiome.loc[subjects, :]

def plot_split_facets(
    melted_df,
    max_vars_per_fig=10,
    col_wrap=5,
    save=False,
    output_dir=".",
    file_prefix="facet_plot",
    file_format="png",
    show=True,
    **kwargs
):
    """
    Plots histograms from a melted DataFrame, split across multiple figures.

    Parameters:
        melted_df (pd.DataFrame): Melted DataFrame with 'variable' and 'value' columns.
        max_vars_per_fig (int): Max number of variables per figure.
        col_wrap (int): Number of subplots per row.
        save (bool): If True, saves figures to files.
        output_dir (str): Directory to save files.
        file_prefix (str): Prefix for saved filenames.
        file_format (str): File format, e.g., 'pdf', 'png'.
        show (bool): If True, displays figures on screen.
        **kwargs: Extra arguments for sns.histplot.
    """
    variables = melted_df['variable'].unique()
    num_figs = math.ceil(len(variables) / max_vars_per_fig)

    if save:
        os.makedirs(output_dir, exist_ok=True)

    for i in range(num_figs):
        vars_subset = variables[i * max_vars_per_fig : (i + 1) * max_vars_per_fig]
        subset_df = melted_df[melted_df['variable'].isin(vars_subset)]

        g = sns.FacetGrid(subset_df, col="variable", col_wrap=col_wrap, sharex=False, sharey=False)
        g.map(sns.histplot, "value", common_norm=False, multiple="dodge", **kwargs)

        if save:
            filename = f"{file_prefix}_{i+1}.{file_format}"
            filepath = os.path.join(output_dir, filename)
            plt.savefig(filepath, format=file_format)
            print(f"Saved: {filepath}")

        if show:
            plt.show()
        else:
            plt.close()


def plot_selected_facets(
    melted_df,
    variables,
    col_wrap=5,
    filename=None,
    dpi=300,
    show=True,
    **kwargs
):
    """
    Plots histograms for a specific set of variables from a melted DataFrame.

    Parameters:
        melted_df (pd.DataFrame): Melted DataFrame with 'variable' and 'value' columns.
        variables (list): List of variable names to include in the plot.
        col_wrap (int): Number of subplots per row.
        filename (str): Filename for the saved figure (e.g., "output.png").
        dpi (int): Resolution for the saved image.
        show (bool): If True, displays the plot.
        **kwargs: Additional arguments for sns.histplot.
    """
    subset_df = melted_df[melted_df['variable'].isin(variables)]

    g = sns.FacetGrid(subset_df, col="variable", col_wrap=col_wrap, sharex=False, sharey=False)
    g.map(sns.histplot, "value", common_norm=False, multiple="dodge", **kwargs)

    plt.tight_layout()

    if filename is not None:
        os.makedirs(os.path.dirname(filename) or ".", exist_ok=True)
        plt.savefig(filename, dpi=dpi, bbox_inches="tight")
        print(f"Saved figure to: {filename}")

    if show:
        plt.show()
    else:
        plt.close()


Z = pd.melt(Gut_Microbiome, ignore_index=False)
plot_split_facets(Z, max_vars_per_fig=12, col_wrap=4, file_prefix='microbiome', show=False, save=True, output_dir="/project/3033006.01/Silvia/images")

Z = pd.melt(nIDPs, ignore_index=False)
plot_split_facets(Z, max_vars_per_fig=12, col_wrap=4, file_prefix='nIDPs', show=False, save=True, output_dir="/project/3033006.01/Silvia/images")

plot_selected_facets(Z, col_wrap=4, show=False, filename="/project/3033006.01/Silvia/images/selected_STRESS_plot.png",
variables=['T3_T1_cortisol','T2_T1_cortisol','T3_T1_HR','T2_T1_HR','T3_T1_subSTRESS','T2_T1_subSTRESS','Carotid_Diam'])



#SECPT_HBS plots
# Ensure relevant columns are numeric
columns_to_convert = ["Cortisol_1", "Cortisol_2", "Cortisol_3",
                      "HR1", "HR2", "HR3",
                      "subSTRESS1", "subSTRESS2", "subSTRESS3"]
nIDPs[columns_to_convert] = nIDPs[columns_to_convert].apply(pd.to_numeric, errors='coerce')

# Helper function to compute stats
def compute_stats(df, base_name, label_map):
    cols = [f"{base_name}{i}" for i in range(1, 4)]
    stats = df[cols].agg(['mean', 'std']).T.reset_index()
    stats.columns = ['TimePoint', 'Average', 'SD']
    stats["TimeLabel"] = stats["TimePoint"].map(label_map)
    return stats

# Label map
label_map = {
    "Cortisol_1": "-3", "Cortisol_2": "0", "Cortisol_3": "+20",
    "HR1": "-3", "HR2": "0", "HR3": "+20",
    "subSTRESS1": "-3", "subSTRESS2": "0", "subSTRESS3": "+20"
}

# Compute statistics
cortisol_stats = compute_stats(nIDPs, "Cortisol_", label_map)
hr_stats = compute_stats(nIDPs, "HR", label_map)
stress_stats = compute_stats(nIDPs, "subSTRESS", label_map)

# Plot setup
fig, axes = plt.subplots(3, 1, figsize=(6, 10), sharex=True)

# Cortisol plot
sns.lineplot(data=cortisol_stats, x="TimeLabel", y="Average", marker="o", ax=axes[0], color="teal")
axes[0].errorbar(cortisol_stats["TimeLabel"], cortisol_stats["Average"], yerr=cortisol_stats["SD"],
                 fmt='none', ecolor='gray', capsize=5)
axes[0].set_title("Cortisol")
axes[0].set_ylabel("Cortisol (nmol/l)")
axes[0].set_ylim(0, 18)

# HR plot
sns.lineplot(data=hr_stats, x="TimeLabel", y="Average", marker="o", ax=axes[1], color="royalblue")
axes[1].errorbar(hr_stats["TimeLabel"], hr_stats["Average"], yerr=hr_stats["SD"],
                 fmt='none', ecolor='gray', capsize=5)
axes[1].set_title("Heart Rate")
axes[1].set_ylabel("HR (bpm)")
axes[1].set_ylim(0, 90)

# subSTRESS plot with updated Y label
sns.lineplot(data=stress_stats, x="TimeLabel", y="Average", marker="o", ax=axes[2], color="orangered")
axes[2].errorbar(stress_stats["TimeLabel"], stress_stats["Average"], yerr=stress_stats["SD"],
                 fmt='none', ecolor='gray', capsize=5)
axes[2].set_title("Subjective Stress")
axes[2].set_ylabel("Subjective Assessment")
axes[2].set_ylim(0, 100)
axes[2].set_xlabel("Time (minutes)")

# Final layout
plt.tight_layout()
plt.show()


# make the correlation matrix with all teh nIDPs (these might be different from those used in teh Linked ICA)
############################################################################################################
# Drop the first column (assumed to be an ID column)
df_nIDPs = nIDPs

# Drop specific unwanted columns
columns_to_drop = ['Carotid_Diam','Cortisol_A','Cortisol_B','T3_T1_cortisol','T2_T1_cortisol','T3_T1_HR','T2_T1_HR','T3_T1_subSTRESS','T2_T1_subSTRESS','HR1','HR2','HR3','T2_T1_subSTRESS','subSTRESS1','subSTRESS2','subSTRESS3','Cortisol_1','Cortisol_2','Cortisol_3']  # <-- Replace with actual column names
df_nIDPs = df_nIDPs.drop(columns=columns_to_drop)

# Convert all remaining columns to numeric (convert any non-numeric to NaN)
df_nIDPs = df_nIDPs.apply(pd.to_numeric, errors='coerce')

# Drop rows with missing values
df_nIDPs = df_nIDPs.dropna()

# Compute the correlation matrix
correlation_matrix = df_nIDPs.corr()

# Print the correlation matrix
print("Correlation Matrix:\n")
print(correlation_matrix)

# Plot the correlation matrix with diverging colors centered at 0
plt.figure(figsize=(12, 10))
sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap='coolwarm',  # or 'RdBu_r', 'seismic', etc.
    fmt=".2f",
    linewidths=0.5,
    center=0  # This is the key line!
)
plt.title("Correlation Matrix full list nIDPs")
plt.xticks(rotation=45, ha='right')  # Tilt x-axis labels
plt.yticks(rotation=45, ha='right')  # Tilt y-axis labels
plt.tight_layout()  # Adjust layout to fit rotated labels
plt.show()
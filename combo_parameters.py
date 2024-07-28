import csv
import itertools
import os

params = {
     'lr': [0.01, 0.03, 0.05, 0.07],
	 'nlat': [35, 55, 75, 90],
	 'lambda0': [0.55, 0.65, 0.75, 0.85],
	 'lambda1': [0.1, 0.2, 0.3, 0.4],
	 'lambda2': [0.4, 0.6, 0.75],
	 'lambda3': [0.1, 0.2, 0.3, 0.4],
}
output_file = "combo_parameters_11052025.csv"

def flatten_one_level(iterable):
    """
    Flattens an iterable by one level.

    Args:
        iterable: Any iterable potentially containing other iterables

    Returns:
        A list with items from the iterable flattened by one level
    """
    result = []

    for item in iterable:
        if isinstance(item, (list, tuple, set)):
            # If item is iterable (but not a string), extend result with its items
            result.extend(item)
        else:
            # Otherwise, append the item directly
            result.append(item)

    return result

# Extract parameter names and values
param_names = params.keys()
param_values = params.values()

# Generate all combinations using itertools.product
combinations = list(itertools.product(*param_values))

# Write combinations to CSV
with open(output_file, 'w') as csvfile:
    writer = csv.writer(csvfile)

    # Write header row with parameter names
    writer.writerow(flatten_one_level(param_names))

    # Write each combination as a row
    for combo in combinations:
        writer.writerow(flatten_one_level(combo))

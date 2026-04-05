# ========= Copyright 2023-2026 @ CAMEL-AI.org. All Rights Reserved. =========
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ========= Copyright 2023-2026 @ CAMEL-AI.org. All Rights Reserved. =========
import pandas as pd
import os

# Load the data
script_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(script_dir, "combined_metrics.csv")
if not os.path.exists(file_path):
    print(f"File {file_path} not found.")
    exit(1)

df = pd.read_csv(file_path)

# Define categories and the specific metric we want to plot (e.g., macro_f1)
categories = [
    "rumor",
    "sentiment_state",
    "sentiment_tendency",
    "behavior_type",
    "stance",
    "belief_degree",
    "keywords",
    "subjectivity",
    "intent_classification",
]
metric_suffix = "_macro_f1"
metric_cols = [c + metric_suffix for c in categories]

# Clean up metric names for display
display_labels = [c.replace("_", " ").title() for c in categories]

# Group by method and calculate mean for each metric
# Some columns might have NaN, handle them
results = df.groupby("method")[metric_cols].mean().fillna(0)

# Print the table as requested
print("\n--- Calculated Metrics Table ---")
print(results)
print("--------------------------------\n")

# Output to a markdown file
markdown_file = os.path.join(script_dir, "combined_metrics.md")
try:
    with open(markdown_file, "w") as f:
        f.write("# Metrics Comparison Report\n\n")
        f.write(results.to_markdown())
    print(f"Results exported to {markdown_file}")
except ImportError:
    print("Warning: tabulate package not found. Could not export to Markdown.")
except Exception as e:
    print(f"Error exporting to Markdown: {e}")

# To avoid the plotting error and since printing the table is requested:
print("Plotting is disabled as requested.")
# # Number of variables
# N = len(categories)
# ... plotting code commented out or removed ...

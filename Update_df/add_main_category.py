import os
from main import save_file
import pandas as pd
from transformers import pipeline

# ── DATA INGESTION SETUP ────────────────────────────────────────────────────
# Resolve cross-platform system file paths to safely load the primary book dataset
target_path = os.path.join(os.getcwd(), "data")
file_path = os.path.join(target_path, "books.csv")
books = pd.read_csv(file_path)

# ── TRANSFORMER MODEL INITIALIZATION ────────────────────────────────────────
# Spin up a Zero-Shot Classification pipeline utilizing the BART-Large-MNLI model.
# This architecture converts classification tasks into Natural Language Inference (NLI).
# Setting device=0 binds execution directly to the primary CUDA-capable GPU for faster batch processing.
classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli", device=0)

# The definitive hypothesis targets the model will evaluate the input strings against
labels = ["Fiction", "Non Fiction"]

def get_max_prediction(text):
    """
    Evaluates an unlabelled text string against candidate classes using NLI entailment.

    The text is paired with each label inside an implicit hypothesis template
    ("This text is about {}"). The model computes a probability distribution
    over the labels, and this function isolates the single highest-confidence match.

    Args:
        text (str): The raw, unique category string extracted from the dataset.

    Returns:
        pd.Series: A structured row containing the original text, the winning
                   top-level label, and its corresponding decimal confidence score.
    """
    # Step 1: Compute raw entailment/contradiction probabilities across candidate labels
    classification_result = classifier(text, labels)

    # Step 2: Dynamically pinpoint the index position holding the maximum confidence value
    max_idx = classification_result['scores'].index(max(classification_result['scores']))

    # Step 3: Package the extracted data into an indexed Series row for seamless DataFrame compilation
    return pd.Series({
        'categories': text,                                      # Source text matching key
        'category': classification_result['labels'][max_idx],    # Top classified candidate label
        'main_category_score': classification_result['scores'][max_idx] # Model confidence score [0.0, 1.0]
    })

# ── PIPELINE EXECUTION ENGINE ───────────────────────────────────────────────

# Step 1: Isolate unique categorical strings from the main DataFrame.
# By processing only unique keys rather than every row, we bypass redundant model inference
# and optimize performance (e.g., thousands of rows collapse into a small unique list).
unique_categories_list = books["categories"].unique().tolist()

# Step 2: Loop through the deduplicated list to generate structured prediction rows
result_category_list = [get_max_prediction(cat) for cat in unique_categories_list]

# Step 3: Convert the collection of Pandas Series objects into a dedicated relational mapping table
mapping_df = pd.DataFrame(result_category_list)

# Step 4: Execute a relational Left Join to map the predictions back onto the main catalog.
# This aligns the original multi-row 'categories' column to the single unique key in 'mapping_df'.
books = books.merge(mapping_df, on='categories', how='left')

# Step 5: Export the enriched dataset using your project's custom data persistence utility
save_file("books", books)
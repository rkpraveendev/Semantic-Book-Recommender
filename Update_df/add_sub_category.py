import os
import pandas as pd
from transformers import pipeline
from main import save_file

# ── DATA INGESTION SETUP ────────────────────────────────────────────────────
# Resolve cross-platform system file paths to safely load the primary book dataset
target_path = os.path.join(os.getcwd(), "data")
file_path = os.path.join(target_path, "books.csv")
books = pd.read_csv(file_path)

# ── TRANSFORMER MODEL INITIALIZATION ────────────────────────────────────────
# Initialize a Zero-Shot Classification pipeline utilizing the BART-Large-MNLI model.
# Setting device=0 binds processing to the primary GPU.
# Batching logic is handled down inside the execution call to manage hardware memory scaling.
classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli",
    device=0
)

# Granular taxonomy target labels for the Natural Language Inference (NLI) engine
sub_labels = [
    "Mystery & Thriller", "Science Fiction & Fantasy", "Drama & Romance",
    "Comedy & Fun", "Biography & Memoir", "Poetry & Literature",
    "Science & Technology", "History & Politics", "Philosophy & Religion",
    "Business & Economics", "Health & Wellness", "Art & Photography",
    "Children stories", "Geography", "Travel & Cooking", "Nature"
]

# Hardcoded, static key-value pairs designed to catch high-frequency generic descriptors.
# This serves as a computational "fast-pass" filter to bypass unnecessary model execution.
manual_map = {
    "Fiction": "General Fiction",
    "Juvenile Fiction": "General Juvenile Fiction",
    "Juvenile Nonfiction": "General Juvenile Nonfiction"
}

# ── PHASE 1: Programmatic Static Mapping ─────────────────────────────────────
# Vectorized assignment: Instantly maps known text tokens across all dataset rows.
# Unmatched categories are populated with NaN, flagging them for subsequent AI evaluation.
books["sub_categories"] = books["categories"].map(manual_map)

# ── PHASE 2: Dynamic Vector Filtering & Guard States ───────────────────────
# Compute a boolean matrix mask identifying exactly which rows still contain NaN values.
mask = books["sub_categories"].isna()

# Extract only unique string signatures matching the mask constraints.
# This prevents redundant model inference on repeating category values.
unique_remaining = books.loc[mask, "categories"].unique().tolist()

# ── PHASE 3: Batch AI Classification & Relational Join ─────────────────────
# Execution Guard: Verify if there are unmapped unique strings requiring processing.
if unique_remaining:
    # Batch Predict: Pass the complete payload to the GPU array worker.
    # Specifying batch_size=10 caps VRAM consumption, preventing hardware out-of-memory errors.
    classification_results = classifier(unique_remaining, sub_labels, batch_size=10)

    # Dictionary Comprehension: Transform the transformer raw output payloads into a clean index table.
    # Extracts the input string ('sequence') and pairs it directly with the single highest-probability label ('labels').
    ai_mapping = {
        classification['sequence']: classification['labels'] for classification in classification_results
    }

    # Vectorized In-Place Assignment: Write the predictions back into the DataFrame.
    # Targets only the unassigned slice identified by the boolean mask.
    books.loc[mask, "sub_categories"] = books.loc[mask, "categories"].map(ai_mapping)

# ── DATA PERSISTENCE ────────────────────────────────────────────────────────
# Save the enriched dataset using your project's custom data persistence utility
save_file("books", books)
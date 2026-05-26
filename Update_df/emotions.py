from main import books
import pandas as pd
from concurrent.futures.thread import ThreadPoolExecutor
from transformers import pipeline

# ── TRANSFORMER MODEL INITIALIZATION ────────────────────────────────────────
# Initialize a sequence classification transformer to evaluate emotional intensity.
# Setting device=0 binds processing to the primary GPU. When running a model on a GPU,
# internal driver frameworks (like CUDA) execute tasks concurrently at the hardware level.
classifier = pipeline("text-classification", model="j-hartmann/emotion-english-distilroberta-base", top_k=None,
                      device=0)

# Aligned target dimension labels that match the internal output configuration of the model
emotion_labels = ['anger', 'disgust', 'fear', 'joy', 'neutral', 'sadness', 'surprise']


def get_emotion_scores(description: str) -> dict:
    """
    Deconstructs a text passage into individual sentences and profiles emotional intensity.

    Splits the string by period punctuation, submits the resulting array to the
    transformer model, and records the maximum probability peak found for each
    emotional dimension across the sentences.

    Args:
        description (str): Text passage (book plot summary) to evaluate.

    Returns:
        dict: Emotion labels mapped to their maximum computed probability score [0.0, 1.0].
    """
    try:
        # Step 1: Clean and segment text block into standalone valid sentences
        sentences = [s for s in description.split('.') if s.strip()]

        # Step 2: Run inference to get predictions for all sentences in the text block
        emotion_prediction = classifier(sentences)

        # Step 3: Alphabetize emotion labels for each sentence to guarantee sequential indexing stability
        sorted_emotion = [sorted(sentence, key=lambda s: s["label"]) for sentence in emotion_prediction]
        result = {}

        # Step 4: Extract the highest activation metric recorded for each emotion dimension
        for i, emotion in enumerate(emotion_labels):
            scores = [sentence[i]["score"] for sentence in sorted_emotion]
            result[emotion] = max(scores)  # High-water mark extraction strategy
        return result
    except Exception as e:
        print(f"Error: {e}")
        # Secure fallback state: populate system fields with zeros to protect mathematical layers downstream
        return {emotion: 0.0 for emotion in emotion_labels}


# ── PARALLEL EXECUTION MATRIX ────────────────────────────────────────────────
# Establish a ThreadPoolExecutor pool limited to 5 concurrent worker threads.
# While Python's Global Interpreter Lock (GIL) limits pure CPU-bound tasks to a single core,
# I/O operations and compiled C++/CUDA driver tasks (like GPU inference) release the GIL,
# allowing tasks to be queued concurrently.
with ThreadPoolExecutor(max_workers=5) as executor:
    # Step 1: Submit tasks to the thread pool asynchronously across the description column
    futures = [executor.submit(get_emotion_scores, description) for description in books["description"]]

    # Step 2: Block and collect results sequentially as individual worker tasks complete
    results = [f.result() for f in futures]

# ── DATA ALIGNMENT AND PERSISTENCE ──────────────────────────────────────────
# Step 1: Convert the array of extracted emotion dictionaries into a structured DataFrame
emotion_df = pd.DataFrame(results)

# Step 2: Concatenate the new emotional features side-by-side with the original collection.
# Resetting the index drops any row gaps, preventing data alignment shifts during structural merging.
books = pd.concat([books.reset_index(drop=True), emotion_df], axis=1)
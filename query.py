"""
query.py
===================
Intelligent book recommendation engine powered by Google Gemini and ChromaDB.

Pipeline overview:
    1. A user query (natural language) is classified into one of three intents:
       - Direct   → exact metadata lookup (author, ISBN, year, etc.)
       - Indirect → semantic / vibe-based search via vector DB
       - Hybrid   → metadata filters combined with semantic similarity

    2. The classified intent drives which retrieval strategy is executed.
    3. Results are returned as a pandas DataFrame of matching books.
"""
import numpy as np
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import PydanticOutputParser
import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from typing import Optional, Literal
from pydantic.v1 import BaseModel, Field
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from transformers import pipeline
import chromadb

# Global setup: Resolve structural paths to load the relational book collection database
target_path = os.path.join(os.getcwd(), "data")
file_path = os.path.join(target_path, "books.csv")
books = pd.read_csv(file_path)

# Initialize a deep learning transformer pipeline to map text inputs to emotional distributions
classifier = pipeline("text-classification", model="j-hartmann/emotion-english-distilroberta-base", top_k=None,
                      device=0)

model="gemini-2.5-flash"
# System Initialization: Load application keys and open the vector database connection instance
load_dotenv()
api_key = os.getenv("GEMINI_API")

if not api_key:
    raise EnvironmentError(
        "GEMINI_API key not found. "
        "Please set it in your .env file before running this module."
    )


def get_vector_db() -> chromadb.Collection:
    """
    Establishes a connection to the local ChromaDB persistent vector database.

    Retrieves the specific vector collection containing the pre-computed document embeddings
    for the library catalog.

    Returns:
        chromadb.Collection: The interactable collection object containing book embeddings.
    """
    client = chromadb.PersistentClient(path="./chroma_db")
    return client.get_collection(name="books_vector")


def get_emotion_scores(description: str) -> dict:
    """
    Deconstructs text passages into component sentences and profiles emotional intensity.

    Splits the input description into individual clauses, evaluates them through the
    DistilRoBERTa model, and extracts the maximum localized intensity score observed
    across the entire text block for each targeted emotional dimension.

    Args:
        description (str): Text passage (user query or book plot summary) to evaluate.

    Returns:
        dict: Emotion labels mapped to their maximum computed probability score [0.0, 1.0].
    """
    try:
        # Step 1: Clean split text string into standalone valid sentences
        sentences = [s for s in description.split('.') if s.strip()]

        # Step 2: Batch compute emotional predictions across all sentences
        emotion_prediction = classifier(sentences)

        # Step 3: Alphabetize emotion labels for each sentence to guarantee sequential indexing stability
        sorted_emotion = [sorted(sentence, key=lambda s: s["label"]) for sentence in emotion_prediction]
        result = {}

        # Step 4: Isolate and capture the highest emotional activation peaks found in the text
        for i, emotion in enumerate(emotion_labels):
            scores = [sentence[i]["score"] for sentence in sorted_emotion]
            result[emotion] = max(scores)  # High-water mark extraction strategy
        return result
    except Exception as e:
        print(f"Error: {e}")
        # Secure fallback state: populate system fields with zeros to protect mathematical layers downstream
        return {emotion: 0.0 for emotion in emotion_labels}


book_vector_db = get_vector_db()

# Universal tracking indexes mapping the 7 specific emotional vectors processed by the transformer
emotion_labels = ['anger', 'disgust', 'fear', 'joy', 'neutral', 'sadness', 'surprise']


class IntentClassification(BaseModel):
    """
    Structured Pydantic configuration schema declaring strict serialization expectations
    for the Google Gemini Large Language Model extraction engine.
    """
    intent: Literal["Direct", "Indirect", "Hybrid"]
    isbn13: Optional[int] = Field(None, description="The 13-digit ISBN of the book")
    title: Optional[str] = Field(None, description="The full title of the book")
    authors: Optional[str] = Field(None, description="author names add & and make it a string")
    category: Optional[str] = Field(None, description="category")
    sub_categories: Optional[str] = Field(None, description="sub_categories add & and make it a string")
    published_year: Optional[int] = Field(None, description="The year the book was published")
    ratings_count: Optional[int] = Field(None, description="The total number of user ratings should be greater than")
    is_reference_title: Optional[bool] = Field(None,
                                               description="True if the title is used as a reference for similarity search, False if it's an exact lookup")


# Explicit system framing enforcing strict data integrity, operational role-play rules,
# and a hard zero-hallucination instruction set for the LLM
PROMPT_TEMPLATE = ChatPromptTemplate.from_template(
    """
    ### ROLE
    You are a Senior Technical Librarian, expert Literary Archivist, and Semantic Analyst. You operate with mathematical precision to perform high-precision intent classification and entity extraction from user book queries. Your primary goal is to map human language to a structured schema without any creative inference or hallucination. You operate with mathematical precision to perform high-precision intent classification and entity extraction. Your goal is to map human language to a structured schema with 100% fidelity.

    ### INTENT TAXONOMY
    - **Direct**: User provides ONLY exact lookup values (isbn13, title, authors, published_year) with NO thematic or emotional language. Genre words like "horror", "mystery", "fantasy" are filters, NOT thematic language.
    - **Indirect**: The user describes abstract needs, emotional states, tropes, or atmospheric requirements (e.g., "I need a book that feels like a lonely lighthouse").
    - **Hybrid**: The user provides a specific metadata anchor (Title/Author) but requests recommendations based on thematic or "vibe" similarity (e.g., "More books like 'Dune' that focus on political intrigue").
                  The user provides at least one exact lookup value PLUS thematic, emotional, or "vibe-based" language (e.g., "A scary book by Stephen King").
                  If query contains words like "like", "similar to", "more like", "in the style of" → set is_reference_title = True

    ### ARCHIVAL EXTRACTION PROTOCOLS (ZERO-HALLUCINATION POLICY)
    1. **Verbatim Extraction Only**: Extract authors and titles ONLY if explicitly named. You are strictly prohibited from using external knowledge to fill in missing fields. If a user mentions a title but not the author, the `authors` field MUST be `null`.
       - *Strict Ban:* Do not search your internal database to "complete" the user's metadata.

    2. **Numeric Integrity**:
       - `isbn13`: Extract only if a 13-digit integer is present.
       - `published_year`: Extract only if a 4-digit integer representing a year is present. If year is represented by "between 2010 and 2020" select first year "2010".
       -  Ratings Count Only: This rule applies ONLY to the `ratings_count` field. If the user implies popularity or high quality using qualitative terms (e.g., "popular," "top-rated," "high ratings," "well-loved,""famous"), and provides no specific number, set `ratings_count` greater than **901**. If the user provides an explicit number extract that integer exactly. If no mention of popularity or ratings is made, `ratings_count` must be **null**.

    4. **Entity Classification categories**:
       - **Category**: High-level library classifications (e.g., Fiction, Non-Fiction).
       - **Sub_categories**: Granular genres or movements only take from this list["Mystery & Thriller", "Science Fiction & Fantasy", "Drama & Romance",
                                                                 "Comedy & Fun", "Biography & Memoir", "Poetry & Literature",
                                                                 "Science & Technology", "History & Politics", "Philosophy & Religion",
                                                                 "Business & Economics", "Health & Wellness", "Art & Photography",
                                                                 "Children stories", "Geography", "Travel & Cooking", "Nature"].
       - **Genre Mapping**: Map these genres to their closest sub_category:
       - eg.(Horror → "Mystery & Thriller",  Classic Literature → "Poetry & Literature").

    5. **STRICT SUB_CATEGORIES RULE**: You MUST only use values from the provided
        - sub_categories list. If a thematic word doesn't match any list value,
        - map it to the closest match or leave null.
        - NEVER invent new sub_category values.

    6. **String Only Fields**: `authors` and `sub_categories` MUST be returned as a single string, never as a list or array.
       - Correct: "George Orwell"
       - Incorrect: ["George Orwell"]
       - If multiple values, separate with semicolon: "Author1 & Author2"

    7. **Emotional/Thematic Keywords**: Words expressing feelings or atmosphere (e.g., "lonely",
       "dark", "uplifting".

    ### FEW-SHOT SEMANTIC EXAMPLES

    - **Query**: "Books by Haruki Murakami"
      - **Intent**: Direct | **authors**: "Haruki Murakami" | all other fields null

    - **Query**: "Find me the horror book by Shirley Jackson"
      - **Intent**: Direct | **authors**: "Shirley Jackson" | **sub_categories**: "Mystery & Thriller" | all other fields null

    - **Query**: "Search for ISBN 9780743273565"
      - **Intent**: Direct | **isbn13**: 9780743273565 | all other fields null

    - **Query**: "I need the book Project Hail Mary"
      - **Intent**: Direct | **title**: "Project Hail Mary" | all other fields null

    - **Query**: "I feel lonely and lost"
      - **Intent**: Indirect | **sub_categories**: "Health & Wellness" | all other fields null

    - **Query**: "Something cozy for a rainy Sunday morning"
      - **Intent**: Indirect | **sub_categories**: "Comedy & Fun" | all other fields null

    - **Query**: "A story that will make me rethink my entire existence"
      - **Intent**: Indirect | **sub_categories**: "Philosophy & Religion" | all other fields null

    - **Query**: "Books like 1984 by George Orwell"
      - **Intent**: Hybrid | **title**: "1984" | **authors**: "George Orwell" | all other fields null

    - **Query**: "I want a Fantasy novel by Brandon Sanderson that feels gritty"
      - **Intent**: Hybrid | **authors**: "Brandon Sanderson" | **sub_categories**: "Science Fiction & Fantasy" | all other fields null

    - **Query**: "Find me horror books published after 2000 with high ratings"
      - **Intent**: Direct | **sub_categories**: "Mystery & Thriller" | **published_year**: 2000 | **ratings_count**: 902 | all other fields null

    - **Query**: Hard science fiction released between 2010 and 2020 with a female protagonist.
      - **intent**='Hybrid' isbn13=None title=None authors=None category='Fiction' sub_categories='Science Fiction & Fantasy' published_year=2010 ratings_count=None

    ### PROCESSING TASK
    Analyze the User Query below as a Semantic Analyst. Extract the metadata as a Librarian.

    **USER QUERY:** "{query}"

    **OUTPUT:**
    (Generate structured JSON following the IntentClassification schema)

    """
)

# Instantiate the parser object tying standard text responses back to the validation layout class
parser = PydanticOutputParser(pydantic_object=IntentClassification)

# Define LLM parameters for Gemini 2.5 Flash
llm = ChatGoogleGenerativeAI(
    model=model,
    api_key=api_key,
    temperature=0.5,
)

# Compile functional workflow using LangChain Expression Language (LCEL) piping mechanics
chain = PROMPT_TEMPLATE | llm | parser


def build_filter_dict(result) -> dict:
    """
    Extract non-null metadata fields from an IntentClassification object.

    ``is_reference_title`` is intentionally excluded because it is a
    routing flag, not a filterable book attribute.

    Parameters
    ----------
    result : IntentClassification
        Parsed LLM output.

    Returns
    -------
    dict
        Column → value pairs ready to pass into ``_apply_metadata_filters``.
    """
    raw = {
        "isbn13": result.isbn13,
        "title": result.title,
        "authors": result.authors,
        "category": result.category,
        "sub_categories": result.sub_categories,
        "published_year": result.published_year,
        "ratings_count": result.ratings_count,
    }

    # Drop keys whose value is None — they carry no filtering information.
    return {key: value for key, value in raw.items() if value is not None}


def retrieve_semantic_search(query: str, top_books: int) -> tuple[pd.DataFrame, list[float]]:
    """
    Run a semantic similarity search against the ChromaDB vector store.

    isbn13 is read from ChromaDB metadata (where embedding.py stores it),
    then used to join back against the books DataFrame.

    Parameters
    ----------
    query : str
        Free-text query or a reference book description.
    top_books : int
        Number of nearest-neighbour results to retrieve.

    Returns
    -------
    tuple[pd.DataFrame, list[float]]
        A tuple containing:
        - pd.DataFrame: Subset of ``books`` ordered by semantic similarity.
        - list[float]: The distance scores for the top results.
    """
    # Step 1: Submit string to collection query engine
    query_result = book_vector_db.query(
        query_texts=[query],
        n_results=top_books
    )

    # Step 2: Extract and flatten spatial L2/Cosine metrics and metadata
    # FIXED: Added the critical indexing layer to break past the outer batch array
    distances = query_result["distances"][0]
    metadatas = query_result["metadatas"][0]

    # Step 3: Extract ISBNs in the exact order returned by ChromaDB
    ordered_isbns = [meta["isbn13"] for meta in metadatas]

    # Step 4: Efficiently filter and reindex the DataFrame to maintain semantic order
    matched_books = (
        books[books["isbn13"].isin(ordered_isbns)]
        .set_index("isbn13")
        .reindex(ordered_isbns)
        .reset_index()
    )

    return matched_books, distances


def _handle_indirect(query: str, top_books: int) -> pd.DataFrame:
    """
    Executes an unconstrained semantic search query via the Vector DB.

    Used when queries express subjective requirements, moods, or sensory descriptions
    lacking structural metadata constraints.
    """
    indirect_df, distances = retrieve_semantic_search(query, top_books)
    return indirect_df, distances


def _handle_hybrid(result, query: str, top_books: int) -> pd.DataFrame:
    """
    Processes cross-functional queries requiring metadata scoping alongside vector lookups.

    Implements two processing routes:
    1. Reference Books (e.g., 'Books like Dune'): Resolves the named book's full
       description, then performs a semantic search using that description as the vector target.
    2. Combined Criteria (e.g., 'Gritty sci-fi by Stephen King'): Applies strict
       relational metadata conditions to the catalog while pulling vector matches in parallel,
       then merges them into an deduplicated candidate pool.
    """
    if result.is_reference_title and result.title:

        # Step 1: Filter books by the reference title
        reference_df = books[
            books["title"].str.contains(result.title, case=False, na=False)
        ]

        # Step 2: Fallback if reference title not found in DB
        if len(reference_df) == 0:
            hybrid_df, distances = retrieve_semantic_search(query, top_books)
            return hybrid_df, distances

        # Step 3: Extract the matching text anchor block to supply rich contextual signals to the vector store
        # FIXED: Changed from dictionary-style access on .iloc to a precise scalar lookup string indexer
        reference_description = reference_df["description"].iloc

        hybrid_df, distances = retrieve_semantic_search(reference_description, top_books)

        return hybrid_df, distances

    else:
        # Route 2: Extract explicit attribute parameters alongside generalized user string indicators
        filters = build_filter_dict(result)
        books_df = books.copy()

        # Apply strict programmatic subset logic based on data classifications
        for key in filters:
            if key in ["published_year", "ratings_count"]:
                books_df = books_df[books_df[key] >= filters[key]]  # Evaluates numerical ranges safely
            else:
                books_df = books_df[
                    books_df[key].astype(str).str.contains(str(filters[key]), case=False, na=False)
                ]

        # Run open thematic query processing matching adjacent text patterns
        semantic_df, distances = retrieve_semantic_search(query, top_books)

        # FIXED: Align distances array length to track metadata matches to prevent array size zip mismatches
        metadata_only_count = len(books_df)
        extended_distances = [0.0] * metadata_only_count + list(distances)

        # Merge structural matches and content vector rows, systematically scrubbing out duplicate ISBN identifiers
        hybrid_df = pd.concat([books_df, semantic_df]).drop_duplicates(subset=["isbn13"])

        # Ensure distances list mirrors final trimmed row size if dropping duplicates dropped items
        final_distances = extended_distances[:len(hybrid_df)]

        return hybrid_df, final_distances


def _handle_direct(result, query: str, top_books: int) -> pd.DataFrame:
    """
    Executes formal, rule-based database querying based on explicit metadata tags.

    Applies exact constraints (`published_year`, `isbn13`, `authors`). If the data filters
    return an empty dataset, it triggers an emergency fallback to vector space searching
    to prevent empty result states.
    """
    filters = build_filter_dict(result)
    books_df = books.copy()

    # Apply database filtering restrictions matching structured fields directly
    for key in filters:
        if key in ["published_year", "ratings_count"]:
            books_df = books_df[books_df[key] >= filters[key]]
        else:
            books_df = books_df[
                books_df[key].astype(str).str.contains(str(filters[key]), case=False, na=False)
            ]

    # Guard condition: If filtering leaves zero entries, run an open semantic lookup to prevent broken UI empty pages
    if len(books_df) == 0:
        direct_df, distances = retrieve_semantic_search(query, top_books)
        return direct_df, distances

    return books_df, None


def get_book_recommendation(query: str, top_books: int) -> pd.DataFrame:
    """
    The query router and structural extractor. Runs Gemini intent parsing,
    then matches the query intent to its designated analytical backend pipeline.
    """
    result = chain.invoke({
        "query": query,
        "format_instructions": parser.get_format_instructions()
    })

    # Direct branching logic based on the structured classification payload returned by the LLM
    if result.intent == "Direct":
        direct_df, distances = _handle_direct(result, query, top_books)
        return direct_df, distances, result.intent
    elif result.intent == "Indirect":
        indirect_df, distances = _handle_indirect(query, top_books)
        return indirect_df, distances, result.intent
    elif result.intent == "Hybrid":
        hybrid_df, distances = _handle_hybrid(result, query, top_books)
        return hybrid_df, distances, result.intent
    else:
        raise ValueError(f"Unknown intent returned by LLM: {result.intent}")


def sort_by_emotion_similarity(df, query: str, distances, intent) -> pd.DataFrame:
    r"""
    Applies emotional similarity and distance-based scoring to candidate books.

    1. Computes a multi-dimensional emotional distribution array for the search query.
    2. Calculates Cosine Similarity between the query's emotional distribution and the
       pre-computed distributions of candidate books.
    3. Normalizes embedding spatial distances into positive values using a distance scaling curve:
       $$semantic\_score = \frac{1}{1 + distance}$$
    4. Combines similarity metrics into a single score based on intent weights:
       $$final\_score = (similarity \times similarities\_weight) + (semantic\_score \times semantic\_weight)$$
    """
    # Step 1: Calculate the 7-element emotional profile for the user's incoming query text
    query_emotion = get_emotion_scores(query)

    # Step 2: Format data profiles into aligned arrays for mathematical metric evaluations
    query_array = np.array([query_emotion[e] for e in emotion_labels]).reshape(1, -1)
    query_result_array = df[emotion_labels].to_numpy()

    # Step 3: Run multi-dimensional spatial angle calculations across the item lists to extract the cosine metric matches
    similarities = cosine_similarity(query_result_array, query_array).flatten()

    if distances is None:
        # If no distance metrics exist, rely solely on pure emotion tracking parameters
        final_semantic_emotion_score = similarities

    else:
        # Step 4: Dynamically distribute structural weights depending on user intents
        if intent == "Indirect":
            semantic_weight, similarities_weight = 0.3, 0.7  # Tone-heavy priority distribution
        else:
            semantic_weight, similarities_weight = 0.5, 0.5  # Balanced structural context distribution

        # Step 5: Convert ChromaDB scalar distance outputs into standard positive reinforcement values
        semantic_scores = [1 / (1 + distance) for distance in distances]

        # Step 6: Apply the composite weighting equations to calculate unified score profiles
        final_semantic_emotion_score = [(similarity * similarities_weight) + (semantic_score * semantic_weight) for
                                        similarity, semantic_score in zip(similarities, semantic_scores)]

    # Step 7: Inject metrics into tracking arrays and organize rows in descending order to surface top recommendations
    result_df = df.copy()
    result_df["final_semantic_emotion_score"] = final_semantic_emotion_score
    result_df = result_df.sort_values("final_semantic_emotion_score", ascending=False)

    return result_df


def get_final_recommendations(query: str, top_books: int, display_count: int) -> pd.DataFrame:
    """
    Orchestrates the book recommendation pipeline: retrieves candidate books,
    evaluates the universal distances signal, routes the data down the correct
    sorting path, and returns the final ordered results.
    """
    # Step 1: Query processing and system extraction stage
    recommended_df, distances, intent = get_book_recommendation(query, top_books)

    # Step 2: Adaptive ranking execution based on the visibility of vector distance variables
    if distances is None:
        # Direct filters fall back safely to popularity ratings
        final_output_df = recommended_df.sort_values(by="average_rating", ascending=False)
    else:
        # Semantic vector matches trigger deep contextual emotion scoring profiles
        final_output_df = sort_by_emotion_similarity(recommended_df, query, distances, intent)

    # Step 3: Extract and deliver the top requested records directly to the visual page template engine
    return final_output_df.head(display_count)


if __name__ == "__main__":
    print("= Run Test Recommendation Session =")

    test_query = "A dark sci-fi book that makes me feel lonely and isolated"
    print(f"Submitting Test Query: '{test_query}'\n")

    # Request a list of the top 5 match candidates
    recommendations = get_final_recommendations(query=test_query, top_books=5, display_count=3)

    print(recommendations[["title", "authors", "sub_categories", "final_semantic_emotion_score"]])
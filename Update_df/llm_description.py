import time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from dotenv import load_dotenv
import os
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI

# ── DATA INGESTION SETUP ────────────────────────────────────────────────────
target_path = os.path.join(os.getcwd(), "data")
file_path = os.path.join(target_path, "books.csv")
books = pd.read_csv(file_path)

load_dotenv()
api_key = os.getenv("GEMINI_API")

# Explicit system framing enforcing strict length limitations, data grounding,
# and structural JSON syntax schemas for the downstream generative model
PROMPT_TEMPLATE = ChatPromptTemplate.from_template(
        """### ROLE
        You are an expert bibliophile and literary archivist. Your task is to provide a concise, high-quality metadata entry for a specific book.

        ### REFERENCE DATA
        - ISBN-13: {isbn13}
        - Title: {title}
        - Author: {author}
        - Popularity: {ratings_count} ratings


        ### OPERATIONAL RULES
        1. **Strict Length:** The description MUST be 50 words or fewer.
        2. **Accuracy:** Use the provided title and author to summarize the actual plot, themes, or historical significance of the book.
        3. **Tone:** Engaging, objective, and professional.
        4. **No Spoilers:** Focus on the premise and the "hook."
        5. **Data Integrity:** Return the ISBN, Title, and Author exactly as provided in the input.

        ### EXECUTION STEPS
        1. Verify the book details based on the title "{title}" by {author}.
        2. Synthesize the core narrative or argument of the book into a punchy summary.
        3. Perform a word count check to ensure the summary is under the 50-word threshold.
        4. Map the results to the required output schema.

        ### OUTPUT
        Generate a structured response following the description_schema format.
        {format_instructions}
    """
)


class description_schema(BaseModel):
        """
        Pydantic data schema enforcing structured type constraints back from the Gemini runtime.
        """
        description: str = Field("the description should be accurate based on the book and shouldn't exceed 50 words ")


# Instantiate the structured output parser wrapping the declaration schema
parser = PydanticOutputParser(pydantic_object=description_schema)

# Initialize Gemini API link parameters
llm = ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            api_key=api_key,
            temperature=0.5,
        )

# Compile the declarative orchestration pipeline via LangChain Expression Language (LCEL)
chain = PROMPT_TEMPLATE | llm | parser

def get_description_from_llm(isbn13, title, author, ratings_count):
    """
    Submits structured query variables to the LangChain engine with built-in network failure resilience.

    Wraps the inference execution inside a 3-attempt linear loop. Includes a conditional catch block
    designed to identify HTTP 429 Rate-Limit exceptions and sleep for 20 seconds to recover API quota pools.

    Returns:
        str: The extracted synthetic book summary, or None if all operational retries collapse.
    """
    for attempts in range(3): # Linear fault-tolerant retry loop
        try:
            # Invoke the compiled LCEL chain instance with variable data parameters
            result = chain.invoke({
                "isbn13": isbn13,
                "title": title,
                "author": author,
                "ratings_count": ratings_count,
                "format_instructions": parser.get_format_instructions()
            })

            return result.description # Successful collection exit point

        except Exception as e:
            # Rate Limiting Guard: Check for HTTP 429 Status Codes
            if "429" in str(e):
                print(f"Rate limit hit for '{title}'. Backing off for 20 seconds...")
                time.sleep(20) # Throttling recovery hold state
            else:
                # Fatal Exception Guard: Exit early on syntax errors or invalid authentication keys
                return None
    return None # Fallback return if all 3 retry cycles are exhausted


def generate_missing_descriptions(df):
    """
    Locates rows missing descriptive profiles and populates them using serial processing.

    Isolates target records with boolean indexing masks, channels data through a
    single-worker thread queue, and mutates the source DataFrame in-place using coordinate indexes.
    """
    # Create a sliced selection containing only rows with invalid or blank summary parameters
    missing_desc = df[df["description"].isna()]

    # Thread Allocation Tuning: max_workers is explicitly restricted to 1.
    # While using a ThreadPoolExecutor sets up a multi-threaded framework, capping it at a single worker
    # executes tasks sequentially. This acts as a rate-limiting buffer against API resource pools.
    with ThreadPoolExecutor(max_workers=1) as executor:
        futures = [executor.submit(get_description_from_llm, row["isbn13"], row["title"], row["authors"], row["ratings_count"]) for index, row in missing_desc.iterrows()]
        results = [f.result() for f in futures] # Synchronously blocks while resolving tracking handles

    for res in results:
            print(res)

    # Vectorized Index In-Place Update: Overwrites exactly the index keys matching
    # the original filtering condition to maintain complete target table consistency.
    df.loc[missing_desc.index, "description"] = results

    return df
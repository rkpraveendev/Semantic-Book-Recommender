import sys
import pandas as pd
import re
import os
from dotenv import load_dotenv
import aiohttp
import asyncio

# ── DATA INGESTION SETUP ────────────────────────────────────────────────────
target_path = os.path.join(os.getcwd(), "data")
file_path = os.path.join(target_path, "books.csv")
books = pd.read_csv(file_path)

# ── PLATFORM COMPATIBILITY LAYER ────────────────────────────────────────────
# Explicit Windows Fix: The ProactorEventLoop used by default in Python 3.8+ on Windows
# sometimes runs into synchronization conflicts with aiohttp SSL handshakes.
# Forcing the SelectorEventLoop ensures network socket stability.
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

load_dotenv()

# ── CONCURRENCY THROTTLING CONTROLS (RATE LIMITING) ─────────────────────────
# Instantiating Semaphore guards caps the maximum amount of simultaneous outbound connections.
# This strictly prevents getting blocked or rate-limited (HTTP 429) by third-party APIs.
semaphore_openlib = asyncio.Semaphore(10)
semaphore_google = asyncio.Semaphore(10)


async def get_from_openlib_api(isbn, session):
    """
    Asynchronously queries OpenLibrary to fill missing metadata fields.

    Uses an asynchronous context manager to acquire a concurrency slot, applies a
    polite delay sleep, and processes the returned JSON layout via a regex pattern
    to extract a valid 4-digit publishing year.
    """
    async with semaphore_openlib:  # Consumes 1 slot; suspends if 10 connections are active
        await asyncio.sleep(1)     # Intentional rate-limiting buffer step
        try:
            open_lib_base_url = "https://openlibrary.org/api/books"
            params = {
                "bibkeys": f"ISBN:{isbn}",
                "format": "json",
                "jscmd": "data"
            }
            # Execute non-blocking GET request with explicit SSL verification bypass
            async with session.get(open_lib_base_url, params=params, ssl=False) as response_openlib:
                response_openlib.raise_for_status()  # Captures HTTP error statuses (e.g., 4xx, 5xx)
                response = await response_openlib.json()

            isbn_key = f"ISBN:{isbn}"

            # Structural validation parsing block
            if response.get(isbn_key):
                authors = response[isbn_key].get("authors", None)
                author = authors.get("name", None) if authors else None

                published_date = response[isbn_key].get("publish_date", None)
                pattern = r"(19|20)\d{2}"  # Regex isolating a standard 4-digit calendar year anchor
                match = re.search(pattern, published_date) if published_date is not None else None
                published_date = match.group() if match else None

                cover = response[isbn_key].get("cover", None)
                thumbnail = cover.get("large", None) if cover else None

                num_pages = response[isbn_key].get("number_of_pages", None)

                print(f"openlib_api --- {isbn}: author={author}, year={published_date}, pages={num_pages}")
                return author, published_date, thumbnail, num_pages

            return None, None, None, None

        except aiohttp.ClientResponseError as e:
            print(f"openlib_api --- ISBN {isbn}: status={e.status} message={e.message}")
            return None, None, None, None

        except aiohttp.ClientConnectorError as e:
            print(f"openlib_api --- ISBN {isbn}: connection error - {e}")
            return None, None, None, None


async def get_from_google_api(isbn, session):
    """
    Asynchronously queries the Google Books API to pull plot summaries and thumbnail URLs.

    Leverages your system's environment variables for key verification and uses
    safe dictionary lookups (`.get()`) to prevent KeyError crashes on incomplete records.
    """
    async with semaphore_google:  # Consumes 1 concurrency credit slot
        await asyncio.sleep(1)     # Intentional rate-limiting buffer step
        try:
            google_books_api_key = os.getenv("GOOGLE_BOOK_API")
            google_books_base_url = "https://www.googleapis.com/books/v1/volumes"
            params = {"q": f"isbn:{isbn}", "key": google_books_api_key}

            async with session.get(google_books_base_url, params=params, ssl=False) as response_google:
                response_google.raise_for_status()
                response = await response_google.json()

            if "items" not in response:
                return None, None

            volume_info = response["items"]["volumeInfo"]
            description = volume_info.get("description")
            thumbnail = volume_info.get("imageLinks", {}).get("thumbnail")

            print(f"google_api --- {isbn}: thumbnail={thumbnail}")
            return description, thumbnail

        except aiohttp.ClientResponseError as e:
            print(f"google_api --- ISBN {isbn}: status={e.status} message={e.message}")
            return None, None

        except aiohttp.ClientConnectorError as e:
            print(f"google_api --- ISBN {isbn}: connection error - {e}")
            return None, None


async def fetch_all_tasks(isbns_openlib, isbns_google):
    """
    Manages the lifecycle of your concurrent tasks using a single shared network session.

    Constructs individual task instances, packs them into separate tracking arrays,
    and passes them to a dual-layer `asyncio.gather` pipeline. This architecture processes
    both API networks concurrently.
    """
    # Defensive User-Agent declarations to prevent APIs from flagging requests as bot traffic
    custom_headers = {
        'User-Agent': 'Book_recommender/1.0 (your-email@example.com)'
    }

    # Use a single shared ClientSession pool instead of initializing new connections per row
    async with aiohttp.ClientSession(headers=custom_headers) as session:
        # Generate list comprehensions tracking lazy asynchronous promises
        tasks_openlib = [get_from_openlib_api(isbn, session) for isbn in isbns_openlib]
        tasks_google = [get_from_google_api(isbn, session) for isbn in isbns_google]

        # Dual-Layer Concurrency: Execute both task arrays simultaneously.
        # Fallback to an empty array step if either list has no items.
        results = await asyncio.gather(
            asyncio.gather(*tasks_openlib) if tasks_openlib else asyncio.sleep(0, result=[]),
            asyncio.gather(*tasks_google) if tasks_google else asyncio.sleep(0, result=[]),
        )
    return results


def update_columns(df,
                   isbn_column="isbn13",
                   authors_column = "authors",
                   published_year_column = "published_year",
                   thumbnail_column="thumbnail",
                   num_pages_column="num_pages",
                   description_column="description"):
    """
    Synchronous entry point that interfaces with Pandas to orchestrate the enrichment pipeline.

    1. Scans the catalog using boolean masks to locate rows containing missing records (NaN).
    2. Collects the relevant ISBNs and feeds them into the asynchronous event loop.
    3. Reconstructs the raw outputs back into indexed DataFrames.
    4. Performs an in-place localized backfill (`.loc`) to update the master dataset.
    """
    # Generate structural masks tracking missing rows across target columns
    mask_openlib_conditions = (df[authors_column].isna() |
                               df[published_year_column].isna() |
                               df[thumbnail_column].isna() |
                               df[num_pages_column].isna()
                               )

    mask_google_conditions = (df[description_column].isna() |
                              df[thumbnail_column].isna()
                              )

    # Isolate missing entries into simple, iterable ISBN target arrays
    isbns_openlib = df.loc[mask_openlib_conditions, isbn_column].tolist()
    isbns_google = df.loc[mask_google_conditions, isbn_column].tolist()

    # Launch the main event loop blocking system to run all network requests to completion
    results_openlib, results_google = asyncio.run(fetch_all_tasks(isbns_openlib,isbns_google))

    # ── PHASE 1: Re-align OpenLibrary Outputs ─────────────────────────────────
    # Convert raw list tuples back into a DataFrame, binding the original DataFrame index
    # array to align data alignments perfectly.
    unpacked_openlib = pd.DataFrame(
    results_openlib,
    index=df[mask_openlib_conditions].index,
    columns=[authors_column, published_year_column, thumbnail_column, num_pages_column]
    )

    # Cast text numbers to nullable integer layouts to protect NaN states
    unpacked_openlib[published_year_column] = pd.to_numeric(unpacked_openlib[published_year_column], errors='coerce').astype('Int64')
    unpacked_openlib[num_pages_column] = pd.to_numeric(unpacked_openlib[num_pages_column], errors='coerce').astype('Int64')

    # Targeted Update: Safe fill back data properties onto original NaN cell coordinate spaces
    for col in [authors_column, published_year_column, thumbnail_column, num_pages_column]:
        df.loc[df[col].isna(), col] = unpacked_openlib[col]

    # ── PHASE 2: Re-align Google Books Outputs ────────────────────────────────
    unpacked_google = pd.DataFrame(
    results_google,
    index=df[mask_google_conditions].index,
    columns=[description_column, thumbnail_column]
    )

    for col in [description_column, thumbnail_column]:
        df.loc[df[col].isna(), col] = unpacked_google[col]

    return df

#books = update_columns(books)
import base64
import os
from io import BytesIO
import gradio as gr
from huggingface_hub import InferenceClient
import pandas as pd
from PIL import Image
from dotenv import load_dotenv

# Import the recommendation logic from your local query processor
from query import get_final_recommendations

# Initialize environment configurations (.env parameters)
load_dotenv()

# Set up clean system file-paths to ingest data independent of the current working directory
target_path = os.path.join(os.getcwd(), "data")
file_path = os.path.join(target_path, "books.csv")
books = pd.read_csv(file_path)

# Initialize the Hugging Face Serverless Inference client connection wrapper
_hf_client = InferenceClient(
    provider="hf-inference",
    token=os.getenv("HUGGINGFACE_API"),
)


# ── CORE UTILITY FUNCTIONS ──────────────────────────────────────────────────

def generate_book_cover(title: str, author: str) -> str:
    """ Generates a synthetic book cover image using a text-to-image AI model.

    Args:
        title (str): Title of the book.
        author (str): Author of the book.

    Returns:
        str: A base64-encoded PNG Data URI string.
    """
    # 1. Structure a descriptive text prompt for the diffusion model
    prompt = f"Book cover for {title} by {author}"

    # 2. Call the Hugging Face serverless client to run text-to-image inference
    image = _hf_client.text_to_image(prompt, model="black-forest-labs/FLUX.1-schnell")

    # 3. Open an in-memory byte buffer to manipulate binary imagery without disk usage
    buffered = BytesIO()

    # 4. Save the PIL Image object directly into our byte buffer as a compressed PNG
    image.save(buffered, format="PNG")

    # 5. Extract the raw bytes from the buffer memory space
    img_bytes = buffered.getvalue()

    # 6. Encode the binary data to ASCII Base64 bytes, then decode to a pure UTF-8 string
    b64_string = base64.b64encode(img_bytes).decode("utf-8")

    # 7. Prepend standard browser schema metadata so it renders as an image asset
    return f"data:image/png;base64,{b64_string}"


def fill_missing_thumbnails(df: pd.DataFrame):
    """ Scans a book DataFrame and generates placeholder/AI covers for rows missing thumbnails.

    Modifies the provided DataFrame in-place.

    Args:
        df (pd.DataFrame): The slice of recommended books returned from the search engine.
    """
    # 1. Isolate row indices where the 'thumbnail' column value is null/NaN
    for index in df.index[df["thumbnail"].isna()]:
        title = df.at[index, "title"]
        author = df.at[index, "authors"]

        try:
            # 2. Attempt to generate an AI image string and insert it directly into the dataframe cell
            df.at[index, "thumbnail"] = generate_book_cover(title, author)
        except Exception:
            # 3. Fallback safely to a web placeholder if the AI generation endpoint fails
            df.at[index, "thumbnail"] = "https://via.placeholder.com/170x240/131520/ffffff?text=No+Cover"


def process_recommendation(query: str, top_search: int, display_count: int) -> str:
    try:
        recommended_books = get_final_recommendations(query, int(top_search), int(display_count))
        fill_missing_thumbnails(recommended_books)
        return books_to_html(recommended_books)

    except Exception as e:
        if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
            return """
            <div style="
                margin: 3rem auto; max-width: 500px; padding: 28px 32px;
                background: #0d0f17; border: 1px solid #f97316;
                border-radius: 12px; text-align: center;
            ">
                <p style="color:#f97316; font-size:1rem; margin:0;">
                    Token limit reached — please try again after some time.
                </p>
            </div>
            """
        raise


# ── FRONTEND STYLESHEETS & INTERACTIVE CONFIGURATIONS ───────────────────────

GRADIO_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,200..800;1,6..72,200..800&display=swap');

body, .gradio-container {
  background-color: #0b1326 !important;
  color: #dae2fd !important;
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}
.gradio-container .block, .gradio-container .form,
.gradio-container .row,  .gradio-container .column,
.gradio-container .padded, .gradio-container .form .g-container {
  background: transparent !important; border: none !important;
  box-shadow: none !important; padding: 0 !important;
  margin: 0 !important; width: 100% !important; max-width: none !important;
}
.main-layout   { max-width: 680px !important; margin: 0 auto !important; padding: 6rem 1rem 1rem !important; }
.center-content { display: flex !important; flex-direction: column !important; align-items: center !important; text-align: center !important; width: 100% !important; }
.title-text h1  {
  font-family: 'Newsreader', serif !important;
  color: #dae2fd !important;
  font-size: 2.5rem !important;
  font-weight: 700 !important;
  letter-spacing: -.02em;
  margin: 0 0 2.2rem !important;
}
.title-text h1 span { color: #adc6ff !important; }
.custom-input   { width: 100% !important; margin-bottom: 1.4rem !important; }
.custom-input textarea {
  background: #131b2e !important;
  border: 1px solid rgba(66, 71, 84, 0.3) !important;
  border-radius: 8px !important;
  color: #dae2fd !important;
  padding: 1.2rem !important;
  font-size: 1rem !important;
  width: 100% !important;
  transition: all 0.3s ease !important;
  overflow: hidden !important;
  resize: none !important;
}
.custom-input textarea:focus {
  border-color: #adc6ff !important;
  box-shadow: 0 0 0 2px rgba(173, 198, 255, 0.2) !important;
  outline: none !important;
}
.custom-input textarea::placeholder { color: #7983a3 !important; }

/* ── Slider container ── */
.custom-slider-group {
  width: 100% !important;
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  padding: 0 !important;
  margin: 0 !important;
}

/* ── Slider track ── */
.custom-slider-group input[type=range] {
  -webkit-appearance: none !important;
  appearance: none !important;
  height: 4px !important;
  border-radius: 2px !important;
  background: linear-gradient(to right, #f97316, #3b4fd8) !important;
  outline: none !important;
  width: 100% !important;
  cursor: pointer !important;
  display: block !important;
}

/* ── Slider thumb – webkit ── */
.custom-slider-group input[type=range]::-webkit-slider-thumb {
  -webkit-appearance: none !important;
  appearance: none !important;
  width: 20px !important;
  height: 20px !important;
  border-radius: 50% !important;
  background: #f97316 !important;
  cursor: pointer !important;
  border: 3px solid #1a1f35 !important;
  box-shadow: 0 0 0 2px #f97316 !important;
}

/* ── Slider thumb – Firefox ── */
.custom-slider-group input[type=range]::-moz-range-thumb {
  width: 20px !important;
  height: 20px !important;
  border-radius: 50% !important;
  background: #f97316 !important;
  cursor: pointer !important;
  border: 3px solid #1a1f35 !important;
  box-shadow: 0 0 0 2px #f97316 !important;
}

/* ── Tick row ── */
.custom-slider-group .tick-row,
.gradio-container .custom-slider-group .tick-row {
  display: flex !important;
  flex-direction: row !important;
  flex-wrap: nowrap !important;
  justify-content: space-between !important;
  align-items: center !important;
  width: 100% !important;
  box-sizing: border-box !important;
  color: #4a5280 !important;
  font-size: 0.7rem !important;
  margin-top: 6px !important;
  padding: 0 !important;
  background: transparent !important;
  border: none !important;
  gap: 0 !important;
}

.custom-slider-group .tick-row span,
.gradio-container .custom-slider-group .tick-row span {
  flex: 1 !important;
  text-align: center !important;
  white-space: nowrap !important;
  display: inline !important;
  color: #4a5280 !important;
  font-size: 0.7rem !important;
}

.custom-slider-group .tick-row span:first-child { text-align: left !important; }
.custom-slider-group .tick-row span:last-child  { text-align: right !important; }

.button-row {
  display: flex !important;
  justify-content: center !important;
  width: 100% !important;
  margin-top: 1.6rem !important;
}
.action-btn {
  background: #131b2e !important;
  border: 1px solid rgba(66, 71, 84, 0.2) !important;
  color: #ffb95f !important;
  border-radius: 8px !important;
  padding: .75rem 2.5rem !important;
  font-size: .9rem !important;
  font-weight: 600 !important;
  cursor: pointer !important;
  transition: all .2s ease !important;
  min-width: 220px !important;
  text-transform: uppercase !important;
  letter-spacing: 0.05em !important;
}
.action-btn:hover {
  background: #2d3449 !important;
  border-color: #ffb95f !important;
}
.full-width-results {
  width: 100% !important;
  max-width: 1200px !important;
  margin: 3.5rem auto 0 !important;
}

@media (max-width: 640px) {
  .slider-row-container { flex-direction: column !important; gap: 1.5rem !important; }
}
"""

CARD_CSS = """
<style>
  .recommendations-section {
    background: transparent;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    color: #fff;
    width: 100%;
  }
  .section-header-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 12px;
    padding: 0 4px;
  }
  .section-title { font-size: 1.35rem; font-weight: 700; color: #ffffff; margin: 0; }
  .section-divider { border: none; height: 1px; background: #1f2335; margin: 0 0 24px 0; }
  .books-grid {
    display: flex; flex-wrap: wrap; gap: 24px 20px;
    padding: 4px; justify-content: flex-start;
  }
  .modal-state-toggle { display: none !important; }
  .book-card {
    flex: 0 1 calc(20% - 16px); min-width: 180px; max-width: 210px;
    display: flex; flex-direction: column; background: transparent;
    border-radius: 8px; box-sizing: border-box; cursor: pointer;
    position: relative; padding: 10px; margin: -10px;
    transition: transform .2s ease, background-color .2s ease;
  }
  .book-card:hover { transform: translateY(-4px); background-color: #11131e; }
  .book-cover {
    display: block; width: 100%; height: 270px; object-fit: cover !important;
    border-radius: 6px; margin-bottom: 12px; box-shadow: 0 4px 12px rgba(0,0,0,0.3);
  }
  .book-info { display: flex; flex-direction: column; gap: 4px; min-height: 76px; }
  .book-title {
    font-size: 14px; font-weight: 600; color: #fff; margin: 0;
    display: -webkit-box; -webkit-line-clamp: 1; -webkit-box-orient: vertical;
    overflow: hidden; line-height: 1.3;
  }
  .book-author {
    font-size: 12px; color: #7983a3; margin: 0;
    display: -webkit-box; -webkit-line-clamp: 1; -webkit-box-orient: vertical; overflow: hidden;
  }
  .book-meta {
    display: flex; flex-direction: row; flex-wrap: wrap; gap: 4px; margin-top: 4px;
    opacity: 0; transform: translateY(2px);
    transition: opacity 0.2s cubic-bezier(0.4, 0, 0.2, 1), transform 0.2s cubic-bezier(0.4, 0, 0.2, 1);
  }
  .book-card:hover .book-meta { opacity: 1; transform: translateY(0); }
  .meta-pill {
    font-size: 10px; padding: 2px 6px; background: #1a1d29;
    border-radius: 4px; border: 1px solid #2e334d; color: #94a3b8; white-space: nowrap;
  }
  .app-footer {
    text-align: center; color: #4b5563; font-size: 0.75rem;
    margin-top: 5rem; padding: 2rem 0;
    border-top: 1px solid #11131e; width: 100%;
  }
  .book-modal-overlay {
    display: none; position: fixed; top: 0; left: 0; width: 100%; height: 100%;
    background: rgba(4, 5, 9, 0.85); z-index: 99999;
    justify-content: center; align-items: center; padding: 24px;
    backdrop-filter: blur(6px); box-sizing: border-box;
  }
  .modal-state-toggle:checked + .book-card + .book-modal-overlay { display: flex; }
  .book-modal-content {
    background: #0d0f17; border: 1px solid #1f2335; border-radius: 12px;
    width: 100%; max-width: 680px; position: relative; padding: 32px;
    box-sizing: border-box; box-shadow: 0 20px 40px rgba(0,0,0,0.6);
    animation: modalFadeIn 0.2s ease-out;
  }
  @keyframes modalFadeIn { from { opacity: 0; transform: scale(0.96); } to { opacity: 1; transform: scale(1); } }
  .book-modal-close {
    position: absolute; top: 20px; right: 20px; width: 28px; height: 28px;
    background: #1a1d29; border: 1px solid #2e334d; color: #94a3b8;
    border-radius: 50%; display: flex; align-items: center; justify-content: center;
    font-size: 16px; cursor: pointer; transition: background 0.2s;
  }
  .book-modal-close:hover { background: #25293a; color: #fff; }
  .book-modal-body { display: flex; gap: 32px; align-items: flex-start; }
  .modal-left { flex: 0 0 200px; }
  .modal-cover { width: 100%; height: 290px; object-fit: cover; border-radius: 6px; box-shadow: 0 8px 20px rgba(0,0,0,0.4); }
  .modal-right { flex: 1; display: flex; flex-direction: column; }
  .modal-title { font-size: 1.8rem; font-weight: 700; color: #fff; margin: 0 0 6px 0; line-height: 1.2; }
  .modal-author { font-size: 0.95rem; color: #60a5fa; margin: 0 0 24px 0; font-weight: 500; }
  .modal-stats { display: flex; gap: 24px; margin-bottom: 24px; padding-bottom: 16px; border-bottom: 1px solid #1f2335; }
  .stat-item { display: flex; flex-direction: column; align-items: flex-start; }
  .stat-val { font-size: 1.2rem; font-weight: 700; color: #ffffff; }
  .stat-lbl { font-size: 0.65rem; color: #64748b; font-weight: 600; letter-spacing: 0.05em; margin-top: 2px; }
  .modal-section-title { font-size: 0.95rem; font-weight: 600; color: #ffffff; margin: 0 0 10px 0; }
  .modal-summary { font-size: 0.88rem; line-height: 1.6; color: #94a3b8; margin: 0; font-style: italic; }
  @media (max-width: 1024px) { .book-card { flex: 0 1 calc(33.33% - 14px); margin: -6px; padding: 6px; } }
  @media (max-width: 768px) {
    .book-modal-body { flex-direction: column; align-items: center; }
    .modal-left { flex: 0 0 auto; width: 160px; }
    .book-modal-content { padding: 24px; margin: 12px; }
  }
  @media (max-width: 640px) { .book-card { flex: 0 1 calc(50% - 10px); } }
</style>
"""


# ── COMPONENT BUILDERS (MARKUP & DESIGN ENGINE) ──────────────────────────────

def _render_card(row: pd.Series, index: int) -> str:
    """ Compiles a single book data row into an isolated HTML component block.

    Uses an advanced CSS-only architecture ('Checkbox Hack') to trigger interactive modal viewports
    without utilizing custom client-side JavaScript injections.

    Args:
        row (pd.Series): Named series containing a data row for one matching book asset.
        index (int): Auto-incremented sequence count ensuring structural HTML elements possess distinct IDs.

    Returns:
        str: Component string containing input triggers, styled card layouts, and hidden interactive modals.
    """
    # 1. Extract values cleanly while defining bulletproof system fallbacks for missing data
    pub_year = str(int(row.published_year)) if pd.notna(row.get("published_year")) else "N/A"
    category = row.get("category", "Fiction")
    sub_cat = row.get("sub_categories", "General")
    pages = str(row.get("pages", "487"))
    reviews = str(row.get("reviews", "12k"))
    rating = str(row.get("rating", "4.8"))
    summary = str(row.get("description", row.get("summary", "No plot summary available for this catalog entry.")))

    # 2. Formulate a unique DOM structural key id to maintain state control per item card
    unique_id = f"book-trigger-{index}"

    # 3. Produce explicit structure linking labels directly to actionable inputs
    return (
        f'<input type="checkbox" id="{unique_id}" class="modal-state-toggle">'
        f'<label class="book-card" for="{unique_id}">'
        f'  <img src="{row.thumbnail}" alt="{row.title}" class="book-cover">'
        f'  <div class="book-info">'
        f'    <h3 class="book-title" title="{row.title}">{row.title}</h3>'
        f'    <p class="book-author">by {row.authors}</p>'
        f'    <div class="book-meta">'
        f'      <span class="meta-pill">{pub_year}</span>'
        f'      <span class="meta-pill">{category}</span>'
        f'      <span class="meta-pill">{sub_cat}</span>'
        f'    </div>'
        f'  </div>'
        f'</label>'
        f'<div class="book-modal-overlay">'
        f'  <div class="book-modal-content">'
        f'    <label for="{unique_id}" class="book-modal-close">&times;</label>'
        f'    <div class="book-modal-body">'
        f'      <div class="modal-left"><img src="{row.thumbnail}" alt="{row.title}" class="modal-cover"></div>'
        f'      <div class="modal-right">'
        f'        <h2 class="modal-title">{row.title}</h2>'
        f'        <p class="modal-author">{row.authors}</p>'
        f'        <div class="modal-stats">'
        f'          <div class="stat-item"><span class="stat-val">{pages}</span><span class="stat-lbl">PAGES</span></div>'
        f'          <div class="stat-item"><span class="stat-val">{reviews}</span><span class="stat-lbl">REVIEWS</span></div>'
        f'          <div class="stat-item"><span class="stat-val">{rating}</span><span class="stat-lbl">RATINGS</span></div>'
        f'        </div>'
        f'        <h3 class="modal-section-title">Plot Summary</h3>'
        f'        <p class="modal-summary">{summary}</p>'
        f'      </div>'
        f'    </div>'
        f'  </div>'
        f'</div>'
    )


def books_to_html(df: pd.DataFrame) -> str:
    """ Assembles all generated item card components into a master layout grid wrapper.

    Args:
        df (pd.DataFrame): The finalized DataFrame of search results.

    Returns:
        str: Consolidated HTML text injected with component stylesheet configurations.
    """
    # 1. Handle empty search states elegantly with a friendly message
    if df.empty:
        body = '<div style="color:#64748b;text-align:center;width:100%;padding:40px">No books found matching your discovery parameters.</div>'
    else:
        # 2. Iterate through every available record to generate cards, joining them with clean line breaks
        body = "\n".join(_render_card(row, idx) for idx, row in df.iterrows())

    # 3. Concatenate style templates with parent structural wrappers and content blocks
    return (
            CARD_CSS
            + '<div class="recommendations-section">'
            + '  <div class="section-header-row"><h2 class="section-title">Recommended For You</h2></div>'
            + '  <hr class="section-divider">'
            + '  <div class="books-grid">' + body + '  </div>'
            + '  <div class="app-footer">© 2026 Lumina Literary System. All rights reserved.</div>'
            + '</div>'
    )


# ── FRONTEND GRAPHICAL USER INTERFACE LAYOUT (GRADIO BLOCKS) ────────────────

with gr.Blocks() as app:
    # Top Level Structural Container: Centers input elements within specified viewport boundaries
    with gr.Column(elem_classes="main-layout center-content"):
        gr.Markdown(
            "# Discover your next <span>great story</span>",
            elem_classes="title-text",
        )
        query = gr.Textbox(
            placeholder="Type a book title, author, or genre you love...",
            show_label=False,
            lines=1,
            elem_classes="custom-input",
        )

        # Hidden variables serving as target references to route data values from custom HTML sliders
        search_hidden = gr.Number(value=20, visible=False, elem_id="search-hidden")
        display_hidden = gr.Number(value=5, visible=False, elem_id="display-hidden")

        # Custom HTML Sliders: Dispatches selected metrics to hidden input boxes using native DOM input event listeners
        gr.HTML("""
        <div class="custom-slider-group" style="margin-bottom: 2rem;">
            <label style="display:flex; justify-content:space-between; margin-bottom: 10px;">
                <span style="font-family:'Newsreader'; color:#7983a3; text-transform:uppercase; font-size:0.75rem;">Books to search</span>
                <span id="search-val" style="color:#f97316; font-weight:700;">20</span>
            </label>
            <input type="range" min="10" max="100" step="10" value="20"
                   oninput="document.getElementById('search-val').innerText=this.value;
                            document.getElementById('search-hidden').value=this.value;
                            document.getElementById('search-hidden').dispatchEvent(new Event('input'));">
            <div class="tick-row">
                <span>10</span><span>20</span><span>30</span><span>40</span><span>50</span>
                <span>60</span><span>70</span><span>80</span><span>90</span><span>100</span>
            </div>
        </div>

        <div class="custom-slider-group" style="margin-bottom: 2rem;">
            <label style="display:flex; justify-content:space-between; margin-bottom: 10px;">
                <span style="font-family:'Newsreader'; color:#7983a3; text-transform:uppercase; font-size:0.75rem;">Books to display</span>
                <span id="display-val" style="color:#f97316; font-weight:700;">5</span>
            </label>
            <input type="range" min="1" max="15" step="1" value="5"
                   oninput="document.getElementById('display-val').innerText=this.value;
                            document.getElementById('display-hidden').value=this.value;
                            document.getElementById('display-hidden').dispatchEvent(new Event('input'));">
            <div class="tick-row">
                <span>1</span><span>2</span><span>3</span><span>4</span><span>5</span>
                <span>6</span><span>7</span><span>8</span><span>9</span><span>10</span>
                <span>11</span><span>12</span><span>13</span><span>14</span><span>15</span>
            </div>
        </div>
        """)

        with gr.Row(elem_classes="button-row"):
            search_btn = gr.Button("Get Recommendations", elem_classes="action-btn")

    # Separated full-width element block designated to display recommended results outside input layout boundaries
    with gr.Column(elem_classes="full-width-results"):
        books_display = gr.HTML()

    # Register click event listeners to execute search pipelines upon button activation
    search_btn.click(
        fn=process_recommendation,
        inputs=[query, search_hidden, display_hidden],
        outputs=[books_display],
    )

# Bootstrap server orchestration passing application style parameters
if __name__ == "__main__":
    app.launch(css=GRADIO_CSS)
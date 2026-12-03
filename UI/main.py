import os
import re
import sys
import time
import html

import streamlit as st

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

from Logic import utils
from Logic.preprocess import Preprocessor
from Logic.snippet import Snippet

st.set_page_config(page_title="KETAB | Editorial Search", page_icon="📚", layout="wide")


def inject_theme(dark_mode: bool):
    """Inject global CSS based on the selected theme."""
    if dark_mode:
        palette = {
            "bg1": "#12151a",
            "bg2": "#1a1f27",
            "bg3": "#202733",
            "panel": "rgba(28, 34, 43, 0.88)",
            "panel_soft": "#212a36",
            "ink": "#edf1f7",
            "muted": "#b4becf",
            "line": "#334154",
            "gold1": "#9b7a4f",
            "gold2": "#c5a273",
            "highlight1": "#d5b37b",
            "highlight2": "#bd965f",
            "snippet_bg": "rgba(34, 42, 54, 0.85)",
            "snippet_line": "#3a4a60",
            "pill_bg": "#2c3544",
            "pill_fg": "#e5ecf7",
            "pill_line": "#465870",
            "card_shadow": "rgba(0, 0, 0, 0.35)",
            "btn_shadow": "rgba(0, 0, 0, 0.4)",
        }
    else:
        palette = {
            "bg1": "#f0e8dc",
            "bg2": "#ece1d3",
            "bg3": "#e7dac9",
            "panel": "rgba(255, 251, 246, 0.94)",
            "panel_soft": "#f8f3ea",
            "ink": "#1f1c18",
            "muted": "#5d554c",
            "line": "#cdbda9",
            "gold1": "#7d6039",
            "gold2": "#b48a52",
            "highlight1": "#f2cf92",
            "highlight2": "#dfb572",
            "snippet_bg": "rgba(252, 246, 237, 0.96)",
            "snippet_line": "#decdb7",
            "pill_bg": "#ece1d1",
            "pill_fg": "#47382a",
            "pill_line": "#d7c3a7",
            "card_shadow": "rgba(57, 41, 26, 0.12)",
            "btn_shadow": "rgba(80, 56, 28, 0.28)",
        }

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@500;600;700&family=Source+Sans+3:wght@400;500;600;700&display=swap');

        :root {{
            --ink: {palette['ink']};
            --muted: {palette['muted']};
            --line: {palette['line']};
            --panel: {palette['panel']};
            --panel-soft: {palette['panel_soft']};
            --gold1: {palette['gold1']};
            --gold2: {palette['gold2']};
            --highlight1: {palette['highlight1']};
            --highlight2: {palette['highlight2']};
            --snippet-bg: {palette['snippet_bg']};
            --snippet-line: {palette['snippet_line']};
            --pill-bg: {palette['pill_bg']};
            --pill-fg: {palette['pill_fg']};
            --pill-line: {palette['pill_line']};
        }}

        html, body, [class*="css"] {{
            font-family: 'Source Sans 3', sans-serif;
            color: var(--ink);
        }}

        [data-testid="stAppViewContainer"] {{
            background:
                radial-gradient(circle at 8% 0%, {palette['bg1']} 0%, transparent 40%),
                radial-gradient(circle at 90% 8%, {palette['bg2']} 0%, transparent 38%),
                linear-gradient(160deg, {palette['bg1']} 0%, {palette['bg2']} 55%, {palette['bg3']} 100%);
        }}

        [data-testid="stHeader"] {{
            background: transparent;
        }}

        [data-testid="stMainBlockContainer"] {{
            max-width: 1120px;
            padding-top: 1.2rem;
            padding-bottom: 2rem;
        }}

        .hero-wrap {{
            margin-bottom: 0.8rem;
            animation: fadeUp 650ms ease forwards;
        }}

        .hero-kicker {{
            letter-spacing: 0.16em;
            text-transform: uppercase;
            color: var(--muted);
            font-size: 0.75rem;
            font-weight: 700;
            margin-bottom: 0.35rem;
        }}

        .hero-title {{
            font-family: 'Playfair Display', serif;
            font-size: clamp(2rem, 4.8vw, 3.6rem);
            line-height: 1.02;
            letter-spacing: 0.02em;
            color: var(--ink);
            margin: 0;
        }}

        .hero-subtitle {{
            color: var(--muted);
            font-size: 1.04rem;
            max-width: 760px;
            margin-top: 0.5rem;
            margin-bottom: 1rem;
        }}

        .stat-card {{
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 14px;
            padding: 0.8rem 1rem 0.7rem;
            box-shadow: 0 10px 20px {palette['card_shadow']};
            animation: fadeUp 760ms ease forwards;
        }}

        .stat-label {{
            color: var(--muted);
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            font-weight: 700;
        }}

        .stat-value {{
            font-family: 'Playfair Display', serif;
            font-size: 1.25rem;
            color: var(--ink);
            margin-top: 0.1rem;
        }}

        [data-testid="stTextInput"] > div > div,
        [data-testid="stNumberInput"] > div > div,
        [data-testid="stSelectbox"] > div > div,
        [data-testid="stExpander"] {{
            border-color: var(--line) !important;
        }}

        [data-testid="stTextInput"] input,
        [data-testid="stNumberInput"] input,
        [data-testid="stSelectbox"] [data-baseweb="select"] {{
            background-color: var(--panel-soft) !important;
            color: var(--ink) !important;
            border-radius: 12px;
        }}

        [data-testid="stTextInput"] input::placeholder {{
            color: var(--muted) !important;
            opacity: 0.9;
        }}

        [data-baseweb="select"] *,
        [role="listbox"],
        [role="option"] {{
            color: var(--ink) !important;
        }}

        [role="listbox"] {{
            background: var(--panel-soft) !important;
            border: 1px solid var(--line) !important;
        }}

        [role="option"] {{
            background: transparent !important;
        }}

        [role="option"][aria-selected="true"] {{
            background: rgba(180, 138, 82, 0.25) !important;
        }}

        .stSlider [data-baseweb="slider"] * {{
            color: var(--ink) !important;
        }}

        [data-testid="stButton"] > button {{
            background: linear-gradient(135deg, var(--gold1) 0%, var(--gold2) 100%);
            border: 1px solid var(--gold1);
            border-radius: 12px;
            color: #fffaf2;
            font-weight: 700;
            letter-spacing: 0.03em;
            box-shadow: 0 10px 18px {palette['btn_shadow']};
            transition: transform 180ms ease, box-shadow 180ms ease;
        }}

        [data-testid="stButton"] > button:hover {{
            transform: translateY(-1px);
        }}

        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li,
        [data-testid="stMarkdownContainer"] h1,
        [data-testid="stMarkdownContainer"] h2,
        [data-testid="stMarkdownContainer"] h3 {{
            color: var(--ink);
        }}

        .result-head {{
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            gap: 0.8rem;
            margin-bottom: 0.34rem;
        }}

        .result-score {{
            background: linear-gradient(135deg, var(--gold1) 0%, var(--gold2) 100%);
            border: 1px solid var(--gold1);
            color: #fffaf2;
            padding: 0.25rem 0.62rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.78rem;
            white-space: nowrap;
        }}

        .result-author {{
            color: var(--muted);
            margin-bottom: 0.35rem;
        }}

        .book-card {{
            display: grid;
            grid-template-columns: 28px 1fr;
            border: 1px solid var(--line);
            border-radius: 12px;
            background: var(--panel);
            box-shadow: 0 10px 20px {palette['card_shadow']};
            overflow: hidden;
            margin-bottom: 0.35rem;
        }}

        .book-spine {{
            background: linear-gradient(180deg, var(--gold1) 0%, var(--gold2) 100%);
            border-right: 1px solid var(--line);
            display: flex;
            align-items: center;
            justify-content: center;
            writing-mode: vertical-rl;
            text-orientation: mixed;
            letter-spacing: 0.08em;
            font-size: 0.65rem;
            font-weight: 700;
            color: #fffaf2;
            padding: 0.45rem 0.2rem;
            min-height: 132px;
        }}

        .book-body {{
            padding: 0.74rem 0.86rem 0.8rem;
        }}

        .book-title {{
            font-family: 'Playfair Display', serif;
            font-size: 1.25rem;
            line-height: 1.15;
            margin-bottom: 0.25rem;
            color: var(--ink);
        }}

        .snippet-box {{
            background: var(--snippet-bg);
            border: 1px solid var(--snippet-line);
            border-radius: 10px;
            padding: 0.7rem 0.8rem;
            margin-top: 0.28rem;
            margin-bottom: 0.32rem;
            color: var(--ink);
        }}

        .highlight {{
            background: linear-gradient(180deg, var(--highlight1) 0%, var(--highlight2) 100%);
            color: #1f1810;
            padding: 0px 4px;
            border-radius: 4px;
            font-weight: 700;
        }}

        .genre-pill {{
            display: inline-block;
            background-color: var(--pill-bg);
            color: var(--pill-fg);
            border: 1px solid var(--pill-line);
            padding: 3px 10px;
            border-radius: 16px;
            margin-right: 6px;
            margin-bottom: 6px;
            font-size: 0.82em;
            font-weight: 600;
        }}

        .developer-text {{
            color: var(--muted);
            font-size: 0.92em;
            margin-top: -8px;
            margin-bottom: 10px;
        }}

        .theme-title {{
            color: var(--muted);
            font-size: 0.74rem;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            font-weight: 700;
            margin-top: 0.15rem;
            margin-bottom: 0.15rem;
            text-align: right;
        }}

        [data-testid="stRadio"] > div {{
            flex-direction: row;
            justify-content: flex-end;
        }}

        [data-testid="stRadio"] label {{
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 999px;
            padding: 0.26rem 0.68rem;
            margin-right: 0.42rem;
        }}

        [data-testid="stRadio"] label p {{
            color: var(--ink) !important;
            font-size: 0.84rem;
            font-weight: 700;
        }}

        [data-testid="stRadio"] input:checked + div {{
            background: linear-gradient(135deg, var(--gold1) 0%, var(--gold2) 100%);
            border-radius: 999px;
            padding-left: 0.34rem;
            padding-right: 0.34rem;
        }}

        [data-testid="stRadio"] input:checked + div p {{
            color: #fffaf2 !important;
        }}

        @keyframes fadeUp {{
            from {{ opacity: 0; transform: translateY(8px); }}
            to   {{ opacity: 1; transform: translateY(0); }}
        }}

        @media (max-width: 768px) {{
            [data-testid="stMainBlockContainer"] {{
                padding-top: 1rem;
                padding-left: 0.85rem;
                padding-right: 0.85rem;
            }}

            .hero-subtitle {{
                font-size: 0.98rem;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False
if "theme_mode" not in st.session_state:
    st.session_state.theme_mode = "Light"


@st.cache_resource
def load_nlp_tools():
    """Create and cache NLP helpers used by the UI."""
    preprocessor = Preprocessor()
    snippet_obj = Snippet(
        number_of_words_on_each_side=5,
        normalize_function=preprocessor.normalize,
        remove_stopword_function=preprocessor.remove_stopwords,
    )
    return snippet_obj


snippet_obj = load_nlp_tools()


def get_highlighted_texts(description, query):
    """Return snippet and description text with query hits highlighted."""
    if isinstance(description, list):
        description = " ".join(description)

    snippet, _ = snippet_obj.find_snippet(description, query)
    highlighted_snippet, highlighted_description = snippet, description

    if "***" in snippet:
        words = snippet.split()
        for current_word in words:
            if current_word.startswith("***") and current_word.endswith("***"):
                clean_word = current_word[3:-3]
                highlight_html = f"<span class='highlight'>{clean_word}</span>"
                highlighted_snippet = highlighted_snippet.replace(current_word, highlight_html)
                highlighted_description = re.sub(
                    rf"(?i)\b{re.escape(clean_word)}\b",
                    highlight_html,
                    highlighted_description,
                )

    return highlighted_snippet, highlighted_description


def display_results(result, search_term, search_time_ms):
    """Render result cards for ranked documents."""
    st.success(f"Search completed in {search_time_ms:.2f} ms")
    if not result:
        st.warning("No results found. Try a broader query or adjust field weights.")
        return

    st.markdown(f"### Curated Results · {len(result)} matches")
    for rank, (doc_id, score) in enumerate(result, start=1):
        info = utils.get_book_by_id(doc_id, utils.books_dataset)
        if info is None:
            try:
                info = utils.get_book_by_id(int(doc_id), utils.books_dataset)
            except ValueError:
                pass

        if not info:
            continue

        with st.container(border=False):
            title = html.escape(info.get("title", "Unknown Title"))
            author = html.escape(info.get("author", "Unknown Author"))
            st.markdown(
                f"""
                <div class="book-card">
                    <div class="book-spine">BOOK {rank:02d}</div>
                    <div class="book-body">
                        <div class="result-head">
                            <div></div>
                            <div class="result-score">Relevance {score:.3f}</div>
                        </div>
                        <div class="book-title">{title}</div>
                        <div class='result-author'>By {author}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            description = info.get("description", "")
            snippet, full_description = get_highlighted_texts(description, search_term)
            st.markdown(f"<div class='snippet-box'>... {snippet} ...</div>", unsafe_allow_html=True)

            with st.expander("Open Full Description & Metadata"):
                st.markdown("**Description**")
                st.markdown(full_description, unsafe_allow_html=True)
                st.divider()
                meta_col1, meta_col2 = st.columns(2)
                with meta_col1:
                    if chars := info.get("characters", []):
                        st.markdown(f"**Characters:** {', '.join(chars)}")
                with meta_col2:
                    if genres := info.get("genres", []):
                        genres_html = "".join([f"<span class='genre-pill'>{g}</span>" for g in genres])
                        st.markdown(f"**Genres:**<br>{genres_html}", unsafe_allow_html=True)


def main():
    """Run the Streamlit search interface."""
    top_left, top_right = st.columns([4.6, 1.4])
    with top_right:
        st.markdown('<div class="theme-title">Theme</div>', unsafe_allow_html=True)
        selected_mode = st.radio(
            "Theme",
            options=["Light", "Dark"],
            index=0 if st.session_state.theme_mode == "Light" else 1,
            horizontal=True,
            label_visibility="collapsed",
        )
        st.session_state.theme_mode = selected_mode
        st.session_state.dark_mode = selected_mode == "Dark"

    inject_theme(st.session_state.dark_mode)

    with top_left:
        st.markdown(
            """
            <div class="hero-wrap">
                <div class="hero-kicker">Modern Information Retrieval</div>
                <h1 class="hero-title">KETAB Discovery Engine</h1>
                <p class="hero-subtitle">
                    Discover highly relevant Goodreads entries through curated ranking models,
                    typo-tolerant search, and context-focused snippet extraction.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="developer-text">Developed by MIR Team · Sharif University of Technology</div>',
        unsafe_allow_html=True,
    )

    stat_1, stat_2, stat_3 = st.columns(3)
    with stat_1:
        st.markdown(
            '<div class="stat-card"><div class="stat-label">Collection</div><div class="stat-value">3,000 Books</div></div>',
            unsafe_allow_html=True,
        )
    with stat_2:
        st.markdown(
            '<div class="stat-card"><div class="stat-label">Ranking Models</div><div class="stat-value">VSM · BM25 · LM</div></div>',
            unsafe_allow_html=True,
        )
    with stat_3:
        st.markdown(
            '<div class="stat-card"><div class="stat-label">Correction</div><div class="stat-value">Context-Aware Spelling</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("#### Search Query")
    search_term = st.text_input(
        "Search Term",
        placeholder="Try: harry potter prince, dystopian totalitarian, murder mystery detective...",
        label_visibility="collapsed",
    )

    with st.expander("Advanced Retrieval Controls"):
        col1, col2 = st.columns(2)
        with col1:
            search_max_num = st.number_input("Maximum results", 1, 100, 10, 5)
            search_method = st.selectbox("Scoring method", ("OkapiBM25", "lnc.ltc", "ltn.lnn"))
        with col2:
            weight_characters = st.slider("Characters weight", 0.0, 1.0, 1.0, 0.1)
            weight_genres = st.slider("Genres weight", 0.0, 1.0, 1.0, 0.1)
            weight_description = st.slider("Description weight", 0.0, 1.0, 1.0, 0.1)

    search_weights = [weight_characters, weight_genres, weight_description]

    if st.button("Run Search", type="primary", use_container_width=True):
        if not search_term.strip():
            st.info("Please enter a search query.")
            return

        with st.spinner("Running ranking pipeline..."):
            start_time = time.time()
            result, corrected_query = utils.search(
                search_term,
                search_max_num,
                search_method,
                search_weights,
            )
            end_time = time.time()
            search_time_ms = (end_time - start_time) * 1000

            if corrected_query.lower() != search_term.lower():
                st.warning(f"Did you mean: **{corrected_query}**? Results are shown for corrected query.")

            display_results(result, corrected_query, search_time_ms)


if __name__ == "__main__":
    main()

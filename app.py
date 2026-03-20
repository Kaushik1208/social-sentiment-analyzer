import os
import sys
import datetime
import warnings

import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from predict import is_model_available, predict_with_meta, predict_batch
from analyze import analyze_dataframe, sentiment_summary, confidence_stats, SENTIMENT_EMOJIS

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

MODEL_PATH = "model.pkl"
DATA_PATH  = "data/data.csv"

st.set_page_config(
    page_title="Social Sentiment Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    html, body, [class*="css"] { font-family: 'Segoe UI', sans-serif; }
    section[data-testid="stSidebar"] { background: #0f172a; }
    section[data-testid="stSidebar"] * { color: #e2e8f0 !important; }

    .scard {
        border-radius: 12px; padding: 14px 18px; margin-bottom: 12px;
        border-left: 5px solid; background: #ffffff;
        box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    }
    .scard.positive { border-color: #22c55e; background: #f0fdf4; }
    .scard.negative { border-color: #ef4444; background: #fef2f2; }
    .scard.neutral  { border-color: #94a3b8; background: #f8fafc; }
    .scard.mixed    { border-color: #f59e0b; background: #fffbeb; }

    .slabel {
        display: inline-block; font-size: 11px; font-weight: 700;
        letter-spacing: .8px; text-transform: uppercase;
        padding: 2px 10px; border-radius: 20px; margin-bottom: 8px;
    }
    .slabel.positive { background:#dcfce7; color:#166534; }
    .slabel.negative { background:#fee2e2; color:#991b1b; }
    .slabel.neutral  { background:#e2e8f0; color:#475569; }
    .slabel.mixed    { background:#fef3c7; color:#92400e; }

    .scard .text { font-size: 14px; color: #1e293b; line-height: 1.65; }
    .scard .meta { font-size: 12px; color: #94a3b8; margin-top: 7px; }
    .scard .conf { font-size: 12px; color: #94a3b8; float: right; }

    .statbox {
        border-radius: 12px; padding: 18px 20px; text-align: center;
        background: #ffffff; border: 1px solid #e2e8f0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .statbox .num { font-size: 28px; font-weight: 700; color: #0f172a; }
    .statbox .lbl { font-size: 13px; color: #64748b; margin-top: 2px; }

    .section-title {
        font-size: 13px; font-weight: 600; color: #64748b;
        text-transform: uppercase; letter-spacing: 1px;
        margin: 24px 0 12px;
    }
    footer { visibility: hidden; }
    #MainMenu { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── session state ──────────────────────────────────────────────────────────
if "current_page" not in st.session_state:
    st.session_state.current_page = "home"

model_ok = is_model_available(MODEL_PATH)


# ── helpers ────────────────────────────────────────────────────────────────
def sentiment_card(text, label, confidence=None, meta=""):
    conf_html = f'<span class="conf">{confidence:.0f}% confidence</span>' if confidence else ""
    meta_html = f'<div class="meta">{meta}</div>' if meta else ""
    preview   = str(text)[:240] + ("…" if len(str(text)) > 240 else "")
    emoji     = SENTIMENT_EMOJIS.get(label, "")
    st.markdown(f"""
    <div class="scard {label}">
        {conf_html}
        <span class="slabel {label}">{emoji} {label}</span>
        <div class="text">{preview}</div>
        {meta_html}
    </div>""", unsafe_allow_html=True)


def stat_row(stats: dict):
    cols = st.columns(len(stats))
    for col, (label, value) in zip(cols, stats.items()):
        col.markdown(f"""
        <div class="statbox">
            <div class="num">{value}</div>
            <div class="lbl">{label}</div>
        </div>""", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)


def show_results(df, s):
    """Show sentiment tabs with cards — reused across all platform pages."""
    tab_all, tab_pos, tab_neg, tab_neu, tab_mix = st.tabs([
        f"All  ({len(df)})",
        f"😊 Positive  ({s['counts'].get('positive', 0)})",
        f"😠 Negative  ({s['counts'].get('negative', 0)})",
        f"😐 Neutral   ({s['counts'].get('neutral',  0)})",
        f"🤔 Mixed     ({s['counts'].get('mixed',    0)})",
    ])
    def render(fdf):
        if fdf.empty:
            st.info("No posts in this category.")
            return
        for _, row in fdf.iterrows():
            sentiment_card(row["text"], row["predicted_label"], row.get("confidence"), row.get("_meta", ""))

    with tab_all: render(df)
    with tab_pos: render(df[df["predicted_label"] == "positive"].reset_index(drop=True))
    with tab_neg: render(df[df["predicted_label"] == "negative"].reset_index(drop=True))
    with tab_neu: render(df[df["predicted_label"] == "neutral"].reset_index(drop=True))
    with tab_mix: render(df[df["predicted_label"] == "mixed"].reset_index(drop=True))


def run_sentiment(posts: list) -> pd.DataFrame:
    """Run prediction on a list of post dicts and return enriched DataFrame."""
    df = pd.DataFrame(posts)
    results = predict_batch(df["text"].tolist(), MODEL_PATH)
    df["predicted_label"] = [r["label"]                    for r in results]
    df["confidence"]      = [round(r["confidence"] * 100, 1) for r in results]
    return df


def go_to(page):
    st.session_state.current_page = page
    st.rerun()


def write_env(updates: dict):
    env_path = ".env"
    existing = {}
    if os.path.exists(env_path):
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if "=" in line and not line.startswith("#"):
                    k, v = line.split("=", 1)
                    existing[k.strip()] = v.strip()
    existing.update(updates)
    with open(env_path, "w") as f:
        for k, v in existing.items():
            f.write(f"{k}={v}\n")


# ── sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📊 Sentiment Analyzer")
    st.markdown("---")

    if model_ok:
        mtime = datetime.datetime.fromtimestamp(os.path.getmtime(MODEL_PATH))
        st.success(f"Model ready ✓\n\n*{mtime.strftime('%d %b %Y')}*")
    else:
        st.warning("Model not trained yet")
        if st.button("Train model now", use_container_width=True):
            with st.spinner("Training…"):
                try:
                    from src.train import train
                    train(DATA_PATH, MODEL_PATH)
                    st.success("Done!")
                    st.rerun()
                except Exception as e:
                    st.error(str(e))

    st.markdown("---")

    pages = {
        "🏠  Home":               "home",
        "🔍  Analyze Text":       "text",
        "🟠  Reddit":             "reddit",
        "▶️   YouTube":           "youtube",
        "📂  Bulk CSV":           "csv",
        "⚙️   Settings":          "settings",
    }
    for label, key in pages.items():
        active = st.session_state.current_page == key
        if st.button(label, use_container_width=True, type="primary" if active else "secondary"):
            go_to(key)

    st.markdown("---")
    st.caption("Social Media Sentiment Analyzer\nBuilt with Streamlit + scikit-learn")


page = st.session_state.current_page


# ══════════════════════════════════════════════
# HOME
# ══════════════════════════════════════════════
if page == "home":
    st.markdown("## 👋 Welcome to Sentiment Analyzer")
    st.markdown("Analyze real social media data from Twitter, Reddit, Instagram and YouTube.")
    st.markdown("---")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("### 🟠 Reddit")
        st.markdown("Browse any subreddit, search keywords, or analyze comments from any post.")
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Open Reddit →", use_container_width=True, type="primary", key="h_rd"):
            go_to("reddit")

    with c2:
        st.markdown("### ▶️ YouTube")
        st.markdown("Paste any video URL and analyze every comment on that video live.")
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Open YouTube →", use_container_width=True, type="primary", key="h_yt"):
            go_to("youtube")

    st.markdown("---")

    c1, c2, c3 = st.columns(3)
    c1.info("**1. Pick a platform**\nChoose Reddit or YouTube depending on where your data is.")
    c2.info("**2. Enter a keyword or URL**\nThe app fetches real live data for you.")
    c3.info("**3. See results instantly**\nEvery post is labeled Positive, Negative, Neutral or Mixed.")


# ══════════════════════════════════════════════
# REDDIT
# ══════════════════════════════════════════════
elif page == "reddit":
    st.markdown("## 🟠 Reddit Sentiment")
    st.markdown("Uses Reddit's free public JSON API — no account or API key needed.")
    st.markdown("---")

    tab1, tab2, tab3 = st.tabs(["📌 Subreddit feed", "🔎 Keyword search", "💬 Post comments"])

    def run_reddit(posts, source):
        if not posts:
            st.info("No posts found.")
            return
        with st.spinner(f"Analyzing {len(posts)} posts…"):
            df = run_sentiment(posts)
        df["_meta"] = df.apply(lambda r: f"r/{r.get('subreddit','')}  ·  ▲ {r.get('score',0)}  ·  💬 {r.get('num_comments',0)}", axis=1)
        s = sentiment_summary(df)
        stat_row({
            "Posts":       str(s["total"]),
            "😊 Positive": str(s["counts"].get("positive", 0)),
            "😠 Negative": str(s["counts"].get("negative", 0)),
            "😐 Neutral":  str(s["counts"].get("neutral",  0)),
            "🤔 Mixed":    str(s["counts"].get("mixed",    0)),
        })
        st.bar_chart(pd.DataFrame({"Count": s["counts"]}), height=220)
        st.markdown("---")
        show_results(df, s)
        st.download_button("⬇️ Download CSV", df.drop(columns=["_meta"]).to_csv(index=False).encode(), f"reddit_{source}.csv", "text/csv")

    with tab1:
        c1, c2, c3 = st.columns([3, 1, 1])
        sub   = c1.text_input("Subreddit name", value="technology", placeholder="e.g.  gaming  worldnews  stocks")
        sort  = c2.selectbox("Sort", ["hot", "new", "top", "rising"])
        limit = c3.slider("Posts", 10, 100, 40, key="rd_sub_lim")
        if st.button("Fetch & Analyze", type="primary", key="rd_sub_go"):
            if not model_ok:
                st.error("Train the model first.")
            else:
                with st.spinner(f"Fetching r/{sub}…"):
                    try:
                        from src.fetchers.reddit_scraper import fetch_subreddit_posts
                        posts = fetch_subreddit_posts(sub.strip(), limit=limit, sort=sort)
                    except Exception as e:
                        st.error(f"Error: {e}")
                        st.stop()
                run_reddit(posts, sub.strip())

    with tab2:
        kw    = st.text_input("Search keyword", placeholder="e.g.  iPhone 16,  ChatGPT,  climate", key="rd_kw")
        limit = st.slider("Results", 10, 100, 30, key="rd_kw_lim")
        if st.button("Search & Analyze", type="primary", key="rd_kw_go"):
            if not kw.strip():
                st.warning("Enter a keyword.")
            elif not model_ok:
                st.error("Train the model first.")
            else:
                with st.spinner(f"Searching Reddit for '{kw}'…"):
                    try:
                        from src.fetchers.reddit_scraper import search_reddit
                        posts = search_reddit(kw.strip(), limit=limit)
                    except Exception as e:
                        st.error(f"Error: {e}")
                        st.stop()
                run_reddit(posts, kw.strip().replace(" ", "_"))

    with tab3:
        url   = st.text_input("Reddit post URL", placeholder="https://www.reddit.com/r/…/comments/…", key="rd_url")
        limit = st.slider("Comments", 10, 100, 40, key="rd_url_lim")
        if st.button("Fetch comments", type="primary", key="rd_url_go"):
            if not url.strip():
                st.warning("Paste a Reddit post URL.")
            elif not model_ok:
                st.error("Train the model first.")
            else:
                with st.spinner("Fetching comments…"):
                    try:
                        from src.fetchers.reddit_scraper import fetch_post_comments
                        posts = fetch_post_comments(url.strip(), limit=limit)
                    except Exception as e:
                        st.error(f"Error: {e}")
                        st.stop()
                if not posts:
                    st.info("No comments found.")
                else:
                    with st.spinner(f"Analyzing {len(posts)} comments…"):
                        df = run_sentiment(posts)
                    df["_meta"] = df.apply(lambda r: f"@{r.get('author','')}  ·  ▲ {r.get('score',0)}", axis=1)
                    s = sentiment_summary(df)
                    stat_row({
                        "Comments":    str(s["total"]),
                        "😊 Positive": str(s["counts"].get("positive", 0)),
                        "😠 Negative": str(s["counts"].get("negative", 0)),
                        "😐 Neutral":  str(s["counts"].get("neutral",  0)),
                    })
                    show_results(df, s)
                    st.download_button("⬇️ Download CSV", df.drop(columns=["_meta"]).to_csv(index=False).encode(), "reddit_comments.csv", "text/csv")



# ══════════════════════════════════════════════
# YOUTUBE
# ══════════════════════════════════════════════
elif page == "youtube":
    st.markdown("## ▶️ YouTube Comment Sentiment")
    st.markdown("Paste any YouTube video URL to analyze its real comments.")
    st.markdown("---")

    yt_key = os.getenv("YOUTUBE_API_KEY", "")
    if not yt_key:
        st.warning("YouTube API key not configured.")
        st.markdown("""
**Set up in 5 minutes (free):**
1. Go to [console.cloud.google.com](https://console.cloud.google.com)
2. Create a project → Enable **YouTube Data API v3**
3. Credentials → **API Key** → copy it
4. Go to **⚙️ Settings** → paste the key → Save
        """)
        st.stop()

    video_url = st.text_input("YouTube video URL", placeholder="https://www.youtube.com/watch?v=...")
    c1, c2, c3 = st.columns(3)
    limit = c1.slider("Comments to fetch", 20, 200, 80)
    order = c2.selectbox("Sort by", ["relevance", "time"])
    c3.markdown("<br>", unsafe_allow_html=True)
    go = c3.button("Fetch & Analyze", type="primary", use_container_width=True)

    if go:
        if not video_url.strip():
            st.warning("Paste a YouTube video URL.")
        elif not model_ok:
            st.error("Train the model first.")
        else:
            with st.spinner("Fetching video and comments…"):
                try:
                    from src.fetchers.youtube_fetcher import fetch_video_info, fetch_video_comments
                    info     = fetch_video_info(video_url.strip())
                    comments = fetch_video_comments(video_url.strip(), max_results=limit, order=order)
                except Exception as e:
                    st.error(f"Error: {e}")
                    st.stop()

            if not comments:
                st.info("No comments found. Comments may be disabled on this video.")
                st.stop()

            with st.spinner(f"Analyzing {len(comments)} comments…"):
                df = run_sentiment(comments)
            df["_meta"] = df.apply(lambda r: f"@{r.get('author','')}  ·  👍 {r.get('likes',0)}  ·  💬 {r.get('replies',0)}", axis=1)

            st.markdown(f"### {info['title']}")
            st.caption(f"{info['channel']}  ·  {info['view_count']:,} views  ·  {info['like_count']:,} likes")

            s = sentiment_summary(df)
            stat_row({
                "Analyzed":    str(s["total"]),
                "😊 Positive": str(s["counts"].get("positive", 0)),
                "😠 Negative": str(s["counts"].get("negative", 0)),
                "😐 Neutral":  str(s["counts"].get("neutral",  0)),
                "🤔 Mixed":    str(s["counts"].get("mixed",    0)),
            })
            st.bar_chart(pd.DataFrame({"Count": s["counts"]}), height=220)
            st.markdown("---")
            show_results(df, s)
            st.download_button("⬇️ Download CSV", df.drop(columns=["_meta"]).to_csv(index=False).encode(), f"youtube_{info['video_id']}.csv", "text/csv")


# ══════════════════════════════════════════════
# BULK CSV
# ══════════════════════════════════════════════
elif page == "csv":
    st.markdown("## 📂 Bulk CSV Analysis")
    st.markdown("Upload a CSV with a `text` column to analyze every row.")
    st.markdown("---")

    st.markdown("""
| text | platform *(optional)* |
|------|----------------------|
| I love this product! | YouTube |
| Terrible experience. | Reddit |
| It was okay I guess. | Twitter/X |
    """)

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded:
        df_up = pd.read_csv(uploaded)
        st.dataframe(df_up.head(5), use_container_width=True)

        if "text" not in df_up.columns:
            st.error("CSV needs a `text` column.")
        elif st.button(f"Analyze all {len(df_up)} rows →", type="primary"):
            if not model_ok:
                st.error("Train the model first.")
                st.stop()
            with st.spinner(f"Analyzing {len(df_up)} rows…"):
                df_res = analyze_dataframe(df_up, MODEL_PATH)
            df_res["_meta"] = df_res.get("platform", "")

            s    = sentiment_summary(df_res)
            conf = confidence_stats(df_res)
            stat_row({
                "Total":          str(s["total"]),
                "😊 Positive":    str(s["counts"].get("positive", 0)),
                "😠 Negative":    str(s["counts"].get("negative", 0)),
                "😐 Neutral":     str(s["counts"].get("neutral",  0)),
                "🤔 Mixed":       str(s["counts"].get("mixed",    0)),
                "Avg confidence": f"{conf['mean']}%",
            })
            st.bar_chart(pd.DataFrame({"Count": s["counts"]}), height=220)
            st.markdown("---")
            show_results(df_res, s)
            st.download_button("⬇️ Download results", df_res.drop(columns=["_meta"]).to_csv(index=False).encode(), "bulk_results.csv", "text/csv")


# ══════════════════════════════════════════════
# ANALYZE TEXT
# ══════════════════════════════════════════════
elif page == "text":
    st.markdown("## 🔍 Analyze Text")
    st.markdown("Paste any comment, tweet, caption or review.")
    st.markdown("---")

    text = st.text_area("", height=160, placeholder="e.g.  I absolutely loved this!\nor:   Worst experience ever.", label_visibility="collapsed")
    go   = st.button("Analyze →", type="primary")

    if go:
        if not text.strip():
            st.warning("Enter some text first.")
        elif not model_ok:
            st.error("Train the model first.")
        else:
            with st.spinner("Analyzing…"):
                res   = predict_with_meta(text.strip(), "", MODEL_PATH)
            label = res["label"]
            probs = res["probabilities"]
            conf  = res["confidence"]

            st.markdown("---")
            stat_row({
                "Sentiment":  f"{SENTIMENT_EMOJIS.get(label,'')} {label.capitalize()}",
                "Confidence": f"{conf*100:.1f}%",
                "Characters": str(len(text)),
                "Words":      str(len(text.split())),
            })
            st.markdown('<div class="section-title">Score breakdown</div>', unsafe_allow_html=True)
            for lbl in ["positive", "negative", "neutral", "mixed"]:
                p = probs.get(lbl, 0)
                c1, c2 = st.columns([1, 5])
                c1.markdown(f'<span class="slabel {lbl}">{SENTIMENT_EMOJIS.get(lbl,"")} {lbl}</span>', unsafe_allow_html=True)
                c2.progress(int(p * 100), text=f"{p*100:.1f}%")
            st.markdown('<div class="section-title">Result</div>', unsafe_allow_html=True)
            sentiment_card(text, label, conf * 100)


# ══════════════════════════════════════════════
# SETTINGS
# ══════════════════════════════════════════════
elif page == "settings":
    st.markdown("## ⚙️ Settings")
    st.markdown("---")

    st.markdown("### ▶️ YouTube API Key")
    st.caption("Required for YouTube Comments. Reddit works without any API key.")

    yt_ok = bool(os.getenv("YOUTUBE_API_KEY"))
    if yt_ok:
        st.success("YouTube API key configured ✓")
    else:
        st.warning("YouTube API key not set.")

    yt_key = st.text_input("YouTube API key", value=os.getenv("YOUTUBE_API_KEY", ""), type="password", placeholder="AIzaSy…")
    if st.button("Save YouTube key"):
        if yt_key.strip():
            write_env({"YOUTUBE_API_KEY": yt_key.strip()})
            st.success("Saved! Restart the app: Ctrl+C → streamlit run app.py")
        else:
            st.warning("Key is empty.")



    st.markdown("---")
    st.markdown("### 🧠 ML Model")

    if model_ok:
        sz    = os.path.getsize(MODEL_PATH) / 1024
        mtime = datetime.datetime.fromtimestamp(os.path.getmtime(MODEL_PATH))
        st.success(f"model.pkl ready  ({sz:.1f} KB)  —  {mtime.strftime('%d %b %Y %H:%M')}")
    else:
        st.warning("model.pkl not found.")

    if st.button("Train / retrain model", type="primary"):
        with st.spinner("Training…"):
            try:
                from src.train import train
                train(DATA_PATH, MODEL_PATH)
                st.success("Done!")
                st.rerun()
            except Exception as e:
                st.error(str(e))

    if model_ok:
        with open(MODEL_PATH, "rb") as f:
            st.download_button("⬇️ Download model.pkl", f, "model.pkl")

    st.markdown("---")
    st.markdown("### 📂 Custom training data")
    st.caption("Upload CSV with `text` and `label` columns. Labels: positive · negative · neutral · mixed")
    custom = st.file_uploader("Upload training CSV", type=["csv"], key="train_up")
    if custom:
        df_c = pd.read_csv(custom)
        st.dataframe(df_c.head())
        if st.button("Save & retrain"):
            os.makedirs("data", exist_ok=True)
            df_c.to_csv(DATA_PATH, index=False)
            with st.spinner("Training…"):
                try:
                    from src.train import train
                    train(DATA_PATH, MODEL_PATH)
                    st.success("Retrained!")
                except Exception as e:
                    st.error(str(e))

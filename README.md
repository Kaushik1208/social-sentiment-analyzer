# Social Media Sentiment Analyzer

A Streamlit app that pulls **real posts** from Reddit, Twitter/X, and YouTube, then runs sentiment analysis on them using a trained ML model.

![Python](https://img.shields.io/badge/python-3.9+-blue) ![Streamlit](https://img.shields.io/badge/streamlit-1.32+-red) ![License](https://img.shields.io/badge/license-MIT-green)

---

## What it does

- Fetches **live data** from Reddit (posts + comments), Twitter/X (tweets), and YouTube (video comments)
- Runs a TF-IDF + Logistic Regression sentiment model on every piece of text
- Classifies each post as **positive**, **negative**, **neutral**, or **mixed**
- Shows results as color-coded cards with confidence scores, likes, and author metadata
- Lets you download any result set as CSV

---

## Project structure

```
social-sentiment-analyzer/
├── data/
│   └── data.csv                      # Training data
├── src/
│   ├── train.py                      # Train the ML model
│   ├── predict.py                    # Single / batch prediction helpers
│   ├── analyze.py                    # Bulk analysis and stats
│   └── fetchers/
│       ├── __init__.py
│       ├── reddit_fetcher.py         # Reddit API via PRAW
│       ├── twitter_fetcher.py        # Twitter API v2 via Tweepy
│       └── youtube_fetcher.py        # YouTube Data API v3
├── app.py                            # Streamlit web app (entry point)
├── model.pkl                         # Generated after training
├── requirements.txt
├── .env.example                      # Copy → .env, fill in your keys
├── .gitignore
└── README.md
```

---

## Setup

### 1. Clone and install

```bash
git clone https://github.com/your-username/social-sentiment-analyzer.git
cd social-sentiment-analyzer

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Add API credentials

```bash
cp .env.example .env
# then open .env and fill in your keys (see below)
```

### 3. Train the model

```bash
python src/train.py
```

### 4. Run the app

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## Getting API keys

All three APIs have **free tiers** and take about 5 minutes to set up.

### Reddit (free, instant)

1. Log into Reddit → go to [reddit.com/prefs/apps](https://www.reddit.com/prefs/apps)
2. Scroll to the bottom → **Create App**
3. Choose **script**, give it any name, set redirect URI to `http://localhost:8080`
4. After saving, you'll see:
   - **client ID** — the short string directly under your app name
   - **client secret** — labeled "secret"
5. Add to `.env`:

```
REDDIT_CLIENT_ID=abc123xyz
REDDIT_CLIENT_SECRET=XXXXXXXXXXXXXXXXXXXXX
REDDIT_USER_AGENT=SentimentBot/1.0 by YourRedditUsername
```

### Twitter / X (free tier — 500k tweet reads/month)

1. Sign up at [developer.twitter.com](https://developer.twitter.com/en/portal/dashboard)
2. Create a **project** and an **app** inside it (free tier works fine)
3. In your app → **Keys and Tokens** → generate a **Bearer Token**
4. Add to `.env`:

```
TWITTER_BEARER_TOKEN=AAAAAAAAAAAAAAAAAAAAAxxxxxxxxxxxx...
```

> Note: Free tier only searches the last 7 days of tweets and has rate limits (~1 request/15 min for search). The app uses `wait_on_rate_limit=True` so it handles this automatically.

### YouTube Data API v3 (free — 10,000 units/day)

1. Go to [console.cloud.google.com](https://console.cloud.google.com)
2. Create a new project (or use an existing one)
3. **APIs & Services** → **Enable APIs** → search **YouTube Data API v3** → Enable
4. **APIs & Services** → **Credentials** → **Create credentials** → **API key**
5. Copy the key and add to `.env`:

```
YOUTUBE_API_KEY=AIzaSyXXXXXXXXXXXXXXXXXXXXXXX
```

> 10,000 units/day is plenty for a hackathon. Each page of 100 comments costs ~1 unit.

---

## Pages

| Page | What it does |
|------|-------------|
| 🔍 Analyze Text | Paste any text and get instant sentiment + probability breakdown |
| 🌐 Live: Reddit | Fetch posts from a subreddit, search by keyword, or analyze a specific post's comments |
| 🐦 Live: Twitter/X | Search recent tweets by keyword or hashtag |
| ▶️ Live: YouTube | Analyze comments on any video, or search for videos to analyze |
| 📁 Bulk CSV | Upload a CSV, analyze all rows, download results |
| 📈 Dashboard | Visual overview of your training dataset |
| ⚙️ Settings | Enter/save API keys, train/retrain the model |

---

## Tech stack

| Layer | Tool |
|-------|------|
| UI | Streamlit |
| ML model | scikit-learn (TF-IDF + Logistic Regression) |
| Reddit data | PRAW |
| Twitter data | Tweepy (API v2) |
| YouTube data | google-api-python-client |
| Data | pandas |

---

## Training data format

`data/data.csv` must have:

| Column | Required | Values |
|--------|----------|--------|
| `text` | yes | any text |
| `label` | yes | `positive`, `negative`, `neutral`, `mixed` |
| `platform` | no | e.g. `Reddit`, `Twitter/X` |

---

## Contributing

Pull requests are welcome. To add a new platform fetcher, drop a new file in `src/fetchers/` following the same pattern (returns a list of dicts with at least `text` and `platform` keys), then wire it into `app.py`.

---

## License

MIT

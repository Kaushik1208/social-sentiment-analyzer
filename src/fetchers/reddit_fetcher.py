"""
src/fetchers/reddit_fetcher.py
------------------------------
Fetches real posts and comments from Reddit using PRAW.

Setup:
    1. Go to https://www.reddit.com/prefs/apps
    2. Click "Create App" → choose "script"
    3. Fill in name, redirect URI = http://localhost:8080
    4. Copy client_id (under app name) and client_secret
    5. Add to your .env file:
        REDDIT_CLIENT_ID=...
        REDDIT_CLIENT_SECRET=...
        REDDIT_USER_AGENT=SentimentBot/1.0

Install:
    pip install praw python-dotenv
"""

import os
import time
from typing import List, Dict, Optional

try:
    import praw
    PRAW_AVAILABLE = True
except ImportError:
    PRAW_AVAILABLE = False


def _get_client() -> "praw.Reddit":
    if not PRAW_AVAILABLE:
        raise ImportError("praw not installed. Run: pip install praw")
    client_id     = os.getenv("REDDIT_CLIENT_ID")
    client_secret = os.getenv("REDDIT_CLIENT_SECRET")
    user_agent    = os.getenv("REDDIT_USER_AGENT", "SentimentBot/1.0 by YourUsername")
    if not client_id or not client_secret:
        raise ValueError(
            "Missing Reddit credentials.\n"
            "Set REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET in your .env file.\n"
            "Get them at: https://www.reddit.com/prefs/apps"
        )
    return praw.Reddit(
        client_id=client_id,
        client_secret=client_secret,
        user_agent=user_agent,
    )


def fetch_subreddit_posts(
    subreddit: str,
    limit: int = 50,
    sort: str = "hot",          # hot | new | top | rising
    time_filter: str = "week",  # used only with sort=top
) -> List[Dict]:
    """Fetch posts from a subreddit.

    Returns list of dicts with keys:
        id, text, title, score, num_comments, url, created_utc, platform
    """
    reddit = _get_client()
    sub = reddit.subreddit(subreddit)

    sorters = {
        "hot":    sub.hot,
        "new":    sub.new,
        "top":    lambda limit: sub.top(time_filter=time_filter, limit=limit),
        "rising": sub.rising,
    }
    fetch_fn = sorters.get(sort, sub.hot)

    posts = []
    for submission in fetch_fn(limit=limit):
        # combine title + selftext for richer sentiment signal
        body = submission.selftext.strip()
        full_text = f"{submission.title}. {body}" if body else submission.title

        posts.append({
            "id":           submission.id,
            "text":         full_text,
            "title":        submission.title,
            "score":        submission.score,
            "num_comments": submission.num_comments,
            "url":          f"https://reddit.com{submission.permalink}",
            "created_utc":  submission.created_utc,
            "platform":     "Reddit",
            "subreddit":    subreddit,
        })

    return posts


def fetch_post_comments(
    post_url: str,
    limit: int = 30,
    min_score: int = 1,
) -> List[Dict]:
    """Fetch top-level comments from a Reddit post URL."""
    reddit = _get_client()
    submission = reddit.submission(url=post_url)
    submission.comments.replace_more(limit=0)

    comments = []
    for comment in submission.comments.list()[:limit]:
        if not hasattr(comment, "body"):
            continue
        if comment.body in ("[deleted]", "[removed]", ""):
            continue
        if comment.score < min_score:
            continue
        comments.append({
            "id":          comment.id,
            "text":        comment.body,
            "score":       comment.score,
            "url":         f"https://reddit.com{comment.permalink}",
            "created_utc": comment.created_utc,
            "platform":    "Reddit",
            "subreddit":   submission.subreddit.display_name,
        })

    return comments


def fetch_keyword_search(
    keyword: str,
    subreddit: str = "all",
    limit: int = 50,
    sort: str = "relevance",   # relevance | hot | top | new | comments
    time_filter: str = "month",
) -> List[Dict]:
    """Search Reddit for posts matching a keyword."""
    reddit = _get_client()
    results = []
    for submission in reddit.subreddit(subreddit).search(
        keyword, sort=sort, time_filter=time_filter, limit=limit
    ):
        body = submission.selftext.strip()
        full_text = f"{submission.title}. {body}" if body else submission.title
        results.append({
            "id":           submission.id,
            "text":         full_text,
            "title":        submission.title,
            "score":        submission.score,
            "num_comments": submission.num_comments,
            "url":          f"https://reddit.com{submission.permalink}",
            "created_utc":  submission.created_utc,
            "platform":     "Reddit",
            "subreddit":    submission.subreddit.display_name,
            "keyword":      keyword,
        })
    return results

"""
src/fetchers/twitter_scraper.py
--------------------------------
Fetches real tweets using Twitter API v2 via Tweepy.

Setup:
    1. Go to https://developer.twitter.com/en/portal/dashboard
    2. Sign up for a free account → Create a project + app
    3. Go to Keys and Tokens → generate Bearer Token
    4. Add to your .env:
        TWITTER_BEARER_TOKEN=your_token_here

Install:
    pip install tweepy
"""

import os
from typing import List, Dict

try:
    import tweepy
    TWEEPY_AVAILABLE = True
except ImportError:
    TWEEPY_AVAILABLE = False


def _get_client() -> "tweepy.Client":
    if not TWEEPY_AVAILABLE:
        raise ImportError("tweepy not installed. Run: pip install tweepy")
    token = os.getenv("TWITTER_BEARER_TOKEN", "").strip()
    if not token:
        raise ValueError("TWITTER_BEARER_TOKEN not set in your .env file.")
    return tweepy.Client(bearer_token=token, wait_on_rate_limit=True)


TWEET_FIELDS = ["created_at", "public_metrics", "author_id"]
EXPANSIONS   = ["author_id"]
USER_FIELDS  = ["username", "name"]
BASE_FILTERS = "-is:retweet -is:reply lang:en"


def _parse(tweet, users: dict) -> dict:
    m    = tweet.public_metrics or {}
    user = users.get(str(tweet.author_id), {})
    return {
        "text":     tweet.text,
        "username": user.get("username", "unknown"),
        "likes":    m.get("like_count",    0),
        "retweets": m.get("retweet_count", 0),
        "replies":  m.get("reply_count",   0),
        "platform": "Twitter/X",
        "url":      f"https://twitter.com/i/web/status/{tweet.id}",
    }


def _search(query: str, limit: int) -> List[Dict]:
    client   = _get_client()
    per_req  = min(max(limit, 10), 100)
    full_q   = f"{query} {BASE_FILTERS}".strip()
    response = client.search_recent_tweets(
        query=full_q,
        max_results=per_req,
        tweet_fields=TWEET_FIELDS,
        expansions=EXPANSIONS,
        user_fields=USER_FIELDS,
    )
    if not response.data:
        return []
    users = {}
    if response.includes and "users" in response.includes:
        for u in response.includes["users"]:
            users[str(u.id)] = {"username": u.username}
    return [_parse(t, users) for t in response.data]


def fetch_tweets_by_keyword(keyword: str, limit: int = 50) -> List[Dict]:
    """Search recent tweets by keyword or phrase."""
    return _search(f'"{keyword}"', limit)


def fetch_tweets_by_hashtag(hashtag: str, limit: int = 50) -> List[Dict]:
    """Search recent tweets by hashtag."""
    tag = hashtag if hashtag.startswith("#") else f"#{hashtag}"
    return _search(tag, limit)


def fetch_user_tweets(username: str, limit: int = 30) -> List[Dict]:
    """Fetch recent tweets from a specific user."""
    return _search(f"from:{username.lstrip('@')}", limit)

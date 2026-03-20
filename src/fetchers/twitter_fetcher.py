"""
src/fetchers/twitter_fetcher.py
--------------------------------
Fetches real tweets using Twitter API v2 (free tier) via Tweepy.

Setup:
    1. Go to https://developer.twitter.com/en/portal/dashboard
    2. Create a project + app (free tier gives 500k tweets/month read)
    3. Generate a Bearer Token
    4. Add to your .env file:
        TWITTER_BEARER_TOKEN=...

Install:
    pip install tweepy python-dotenv

Free tier limits:
    - 500,000 tweets/month read
    - 1 app-level request per 15 min on search
    - Recent search only (last 7 days)
"""

import os
import time
from typing import List, Dict, Optional

try:
    import tweepy
    TWEEPY_AVAILABLE = True
except ImportError:
    TWEEPY_AVAILABLE = False


def _get_client() -> "tweepy.Client":
    if not TWEEPY_AVAILABLE:
        raise ImportError("tweepy not installed. Run: pip install tweepy")
    token = os.getenv("TWITTER_BEARER_TOKEN")
    if not token:
        raise ValueError(
            "Missing Twitter credentials.\n"
            "Set TWITTER_BEARER_TOKEN in your .env file.\n"
            "Get it at: https://developer.twitter.com/en/portal/dashboard"
        )
    return tweepy.Client(bearer_token=token, wait_on_rate_limit=True)


# Fields we want back from the API
TWEET_FIELDS  = ["created_at", "public_metrics", "lang", "author_id"]
EXPANSIONS    = ["author_id"]
USER_FIELDS   = ["username", "name", "verified"]

# Filters appended to every query to keep results clean
BASE_FILTERS  = "-is:retweet -is:reply lang:en"


def _parse_tweet(tweet, users_by_id: dict) -> Dict:
    """Convert a Tweepy tweet object to a flat dict."""
    metrics = tweet.public_metrics or {}
    user    = users_by_id.get(str(tweet.author_id), {})
    return {
        "id":           str(tweet.id),
        "text":         tweet.text,
        "likes":        metrics.get("like_count",    0),
        "retweets":     metrics.get("retweet_count", 0),
        "replies":      metrics.get("reply_count",   0),
        "username":     user.get("username", "unknown"),
        "created_at":   str(tweet.created_at),
        "platform":     "Twitter/X",
        "url":          f"https://twitter.com/i/web/status/{tweet.id}",
    }


def fetch_recent_tweets(
    query: str,
    max_results: int = 50,
    exclude_filters: str = BASE_FILTERS,
) -> List[Dict]:
    """Search recent tweets (last 7 days) matching a query.

    Args:
        query:           Search keyword/hashtag e.g. "#iPhone16" or "ChatGPT"
        max_results:     Between 10 and 100 per request (free tier)
        exclude_filters: Additional Twitter search operators

    Returns list of tweet dicts.
    """
    client = _get_client()
    full_query = f"{query} {exclude_filters}".strip()
    # free tier cap per request
    per_request = min(max(max_results, 10), 100)

    response = client.search_recent_tweets(
        query=full_query,
        max_results=per_request,
        tweet_fields=TWEET_FIELDS,
        expansions=EXPANSIONS,
        user_fields=USER_FIELDS,
    )

    if not response.data:
        return []

    users_by_id = {}
    if response.includes and "users" in response.includes:
        for u in response.includes["users"]:
            users_by_id[str(u.id)] = {"username": u.username, "name": u.name}

    return [_parse_tweet(t, users_by_id) for t in response.data]


def fetch_hashtag_tweets(hashtag: str, max_results: int = 50) -> List[Dict]:
    """Fetch tweets for a specific hashtag (adds # if missing)."""
    tag = hashtag if hashtag.startswith("#") else f"#{hashtag}"
    return fetch_recent_tweets(tag, max_results)


def fetch_keyword_tweets(keyword: str, max_results: int = 50) -> List[Dict]:
    """Fetch tweets mentioning a keyword or brand."""
    return fetch_recent_tweets(f'"{keyword}"', max_results)

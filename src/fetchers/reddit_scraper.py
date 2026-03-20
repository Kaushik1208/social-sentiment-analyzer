"""
src/fetchers/reddit_scraper.py
-------------------------------
Fetches Reddit posts using Reddit's public JSON API.
No API key required — uses Reddit's public .json endpoint.

No install needed beyond requests (already in stdlib-adjacent).

Install:
    pip install requests
"""

import time
from typing import List, Dict

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False

HEADERS = {
    "User-Agent": "Mozilla/5.0 SentimentAnalyzer/1.0"
}


def fetch_subreddit_posts(
    subreddit: str,
    limit: int = 50,
    sort: str = "hot",       # hot | new | top | rising
    time_filter: str = "week",
) -> List[Dict]:
    """
    Fetch posts from a subreddit using Reddit's free public JSON API.
    No login or API key required.

    Args:
        subreddit:   subreddit name e.g. 'technology', 'gaming'
        limit:       max posts (Reddit caps at 100 per request)
        sort:        hot | new | top | rising
        time_filter: used only when sort=top (day|week|month|year|all)

    Returns list of dicts with keys: text, title, score, num_comments, url, platform, subreddit
    """
    if not REQUESTS_AVAILABLE:
        raise ImportError("requests not installed. Run: pip install requests")

    url    = f"https://www.reddit.com/r/{subreddit}/{sort}.json"
    params = {"limit": min(limit, 100)}
    if sort == "top":
        params["t"] = time_filter

    try:
        resp = requests.get(url, headers=HEADERS, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"Reddit request failed: {e}")

    posts   = []
    listing = data.get("data", {}).get("children", [])

    for item in listing:
        p    = item.get("data", {})
        body = p.get("selftext", "").strip()

        # skip removed / deleted posts
        if body in ("[removed]", "[deleted]", ""):
            full_text = p.get("title", "")
        else:
            full_text = f"{p.get('title', '')}. {body}"

        if not full_text.strip():
            continue

        posts.append({
            "text":         full_text,
            "title":        p.get("title", ""),
            "score":        p.get("score", 0),
            "num_comments": p.get("num_comments", 0),
            "url":          f"https://reddit.com{p.get('permalink', '')}",
            "platform":     "Reddit",
            "subreddit":    subreddit,
        })

    return posts


def fetch_post_comments(
    post_url: str,
    limit: int = 50,
) -> List[Dict]:
    """
    Fetch top-level comments from a Reddit post URL.
    Works with any reddit.com post URL.
    """
    if not REQUESTS_AVAILABLE:
        raise ImportError("requests not installed. Run: pip install requests")

    # convert to JSON endpoint
    clean = post_url.rstrip("/")
    if not clean.endswith(".json"):
        clean += ".json"

    try:
        resp = requests.get(clean, headers=HEADERS, params={"limit": limit}, timeout=10)
        resp.raise_for_status()
        data = resp.json()
    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"Reddit request failed: {e}")

    comments = []
    try:
        comment_listing = data[1]["data"]["children"]
    except (IndexError, KeyError):
        return []

    for item in comment_listing:
        if item.get("kind") != "t1":
            continue
        c    = item.get("data", {})
        body = c.get("body", "").strip()
        if body in ("[removed]", "[deleted]", "") or not body:
            continue
        comments.append({
            "text":     body,
            "score":    c.get("score", 0),
            "author":   c.get("author", "unknown"),
            "url":      f"https://reddit.com{c.get('permalink', '')}",
            "platform": "Reddit",
        })

    return comments[:limit]


def search_reddit(
    keyword: str,
    subreddit: str = "all",
    limit: int = 50,
    sort: str = "relevance",
    time_filter: str = "month",
) -> List[Dict]:
    """
    Search Reddit for posts matching a keyword.
    Uses Reddit's public search JSON endpoint — no key needed.
    """
    if not REQUESTS_AVAILABLE:
        raise ImportError("requests not installed. Run: pip install requests")

    url    = f"https://www.reddit.com/r/{subreddit}/search.json"
    params = {
        "q":          keyword,
        "sort":       sort,
        "t":          time_filter,
        "limit":      min(limit, 100),
        "restrict_sr": "false" if subreddit == "all" else "true",
    }

    try:
        resp = requests.get(url, headers=HEADERS, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"Reddit search failed: {e}")

    posts   = []
    listing = data.get("data", {}).get("children", [])

    for item in listing:
        p    = item.get("data", {})
        body = p.get("selftext", "").strip()
        if body in ("[removed]", "[deleted]"):
            body = ""
        full_text = f"{p.get('title', '')}. {body}" if body else p.get("title", "")
        if not full_text.strip():
            continue
        posts.append({
            "text":         full_text,
            "title":        p.get("title", ""),
            "score":        p.get("score", 0),
            "num_comments": p.get("num_comments", 0),
            "url":          f"https://reddit.com{p.get('permalink', '')}",
            "platform":     "Reddit",
            "subreddit":    p.get("subreddit", subreddit),
            "keyword":      keyword,
        })

    return posts

"""
src/fetchers/youtube_fetcher.py
--------------------------------
Fetches real YouTube video comments using the YouTube Data API v3 (free).

Setup:
    1. Go to https://console.cloud.google.com
    2. Create a project → Enable "YouTube Data API v3"
    3. Credentials → Create API Key (restrict to YouTube Data API)
    4. Add to your .env file:
        YOUTUBE_API_KEY=...

Install:
    pip install google-api-python-client python-dotenv

Free quota:
    - 10,000 units/day (each commentThreads request = ~1 unit)
    - Effectively ~1000 comment pages/day for free
"""

import os
import re
from typing import List, Dict, Optional

try:
    from googleapiclient.discovery import build
    GOOGLE_API_AVAILABLE = True
except ImportError:
    GOOGLE_API_AVAILABLE = False


def _get_service():
    if not GOOGLE_API_AVAILABLE:
        raise ImportError(
            "google-api-python-client not installed.\n"
            "Run: pip install google-api-python-client"
        )
    api_key = os.getenv("YOUTUBE_API_KEY")
    if not api_key:
        raise ValueError(
            "Missing YouTube API key.\n"
            "Set YOUTUBE_API_KEY in your .env file.\n"
            "Get it at: https://console.cloud.google.com"
        )
    return build("youtube", "v3", developerKey=api_key)


def _extract_video_id(url_or_id: str) -> str:
    """Extract video ID from a full YouTube URL or return as-is."""
    patterns = [
        r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})",
        r"^([A-Za-z0-9_-]{11})$",
    ]
    for p in patterns:
        m = re.search(p, url_or_id)
        if m:
            return m.group(1)
    raise ValueError(f"Could not extract video ID from: {url_or_id}")


def fetch_video_comments(
    video_url_or_id: str,
    max_results: int = 100,
    order: str = "relevance",     # relevance | time
    min_likes: int = 0,
) -> List[Dict]:
    """Fetch top-level comments from a YouTube video.

    Args:
        video_url_or_id: Full YouTube URL or 11-char video ID
        max_results:     Max comments to return (up to 500, paginated)
        order:           Sort order: 'relevance' or 'time'
        min_likes:       Filter out comments with fewer likes than this

    Returns list of comment dicts.
    """
    service   = _get_service()
    video_id  = _extract_video_id(video_url_or_id)
    comments  = []
    next_page = None

    while len(comments) < max_results:
        batch = min(100, max_results - len(comments))
        kwargs = dict(
            part="snippet",
            videoId=video_id,
            maxResults=batch,
            order=order,
            textFormat="plainText",
        )
        if next_page:
            kwargs["pageToken"] = next_page

        response  = service.commentThreads().list(**kwargs).execute()
        items     = response.get("items", [])

        for item in items:
            top = item["snippet"]["topLevelComment"]["snippet"]
            likes = top.get("likeCount", 0)
            if likes < min_likes:
                continue
            comments.append({
                "id":         item["id"],
                "text":       top["textDisplay"],
                "likes":      likes,
                "replies":    item["snippet"].get("totalReplyCount", 0),
                "author":     top.get("authorDisplayName", "Anonymous"),
                "created_at": top.get("publishedAt", ""),
                "platform":   "YouTube",
                "video_id":   video_id,
                "url":        f"https://www.youtube.com/watch?v={video_id}",
            })

        next_page = response.get("nextPageToken")
        if not next_page:
            break

    return comments[:max_results]


def fetch_video_info(video_url_or_id: str) -> Dict:
    """Fetch basic metadata (title, channel, view count) for a video."""
    service  = _get_service()
    video_id = _extract_video_id(video_url_or_id)
    response = service.videos().list(
        part="snippet,statistics",
        id=video_id,
    ).execute()

    items = response.get("items", [])
    if not items:
        raise ValueError(f"No video found for ID: {video_id}")

    snippet = items[0]["snippet"]
    stats   = items[0].get("statistics", {})
    return {
        "video_id":     video_id,
        "title":        snippet.get("title", ""),
        "channel":      snippet.get("channelTitle", ""),
        "published_at": snippet.get("publishedAt", ""),
        "view_count":   int(stats.get("viewCount",    0)),
        "like_count":   int(stats.get("likeCount",    0)),
        "comment_count":int(stats.get("commentCount", 0)),
        "url":          f"https://www.youtube.com/watch?v={video_id}",
    }


def search_videos(
    query: str,
    max_results: int = 10,
    order: str = "relevance",   # relevance | viewCount | date | rating
) -> List[Dict]:
    """Search YouTube for videos and return basic metadata."""
    service  = _get_service()
    response = service.search().list(
        part="snippet",
        q=query,
        type="video",
        maxResults=max_results,
        order=order,
    ).execute()

    results = []
    for item in response.get("items", []):
        vid_id = item["id"]["videoId"]
        snip   = item["snippet"]
        results.append({
            "video_id":   vid_id,
            "title":      snip.get("title", ""),
            "channel":    snip.get("channelTitle", ""),
            "published":  snip.get("publishedAt", ""),
            "url":        f"https://www.youtube.com/watch?v={vid_id}",
            "platform":   "YouTube",
        })
    return results

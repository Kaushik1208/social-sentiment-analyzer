"""
src/fetchers/instagram_scraper.py
-----------------------------------
Scrapes Instagram post captions and hashtag posts using instaloader.
No API key required — uses public Instagram data only.

Install:
    pip install instaloader

Note:
    - Only works on PUBLIC accounts and public hashtags
    - Instagram rate-limits aggressively; keep limits low (20-30)
    - Do not use this on private accounts
"""

from typing import List, Dict
import datetime

try:
    import instaloader
    INSTALOADER_AVAILABLE = True
except ImportError:
    INSTALOADER_AVAILABLE = False


def _get_loader() -> "instaloader.Instaloader":
    return instaloader.Instaloader(
        download_pictures=False,
        download_videos=False,
        download_video_thumbnails=False,
        download_geotags=False,
        download_comments=False,
        save_metadata=False,
        compress_json=False,
        quiet=True,
    )


def fetch_hashtag_posts(
    hashtag: str,
    limit: int = 30,
) -> List[Dict]:
    """
    Fetch recent public posts for a hashtag.

    Args:
        hashtag: hashtag without # e.g. 'technology', 'travel'
        limit:   max posts to return (keep under 30 to avoid rate limits)

    Returns list of dicts with keys: text, likes, platform, hashtag
    """
    if not INSTALOADER_AVAILABLE:
        raise ImportError(
            "instaloader not installed.\n"
            "Run: pip install instaloader"
        )

    tag     = hashtag.lstrip("#")
    loader  = _get_loader()
    posts   = []

    try:
        hashtag_obj = instaloader.Hashtag.from_name(loader.context, tag)
        for post in hashtag_obj.get_posts():
            if len(posts) >= limit:
                break
            caption = (post.caption or "").strip()
            if not caption or len(caption) < 5:
                continue
            # trim to first 300 chars to avoid very long captions
            posts.append({
                "text":     caption[:300],
                "likes":    post.likes,
                "comments": post.comments,
                "platform": "Instagram",
                "hashtag":  f"#{tag}",
                "url":      f"https://www.instagram.com/p/{post.shortcode}/",
            })
    except Exception as e:
        raise RuntimeError(f"Instagram scraping failed: {e}")

    return posts


def fetch_profile_captions(
    username: str,
    limit: int = 20,
) -> List[Dict]:
    """
    Fetch recent post captions from a PUBLIC Instagram profile.

    Args:
        username: Instagram username without @
        limit:    max posts (keep under 20)
    """
    if not INSTALOADER_AVAILABLE:
        raise ImportError(
            "instaloader not installed.\n"
            "Run: pip install instaloader"
        )

    loader = _get_loader()
    posts  = []

    try:
        profile = instaloader.Profile.from_username(loader.context, username)
        if profile.is_private:
            raise ValueError(f"@{username} is a private account. Only public accounts are supported.")

        for post in profile.get_posts():
            if len(posts) >= limit:
                break
            caption = (post.caption or "").strip()
            if not caption:
                continue
            posts.append({
                "text":     caption[:300],
                "likes":    post.likes,
                "comments": post.comments,
                "platform": "Instagram",
                "username": f"@{username}",
                "url":      f"https://www.instagram.com/p/{post.shortcode}/",
            })
    except instaloader.exceptions.ProfileNotExistsException:
        raise ValueError(f"Instagram profile @{username} not found.")
    except Exception as e:
        raise RuntimeError(f"Instagram scraping failed: {e}")

    return posts

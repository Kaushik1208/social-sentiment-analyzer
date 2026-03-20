"""
src/fetchers/
-------------
Real social media data fetchers.

Each fetcher is independent — only import what you need.
All require API credentials stored in .env (see each file's docstring for setup).

Quick usage:
    from src.fetchers.reddit_fetcher  import fetch_subreddit_posts, fetch_keyword_search
    from src.fetchers.twitter_fetcher import fetch_recent_tweets, fetch_hashtag_tweets
    from src.fetchers.youtube_fetcher import fetch_video_comments, fetch_video_info
"""

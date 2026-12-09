import time
import praw

from src.config import (
    REDDIT_CLIENT_ID,
    REDDIT_CLIENT_SECRET,
    REDDIT_USER_AGENT,
    DAYS_WINDOW,
    MIN_POSTS_REQUIRED,
)


def fetch_reddit_posts(
    username: str,
    days_window: int = DAYS_WINDOW,
    min_posts: int = MIN_POSTS_REQUIRED,
):
    if not REDDIT_CLIENT_ID or not REDDIT_CLIENT_SECRET:
        return {
            "status": "error",
            "message": "Reddit API credentials are missing in .env",
        }

    reddit = praw.Reddit(
        client_id=REDDIT_CLIENT_ID,
        client_secret=REDDIT_CLIENT_SECRET,
        user_agent=REDDIT_USER_AGENT,
    )

    cutoff = time.time() - days_window * 24 * 3600
    posts = []

    try:
        redditor = reddit.redditor(username)
        _ = redditor.id

        for sub in redditor.submissions.new(limit=100):
            if sub.created_utc < cutoff:
                break
            text = f"{sub.title or ''} {sub.selftext or ''}".strip()
            if text:
                posts.append(text)
    except Exception:
        return {
            "status": "error",
            "message": "Reddit username is invalid, suspended, or does not exist",
        }

    if len(posts) < min_posts:
        return {
            "status": "error",
            "message": "Not enough recent Reddit posts to analyze",
        }

    return {"status": "ok", "posts": posts}
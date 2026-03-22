"""
config.py — Central configuration for App Intelligence Platform
All tuneable constants live here. Edit freely.
"""
import os
from dotenv import load_dotenv

load_dotenv()

# ── API Keys ───────────────────────────────────────────────
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# ── Scraper ────────────────────────────────────────────────
MAX_REVIEWS      = 500          # hard cap
PAGE_SIZE        = 200          # reviews per API call
MIN_DELAY        = 1.5          # seconds between pages (anti-block)
MAX_DELAY        = 4.0
DEFAULT_COUNTRY  = "us"
DEFAULT_LANG     = "en"

# ── Sentiment ──────────────────────────────────────────────
HF_MODEL         = "cardiffnlp/twitter-roberta-base-sentiment-latest"
BATCH_SIZE       = 32
VADER_THRESHOLD  = 0.05

# ── Clustering ─────────────────────────────────────────────
NUM_TOPICS       = 7
MIN_FOR_LDA      = 30
MAX_EXAMPLES     = 3
LDA_PASSES       = 10

# ── Cache ──────────────────────────────────────────────────
CACHE_DIR        = "./cache_store"
CACHE_TTL        = 3600         # 1 hour

# ── Market research ────────────────────────────────────────
LLM_MODEL        = "gemini-3.1-flash-lite-preview"
WEB_TIMEOUT      = 20

# ── Market size estimates by Play Store category ───────────
CATEGORY_MARKET = {
    "tools":          ("$45B",  "8% YoY"),
    "communication":  ("$90B",  "12% YoY"),
    "social":         ("$230B", "15% YoY"),
    "entertainment":  ("$320B", "11% YoY"),
    "productivity":   ("$60B",  "9% YoY"),
    "finance":        ("$180B", "14% YoY"),
    "health":         ("$110B", "18% YoY"),
    "education":      ("$75B",  "20% YoY"),
    "shopping":       ("$500B", "10% YoY"),
    "games":          ("$220B", "8% YoY"),
    "travel":         ("$800B", "13% YoY"),
    "food":           ("$200B", "12% YoY"),
    "music":          ("$30B",  "9% YoY"),
    "video":          ("$85B",  "11% YoY"),
    "news":           ("$20B",  "6% YoY"),
    "maps":           ("$15B",  "10% YoY"),
    "photography":    ("$25B",  "7% YoY"),
    "business":       ("$50B",  "11% YoY"),
}

COMPETITOR_MAP = {
    "communication": ["WhatsApp", "Telegram", "Signal", "Viber", "Line"],
    "social":        ["Instagram", "TikTok", "Snapchat", "Twitter/X", "Pinterest"],
    "finance":       ["Google Pay", "PhonePe", "Paytm", "BHIM", "Amazon Pay"],
    "shopping":      ["Amazon", "Flipkart", "Meesho", "Myntra", "Snapdeal"],
    "food":          ["Zomato", "Swiggy", "Uber Eats", "Domino's", "McDonald's"],
    "entertainment": ["Netflix", "Amazon Prime", "Disney+", "Hotstar", "YouTube"],
    "health":        ["HealthifyMe", "MyFitnessPal", "Nike Training", "Fitbit", "Calm"],
    "education":     ["Duolingo", "Coursera", "Udemy", "Khan Academy", "Byju's"],
    "music":         ["Spotify", "JioSaavn", "Gaana", "YouTube Music", "Apple Music"],
    "video":         ["YouTube", "MX Player", "VLC", "DailyMotion", "Hotstar"],
    "productivity":  ["Notion", "Todoist", "Microsoft To Do", "Evernote", "Google Keep"],
    "games":         ["PUBG Mobile", "Free Fire", "Clash of Clans", "Ludo King", "8 Ball Pool"],
    "travel":        ["MakeMyTrip", "Ixigo", "Goibibo", "Booking.com", "Expedia"],
    "tools":         ["Files by Google", "ES File Explorer", "Cx File Explorer", "ZArchiver", "SD Maid"],
}

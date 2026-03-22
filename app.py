"""
app.py — App Intelligence Platform
Run: streamlit run app.py

This file IS the entire application.
It directly calls scraper / sentiment / clustering / market — no FastAPI needed.
Everything runs in-process, making deployment trivial.
"""

import asyncio
import sys
import os
import traceback

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# ── Page config (must be first Streamlit call) ─────────────
st.set_page_config(
    page_title  = "App Intelligence Platform",
    page_icon   = "🔍",
    layout      = "wide",
    initial_sidebar_state = "expanded",
)

# ── Ensure project root on path ────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

import config
import cache as _cache

# ── CSS ────────────────────────────────────────────────────
st.markdown("""
<style>
.metric-box {
    border: 1px solid rgba(128,128,128,0.2);
    border-radius: 12px; padding: 16px; margin-bottom: 8px;
}
.kw-tag {
    display: inline-block;
    background: rgba(74,144,217,0.12);
    color: #1a6fb5;
    border-radius: 6px;
    padding: 2px 9px; font-size: 12px; margin: 2px;
}
.comp-tag {
    display: inline-block;
    background: rgba(128,128,128,0.1);
    border-radius: 6px;
    padding: 2px 9px; font-size: 12px; margin: 2px;
    color: var(--text-color);
}
.cluster-card {
    border-left: 4px solid #e74c3c;
    padding: 10px 14px; margin-bottom: 8px;
    border-radius: 0 8px 8px 0;
    background: rgba(231,76,60,0.04);
}
.quote {
    border-left: 3px solid #bbb;
    padding: 6px 12px; margin: 4px 0;
    font-size: 13px; color: #666;
    background: rgba(128,128,128,0.04);
    border-radius: 0 6px 6px 0;
}
.est  { color: #e67e22; font-size: 12px; font-weight: 500; }
.src  { color: #27ae60; font-size: 12px; font-weight: 500; }
.pill-pos { background:#d4edda; color:#155724; border-radius:10px; padding:1px 9px; font-size:12px; }
.pill-neg { background:#f8d7da; color:#721c24; border-radius:10px; padding:1px 9px; font-size:12px; }
.pill-neu { background:#fff3cd; color:#856404; border-radius:10px; padding:1px 9px; font-size:12px; }
.stProgress > div > div { background: #4a90d9 !important; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ────────────────────────────────────────────────

def stars(r: float) -> str:
    n = int(round(r))
    return "★" * n + "☆" * (5 - n)


def label_html(text: str) -> str:
    """Colour-code [ESTIMATED] and [SOURCE:...] tags."""
    if "[ESTIMATED]" in text:
        return (text.replace("[ESTIMATED]",
                '<span class="est">⚠ ESTIMATED</span>'))
    if "[SOURCE:" in text:
        # find the tag
        s = text.find("[SOURCE:")
        e = text.find("]", s) + 1
        tag = text[s:e]
        return text.replace(tag, f'<span class="src">✓ {tag[1:-1]}</span>')
    return text


def run_async(coro):
    """Run an async coroutine from synchronous Streamlit context."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_closed():
            raise RuntimeError
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    return loop.run_until_complete(coro)


# ── Core pipeline (cached) ─────────────────────────────────

@st.cache_data(show_spinner=False, ttl=3600)
def run_pipeline(package_id: str, max_reviews: int) -> dict:
    """
    Full analysis pipeline.
    Cached by Streamlit for 1 hour (also disk-cached in cache.py).
    Returns a plain dict so Streamlit can serialise it.
    """
    from scraper    import scrape_app
    from sentiment  import classify_reviews
    from clustering import cluster_complaints
    from market     import research_market

    result: dict = {
        "package_id": package_id,
        "meta":       None,
        "sentiment":  None,
        "clusters":   [],
        "market":     None,
        "reviews":    [],
        "total":      0,
        "errors":     [],
    }

    # 1 ── Scrape ───────────────────────────────────────────
    scrape = run_async(scrape_app(package_id, max_reviews))
    result["errors"].extend(scrape.errors)

    if scrape.meta:
        m = scrape.meta
        result["meta"] = {
            "title":         m.title,
            "developer":     m.developer,
            "category":      m.category,
            "rating":        m.rating,
            "ratings_count": m.ratings_count,
            "installs":      m.installs,
            "installs_min":  m.installs_min,
            "icon_url":      m.icon_url,
            "free":          m.free,
            "content_rating": m.content_rating,
            "version":       m.version,
            "package_id":    m.package_id,
        }

    result["reviews"] = [
        {
            "review_id": r.review_id,
            "username":  r.username,
            "rating":    r.rating,
            "text":      r.text,
            "thumbs_up": r.thumbs_up,
            "at":        r.at,
        }
        for r in scrape.reviews
    ]
    result["total"] = scrape.total_fetched

    # 2 ── Sentiment ────────────────────────────────────────
    try:
        sent_results, summary = classify_reviews(scrape.reviews)
        result["sentiment"] = {
            "total":        summary.total,
            "positive":     summary.positive,
            "negative":     summary.negative,
            "neutral":      summary.neutral,
            "positive_pct": summary.positive_pct,
            "negative_pct": summary.negative_pct,
            "neutral_pct":  summary.neutral_pct,
            "avg_rating":   summary.avg_rating,
            "method":       summary.method_used,
            "negative_summary": summary.negative_summary,
        }
    except Exception as e:
        result["errors"].append(f"Sentiment: {e}")
        sent_results = []

    # 3 ── Clustering ───────────────────────────────────────
    try:
        clusters = cluster_complaints(scrape.reviews, sent_results)
        result["clusters"] = [
            {
                "cluster_id":  c.cluster_id,
                "label":       c.label,
                "count":       c.count,
                "percentage":  c.percentage,
                "keywords":    c.keywords,
                "examples":    c.examples,
                "method":      c.method,
            }
            for c in clusters
        ]
    except Exception as e:
        result["errors"].append(f"Clustering: {e}")

    # 4 ── Market research ──────────────────────────────────
    try:
        meta = scrape.meta
        mkt  = run_async(research_market(
            app_name   = meta.title    if meta else "Unknown",
            package_id = package_id,
            category   = meta.category if meta else "",
            installs   = meta.installs if meta else "Unknown",
            rating     = meta.rating   if meta else 0.0,
        ))
        result["market"] = {
            "company_name": mkt.company_name,
            "valuation":    mkt.valuation,
            "downloads":    mkt.downloads,
            "market_size":  mkt.market_size,
            "growth_rate":  mkt.growth_rate,
            "competitors":  mkt.competitors,
            "usp":          mkt.usp,
            "summary":      mkt.summary,
            "data_note":    mkt.data_note,
        }
    except Exception as e:
        result["errors"].append(f"Market: {e}")

    return result


# ══════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## 🔍 App Intelligence")
    st.caption("Google Play Store analyser")
    st.divider()

    app_name  = st.text_input("App name", placeholder="e.g. Spotify")
    store_url = st.text_input(
        "Play Store URL or package ID",
        placeholder="https://play.google.com/store/apps/details?id=com.spotify.music",
    )
    max_rev = st.slider("Max reviews to fetch", 50, 500, 200, step=50)

    go_btn = st.button("🚀 Analyse App", type="primary", use_container_width=True)

    st.divider()
    with st.expander("⚙ Settings & tips"):
        st.markdown("""
**Supported input formats:**
- Full Play Store URL
- Short URL: `play.google.com/…?id=com.x`
- Bare package ID: `com.spotify.music`

**Market research:**
Add `ANTHROPIC_API_KEY` to `.env` for LLM-enhanced research.
Without it, rule-based estimates are used.

**Performance:**
- First run loads the HF sentiment model (~1 min)
- Results cached 1 hour — re-runs are instant
- Reduce max reviews for faster analysis
        """)

    if "pkg" in st.session_state:
        st.divider()
        if st.button("🗑 Clear cache for this app", use_container_width=True):
            _cache.clear_app(st.session_state["pkg"])
            st.cache_data.clear()
            st.success("Cache cleared. Re-run analysis to refresh.")


# ══════════════════════════════════════════════════════════
# MAIN CONTENT
# ══════════════════════════════════════════════════════════

st.markdown("# 🔍 App Intelligence Platform")
st.caption("Market research · Sentiment analysis · Complaint mining — powered by Google Play data")

if not go_btn:
    # Landing state
    st.info("👈 Enter an app name and Play Store URL in the sidebar, then click **Analyse App**.")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("### 📊 Market Research")
        st.write("Company info, valuation, market size, growth rate, competitors & USP.")
    with col2:
        st.markdown("### 😊 Sentiment Analysis")
        st.write("Classify 500 reviews as positive/negative/neutral with Hinglish support.")
    with col3:
        st.markdown("### 🔍 Complaint Mining")
        st.write("Cluster negative reviews into top complaint categories with LDA topic modeling.")
    st.stop()

if not app_name or not store_url:
    st.warning("Please fill in both **App name** and **Play Store URL** in the sidebar.")
    st.stop()

# ── Extract package ID ─────────────────────────────────────
from scraper import extract_package_id
try:
    package_id = extract_package_id(store_url)
except ValueError as e:
    st.error(f"**Invalid URL:** {e}")
    st.stop()

st.session_state["pkg"] = package_id

# ── Run analysis ───────────────────────────────────────────
with st.spinner("🔄 Running analysis… (first run may take 1–2 minutes while the model loads)"):
    try:
        data = run_pipeline(package_id, max_rev)
    except Exception as e:
        st.error(f"**Pipeline error:** {e}")
        with st.expander("Stack trace"):
            st.code(traceback.format_exc())
        st.stop()

# ── Show non-fatal errors ──────────────────────────────────
if data["errors"]:
    with st.expander(f"⚠ {len(data['errors'])} module(s) had errors — partial results shown"):
        for err in data["errors"]:
            st.warning(err)

meta    = data.get("meta")     or {}
sent    = data.get("sentiment") or {}
clusters = data.get("clusters") or []
market  = data.get("market")   or {}
reviews = data.get("reviews")  or []

app_title = meta.get("title") or app_name
st.success(f"✅ Analysis complete for **{app_title}**  ·  `{package_id}`")


# ══════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════
tab_ov, tab_sent, tab_comp, tab_rev = st.tabs([
    "📊 Overview & Market",
    "😊 Sentiment",
    "🔍 Complaints",
    "📋 Reviews",
])


# ╔══════════════════════════════════════╗
# ║  TAB 1 — OVERVIEW & MARKET           ║
# ╚══════════════════════════════════════╝
with tab_ov:

    # ── App info card ──────────────────────────────────────
    col_app, col_mkt = st.columns([1, 2], gap="large")

    with col_app:
        st.subheader("App info")

        if meta.get("icon_url"):
            try:
                st.image(meta["icon_url"], width=80)
            except Exception:
                pass

        st.markdown(f"### {meta.get('title', app_name)}")
        st.caption(
            f"**Developer:** {meta.get('developer','—')}  ·  "
            f"**Category:** {meta.get('category','—')}"
        )
        st.markdown(
            f"{stars(meta.get('rating', 0))}  **{meta.get('rating', '—')}/5**  "
            f"({meta.get('ratings_count', 0):,} ratings)"
        )

        st.divider()
        r1c1, r1c2 = st.columns(2)
        r1c1.metric("Installs",  meta.get("installs", "—"))
        r1c2.metric("Free",      "Yes" if meta.get("free", True) else "No")

        r2c1, r2c2 = st.columns(2)
        r2c1.metric("Version",   meta.get("version", "—"))
        r2c2.metric("Rating",    meta.get("content_rating", "—"))

        st.metric("Reviews fetched", f"{data['total']:,}")
        st.metric("Package ID", package_id)

    # ── Market research ────────────────────────────────────
    with col_mkt:
        st.subheader("Market research")

        if not market:
            st.info("Market data unavailable. Check errors above.")
        else:
            st.caption(f"ℹ️  {market.get('data_note','')}")
            st.divider()

            def mrow(label: str, value: str):
                st.markdown(
                    f"**{label}** &nbsp; {label_html(value)}",
                    unsafe_allow_html=True,
                )
                st.markdown("")

            mrow("🏢 Company",      market.get("company_name", "—"))
            mrow("💰 Valuation",    market.get("valuation",    "—"))
            mrow("📥 Downloads",    market.get("downloads",    "—"))
            mrow("🌍 Market size",  market.get("market_size",  "—"))
            mrow("📈 Growth rate",  market.get("growth_rate",  "—"))

            st.markdown("**🏁 Competitors**")
            comps = market.get("competitors", [])
            if comps:
                st.markdown(
                    "".join(f'<span class="comp-tag">{c}</span>' for c in comps),
                    unsafe_allow_html=True,
                )
            else:
                st.caption("—")

            st.markdown("")
            mrow("💡 USP", market.get("usp", "—"))

            st.divider()
            st.markdown("**📝 Market summary**")
            st.write(market.get("summary", "—"))

    # ── Quick stats bar ────────────────────────────────────
    if sent:
        st.divider()
        st.subheader("Quick stats")
        s1, s2, s3, s4, s5 = st.columns(5)
        s1.metric("Total reviews",  f"{sent['total']:,}")
        s2.metric("Positive",       f"{sent['positive']:,}", f"{sent['positive_pct']}%")
        s3.metric("Negative",       f"{sent['negative']:,}", f"-{sent['negative_pct']}%")
        s4.metric("Avg rating",     f"{sent['avg_rating']}/5")
        s5.metric("Complaint clusters", len(clusters))

        # Negative feedback summary in overview
        neg_summary = sent.get("negative_summary", "")
        if neg_summary and neg_summary.strip():
            st.divider()
            st.subheader("🤔 Key Negative Feedback")
            st.write(neg_summary)


# ╔══════════════════════════════════════╗
# ║  TAB 2 — SENTIMENT                   ║
# ╚══════════════════════════════════════╝
with tab_sent:
    if not sent:
        st.info("Sentiment data unavailable.")
    else:
        total    = sent["total"]
        positive = sent["positive"]
        negative = sent["negative"]
        neutral  = sent["neutral"]
        pos_pct  = sent["positive_pct"]
        neg_pct  = sent["negative_pct"]
        neu_pct  = sent["neutral_pct"]

        st.subheader(f"Sentiment analysis — {total:,} reviews")
        st.caption(f"Model: `{sent['method']}`  ·  Avg rating: {sent['avg_rating']}/5")
        st.divider()

        # Metrics row
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total",    f"{total:,}")
        m2.metric("Positive", f"{positive:,}", f"{pos_pct}%")
        m3.metric("Negative", f"{negative:,}", f"{neg_pct}%")
        m4.metric("Neutral",  f"{neutral:,}",  f"{neu_pct}%")

        st.divider()
        chart_l, chart_r = st.columns(2)

        # Donut pie
        with chart_l:
            fig_pie = px.pie(
                names  = ["Positive", "Negative", "Neutral"],
                values = [positive, negative, neutral],
                color  = ["Positive", "Negative", "Neutral"],
                color_discrete_map={
                    "Positive": "#2ecc71",
                    "Negative": "#e74c3c",
                    "Neutral":  "#f39c12",
                },
                hole  = 0.5,
                title = "Sentiment distribution",
            )
            fig_pie.update_traces(textinfo="percent+label", textfont_size=13)
            fig_pie.update_layout(showlegend=False, margin=dict(t=40, b=10, l=10, r=10))
            st.plotly_chart(fig_pie, use_container_width=True)

        # Bar chart
        with chart_r:
            fig_bar = go.Figure(go.Bar(
                x    = ["Positive", "Negative", "Neutral"],
                y    = [positive, negative, neutral],
                text = [f"{pos_pct}%", f"{neg_pct}%", f"{neu_pct}%"],
                textposition = "outside",
                marker_color = ["#2ecc71", "#e74c3c", "#f39c12"],
            ))
            fig_bar.update_layout(
                title       = "Review counts by sentiment",
                yaxis_title = "Number of reviews",
                margin      = dict(t=40, b=10, l=10, r=10),
                showlegend  = False,
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        # Rating histogram from reviews
        if reviews:
            st.subheader("Star rating distribution")
            rc = {i: sum(1 for r in reviews if r["rating"] == i) for i in range(1, 6)}
            fig_r = go.Figure(go.Bar(
                x    = [f"{i} ★" for i in range(1, 6)],
                y    = list(rc.values()),
                text = list(rc.values()),
                textposition = "outside",
                marker_color = ["#e74c3c","#e67e22","#f1c40f","#2ecc71","#27ae60"],
            ))
            fig_r.update_layout(
                yaxis_title = "Count",
                margin      = dict(t=20, b=10, l=10, r=10),
                showlegend  = False,
            )
            st.plotly_chart(fig_r, use_container_width=True)

        # Negative feedback summary
        neg_summary = sent.get("negative_summary", "")
        if neg_summary and neg_summary.strip():
            st.subheader("🤔 Negative Feedback Summary")
            st.write(neg_summary)
            st.divider()


# ╔══════════════════════════════════════╗
# ║  TAB 3 — COMPLAINTS                  ║
# ╚══════════════════════════════════════╝
with tab_comp:
    if not clusters:
        st.info(
            "No complaint clusters found. "
            "This usually means there are too few negative reviews to model, "
            "or clustering encountered an error."
        )
    else:
        method_used = clusters[0]["method"] if clusters else "—"
        st.subheader(f"Top {len(clusters)} complaint categories")
        st.caption(
            f"Extracted from negative reviews only  ·  "
            f"Method: `{method_used}`  ·  Sorted by volume"
        )
        st.divider()

        # Horizontal bar chart
        labels = [c["label"]      for c in clusters]
        pcts   = [c["percentage"] for c in clusters]
        counts = [c["count"]      for c in clusters]

        fig_h = go.Figure(go.Bar(
            y    = labels[::-1],
            x    = pcts[::-1],
            orientation  = "h",
            text = [f"{p}%  ({n} reviews)" for p, n in zip(pcts[::-1], counts[::-1])],
            textposition = "outside",
            marker_color = "#e74c3c",
            marker_opacity = 0.75,
        ))
        fig_h.update_layout(
            xaxis_title = "% of negative reviews",
            height      = max(300, len(clusters) * 55),
            margin      = dict(t=10, b=10, l=10, r=120),
        )
        st.plotly_chart(fig_h, use_container_width=True)

        st.divider()
        st.subheader("Cluster details")

        colors = ["#e74c3c","#e67e22","#f39c12","#8e44ad","#2980b9",
                  "#16a085","#27ae60","#2c3e50"]

        for i, c in enumerate(clusters):
            color = colors[i % len(colors)]
            pct   = c["percentage"]
            cnt   = c["count"]
            lbl   = c["label"]
            kws   = c.get("keywords", [])
            exs   = c.get("examples", [])

            with st.expander(
                f"**{lbl}** — {pct}% of negative reviews ({cnt} reviews)",
                expanded = (i == 0),
            ):
                col_kw, col_ex = st.columns([1, 2])

                with col_kw:
                    st.markdown("**Keywords**")
                    st.markdown(
                        "".join(f'<span class="kw-tag">{k}</span>' for k in kws),
                        unsafe_allow_html=True,
                    )

                with col_ex:
                    st.markdown("**Example reviews**")
                    for ex in exs:
                        st.markdown(
                            f'<div class="quote">"{ex}"</div>',
                            unsafe_allow_html=True,
                        )


# ╔══════════════════════════════════════╗
# ║  TAB 4 — REVIEWS                     ║
# ╚══════════════════════════════════════╝
with tab_rev:
    if not reviews:
        st.info("No reviews available.")
    else:
        st.subheader(f"Reviews  ({len(reviews):,} fetched)")

        # Filter controls
        fc1, fc2 = st.columns([1, 2])
        rating_filter = fc1.multiselect(
            "Filter by star rating",
            options=[1, 2, 3, 4, 5],
            default=[1, 2, 3, 4, 5],
            format_func=lambda x: f"{x} ★",
        )
        search_term = fc2.text_input("Search in review text", placeholder="e.g. crash, payment…")

        filtered = [
            r for r in reviews
            if r["rating"] in rating_filter
            and (not search_term or search_term.lower() in r["text"].lower())
        ]

        st.caption(f"Showing {len(filtered):,} of {len(reviews):,} reviews")
        st.divider()

        # Paginate: show 20 at a time
        page_size = 20
        total_pages = max(1, (len(filtered) + page_size - 1) // page_size)
        page = st.number_input("Page", min_value=1, max_value=total_pages, value=1) - 1
        page_revs = filtered[page * page_size : (page + 1) * page_size]

        for rev in page_revs:
            r = rev["rating"]
            if   r >= 4: pill = '<span class="pill-pos">Positive</span>'
            elif r <= 2: pill = '<span class="pill-neg">Negative</span>'
            else:        pill = '<span class="pill-neu">Neutral</span>'

            c1, c2, c3 = st.columns([1, 7, 1])
            c1.markdown(f"**{stars(r)}**")
            c2.markdown(
                f"**{rev['username']}** {pill} "
                f"<small style='color:gray'>&nbsp;{str(rev['at'])[:10]}</small>",
                unsafe_allow_html=True,
            )
            c3.caption(f"👍 {rev['thumbs_up']}")
            st.write(rev["text"] or "*(no text)*")
            st.divider()

        # Download
        if filtered:
            df  = pd.DataFrame(filtered)
            csv = df.to_csv(index=False)
            st.download_button(
                "⬇️  Download filtered reviews as CSV",
                data      = csv,
                file_name = f"{package_id}_reviews.csv",
                mime      = "text/csv",
            )

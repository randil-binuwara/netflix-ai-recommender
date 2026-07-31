import streamlit as st
import pandas as pd
import numpy as np
import time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# PAGE CONFIG
st.set_page_config(
    page_title="Netflix AI Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# FULL CSS WITH REALISTIC MOVING BACKGROUND & SLIDE ANIMATIONS
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;900&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif !important; }

.main {
    background: linear-gradient(135deg, #0a0a0a 0%, #141414 50%, #1a0a0a 100%);
    color: #ffffff;
    min-height: 100vh;
    position: relative;
    overflow-x: hidden;
}

/* Realistic Moving Background Particles Animation */
.main::before {
    content: '';
    position: absolute;
    width: 200%;
    height: 200%;
    top: -50%;
    left: -50%;
    background-image: radial-gradient(circle, rgba(229,9,20,0.08) 1px, transparent 1px);
    background-size: 40px 40px;
    animation: moveBackground 30s linear infinite;
    z-index: 0;
    pointer-events: none;
}

@keyframes moveBackground {
    0% { transform: translateY(0); }
    100% { transform: translateY(40px); }
}

#MainMenu, footer, header { visibility: hidden; }

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1a0505 0%, #1c1c1c 40%, #111 100%);
    border-right: 1px solid rgba(229,9,20,0.3);
    z-index: 10;
}
section[data-testid="stSidebar"] .block-container { padding-top: 2rem; }
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p { color: #ccc !important; font-size: 13px; font-weight: 500; }

.stButton > button {
    background: linear-gradient(135deg, #E50914 0%, #b20710 100%) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    font-size: 15px !important;
    width: 100% !important;
    padding: 14px 0 !important;
    box-shadow: 0 4px 20px rgba(229,9,20,0.45) !important;
    cursor: pointer !important;
    transition: all 0.3s ease;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #ff1a24 0%, #c50811 100%) !important;
    box-shadow: 0 6px 28px rgba(229,9,20,0.65) !important;
    transform: translateY(-2px);
}

hr { border-color: rgba(229,9,20,0.2) !important; margin: 1.5rem 0 !important; }
[data-testid="stMetricValue"] { color: #E50914 !important; font-size: 28px !important; font-weight: 800 !important; }
[data-testid="stMetricLabel"] { color: #888 !important; font-size: 12px !important; }
</style>
""", unsafe_allow_html=True)

# Initialize Session State for Multi-Slide Navigation
if "active_slide" not in st.session_state:
    st.session_state.active_slide = "Welcome"

# DATA LOADING
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("netflix_titles.csv")
    except FileNotFoundError:
        data = {
            "title": ["Chelsea", "Queens of Comedy", "Gangs of Hassepur", "Ari Shaffir: Double Negative", "Shine On with Reese", "Dinner for Five"],
            "type": ["TV Show", "TV Show", "TV Show", "TV Show", "TV Show", "TV Show"],
            "cast": ["Not Available", "Not Available", "Ragini Khanna, Mandira Bedi, Tanishaa Mukerji", "Ari Shaffir", "Reese Witherspoon", "Not Available"],
            "listed_in": ["Stand-Up Comedy & Talk Shows", "International TV Shows, Stand-Up Comedy & Talk Shows", "International TV Shows, Stand-Up Comedy & Talk Shows", "Stand-Up Comedy & Talk Shows", "Docuseries, Stand-Up Comedy & Talk Shows", "Stand-Up Comedy & Talk Shows"],
            "description": [
                "It's not her first talk show, but it is a first of its kind. Ideas, people and places that fascinate her, all in her unique style.",
                "Eight women perform in front of celebrity judges and compete for the title of India’s top female stand-up comedian.",
                "Training a keen eye on hot-button political topics, this variety show features stand-up comedy, sketches and sarcastic celebrity impersonations.",
                "Wry yet thoughtful, comedian Ari Shaffir brings his edgy humor to two fast-paced stand-up specials about children and adulthood.",
                "In a talk show straight from the heart, actor and producer Reese Witherspoon visits with groundbreaking women to discuss their inspiring journeys.",
                "In each episode, four celebrities join host Jon Favreau for dinner and share revealing stories about both show business and their personal lives."
            ],
            "rating": ["TV-MA", "TV-MA", "TV-PG", "TV-MA", "TV-MA", "TV-MA"],
            "duration": ["2 Seasons", "1 Season", "1 Season", "1 Season", "1 Season", "1 Season"],
            "director": ["Unknown Director", "Unknown Director", "Unknown Director", "Eric Abrams", "Unknown Director", "Unknown Director"],
            "country": ["United States", "Global", "India", "United States", "United States", "United States"],
            "release_year": [2017, 2017, 2014, 2017, 2018, 2007]
        }
        df = pd.DataFrame(data)

    df["cast"] = df["cast"].fillna("Not Available")
    df["listed_in"] = df["listed_in"].fillna("")
    df["description"] = df["description"].fillna("")
    df["rating"] = df["rating"].fillna("PG")
    df["duration"] = df["duration"].fillna("90 min")
    df["director"] = df["director"].fillna("Unknown Director")
    df["country"] = df["country"].fillna("Global")
    df["release_year"] = pd.to_numeric(df["release_year"], errors="coerce").fillna(2020).astype(int)
    return df

df = load_data()

# HELPERS
AGE_RATING_MAP = {
    "kids": {"TV-Y", "TV-Y7", "TV-Y7-FV", "G", "TV-G", "PG", "TV-PG"},
    "teen": {"TV-Y", "TV-Y7", "G", "TV-G", "PG", "TV-PG", "PG-13", "TV-14"},
    "adult": {"PG", "TV-PG", "PG-13", "TV-14", "TV-MA", "R", "NC-17", "NR", "UR"},
    "senior": {"G", "TV-G", "PG", "TV-PG", "PG-13", "TV-14", "TV-MA", "R"},
}

MOOD_GENRE_MAP = {
    "happy": "Comedy Animation Family",
    "sad": "Dramas Romantic Drama Tearjerker",
    "thrilled": "Thrillers Action Adventure Crime",
    "excited": "Action Adventure Sci-Fi Fantasy",
    "relaxed": "Stand-Up Comedy Talk Show Reality",
    "romantic": "Romantic Movies Romance Dramas",
    "curious": "Documentaries Science Nature True Crime",
    "scared": "Horror Thrillers Suspense Dark",
    "bored": "Reality TV Game Shows Stand-Up Comedy",
    "inspired": "Documentaries Biographical Sports Motivational",
    "nostalgic": "Classic Movies Vintage Retro",
    "adventurous": "Adventure Action Travel International",
}

PRICE_MAP = {"Movie": 3.99, "TV Show": 4.99}

def age_to_group(age):
    if age < 13: return "kids"
    elif age < 18: return "teen"
    elif age < 60: return "adult"
    else: return "senior"

def parse_duration(dur_str):
    s = str(dur_str)
    if "min" in s:
        try: return int(s.replace(" min", "").strip())
        except: return 90
    elif "Season" in s:
        try: return min(int(s.split(" ")[0]) * 45, 999)
        except: return 60
    return 90

def expand_mood_query(mood):
    mood_lower = mood.lower().strip()
    extra = ""
    for key, genres in MOOD_GENRE_MAP.items():
        if key in mood_lower:
            extra += " " + genres
    return f"{mood} {extra}".strip()

def get_recommendations(mood, themes, max_duration, max_budget, user_age, content_type, top_n=6):
    df_work = df.copy()
    df_work["duration_mins"] = df_work["duration"].apply(parse_duration)

    if content_type != "Both":
        df_work = df_work[df_work["type"] == content_type]

    dur_f = df_work[df_work["duration_mins"] <= max_duration]
    if len(dur_f) >= top_n:
        df_work = dur_f

    allowed = AGE_RATING_MAP.get(age_to_group(user_age), AGE_RATING_MAP["adult"])
    age_f = df_work[df_work["rating"].isin(allowed)]
    if len(age_f) >= top_n:
        df_work = age_f

    df_work["simulated_price"] = df_work["type"].map(PRICE_MAP).fillna(3.99)
    budget_f = df_work[df_work["simulated_price"] <= max_budget]
    if len(budget_f) >= top_n:
        df_work = budget_f

    if df_work.empty:
        return pd.DataFrame()

    corpus = (
        df_work["listed_in"] + " " +
        df_work["description"] + " " +
        df_work["cast"].apply(lambda x: x.replace(",", " "))
    )
    sub_vec = TfidfVectorizer(stop_words="english", max_features=12000, ngram_range=(1, 2), sublinear_tf=True)
    sub_matrix = sub_vec.fit_transform(corpus)

    expanded_mood = expand_mood_query(mood) if mood else ""
    query = f"{expanded_mood} {themes}".strip() or "popular entertainment"
    query_vec = sub_vec.transform([query])
    sim_scores = cosine_similarity(query_vec, sub_matrix).flatten()

    rng_seed = hash(f"{mood}|{themes}|{max_duration}|{user_age}|{content_type}") % (2**32)
    rng = np.random.default_rng(rng_seed)
    noise = rng.uniform(0, 0.04, size=len(sim_scores))
    combined = sim_scores + noise

    df_work = df_work.copy()
    df_work["similarity_score"] = combined

    top_pool = df_work.nlargest(top_n * 5, "similarity_score")
    seen_genres = set()
    selected = []
    for _, row in top_pool.iterrows():
        genres = set(g.strip() for g in row["listed_in"].split(","))
        overlap = len(genres & seen_genres)
        if overlap <= 1 or len(selected) < top_n // 2:
            selected.append(row)
            seen_genres.update(genres)
        if len(selected) == top_n:
            break

    return pd.DataFrame(selected) if selected else pd.DataFrame()

# --- TOP NAVIGATION TABS (3 SLIDES) ---
col_nav1, col_nav2, col_nav3 = st.columns(3)
with col_nav1:
    if st.button("🌟 Slide 1: Welcome"):
        st.session_state.active_slide = "Welcome"
with col_nav2:
    if st.button("🎛️ Slide 2: Data Input"):
        st.session_state.active_slide = "Input"
with col_nav3:
    if st.button("🎯 Slide 3: AI Recommendations"):
        st.session_state.active_slide = "Results"

st.markdown("<hr>", unsafe_allow_html=True)

# ==========================================
# SLIDE 1: WELCOME PAGE
# ==========================================
if st.session_state.active_slide == "Welcome":
    st.markdown("""
    <div style="text-align:center; padding: 4rem 1rem;">
        <div style="font-size: 4rem; margin-bottom: 1rem;">🎬</div>
        <h1 style="font-size: 3.5rem; font-weight: 900; background: linear-gradient(135deg,#E50914,#ff5733); -webkit-background-clip:text; -webkit-text-fill-color:transparent; margin-bottom: 0.5rem;">
            Netflix AI Recommender
        </h1>
        <p style="font-size: 1.2rem; color: #aaa; font-weight: 500; letter-spacing: 0.5px; margin-bottom: 2.5rem;">
            A project by <span style="color: #E50914; font-weight: 700;">Randil</span>
        </p>
        <div style="max-width: 600px; margin: 0 auto; background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.08); border-radius: 16px; padding: 2rem;">
            <p style="color: #ccc; font-size: 1rem; line-height: 1.6; margin-bottom: 1.5rem;">
                Experience the next generation of content curation tailored precisely using mood intelligence, age filters, time management, and budget tracking.
            </p>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    col_cta1, col_cta2, col_cta3 = st.columns([1, 2, 1])
    with col_cta2:
        if st.button("👉 Proceed to Preferences Setup"):
            st.session_state.active_slide = "Input"
            st.rerun()

# ==========================================
# SLIDE 2: ENTER THE DATA (PREFERENCES)
# ==========================================
elif st.session_state.active_slide == "Input":
    st.markdown("""
    <div style="text-align:center; padding: 1rem 0 2rem 0;">
        <h2 style="font-size: 2.2rem; font-weight: 800; color: #fff;">Customize Your Experience</h2>
        <p style="color: #888; font-size: 0.95rem;">Configure your unique watch parameters below</p>
    </div>
    """, unsafe_allow_html=True)

    col_form1, col_form2 = st.columns(2, gap="large")

    with col_form1:
        st.markdown("#### 👤 Audience Profile")
        user_age = st.slider("Your Age", 5, 90, 25, key="age_slider_main", help="Filters age-appropriate content ratings")
        
        st.markdown("#### ⏱️ Time Constraints")
        available_time = st.slider("Available Time (minutes)", 10, 300, 90, key="time_slider_main")

        st.markdown("#### 💰 Budget Settings")
        budget = st.slider("Max Rental Budget ($)", 0.0, 15.0, 5.0, step=0.5, key="budget_slider_main")

    with col_form2:
        st.markdown("#### 🎭 Emotional State & Themes")
        user_mood = st.text_input("Current Mood", placeholder="e.g., thrilled, relaxed, nostalgic…", key="mood_input_main")
        favorite_themes = st.text_input("Favourite Themes / Genres", placeholder="e.g., Sci-Fi, Crime, Romance…", key="themes_input_main")
        content_type = st.selectbox("Preferred Content Type", ["Both", "Movie", "TV Show"], key="type_select_main")

    st.markdown("<br>", unsafe_allow_html=True)
    col_b1, col_b2, col_b3 = st.columns([1, 2, 1])
    with col_b2:
        if st.button("🚀 Generate AI Recommendations"):
            if not user_mood.strip() and not favorite_themes.strip():
                st.warning("⚠️ Please enter at least a mood or a theme to proceed.")
            else:
                st.session_state.user_age = user_age
                st.session_state.available_time = available_time
                st.session_state.user_mood = user_mood
                st.session_state.favorite_themes = favorite_themes
                st.session_state.budget = budget
                st.session_state.content_type = content_type
                st.session_state.active_slide = "Results"
                st.rerun()

# ==========================================
# SLIDE 3: LOADING & FINAL RECOMMENDATIONS
# ==========================================
elif st.session_state.active_slide == "Results":
    u_age = st.session_state.get("user_age", 25)
    u_time = st.session_state.get("available_time", 90)
    u_mood = st.session_state.get("user_mood", "relaxed")
    u_themes = st.session_state.get("favorite_themes", "Comedy")
    u_budget = st.session_state.get("budget", 5.0)
    u_type = st.session_state.get("content_type", "Both")

    # Animated loading simulation steps
    loading_container = st.empty()
    with loading_container.container():
        st.markdown("""
        <div style="text-align:center; padding: 5rem 1rem;">
            <div style="font-size: 3rem;">⚡</div>
            <h3 style="color: #fff; margin-top: 1rem; font-weight: 700;">Running AI Engine...</h3>
            <p style="color: #888; font-size: 14px;">Analyzing vector matrices across catalogue...</p>
        </div>
        """, unsafe_allow_html=True)
        time.sleep(0.6)
        
        st.markdown("""
        <div style="text-align:center; padding: 5rem 1rem;">
            <div style="font-size: 3rem;">🔍</div>
            <h3 style="color: #fff; margin-top: 1rem; font-weight: 700;">Finding Best Suggestions...</h3>
            <p style="color: #888; font-size: 14px;">Filtering based on mood, duration, and safety ratings...</p>
        </div>
        """, unsafe_allow_html=True)
        time.sleep(0.6)
    
    loading_container.empty()

    results = get_recommendations(
        mood=u_mood.strip(),
        themes=u_themes.strip(),
        max_duration=u_time,
        max_budget=u_budget,
        user_age=u_age,
        content_type=u_type,
    )

    if results.empty:
        st.error("😕 No titles matched your filters. Try relaxing your constraints.")
        if st.button("⬅️ Modify Preferences"):
            st.session_state.active_slide = "Input"
            st.rerun()
    else:
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, rgba(229,9,20,0.15) 0%, rgba(20,20,20,0.9) 100%); border: 1px solid rgba(229,9,20,0.35); border-radius: 14px; padding: 1.2rem 1.8rem; margin-bottom: 1.8rem; display: flex; align-items: center; gap: 1rem;">
            <span style="font-size: 2.2rem;">🏆</span>
            <div>
                <div style="font-size: 1.3rem; font-weight: 800; color: #fff;">Top {len(results)} Curated Picks For You</div>
                <div style="color:#888; font-size:13px; margin-top:3px;">
                    Mood: <span style="color:#E50914;">{u_mood or '—'}</span> &nbsp;·&nbsp; Themes: <span style="color:#E50914;">{u_themes or '—'}</span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        MATCH_COLORS = ["#46d369", "#f5c518", "#E50914", "#1db954", "#4ea1f3", "#ff7b54"]
        RANK_LABELS = ["🥇", "🥈", "🥉", "4️⃣", "5️⃣", "6️⃣"]

        for i, (_, row) in enumerate(results.iterrows()):
            score_pct = max(int(min(row["similarity_score"] * 420, 100)), 15)
            match_color = MATCH_COLORS[i % len(MATCH_COLORS)]
            rank = RANK_LABELS[i] if i < len(RANK_LABELS) else f"#{i+1}"

            genres = [g.strip() for g in row["listed_in"].split(",") if g.strip()]
            pills_html = "".join(
                f'<span style="background:rgba(229,9,20,0.18);color:#E50914;border:1px solid rgba(229,9,20,0.4);border-radius:20px;padding:2px 10px;font-size:11px;font-weight:600;white-space:nowrap;margin-right:4px;">{g}</span>'
                for g in genres[:5]
            )

            cast_list = [c.strip() for c in row["cast"].split(",") if c.strip()]
            cast_preview = ", ".join(cast_list[:4])
            if len(cast_list) > 4:
                cast_preview += f" +{len(cast_list)-4} more"

            type_bg = "linear-gradient(135deg,#E50914,#b20710)" if row["type"] == "Movie" else "linear-gradient(135deg,#1565c0,#0d47a1)"
            worth_reason = f"Fits your criteria perfectly with strong thematic alignment in {genres[0] if genres else 'entertainment'} and fits smoothly within your time block."

            # Rendered cleanly using native Streamlit columns and containers to completely avoid markdown raw code output bugs
            with st.container():
                st.markdown(f"""
                <div style="background: linear-gradient(135deg, #1a1a1a 0%, #1f1f1f 100%); border: 1px solid rgba(255,255,255,0.08); border-left: 4px solid {match_color}; border-radius: 16px; padding: 1.6rem 1.8rem; margin-bottom: 1.4rem; box-shadow: 0 8px 32px rgba(0,0,0,0.4);">
                    <div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:8px;">
                        <div style="display:flex; align-items:center; gap:10px;">
                            <span style="font-size:1.7rem; line-height:1;">{rank}</span>
                            <div>
                                <span style="background:{type_bg};color:#fff;padding:3px 10px;border-radius:20px;font-size:11px;font-weight:700;">{row["type"].upper()}</span>
                                <span style="background:rgba(255,255,255,0.06);color:#aaa;padding:3px 10px;border-radius:20px;font-size:11px;font-weight:600;margin-left:6px;">{row["rating"]}</span>
                            </div>
                        </div>
                        <div style="background:rgba(70,211,105,0.12);border:1px solid {match_color};border-radius:20px;padding:4px 14px;font-size:12px;font-weight:700;color:{match_color};">
                            ✦ {score_pct}% Match
                        </div>
                    </div>

                    <div style="font-size:1.35rem;font-weight:800;color:#fff;margin:0.9rem 0 0.3rem;line-height:1.2;">
                        {row["title"]} <span style="font-size:0.9rem;color:#666;font-weight:400;">({row["release_year"]})</span>
                    </div>

                    <div style="color:#888;font-size:12.5px;margin-bottom:0.8rem;display:flex;gap:18px;flex-wrap:wrap;">
                        <span>🌐 {str(row["country"]).split(",")[0].strip()}</span>
                        <span>⏳ {row["duration"]}</span>
                        <span>🎬 {row["director"]}</span>
                    </div>

                    <div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:0.9rem;">{pills_html}</div>

                    <p style="color:#ccc;font-size:13.5px;line-height:1.65;margin-bottom:0.8rem;border-left:2px solid rgba(255,255,255,0.1);padding-left:10px;">
                        {row["description"]}
                    </p>

                    <div style="background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.06); border-radius: 8px; padding: 10px 14px; margin-bottom: 1rem; font-size: 12.5px; color: #ddd;">
                        💡 <strong style="color: #fff;">Why it's worth your time:</strong> {worth_reason}
                    </div>

                    <div style="color:#777;font-size:12px;margin-bottom:1rem;">
                        🎭 <span style="color:#aaa;">{cast_preview}</span>
                    </div>

                    <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px;margin-top:0.5rem;border-top:1px solid rgba(255,255,255,0.07);padding-top:0.9rem;">
                        <div>
                            <span style="color:#555;font-size:11px;font-weight:600;letter-spacing:0.5px;">ESTIMATED PRICE</span>
                            <div style="color:{match_color};font-size:1.4rem;font-weight:800;margin-top:2px;">
                                ${row["simulated_price"]:.2f} <span style="font-size:11px;color:#555;font-weight:400;">/ rental</span>
                            </div>
                        </div>
                        <div style="flex:1;min-width:140px;">
                            <div style="color:#555;font-size:11px;font-weight:600;letter-spacing:0.5px;margin-bottom:5px;">RELEVANCE</div>
                            <div style="background:rgba(255,255,255,0.08);border-radius:100px;height:8px;overflow:hidden;">
                                <div style="width:{score_pct}%;height:100%;background:linear-gradient(90deg,{match_color},rgba(70,211,105,0.3));border-radius:100px;"></div>
                            </div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        if st.button("🔄 Adjust Inputs & Search Again"):
            st.session_state.active_slide = "Input"
            st.rerun()
```eof
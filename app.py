import streamlit as st
import pandas as pd
import pickle
import time
import sqlite3
import hashlib
import os
from datetime import datetime

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Autism Predictor · ASD Predictor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─── Database Setup ──────────────────────────────────────────────────────────
DB_PATH = "neuroscan.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            email TEXT,
            full_name TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            age INTEGER,
            gender TEXT,
            ethnicity TEXT,
            jaundice TEXT,
            autism_family TEXT,
            country TEXT,
            used_app TEXT,
            aq_score INTEGER,
            a1 TEXT, a2 TEXT, a3 TEXT, a4 TEXT, a5 TEXT,
            a6 TEXT, a7 TEXT, a8 TEXT, a9 TEXT, a10 TEXT,
            prediction INTEGER,
            probability REAL,
            notes TEXT,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    """)
    # Add notes column if it doesn't exist (for existing DBs)
    try:
        c.execute("ALTER TABLE predictions ADD COLUMN notes TEXT")
    except Exception:
        pass
    conn.commit()
    conn.close()

init_db()

# ─── Auth Helpers ────────────────────────────────────────────────────────────
def hash_password(pw: str) -> str:
    return hashlib.sha256(pw.encode()).hexdigest()

def register_user(username, password, email, full_name):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    try:
        c.execute(
            "INSERT INTO users (username, password, email, full_name) VALUES (?,?,?,?)",
            (username.strip(), hash_password(password), email.strip(), full_name.strip())
        )
        conn.commit()
        return True, "Account created successfully!"
    except sqlite3.IntegrityError:
        return False, "Username already taken."
    finally:
        conn.close()

def login_user(username, password):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "SELECT id, username, full_name, email FROM users WHERE username=? AND password=?",
        (username.strip(), hash_password(password))
    )
    user = c.fetchone()
    conn.close()
    return user  # (id, username, full_name, email) or None

def save_prediction(user_id, inputs, pred, prob, notes=""):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        INSERT INTO predictions
        (user_id, age, gender, ethnicity, jaundice, autism_family, country, used_app, aq_score,
         a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, prediction, probability, notes)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """, (
        user_id, inputs['age'], inputs['gender'], inputs['ethnicity'],
        inputs['jaundice'], inputs['autism'], inputs['country'],
        inputs['used_app'], inputs['result'],
        inputs['A1'], inputs['A2'], inputs['A3'], inputs['A4'], inputs['A5'],
        inputs['A6'], inputs['A7'], inputs['A8'], inputs['A9'], inputs['A10'],
        int(pred), float(prob), notes
    ))
    conn.commit()
    conn.close()

def get_user_predictions(user_id):
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT * FROM predictions WHERE user_id=? ORDER BY timestamp DESC",
        conn, params=(user_id,)
    )
    conn.close()
    return df

def delete_prediction(pred_id, user_id):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM predictions WHERE id=? AND user_id=?", (pred_id, user_id))
    conn.commit()
    conn.close()

def update_user_profile(user_id, email, full_name):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("UPDATE users SET email=?, full_name=? WHERE id=?", (email, full_name, user_id))
    conn.commit()
    conn.close()

def change_password(user_id, old_pw, new_pw):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT id FROM users WHERE id=? AND password=?", (user_id, hash_password(old_pw)))
    if c.fetchone():
        c.execute("UPDATE users SET password=? WHERE id=?", (hash_password(new_pw), user_id))
        conn.commit()
        conn.close()
        return True
    conn.close()
    return False

# ─── Load Models ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    model = pickle.load(open("best_model.pkl", "rb"))
    encoders = pickle.load(open("encoder.pkl", "rb"))
    return model, encoders

try:
    model, encoders = load_models()
    MODEL_OK = True
except Exception:
    MODEL_OK = False
    model, encoders = None, {}

# ─── Session State Init ───────────────────────────────────────────────────────
for key, default in {
    "logged_in": False,
    "user": None,       # (id, username, full_name, email)
    "page": "login",    # login | register | predict | history | profile
    "last_result": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ─── Global CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:ital,wght@0,300;0,400;0,500;1,300&display=swap');

:root {
  --bg: #05080f;
  --surface: #0c1220;
  --surface2: #111827;
  --border: rgba(99,179,237,0.12);
  --accent: #38bdf8;
  --accent2: #818cf8;
  --accent3: #34d399;
  --danger: #f87171;
  --warn: #fbbf24;
  --text: #e2e8f0;
  --muted: #64748b;
  --card-glow: 0 0 40px rgba(56,189,248,0.06);
}

html, body, [class*="css"] {
  font-family: 'DM Sans', sans-serif;
  background-color: var(--bg) !important;
  color: var(--text) !important;
}

#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 1.5rem 2.5rem 4rem !important; max-width: 1200px !important; }

/* ── Topbar ── */
.topbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0.9rem 0 1.4rem;
  border-bottom: 1px solid var(--border);
  margin-bottom: 2rem;
}
.topbar-brand {
  font-family: 'Syne', sans-serif;
  font-size: 1.15rem;
  font-weight: 800;
  color: #fff;
  letter-spacing: -0.01em;
}
.topbar-brand span { color: var(--accent); }
.topbar-nav { display: flex; gap: 0.4rem; }
.topbar-user {
  font-size: 0.82rem;
  color: var(--muted);
}
.topbar-user strong { color: var(--text); }

/* ── Auth Container ── */
.auth-wrap {
  max-width: 440px;
  margin: 4rem auto;
}
.auth-logo {
  text-align: center;
  margin-bottom: 2rem;
}
.auth-logo h1 {
  font-family: 'Syne', sans-serif !important;
  font-size: 2.2rem !important;
  font-weight: 800 !important;
  color: #fff !important;
  margin: 0.4rem 0 0.2rem !important;
}
.auth-logo h1 span { color: var(--accent); }
.auth-logo p { color: var(--muted); font-size: 0.9rem; }
.auth-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 20px;
  padding: 2rem;
  box-shadow: var(--card-glow);
}
.auth-title {
  font-family: 'Syne', sans-serif;
  font-size: 1.2rem;
  font-weight: 700;
  color: #fff;
  margin-bottom: 0.3rem;
}
.auth-sub { color: var(--muted); font-size: 0.85rem; margin-bottom: 1.6rem; }

/* ── Hero ── */
.hero {
  text-align: center;
  padding: 2.5rem 1rem 1.5rem;
  position: relative;
}
.hero::before {
  content: '';
  position: absolute;
  top: 0; left: 50%;
  transform: translateX(-50%);
  width: 600px; height: 260px;
  background: radial-gradient(ellipse, rgba(56,189,248,0.09) 0%, transparent 70%);
  pointer-events: none;
}
.hero-badge {
  display: inline-block;
  font-size: 0.72rem;
  font-weight: 500;
  letter-spacing: 0.18em;
  text-transform: uppercase;
  color: var(--accent);
  background: rgba(56,189,248,0.08);
  border: 1px solid rgba(56,189,248,0.2);
  border-radius: 100px;
  padding: 0.3rem 0.9rem;
  margin-bottom: 1rem;
}
.hero h1 {
  font-family: 'Syne', sans-serif !important;
  font-size: clamp(2rem, 4.5vw, 3.2rem) !important;
  font-weight: 800 !important;
  line-height: 1.1 !important;
  letter-spacing: -0.02em !important;
  color: #fff !important;
  margin: 0 0 0.8rem !important;
}
.hero h1 span { color: var(--accent); }
.hero p { font-size: 0.98rem; color: var(--muted); max-width: 500px; margin: 0 auto 2rem; line-height: 1.7; }

/* ── Section Label ── */
.section-label {
  font-family: 'Syne', sans-serif;
  font-size: 0.68rem;
  font-weight: 700;
  letter-spacing: 0.2em;
  text-transform: uppercase;
  color: var(--accent);
  margin-bottom: 1.2rem;
  display: flex;
  align-items: center;
  gap: 0.6rem;
}
.section-label::after { content: ''; flex: 1; height: 1px; background: var(--border); }

/* ── Cards ── */
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 1.6rem;
  box-shadow: var(--card-glow);
  margin-bottom: 1.2rem;
}
.card-title {
  font-family: 'Syne', sans-serif;
  font-size: 0.78rem;
  font-weight: 700;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: var(--muted);
  margin-bottom: 1rem;
}

/* ── Stat cards ── */
.stat-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; margin-bottom: 1.6rem; }
.stat-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 1.2rem 1rem;
  text-align: center;
}
.stat-num {
  font-family: 'Syne', sans-serif;
  font-size: 1.9rem;
  font-weight: 800;
  line-height: 1;
  margin-bottom: 0.3rem;
}
.stat-label { font-size: 0.75rem; color: var(--muted); }

/* ── History table ── */
.hist-row {
  display: flex;
  align-items: center;
  gap: 1rem;
  padding: 0.9rem 1rem;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  margin-bottom: 0.6rem;
  font-size: 0.87rem;
}
.hist-badge {
  padding: 0.2rem 0.7rem;
  border-radius: 100px;
  font-family: 'Syne', sans-serif;
  font-size: 0.7rem;
  font-weight: 700;
  white-space: nowrap;
}
.badge-pos { background: rgba(248,113,113,0.12); color: #f87171; border: 1px solid rgba(248,113,113,0.25); }
.badge-neg { background: rgba(52,211,153,0.1); color: #34d399; border: 1px solid rgba(52,211,153,0.2); }

/* ── Buttons ── */
div[data-testid="stButton"] > button {
  width: 100%;
  padding: 0.75rem 1.5rem !important;
  font-family: 'Syne', sans-serif !important;
  font-size: 0.88rem !important;
  font-weight: 700 !important;
  letter-spacing: 0.05em !important;
  background: linear-gradient(135deg, var(--accent) 0%, var(--accent2) 100%) !important;
  color: #05080f !important;
  border: none !important;
  border-radius: 10px !important;
  cursor: pointer !important;
  transition: all 0.2s ease !important;
  box-shadow: 0 4px 20px rgba(56,189,248,0.22) !important;
}
div[data-testid="stButton"] > button:hover {
  transform: translateY(-2px) !important;
  box-shadow: 0 8px 28px rgba(56,189,248,0.36) !important;
}

/* ── Streamlit widget overrides ── */
.stSelectbox [data-baseweb="select"] > div {
  background: var(--surface2) !important;
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
  color: var(--text) !important;
}
.stSlider > div > div > div > div { background: var(--accent) !important; }
div[data-testid="stTextInput"] input,
div[data-testid="stTextArea"] textarea {
  background: var(--surface2) !important;
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
  color: var(--text) !important;
}

/* ── Result cards ── */
.result-positive {
  background: linear-gradient(135deg, rgba(248,113,113,0.08), rgba(248,113,113,0.02));
  border: 1px solid rgba(248,113,113,0.25);
  border-radius: 16px;
  padding: 1.8rem;
  text-align: center;
}
.result-negative {
  background: linear-gradient(135deg, rgba(52,211,153,0.08), rgba(52,211,153,0.02));
  border: 1px solid rgba(52,211,153,0.25);
  border-radius: 16px;
  padding: 1.8rem;
  text-align: center;
}
.result-icon { font-size: 2.5rem; margin-bottom: 0.6rem; }
.result-title { font-family: 'Syne', sans-serif; font-size: 1.4rem; font-weight: 800; margin-bottom: 0.3rem; }
.result-sub { color: var(--muted); font-size: 0.88rem; }

/* ── Prob meter ── */
.prob-bar-wrap { background: var(--surface2); border-radius: 100px; height: 8px; margin: 1.2rem 0 0.4rem; overflow: hidden; }
.prob-bar-fill { height: 100%; border-radius: 100px; background: linear-gradient(90deg, var(--accent2), var(--danger)); }
.prob-labels { display: flex; justify-content: space-between; font-size: 0.72rem; color: var(--muted); }

/* ── Info box ── */
.info-box {
  background: rgba(56,189,248,0.04);
  border: 1px solid rgba(56,189,248,0.12);
  border-left: 3px solid var(--accent);
  border-radius: 10px;
  padding: 0.9rem 1.1rem;
  font-size: 0.86rem;
  color: var(--muted);
  line-height: 1.65;
  margin-top: 1rem;
}

/* ── Step items ── */
.step { display: flex; align-items: center; gap: 0.8rem; margin-bottom: 0.8rem; }
.step-num {
  width: 26px; height: 26px; border-radius: 50%;
  background: rgba(56,189,248,0.1); border: 1px solid rgba(56,189,248,0.2);
  display: flex; align-items: center; justify-content: center;
  font-family: 'Syne', sans-serif; font-size: 0.7rem; font-weight: 700; color: var(--accent); flex-shrink: 0;
}
.step-text { font-size: 0.85rem; color: var(--muted); }

.divider { height: 1px; background: var(--border); margin: 1.6rem 0; }

@keyframes fadeUp { from { opacity: 0; transform: translateY(16px); } to { opacity: 1; transform: translateY(0); } }
.anim-1 { animation: fadeUp 0.45s ease both; }
.anim-2 { animation: fadeUp 0.45s 0.08s ease both; }
.anim-3 { animation: fadeUp 0.45s 0.16s ease both; }
.anim-4 { animation: fadeUp 0.45s 0.24s ease both; }

/* ── Profile ── */
.profile-avatar {
  width: 72px; height: 72px; border-radius: 50%;
  background: linear-gradient(135deg, var(--accent), var(--accent2));
  display: flex; align-items: center; justify-content: center;
  font-family: 'Syne', sans-serif; font-size: 1.8rem; font-weight: 800; color: #05080f;
  margin-bottom: 0.8rem;
}
</style>
""", unsafe_allow_html=True)


# ─── Nav Button Helper ────────────────────────────────────────────────────────
def nav_btn(label, target, style=""):
    """Tiny inline nav button — uses a form to avoid full rerun flicker."""
    if st.button(label, key=f"nav_{target}_{label}"):
        st.session_state.page = target
        st.rerun()


# ─── Topbar ──────────────────────────────────────────────────────────────────
def render_topbar():
    user = st.session_state.user
    name = user[2] if user else ""
    uname = user[1] if user else ""

    st.markdown(f"""
    <div class="topbar">
      <div class="topbar-brand">🧠 ASD<span>Predictor</span></div>
      <div class="topbar-user">Signed in as <strong>{name or uname}</strong></div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4, c5 = st.columns([2, 1, 1, 1, 1])
    with c2:
        if st.button("🔬 Predict", key="top_predict"):
            st.session_state.page = "predict"
            st.rerun()
    with c3:
        if st.button("📋 History", key="top_history"):
            st.session_state.page = "history"
            st.rerun()
    with c4:
        if st.button("👤 Profile", key="top_profile"):
            st.session_state.page = "profile"
            st.rerun()
    with c5:
        if st.button("🚪 Logout", key="top_logout"):
            st.session_state.logged_in = False
            st.session_state.user = None
            st.session_state.page = "login"
            st.session_state.last_result = None
            st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: LOGIN
# ═══════════════════════════════════════════════════════════════════════════════
def page_login():
    st.markdown("""
    <div class="auth-wrap anim-1">
      <div class="auth-logo">
        <div style="font-size:2.5rem">🧠</div>
        <h1>ASD<span>Predictor</span></h1>
        <p>AI-powered ASD screening platform</p>
      </div>
    """, unsafe_allow_html=True)

    with st.container():
        st.markdown('<div class="auth-card">', unsafe_allow_html=True)
        st.markdown('<div class="auth-title">Welcome back</div>', unsafe_allow_html=True)
        st.markdown('<div class="auth-sub">Sign in to access your screening history</div>', unsafe_allow_html=True)

        username = st.text_input("Username", placeholder="your_username", key="li_user")
        password = st.text_input("Password", type="password", placeholder="••••••••", key="li_pass")

        if st.button("Sign In →", key="login_btn"):
            if not username or not password:
                st.error("Please fill in all fields.")
            else:
                user = login_user(username, password)
                if user:
                    st.session_state.logged_in = True
                    st.session_state.user = user
                    st.session_state.page = "predict"
                    st.rerun()
                else:
                    st.error("Invalid username or password.")

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        st.markdown('<p style="text-align:center; color:var(--muted); font-size:0.85rem">Don\'t have an account?</p>', unsafe_allow_html=True)

        if st.button("Create Account", key="go_register"):
            st.session_state.page = "register"
            st.rerun()

        st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: REGISTER
# ═══════════════════════════════════════════════════════════════════════════════
def page_register():
    st.markdown("""
    <div class="auth-wrap anim-1">
      <div class="auth-logo">
        <div style="font-size:2.5rem">🧠</div>
        <h1>Neuro<span>Scan</span></h1>
        <p>Create your screening account</p>
      </div>
    """, unsafe_allow_html=True)

    with st.container():
        st.markdown('<div class="auth-card">', unsafe_allow_html=True)
        st.markdown('<div class="auth-title">Create Account</div>', unsafe_allow_html=True)
        st.markdown('<div class="auth-sub">Fill in your details to get started</div>', unsafe_allow_html=True)

        full_name = st.text_input("Full Name", placeholder="Jane Doe", key="reg_name")
        email     = st.text_input("Email", placeholder="jane@example.com", key="reg_email")
        username  = st.text_input("Username", placeholder="jane_doe", key="reg_user")
        password  = st.text_input("Password", type="password", placeholder="Min. 6 characters", key="reg_pass")
        confirm   = st.text_input("Confirm Password", type="password", placeholder="Re-enter password", key="reg_confirm")

        if st.button("Register →", key="register_btn"):
            if not all([full_name, email, username, password, confirm]):
                st.error("Please fill in all fields.")
            elif len(password) < 6:
                st.error("Password must be at least 6 characters.")
            elif password != confirm:
                st.error("Passwords do not match.")
            else:
                ok, msg = register_user(username, password, email, full_name)
                if ok:
                    st.success(msg + " Please sign in.")
                    time.sleep(1)
                    st.session_state.page = "login"
                    st.rerun()
                else:
                    st.error(msg)

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        if st.button("← Back to Sign In", key="go_login"):
            st.session_state.page = "login"
            st.rerun()

        st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: PREDICT
# ═══════════════════════════════════════════════════════════════════════════════
def page_predict():
    render_topbar()

    st.markdown("""
    <div class="hero anim-1">
      <div class="hero-badge">🧬 AI-Powered Screening Tool</div>
      <h1>Autism Spectrum<br><span>Disorder Predictor</span></h1>
      <p>Answer the behavioural questionnaire and provide demographic details to receive an instant ASD likelihood assessment.</p>
    </div>
    """, unsafe_allow_html=True)

    if not MODEL_OK:
        st.error("⚠️ Model files not found (best_model.pkl / encoder.pkl). Please ensure they are in the working directory.")
        return

    left, right = st.columns([3, 2], gap="large")

    with left:
        st.markdown('<div class="section-label anim-2">01 · Behavioural Questions (AQ-10)</div>', unsafe_allow_html=True)

        questions = [
            ("A1", "Notices small sounds others don't"),
            ("A2", "Focuses on the whole picture, not details"),
            ("A3", "Can easily multitask"),
            ("A4", "Switches between activities easily"),
            ("A5", "Knows if someone listening is bored"),
            ("A6", "Can tell when someone wants to break in a conversation"),
            ("A7", "Reads between the lines"),
            ("A8", "Finds social situations easy"),
            ("A9", "Makes friends easily"),
            ("A10", "Finds it hard to keep up with a conversation"),
        ]

        answers = {}
        cols_q = st.columns(2)
        for i, (key, label) in enumerate(questions):
            with cols_q[i % 2]:
                answers[key] = st.selectbox(f"**{key}** — {label}", ["Yes", "No"], key=f"q_{key}")

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="section-label anim-3">02 · Demographic Information</div>', unsafe_allow_html=True)

        d1, d2 = st.columns(2)
        with d1:
            age      = st.slider("Age", 1, 100, 25)
            gender   = st.selectbox("Gender", ["Male", "Female"])
            jaundice = st.selectbox("Had Jaundice at Birth", ["Yes", "No"])
            autism   = st.selectbox("Family History of Autism", ["Yes", "No"])
        with d2:
            ethnicity = st.selectbox(
                "Ethnicity",
                list(encoders["ethnicity"].classes_) if "ethnicity" in encoders else ["Unknown"]
            )

        country_options = (
            list(encoders["country_of_res"].classes_)
            if "country_of_res" in encoders and len(encoders["country_of_res"].classes_) > 1
            else ["India", "USA", "UK", "Unknown"]
        )
        country  = st.selectbox("Country of Residence", country_options)
        used_app = st.selectbox("Used ASD Screening App Before", ["Yes", "No"])
        result   = st.slider("AQ-10 Raw Score", 0, 10, 5)

        st.markdown('<div class="section-label anim-3">03 · Notes (Optional)</div>', unsafe_allow_html=True)
        notes = st.text_area("Add any clinical notes or observations", placeholder="e.g. Follow-up screening, referred by GP…", height=90, key="pred_notes")

    with right:
        st.markdown("""
        <div class="anim-2">
        <div class="section-label">How It Works</div>
        <div class="card">
          <div class="step"><div class="step-num">1</div><div class="step-text">Fill in all 10 AQ-10 behavioural questions on the left</div></div>
          <div class="step"><div class="step-num">2</div><div class="step-text">Provide demographic and background information</div></div>
          <div class="step"><div class="step-num">3</div><div class="step-text">Click Predict — the model analyses 18 features instantly</div></div>
          <div class="step"><div class="step-num">4</div><div class="step-text">Result is saved to your history automatically</div></div>
        </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="section-label anim-3">Predict</div>', unsafe_allow_html=True)
        predict_btn = st.button("⚡ Run ASD Analysis", use_container_width=True)

        st.markdown("""
        <div class="info-box anim-4">
          ⚕️ <strong>Medical Disclaimer</strong><br>
          This tool is for <em>screening purposes only</em> and does not constitute a clinical diagnosis. Always consult a qualified healthcare professional.
        </div>
        """, unsafe_allow_html=True)

        # ── Prediction Logic ───────────────────────────────────────────────
        if predict_btn:
            with st.spinner("Analysing responses…"):
                prog = st.progress(0)
                for i in range(100):
                    time.sleep(0.007)
                    prog.progress(i + 1)
                prog.empty()

            inputs = {
                **{k: answers[k] for k in answers},
                "age": age, "gender": gender, "ethnicity": ethnicity,
                "jaundice": jaundice, "autism": autism, "country": country,
                "used_app": used_app, "result": result,
            }

            df = pd.DataFrame({
                "A1_Score": [answers["A1"]], "A2_Score": [answers["A2"]],
                "A3_Score": [answers["A3"]], "A4_Score": [answers["A4"]],
                "A5_Score": [answers["A5"]], "A6_Score": [answers["A6"]],
                "A7_Score": [answers["A7"]], "A8_Score": [answers["A8"]],
                "A9_Score": [answers["A9"]], "A10_Score": [answers["A10"]],
                "age": [age], "gender": [gender], "ethnicity": [ethnicity],
                "jaundice": [jaundice], "autism": [autism],
                "country_of_res": [country], "used_app_before": [used_app], "result": [result],
            })

            for col in encoders:
                if col in df.columns:
                    try:
                        df[col] = encoders[col].transform(df[col])
                    except Exception:
                        df[col] = 0

            yes_no_map = {"Yes": 1, "No": 0}
            for col in df.columns:
                if df[col].dtype == "object":
                    df[col] = df[col].map(yes_no_map)

            df = df.apply(pd.to_numeric, errors='coerce').fillna(0)
            df = df.reindex(columns=model.feature_names_in_, fill_value=0)

            pred  = model.predict(df)[0]
            proba = model.predict_proba(df)[0]
            prob_pct = proba[1] * 100

            # Save to DB
            save_prediction(st.session_state.user[0], inputs, pred, proba[1], notes)
            st.session_state.last_result = {"pred": pred, "proba": proba, "prob_pct": prob_pct}

        # ── Display Result ─────────────────────────────────────────────────
        res = st.session_state.last_result
        if res:
            pred, proba, prob_pct = res["pred"], res["proba"], res["prob_pct"]
            st.markdown('<div class="section-label" style="margin-top:1.4rem">Result</div>', unsafe_allow_html=True)

            if pred == 1:
                st.markdown(f"""
                <div class="result-positive">
                  <div class="result-icon">⚠️</div>
                  <div class="result-title" style="color:#f87171">ASD Indicators Detected</div>
                  <div class="result-sub">Patterns consistent with ASD detected.<br>Please seek professional evaluation.</div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-negative">
                  <div class="result-icon">✅</div>
                  <div class="result-title" style="color:#34d399">Low ASD Likelihood</div>
                  <div class="result-sub">No strong ASD indicators detected.<br>Continue to monitor if concerns persist.</div>
                </div>""", unsafe_allow_html=True)

            bar_color = "#f87171" if pred == 1 else "#34d399"
            st.markdown(f"""
            <div style="margin-top:1.2rem">
              <div style="display:flex; justify-content:space-between; align-items:baseline; margin-bottom:0.4rem">
                <span style="font-family:'Syne',sans-serif; font-size:0.72rem; font-weight:700; letter-spacing:0.1em; text-transform:uppercase; color:var(--muted)">ASD Probability</span>
                <span style="font-family:'Syne',sans-serif; font-size:1.5rem; font-weight:800; color:{bar_color}">{prob_pct:.1f}%</span>
              </div>
              <div class="prob-bar-wrap">
                <div class="prob-bar-fill" style="width:{prob_pct:.1f}%; background:{bar_color}"></div>
              </div>
              <div class="prob-labels"><span>0%</span><span>50%</span><span>100%</span></div>
            </div>
            <div class="card" style="margin-top:1rem">
              <div class="card-title">Confidence Breakdown</div>
              <div style="display:flex; gap:0.8rem">
                <div style="flex:1; text-align:center; padding:0.8rem; background:rgba(52,211,153,0.06); border:1px solid rgba(52,211,153,0.15); border-radius:10px">
                  <div style="font-family:'Syne',sans-serif; font-size:1.25rem; font-weight:800; color:#34d399">{proba[0]*100:.1f}%</div>
                  <div style="font-size:0.72rem; color:var(--muted); margin-top:0.2rem">No ASD</div>
                </div>
                <div style="flex:1; text-align:center; padding:0.8rem; background:rgba(248,113,113,0.06); border:1px solid rgba(248,113,113,0.15); border-radius:10px">
                  <div style="font-family:'Syne',sans-serif; font-size:1.25rem; font-weight:800; color:#f87171">{proba[1]*100:.1f}%</div>
                  <div style="font-size:0.72rem; color:var(--muted); margin-top:0.2rem">ASD Detected</div>
                </div>
              </div>
            </div>
            """, unsafe_allow_html=True)

            st.success("✅ Result saved to your history.")

            if st.button("📋 View Full History", key="goto_hist"):
                st.session_state.page = "history"
                st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: HISTORY
# ═══════════════════════════════════════════════════════════════════════════════
def page_history():
    render_topbar()

    st.markdown('<div class="section-label anim-1">Screening History</div>', unsafe_allow_html=True)

    uid  = st.session_state.user[0]
    df   = get_user_predictions(uid)

    if df.empty:
        st.info("No screening records yet. Run your first analysis in the Predict tab.")
        return

    # ── Summary Stats ──────────────────────────────────────────────────────
    total      = len(df)
    asd_count  = int(df["prediction"].sum())
    no_asd     = total - asd_count
    avg_prob   = df["probability"].mean() * 100
    last_date  = pd.to_datetime(df["timestamp"].iloc[0]).strftime("%b %d, %Y")

    st.markdown(f"""
    <div class="stat-grid anim-1">
      <div class="stat-card">
        <div class="stat-num" style="color:var(--accent)">{total}</div>
        <div class="stat-label">Total Screenings</div>
      </div>
      <div class="stat-card">
        <div class="stat-num" style="color:#f87171">{asd_count}</div>
        <div class="stat-label">ASD Indicators</div>
      </div>
      <div class="stat-card">
        <div class="stat-num" style="color:#34d399">{no_asd}</div>
        <div class="stat-label">Low Likelihood</div>
      </div>
      <div class="stat-card">
        <div class="stat-num" style="color:var(--accent2)">{avg_prob:.0f}%</div>
        <div class="stat-label">Avg Probability</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Filters ────────────────────────────────────────────────────────────
    fc1, fc2, fc3 = st.columns([2, 2, 1])
    with fc1:
        filter_result = st.selectbox("Filter by Result", ["All", "ASD Detected", "Low Likelihood"], key="hist_filter")
    with fc2:
        sort_by = st.selectbox("Sort by", ["Newest First", "Oldest First", "Highest Probability", "Lowest Probability"], key="hist_sort")
    with fc3:
        st.markdown("<div style='margin-top:1.8rem'>", unsafe_allow_html=True)
        export_btn = st.button("⬇ Export CSV", key="export_csv")
        st.markdown("</div>", unsafe_allow_html=True)

    # Apply filter
    dff = df.copy()
    if filter_result == "ASD Detected":
        dff = dff[dff["prediction"] == 1]
    elif filter_result == "Low Likelihood":
        dff = dff[dff["prediction"] == 0]

    # Apply sort
    if sort_by == "Oldest First":
        dff = dff.sort_values("timestamp", ascending=True)
    elif sort_by == "Highest Probability":
        dff = dff.sort_values("probability", ascending=False)
    elif sort_by == "Lowest Probability":
        dff = dff.sort_values("probability", ascending=True)

    # Export
    if export_btn:
        csv = dff.drop(columns=["user_id"], errors="ignore").to_csv(index=False)
        st.download_button("📥 Download CSV", data=csv, file_name="neuroscan_history.csv", mime="text/csv")

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── Records ────────────────────────────────────────────────────────────
    for _, row in dff.iterrows():
        ts   = pd.to_datetime(row["timestamp"]).strftime("%b %d, %Y  %H:%M")
        prob = row["probability"] * 100
        pred = int(row["prediction"])
        badge_cls  = "badge-pos" if pred == 1 else "badge-neg"
        badge_text = "ASD Detected" if pred == 1 else "Low Likelihood"
        prob_col   = "#f87171" if pred == 1 else "#34d399"

        col_main, col_del = st.columns([10, 1])
        with col_main:
            st.markdown(f"""
            <div class="hist-row">
              <span class="hist-badge {badge_cls}">{badge_text}</span>
              <span style="font-family:'Syne',sans-serif; font-weight:700; color:{prob_col}">{prob:.1f}%</span>
              <span style="color:var(--muted); flex:1">Age {int(row['age'])} · {row['gender']} · {row['country']}</span>
              <span style="color:var(--muted); font-size:0.78rem">AQ: {int(row['aq_score'])}/10</span>
              <span style="color:var(--muted); font-size:0.78rem">{ts}</span>
              {'<span style="color:var(--muted); font-size:0.78rem; font-style:italic">📝 ' + str(row["notes"])[:40] + ('…' if len(str(row["notes"])) > 40 else '') + '</span>' if row.get("notes") else ''}
            </div>
            """, unsafe_allow_html=True)

        with col_del:
            st.markdown("<div style='margin-top:0.2rem'>", unsafe_allow_html=True)
            if st.button("🗑", key=f"del_{row['id']}", help="Delete this record"):
                delete_prediction(int(row["id"]), uid)
                st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(f'<p style="color:var(--muted); font-size:0.8rem; text-align:center; margin-top:1rem">Showing {len(dff)} of {total} records</p>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: PROFILE
# ═══════════════════════════════════════════════════════════════════════════════
def page_profile():
    render_topbar()
    user  = st.session_state.user   # (id, username, full_name, email)
    uid, uname, full_name, email = user

    initial = (full_name or uname or "?")[0].upper()

    st.markdown(f"""
    <div class="anim-1" style="display:flex; align-items:center; gap:1.4rem; margin-bottom:2rem">
      <div class="profile-avatar">{initial}</div>
      <div>
        <div style="font-family:'Syne',sans-serif; font-size:1.5rem; font-weight:800; color:#fff">{full_name or uname}</div>
        <div style="color:var(--muted); font-size:0.88rem">@{uname} · {email or 'No email'}</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["✏️ Edit Profile", "🔑 Change Password"])

    with tab1:
        st.markdown('<div class="section-label">Profile Details</div>', unsafe_allow_html=True)
        new_name  = st.text_input("Full Name",  value=full_name or "", key="p_name")
        new_email = st.text_input("Email", value=email or "", key="p_email")

        if st.button("Save Changes", key="save_profile"):
            update_user_profile(uid, new_email, new_name)
            # Update session state
            st.session_state.user = (uid, uname, new_name, new_email)
            st.success("Profile updated successfully.")
            st.rerun()

    with tab2:
        st.markdown('<div class="section-label">Change Password</div>', unsafe_allow_html=True)
        old_pw  = st.text_input("Current Password", type="password", key="p_old")
        new_pw  = st.text_input("New Password",     type="password", key="p_new")
        conf_pw = st.text_input("Confirm New Password", type="password", key="p_conf")

        if st.button("Update Password", key="upd_pw"):
            if not old_pw or not new_pw or not conf_pw:
                st.error("Please fill all fields.")
            elif new_pw != conf_pw:
                st.error("New passwords do not match.")
            elif len(new_pw) < 6:
                st.error("Password must be at least 6 characters.")
            else:
                if change_password(uid, old_pw, new_pw):
                    st.success("Password changed successfully.")
                else:
                    st.error("Current password is incorrect.")

    # ── Account Stats ──────────────────────────────────────────────────────
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-label">Account Statistics</div>', unsafe_allow_html=True)

    df = get_user_predictions(uid)
    if not df.empty:
        total     = len(df)
        asd_rate  = df["prediction"].mean() * 100
        avg_prob  = df["probability"].mean() * 100
        first_date = pd.to_datetime(df["timestamp"].iloc[-1]).strftime("%b %d, %Y")

        st.markdown(f"""
        <div class="stat-grid">
          <div class="stat-card">
            <div class="stat-num" style="color:var(--accent)">{total}</div>
            <div class="stat-label">Total Screenings</div>
          </div>
          <div class="stat-card">
            <div class="stat-num" style="color:#f87171">{asd_rate:.0f}%</div>
            <div class="stat-label">ASD Detection Rate</div>
          </div>
          <div class="stat-card">
            <div class="stat-num" style="color:var(--accent2)">{avg_prob:.0f}%</div>
            <div class="stat-label">Avg Probability</div>
          </div>
          <div class="stat-card">
            <div class="stat-num" style="color:#34d399; font-size:1rem; padding-top:0.5rem">{first_date}</div>
            <div class="stat-label">Member Since</div>
          </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.info("No screenings yet. Run your first analysis to see stats here.")


# ═══════════════════════════════════════════════════════════════════════════════
# ROUTER
# ═══════════════════════════════════════════════════════════════════════════════
page = st.session_state.page

if not st.session_state.logged_in:
    if page == "register":
        page_register()
    else:
        page_login()
else:
    if page == "predict":
        page_predict()
    elif page == "history":
        page_history()
    elif page == "profile":
        page_profile()
    else:
        st.session_state.page = "predict"
        st.rerun()
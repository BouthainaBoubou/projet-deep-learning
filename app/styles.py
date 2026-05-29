
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=Sora:wght@300;400;500;600&display=swap');

:root {
    --bg: #0d0e1a; --surface: #161829; --violet: #7c5cff; --blue: #3b82f6;
    --cyan: #22d3ee; --text: #e6e7f0; --text-dim: #9094b0; --border: #2a2d48;
    --green: #34d399; --red: #f87171;
}
.stApp {
    background:
        radial-gradient(1200px 600px at 15% -10%, rgba(124,92,255,0.12), transparent 60%),
        radial-gradient(900px 500px at 110% 10%, rgba(59,130,246,0.10), transparent 55%),
        var(--bg);
}
html, body, [class*="css"] { font-family: 'Sora', sans-serif; color: var(--text); }
h1, h2, h3, h4 { font-family: 'Space Grotesk', sans-serif !important; letter-spacing: -0.02em; }
.hero {
    padding: 2.2rem 2rem; border-radius: 20px;
    background: linear-gradient(135deg, rgba(124,92,255,0.18), rgba(59,130,246,0.10));
    border: 1px solid var(--border); margin-bottom: 1.5rem; position: relative; overflow: hidden;
}
.hero::after {
    content: ""; position: absolute; inset: 0;
    background: radial-gradient(400px 200px at 90% 20%, rgba(34,211,238,0.15), transparent 70%);
    pointer-events: none;
}
.hero h1 {
    font-size: 2.4rem; margin: 0;
    background: linear-gradient(90deg, #ffffff, #b3a4ff 60%, #7cc4ff);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero p { color: var(--text-dim); margin: 0.6rem 0 0; font-size: 1.02rem; }
.card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 16px;
    padding: 1.4rem 1.5rem; margin-bottom: 1rem;
}
.card h3 { margin-top: 0; color: var(--text); }
.badge {
    display: inline-block; padding: 0.25rem 0.7rem; border-radius: 999px;
    font-size: 0.78rem; font-weight: 600; background: rgba(124,92,255,0.18);
    color: #c5b6ff; border: 1px solid rgba(124,92,255,0.35); margin-bottom: 0.8rem;
}
.result { padding: 1.2rem 1.4rem; border-radius: 14px; font-size: 1.1rem; font-weight: 600; margin-top: 1rem; }
.result-ok   { background: rgba(52,211,153,0.12); border: 1px solid rgba(52,211,153,0.4); color: var(--green); }
.result-warn { background: rgba(248,113,113,0.12); border: 1px solid rgba(248,113,113,0.4); color: var(--red); }
.result-info { background: rgba(59,130,246,0.12); border: 1px solid rgba(59,130,246,0.4); color: #93c5fd; }
.stTabs [data-baseweb="tab-list"] { gap: 0.5rem; }
.stTabs [data-baseweb="tab"] {
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
    padding: 0.6rem 1.2rem; font-weight: 500;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, var(--violet), var(--blue)) !important;
    color: white !important; border: none !important;
}
.stButton > button {
    background: linear-gradient(135deg, var(--violet), var(--blue)); color: white; border: none;
    border-radius: 12px; padding: 0.55rem 1.4rem; font-weight: 600;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.stButton > button:hover { transform: translateY(-2px); box-shadow: 0 8px 24px rgba(124,92,255,0.35); }
[data-testid="stSidebar"] { background: linear-gradient(180deg, var(--surface), var(--bg)); border-right: 1px solid var(--border); }
[data-testid="stMetricValue"] { color: var(--violet); font-family: 'Space Grotesk'; }
#MainMenu, footer { visibility: hidden; }
</style>
"""

def inject_css(st):
    st.markdown(CSS, unsafe_allow_html=True)
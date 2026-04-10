import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import google.generativeai as genai
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors as rl_colors
from reportlab.lib.units import inch
import io
import json
import warnings
warnings.filterwarnings("ignore")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Data Analyst Pro",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Session state init ────────────────────────────────────────────────────────
if "messages"       not in st.session_state: st.session_state["messages"]       = []
if "last_insights"  not in st.session_state: st.session_state["last_insights"]  = ""
if "pinned_charts"  not in st.session_state: st.session_state["pinned_charts"]  = []
if "dark_mode"      not in st.session_state: st.session_state["dark_mode"]      = False
if "story"          not in st.session_state: st.session_state["story"]          = ""

# ── Theme ─────────────────────────────────────────────────────────────────────
DARK  = st.session_state["dark_mode"]
PLOT_TEMPLATE  = "plotly_dark"   if DARK else "plotly_white"
BG_PRIMARY     = "#1E1E2E"       if DARK else "#FFFFFF"
BG_SECONDARY   = "#2A2A3E"       if DARK else "#F9FAFB"
TEXT_PRIMARY   = "#CDD6F4"       if DARK else "#111827"
TEXT_SECONDARY = "#A6ADC8"       if DARK else "#6B7280"
BORDER_COLOR   = "#45475A"       if DARK else "#E5E7EB"
ACCENT         = "#CBA6F7"       if DARK else "#4F46E5"
ACCENT2        = "#89B4FA"       if DARK else "#7C3AED"

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
    .stApp {{ background-color: {BG_PRIMARY}; color: {TEXT_PRIMARY}; }}
    .main-header {{
        font-size: 2rem; font-weight: 700;
        background: linear-gradient(90deg, {ACCENT}, {ACCENT2});
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }}
    .sub-header {{ color: {TEXT_SECONDARY}; font-size: 0.95rem; margin-bottom: 1.5rem; }}
    .stat-card {{
        background: {BG_SECONDARY}; border: 1px solid {BORDER_COLOR};
        border-radius: 10px; padding: 1rem; text-align: center;
    }}
    .stat-number {{ font-size: 1.6rem; font-weight: 700; color: {ACCENT}; }}
    .stat-label  {{ font-size: 0.8rem; color: {TEXT_SECONDARY}; margin-top: 2px; }}
    .chat-user {{
        background: {"#313244" if DARK else "#EEF2FF"};
        border-radius: 12px 12px 4px 12px;
        padding: 0.75rem 1rem; margin: 0.5rem 0;
        text-align: right; color: {TEXT_PRIMARY};
    }}
    .chat-bot {{
        background: {BG_SECONDARY}; border-radius: 12px 12px 12px 4px;
        padding: 0.75rem 1rem; margin: 0.5rem 0; color: {TEXT_PRIMARY};
    }}
    .insight-box {{
        background: {"#2A2A1A" if DARK else "#FFFBEB"};
        border-left: 4px solid #F59E0B;
        padding: 0.75rem 1rem; border-radius: 0 8px 8px 0; margin: 0.5rem 0;
    }}
    .pin-card {{
        background: {BG_SECONDARY}; border: 1px solid {BORDER_COLOR};
        border-radius: 10px; padding: 0.75rem; margin-bottom: 10px;
    }}
    .stButton > button {{
        background: {ACCENT}; color: white; border: none;
        border-radius: 8px; padding: 0.5rem 1.2rem;
        font-weight: 500; width: 100%;
    }}
    .stButton > button:hover {{ opacity: 0.88; }}
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")

    # Dark mode toggle
    dark_toggle = st.toggle("🌙 Dark Mode", value=st.session_state["dark_mode"])
    if dark_toggle != st.session_state["dark_mode"]:
        st.session_state["dark_mode"] = dark_toggle
        st.rerun()

    api_key = st.text_input("Gemini API Key", type="password",
                            placeholder="AIza...",
                            help="Get free key at aistudio.google.com")
    model_choice = st.selectbox(
        "Gemini Model",
        ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash", "gemini-2.0-flash-lite"],
        index=0
    )

    st.markdown("---")
    st.markdown("### 📂 Upload Dataset")
    uploaded_file = st.file_uploader("CSV or Excel", type=["csv", "xlsx", "xls"])

    st.markdown("---")
    st.markdown("### 💡 Sample Questions")
    sample_qs = [
        "What are the top 5 insights?",
        "Show distribution of all columns",
        "Which columns have missing values?",
        "Show correlation between columns",
        "Are there any outliers?",
        "Show trends over time",
        "Cluster the data into groups",
        "Forecast future values",
    ]
    for q in sample_qs:
        if st.button(q, key=f"sq_{q[:15]}"):
            st.session_state["quick_question"] = q

    st.markdown("---")
    if st.button("🗑️ Clear Chat"):
        st.session_state["messages"] = []
        st.rerun()
    if st.button("📌 Clear Pinned Charts"):
        st.session_state["pinned_charts"] = []
        st.rerun()

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-header">🚀 AI Data Analyst Pro</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Upload → Ask → Visualize → Forecast → Cluster → Export PDF with Charts</div>',
            unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def clean_dataframe(df):
    original_rows = df.shape[0]
    df = df.drop_duplicates()
    df = df.dropna(how="all").dropna(axis=1, how="all")
    num_cols = df.select_dtypes(include=[np.number]).columns
    missing_before = int(df[num_cols].isnull().sum().sum())
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    cat_cols = df.select_dtypes(include=["object"]).columns
    for col in cat_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else "Unknown")
        df[col] = df[col].astype(str).str.strip()
    return df, {"original_rows": original_rows, "cleaned_rows": df.shape[0],
                "missing_filled": missing_before, "dupes_removed": original_rows - df.shape[0]}


def get_data_context(df):
    return f"""DATASET: {df.shape[0]} rows x {df.shape[1]} columns
Columns: {list(df.columns)}
Types: {df.dtypes.to_dict()}
Missing: {df.isnull().sum().to_dict()}
Stats:\n{df.describe(include="all").to_string()}
Sample (10 rows):\n{df.head(10).to_string()}"""


def ask_gemini(api_key, question, context, history, model_name="gemini-2.5-flash"):
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(model_name)
        history_text = "".join(
            [f"{'User' if m['role']=='user' else 'Bot'}: {m['content']}\n"
             for m in history[-8:]]
        )
        prompt = f"""You are an expert data analyst AI. Be specific, clear, use bullet points.
Always reference actual column names and real numbers from the dataset.
After your answer, suggest 2 follow-up questions the user could ask next, formatted as:
SUGGESTED: ["question 1", "question 2"]

DATASET:\n{context}
HISTORY:\n{history_text}
QUESTION: {question}"""
        return model.generate_content(prompt).text
    except Exception as e:
        return f"❌ Gemini error: {str(e)}"


def generate_auto_insights(df, api_key, model_name="gemini-2.5-flash"):
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(model_name)
        prompt = f"""Analyze this dataset and give exactly 5 key business insights.
Format: [N]. [Bold Title]: [1-2 sentences with real numbers from data]
DATASET:\n{get_data_context(df)}"""
        return model.generate_content(prompt).text
    except Exception as e:
        return f"Could not generate insights: {str(e)}"


def nl_to_chart(df, question, api_key, model_name="gemini-2.5-flash"):
    """Use Gemini to pick exact chart type + columns from question."""
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(model_name)
        num_cols = df.select_dtypes(include=np.number).columns.tolist()
        cat_cols = df.select_dtypes(include="object").columns.tolist()
        prompt = f"""Given this dataset and user question, return ONLY a JSON object (no markdown, no explanation):
{{
  "chart_type": one of ["histogram","scatter","line","bar","box","heatmap","none"],
  "x_col": column name or null,
  "y_col": column name or null,
  "color_col": column name or null,
  "title": short chart title
}}

Available numeric columns: {num_cols}
Available text columns: {cat_cols}
All columns: {list(df.columns)}
User question: "{question}"

Rules:
- histogram: x_col = numeric column
- scatter: x_col and y_col = numeric columns
- line: x_col = date/time/index, y_col = numeric
- bar: x_col = category, y_col = numeric or count
- box: y_col = numeric, x_col = category or null
- heatmap: no x/y needed
- If question is not chart-related, return chart_type = "none"
"""
        raw = model.generate_content(prompt).text.strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        return json.loads(raw)
    except Exception:
        return None


def build_chart_from_spec(df, spec):
    """Build a Plotly figure from AI-generated spec."""
    if not spec or spec.get("chart_type") == "none":
        return None
    ct    = spec.get("chart_type")
    x     = spec.get("x_col")
    y     = spec.get("y_col")
    color = spec.get("color_col")
    title = spec.get("title", "")
    num_cols = df.select_dtypes(include=np.number).columns.tolist()

    try:
        if ct == "histogram" and x and x in df.columns:
            return px.histogram(df, x=x, title=title, template=PLOT_TEMPLATE,
                                color_discrete_sequence=[ACCENT])
        elif ct == "scatter" and x and y and x in df.columns and y in df.columns:
            return px.scatter(df, x=x, y=y, color=color if color in df.columns else None,
                              title=title, template=PLOT_TEMPLATE)
        elif ct == "line" and x and y and x in df.columns and y in df.columns:
            return px.line(df, x=x, y=y, title=title, template=PLOT_TEMPLATE,
                           color_discrete_sequence=[ACCENT])
        elif ct == "bar" and x and x in df.columns:
            if y and y in df.columns:
                return px.bar(df, x=x, y=y, title=title, template=PLOT_TEMPLATE,
                              color_discrete_sequence=[ACCENT])
            else:
                vc = df[x].value_counts().head(15).reset_index()
                vc.columns = [x, "count"]
                return px.bar(vc, x=x, y="count", title=title, template=PLOT_TEMPLATE,
                              color_discrete_sequence=[ACCENT])
        elif ct == "box" and y and y in df.columns:
            return px.box(df, y=y, x=x if x and x in df.columns else None,
                          title=title, template=PLOT_TEMPLATE,
                          color_discrete_sequence=[ACCENT2])
        elif ct == "heatmap" and len(num_cols) >= 2:
            corr = df[num_cols].corr().round(2)
            return px.imshow(corr, text_auto=True, title=title or "Correlation Heatmap",
                             color_continuous_scale="RdBu_r", template=PLOT_TEMPLATE)
    except Exception:
        pass
    return None


def detect_outliers(df):
    """IsolationForest outlier detection. Returns df with outlier flag column."""
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    if len(num_cols) == 0:
        return df, []
    scaler = StandardScaler()
    X = scaler.fit_transform(df[num_cols].fillna(0))
    clf = IsolationForest(contamination=0.05, random_state=42)
    preds = clf.fit_predict(X)
    df = df.copy()
    df["_outlier"] = preds == -1
    outlier_rows = df[df["_outlier"]].drop(columns=["_outlier"])
    df = df.drop(columns=["_outlier"])
    return df, outlier_rows


def run_kmeans(df, k=3):
    """KMeans clustering. Returns df with cluster labels."""
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    if len(num_cols) < 2:
        return None, None, []
    scaler = StandardScaler()
    X = scaler.fit_transform(df[num_cols].fillna(0))
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X)
    df_out = df.copy()
    df_out["Cluster"] = [f"Cluster {l+1}" for l in labels]
    return df_out, num_cols, labels


def run_forecast(df, target_col, periods=10):
    """Simple linear regression forecast."""
    series = df[target_col].dropna().reset_index(drop=True)
    if len(series) < 5:
        return None
    X = np.arange(len(series)).reshape(-1, 1)
    y = series.values
    model = LinearRegression()
    model.fit(X, y)
    future_X = np.arange(len(series), len(series) + periods).reshape(-1, 1)
    future_y = model.predict(future_X)
    hist_df = pd.DataFrame({"Index": range(len(series)), "Value": y, "Type": "Historical"})
    fcast_df = pd.DataFrame({"Index": range(len(series), len(series) + periods),
                              "Value": future_y, "Type": "Forecast"})
    combined = pd.concat([hist_df, fcast_df], ignore_index=True)
    fig = px.line(combined, x="Index", y="Value", color="Type",
                  title=f"Forecast: {target_col}",
                  template=PLOT_TEMPLATE,
                  color_discrete_map={"Historical": ACCENT, "Forecast": "#F38BA8"})
    fig.add_vline(x=len(series)-1, line_dash="dash",
                  line_color=TEXT_SECONDARY, annotation_text="Forecast starts")
    return fig


def fig_to_bytes(fig):
    try:
        return fig.to_image(format="png", width=900, height=500, scale=1.5)
    except Exception:
        buf = io.BytesIO()
        return buf.getvalue()


def create_pdf_report(df, insights_text, chart_figs, filename="dataset"):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, rightMargin=40, leftMargin=40,
                            topMargin=40, bottomMargin=40)
    styles = getSampleStyleSheet()
    story  = []

    story.append(Paragraph("🚀 AI Data Analyst Pro — Full Report", styles["Title"]))
    story.append(Spacer(1, 12))

    # Summary table
    story.append(Paragraph("Dataset Summary", styles["Heading2"]))
    story.append(Spacer(1, 6))
    num_c = df.select_dtypes(include=np.number).columns
    cat_c = df.select_dtypes(include="object").columns
    summary = [
        ["Metric", "Value"],
        ["File",              filename],
        ["Rows",              str(df.shape[0])],
        ["Columns",           str(df.shape[1])],
        ["Numeric Columns",   str(len(num_c))],
        ["Text Columns",      str(len(cat_c))],
        ["Missing Values",    str(df.isnull().sum().sum())],
    ]
    if len(num_c) > 0:
        summary.append(["Highest Variance", df[num_c].var().idxmax()])
    t = Table(summary, colWidths=[200, 280])
    t.setStyle(TableStyle([
        ("BACKGROUND",     (0, 0), (-1, 0), rl_colors.HexColor("#4F46E5")),
        ("TEXTCOLOR",      (0, 0), (-1, 0), rl_colors.white),
        ("FONTNAME",       (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",       (0, 0), (-1, -1), 10),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [rl_colors.white, rl_colors.HexColor("#F3F4F6")]),
        ("GRID",           (0, 0), (-1, -1), 0.5, rl_colors.HexColor("#E5E7EB")),
        ("PADDING",        (0, 0), (-1, -1), 8),
    ]))
    story.append(t)
    story.append(Spacer(1, 18))

    # AI Insights
    if insights_text:
        story.append(Paragraph("AI-Generated Insights", styles["Heading2"]))
        story.append(Spacer(1, 6))
        for line in insights_text.split("\n"):
            line = line.strip()
            if line:
                story.append(Paragraph(line, styles["Normal"]))
                story.append(Spacer(1, 5))
        story.append(Spacer(1, 14))

    # Charts embedded as images
    if chart_figs:
        story.append(Paragraph("Charts", styles["Heading2"]))
        story.append(Spacer(1, 8))
        for title, fig in chart_figs:
            try:
                img_bytes = fig_to_bytes(fig)
                if img_bytes:
                    img_buf = io.BytesIO(img_bytes)
                    img = RLImage(img_buf, width=6*inch, height=3.2*inch)
                    story.append(Paragraph(title, styles["Heading3"]))
                    story.append(img)
                    story.append(Spacer(1, 12))
            except Exception:
                story.append(Paragraph(f"[Chart: {title}]", styles["Normal"]))
        story.append(Spacer(1, 10))

    # Stats table
    story.append(Paragraph("Statistical Summary", styles["Heading2"]))
    story.append(Spacer(1, 6))
    desc = df.describe().round(2)
    stat_data = [[""] + list(desc.columns)]
    for idx, row in desc.iterrows():
        stat_data.append([str(idx)] + [str(round(v, 2)) for v in row])
    st_tbl = Table(stat_data)
    st_tbl.setStyle(TableStyle([
        ("BACKGROUND",     (0, 0), (-1, 0), rl_colors.HexColor("#7C3AED")),
        ("TEXTCOLOR",      (0, 0), (-1, 0), rl_colors.white),
        ("FONTNAME",       (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",       (0, 0), (-1, -1), 7),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [rl_colors.white, rl_colors.HexColor("#F3F4F6")]),
        ("GRID",           (0, 0), (-1, -1), 0.3, rl_colors.HexColor("#E5E7EB")),
        ("PADDING",        (0, 0), (-1, -1), 4),
    ]))
    story.append(st_tbl)
    doc.build(story)
    buffer.seek(0)
    return buffer


# ── Load data ─────────────────────────────────────────────────────────────────
if not uploaded_file:
    c1, c2, c3 = st.columns(3)
    with c1: st.markdown(f'<div class="stat-card"><div class="stat-number">📁</div><div class="stat-label">Upload CSV or Excel</div></div>', unsafe_allow_html=True)
    with c2: st.markdown(f'<div class="stat-card"><div class="stat-number">🤖</div><div class="stat-label">AI Chart Generation</div></div>', unsafe_allow_html=True)
    with c3: st.markdown(f'<div class="stat-card"><div class="stat-number">📈</div><div class="stat-label">Forecast · Cluster · PDF</div></div>', unsafe_allow_html=True)
    st.info("👈 Upload a dataset from the sidebar to get started!")
    st.stop()

try:
    df_raw = pd.read_csv(uploaded_file) if uploaded_file.name.endswith(".csv") else pd.read_excel(uploaded_file)
    df, clean_report = clean_dataframe(df_raw.copy())
except Exception as e:
    st.error(f"Error loading file: {e}")
    st.stop()

num_cols      = df.select_dtypes(include=[np.number]).columns
cat_cols      = df.select_dtypes(include=["object"]).columns
missing_total = df.isnull().sum().sum()

# ── KPI Cards ─────────────────────────────────────────────────────────────────
m1, m2, m3, m4, m5 = st.columns(5)
with m1: st.markdown(f'<div class="stat-card"><div class="stat-number">{df.shape[0]:,}</div><div class="stat-label">Rows</div></div>', unsafe_allow_html=True)
with m2: st.markdown(f'<div class="stat-card"><div class="stat-number">{df.shape[1]}</div><div class="stat-label">Columns</div></div>', unsafe_allow_html=True)
with m3: st.markdown(f'<div class="stat-card"><div class="stat-number">{len(num_cols)}</div><div class="stat-label">Numeric</div></div>', unsafe_allow_html=True)
with m4: st.markdown(f'<div class="stat-card"><div class="stat-number">{len(cat_cols)}</div><div class="stat-label">Text cols</div></div>', unsafe_allow_html=True)
with m5: st.markdown(f'<div class="stat-card"><div class="stat-number">{missing_total}</div><div class="stat-label">Missing</div></div>', unsafe_allow_html=True)

if len(num_cols) > 0:
    st.success(f"📌 Highest variance column: **{df[num_cols].var().idxmax()}**")

st.markdown("")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9 = st.tabs([
    "💬 Chat & AI",
    "📈 Charts",
    "📊 Auto Viz",
    "🔴 Outliers",
    "🔮 Forecast",
    "🧩 Clustering",
    "📥 Export",
    "🔬 EDA",
    "📖 Storytelling",
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — CHAT & AI (NL → exact chart)
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    # Auto insights
    if api_key and not st.session_state["last_insights"]:
        with st.spinner("🔍 Generating auto insights..."):
            st.session_state["last_insights"] = generate_auto_insights(df, api_key, model_choice)

    if st.session_state["last_insights"]:
        st.markdown('<div class="insight-box">🤖 <strong>Auto Insights</strong><br>' +
                    st.session_state["last_insights"].replace("\n", "<br>") +
                    '</div>', unsafe_allow_html=True)

    cb1, cb2 = st.columns([1, 5])
    with cb1:
        if st.button("⚡ Refresh") and api_key:
            with st.spinner("Generating..."):
                st.session_state["last_insights"] = generate_auto_insights(df, api_key, model_choice)
            st.rerun()

    st.markdown("---")

    # Chat history
    for i, msg in enumerate(st.session_state["messages"]):
        if msg["role"] == "user":
            st.markdown(f'<div class="chat-user">🧑 {msg["content"]}</div>', unsafe_allow_html=True)
        else:
            if msg.get("chart") is not None:
                col_chart, col_pin = st.columns([10, 1])
                with col_chart:
                    st.plotly_chart(msg["chart"], use_container_width=True, key=f"cc_{i}")
                with col_pin:
                    if st.button("📌", key=f"pin_{i}", help="Pin this chart"):
                        st.session_state["pinned_charts"].append(
                            (msg.get("chart_title", f"Chart {i}"), msg["chart"])
                        )
                        st.toast("Chart pinned!", icon="📌")
            content = msg["content"]
            # Parse and show suggested questions
            suggested = []
            if "SUGGESTED:" in content:
                parts = content.split("SUGGESTED:")
                content = parts[0].strip()
                try:
                    suggested = json.loads(parts[1].strip())
                except Exception:
                    pass
            st.markdown(f'<div class="chat-bot">🤖 {content}</div>', unsafe_allow_html=True)
            if suggested:
                st.markdown("**💡 You could ask next:**")
                sg_cols = st.columns(len(suggested))
                for si, sq in enumerate(suggested):
                    with sg_cols[si]:
                        if st.button(f"↗ {sq}", key=f"sug_{i}_{si}"):
                            st.session_state["quick_question"] = sq
                            st.rerun()

    # Chat input
    user_input = st.chat_input("Ask anything about your data...")
    if "quick_question" in st.session_state:
        user_input = st.session_state.pop("quick_question")

    if user_input:
        if not api_key:
            st.warning("Please enter your Gemini API key in the sidebar.")
        else:
            st.session_state["messages"].append({"role": "user", "content": user_input})
            # NL → exact chart via Gemini
            with st.spinner("🤖 Thinking + building chart..."):
                spec      = nl_to_chart(df, user_input, api_key, model_choice)
                fig_auto  = build_chart_from_spec(df, spec)
                chart_ttl = spec.get("title", "") if spec else ""
                response  = ask_gemini(api_key, user_input, get_data_context(df),
                                       st.session_state["messages"], model_choice)
            st.session_state["messages"].append({
                "role": "assistant", "content": response,
                "chart": fig_auto, "chart_title": chart_ttl
            })
            st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — INTERACTIVE CHARTS
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### 📈 Interactive Charts")
    chart_type = st.selectbox("Chart Type",
                              ["Histogram", "Scatter", "Line", "Box", "Bar (Category)"],
                              key="chart_sel")
    if chart_type == "Histogram" and len(num_cols) > 0:
        col   = st.selectbox("Column", num_cols, key="h_col")
        nbins = st.slider("Bins", 10, 100, 30, key="h_bins")
        fig   = px.histogram(df, x=col, nbins=nbins, title=f"Distribution of {col}",
                             template=PLOT_TEMPLATE, color_discrete_sequence=[ACCENT])
        st.plotly_chart(fig, use_container_width=True)
        c1p, c2p = st.columns([1, 5])
        with c1p:
            if st.button("📌 Pin", key="pin_hist"):
                st.session_state["pinned_charts"].append((f"Histogram: {col}", fig))
                st.toast("Pinned!", icon="📌")

    elif chart_type == "Scatter" and len(num_cols) >= 2:
        c1, c2, c3 = st.columns(3)
        xc = c1.selectbox("X", num_cols, key="sc_x")
        yc = c2.selectbox("Y", num_cols, index=min(1, len(num_cols)-1), key="sc_y")
        cc = c3.selectbox("Color", ["None"] + list(cat_cols), key="sc_c")
        fig = px.scatter(df, x=xc, y=yc,
                         color=None if cc == "None" else cc,
                         title=f"{xc} vs {yc}", template=PLOT_TEMPLATE)
        st.plotly_chart(fig, use_container_width=True)
        if st.button("📌 Pin", key="pin_scatter"):
            st.session_state["pinned_charts"].append((f"Scatter: {xc} vs {yc}", fig))
            st.toast("Pinned!", icon="📌")

    elif chart_type == "Line":
        c1, c2 = st.columns(2)
        xc = c1.selectbox("X", df.columns, key="l_x")
        yc = c2.selectbox("Y", num_cols, key="l_y")
        fig = px.line(df, x=xc, y=yc, title=f"{yc} over {xc}",
                      template=PLOT_TEMPLATE, color_discrete_sequence=[ACCENT])
        st.plotly_chart(fig, use_container_width=True)
        if st.button("📌 Pin", key="pin_line"):
            st.session_state["pinned_charts"].append((f"Line: {yc}", fig))
            st.toast("Pinned!", icon="📌")

    elif chart_type == "Box" and len(num_cols) > 0:
        c1, c2 = st.columns(2)
        yc = c1.selectbox("Column", num_cols, key="b_col")
        gc = c2.selectbox("Group by", ["None"] + list(cat_cols), key="b_grp")
        fig = px.box(df, y=yc, x=None if gc == "None" else gc,
                     title=f"Box: {yc}", template=PLOT_TEMPLATE,
                     color_discrete_sequence=[ACCENT2])
        st.plotly_chart(fig, use_container_width=True)
        if st.button("📌 Pin", key="pin_box"):
            st.session_state["pinned_charts"].append((f"Box: {yc}", fig))
            st.toast("Pinned!", icon="📌")

    elif chart_type == "Bar (Category)" and len(cat_cols) > 0:
        c1, c2 = st.columns(2)
        cc   = c1.selectbox("Category", cat_cols, key="br_cat")
        topn = c2.slider("Top N", 5, 30, 10, key="br_n")
        vc = df[cc].value_counts().head(topn).reset_index()
        vc.columns = [cc, "count"]
        fig = px.bar(vc, x=cc, y="count", title=f"Top {topn} in {cc}",
                     template=PLOT_TEMPLATE, color_discrete_sequence=["#EC4899"])
        st.plotly_chart(fig, use_container_width=True)
        if st.button("📌 Pin", key="pin_bar"):
            st.session_state["pinned_charts"].append((f"Bar: {cc}", fig))
            st.toast("Pinned!", icon="📌")

    if len(num_cols) >= 2:
        st.markdown("### 🔥 Correlation Heatmap")
        corr = df[num_cols].corr().round(2)
        fig_c = px.imshow(corr, text_auto=True, title="Correlation Matrix",
                          color_continuous_scale="RdBu_r",
                          template=PLOT_TEMPLATE, aspect="auto")
        st.plotly_chart(fig_c, use_container_width=True)
        if st.button("📌 Pin Heatmap", key="pin_heat"):
            st.session_state["pinned_charts"].append(("Correlation Heatmap", fig_c))
            st.toast("Pinned!", icon="📌")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — AUTO VISUALIZATIONS
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### 📊 Auto-Generated Visualizations")
    a1, a2 = st.columns(2)
    with a1:
        if len(num_cols) > 0:
            fig = px.histogram(df, x=num_cols[0], nbins=30,
                               title=f"Distribution: {num_cols[0]}",
                               template=PLOT_TEMPLATE, color_discrete_sequence=[ACCENT])
            st.plotly_chart(fig, use_container_width=True)
    with a2:
        if len(num_cols) > 0:
            fig = px.box(df, y=num_cols[0], title=f"Box Plot: {num_cols[0]}",
                         template=PLOT_TEMPLATE, color_discrete_sequence=[ACCENT2])
            st.plotly_chart(fig, use_container_width=True)

    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if not missing.empty:
        fig_m = px.bar(x=missing.index, y=missing.values,
                       labels={"x": "Column", "y": "Count"},
                       title="Missing Values", template=PLOT_TEMPLATE,
                       color_discrete_sequence=["#F59E0B"])
        st.plotly_chart(fig_m, use_container_width=True)
    else:
        st.success("✅ No missing values!")

    if len(cat_cols) > 0:
        sel = st.selectbox("Category column", cat_cols, key="av_cat")
        vc = df[sel].value_counts().head(15).reset_index()
        vc.columns = [sel, "count"]
        fig_cat = px.bar(vc, x=sel, y="count", title=f"Top values: {sel}",
                         template=PLOT_TEMPLATE, color_discrete_sequence=["#10B981"])
        st.plotly_chart(fig_cat, use_container_width=True)

    if len(num_cols) > 1:
        st.markdown("#### All Numeric Distributions")
        cols_show = list(num_cols)[:6]
        grid = st.columns(min(3, len(cols_show)))
        for i, col in enumerate(cols_show):
            with grid[i % 3]:
                fm = px.histogram(df, x=col, nbins=20, title=col,
                                  template=PLOT_TEMPLATE,
                                  color_discrete_sequence=[ACCENT], height=250)
                fm.update_layout(margin=dict(t=30, b=10, l=10, r=10), showlegend=False)
                st.plotly_chart(fm, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — OUTLIER DETECTION
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("### 🔴 Outlier Detection")
    st.caption("Uses Isolation Forest (ML-based) — flags the top 5% anomalous rows")

    if len(num_cols) == 0:
        st.warning("Need at least one numeric column.")
    else:
        col_o1, col_o2 = st.columns(2)
        with col_o1:
            contamination = st.slider("Sensitivity (% outliers expected)", 1, 20, 5, key="contam") / 100
        with col_o2:
            viz_x = st.selectbox("Visualize X axis", num_cols, key="out_x")
            viz_y = st.selectbox("Visualize Y axis", num_cols,
                                 index=min(1, len(num_cols)-1), key="out_y")

        if st.button("🔍 Run Outlier Detection", use_container_width=True):
            with st.spinner("Running Isolation Forest..."):
                scaler = StandardScaler()
                X = scaler.fit_transform(df[num_cols].fillna(0))
                clf = IsolationForest(contamination=contamination, random_state=42)
                preds = clf.fit_predict(X)

            df_vis = df.copy()
            df_vis["Status"] = ["🔴 Outlier" if p == -1 else "🟢 Normal" for p in preds]
            outlier_df = df_vis[df_vis["Status"] == "🔴 Outlier"].drop(columns=["Status"])
            normal_df  = df_vis[df_vis["Status"] == "🟢 Normal"].drop(columns=["Status"])

            st.markdown(f"**Found {len(outlier_df)} outliers** out of {len(df)} rows "
                        f"({len(outlier_df)/len(df)*100:.1f}%)")

            # Scatter with outlier highlighting
            fig_out = px.scatter(df_vis, x=viz_x, y=viz_y, color="Status",
                                 title=f"Outliers: {viz_x} vs {viz_y}",
                                 template=PLOT_TEMPLATE,
                                 color_discrete_map={
                                     "🔴 Outlier": "#F38BA8",
                                     "🟢 Normal": ACCENT
                                 },
                                 symbol="Status",
                                 symbol_map={"🔴 Outlier": "x", "🟢 Normal": "circle"})
            st.plotly_chart(fig_out, use_container_width=True)

            pc1, pc2 = st.columns([1, 5])
            with pc1:
                if st.button("📌 Pin", key="pin_outlier"):
                    st.session_state["pinned_charts"].append(("Outlier Detection", fig_out))
                    st.toast("Pinned!", icon="📌")

            # Box plots per column highlighting outliers
            st.markdown("#### Per-Column Outlier View")
            box_cols = list(num_cols)[:4]
            bcols = st.columns(len(box_cols))
            for i, col in enumerate(box_cols):
                with bcols[i]:
                    fb = px.box(df_vis, y=col, color="Status",
                                title=col, template=PLOT_TEMPLATE,
                                color_discrete_map={
                                    "🔴 Outlier": "#F38BA8",
                                    "🟢 Normal": ACCENT
                                }, height=300)
                    fb.update_layout(margin=dict(t=30, b=10, l=10, r=10),
                                     showlegend=False)
                    st.plotly_chart(fb, use_container_width=True)

            # Show outlier rows table
            st.markdown(f"#### Outlier Rows ({len(outlier_df)} rows)")
            st.dataframe(outlier_df.head(50), use_container_width=True, height=300)
            st.download_button("⬇️ Download Outlier Rows",
                               data=outlier_df.to_csv(index=False).encode(),
                               file_name="outliers.csv", mime="text/csv",
                               key="btn_dl_outliers")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — FORECASTING
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown("### 🔮 Forecasting")
    st.caption("Linear regression trend forecasting — works on any numeric column")

    if len(num_cols) == 0:
        st.warning("Need at least one numeric column.")
    else:
        fc1, fc2 = st.columns(2)
        target_col = fc1.selectbox("Column to forecast", num_cols, key="fc_col")
        periods    = fc2.slider("Forecast periods ahead", 5, 50, 10, key="fc_periods")

        if st.button("🔮 Run Forecast", use_container_width=True):
            with st.spinner("Forecasting..."):
                fig_fc = run_forecast(df, target_col, periods)

            if fig_fc:
                st.plotly_chart(fig_fc, use_container_width=True)
                pf1, _ = st.columns([1, 5])
                with pf1:
                    if st.button("📌 Pin Forecast", key="pin_fc"):
                        st.session_state["pinned_charts"].append((f"Forecast: {target_col}", fig_fc))
                        st.toast("Pinned!", icon="📌")

                # Show forecast values
                series = df[target_col].dropna().reset_index(drop=True)
                X = np.arange(len(series)).reshape(-1, 1)
                model = LinearRegression().fit(X, series.values)
                future_X = np.arange(len(series), len(series) + periods).reshape(-1, 1)
                future_y = model.predict(future_X)
                fcast_tbl = pd.DataFrame({
                    "Period": [f"t+{i+1}" for i in range(periods)],
                    "Forecasted Value": [round(v, 4) for v in future_y],
                    "Change from Last": [round(v - series.iloc[-1], 4) for v in future_y]
                })
                st.markdown("#### Forecasted Values")
                st.dataframe(fcast_tbl, use_container_width=True)
                st.info(f"📈 Trend direction: {'**Upward** ↑' if future_y[-1] > series.iloc[-1] else '**Downward** ↓'} "
                        f"| Last actual: {series.iloc[-1]:.4f} → Forecast end: {future_y[-1]:.4f}")
            else:
                st.warning("Not enough data points for forecasting (need at least 5).")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 6 — CLUSTERING
# ══════════════════════════════════════════════════════════════════════════════
with tab6:
    st.markdown("### 🧩 KMeans Clustering")
    st.caption("Auto-groups similar rows — useful for customer segmentation, pattern discovery")

    if len(num_cols) < 2:
        st.warning("Need at least 2 numeric columns for clustering.")
    else:
        cl1, cl2, cl3 = st.columns(3)
        k_val = cl1.slider("Number of clusters (K)", 2, 8, 3, key="k_val")
        cl_x  = cl2.selectbox("X axis", num_cols, key="cl_x")
        cl_y  = cl3.selectbox("Y axis", num_cols, index=min(1, len(num_cols)-1), key="cl_y")

        if st.button("🧩 Run Clustering", use_container_width=True):
            with st.spinner(f"Running KMeans with K={k_val}..."):
                df_cl, nc, labels = run_kmeans(df, k=k_val)

            if df_cl is not None:
                # Scatter plot colored by cluster
                fig_cl = px.scatter(df_cl, x=cl_x, y=cl_y, color="Cluster",
                                    title=f"KMeans Clustering (K={k_val}): {cl_x} vs {cl_y}",
                                    template=PLOT_TEMPLATE,
                                    color_discrete_sequence=px.colors.qualitative.Pastel)
                st.plotly_chart(fig_cl, use_container_width=True)

                cp1, _ = st.columns([1, 5])
                with cp1:
                    if st.button("📌 Pin Clusters", key="pin_cl"):
                        st.session_state["pinned_charts"].append((f"Clustering K={k_val}", fig_cl))
                        st.toast("Pinned!", icon="📌")

                # Cluster size pie
                cluster_counts = df_cl["Cluster"].value_counts().reset_index()
                cluster_counts.columns = ["Cluster", "Count"]
                fig_pie = px.pie(cluster_counts, names="Cluster", values="Count",
                                 title="Cluster Sizes", template=PLOT_TEMPLATE,
                                 color_discrete_sequence=px.colors.qualitative.Pastel)
                st.plotly_chart(fig_pie, use_container_width=True)

                # Cluster stats
                st.markdown("#### Cluster Statistics")
                cluster_stats = df_cl.groupby("Cluster")[list(num_cols)].mean().round(3)
                st.dataframe(cluster_stats, use_container_width=True)

                # Download clustered data
                st.download_button("⬇️ Download Clustered Data",
                                   data=df_cl.to_csv(index=False).encode(),
                                   file_name="clustered_data.csv", mime="text/csv",
                                   key="btn_dl_clusters")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 7 — EXPORT (with pinned charts in PDF)
# ══════════════════════════════════════════════════════════════════════════════
with tab7:
    st.markdown("### 📥 Export & Download")

    # Pinned charts
    if st.session_state["pinned_charts"]:
        st.markdown(f"#### 📌 Pinned Charts ({len(st.session_state['pinned_charts'])})")
        for i, (title, fig) in enumerate(st.session_state["pinned_charts"]):
            with st.expander(f"📌 {title}", expanded=False):
                st.plotly_chart(fig, use_container_width=True, key=f"pinned_{i}")
                if st.button(f"🗑️ Remove", key=f"rm_pin_{i}"):
                    st.session_state["pinned_charts"].pop(i)
                    st.rerun()
        st.markdown("---")
    else:
        st.info("📌 Pin charts from any tab — they appear here and get included in your PDF.")
        st.markdown("---")

    # CSV download
    e1, e2 = st.columns(2)
    with e1:
        st.download_button("⬇️ Download Cleaned CSV",
                           data=df.to_csv(index=False).encode(),
                           file_name="cleaned_data.csv", mime="text/csv",
                           key="btn_dl_csv", use_container_width=True)
    with e2:
        if st.session_state["messages"]:
            chat_text = "\n\n".join(
                [f"{'You' if m['role']=='user' else 'Bot'}: {m['content']}"
                 for m in st.session_state["messages"]]
            )
            st.download_button("⬇️ Download Chat History",
                               data=chat_text.encode(),
                               file_name="chat_history.txt", mime="text/plain",
                               key="btn_dl_chat", use_container_width=True)
        else:
            st.info("No chat history yet.")

    st.markdown("---")
    st.markdown("#### 📄 PDF Report with Charts")
    st.caption("PDF includes: dataset summary + AI insights + all pinned charts + stats table")

    if st.button("🔄 Generate PDF Report", use_container_width=True):
        with st.spinner("Building PDF with charts..."):
            try:
                pdf_buf = create_pdf_report(
                    df,
                    st.session_state["last_insights"],
                    st.session_state["pinned_charts"],
                    filename=uploaded_file.name
                )
                st.download_button("⬇️ Download PDF Report",
                                   data=pdf_buf,
                                   file_name="analytics_report.pdf",
                                   mime="application/pdf",
                                   key="btn_dl_pdf",
                                   use_container_width=True)
            except Exception as e:
                st.error(f"PDF error: {str(e)}\nTip: Install kaleido — `pip install kaleido`")

    st.markdown("---")
    st.markdown("#### 📊 Stats Report (TXT)")
    report_txt = f"""AI DATA ANALYST PRO - REPORT
============================
File   : {uploaded_file.name}
Rows   : {df.shape[0]}
Columns: {df.shape[1]}
Numeric: {list(num_cols)}
Text   : {list(cat_cols)}
Missing: {missing_total}

STATISTICAL SUMMARY:
{df.describe().to_string()}
"""
    st.download_button("⬇️ Download Stats TXT",
                       data=report_txt.encode(),
                       file_name="stats_report.txt", mime="text/plain",
                       key="btn_dl_stats", use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 8 — EDA (Exploratory Data Analysis)
# ══════════════════════════════════════════════════════════════════════════════
with tab8:
    st.markdown("### 🔬 Exploratory Data Analysis (EDA)")
    st.caption("Full statistical deep-dive into every column")

    # ── Column Health Report ──────────────────────────────────────────────────
    st.markdown("#### 📋 Column Health Report")
    health_rows = []
    for col in df.columns:
        col_data = df[col]
        dtype    = str(col_data.dtype)
        missing  = col_data.isnull().sum()
        miss_pct = f"{missing / len(df) * 100:.1f}%"
        unique   = col_data.nunique()
        if pd.api.types.is_numeric_dtype(col_data):
            skew = f"{col_data.skew():.2f}"
            kurt = f"{col_data.kurtosis():.2f}"
            sample = f"min={col_data.min():.2f}, max={col_data.max():.2f}"
        else:
            skew = "—"
            kurt = "—"
            top  = col_data.value_counts().index[0] if unique > 0 else "—"
            sample = f"top='{top}'"
        health_rows.append({
            "Column": col, "Type": dtype, "Missing": missing,
            "Missing %": miss_pct, "Unique": unique,
            "Skewness": skew, "Kurtosis": kurt, "Range / Top": sample
        })
    health_df = pd.DataFrame(health_rows)
    st.dataframe(health_df, use_container_width=True, height=300)

    st.markdown("---")

    # ── Skewness & Distribution Shape ────────────────────────────────────────
    if len(num_cols) > 0:
        st.markdown("#### 📐 Skewness & Kurtosis (Numeric Columns)")
        skew_data = pd.DataFrame({
            "Column":   list(num_cols),
            "Skewness": [df[c].skew() for c in num_cols],
            "Kurtosis": [df[c].kurtosis() for c in num_cols],
            "Shape":    ["Normal" if abs(df[c].skew()) < 0.5
                         else "Right-skewed" if df[c].skew() > 0
                         else "Left-skewed" for c in num_cols]
        }).round(3)
        st.dataframe(skew_data, use_container_width=True)

        # Skewness bar chart
        fig_skew = px.bar(skew_data, x="Column", y="Skewness",
                          color="Shape", title="Skewness per Column",
                          template=PLOT_TEMPLATE,
                          color_discrete_map={
                              "Normal":       "#10B981",
                              "Right-skewed": ACCENT,
                              "Left-skewed":  "#F38BA8"
                          })
        fig_skew.add_hline(y=0, line_dash="dash", line_color=TEXT_SECONDARY)
        st.plotly_chart(fig_skew, use_container_width=True)

    st.markdown("---")

    # ── Scatter Matrix (Pairplot) ─────────────────────────────────────────────
    st.markdown("#### 🔗 Scatter Matrix (Pairplot)")
    pair_cols = list(num_cols)[:5]   # max 5 cols for readability
    if len(pair_cols) >= 2:
        color_opt = ["None"] + list(cat_cols)
        pair_color = st.selectbox("Color by", color_opt, key="pair_color")
        fig_pair = px.scatter_matrix(
            df, dimensions=pair_cols,
            color=None if pair_color == "None" else pair_color,
            title="Scatter Matrix",
            template=PLOT_TEMPLATE,
            height=600
        )
        fig_pair.update_traces(diagonal_visible=True, showupperhalf=False,
                               marker=dict(size=3, opacity=0.6))
        st.plotly_chart(fig_pair, use_container_width=True)
        if st.button("📌 Pin Pairplot", key="pin_pair"):
            st.session_state["pinned_charts"].append(("Scatter Matrix", fig_pair))
            st.toast("Pinned!", icon="📌")
    else:
        st.info("Need at least 2 numeric columns for scatter matrix.")

    st.markdown("---")

    # ── Distribution with Normal Curve Overlay ────────────────────────────────
    st.markdown("#### 🔔 Distribution vs Normal Curve")
    if len(num_cols) > 0:
        dn_col = st.selectbox("Select column", num_cols, key="dn_col")
        col_data = df[dn_col].dropna()
        mean_v, std_v = col_data.mean(), col_data.std()
        fig_dn = go.Figure()
        fig_dn.add_trace(go.Histogram(
            x=col_data, nbinsx=40, histnorm="probability density",
            name="Actual", marker_color=ACCENT, opacity=0.7
        ))
        x_range = np.linspace(col_data.min(), col_data.max(), 200)
        normal_y = (1 / (std_v * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x_range - mean_v) / std_v) ** 2)
        fig_dn.add_trace(go.Scatter(
            x=x_range, y=normal_y, mode="lines",
            name="Normal Curve", line=dict(color="#F38BA8", width=2.5)
        ))
        fig_dn.update_layout(
            title=f"{dn_col} — Distribution vs Normal Curve",
            template=PLOT_TEMPLATE, bargap=0.05
        )
        st.plotly_chart(fig_dn, use_container_width=True)
        skew_val = col_data.skew()
        st.info(f"📊 Mean: **{mean_v:.3f}** | Std: **{std_v:.3f}** | "
                f"Skewness: **{skew_val:.3f}** — "
                f"{'Approximately normal' if abs(skew_val) < 0.5 else 'Skewed distribution'}")

    st.markdown("---")

    # ── Unique Value Counts for Categorical Columns ───────────────────────────
    if len(cat_cols) > 0:
        st.markdown("#### 🏷️ Categorical Column Breakdown")
        cat_tabs = st.tabs([str(c) for c in list(cat_cols)[:6]])
        for i, col in enumerate(list(cat_cols)[:6]):
            with cat_tabs[i]:
                vc = df[col].value_counts().reset_index()
                vc.columns = [col, "Count"]
                vc["Percent"] = (vc["Count"] / len(df) * 100).round(1).astype(str) + "%"
                c_left, c_right = st.columns([1, 2])
                with c_left:
                    st.dataframe(vc.head(20), use_container_width=True, height=300)
                with c_right:
                    fig_vc = px.bar(vc.head(15), x=col, y="Count",
                                    title=f"Top values: {col}",
                                    template=PLOT_TEMPLATE,
                                    color_discrete_sequence=[ACCENT])
                    st.plotly_chart(fig_vc, use_container_width=True)

    st.markdown("---")

    # ── Missing Value Heatmap ─────────────────────────────────────────────────
    st.markdown("#### 🕳️ Missing Value Heatmap")
    missing_matrix = df.isnull().astype(int)
    if missing_matrix.sum().sum() > 0:
        fig_mv = px.imshow(
            missing_matrix.T,
            title="Missing Values (yellow = missing)",
            template=PLOT_TEMPLATE,
            color_continuous_scale=[[0, BG_SECONDARY], [1, "#F59E0B"]],
            aspect="auto", height=max(250, len(df.columns) * 25)
        )
        fig_mv.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig_mv, use_container_width=True)
    else:
        st.success("✅ No missing values — dataset is complete!")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 9 — STORYTELLING
# ══════════════════════════════════════════════════════════════════════════════
with tab9:
    st.markdown("### 📖 Data Storytelling")
    st.caption("Gemini reads your dataset and writes a full analytical narrative — like a data journalism piece")

    story_style = st.selectbox(
        "Story style",
        ["Business Report", "Data Journalism", "Executive Summary", "Technical Deep Dive"],
        key="story_style"
    )

    if st.button("✍️ Generate Story", use_container_width=True):
        if not api_key:
            st.warning("Please enter your Gemini API key in the sidebar.")
        else:
            with st.spinner("📖 Writing your data story..."):
                try:
                    genai.configure(api_key=api_key)
                    model = genai.GenerativeModel(model_choice)
                    style_prompts = {
                        "Business Report":     "Write as a formal business analyst report with executive tone.",
                        "Data Journalism":     "Write as an engaging data journalism article — tell the story hidden in the numbers.",
                        "Executive Summary":   "Write a concise executive summary — key findings, risks, and recommendations only.",
                        "Technical Deep Dive": "Write a technical deep-dive with statistical details, distributions, correlations, and anomalies.",
                    }
                    prompt = f"""You are a world-class data storyteller. Analyze this dataset and write a complete narrative.
{style_prompts[story_style]}

Structure your story with these EXACT sections:
## 🌍 Overview
(What is this dataset about? What time period, domain, scale?)

## 📈 Key Trends
(What patterns, growth, or changes are visible in the data?)

## 🔍 Interesting Findings
(Surprising facts, correlations, or anomalies — use real numbers)

## ⚠️ Red Flags & Risks
(Missing data, outliers, data quality issues, concerning patterns)

## 💡 Recommendations
(3-5 concrete, actionable recommendations based on the data)

## 🎯 Conclusion
(1 paragraph summary — what is the single most important takeaway?)

Use real column names, actual numbers, and percentages from the data.
Make it engaging, specific, and insightful.

DATASET:
{get_data_context(df)}"""
                    response = model.generate_content(prompt)
                    st.session_state["story"] = response.text
                except Exception as e:
                    st.error(f"Story generation error: {str(e)}")

    if st.session_state["story"]:
        # Render story beautifully section by section
        story_text = st.session_state["story"]
        sections   = story_text.split("## ")
        for section in sections:
            if not section.strip():
                continue
            lines     = section.strip().split("\n")
            title     = lines[0].strip()
            body      = "\n".join(lines[1:]).strip()
            icon_map  = {
                "🌍": "#1D4ED8", "📈": "#059669", "🔍": "#7C3AED",
                "⚠️": "#D97706", "💡": "#2563EB", "🎯": "#DC2626"
            }
            icon  = title[0] if title else "📌"
            color = icon_map.get(icon, ACCENT)
            st.markdown(f"""
<div style="background:{BG_SECONDARY};border-left:4px solid {color};
border-radius:0 10px 10px 0;padding:1rem 1.25rem;margin:0.75rem 0;">
<h4 style="color:{color};margin:0 0 0.5rem;">{title}</h4>
<p style="color:{TEXT_PRIMARY};line-height:1.7;margin:0;">{body.replace(chr(10), '<br>')}</p>
</div>""", unsafe_allow_html=True)

        st.markdown("---")
        # Key metrics strip
        if len(num_cols) > 0:
            st.markdown("#### 📊 Story Metrics")
            sm1, sm2, sm3, sm4 = st.columns(4)
            with sm1: st.markdown(f'<div class="stat-card"><div class="stat-number">{df.shape[0]:,}</div><div class="stat-label">Data Points</div></div>', unsafe_allow_html=True)
            with sm2: st.markdown(f'<div class="stat-card"><div class="stat-number">{df.shape[1]}</div><div class="stat-label">Variables</div></div>', unsafe_allow_html=True)
            with sm3: st.markdown(f'<div class="stat-card"><div class="stat-number">{df[num_cols].var().idxmax()}</div><div class="stat-label">Most Variable</div></div>', unsafe_allow_html=True)
            with sm4:
                miss_pct = f"{df.isnull().sum().sum() / (df.shape[0]*df.shape[1])*100:.1f}%"
                st.markdown(f'<div class="stat-card"><div class="stat-number">{miss_pct}</div><div class="stat-label">Missing Data</div></div>', unsafe_allow_html=True)

        st.markdown("---")

        # Auto-generate supporting charts for the story
        st.markdown("#### 📊 Supporting Charts")
        if len(num_cols) >= 2:
            ch1, ch2 = st.columns(2)
            with ch1:
                fig_s1 = px.histogram(df, x=num_cols[0], nbins=30,
                                      title=f"Distribution: {num_cols[0]}",
                                      template=PLOT_TEMPLATE,
                                      color_discrete_sequence=[ACCENT])
                st.plotly_chart(fig_s1, use_container_width=True)
            with ch2:
                fig_s2 = px.scatter(df, x=num_cols[0], y=num_cols[1],
                                    title=f"{num_cols[0]} vs {num_cols[1]}",
                                    template=PLOT_TEMPLATE,
                                    color_discrete_sequence=[ACCENT2])
                st.plotly_chart(fig_s2, use_container_width=True)

        if len(cat_cols) > 0:
            vc = df[cat_cols[0]].value_counts().head(10).reset_index()
            vc.columns = [cat_cols[0], "count"]
            fig_s3 = px.bar(vc, x=cat_cols[0], y="count",
                            title=f"Category Breakdown: {cat_cols[0]}",
                            template=PLOT_TEMPLATE,
                            color_discrete_sequence=["#10B981"])
            st.plotly_chart(fig_s3, use_container_width=True)

        st.markdown("---")
        # Download story
        sd1, sd2 = st.columns(2)
        with sd1:
            st.download_button(
                "⬇️ Download Story (TXT)",
                data=st.session_state["story"].encode(),
                file_name="data_story.txt",
                mime="text/plain",
                key="btn_dl_story_txt",
                use_container_width=True
            )
        with sd2:
            # Story as PDF
            if st.button("📄 Export Story as PDF", use_container_width=True, key="story_pdf_btn"):
                try:
                    buf = io.BytesIO()
                    doc = SimpleDocTemplate(buf, rightMargin=50, leftMargin=50,
                                            topMargin=50, bottomMargin=50)
                    styles = getSampleStyleSheet()
                    story_pdf = []
                    story_pdf.append(Paragraph("Data Story Report", styles["Title"]))
                    story_pdf.append(Paragraph(f"Dataset: {uploaded_file.name} | Style: {story_style}",
                                               styles["Normal"]))
                    story_pdf.append(Spacer(1, 16))
                    for line in st.session_state["story"].split("\n"):
                        line = line.strip()
                        if not line:
                            story_pdf.append(Spacer(1, 6))
                        elif line.startswith("## "):
                            story_pdf.append(Paragraph(line[3:], styles["Heading2"]))
                            story_pdf.append(Spacer(1, 4))
                        elif line.startswith("# "):
                            story_pdf.append(Paragraph(line[2:], styles["Heading1"]))
                        else:
                            story_pdf.append(Paragraph(line, styles["Normal"]))
                            story_pdf.append(Spacer(1, 4))
                    doc.build(story_pdf)
                    buf.seek(0)
                    st.download_button(
                        "⬇️ Download Story PDF",
                        data=buf,
                        file_name="data_story.pdf",
                        mime="application/pdf",
                        key="btn_dl_story_pdf",
                        use_container_width=True
                    )
                except Exception as e:
                    st.error(f"PDF error: {str(e)}")
    else:
        st.info("👆 Click 'Generate Story' to create your data narrative.")
        # Preview cards of what the story will contain
        prev1, prev2, prev3 = st.columns(3)
        with prev1:
            st.markdown(f'<div class="stat-card"><div class="stat-number">📖</div><div class="stat-label">Full narrative with 6 sections</div></div>', unsafe_allow_html=True)
        with prev2:
            st.markdown(f'<div class="stat-card"><div class="stat-number">📊</div><div class="stat-label">Auto supporting charts</div></div>', unsafe_allow_html=True)
        with prev3:
            st.markdown(f'<div class="stat-card"><div class="stat-number">📄</div><div class="stat-label">Downloadable as TXT & PDF</div></div>', unsafe_allow_html=True)

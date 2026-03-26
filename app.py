import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from io import StringIO

st.set_page_config(
    page_title="Social Pulse · Аналіз соцмереж",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne+Mono&family=Syne:wght@400;700;800&family=DM+Sans:wght@300;400;500&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.main { background: #07090f; }
[data-testid="stSidebar"] { background: #0b0d17 !important; border-right: 1px solid #1a1f35; }
h1,h2,h3 { font-family: 'Syne', sans-serif !important; color: #e0f0ff !important; }
.kpi {
    background: linear-gradient(135deg,#0d1120,#0a0e1c);
    border: 1px solid #1e2640; border-radius: 6px;
    padding: 18px 20px; position: relative; overflow: hidden;
}
.kpi::after {
    content:''; position:absolute; top:0; left:0; right:0; height:2px;
    background: linear-gradient(90deg,#00d4ff,#7b2fff);
}
.kpi-num { font-family:'Syne Mono',monospace; font-size:2rem; color:#00d4ff; line-height:1; }
.kpi-lbl { font-size:.72rem; color:#4a5280; text-transform:uppercase; letter-spacing:.15em; margin-top:5px; }
.kpi-sub { font-size:.78rem; color:#7b8ab8; margin-top:3px; }
.sec {
    font-family:'Syne',sans-serif; font-size:1rem; font-weight:700;
    color:#00d4ff; letter-spacing:.06em; text-transform:uppercase;
    border-left:3px solid #00d4ff; padding-left:10px; margin-bottom:12px;
}
[data-testid="stMetricValue"]{ color:#00d4ff!important; font-family:'Syne Mono',monospace!important; }
</style>
""", unsafe_allow_html=True)

BASE = dict(
    paper_bgcolor="#0a0c18", plot_bgcolor="#0a0c18",
    font=dict(family="DM Sans", color="#8892b0"),
    title_font=dict(family="Syne", color="#e0f0ff"),
    xaxis=dict(gridcolor="#141828", zerolinecolor="#141828", color="#5a6490"),
    yaxis=dict(gridcolor="#141828", zerolinecolor="#141828", color="#5a6490"),
    legend=dict(bgcolor="#0d1120", bordercolor="#1e2640", borderwidth=1),
    margin=dict(l=40,r=20,t=48,b=36),
)
CYAN="#00d4ff"; VIOLET="#7b2fff"; GREEN="#00e676"; PINK="#ff4081"; AMBER="#ffab40"
PLATFORM_COLORS={"Twitter":CYAN,"Reddit":VIOLET}
SENTIMENT_COLORS={"positive":GREEN,"neutral":"#40c4ff","negative":"#ff5252"}
PALETTE=[CYAN,VIOLET,GREEN,PINK,AMBER,"#40c4ff","#ff5252","#b0bec5"]

@st.cache_data
def load_default():
    try:
        return pd.read_csv("social_media_data.csv", parse_dates=["timestamp"])
    except Exception:
        return pd.DataFrame()

def prep(df):
    if "timestamp" in df.columns and not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    if "timestamp" in df.columns:
        df["hour"]  = df["timestamp"].dt.hour
        df["date"]  = df["timestamp"].dt.date
        df["week"]  = df["timestamp"].dt.to_period("W").astype(str)
        df["month"] = df["timestamp"].dt.to_period("M").astype(str)
        df["dow"]   = df["timestamp"].dt.day_name()
    for col in ["likes","retweets","replies","followers"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    return df

# ── Sidebar ──────────────────────────────────
with st.sidebar:
    st.markdown("## 📡 Social Pulse")
    st.caption("Аналіз соціальних мереж під час подій")
    st.markdown("---")
    up = st.file_uploader("📂 Завантажити CSV", type=["csv"])
    if up:
        df_raw = pd.read_csv(StringIO(up.read().decode("utf-8", errors="replace")))
        df = prep(df_raw)
        st.success(f"✅ {len(df)} записів")
    else:
        df = load_default()
        if not df.empty:
            df = prep(df)
            st.info("ℹ️ Демо-дані (1 500 постів)")

    st.markdown("### 🔍 Фільтри")
    if not df.empty:
        platforms_all   = sorted(df["platform"].dropna().unique()) if "platform" in df.columns else []
        hashtags_all    = sorted(df["hashtag"].dropna().unique())  if "hashtag"  in df.columns else []
        sentiments_all  = sorted(df["sentiment"].dropna().unique()) if "sentiment" in df.columns else []
        sel_plat = st.multiselect("Платформа", platforms_all, default=platforms_all)
        sel_hash = st.multiselect("Хештег", hashtags_all, default=hashtags_all)
        sel_sent = st.multiselect("Сентимент", sentiments_all, default=sentiments_all)
        mask = pd.Series([True]*len(df))
        if sel_plat and "platform" in df.columns: mask &= df["platform"].isin(sel_plat)
        if sel_hash and "hashtag"  in df.columns: mask &= df["hashtag"].isin(sel_hash)
        if sel_sent and "sentiment" in df.columns: mask &= df["sentiment"].isin(sel_sent)
        dff = df[mask].copy()
    else:
        dff = pd.DataFrame()
    st.markdown("---")
    n_clusters = st.slider("Кількість кластерів (K-Means)", 2, 8, 4)
    st.caption("Тема 12 · Завдання 17")

# ── Main ─────────────────────────────────────
st.markdown("# 📡 Social Pulse — Аналіз Соцмереж Під Час Подій")
if dff.empty:
    st.warning("Немає даних. Завантажте CSV або скиньте фільтри.")
    st.stop()

# KPI
total   = len(dff)
uniq_h  = dff["hashtag"].nunique()  if "hashtag"  in dff.columns else 0
uniq_u  = dff["username"].nunique() if "username" in dff.columns else 0
tot_eng = int(dff[["likes","retweets","replies"]].sum().sum()) if "likes" in dff.columns else 0
top_h   = dff["hashtag"].value_counts().idxmax() if "hashtag" in dff.columns and total else "—"
plat_split = dff["platform"].value_counts() if "platform" in dff.columns else pd.Series()
plat_str = " · ".join([f"{p}: {n}" for p,n in plat_split.items()])

k1,k2,k3,k4,k5 = st.columns(5)
for col, val, lbl, sub in zip(
    [k1,k2,k3,k4,k5],
    [total, uniq_h, uniq_u, f"{tot_eng:,}", len(plat_split)],
    ["Всього постів","Хештегів","Унікальних юзерів","Залученість (сум.)","Платформи"],
    ["","top: "+top_h,"","likes + RT + replies", plat_str],
):
    with col:
        st.markdown(f"""<div class='kpi'>
            <div class='kpi-num'>{val}</div>
            <div class='kpi-lbl'>{lbl}</div>
            <div class='kpi-sub'>{sub}</div>
        </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Хештег-аналіз", "⏱ Часова активність", "🤖 Кластеризація", "📋 Дані"
])

# ══ TAB 1: Hashtag ════════════════════════════
with tab1:
    c1,c2 = st.columns([3,2])
    with c1:
        st.markdown("<div class='sec'>Топ хештегів за кількістю постів</div>", unsafe_allow_html=True)
        top_n = st.slider("Топ-N", 5, 15, 10, key="tn")
        hc = dff["hashtag"].value_counts().head(top_n).reset_index()
        hc.columns = ["hashtag","count"]
        fig = px.bar(hc, y="hashtag", x="count", orientation="h",
                     color="count", color_continuous_scale=[[0,"#0d1120"],[0.5,"#0040a0"],[1,CYAN]],
                     text="count")
        fig.update_traces(textposition="outside")
        fig.update_layout(**BASE, coloraxis_showscale=False, title="")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown("<div class='sec'>Сентимент за хештегом</div>", unsafe_allow_html=True)
        if "sentiment" in dff.columns:
            top_tags = dff["hashtag"].value_counts().head(8).index
            sent_df  = dff[dff["hashtag"].isin(top_tags)].groupby(["hashtag","sentiment"]).size().reset_index(name="n")
            fig2 = px.bar(sent_df, x="hashtag", y="n", color="sentiment",
                          color_discrete_map=SENTIMENT_COLORS, barmode="stack", text_auto=True)
            fig2.update_layout(**BASE, xaxis_tickangle=-30, title="", xaxis_title="", yaxis_title="")
            st.plotly_chart(fig2, use_container_width=True)

    c3,c4 = st.columns(2)
    with c3:
        st.markdown("<div class='sec'>Платформа + Сентимент (sunburst)</div>", unsafe_allow_html=True)
        if "platform" in dff.columns and "sentiment" in dff.columns:
            sb = dff.groupby(["platform","sentiment"]).size().reset_index(name="count")
            fig3 = px.sunburst(sb, path=["platform","sentiment"], values="count",
                               color="platform", color_discrete_map=PLATFORM_COLORS)
            fig3.update_layout(**BASE, title="")
            st.plotly_chart(fig3, use_container_width=True)

    with c4:
        st.markdown("<div class='sec'>Залученість по хештегу (box)</div>", unsafe_allow_html=True)
        if "likes" in dff.columns:
            top8 = dff["hashtag"].value_counts().head(8).index
            fig4 = px.box(dff[dff["hashtag"].isin(top8)], x="hashtag", y="likes",
                          color="hashtag", color_discrete_sequence=PALETTE)
            fig4.update_layout(**BASE, showlegend=False, xaxis_tickangle=-30, title="")
            st.plotly_chart(fig4, use_container_width=True)

# ══ TAB 2: Timeline ═══════════════════════════
with tab2:
    st.markdown("<div class='sec'>Активність за датою</div>", unsafe_allow_html=True)
    if "date" in dff.columns:
        gran = st.radio("Гранулярність", ["День","Тиждень","Місяць"], horizontal=True)
        g_col = {"День":"date","Тиждень":"week","Місяць":"month"}[gran]
        if g_col in dff.columns:
            ts_df = dff.groupby([g_col,"platform"]).size().reset_index(name="posts")
            fig5  = px.area(ts_df, x=g_col, y="posts", color="platform",
                            color_discrete_map=PLATFORM_COLORS)
            fig5.update_traces(opacity=0.7)
            fig5.update_layout(**BASE, title="", xaxis_title="", yaxis_title="Кількість постів")
            st.plotly_chart(fig5, use_container_width=True)

    c5,c6 = st.columns(2)
    with c5:
        st.markdown("<div class='sec'>Активність по годинах доби</div>", unsafe_allow_html=True)
        if "hour" in dff.columns:
            hourly = dff.groupby(["hour","platform"]).size().reset_index(name="posts")
            fig6 = px.line(hourly, x="hour", y="posts", color="platform",
                           color_discrete_map=PLATFORM_COLORS, markers=True)
            fig6.update_traces(line_width=2.5, marker_size=5)
            fig6.update_layout(**BASE, title="", xaxis_title="Година", yaxis_title="Пости")
            st.plotly_chart(fig6, use_container_width=True)

    with c6:
        st.markdown("<div class='sec'>Теплова карта: день тижня × година</div>", unsafe_allow_html=True)
        if "dow" in dff.columns and "hour" in dff.columns:
            dow_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
            uk_dow = {"Monday":"Пн","Tuesday":"Вт","Wednesday":"Ср","Thursday":"Чт",
                      "Friday":"Пт","Saturday":"Сб","Sunday":"Нд"}
            heat = dff.groupby(["dow","hour"]).size().unstack(fill_value=0)
            heat = heat.reindex([d for d in dow_order if d in heat.index])
            fig7 = go.Figure(go.Heatmap(
                z=heat.values, x=list(heat.columns),
                y=[uk_dow.get(d,d) for d in heat.index],
                colorscale=[[0,"#07090f"],[0.4,"#0d2a50"],[1,CYAN]],
                hoverongaps=False,
            ))
            fig7.update_layout(**BASE, title="", xaxis_title="Година")
            st.plotly_chart(fig7, use_container_width=True)

    st.markdown("<div class='sec'>Топ-5 хештегів у часі</div>", unsafe_allow_html=True)
    if "date" in dff.columns and "hashtag" in dff.columns:
        top5 = dff["hashtag"].value_counts().head(5).index.tolist()
        stream = dff[dff["hashtag"].isin(top5)].groupby(["date","hashtag"]).size().reset_index(name="posts")
        fig8 = px.line(stream, x="date", y="posts", color="hashtag",
                       color_discrete_sequence=PALETTE)
        fig8.update_traces(line_width=2)
        fig8.update_layout(**BASE, title="", xaxis_title="", yaxis_title="Пости/день")
        st.plotly_chart(fig8, use_container_width=True)

# ══ TAB 3: Clustering ══════════════════════════
with tab3:
    st.markdown("<div class='sec'>K-Means кластеризація користувачів за поведінкою</div>", unsafe_allow_html=True)
    FCOLS = [c for c in ["likes","retweets","replies","followers"] if c in dff.columns]
    if len(FCOLS) < 2:
        st.warning("Потрібні колонки: likes, retweets, replies, followers")
    else:
        user_agg = dff.groupby("username").agg({**{c:"sum" for c in FCOLS},"hashtag":"nunique"}).reset_index()
        user_agg.columns = ["username"] + FCOLS + ["unique_hashtags"]
        posts_per_user = dff.groupby("username").size().rename("posts_count")
        user_agg = user_agg.merge(posts_per_user, on="username")
        features = FCOLS + ["unique_hashtags","posts_count"]

        X  = user_agg[features].fillna(0)
        Xs = StandardScaler().fit_transform(X)
        k  = min(n_clusters, len(user_agg))
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        user_agg["cluster"] = km.fit_predict(Xs).astype(str)

        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(Xs)
        user_agg["pca_x"] = coords[:,0]
        user_agg["pca_y"] = coords[:,1]

        c7,c8 = st.columns([3,2])
        with c7:
            st.markdown("**PCA-проєкція (2D)**")
            fig9 = px.scatter(user_agg, x="pca_x", y="pca_y", color="cluster",
                              hover_data=["username"]+FCOLS, color_discrete_sequence=PALETTE, opacity=0.75)
            fig9.update_traces(marker_size=7)
            fig9.update_layout(**BASE, title="",
                               xaxis_title=f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)",
                               yaxis_title=f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
            st.plotly_chart(fig9, use_container_width=True)

        with c8:
            st.markdown("**Розмір кластерів**")
            cl_size = user_agg["cluster"].value_counts().reset_index()
            cl_size.columns = ["cluster","users"]
            fig10 = px.pie(cl_size, values="users", names="cluster", hole=0.45,
                           color_discrete_sequence=PALETTE)
            fig10.update_layout(**BASE, title="")
            st.plotly_chart(fig10, use_container_width=True)

        # Radar
        st.markdown("**Профіль кластерів (радарна діаграма)**")
        profile = user_agg.groupby("cluster")[features].mean()
        profile_norm = (profile - profile.min()) / (profile.max() - profile.min() + 1e-9)
        fig11 = go.Figure()
        for i,(cl,row) in enumerate(profile_norm.iterrows()):
            vals = row.tolist() + [row.tolist()[0]]
            cats = features + [features[0]]
            fig11.add_trace(go.Scatterpolar(r=vals, theta=cats, name=f"Кластер {cl}",
                fill="toself", opacity=0.55,
                line=dict(color=PALETTE[int(cl)%len(PALETTE)], width=2)))
        fig11.update_layout(**BASE,
            polar=dict(bgcolor="#0a0c18",
                       radialaxis=dict(visible=True, color="#2a3050", gridcolor="#1a2035"),
                       angularaxis=dict(color="#5a6490")), title="")
        st.plotly_chart(fig11, use_container_width=True)

        st.markdown("**Середні показники по кластерах**")
        st.dataframe(user_agg.groupby("cluster")[features].mean().round(1), use_container_width=True)

        if "user_type" in dff.columns:
            st.markdown("**Типи користувачів у кластерах (теплова карта)**")
            mapping = dff.groupby("username")["user_type"].first().reset_index()
            merged  = user_agg[["username","cluster"]].merge(mapping, on="username")
            heat2   = merged.groupby(["cluster","user_type"]).size().unstack(fill_value=0)
            fig12   = px.imshow(heat2, color_continuous_scale=[[0,"#07090f"],[1,CYAN]], text_auto=True)
            fig12.update_layout(**BASE, title="", coloraxis_showscale=False)
            st.plotly_chart(fig12, use_container_width=True)

# ══ TAB 4: Data ════════════════════════════════
with tab4:
    st.markdown("<div class='sec'>Реєстр постів</div>", unsafe_allow_html=True)
    search = st.text_input("🔎 Пошук", placeholder="Хештег, юзер, платформа…")
    show_df = dff.copy()
    if search:
        show_df = show_df[show_df.apply(lambda r: r.astype(str).str.contains(search, case=False).any(), axis=1)]
    st.markdown(f"**Знайдено:** {len(show_df)} записів")
    cols_show = [c for c in ["post_id","platform","username","user_type","hashtag","timestamp","likes","retweets","replies","sentiment","followers"] if c in show_df.columns]
    st.dataframe(show_df[cols_show], use_container_width=True, height=400, hide_index=True)
    st.download_button("⬇️ Завантажити CSV", dff.to_csv(index=False).encode("utf-8"),
                       "social_filtered.csv", "text/csv")

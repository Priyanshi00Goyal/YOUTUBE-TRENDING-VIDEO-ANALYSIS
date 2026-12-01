
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
)

# =========================================================
# PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="YouTube Analytics | ML Project",
    page_icon="▶️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# CUSTOM CSS — PREMIUM DARK DASHBOARD
# =========================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse at 10% 0%, #202050 0%, transparent 40%),
        radial-gradient(ellipse at 95% 15%, #25133e 0%, transparent 35%),
        #090b14;
    color: #f2f3ff;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111326 0%, #0b0d18 100%);
    border-right: 1px solid #292b46;
}

[data-testid="stSidebar"] * {
    color: #eeeeff;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

h1, h2, h3 {
    color: #f8f8ff !important;
    letter-spacing: -0.7px;
}

p, label, .stMarkdown {
    color: #c5c7dc;
}

.hero {
    background: linear-gradient(115deg, #171934 0%, #241641 52%, #152748 100%);
    border: 1px solid #3b3767;
    border-radius: 24px;
    padding: 30px 34px;
    margin-bottom: 25px;
    position: relative;
    overflow: hidden;
}

.hero h1 {
    font-size: 36px;
    font-weight: 800;
    margin: 8px 0;
    line-height: 1.2;
}

.hero p {
    font-size: 14px;
    color: #c5c8e8;
    margin-bottom: 0;
}

.eyebrow {
    color: #b7a4ff;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.metric-card {
    background: linear-gradient(145deg, #171a2d, #101321);
    border: 1px solid #2b2e49;
    border-radius: 18px;
    padding: 20px;
    min-height: 130px;
    box-shadow: 0 8px 28px #00000025;
}

.metric-label {
    color: #a4a9c4;
    font-size: 12px;
    font-weight: 600;
    margin-bottom: 12px;
}

.metric-value {
    color: #ffffff;
    font-size: 27px;
    font-weight: 800;
    line-height: 1.2;
}

.metric-foot {
    color: #a99aff;
    font-size: 11px;
    margin-top: 9px;
}

.panel {
    background: #111423;
    border: 1px solid #292d46;
    border-radius: 18px;
    padding: 20px 22px;
    margin-bottom: 18px;
}

.panel-title {
    color: #f4f3ff;
    font-weight: 700;
    font-size: 17px;
    margin-bottom: 4px;
}

.panel-subtitle {
    color: #9198b6;
    font-size: 12px;
    margin-bottom: 18px;
}

div.stButton > button {
    background: linear-gradient(100deg, #8265ff, #a855f7);
    color: white;
    border: none;
    border-radius: 11px;
    font-weight: 700;
    padding: 0.65rem 1rem;
    transition: 0.2s ease;
}

div.stButton > button:hover {
    background: linear-gradient(100deg, #967fff, #c084fc);
    color: white;
    border: none;
    transform: translateY(-1px);
}

.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: #111423;
    padding: 7px;
    border-radius: 13px;
}

.stTabs [data-baseweb="tab"] {
    background: transparent;
    border-radius: 9px;
    color: #b5bad1;
    padding: 10px 16px;
}

.stTabs [aria-selected="true"] {
    background: #30265a !important;
    color: white !important;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #292d46;
    border-radius: 12px;
    overflow: hidden;
}

hr {
    border-color: #292d46;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}

.small-note {
    color: #8991ae;
    font-size: 11px;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# DATA GENERATION
# =========================================================
@st.cache_data
def create_dataset(n=1000, seed=42):
    rng = np.random.default_rng(seed)

    categories = [
        "Music", "Gaming", "Education",
        "Comedy", "Sports", "Technology"
    ]

    category = rng.choice(categories, n)
    views = rng.integers(1000, 2_000_000, n)

    likes_rate = rng.beta(2.2, 22, n)
    comments_rate = rng.beta(1.5, 100, n)

    likes = (views * likes_rate).astype(int)
    comments = (views * comments_rate).astype(int)
    duration = rng.integers(30, 1800, n)

    engagement_rate = (likes + comments) / views

    threshold = float(np.median(engagement_rate))

    df = pd.DataFrame({
        "Category": category,
        "Views": views,
        "Likes": likes,
        "Comments": comments,
        "Duration": duration,
        "Engagement Rate": engagement_rate,
        "High Engagement": (
            engagement_rate >= threshold
        ).astype(int),
    })

    return df, threshold


df, threshold = create_dataset()

FEATURES = [
    "Category", "Views", "Likes",
    "Comments", "Duration"
]

X = pd.get_dummies(
    df[FEATURES],
    columns=["Category"]
)

y = df["High Engagement"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

model = DecisionTreeClassifier(
    max_depth=5,
    min_samples_leaf=5,
    random_state=42,
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
precision = precision_score(
    y_test, predictions, zero_division=0
)
recall = recall_score(
    y_test, predictions, zero_division=0
)
f1 = f1_score(
    y_test, predictions, zero_division=0
)


# =========================================================
# REUSABLE VISUAL COMPONENTS
# =========================================================
def metric_card(label, value, foot):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-foot">{foot}</div>
    </div>
    """, unsafe_allow_html=True)


def panel_heading(title, subtitle=""):
    st.markdown(f"""
    <div class="panel">
        <div class="panel-title">{title}</div>
        <div class="panel-subtitle">{subtitle}</div>
    </div>
    """, unsafe_allow_html=True)


def style_chart(fig, height=350):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Inter",
            color="#c5c7dc",
            size=11
        ),
        margin=dict(l=15, r=15, t=35, b=15),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#c5c7dc")
        ),
        xaxis=dict(
            gridcolor="#262940",
            zerolinecolor="#262940"
        ),
        yaxis=dict(
            gridcolor="#262940",
            zerolinecolor="#262940"
        ),
    )
    return fig


# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding:20px 0 14px;">
        <div style="
            font-size:42px;
            background:linear-gradient(120deg,#a78bfa,#60a5fa);
            -webkit-background-clip:text;
            -webkit-text-fill-color:transparent;
        ">▶</div>
        <div style="font-size:20px;font-weight:800;">
            VISION<span style="color:#a78bfa">TUBE</span>
        </div>
        <div style="font-size:10px;color:#9299b8;letter-spacing:2px;">
            MACHINE LEARNING LAB
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Explore Data",
            "Predict Engagement",
            "Model Performance",
            "Project Details",
        ],
        label_visibility="visible",
    )

    st.divider()

    st.markdown("#### MODEL INFORMATION")
    st.markdown("**Algorithm:** Decision Tree")
    st.markdown("**Training split:** 80%")
    st.markdown("**Testing split:** 20%")
    st.markdown("**Dataset:** Synthetic sample")

    st.divider()

    st.markdown("""
    <div class="small-note">
    ML-1 • PCS 211<br>
    Group 25 • Roll Nos. 49 & 50<br><br>
    Educational project prototype
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# OVERVIEW
# =========================================================
if page == "Overview":

    st.markdown(f"""
    <div class="hero">
        <div class="eyebrow">INTELLIGENCE DASHBOARD / 01</div>
        <h1>YouTube Trending<br>Video Analysis ✦</h1>
        <p>
            Discover engagement patterns, explore video metrics,
            and classify videos using Machine Learning.
        </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "TOTAL VIDEOS",
            f"{len(df):,}",
            "Synthetic sample records"
        )

    with c2:
        metric_card(
            "MODEL ACCURACY",
            f"{accuracy:.1%}",
            "Held-out test set"
        )

    with c3:
        metric_card(
            "VIDEO CATEGORIES",
            str(df["Category"].nunique()),
            "Categories represented"
        )

    with c4:
        metric_card(
            "HIGH ENGAGEMENT",
            f"{df['High Engagement'].mean():.1%}",
            "Share of sample videos"
        )

    st.write("")

    left, right = st.columns([1.25, 1])

    with left:
        st.markdown("""
        <div class="panel">
            <div class="panel-title">Video Category Distribution</div>
            <div class="panel-subtitle">
                Number of records in each category
            </div>
        </div>
        """, unsafe_allow_html=True)

        counts = (
            df["Category"]
            .value_counts()
            .rename_axis("Category")
            .reset_index(name="Videos")
        )

        fig = px.bar(
            counts,
            x="Category",
            y="Videos",
            color="Category",
            color_discrete_sequence=[
                "#8b5cf6", "#60a5fa", "#34d399",
                "#f472b6", "#fbbf24", "#22d3ee"
            ],
        )

        fig.update_layout(showlegend=False)
        fig.update_traces(
            marker_line_width=0,
            opacity=0.9,
            hovertemplate="%{x}<br>Videos: %{y}<extra></extra>",
        )
        st.plotly_chart(
            style_chart(fig, 340),
            use_container_width=True
        )

    with right:
        st.markdown("""
        <div class="panel">
            <div class="panel-title">Engagement Composition</div>
            <div class="panel-subtitle">
                High versus low engagement labels
            </div>
        </div>
        """, unsafe_allow_html=True)

        engagement_counts = (
            df["High Engagement"]
            .map({0: "Low Engagement", 1: "High Engagement"})
            .value_counts()
            .rename_axis("Engagement")
            .reset_index(name="Videos")
        )

        fig = px.pie(
            engagement_counts,
            names="Engagement",
            values="Videos",
            hole=0.72,
            color="Engagement",
            color_discrete_map={
                "High Engagement": "#a78bfa",
                "Low Engagement": "#334155",
            },
        )

        fig.update_traces(
            textposition="outside",
            textinfo="percent",
            marker=dict(line=dict(color="#111423", width=4)),
        )

        st.plotly_chart(
            style_chart(fig, 340),
            use_container_width=True
        )

    st.markdown("""
    <div class="panel">
        <div class="panel-title">Project Workflow</div>
        <div class="panel-subtitle">
            From raw attributes to a classification result
        </div>
    </div>
    """, unsafe_allow_html=True)

    stages = st.columns(5)

    workflow = [
        ("01", "Dataset", "Generate video records"),
        ("02", "Preprocessing", "Encode categories"),
        ("03", "Training", "Fit Decision Tree"),
        ("04", "Evaluation", "Test predictions"),
        ("05", "Prediction", "Classify a video"),
    ]

    for col, (number, title, description) in zip(stages, workflow):
        with col:
            st.markdown(f"""
            <div class="metric-card" style="min-height:125px;">
                <div class="eyebrow">{number}</div>
                <div style="font-size:15px;font-weight:700;margin:10px 0;">
                    {title}
                </div>
                <div style="font-size:11px;color:#9299b8;">
                    {description}
                </div>
            </div>
            """, unsafe_allow_html=True)


# =========================================================
# EXPLORE DATA
# =========================================================
elif page == "Explore Data":

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">DATA EXPLORER / 02</div>
        <h1>Explore the Data 🔎</h1>
        <p>Understand video attributes and engagement patterns.</p>
    </div>
    """, unsafe_allow_html=True)

    selected_categories = st.multiselect(
        "Filter by video category",
        options=sorted(df["Category"].unique()),
        default=sorted(df["Category"].unique()),
    )

    filtered = df[
        df["Category"].isin(selected_categories)
    ]

    a, b, c = st.columns(3)

    with a:
        metric_card(
            "FILTERED RECORDS",
            f"{len(filtered):,}",
            "Matching selected categories"
        )

    with b:
        metric_card(
            "AVERAGE VIEWS",
            f"{filtered['Views'].mean():,.0f}" if len(filtered) else "—",
            "Across filtered videos"
        )

    with c:
        metric_card(
            "AVERAGE ENGAGEMENT",
            f"{filtered['Engagement Rate'].mean():.2%}" if len(filtered) else "—",
            "Likes + comments per view"
        )

    st.write("")

    left, right = st.columns(2)

    with left:
        st.markdown("#### Views vs Likes")

        fig = px.scatter(
            filtered,
            x="Views",
            y="Likes",
            color="Category",
            opacity=0.65,
            hover_data=["Comments", "Duration"],
            color_discrete_sequence=px.colors.qualitative.Vivid,
        )

        fig.update_xaxes(type="log")
        fig.update_yaxes(type="log")
        st.plotly_chart(
            style_chart(fig, 400),
            use_container_width=True
        )

    with right:
        st.markdown("#### Engagement by Category")

        if len(filtered):
            fig = px.box(
                filtered,
                x="Category",
                y="Engagement Rate",
                color="Category",
                color_discrete_sequence=px.colors.qualitative.Vivid,
            )
            fig.update_layout(showlegend=False)
            fig.update_yaxes(tickformat=".1%")
            st.plotly_chart(
                style_chart(fig, 400),
                use_container_width=True
            )
        else:
            st.info("Select at least one category to display the chart.")

    st.markdown("#### Dataset Preview")

    st.dataframe(
        filtered.head(100),
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        "⬇ Download filtered dataset",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="youtube_trending_sample.csv",
        mime="text/csv",
    )


# =========================================================
# PREDICT ENGAGEMENT
# =========================================================
elif page == "Predict Engagement":

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">PREDICTION STUDIO / 03</div>
        <h1>Video Engagement Predictor ✨</h1>
        <p>Enter video details and get a Decision Tree classification.</p>
    </div>
    """, unsafe_allow_html=True)

    left, right = st.columns([1, 1.05], gap="large")

    with left:
        st.markdown("### Video Information")

        with st.form("prediction_form"):

            category = st.selectbox(
                "Video category",
                sorted(df["Category"].unique()),
            )

            views = st.number_input(
                "Total views",
                min_value=1,
                max_value=100_000_000,
                value=100000,
                step=1000,
            )

            likes = st.number_input(
                "Total likes",
                min_value=0,
                max_value=100_000_000,
                value=5000,
                step=100,
            )

            comments = st.number_input(
                "Total comments",
                min_value=0,
                max_value=10_000_000,
                value=250,
                step=10,
            )

            duration = st.number_input(
                "Video duration (seconds)",
                min_value=1,
                max_value=86400,
                value=600,
                step=30,
            )

            submitted = st.form_submit_button(
                "✦ Analyze Video",
                use_container_width=True,
            )

    with right:
        st.markdown("### Prediction Result")

        if submitted:
            if likes > views or comments > views:
                st.warning(
                    "Check the inputs: likes or comments exceed views. "
                    "You can still run the demonstration, but these values "
                    "may not be realistic."
                )

            new_video = pd.DataFrame([{
                "Category": category,
                "Views": views,
                "Likes": likes,
                "Comments": comments,
                "Duration": duration,
            }])

            new_video = pd.get_dummies(
                new_video,
                columns=["Category"],
            )

            new_video = new_video.reindex(
                columns=X.columns,
                fill_value=0,
            )

            result = int(model.predict(new_video)[0])
            probabilities = model.predict_proba(new_video)[0]
            confidence = float(max(probabilities))

            if result == 1:
                st.markdown(f"""
                <div class="hero" style="
                    background:linear-gradient(135deg,#172e35,#163c35);
                    border-color:#286f60;">
                    <div class="eyebrow" style="color:#6ee7b7;">
                        CLASSIFICATION RESULT
                    </div>
                    <h1 style="font-size:30px;">HIGH ENGAGEMENT ↗</h1>
                    <p>The model assigned this video to the high-engagement class.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="hero" style="
                    background:linear-gradient(135deg,#30213c,#281d38);
                    border-color:#69418c;">
                    <div class="eyebrow" style="color:#c4b5fd;">
                        CLASSIFICATION RESULT
                    </div>
                    <h1 style="font-size:30px;">LOW ENGAGEMENT ↘</h1>
                    <p>The model assigned this video to the low-engagement class.</p>
                </div>
                """, unsafe_allow_html=True)

            metric_card(
                "MODEL CONFIDENCE",
                f"{confidence:.1%}",
                "Probability for the predicted class",
            )

            st.write("")
            st.markdown("#### Submitted Video Metrics")

            m1, m2 = st.columns(2)

            with m1:
                metric_card(
                    "LIKE RATE",
                    f"{likes / views:.2%}",
                    "Likes divided by views",
                )

            with m2:
                metric_card(
                    "ENGAGEMENT RATE",
                    f"{(likes + comments) / views:.2%}",
                    "Likes + comments divided by views",
                )

            st.caption(
                "Confidence is a model probability, not a guarantee "
                "that a real YouTube video will perform this way."
            )

        else:
            st.markdown("""
            <div class="panel" style="padding:40px 24px;text-align:center;">
                <div style="font-size:48px;">🎬</div>
                <h3>Ready to Analyze</h3>
                <p>
                    Complete the form and click Analyze Video
                    to see your classification.
                </p>
            </div>
            """, unsafe_allow_html=True)

    st.info(
        "This prototype uses synthetic educational data. "
        "Its predictions do not represent actual YouTube forecasts."
    )


# =========================================================
# MODEL PERFORMANCE
# =========================================================
elif page == "Model Performance":

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">MODEL LAB / 04</div>
        <h1>Model Performance 📊</h1>
        <p>Evaluate the Decision Tree on held-out test data.</p>
    </div>
    """, unsafe_allow_html=True)

    cols = st.columns(4)

    for col, label, value, foot in zip(
        cols,
        ["ACCURACY", "PRECISION", "RECALL", "F1 SCORE"],
        [accuracy, precision, recall, f1],
        [
            "Correct predictions",
            "Positive prediction quality",
            "Positive cases identified",
            "Balance of precision and recall",
        ],
    ):
        with col:
            metric_card(label, f"{value:.1%}", foot)

    st.write("")

    left, right = st.columns(2)

    with left:
        st.markdown("#### Confusion Matrix")

        cm = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1],
        )

        fig = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=["Predicted Low", "Predicted High"],
                y=["Actual Low", "Actual High"],
                colorscale=[
                    [0, "#171a2d"],
                    [0.5, "#5743a8"],
                    [1, "#a78bfa"],
                ],
                text=cm,
                texttemplate="%{text}",
                textfont=dict(size=20, color="white"),
                showscale=False,
            )
        )

        st.plotly_chart(
            style_chart(fig, 360),
            use_container_width=True,
        )

    with right:
        st.markdown("#### Feature Importance")

        importance = pd.DataFrame({
            "Feature": X.columns,
            "Importance": model.feature_importances_,
        }).sort_values("Importance", ascending=True)

        fig = px.bar(
            importance.tail(12),
            x="Importance",
            y="Feature",
            orientation="h",
            color="Importance",
            color_continuous_scale=["#5141a8", "#c4b5fd"],
        )

        fig.update_layout(
            coloraxis_showscale=False,
            yaxis_title="",
            xaxis_title="Importance",
        )

        st.plotly_chart(
            style_chart(fig, 360),
            use_container_width=True,
        )

    st.markdown("#### Classification Report")

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Low Engagement", "High Engagement"],
        output_dict=True,
        zero_division=0,
    )

    report_df = pd.DataFrame(report).transpose()

    st.dataframe(
        report_df.round(3),
        use_container_width=True,
    )

    st.caption(
        "Results depend on the generated sample and its target definition. "
        "They should not be interpreted as real-world YouTube model performance."
    )


# =========================================================
# PROJECT DETAILS
# =========================================================
elif page == "Project Details":

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">PROJECT DOCUMENTATION / 05</div>
        <h1>Behind the Model 💡</h1>
        <p>Understand the objective, algorithm, workflow and limitations.</p>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("🎯 Problem Statement", expanded=True):
        st.write(
            "Build a beginner-level machine-learning application that "
            "classifies a video into a relatively high- or low-engagement "
            "group using its category, views, likes, comments and duration."
        )

    with st.expander("🧠 Machine Learning Algorithm"):
        st.write(
            "A Decision Tree Classifier learns feature-based splits "
            "from labelled examples. The trained tree assigns a class "
            "to new records based on the learned rules."
        )

    with st.expander("⚙️ Methodology"):
        st.markdown("""
        1. Generate a reproducible synthetic dataset.
        2. Calculate engagement rate: (likes + comments) / views.
        3. Label records above or equal to the sample median as high engagement.
        4. One-hot encode the video category.
        5. Split the data into 80% training and 20% testing.
        6. Train a Decision Tree Classifier.
        7. Evaluate the predictions with classification metrics.
        8. Use the trained model to classify user-entered video details.
        """)

    with st.expander("📐 System Architecture"):
        st.code(
            "Video Attributes\n"
            "      ↓\n"
            "Dataset Preparation\n"
            "      ↓\n"
            "Category Encoding\n"
            "      ↓\n"
            "Train / Test Split\n"
            "      ↓\n"
            "Decision Tree Classifier\n"
            "      ↓\n"
            "Model Evaluation\n"
            "      ↓\n"
            "Interactive Prediction Dashboard",
            language="text",
        )

    with st.expander("⚠️ Limitations and Future Scope"):
        st.write(
            "The current dataset is synthetic, not an official YouTube dataset. "
            "The label is calculated from likes, comments and views, which are "
            "also model inputs. This makes the task suitable for demonstrating "
            "a classification workflow, but it limits independent interpretation "
            "of model performance. Future work should use a documented, "
            "appropriately licensed public dataset and a carefully defined target."
        )

    with st.expander("📚 References"):
        st.markdown("""
        - Scikit-learn Decision Trees:
          https://scikit-learn.org/stable/modules/tree.html
        - Scikit-learn Model Evaluation:
          https://scikit-learn.org/stable/modules/model_evaluation.html
        - Streamlit Documentation:
          https://docs.streamlit.io/
        - Machine Learning–I (PCS 211), Group 25 project allocation.
        """)


# =========================================================
# FOOTER
# =========================================================
st.markdown("---")

st.markdown("""
<div style="text-align:center;padding:8px 0 20px;">
    <div style="font-weight:700;color:#c4b5fd;">
        VISIONTUBE · YOUTUBE TRENDING VIDEO ANALYSIS
    </div>
    <div style="font-size:11px;color:#858ba8;margin-top:7px;">
        Machine Learning–I · PCS 211 · Group 25
    </div>
    <div style="font-size:10px;color:#666d89;margin-top:5px;">
        Educational prototype — synthetic data, not a real-world forecast
    </div>
</div>
""", unsafe_allow_html=True)

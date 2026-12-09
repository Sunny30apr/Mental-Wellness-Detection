import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from src.wellness_engine import WellnessEngine
from src.genai_advisor import generate_wellness_insights

load_dotenv()

st.set_page_config(
    page_title="Mental Wellness Detection (Reddit)",
    page_icon="🧠",
    layout="centered",
)


@st.cache_resource
def get_engine():
    return WellnessEngine()


st.title("🧠 Mental Wellness Detection from Reddit")
st.markdown(
    "Enter a **Reddit username** to fetch recent posts and estimate "
    "**Mental Wellness Level (1–4)** and **WEMWBS Score (14–70)**.\n\n"
    "⚠️ *This is a screening/research tool, not a clinical or medical diagnosis.*"
)
st.markdown("---")

engine = None
try:
    engine = get_engine()
except Exception as e:
    st.error(
        "Model could not be loaded from `models/wellness_model/`. "
        "Train it first or place your trained model folder there."
    )
    st.code(str(e))
    st.stop()

if "analysis_result" not in st.session_state:
    st.session_state["analysis_result"] = None

username = st.text_input("Enter Reddit Username (without u/)")

if st.button("🔍 Analyze Mental Wellness"):
    if not username.strip():
        st.error("Please enter a Reddit username.")
    else:
        with st.spinner("Fetching Reddit posts and running inference..."):
            res = engine.analyze_reddit_user(username.strip())

        if res.get("status") == "error":
            st.session_state["analysis_result"] = None
            st.error(res.get("message"))
        else:
            st.session_state["analysis_result"] = res
            st.session_state.pop("gemini_insights", None)

result = st.session_state.get("analysis_result")

if result is not None and result.get("status") != "error":
    st.success("Analysis Completed")
    col1, col2, col3 = st.columns(3)
    col1.metric("Wellness Level", f"{result['wellness_level']} / 4")
    col2.metric("WEMWBS Score", f"{result['wemwbs_score']} / 70")
    col3.metric("Posts Analyzed", result["posts_analyzed"])

    st.info(
        f"**Category:** {result['interpretation']} "
        f"(Avg Level: {result['avg_wellness_score']})"
    )

    post_df = pd.DataFrame(
        {
            "Post #": range(1, len(result["per_post_levels"]) + 1),
            "Wellness Level": result["per_post_levels"],
        }
    ).set_index("Post #")
    st.bar_chart(post_df)

    st.divider()
    st.subheader("✨ GenAI Behavioral & Wellness Insights")

    sample_texts = (
        result.get("posts")
        or result.get("texts")
        or result.get("sample_texts")
        or [f"Analyzed post #{i + 1} with wellness level {lvl}" for i, lvl in enumerate(result.get("per_post_levels", []))]
    )

    if st.button("Generate Gemini Insights"):
        with st.spinner("Generating structured GenAI insights..."):
            insights = generate_wellness_insights(
                sample_texts=sample_texts,
                wellness_level=int(result["wellness_level"]),
                wemwbs_score=float(result["wemwbs_score"]),
                tier_label=str(result["interpretation"]),
            )
        st.session_state["gemini_insights"] = insights

    if "gemini_insights" in st.session_state:
        st.markdown(st.session_state["gemini_insights"])
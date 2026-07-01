import streamlit as st
import tempfile
from pipeline import rank_candidates

st.set_page_config(
    page_title="Candidate Ranking Demo",
    layout="wide",
)

st.title("Redrob Candidate Ranking Demo")

uploaded = st.file_uploader(
    "Upload candidates.jsonl",
    type=["jsonl"],
)

if uploaded:

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".jsonl",
    ) as f:

        f.write(uploaded.getbuffer())
        candidate_path = f.name

    if st.button("Run Ranking"):

        with st.spinner("Ranking candidates..."):

            rank_candidates(
                candidates_path=candidate_path,
                jd_path="data/job_description.docx",
                output_path="submission.csv",
            )

        with open("submission.csv", "rb") as f:

            st.download_button(
                "Download submission.csv",
                f,
                file_name="submission.csv",
            )

        st.success("Finished!")
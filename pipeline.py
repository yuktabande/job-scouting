import json
import time
import os
import psutil
from docx import Document
from tqdm import tqdm
import pandas as pd

from sentence_transformers import CrossEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# READ JD
# ==========================================

def read_docx(path):
    doc = Document(path)
    return "\n".join(
        [p.text for p in doc.paragraphs]
    )

def rank_candidates(candidates_path, jd_path, output_path):
    jd_text = read_docx(jd_path)

    # ==========================================
    # LOAD CANDIDATES
    # ==========================================

    candidates = []

    with open(candidates_path, "r") as f:

        for line in f:
            candidates.append(
                json.loads(line)
            )


    # ==========================================
    # BUILD STRUCTURED DOCUMENTS
    # ==========================================

    candidate_ids = []

    verified_docs = []
    summary_docs = []
    skills_docs = []
    candidate_lookup = {}
    for candidate in tqdm(candidates):

        profile = candidate.get(
            "profile",
            {}
        )

        skills = candidate.get("skills", []) or []


        career_history = candidate.get(
            "career_history",
            []
        )

        education = candidate.get(
            "education",
            []
        )

        # =====================================
        # VERIFIED EXPERIENCE
        # =====================================

        verified_parts = []

        verified_parts.append(
            profile.get(
                "current_title",
                ""
            )
        )

        for job in career_history:

            verified_parts.append(
                job.get(
                    "title",
                    ""
                )
            )

            verified_parts.append(
                job.get(
                    "description",
                    ""
                )
            )

        for edu in education:

            verified_parts.append(
                edu.get(
                    "degree",
                    ""
                )
            )

            verified_parts.append(
                edu.get(
                    "field_of_study",
                    ""
                )
            )

            verified_parts.append(
                edu.get(
                    "institution",
                    ""
                )
            )

        verified_text = " ".join(
            verified_parts
        )


        # =====================================
        # SUMMARY
        # =====================================

        summary_parts = []

        summary_parts.append(
            profile.get(
                "headline",
                ""
            )
        )

        summary_parts.append(
            profile.get(
                "summary",
                ""
            )
        )

        summary_text = " ".join(
            summary_parts
        )

        # =====================================
        # SKILLS
        # =====================================

        skill_parts = []

        for skill in skills:

            skill_parts.append(
                skill.get(
                    "name",
                    ""
                )
            )

        skills_text = " ".join(
            skill_parts
        )

        candidate_ids.append(candidate["candidate_id"])
        candidate_lookup[candidate["candidate_id"]] = candidate

        verified_docs.append(
            verified_text
        )

        summary_docs.append(
            summary_text
        )

        skills_docs.append(
            skills_text
        )

    # ==========================================
    # VERIFIED SCORE
    # ==========================================

    verified_documents = (
        [jd_text]
        +
        verified_docs
    )

    verified_vectorizer = (
        TfidfVectorizer(
            stop_words="english",
            max_features=5000
        )
    )

    verified_matrix = (
        verified_vectorizer.fit_transform(
            verified_documents
        )
    )

    verified_scores = (
        cosine_similarity(
            verified_matrix[0],
            verified_matrix[1:]
        ).flatten()
    )

    # ==========================================
    # SUMMARY SCORE
    # ==========================================

    summary_documents = (
        [jd_text]
        +
        summary_docs
    )

    summary_vectorizer = (
        TfidfVectorizer(
            stop_words="english",
            max_features=5000
        )
    )

    summary_matrix = (
        summary_vectorizer.fit_transform(
            summary_documents
        )
    )

    summary_scores = (
        cosine_similarity(
            summary_matrix[0],
            summary_matrix[1:]
        ).flatten()
    )
    # ==========================================
    # SKILLS SCORE
    # ==========================================

    skills_documents = (
        [jd_text]
        +
        skills_docs
    )

    skills_vectorizer = (
        TfidfVectorizer(
            stop_words="english",
            max_features=5000
        )
    )

    skills_matrix = (
        skills_vectorizer.fit_transform(
            skills_documents
        )
    )

    skills_scores = (
        cosine_similarity(
            skills_matrix[0],
            skills_matrix[1:]
        ).flatten()
    )
    # ==========================================
    # FINAL SCORE
    # ==========================================

    final_scores = (
        0.70 * verified_scores
        +
        0.20 * summary_scores
        +
        0.10 * skills_scores
    )

    # ==========================================
    # RESULTS
    # ==========================================

    results = pd.DataFrame({
        "candidate_id":candidate_ids,
        "verified_score":verified_scores,
        "summary_score":summary_scores,
        "skills_score":skills_scores,
        "tfidf_score":final_scores
    })

    top300 = (
        results
        .sort_values(
            by="tfidf_score",
            ascending=False).head(300).copy()
    )

    model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")
    candidate_texts = []

    top300["original_idx"] = top300.index
    for idx in top300["original_idx"]:
        candidate_text = (
            verified_docs[idx] + " "
            + summary_docs[idx] + " "
            + skills_docs[idx])
        candidate_text = candidate_text[:3000]
        candidate_texts.append(
            candidate_text)

    pairs = []

    for text in candidate_texts:
        pairs.append([jd_text,text])


    cross_scores = model.predict(pairs,batch_size=32,show_progress_bar=True)

    cross_scores = pd.Series(cross_scores)

    score_range = (cross_scores.max() - cross_scores.min())
    if score_range > 0:
        cross_scores = (cross_scores - cross_scores.min()) / score_range
    else:
        cross_scores[:] = 0.5

    top300["cross_score"] = (
        cross_scores.values
    )
    top300["final_score"] = (
        0.80 * top300["tfidf_score"]
        +
        0.20 * top300["cross_score"]
    )

    top100 = (
        top300
        .sort_values(
            by="final_score",
            ascending=False
        )
        .head(100)
        .copy()
    )


    # ==========================================
    # TOP 10
    # ==========================================


    # ==========================================
    # REASON
    # ==========================================

    def generate_reason(row):

        candidate = candidate_lookup[row["candidate_id"]]

        profile = candidate.get("profile", {})
        skills = candidate.get("skills", [])
        career = candidate.get("career_history", [])
        signals = candidate.get("redrob_signals", {})

        title = profile.get("current_title", "Unknown")
        years = profile.get("years_of_experience", "N/A")
        company = profile.get("current_company", "")

        # ---------- Top Skills ----------
        skills = sorted(
            skills,
            key=lambda x: x.get("endorsements", 0),
            reverse=True
        )

        top_skills = ", ".join(
            skill["name"]
            for skill in skills[:3]
        )

        # ---------- Profile Text ----------
        text = (
            profile.get("headline", "")
            + " "
            + profile.get("summary", "")
            + " "
            + " ".join(
                job.get("description", "")
                for job in career
            )
        ).lower()

        # ---------- Theme ----------
        if any(k in text for k in [
            "retrieval",
            "ranking",
            "search",
            "recommendation",
            "bm25"
        ]):
            intro = (
                f"{title} with {years} years building production search and ranking systems."
            )

        elif any(k in text for k in [
            "llm",
            "rag",
            "embedding",
            "transformer"
        ]):
            intro = (
                f"{title} with {years} years focused on NLP and LLM engineering."
            )

        elif any(k in text for k in [
            "computer vision",
            "opencv",
            "cnn",
            "image"
        ]):
            intro = (
                f"{title} with {years} years primarily in computer vision and applied ML."
            )

        else:
            intro = (
                f"{title} with {years} years of production ML experience."
            )

        # ---------- Evidence ----------
        evidence = ""

        if top_skills:
            evidence = f"Core skills include {top_skills}."

        # ---------- Availability ----------
        info = []

        if signals.get("open_to_work_flag"):
            info.append("Open to work")

        if signals.get("willing_to_relocate"):
            info.append("Willing to relocate")

        notice = signals.get("notice_period_days")
        if notice:
            info.append(f"{notice}-day notice")

        response = signals.get("recruiter_response_rate")
        if response is not None:
            info.append(f"{response:.2f} recruiter response rate")

        info = ". ".join(info)

        # ---------- Caveat ----------
        caveat = ""

        if (
            "computer vision" in text
            and "retrieval" not in text
            and "ranking" not in text
        ):
            caveat = (
                "Primary experience is in computer vision."
            )

        elif (
            signals.get("willing_to_relocate") is False
        ):
            caveat = (
                "Relocation preference may require discussion."
            )

        elif notice and notice > 30:
            caveat = (
                "Longer notice period than preferred."
            )

        reason = intro

        if company:
            reason += f" Currently at {company}."

        if evidence:
            reason += " " + evidence

        if info:
            reason += " " + info + "."

        if caveat:
            reason += " " + caveat

        return reason

    # ==========================================
    # GENERATE REASONING
    # ==========================================

    top100["reason"] = top100.apply(
        generate_reason,
        axis=1
    )

    top100["rank"] = range(
        1,
        len(top100) + 1
    )

    # ==========================================
    # OUTPUT CSV
    # ==========================================
    submission = top100[
        [
            "candidate_id",
            "rank",
            "final_score",
            "reason"
        ]
    ].copy()

    submission.columns = [
        "candidate_id",
        "rank",
        "score",
        "reasoning"
    ]

    submission.to_csv(
        output_path,
        index=False
    )

    print(
        "\nSubmission saved: " + output_path
    )

if __name__ == "__main__":
    rank_candidates(
        "data/candidates.jsonl",
        "data/job_description.docx",
        "output.csv",
    )
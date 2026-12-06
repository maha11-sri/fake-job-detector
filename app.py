import html
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).parent / "src"))
from predict import predict_batch, predict_job

st.set_page_config(page_title="Fake Job Posting Detector", page_icon="🕵️", layout="wide")

# Sidebar: Sensitivity Threshold Control
with st.sidebar:
    st.header("⚙️ Detection Settings")
    threshold_pct = st.slider(
        "Scam Alert Threshold (%)",
        min_value=20,
        max_value=80,
        value=50,
        step=5,
        help="Lower = catches more scams (stricter). Higher = fewer false alarms.",
    )
    threshold = threshold_pct / 100.0
    st.caption(f"Listings scoring **≥ {threshold_pct}%** will be flagged as High Scam Risk.")

    st.divider()
    st.markdown("**Model Info**")
    st.caption("• TF-IDF (1–2 n-grams) + Structured Signals")
    st.caption("• Class-Balanced Logistic Regression")
    st.caption("• Hybrid Regex Scam Link Detector")
    st.caption("• Explainable Inline Token Highlighter")
    st.caption("• Validation PR-AUC: **0.8654**")

    st.divider()
    st.caption("Risk scores assist human review and do not replace independent verification.")

st.title("🕵️ Fake Job Posting Detector")
st.write("Screen job listings, WhatsApp/Telegram forwards, or bulk CSV files for recruitment fraud.")

tab_quick, tab_detailed, tab_batch = st.tabs(
    ["⚡ Quick Paste Scan", "📋 Detailed Job Form", "📂 Batch CSV Upload"]
)


def highlight_red_flags(raw_text: str, keywords: list[str]) -> str:
    """Highlight suspicious phrases and top ML keywords inline using safe HTML badges."""
    escaped = html.escape(raw_text)

    scam_patterns = [
        r"(t\.me/\S+|wa\.me/\S+|@\w+)",
        r"(registration fee|security deposit|pay first|equipment check|bank details|wire transfer)",
        r"(\$\d{3,4}\s*/\s*(?:day|week)|(?:rs\.?|₹|\$)\s*\d{3,5}\s*(?:daily|weekly))",
        r"(no interview|immediate start|no experience needed|100% guaranteed)",
    ]
    for pattern in scam_patterns:
        escaped = re.sub(
            pattern,
            r'<mark style="background-color:#ff4b4b33;color:#ff2b2b;padding:2px 5px;border-radius:4px;font-weight:600;">\1</mark>',
            escaped,
            flags=re.IGNORECASE,
        )

    for kw in keywords:
        if len(kw) >= 3:
            escaped = re.sub(
                rf"\b({re.escape(html.escape(kw))})\b",
                r'<mark style="background-color:#ffa50033;color:#d97706;padding:1px 4px;border-radius:4px;font-weight:600;">\1</mark>',
                escaped,
                flags=re.IGNORECASE,
            )

    return escaped.replace("\n", "<br>")


def render_result(result: dict, threshold_val: float, analyzed_text: str = ""):
    prob = result["scam_probability"]
    st.divider()

    st.write(f"**Scam Risk Meter: {prob}%** *(Alert Threshold: {int(threshold_val * 100)}%)*")
    st.progress(min(100, int(prob)))

    if result["is_fake"]:
        st.error(f"🚨 High Scam Risk ({prob}% probability)")
    elif prob >= (threshold_val * 100) - 15:
        st.warning(f"⚠️ Moderate Risk — Verify Carefully ({prob}% scam probability)")
    else:
        st.success(f"✅ Looks Legitimate ({prob}% scam probability)")

    if result["heuristic_flags"]:
        st.write("**🚩 Critical Rule-Based Red Flags:**")
        for flag in result["heuristic_flags"]:
            st.markdown(f"- {flag}")

    if prob >= 35 and result["keyword_flags"]:
        st.write("**🔍 Top Suspicious Keywords Detected:**")
        st.write(", ".join([f"`{word}`" for word in result["keyword_flags"]]))

        if analyzed_text.strip():
            with st.expander("🖍️ View Highlighted Red Flags in Job Text", expanded=True):
                highlighted_html = highlight_red_flags(analyzed_text, result["keyword_flags"])
                st.markdown(
                    f'<div style="padding:12px;border:1px solid #e5e7eb;border-radius:8px;line-height:1.6;">{highlighted_html}</div>',
                    unsafe_allow_html=True,
                )
    elif not result["heuristic_flags"]:
        st.info("No strong scam indicators detected in the listing.")


# TAB 1: Single-Box Quick Paste (WhatsApp / Telegram / LinkedIn)
with tab_quick:
    st.write("Paste an entire raw job message or forward into a single box:")
    if st.button("Load Sample WhatsApp Scam Forward"):
        st.session_state["raw_msg"] = (
            "URGENT HIRING!! Work from home part-time job. Earn Rs. 5000 daily using only your mobile! "
            "No experience needed, no interview! Contact HR Manager immediately on Telegram @hr_fastpay88 "
            "or WhatsApp wa.me/919000000000 to pay refundable registration fee."
        )

    raw_text = st.text_area(
        "Raw Job Message / Post",
        value=st.session_state.get("raw_msg", ""),
        height=170,
        placeholder="Paste the full message or job post here...",
    )
    has_company_info = st.checkbox("Includes verifiable company website/profile", value=False)

    if st.button("Scan Raw Message", type="primary"):
        if not raw_text.strip():
            st.warning("Please paste a job message first.")
        else:
            lines = [line.strip() for line in raw_text.strip().splitlines() if line.strip()]
            inferred_title = lines[0][:100] if lines else ""
            job_input = {
                "title": inferred_title,
                "company_profile": "Provided" if has_company_info else None,
                "description": raw_text,
                "requirements": "",
                "benefits": "",
                "salary_range": raw_text if any(sym in raw_text for sym in ["$", "₹", "Rs"]) else None,
                "has_company_logo": int(has_company_info),
                "telecommuting": int("work from home" in raw_text.lower() or "remote" in raw_text.lower()),
            }
            render_result(predict_job(job_input, threshold=threshold), threshold, analyzed_text=raw_text)


# TAB 2: Structured Detailed Form
with tab_detailed:
    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        if st.button("🚨 Load Sample Scam Job", use_container_width=True):
            st.session_state["title"] = "Data Entry Clerk - Work From Home ($4,500/week)"
            st.session_state["company_profile"] = ""
            st.session_state["description"] = (
                "Immediate start! No experience required. Earn $4500 weekly working 2 hours a day "
                "from home. Must send bank details for equipment check."
            )
            st.session_state["requirements"] = "Must have smartphone and bank account. No interview needed."
            st.session_state["benefits"] = "Daily wire transfer payouts"
            st.session_state["has_logo"] = False
            st.session_state["remote"] = True

    with btn_col2:
        if st.button("✅ Load Sample Real Job", use_container_width=True):
            st.session_state["title"] = "Junior Data Analyst"
            st.session_state["company_profile"] = (
                "Acme Analytics is an established SaaS company building inventory forecasting tools "
                "for retail enterprises since 2016."
            )
            st.session_state["description"] = (
                "Join our analytics team to write SQL queries, build Python data pipelines, "
                "and create weekly KPI dashboards for product teams."
            )
            st.session_state["requirements"] = (
                "Degree in CS, Statistics, or related field. Proficiency in Python, SQL, and Excel."
            )
            st.session_state["benefits"] = "Health insurance, PF, paid time off, and annual learning budget."
            st.session_state["has_logo"] = True
            st.session_state["remote"] = False

    with st.form("job_form"):
        title = st.text_input("Job Title", value=st.session_state.get("title", ""))
        company_profile = st.text_area(
            "Company Profile (leave blank if missing)",
            value=st.session_state.get("company_profile", ""),
            height=80,
        )
        description = st.text_area(
            "Job Description",
            value=st.session_state.get("description", ""),
            height=130,
        )
        requirements = st.text_area(
            "Requirements",
            value=st.session_state.get("requirements", ""),
            height=90,
        )
        benefits = st.text_input("Benefits / Salary Notes", value=st.session_state.get("benefits", ""))

        col1, col2 = st.columns(2)
        with col1:
            has_logo = st.checkbox("Listing has a company logo", value=st.session_state.get("has_logo", True))
        with col2:
            remote = st.checkbox("Remote / Telecommuting job", value=st.session_state.get("remote", False))

        submitted = st.form_submit_button("Analyze Detailed Listing", type="primary")

    if submitted:
        if not title.strip() and not description.strip():
            st.warning("Please enter at least a job title or description.")
        else:
            job_input = {
                "title": title,
                "company_profile": company_profile if company_profile.strip() else None,
                "description": description,
                "requirements": requirements,
                "benefits": benefits,
                "salary_range": benefits if "$" in benefits or "₹" in benefits else None,
                "has_company_logo": int(has_logo),
                "telecommuting": int(remote),
            }
            combined_display = f"{title}\n\n{description}\n\n{requirements}\n\n{benefits}".strip()
            render_result(predict_job(job_input, threshold=threshold), threshold, analyzed_text=combined_display)


# TAB 3: Batch CSV Upload & Analytics
with tab_batch:
    st.write("Upload a CSV or ZIP file containing job postings (must include at least a `title` or `description` column).")
    uploaded_file = st.file_uploader("Choose a CSV or ZIP file", type=["csv", "zip"])

    if uploaded_file is not None:
        comp = "zip" if uploaded_file.name.lower().endswith(".zip") else None
        raw_df = pd.read_csv(uploaded_file, compression=comp)
        st.write(f"Loaded **{len(raw_df)}** job listings.")

        if st.button("Run Batch Scam Scan", type="primary"):
            scored_df = predict_batch(raw_df, threshold=threshold).sort_values(
                by="scam_probability_%", ascending=False
            )
            st.session_state["scored_batch_df"] = scored_df

    scored_df = st.session_state.get("scored_batch_df")
    if scored_df is not None:
        flagged_count = int((scored_df["prediction"] == "High Scam Risk").sum())

        m1, m2, m3 = st.columns(3)
        m1.metric("Total Scanned", len(scored_df))
        m2.metric("High Scam Risk", flagged_count)
        m3.metric("Legitimate", len(scored_df) - flagged_count)

        st.subheader("📊 Scam Risk Score Distribution")
        bins = pd.cut(
            scored_df["scam_probability_%"],
            bins=[0, 20, 40, 60, 80, 100],
            labels=["0–20% (Safe)", "20–40% (Low)", "40–60% (Moderate)", "60–80% (High)", "80–100% (Critical)"],
            include_lowest=True,
        )
        dist_df = bins.value_counts().sort_index().rename_axis("Risk Tier").reset_index(name="Listings")
        st.bar_chart(dist_df.set_index("Risk Tier"), y="Listings")

        filter_choice = st.radio(
            "Filter results",
            ["All Listings", "High Scam Risk Only", "Legitimate Only"],
            horizontal=True,
        )
        if filter_choice == "High Scam Risk Only":
            filtered_df = scored_df[scored_df["prediction"] == "High Scam Risk"]
        elif filter_choice == "Legitimate Only":
            filtered_df = scored_df[scored_df["prediction"] == "Legitimate"]
        else:
            filtered_df = scored_df

        display_cols = [c for c in ["title", "prediction", "scam_probability_%"] if c in filtered_df.columns]
        st.dataframe(filtered_df[display_cols], use_container_width=True)

        csv_bytes = scored_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Full Scored Report (CSV)",
            data=csv_bytes,
            file_name="scam_scan_results.csv",
            mime="text/csv",
        )

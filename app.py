import pandas as pd
import streamlit as st

from churn import demo_data, evaluate, explain, fetch_ibm, prepare, read_csv, train

st.set_page_config(page_title="Customer Churn", page_icon="📊", layout="wide")
st.title("Customer Churn")
st.caption("Evaluate a retention model and prioritize accounts for outreach.")


@st.cache_data
def load_ibm():
    return fetch_ibm()


@st.cache_data
def fit(frame):
    return train(frame)


with st.sidebar:
    source = st.radio("Training dataset", ["Offline demo", "IBM Telco", "Upload labeled CSV"])
    threshold = st.slider("Outreach threshold", .05, .95, .40, .05)
    training_file = st.file_uploader("Labeled CSV", type="csv") if source == "Upload labeled CSV" else None

try:
    if source == "Offline demo":
        data = demo_data()
        st.info("Synthetic demo data. These metrics describe a simulation.")
    elif source == "IBM Telco":
        data = load_ibm()
        st.caption("Source: IBM Telco Customer Churn sample.")
    elif training_file is None:
        st.info("Upload a labeled CSV with the columns listed in the README.")
        st.stop()
    else:
        data = read_csv(training_file.getvalue())
    model, labels, probabilities = fit(data)
except (OSError, ValueError) as exc:
    st.error(f"Could not load or train on this dataset. {exc}")
    st.stop()

review, queue = st.tabs(["Model performance", "Outreach queue"])
with review:
    st.subheader("Held-out evaluation")
    st.caption(f"{len(labels):,} held-out customers · positive class is Churn = Yes")
    metrics, matrix = evaluate(labels, probabilities, threshold)
    for column, (name, value) in zip(st.columns(4), metrics.items()):
        column.metric(name, f"{value:.1%}")
    st.dataframe(pd.DataFrame(matrix, index=["Actual stayed", "Actual churned"],
                              columns=["Predicted stayed", "Predicted churned"]), width="stretch")
    st.caption("Precision tracks how often flagged customers churned. Recall tracks how many churners were flagged.")

with queue:
    scoring_file = st.file_uploader("Customer CSV for scoring", type="csv")
    if scoring_file is None:
        scoring = demo_data().iloc[:20] if source != "Offline demo" else data.iloc[:20]
        st.caption("The sample queue uses synthetic customer profiles. Upload a CSV to score a new batch.")
    else:
        try:
            scoring = read_csv(scoring_file.getvalue())
        except ValueError as exc:
            st.error(str(exc))
            st.stop()
    try:
        x, ids = prepare(scoring)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    if x.empty:
        st.info("Add at least one customer row.")
        st.stop()
    scores = model.predict_proba(x)[:, 1]
    ranked = pd.DataFrame({"Customer": ids, "Risk": scores, "Flagged": scores >= threshold})
    ranked = ranked.sort_values("Risk", ascending=False, kind="stable")
    st.metric("Flagged for outreach", f"{ranked['Flagged'].sum()} / {len(ranked)}")
    st.dataframe(ranked, hide_index=True, width="stretch",
                 column_config={"Risk": st.column_config.NumberColumn(format="percent")})
    st.download_button("Download ranked queue", ranked.to_csv(index=False), "outreach-queue.csv", "text/csv")
    customer = st.selectbox("Explain a customer score", ranked["Customer"])
    st.bar_chart(explain(model, x.loc[ids.eq(customer)]), horizontal=True)
    st.caption("Positive contributions increase the model's estimated risk. Contributions are associations.")

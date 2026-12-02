"""
Fraud Detection - Streamlit UI
Run locally:  streamlit run app/streamlit_app.py
Backend:      uses the FastAPI service at API_URL if it answers, otherwise loads models/best_model.joblib
              directly (standalone mode, e.g. Streamlit Community Cloud).
In Docker:    API_URL is set by docker-compose.yml
"""
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
# address the BROWSER can reach (inside Docker, API_URL is an internal name like http://api:8000)
PUBLIC_API_URL = os.getenv("PUBLIC_API_URL", "http://localhost:8000").rstrip("/")

TYPES = ["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"]
NUM_FIELDS = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
REQUIRED_COLS = ["type"] + NUM_FIELDS

RED, AMBER, GREEN, INDIGO = "#E5484D", "#F5A524", "#30A46C", "#4F46E5"

EXAMPLES = {
    "Transfer emptying the account": {
        "type": "TRANSFER", "amount": 181.0, "oldbalanceOrg": 181.0,
        "newbalanceOrig": 0.0, "oldbalanceDest": 0.0, "newbalanceDest": 0.0},
    "Cash-out of the full balance": {
        "type": "CASH_OUT", "amount": 181.0, "oldbalanceOrg": 181.0,
        "newbalanceOrig": 0.0, "oldbalanceDest": 21182.0, "newbalanceDest": 0.0},
    "Ordinary payment": {
        "type": "PAYMENT", "amount": 9839.64, "oldbalanceOrg": 170136.0,
        "newbalanceOrig": 160296.36, "oldbalanceDest": 0.0, "newbalanceDest": 0.0},
}

st.set_page_config(page_title="Fraud Detection", page_icon="🛡️", layout="wide")

st.markdown(f"""
<style>
#MainMenu, footer, .stDeployButton, [data-testid="stAppDeployButton"] {{visibility: hidden;}}
.block-container {{padding-top: 1.4rem; max-width: 1250px;}}
.hero {{background: linear-gradient(120deg, #4F46E5 0%, #7C3AED 55%, #2563EB 100%);
        padding: 26px 34px; border-radius: 18px; color: white; margin-bottom: 18px;
        box-shadow: 0 10px 30px rgba(79,70,229,.25);}}
.hero h1 {{margin: 0; font-size: 2rem; color: white; padding: 0;}}
.hero p {{margin: 6px 0 0 0; opacity: .92; font-size: 1.02rem;}}
[data-testid="stMetric"] {{background: #fff; border: 1px solid #E6E8F0; padding: 14px 18px;
        border-radius: 14px; box-shadow: 0 2px 10px rgba(20,20,60,.05);}}
.verdict {{border-radius: 16px; padding: 18px 22px; color: #fff; margin: 4px 0 12px 0;}}
.verdict .big {{font-size: 1.55rem; font-weight: 700; margin: 0;}}
.verdict .sub {{opacity: .95; margin-top: 4px; font-size: .95rem;}}
.chip {{display: inline-block; padding: 5px 12px; border-radius: 999px; font-size: .85rem;
        margin: 3px 6px 3px 0; border: 1px solid transparent;}}
.chip.warn {{background: #FFF4E0; color: #8A5A00; border-color: #FFD9A0;}}
.chip.ok {{background: #E7F6EE; color: #1B6B45; border-color: #BFE6D1;}}
.chip.info {{background: #EEF0FF; color: #3730A3; border-color: #D5D9FF;}}
.placeholder {{border: 2px dashed #C9CDE0; border-radius: 16px; padding: 60px 20px;
        text-align: center; color: #7A8099; background: #fff;}}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers
ROOT = Path(__file__).resolve().parent.parent


@st.cache_resource(show_spinner=False)
def load_local_model():
    """Standalone mode (e.g. Streamlit Community Cloud): load the saved pipeline directly."""
    try:
        import joblib
        sys.path.insert(0, str(ROOT))
        from src.features import add_features
        pipe = joblib.load(ROOT / "models" / "best_model.joblib")
        meta = json.loads((ROOT / "models" / "threshold.json").read_text(encoding="utf-8"))
        return {"pipe": pipe, "add_features": add_features,
                "threshold": float(meta["threshold"]), "model": meta.get("model", "unknown")}
    except Exception:
        return None


def score_local(records: list) -> list:
    m = load_local_model()
    df = pd.DataFrame(records)
    if df.empty or any(c not in df.columns for c in REQUIRED_COLS):
        raise ValueError("Missing required columns.")
    df = df[REQUIRED_COLS].copy()
    for c in NUM_FIELDS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if df[NUM_FIELDS].isna().any().any() or (df[NUM_FIELDS] < 0).any().any():
        raise ValueError("Numeric columns must contain non-negative numbers.")
    if not df["type"].isin(TYPES).all():
        raise ValueError(f"'type' must be one of {TYPES}.")
    probs = m["pipe"].predict_proba(m["add_features"](df))[:, 1]
    return [{"fraud_probability": round(float(p), 6), "is_fraud": bool(p >= m["threshold"]),
             "threshold": m["threshold"], "model": m["model"]} for p in probs]


@st.cache_data(ttl=10, show_spinner=False)
def get_backend():
    """('api', health) if the API answers, else ('local', health) if the model files are available."""
    try:
        return "api", requests.get(f"{API_URL}/health", timeout=3).json()
    except Exception:
        pass
    m = load_local_model()
    if m:
        return "local", {"status": "ok", "model": m["model"], "threshold": m["threshold"]}
    return None, None


def call_api(path: str, payload: dict):
    backend, _ = get_backend()
    if backend == "local":
        out = score_local([payload] if path == "/predict" else payload["transactions"])
        return out[0] if path == "/predict" else out
    r = requests.post(f"{API_URL}{path}", json=payload, timeout=60)
    r.raise_for_status()
    return r.json()


def show_error(e: Exception):
    if isinstance(e, ValueError):
        st.error(str(e))
    elif isinstance(e, requests.ConnectionError):
        st.error(f"Cannot reach the API at {API_URL}. Is it running?")
    elif isinstance(e, requests.HTTPError) and e.response is not None:
        st.error(f"API error {e.response.status_code}: {e.response.text}")
    else:
        st.error(f"Unexpected error: {e}")


def load_example(name: str):
    for k, v in EXAMPLES[name].items():
        st.session_state[k] = v


def current_payload() -> dict:
    return {"type": st.session_state["type"],
            **{f: float(st.session_state[f]) for f in NUM_FIELDS}}


def signals(p: dict):
    """Quick rule-of-thumb observations about the inputs (NOT the model's explanation)."""
    out = []
    risky_type = p["type"] in ("TRANSFER", "CASH_OUT")
    out.append(("Fraud only appears in TRANSFER / CASH_OUT" if risky_type
                else "This type has no fraud in the training data", "info" if risky_type else "ok"))
    if p["oldbalanceOrg"] > 0 and p["newbalanceOrig"] == 0:
        out.append(("Sender account emptied", "warn"))
    if abs((p["oldbalanceOrg"] - p["newbalanceOrig"]) - p["amount"]) > 0.01:
        out.append(("Sender balance change differs from the amount", "warn"))
    if abs((p["newbalanceDest"] - p["oldbalanceDest"]) - p["amount"]) > 0.01:
        out.append(("Receiver balance change differs from the amount", "warn"))
    if p["oldbalanceDest"] == 0 and p["newbalanceDest"] == 0 and risky_type:
        out.append(("Receiver balance is zero before and after", "warn"))
    return out


def verdict(res: dict):
    score, thr = res["fraud_probability"], res["threshold"]
    if res["is_fraud"]:
        return "FRAUD ALERT", RED, "🚨", "The score reached the decision threshold."
    if score >= 0.5:
        return "NEEDS REVIEW", AMBER, "⚠️", "High score, but below the alert threshold - consider a manual check."
    return "LOOKS LEGITIMATE", GREEN, "✅", "The score is far below the alert threshold."


def gauge(score: float, thr: float, color: str):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score * 100,
        number={"suffix": "%", "valueformat": ".2f", "font": {"size": 44}},
        title={"text": "Fraud score"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": color, "thickness": 0.28},
               "steps": [{"range": [0, 50], "color": "#E7F6EE"},
                         {"range": [50, thr * 100], "color": "#FFF1D6"},
                         {"range": [thr * 100, 100], "color": "#FDE3E4"}],
               "threshold": {"line": {"color": "#1F2430", "width": 4},
                             "thickness": 0.85, "value": thr * 100}}))
    fig.update_layout(height=290, margin=dict(l=20, r=20, t=50, b=10),
                      paper_bgcolor="rgba(0,0,0,0)")
    return fig


# ------------------------------------------------------------------ state
if "type" not in st.session_state:
    load_example(list(EXAMPLES)[0])
st.session_state.setdefault("history", [])

backend, health = get_backend()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("## 🛡️ Fraud Detection")
    if health:
        st.success("API online" if backend == "api" else "Model loaded (standalone mode)")
        st.metric("Model", health.get("model", "-"))
        st.metric("Decision threshold", f"{health.get('threshold', 0):.2%}")
    else:
        st.error("API offline")
        st.caption(f"Expected at {API_URL}")
    st.divider()
    st.markdown("**Quick examples**")
    for name in EXAMPLES:
        st.button(name, on_click=load_example, args=(name,), key=f"ex_{name}")
    st.divider()
    if backend == "api":
        st.markdown(f"[📘 API documentation]({PUBLIC_API_URL}/docs)")

# ------------------------------------------------------------------ hero
st.markdown("""
<div class="hero">
  <h1>🛡️ Fraud Detection</h1>
  <p>Machine-learning scoring of mobile-money transactions - single checks and batch analysis.</p>
</div>
""", unsafe_allow_html=True)

tab_single, tab_batch, tab_about = st.tabs(["🔍 Check a transaction", "📂 Batch analysis", "ℹ️ About"])

# ------------------------------------------------------------------ single transaction
with tab_single:
    left, right = st.columns([1, 1], gap="large")

    with left:
        st.subheader("Transaction")
        st.selectbox("Type", TYPES, key="type")
        st.number_input("Amount", min_value=0.0, step=100.0, format="%.2f", key="amount")

        a, b = st.columns(2)
        with a.container(border=True):
            st.markdown("**Sender**")
            st.number_input("Balance before", min_value=0.0, step=100.0, format="%.2f", key="oldbalanceOrg")
            st.number_input("Balance after", min_value=0.0, step=100.0, format="%.2f", key="newbalanceOrig")
        with b.container(border=True):
            st.markdown("**Receiver**")
            st.number_input("Balance before ", min_value=0.0, step=100.0, format="%.2f", key="oldbalanceDest")
            st.number_input("Balance after ", min_value=0.0, step=100.0, format="%.2f", key="newbalanceDest")

        st.markdown("**Signals in these inputs** *(simple checks, not the model's reasoning)*")
        st.markdown("".join(f'<span class="chip {k}">{t}</span>' for t, k in signals(current_payload())),
                    unsafe_allow_html=True)

        analyze = st.button("Analyze transaction", type="primary", disabled=health is None)

    if analyze:
        payload = current_payload()
        try:
            res = call_api("/predict", payload)
        except Exception as e:
            show_error(e)
        else:
            st.session_state["last"] = {"res": res, "payload": payload}
            st.session_state["history"].insert(0, {
                "Time": datetime.now().strftime("%H:%M:%S"), "Type": payload["type"],
                "Amount": payload["amount"], "Score": res["fraud_probability"],
                "Result": "FRAUD" if res["is_fraud"] else "OK"})
            st.session_state["history"] = st.session_state["history"][:15]

    with right:
        st.subheader("Result")
        last = st.session_state.get("last")
        if not last:
            st.markdown('<div class="placeholder">Fill in a transaction and press <b>Analyze</b><br>'
                        'or load an example from the sidebar.</div>', unsafe_allow_html=True)
        else:
            res = last["res"]
            title, color, icon, sub = verdict(res)
            st.markdown(f'<div class="verdict" style="background:{color}"><p class="big">{icon} {title}</p>'
                        f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)
            st.plotly_chart(gauge(res["fraud_probability"], res["threshold"], color))
            m1, m2 = st.columns(2)
            m1.metric("Fraud score", f"{res['fraud_probability']:.2%}")
            m2.metric("Alert threshold", f"{res['threshold']:.2%}")
            st.caption(f"Model: {res['model']}. The score is not a calibrated probability: "
                       "a transaction is flagged when it reaches the alert threshold (black marker).")
            if last["payload"] != current_payload():
                st.info("The inputs changed since this result - press Analyze to refresh.")

    if st.session_state["history"]:
        st.divider()
        h1, h2 = st.columns([6, 1])
        h1.subheader("Recent checks")
        if h2.button("Clear"):
            st.session_state["history"] = []
            st.session_state.pop("last", None)
            st.rerun()
        st.dataframe(pd.DataFrame(st.session_state["history"]), hide_index=True,
                     column_config={"Score": st.column_config.ProgressColumn(
                         "Score", min_value=0.0, max_value=1.0, format="%.4f"),
                         "Amount": st.column_config.NumberColumn(format="%.2f")})

# ------------------------------------------------------------------ batch
with tab_batch:
    st.subheader("Score many transactions at once")
    t1, t2 = st.columns([3, 1])
    t1.write(f"Upload a CSV with the columns `{', '.join(REQUIRED_COLS)}` (extra columns are ignored).")
    template = pd.DataFrame([{"type": v["type"], **{f: v[f] for f in NUM_FIELDS}} for v in EXAMPLES.values()])
    t2.download_button("Download CSV template", template.to_csv(index=False).encode(),
                       "template.csv", "text/csv")

    file = st.file_uploader("CSV file", type="csv", label_visibility="collapsed")
    if file is not None:
        data = pd.read_csv(file)
        missing = [c for c in REQUIRED_COLS if c not in data.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            data = data[REQUIRED_COLS]
            st.caption(f"{len(data):,} rows loaded - preview:")
            st.dataframe(data.head(5), hide_index=True)
            if st.button("Run analysis", type="primary", disabled=health is None):
                preds, bar = [], st.progress(0.0, text="Scoring...")
                try:
                    for i in range(0, len(data), 1000):
                        chunk = data.iloc[i:i + 1000].to_dict(orient="records")
                        preds += call_api("/predict/batch", {"transactions": chunk})
                        bar.progress(min((i + 1000) / len(data), 1.0), text="Scoring...")
                except Exception as e:
                    show_error(e)
                else:
                    out = data.copy()
                    out["fraud_score"] = [p["fraud_probability"] for p in preds]
                    out["is_fraud"] = [p["is_fraud"] for p in preds]
                    st.session_state["batch"] = {"out": out, "thr": preds[0]["threshold"]}
                bar.empty()

    batch = st.session_state.get("batch")
    if batch:
        out, thr = batch["out"], batch["thr"]
        st.divider()
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Transactions", f"{len(out):,}")
        k2.metric("Flagged as fraud", f"{int(out['is_fraud'].sum()):,}")
        k3.metric("Flag rate", f"{out['is_fraud'].mean():.2%}")
        k4.metric("Highest score", f"{out['fraud_score'].max():.2%}")

        c1, c2 = st.columns(2)
        fig = px.histogram(out, x="fraud_score", nbins=40, log_y=True,
                           title="Score distribution (log scale)",
                           color_discrete_sequence=[INDIGO])
        fig.add_vline(x=thr, line_dash="dash", line_color=RED, annotation_text="threshold")
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=50, b=10), xaxis_title="Fraud score")
        c1.plotly_chart(fig)

        by_type = out.groupby("type")["is_fraud"].agg(flagged="sum", total="count").reset_index()
        fig2 = px.bar(by_type, x="type", y="flagged", text="flagged",
                      title="Flagged transactions by type", color_discrete_sequence=[RED])
        fig2.update_layout(height=340, margin=dict(l=10, r=10, t=50, b=10), xaxis_title="")
        c2.plotly_chart(fig2)

        st.markdown("**Highest-risk transactions**")
        st.dataframe(out.sort_values("fraud_score", ascending=False).head(200), hide_index=True,
                     column_config={"fraud_score": st.column_config.ProgressColumn(
                         "fraud_score", min_value=0.0, max_value=1.0, format="%.4f")})
        st.download_button("Download full results (CSV)", out.to_csv(index=False).encode(),
                           "predictions.csv", "text/csv")

# ------------------------------------------------------------------ about
with tab_about:
    st.subheader("How it works")
    st.markdown(f"""
1. The form sends the transaction to a **FastAPI** service (`{PUBLIC_API_URL}/docs`) - or, when no API is reachable
   (e.g. the hosted demo), the app loads the same saved model directly.
2. The engineered balance features are added and the saved **scikit-learn pipeline** (preprocessing + XGBoost) runs.
3. It returns a **fraud score** and compares it with a **decision threshold** tuned on a validation set.

**Reading the result**
- 🚨 *Fraud alert* - the score reached the threshold.
- ⚠️ *Needs review* - a high score that stays below the threshold.
- ✅ *Looks legitimate* - a low score.

**Limitations**
- The training data is **synthetic** (simulated mobile-money transactions), so real-world performance is likely lower.
- The balance-after fields are only known once a transaction completes.
- The score is not a calibrated probability: the model was trained with heavy class weighting, which pushes scores towards 1.
- The "signals" shown next to the form are simple checks on your inputs, not an explanation of the model.
""")

import joblib
import streamlit as st

# IMPORTANT: model is function ko pickle mein reference karta hai,
# isliye text_utils.py isi folder mein hona zaroori hai.
from text_utils import clean_text  # noqa: F401

MODEL_PATH = "fake_news_model.joblib"
MIN_WORDS = 30

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()

st.title("📰 Fake News Detector")
st.write(
    "Koi English news article ya uska text paste karein. "
    "Model batayega ki wo **Real** lag raha hai ya **Fake**."
)

EXAMPLES = {
    "Example: Real-style": (
        "The Federal Reserve announced on Wednesday that it would hold interest rates "
        "steady, citing stable inflation data and a resilient labor market. Officials "
        "said they would continue to monitor economic indicators before making any "
        "changes to monetary policy in the coming months."
    ),
    "Example: Fake-style": (
        "SHOCKING: Scientists confirm drinking hot water every morning cures all diseases "
        "and big pharma is hiding the truth from you. Doctors hate this one simple trick "
        "that the mainstream media will never tell you about. Share before it gets deleted!"
    ),
}

if "text" not in st.session_state:
    st.session_state.text = ""

cols = st.columns(len(EXAMPLES))
for col, (name, sample) in zip(cols, EXAMPLES.items()):
    if col.button(name, use_container_width=True):
        st.session_state.text = sample

text = st.text_area(
    "News text (title + article)",
    key="text",
    height=250,
    placeholder="Yahan news article paste karein...",
)

if st.button("Check karein", type="primary"):
    n_words = len(text.split())
    if n_words == 0:
        st.warning("Pehle kuch text paste karein.")
    elif n_words < MIN_WORDS:
        st.warning(
            f"Text bahut chhota hai ({n_words} words). Behtar result ke liye "
            f"kam se kam {MIN_WORDS} words ka article daalein."
        )
    else:
        proba = model.predict_proba([text])[0]   # [P(real), P(fake)]
        p_fake = float(proba[1])
        p_real = float(proba[0])

        if p_fake >= 0.5:
            st.error(f"🚩 Prediction: FAKE  (confidence {p_fake:.1%})")
        else:
            st.success(f"✅ Prediction: REAL  (confidence {p_real:.1%})")

        st.progress(p_fake, text=f"Fake probability: {p_fake:.1%}")

        if 0.35 <= p_fake <= 0.65:
            st.info("Model is article ke baare mein pakka nahi hai. Is result par bharosa na karein.")

st.divider()
st.caption(
    "⚠️ Ye model WELFake dataset par train hua hai (TF-IDF + Logistic Regression) aur "
    "text ke style/shabdon ke aadhaar par predict karta hai. Ye facts verify nahi karta. "
    "Kisi bhi khabar ko share karne se pehle bharosemand sources se confirm zaroor karein."
)

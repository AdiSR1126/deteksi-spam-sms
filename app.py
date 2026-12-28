import joblib
import streamlit as st

@st.cache_resource
def muat():
    return joblib.load("model_nb.joblib")

model = muat()
st.title("Deteksi SMS Spam")
st.caption("Multinomial Naive Bayes | Adi Saepul Ramadan (301240056). Gunakan pesan berbahasa Inggris.")
pesan = st.text_area("Isi SMS")

if st.button("Prediksi"):
    if not pesan.strip():
        st.warning("Isi pesan terlebih dahulu.")
    else:
        ham, spam = model.predict_proba([pesan])[0]
        if spam > ham:
            st.error("SPAM")
        else:
            st.success("HAM (bukan spam)")
        st.write(f"Peluang ham: {ham:.2%}")
        st.write(f"Peluang spam: {spam:.2%}")

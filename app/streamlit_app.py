import sys
sys.path.append(".")
import streamlit as st
from src.rag_chain import answer
from src.safety import is_emergency, DISCLAIMER

st.title("AI Healthcare Assistant")
st.warning(DISCLAIMER)

q = st.text_input("Ask a health question:")

if q:
    if is_emergency(q):
        st.error("This may be an emergency. Please call your local emergency number immediately.")
    else:
        st.write(answer(q))
import numpy as np, pandas as pd, streamlit as st
import matplotlib.pyplot as plt
from mplsoccer import Pitch
from sklearn.linear_model import LogisticRegression

st.set_page_config(page_title="World Cup 2018 xG")
st.title("⚽ World Cup 2018: my xG dashboard")
st.caption("Open data from StatsBomb. xG model: logistic regression on distance, angle and headers.")

@st.cache_data
def load():
    wc = pd.read_csv("wc2018_shots.csv")
    d = wc[wc["shot_type"] != "Penalty"].copy()
    dx = 120 - d["x"]; dy = d["y"] - 40
    d["distance"] = np.sqrt(dx**2 + dy**2)
    d["angle"] = np.arctan2(8*dx, dx**2 + dy**2 - 16)
    d["header"] = (d["shot_body_part"] == "Head").astype(int)
    X = d[["distance", "angle", "header"]]
    model = LogisticRegression().fit(X, d["is_goal"])
    d["my_xG"] = model.predict_proba(X)[:, 1]
    return d

d = load()
team = st.selectbox("Team", sorted(d["team"].unique()))
t = d[d["team"] == team]

c1, c2, c3 = st.columns(3)
c1.metric("Shots", len(t))
c2.metric("Goals", int(t["is_goal"].sum()))
c3.metric("xG", round(t["my_xG"].sum(), 1))

pitch = Pitch(pitch_type="statsbomb", half=True)
fig, ax = pitch.draw(figsize=(7, 5))
miss, goals = t[t["is_goal"] == 0], t[t["is_goal"] == 1]
pitch.scatter(miss.x, miss.y, s=miss.my_xG*600+30, c="grey",
              edgecolors="black", alpha=0.5, ax=ax, label="No goal")
pitch.scatter(goals.x, goals.y, s=goals.my_xG*600+30, c="gold",
              edgecolors="black", marker="*", ax=ax, label="Goal")
ax.legend(loc="lower left")
st.pyplot(fig)

st.subheader("Players")
p = t.groupby("player").agg(shots=("is_goal", "count"), goals=("is_goal", "sum"),
                            xG=("my_xG", "sum")).round(2)
st.dataframe(p.sort_values("xG", ascending=False))

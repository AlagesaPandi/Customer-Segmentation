import streamlit as st
import pandas as pd

df = pd.read_csv("customer_segments.csv")

st.title("Customer Segmentation Dashboard")

st.write(df)

st.bar_chart(df["Cluster"].value_counts())
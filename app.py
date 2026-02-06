import streamlit as st
from utils.db import create_table, create_cfd_table

# -----------------------------
# DB 初期化
# -----------------------------
create_table()
create_cfd_table()

st.set_page_config(
    page_title="週次市況整理",
    layout="wide"
)

st.title("週次市況整理")

# -----------------------------
# 外部リンク
# -----------------------------
st.subheader("外部リンク")
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.link_button("経済指標カレンダー", "https://fx.minkabu.jp/indicators/")

with col2:
    st.link_button("世界の株価", "https://sekai-kabuka.com/pc-index.html")

with col3:
    st.link_button("指数リターン比", "https://tradingeconomics.com/stocks")

with col4:
    st.link_button("通貨強弱", "https://currency-strength.com/")

st.divider()

# ==================================================
# 中央銀行（通貨）
# ==================================================
st.subheader("中央銀行（通貨）")

currency_pages = [
    ("USD（FOMC）", "pages/2_USD（FOMC）.py"),
    ("CAD（BOC）", "pages/3_CAD（BOC）.py"),
    ("AUD（RBA）", "pages/4_AUD（RBA）.py"),
    ("EUR（ECB）", "pages/5_EUR（ECB）.py"),
    ("NZD（RBNZ）", "pages/6_NZD（RBNZ）.py"),
    ("JPY（BOJ）", "pages/7_JPY（BOJ）.py"),
    ("GBP（BOE）", "pages/8_GBP（BOE）.py"),
    ("CHF（SNB）", "pages/9_CHF（SNB）.py"),
]

cols = st.columns(4)
for i, (label, page) in enumerate(currency_pages):
    if cols[i % 4].button(label):
        st.switch_page(page)

st.divider()

# ==================================================
# CFD
# ==================================================
st.subheader("CFD")

cfd_pages = [
    ("GOLD", "pages/CFD_GOLD.py"),
    ("SILVER", "pages/CFD_SILVER.py"),
    ("JP225", "pages/CFD_JP225.py"),
    ("US30", "pages/CFD_US30.py"),
    ("US100", "pages/CFD_US100.py"),
    ("US500", "pages/CFD_US500.py"),
]

cols = st.columns(3)
for i, (label, page) in enumerate(cfd_pages):
    if cols[i % 3].button(label):
        st.switch_page(page)

st.divider()

# ==================================================
# 登録
# ==================================================
st.subheader("データ登録")

col1, col2 = st.columns(2)

with col1:
    if st.button("中銀データ登録"):
        st.switch_page("pages/1_登録.py")

with col2:
    if st.button("CFDデータ登録"):
        st.switch_page("pages/register_cfd.py")

st.divider()

# ==================================================
# 削除
# ==================================================
st.subheader("データ削除")

if st.button("保存日単位で削除"):
    st.switch_page("pages/delete_data.py")

import streamlit as st
from utils.db import get_latest_data, get_past_data, get_data_count

st.set_page_config(page_title="USD（FOMC）詳細", layout="wide")

CURRENCY = "USD（FOMC）"
TITLE = "🇺🇸 USD（FOMC） ファンダ詳細"

HEADERS = [
    "中銀（通貨）",
    "通貨強弱",
    "CPI（インフレ）",
    "政策金利",
    "GDP",
    "失業率",
    "賃金",
    "コアCPI",
    "PMI（サービス/総合）",
    "インフレ期待",
    "現状スタンス",
    "本来の理論",
    "今後予測",
    "前週比（総合）",
    "前週比（スタンス変化）",
    "総評（詳細）",
    "保存日",
]

st.title(TITLE)

# -----------------------------
# offset管理（0=最新）
# -----------------------------
if "usd_offset" not in st.session_state:
    st.session_state.usd_offset = 0

offset = st.session_state.usd_offset

# -----------------------------
# データ取得
# -----------------------------
if offset == 0:
    row = get_latest_data(CURRENCY)
else:
    row = get_past_data(CURRENCY, offset)

if not row:
    st.warning("📭 表示できるデータがありません。")
    if st.button("🏠 メイン画面へ"):
        st.session_state.usd_offset = 0
        st.switch_page("app.py")
    st.stop()

# row構造：
# (id, currency, ..., summary, saved_at)
values = row[1:]  # idを除外
data = dict(zip(HEADERS, values))

# -----------------------------
# 表示
# -----------------------------
st.subheader(f"📅 保存日：{data['保存日']}")

# 総評だけ分離
summary_text = data.pop("総評（詳細）")

# テーブル用データ
table_data = []
for k, v in data.items():
    if k != "保存日":
        table_data.append({"項目": k, "内容": v})

st.dataframe(
    table_data,
    use_container_width=True,
    hide_index=True
)

# -----------------------------
# 総評（詳細）表示（改行・折り返し対応）
# -----------------------------
st.subheader("📝 総評（詳細）")
st.text_area(
    label="",
    value=summary_text,
    height=300,
    disabled=True
)

# -----------------------------
# ナビゲーション
# -----------------------------
total_count = get_data_count(CURRENCY)

col1, col2, col3 = st.columns(3)

# 新しいデータへ（戻る）
with col1:
    if offset > 0:
        if st.button("← 新しいデータへ"):
            st.session_state.usd_offset -= 1
            st.rerun()

# 前データへ（行き止まり防止）
with col2:
    if offset + 1 < total_count:
        if st.button("前データへ →"):
            st.session_state.usd_offset += 1
            st.rerun()
    else:
        st.info("これ以上過去のデータはありません。")

# メイン画面
with col3:
    if st.button("🏠 メイン画面へ"):
        st.session_state.usd_offset = 0
        st.switch_page("app.py")

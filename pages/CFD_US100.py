import streamlit as st
import utils.db as db

get_latest_cfd = db.get_latest_cfd
get_past_cfd   = db.get_past_cfd
get_cfd_count  = db.get_cfd_count

st.set_page_config(page_title="US100（CFD）詳細", layout="wide")

SYMBOL = "US100（Nasdaq100）"
TITLE  = "US100（CFD） ファンダ詳細"

HEADERS = [
    "銘柄",
    "ネットポジション方向",
    "センチメント・エクストリーム",
    "資金別動き",
    "リスクオン/オフ指標",
    "物理需要・供給・流動性",
    "マクロ/市場相関",
    "現状の市場状態",
    "総評（詳細）",
    "保存日",
]

st.title(TITLE)

# -----------------------------
# offset管理（0 = 最新）
# -----------------------------
if "US100_offset" not in st.session_state:
    st.session_state.gold_offset = 0

offset = st.session_state.gold_offset

# -----------------------------
# データ取得
# -----------------------------
if offset == 0:
    row = get_latest_cfd(SYMBOL)
else:
    row = get_past_cfd(SYMBOL, offset)

if not row:
    st.warning("📭 表示できるデータがありません。")
    if st.button("🏠 メイン画面へ"):
        st.session_state.US100_offset = 0
        st.switch_page("app.py")
    st.stop()

# row構造：(id, symbol, ..., summary, saved_at)
values = row[1:]  # id除外
data = dict(zip(HEADERS, values))

# -----------------------------
# 表示
# -----------------------------
st.subheader(f"📅 保存日：{data['保存日']}")

# 総評だけ分離
summary_text = data.pop("総評（詳細）")

# テーブル用データ生成
table_data = []
for k, v in data.items():
    if k != "保存日":
        table_data.append({
            "項目": k,
            "内容": v
        })

st.dataframe(
    table_data,
    use_container_width=True,
    hide_index=True
)

# -----------------------------
# 総評（詳細）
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
total_count = get_cfd_count(SYMBOL)

col1, col2, col3 = st.columns(3)

# 新しいデータへ
with col1:
    if offset > 0:
        if st.button("← 新しいデータへ"):
            st.session_state.US100_offset -= 1
            st.rerun()

# 過去データへ
with col2:
    if offset + 1 < total_count:
        if st.button("前データへ →"):
            st.session_state.US100_offset += 1
            st.rerun()
    else:
        st.info("これ以上過去のデータはありません。")

# メイン画面
with col3:
    if st.button("🏠 メイン画面へ"):
        st.session_state.US100_offset = 0
        st.switch_page("app.py")

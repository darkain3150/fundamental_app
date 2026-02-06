import streamlit as st
import pandas as pd
from utils.db import insert_cfd_data

st.set_page_config(page_title="週次CFD登録", layout="wide")

st.title("📥 週次CFDデータ登録")

# -----------------------------
# Excelアップロード
# -----------------------------
uploaded_file = st.file_uploader(
    "登録するExcelファイルを選択してください",
    type=["xlsx"]
)

EXPECTED_COLUMNS = [
    "銘柄",
    "ネットポジション方向",
    "センチメント・エクストリーム",
    "資金別動き",
    "リスクオン/オフ指標",
    "物理需要・供給・流動性",
    "マクロ/市場相関",
    "現状の市場状態",
    "総評（詳細）",
]

COLUMN_MAP = {
    "銘柄": "symbol",
    "ネットポジション方向": "net_position",
    "センチメント・エクストリーム": "sentiment_extreme",
    "資金別動き": "fund_flow",
    "リスクオン/オフ指標": "risk_on_off",
    "物理需要・供給・流動性": "physical_supply",
    "マクロ/市場相関": "macro_correlation",
    "現状の市場状態": "market_condition",
    "総評（詳細）": "summary",
}

df = None

# -----------------------------
# Excel読み込み & 検証
# -----------------------------
if uploaded_file:
    try:
        df = pd.read_excel(
            uploaded_file,
            sheet_name="簡易CFD状況リスト"
        )
    except ValueError:
        st.error("❌ 『簡易CFD状況リスト』シートが見つかりません。")
        st.stop()

    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing_cols:
        st.error(f"❌ 必要なヘッダーが不足しています：{missing_cols}")
        st.stop()

    st.success("✅ ファイル検証OK")

    # -----------------------------
    # プレビュー
    # -----------------------------
    st.subheader("🔍 登録内容プレビュー")
    st.dataframe(df, use_container_width=True)

# -----------------------------
# 保存処理
# -----------------------------
if df is not None:
    if st.button("💾 保存する"):
        for _, row in df.iterrows():
            data = {}

            for jp_col, db_col in COLUMN_MAP.items():
                value = row[jp_col]
                if pd.isna(value):
                    value = ""
                data[db_col] = str(value)

            insert_cfd_data(data)

        st.success("🎉 DBへの保存が完了しました")

# -----------------------------
# 戻る
# -----------------------------
st.divider()
if st.button("← メイン画面へ戻る"):
    st.switch_page("app.py")

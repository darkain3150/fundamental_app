import streamlit as st
import pandas as pd
from utils.db import insert_fundamental_data

st.set_page_config(page_title="週次登録", layout="wide")

st.title("📥 週次中銀データ登録")

# -----------------------------
# Excelアップロード
# -----------------------------
uploaded_file = st.file_uploader(
    "登録するExcelファイルを選択してください",
    type=["xlsx"]
)

EXPECTED_COLUMNS = [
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
]

COLUMN_MAP = {
    "中銀（通貨）": "currency",
    "通貨強弱": "currency_strength",
    "CPI（インフレ）": "cpi",
    "政策金利": "policy_rate",
    "GDP": "gdp",
    "失業率": "unemployment_rate",
    "賃金": "wages",
    "コアCPI": "core_cpi",
    "PMI（サービス/総合）": "pmi",
    "インフレ期待": "inflation_expectation",
    "現状スタンス": "current_stance",
    "本来の理論": "theoretical_position",
    "今後予測": "future_outlook",
    "前週比（総合）": "weekly_change_overall",
    "前週比（スタンス変化）": "weekly_change_stance",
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
            sheet_name="簡易通貨状況リスト"
        )
    except ValueError:
        st.error("❌ 『簡易通貨状況リスト』シートが見つかりません。")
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

            insert_fundamental_data(data)

        st.success("🎉 DBへの保存が完了しました")

# -----------------------------
# 戻る
# -----------------------------
st.divider()
if st.button("← メイン画面へ戻る"):
    st.switch_page("app.py")

import streamlit as st
from utils.db import (
    delete_fundamental_by_date,
    delete_cfd_by_date,
    count_fundamental_by_date,
    count_cfd_by_date,
    get_connection
)

st.set_page_config(page_title="データ削除", layout="wide")
st.title("🗑 保存日単位データ削除")

st.warning("⚠ 指定した保存日のデータは完全に削除されます。復元できません。")

# ----------------------------------
# 保存日入力
# ----------------------------------
delete_date = st.date_input("削除対象の保存日")
saved_date_str = delete_date.strftime("%Y-%m-%d")

st.divider()

# ==================================================
# 中央銀行データ削除
# ==================================================
st.subheader("🏦 中央銀行データ")

fundamental_count = count_fundamental_by_date(saved_date_str)

if fundamental_count == 0:
    st.info("この日の中央銀行データは存在しません")
else:
    st.warning(f"⚠ {fundamental_count} 件の中央銀行データが削除されます")

    confirm_fundamental = st.checkbox(
        "中央銀行データを削除することを確認しました",
        key="confirm_fundamental"
    )

    if confirm_fundamental:
        if st.button("この日の中央銀行データを全削除", type="primary"):
            delete_fundamental_by_date(saved_date_str)
            st.success(f"{saved_date_str} の中央銀行データを削除しました")

st.divider()

# ==================================================
# CFDデータ削除
# ==================================================
st.subheader("📈 CFDデータ")

cfd_count = count_cfd_by_date(saved_date_str)

if cfd_count == 0:
    st.info("この日のCFDデータは存在しません")
else:
    st.warning(f"⚠ {cfd_count} 件のCFDデータが削除されます")

    confirm_cfd = st.checkbox(
        "CFDデータを削除することを確認しました",
        key="confirm_cfd"
    )

    if confirm_cfd:
        if st.button("この日のCFDデータを全削除", type="primary"):
            delete_cfd_by_date(saved_date_str)
            st.success(f"{saved_date_str} のCFDデータを削除しました")

# ==================================================
# 戻る
# ==================================================
st.divider()
if st.button("← メイン画面へ戻る"):
    st.switch_page("app.py")
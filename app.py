import pandas as pd
import psycopg2
import streamlit as st

st.set_page_config(page_title="أبو ستة - Dashboard", layout="wide")
st.title("لوحة متابعة مبيعات ومخزون أبو ستة")

DB_CONFIG = {
    "host": "localhost",
    "port": 5432,
    "dbname": "abosetta",
    "user": "postgres",
    "password": "YOUR_PASSWORD",  # عدّل الباسورد حسب جهازك
}


@st.cache_data
def load_query(sql: str) -> pd.DataFrame:
    conn = psycopg2.connect(**DB_CONFIG)
    try:
        return pd.read_sql(sql, conn)
    finally:
        conn.close()


try:
    monthly_df = load_query("SELECT * FROM v_monthly_sales;")
    branch_df = load_query("SELECT * FROM v_branch_sales;")
    party_df = load_query("SELECT * FROM v_party_summary ORDER BY monetary DESC;")
    stock_df = load_query("SELECT * FROM v_product_stock;")
    supplier_df = load_query("SELECT * FROM v_supplier_summary;")

    total_rev = branch_df["revenue"].sum() if not branch_df.empty else 0
    total_inv = branch_df["invoices"].sum() if not branch_df.empty else 0
    total_unpaid = branch_df["unpaid"].sum() if not branch_df.empty else 0

    c1, c2, c3 = st.columns(3)
    c1.metric("إجمالي المبيعات (النظيفة)", f"{total_rev:,.2f}")
    c2.metric("عدد الفواتير الفعالة", f"{int(total_inv):,}")
    c3.metric("إجمالي المتبقي غير المحصل", f"{total_unpaid:,.2f}")

    st.subheader("مبيعات الفروع")
    st.dataframe(branch_df, use_container_width=True)
    if not branch_df.empty:
        st.bar_chart(branch_df.set_index("branch_name")["revenue"])

    st.subheader("المبيعات الشهرية")
    st.dataframe(monthly_df, use_container_width=True)

    st.subheader("أعلى العملاء / المستوردين (RFM Base)")
    st.dataframe(party_df.head(20), use_container_width=True)

    st.subheader("حالة المخزون والموردين")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**المخزون الحالي**")
        st.dataframe(stock_df, use_container_width=True)
    with col_b:
        st.markdown("**ملخص الموردين**")
        st.dataframe(supplier_df, use_container_width=True)

except Exception as e:
    st.error(f"تعذر الاتصال بقاعدة البيانات أو تنفيذ الاستعلام: {e}")
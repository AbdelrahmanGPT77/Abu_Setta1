# -*- coding: utf-8 -*-
"""
أبو ستة – Abo Setta | لوحة متابعة المبيعات والمخزون والموردين
==============================================================
Month 1 project - HVIA x Abo Setta  (Deliverable 4)

How to run:
    pip install streamlit pandas numpy plotly scikit-learn
    streamlit run 04_AboSetta_Dashboard.py

The app reads the JSON backup of the shop's system. Two ways to give it the file:
  1) put the file next to this script (name must start with "AboSetta" and end with .json)
  2) or upload it from the sidebar.

Assumptions I made about the JSON (I checked them on the real file):
  * db["stores"] holds the "tables" (invoices, customers, products, suppliers, ...)
  * "importers" live inside the suppliers store (type = "importer") but they are the
    WHOLESALE BUYERS - the invoices are sold to them. Real suppliers have type = "supplier".
  * invoice["date"] is the business date, invoice["createdAt"] is when it was typed in.
  * cancelled invoices (status = "cancelled") are not counted anywhere.
  * every invoice line is a manual line (no productId), so "products" in the sales
    analysis are grouped by the FIRST WORD of the typed name (my own rough category).
  * stock quantities only go up with purchases - sales never reduce them in this system.
"""
import glob
import inspect
import json
import os
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:                                    # sklearn is optional, I have a simple fallback
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    HAS_SK = True
except Exception:
    HAS_SK = False

# ----------------------------------------------------------------------------
# Brand colors (exactly the ones the client gave us)
# ----------------------------------------------------------------------------
PRIMARY = "#007979"      # main teal
SECONDARY = "#24B1B1"    # light teal
LIGHT = "#FFE2AF"        # cream
ORANGE = "#E37434"       # highlight
DARK_TEXT = "#0b3b3b"    # a dark shade of the primary, only for text

st.set_page_config(page_title="أبو ستة | لوحة المتابعة", page_icon="🎀", layout="wide")

# ----------------------------------------------------------------------------
# Style (RTL + brand colors)
# ----------------------------------------------------------------------------
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700;800&display=swap');
html, body, [class*="css"], [data-testid="stAppViewContainer"], [data-testid="stSidebar"] {{
    font-family: 'Cairo', 'Tahoma', sans-serif;
    direction: rtl;
    text-align: right;
}}
.block-container {{ padding-top: 1.2rem; max-width: 1250px; }}
h1, h2, h3, h4 {{ color: {PRIMARY}; font-weight: 800; }}
.hero {{
    background: linear-gradient(120deg, {PRIMARY} 0%, {SECONDARY} 100%);
    border-radius: 18px; padding: 22px 28px; color: white; margin-bottom: 14px;
    border-bottom: 6px solid {ORANGE};
}}
.hero h1 {{ color: white; margin: 0; font-size: 2.1rem; }}
.hero p  {{ color: {LIGHT}; margin: 4px 0 0 0; font-size: 1.05rem; }}
.kpi {{
    background: {LIGHT}; border-radius: 14px; padding: 14px 18px; height: 100%;
    border-right: 7px solid {PRIMARY};
}}
.kpi .label {{ color: {DARK_TEXT}; font-size: .95rem; font-weight: 600; }}
.kpi .value {{ color: {PRIMARY}; font-size: 1.8rem; font-weight: 800; line-height: 1.25; }}
.kpi .sub   {{ color: {ORANGE}; font-size: .85rem; font-weight: 700; }}
.kpi.warn   {{ border-right-color: {ORANGE}; }}
.kpi.warn .value {{ color: {ORANGE}; }}
.note {{
    background: #ffffff; border: 2px solid {SECONDARY}; border-radius: 12px;
    padding: 10px 14px; color: {DARK_TEXT}; margin: 6px 0 10px 0; font-size: .95rem;
}}
.alert {{
    background: #fff3e8; border: 2px solid {ORANGE}; border-radius: 12px;
    padding: 10px 14px; color: #7a3410; margin: 6px 0 10px 0; font-size: .95rem;
}}
.good {{
    background: #e6f6f6; border: 2px solid {PRIMARY}; border-radius: 12px;
    padding: 10px 14px; color: {DARK_TEXT}; margin: 6px 0 10px 0; font-size: .95rem;
}}
.stTabs [data-baseweb="tab-list"] {{ gap: 6px; flex-wrap: wrap; }}
.stTabs [data-baseweb="tab"] {{
    background: {LIGHT}; border-radius: 10px 10px 0 0; padding: 8px 16px; font-weight: 700; color: {DARK_TEXT};
}}
.stTabs [aria-selected="true"] {{ background: {PRIMARY}; color: white; }}
[data-testid="stSidebar"] {{ background: {LIGHT}; }}
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {{ color: {PRIMARY}; }}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def norm(s):
    """Make Arabic names comparable: remove tashkeel, unify alef / yaa / taa marbuta."""
    s = str(s).strip().lower()
    s = re.sub("[\u064b-\u0652\u0640]", "", s)
    s = re.sub("[أإآ]", "ا", s)
    s = s.replace("ى", "ي").replace("ة", "ه")
    return re.sub(r"\s+", " ", s)


def egp(x):
    return f"{x:,.0f} جنيه"


def short_money(x):
    """250,000 -> '250 ألف'  /  1,500,000 -> '1.5 مليون' (easier to read on charts)."""
    if abs(x) >= 1_000_000:
        return f"{x / 1_000_000:.1f} مليون"
    if abs(x) >= 1_000:
        return f"{x / 1_000:.0f} ألف"
    return f"{x:.0f}"


def kpi(label, value, sub="", warn=False):
    cls = "kpi warn" if warn else "kpi"
    sub_html = f'<div class="sub">{sub}</div>' if sub else ""
    return f'<div class="{cls}"><div class="label">{label}</div><div class="value">{value}</div>{sub_html}</div>'


def note(text, kind="note"):
    st.markdown(f'<div class="{kind}">{text}</div>', unsafe_allow_html=True)


# st.plotly_chart / st.dataframe changed their width argument in newer versions,
# so these two small wrappers work with old and new streamlit.
def show_chart(fig, key=None):
    fig.update_layout(
        font=dict(family="Cairo, Tahoma, sans-serif", size=14, color=DARK_TEXT),
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=10, r=10, t=50, b=10),
        title=dict(font=dict(size=18, color=PRIMARY), x=0.98, xanchor="right"),
        hoverlabel=dict(font_family="Cairo, Tahoma", align="right"),
    )
    fig.update_xaxes(showgrid=False, linecolor="#999")
    fig.update_yaxes(gridcolor="#e8e8e8")
    if "width" in inspect.signature(st.plotly_chart).parameters:
        st.plotly_chart(fig, width="stretch", key=key)
    else:
        st.plotly_chart(fig, use_container_width=True, key=key)


def show_table(df, height=None):
    kwargs = {"hide_index": True}
    if height:
        kwargs["height"] = height
    if "width" in inspect.signature(st.dataframe).parameters:
        st.dataframe(df, width="stretch", **kwargs)
    else:
        st.dataframe(df, use_container_width=True, **kwargs)


TYPE_AR = {"customer": "عميل قطاعي", "importer": "تاجر جملة", "supplier": "مورد بيشتري مننا"}


# ----------------------------------------------------------------------------
# 1) Load + clean the data (cached so the page is fast)
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="بنقرا الداتا...")
def load_data(raw_bytes):
    db = json.loads(raw_bytes.decode("utf-8"))
    S = db["stores"]
    branches = {b["id"]: b["name"] for b in S["branches"]}

    inv_rows, item_rows = [], []
    for i in S["invoices"]:
        paid = sum(p["amount"] for p in i["payments"])
        inv_rows.append(dict(
            invoice_id=i["id"], number=i["number"], date=pd.to_datetime(i["date"]),
            ptype=i["accountPartyType"], party_id=i["customerId"], party=i["customerName"],
            branch=branches.get(i["branchId"], "غير محدد"), total=float(i["total"]),
            discount=float(i["discount"]), paid=float(paid), status=i["status"],
            amount_only=bool(i.get("amountOnly")), n_items=len(i["items"])))
        for it in i["items"]:
            item_rows.append(dict(
                invoice_id=i["id"], date=pd.to_datetime(i["date"]), status=i["status"],
                branch=branches.get(i["branchId"], "غير محدد"), ptype=i["accountPartyType"],
                name=it["name"], qty=float(it["qty"]), price=float(it["unitPrice"]),
                total=float(it["lineTotal"]), linked=bool(it.get("productId"))))
    inv = pd.DataFrame(inv_rows)
    inv["ptype_ar"] = inv.ptype.map(TYPE_AR)
    items = pd.DataFrame(item_rows)
    items["key"] = items.name.map(norm)
    items["family"] = items.key.str.split(" ").str[0]

    # purchases from suppliers
    pur_rows = []
    for p in S["supplierPurchases"]:
        pur_rows.append(dict(
            purchase_id=p["id"], supplier_id=p["supplierId"], supplier=p["supplierName"],
            date=pd.to_datetime(p["date"]), total=float(p["total"]), status=p.get("status", "new"),
            paid=float(sum(x["amount"] for x in p.get("payments", []))),
            n_products=len({x["productId"] for x in p["items"]})))
    pur = pd.DataFrame(pur_rows)

    # supplier ledger (opening balances + settlements)  negative = we owe the supplier
    led = pd.DataFrame(S["ledger"])[["partyId", "partyType", "amount", "kind"]]
    # NOTE: sum by party id only. 10 ledger rows are labelled "importer" although the party
    # is a real supplier, so filtering on the label would lose them.
    supplier_ledger = led.groupby("partyId").amount.sum()
    suppliers = pd.DataFrame(S["suppliers"])
    suppliers = suppliers[suppliers.type == "supplier"][["id", "name"]]

    # stock = products + balances
    prod = pd.DataFrame(S["products"])[["id", "name", "costPrice", "salePrice"]]
    bal = pd.DataFrame(S["inventoryBalances"]).groupby("productId").qty.sum().rename("qty")
    stock = prod.merge(bal, left_on="id", right_index=True, how="left").fillna({"qty": 0})
    stock["value"] = stock.qty * stock.costPrice
    stock["key"] = stock.name.map(norm)
    stock["family"] = stock.key.str.split(" ").str[0]

    n_cancelled = int((inv.status == "cancelled").sum())
    live_items = items[items.status != "cancelled"]
    meta = dict(n_customers=len(S["customers"]), n_products=len(prod), n_cancelled=n_cancelled,
                n_lines=len(live_items), n_manual=int((~live_items.linked).sum()),
                n_zero_price=int((prod.salePrice == 0).sum()))
    return inv[inv.status != "cancelled"].copy(), items[items.status != "cancelled"].copy(), \
        pur[pur.status != "cancelled"].copy(), supplier_ledger, suppliers, stock, meta


def find_file():
    """Look for the backup next to the script or in the current folder."""
    here = os.path.dirname(os.path.abspath(__file__))
    for folder in (here, os.getcwd()):
        files = sorted(glob.glob(os.path.join(folder, "AboSetta*.json")))
        if files:
            return files[-1]
    return None


# ----------------------------------------------------------------------------
# 2) Sidebar: pick the data + filters
# ----------------------------------------------------------------------------
st.sidebar.markdown("## 🎀 أبو ستة")
uploaded = st.sidebar.file_uploader("ارفع ملف النسخة الاحتياطية (JSON)", type="json")
raw = None
if uploaded is not None:
    raw = uploaded.getvalue()
else:
    path = find_file()
    if path:
        with open(path, "rb") as f:
            raw = f.read()
        st.sidebar.caption(f"الملف المستخدم: {os.path.basename(path)}")

st.markdown(
    '<div class="hero"><h1>أبو ستة – Abo Setta 🎀</h1>'
    '<p>لوحة متابعة المبيعات والمخزون والموردين — كل أرقام المحل في صفحة واحدة</p></div>',
    unsafe_allow_html=True)

if raw is None:
    note("مفيش ملف داتا لسه. ارفع ملف النسخة الاحتياطية (JSON) من القايمة الجانبية "
         "أو حطه جنب الملف ده بنفس الاسم (AboSetta...json) وافتح الصفحة تاني.", "alert")
    st.stop()

inv_all, items_all, pur_all, sup_ledger, suppliers, stock, meta = load_data(raw)

st.sidebar.markdown("### 🔎 فلتر البيانات")
dmin, dmax = inv_all.date.min().date(), inv_all.date.max().date()
date_range = st.sidebar.date_input("الفترة", value=(dmin, dmax), min_value=dmin, max_value=dmax)
if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    d_from, d_to = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
else:                                    # user picked only the first date so far
    d_from, d_to = pd.Timestamp(dmin), pd.Timestamp(dmax)

branch_options = sorted(inv_all.branch.unique())
sel_branches = st.sidebar.multiselect("الفرع", branch_options, default=branch_options)
type_options = [TYPE_AR[t] for t in ["importer", "customer", "supplier"] if TYPE_AR[t] in set(inv_all.ptype_ar)]
sel_types = st.sidebar.multiselect("نوع العميل", type_options, default=type_options,
                                   help="تاجر جملة = اللي بيشتري بكميات (اتسجل في النظام كمستورد)")
top_n = st.sidebar.slider("عدد العناصر في القوايم (Top)", 5, 20, 10)
st.sidebar.markdown("---")
st.sidebar.caption("ملحوظة: فواتير الإلغاء مش محسوبة في أي رقم.")

inv_all["unpaid_amt"] = (inv_all.total - inv_all.paid).clip(lower=0)

mask = inv_all.date.between(d_from, d_to) & inv_all.branch.isin(sel_branches) & inv_all.ptype_ar.isin(sel_types)
inv = inv_all[mask].copy()
items = items_all[items_all.invoice_id.isin(inv.invoice_id)].copy()
pur = pur_all[pur_all.date.between(d_from, d_to)].copy()

if inv.empty:
    note("مفيش فواتير في الفلاتر اللي اخترتها. جرّب توسّع الفترة أو تختار فروع أكتر.", "alert")
    st.stop()

# ----------------------------------------------------------------------------
# 3) Top KPIs
# ----------------------------------------------------------------------------
revenue = inv.total.sum()
n_inv = len(inv)
avg_inv = inv.total.mean()
collected = inv.paid.clip(upper=inv.total).sum()
unpaid = inv.unpaid_amt.sum()

c1, c2, c3, c4, c5 = st.columns(5)
c1.markdown(kpi("إجمالي المبيعات", egp(revenue)), unsafe_allow_html=True)
c2.markdown(kpi("عدد الفواتير", f"{n_inv:,}"), unsafe_allow_html=True)
c3.markdown(kpi("متوسط الفاتورة", egp(avg_inv), f"النص (الوسيط): {inv.total.median():,.0f} جنيه"), unsafe_allow_html=True)
c4.markdown(kpi("اللي اتحصّل", egp(collected), f"{collected / revenue:.0%} من المبيعات"), unsafe_allow_html=True)
c5.markdown(kpi("لسه عند العملاء", egp(unpaid), f"{unpaid / revenue:.0%} من المبيعات", warn=True), unsafe_allow_html=True)
st.write("")

tabs = st.tabs(["📈 نظرة عامة", "🏬 الفروع", "🛍️ الأصناف والعملاء", "👥 شرائح العملاء",
                "📦 المخزون", "🚚 الموردين", "🧹 جودة البيانات"])

# ============================================================================
# TAB 1 - Overview + trend + simple forecast
# ============================================================================
with tabs[0]:
    # auto insights (simple rules, written in plain Egyptian Arabic)
    by_party = inv.groupby("party").total.sum().sort_values(ascending=False)
    top1_share = by_party.iloc[0] / revenue
    st.markdown("### أهم الملاحظات")
    notes_list = []
    notes_list.append(f"أكبر عميل واحد هو <b>{by_party.index[0]}</b> وبيمثل <b>{top1_share:.0%}</b> من المبيعات — "
                      "لو وقف عننا الأرقام هتتأثر جامد، فلازم نحافظ عليه ونوسّع قاعدة العملاء.")
    notes_list.append(f"اللي اتحصّل فعلاً <b>{collected / revenue:.0%}</b> بس من قيمة الفواتير، "
                      f"والباقي ({egp(unpaid)}) لسه عند العملاء — متابعة التحصيل أهم نقطة.")
    ws = inv.groupby(inv.date.dt.day_name()).total.sum().sort_values(ascending=False)
    day_ar = {"Saturday": "السبت", "Sunday": "الحد", "Monday": "الاتنين", "Tuesday": "التلات",
              "Wednesday": "الأربع", "Thursday": "الخميس", "Friday": "الجمعة"}
    notes_list.append(f"أعلى يوم في المبيعات في الفترة دي هو <b>{day_ar[ws.index[0]]}</b>.")
    for t in notes_list:
        st.markdown(f"- {t}", unsafe_allow_html=True)

    # daily sales + 7 day average
    daily = inv.groupby("date").total.sum().reindex(pd.date_range(inv.date.min(), inv.date.max()), fill_value=0)
    ma7 = daily.rolling(7, min_periods=1).mean()
    fig = go.Figure()
    fig.add_bar(x=daily.index, y=daily.values, name="مبيعات اليوم", marker_color=SECONDARY)
    fig.add_scatter(x=ma7.index, y=ma7.values, name="المتوسط المتحرك (7 أيام)",
                    line=dict(color=ORANGE, width=4))
    fig.update_layout(title="المبيعات اليومية (جنيه)", legend=dict(orientation="h", y=1.12), bargap=0.15)
    show_chart(fig, key="daily")

    left, right = st.columns([3, 2])
    with left:
        # weekly sales + a very simple forecast for next week
        wk = inv.groupby(inv.date.dt.to_period("W-SUN").dt.start_time).total.sum()
        week_end = wk.index + pd.Timedelta(days=6)
        complete = wk[week_end <= inv.date.max()]            # only weeks that are finished
        figw = go.Figure()
        figw.add_bar(x=[d.strftime("%d/%m") for d in wk.index], y=wk.values, name="مبيعات الأسبوع",
                     marker_color=PRIMARY, text=[short_money(v) for v in wk.values], textposition="outside")
        forecast_msg = None
        if len(complete) >= 3:
            last4 = complete.tail(4)
            f_mean, f_min, f_max = last4.mean(), last4.min(), last4.max()
            next_week = (wk.index.max() + pd.Timedelta(days=7)).strftime("%d/%m")
            figw.add_bar(x=[next_week], y=[f_mean], name="توقع تقريبي", marker_color=LIGHT,
                         marker_line_color=ORANGE, marker_line_width=3,
                         text=[short_money(f_mean)], textposition="outside")
            forecast_msg = (f"التوقع التقريبي للأسبوع الجاي: <b>{egp(f_mean)}</b> "
                            f"(ممكن يتحرك من {egp(f_min)} لحد {egp(f_max)} حسب آخر {len(last4)} أسابيع كاملة).")
        figw.update_layout(title="المبيعات الأسبوعية + توقع بسيط", legend=dict(orientation="h", y=1.12))
        show_chart(figw, key="weekly")
        if forecast_msg:
            note(forecast_msg + " ده متوسط بسيط مش نموذج ذكاء اصطناعي، لأن الداتا لسه قصيرة (حوالي شهرين).")
        else:
            note("الفترة المختارة قصيرة، مفيش أسابيع كاملة كفاية للتوقع.")
    with right:
        split = inv.groupby("ptype_ar").total.sum()
        figd = go.Figure(go.Pie(labels=split.index, values=split.values, hole=0.55,
                                marker=dict(colors=[PRIMARY, ORANGE, SECONDARY][:len(split)],
                                            line=dict(color="white", width=3)),
                                textinfo="percent", textfont=dict(size=16, color="white")))
        figd.update_layout(title="المبيعات حسب نوع العميل", legend=dict(orientation="h", y=-0.1))
        show_chart(figd, key="split")
        pay = pd.Series({"اتحصّل": collected, "لسه متحصّلش": unpaid})
        figp = go.Figure(go.Pie(labels=pay.index, values=pay.values, hole=0.55,
                                marker=dict(colors=[PRIMARY, ORANGE], line=dict(color="white", width=3)),
                                textinfo="percent", textfont=dict(size=16, color="white")))
        figp.update_layout(title="التحصيل", legend=dict(orientation="h", y=-0.1))
        show_chart(figp, key="pay")

    if inv.date.min() < pd.Timestamp("2026-10-29"):
        note("تنبيه: النظام بدأ يشتغل فعلياً حوالي 29 أكتوبر، فالفواتير قبل كده قليلة (اتسجلت بأثر رجعي) "
             "ومينفعش نقارن بيها كأنها شهر كامل.")

# ============================================================================
# TAB 2 - Branch comparison
# ============================================================================
with tabs[1]:
    st.markdown("### مقارنة الفروع")
    br = inv.groupby("branch").agg(revenue=("total", "sum"), invoices=("total", "size"),
                                   avg=("total", "mean"), unpaid=("unpaid_amt", "sum")).reset_index()
    br = br.sort_values("revenue", ascending=False)
    unknown_share = br.loc[br.branch == "غير محدد", "revenue"].sum() / revenue
    if unknown_share > 0.05:
        note(f"<b>{unknown_share:.0%}</b> من المبيعات متسجلة من غير ما يتحدد الفرع (غير محدد) — لازم نختار الفرع في كل فاتورة "
             "عشان مقارنة الفروع تبقى دقيقة.", "alert")
    colors = [LIGHT if b == "غير محدد" else PRIMARY for b in br.branch]
    cc1, cc2 = st.columns(2)
    with cc1:
        fig = go.Figure(go.Bar(x=br.branch, y=br.revenue, marker_color=colors, marker_line_color=PRIMARY,
                               marker_line_width=2, text=[short_money(v) for v in br.revenue], textposition="outside"))
        fig.update_layout(title="مبيعات كل فرع (جنيه)")
        show_chart(fig, key="br_rev")
    with cc2:
        fig = go.Figure(go.Bar(x=br.branch, y=br.avg, marker_color=[ORANGE] * len(br),
                               text=[f"{v:,.0f}" for v in br.avg], textposition="outside"))
        fig.update_layout(title="متوسط الفاتورة في كل فرع (جنيه)")
        show_chart(fig, key="br_avg")
    mix = inv.pivot_table(index="branch", columns="ptype_ar", values="total", aggfunc="sum", fill_value=0).reindex(br.branch)
    fig = go.Figure()
    for col, color in zip(mix.columns, [PRIMARY, ORANGE, SECONDARY]):
        fig.add_bar(x=mix.index, y=mix[col], name=col, marker_color=color)
    fig.update_layout(barmode="stack", title="كل فرع بيبيع لمين؟ (جملة / قطاعي)", legend=dict(orientation="h", y=1.12))
    show_chart(fig, key="br_mix")
    t = br.rename(columns={"branch": "الفرع", "revenue": "المبيعات", "invoices": "عدد الفواتير",
                           "avg": "متوسط الفاتورة", "unpaid": "لسه عند العملاء"})
    for c in ["المبيعات", "متوسط الفاتورة", "لسه عند العملاء"]:
        t[c] = t[c].round(0).astype(int)
    show_table(t)

# ============================================================================
# TAB 3 - Top products and customers
# ============================================================================
with tabs[2]:
    pc1, pc2 = st.columns(2)
    with pc1:
        st.markdown("### أكتر الأصناف مبيعاً")
        clean_items = items[~items.key.isin(["الاجمالي", "اجمالي", "المجموع"]) & (items.name.str.strip().str.len() > 2)]
        fam = clean_items.groupby("family").agg(revenue=("total", "sum"), qty=("qty", "sum"), lines=("total", "size"))
        fam = fam.sort_values("revenue", ascending=False).head(top_n).iloc[::-1]
        fig = go.Figure(go.Bar(y=fam.index, x=fam.revenue, orientation="h", marker_color=PRIMARY,
                               text=[short_money(v) for v in fam.revenue], textposition="outside"))
        fig.update_layout(title=f"أعلى {top_n} أصناف (حسب أول كلمة في الاسم)", height=450)
        show_chart(fig, key="top_fam")
        no_items = int(inv.amount_only.sum())
        note(f"الأصناف بتتجمّع حسب أول كلمة من اسم الصنف اللي اتكتب في الفاتورة. "
             f"فيه {no_items} فاتورة اتسجلت بمبلغ بس من غير أصناف، فمش داخلة هنا.")
    with pc2:
        st.markdown("### أكتر العملاء شراءً")
        cust = inv.groupby(["party", "ptype_ar"]).agg(revenue=("total", "sum"), invoices=("total", "size")).reset_index()
        cust = cust.sort_values("revenue", ascending=False).head(top_n).iloc[::-1]
        fig = go.Figure(go.Bar(y=cust.party, x=cust.revenue, orientation="h",
                               marker_color=[ORANGE if t == "تاجر جملة" else PRIMARY for t in cust.ptype_ar],
                               text=[short_money(v) for v in cust.revenue], textposition="outside"))
        fig.update_layout(title=f"أعلى {top_n} عملاء (برتقالي = تاجر جملة، أخضر = قطاعي)", height=450)
        show_chart(fig, key="top_cust")
        top5 = inv.groupby("party").total.sum().sort_values(ascending=False).head(5).sum() / revenue
        note(f"أكبر 5 عملاء بس هما <b>{top5:.0%}</b> من المبيعات.", "alert" if top5 > 0.6 else "note")

    st.markdown("### تفاصيل أكتر الأصناف (بالاسم زي ما اتكتب)")
    ti = clean_items.groupby("key").agg(revenue=("total", "sum"), qty=("qty", "sum"), times=("total", "size"),
                                        price=("price", "median")).sort_values("revenue", ascending=False).head(top_n * 2)
    ti = ti.reset_index().rename(columns={"key": "الصنف", "revenue": "المبيعات", "qty": "الكمية", "times": "اتباع كام مرة",
                                          "price": "السعر المعتاد"})
    ti["المبيعات"] = ti["المبيعات"].round(0).astype(int)
    ti["الكمية"] = ti["الكمية"].round(1)
    ti["السعر المعتاد"] = ti["السعر المعتاد"].round(1)
    show_table(ti, height=320)

# ============================================================================
# TAB 4 - Customer segments (RFM + K-Means)
# ============================================================================
with tabs[3]:
    st.markdown("### شرائح العملاء")
    note("بنقسّم العملاء حسب 3 حاجات: <b>آخر مرة اشتروا إمتى</b>، <b>اشتروا كام مرة</b>، <b>صرفوا كام</b> "
         "(طريقة اسمها RFM) وبعدين الكمبيوتر بيجمّع العملاء المتشابهين في مجموعات.")
    ref = inv.date.max() + pd.Timedelta(days=1)
    buy = inv.groupby(["party_id", "party", "ptype_ar"]).agg(
        frequency=("total", "size"), monetary=("total", "sum"), last=("date", "max"),
        unpaid=("unpaid_amt", "sum")).reset_index()
    buy["recency"] = (ref - buy["last"]).dt.days
    if len(buy) < 9:
        note("عدد العملاء في الفلاتر دي قليل أوي (أقل من 9) فمينفعش نعمل شرائح. وسّع الفلاتر.", "alert")
    else:
        X = np.log1p(buy[["recency", "frequency", "monetary"]].values)      # log because values are very skewed
        if HAS_SK:
            Xs = StandardScaler().fit_transform(X)
            buy["cluster"] = KMeans(n_clusters=3, n_init=20, random_state=42).fit_predict(Xs)
        else:                                                                # simple fallback: rank score in 3 groups
            score = (-buy.recency.rank() + buy.frequency.rank() + buy.monetary.rank())
            buy["cluster"] = pd.qcut(score.rank(method="first"), 3, labels=False)
        # name the groups from their medians (biggest spenders first)
        med = buy.groupby("cluster").agg(m=("monetary", "median"), f=("frequency", "median"))
        order = list(med.sort_values("m", ascending=False).index)
        vip = order[0]
        rest = med.drop(index=vip).sort_values("f", ascending=False).index.tolist()
        names = {vip: "🥇 كبار العملاء", rest[0]: "🙂 عملاء منتظمين", rest[1]: "💤 محتاجين تذكير"}
        advice = {
            "🥇 كبار العملاء": "قليلين بس بيجيبوا معظم الفلوس. اهتم بيهم: أسعار مظبوطة، توصيل سريع، ومتابعة التحصيل منهم.",
            "🙂 عملاء منتظمين": "بيرجعوا كتير بفواتير صغيرة. ينفع عروض على الكميات عشان فاتورتهم تكبر.",
            "💤 محتاجين تذكير": "اشتروا مرة أو اتنين بس. كلمهم برسالة واتساب بالجديد عندك عشان يرجعوا."}
        buy["segment"] = buy.cluster.map(names)
        seg = buy.groupby("segment").agg(customers=("party", "size"), revenue=("monetary", "sum"),
                                         freq=("frequency", "median"), avg=("monetary", "median"),
                                         rec=("recency", "median"), unpaid=("unpaid", "sum")).reset_index()
        seg["share"] = seg.revenue / seg.revenue.sum()
        seg = seg.sort_values("revenue", ascending=False)
        seg_colors = {"🥇 كبار العملاء": ORANGE, "🙂 عملاء منتظمين": PRIMARY, "💤 محتاجين تذكير": SECONDARY}

        s1, s2 = st.columns(2)
        with s1:
            fig = go.Figure(go.Bar(x=seg.segment, y=seg.customers, marker_color=[seg_colors[s] for s in seg.segment],
                                   text=seg.customers, textposition="outside"))
            fig.update_layout(title="عدد العملاء في كل شريحة")
            show_chart(fig, key="seg_n")
        with s2:
            fig = go.Figure(go.Bar(x=seg.segment, y=seg.revenue, marker_color=[seg_colors[s] for s in seg.segment],
                                   text=[f"{v:.0%}" for v in seg.share], textposition="outside"))
            fig.update_layout(title="كل شريحة جابت كام % من المبيعات")
            show_chart(fig, key="seg_rev")

        fig = go.Figure()
        for sname, color in seg_colors.items():
            s = buy[buy.segment == sname]
            if s.empty:
                continue
            fig.add_scatter(x=s.recency, y=s.monetary, mode="markers", name=sname, text=s.party,
                            marker=dict(color=color, size=np.clip(s.frequency * 3 + 8, 8, 40),
                                        line=dict(color="white", width=1.5), opacity=.9),
                            hovertemplate="%{text}<br>آخر شراء من %{x} يوم<br>%{y:,.0f} جنيه<extra></extra>")
        fig.update_yaxes(type="log")
        fig.update_layout(title="كل عميل: آخر شراء (يمين=قديم) والمبلغ (فوق=أكتر) — حجم الدايرة = عدد الفواتير",
                          xaxis_title="بقاله كام يوم مااشتراش", yaxis_title="إجمالي الشراء (جنيه)",
                          legend=dict(orientation="h", y=1.15), height=480)
        show_chart(fig, key="seg_scatter")

        for _, r in seg.iterrows():
            st.markdown(f"**{r.segment}** — {int(r.customers)} عميل، جابوا {r.share:.0%} من المبيعات، "
                        f"ولسه عليهم {egp(r.unpaid)}. {advice[r.segment]}")

        pick = st.selectbox("شوف عملاء شريحة معينة", ["الكل"] + list(seg.segment))
        tb = buy if pick == "الكل" else buy[buy.segment == pick]
        tb = tb.sort_values("monetary", ascending=False)[["party", "ptype_ar", "segment", "frequency", "monetary", "recency", "unpaid"]]
        tb.columns = ["العميل", "النوع", "الشريحة", "عدد الفواتير", "إجمالي الشراء", "بقاله كام يوم", "لسه عليه"]
        tb["إجمالي الشراء"] = tb["إجمالي الشراء"].round(0).astype(int)
        tb["لسه عليه"] = tb["لسه عليه"].round(0).astype(int)
        show_table(tb, height=330)
        note("الشرائح دي اتحسبت على الداتا اللي في الفلاتر اللي اخترتها، ولو غيّرت الفترة هتتغير. "
             "الداتا حوالي شهرين بس فاعتبرها صورة أولية مش حكم نهائي.")

# ============================================================================
# TAB 5 - Inventory health
# ============================================================================
with tabs[4]:
    st.markdown("### صحة المخزون")
    note("<b>مهم:</b> الكميات هنا معتمدة على اللي اتشرى من الموردين بس. النظام مش بينزّل اللي بيتباع من المخزون، "
         "فالكميات الحقيقية على الرف غالباً أقل من الموضحة. المخزون مش بيتأثر بفلاتر الفترة والفرع.", "alert")
    thr = st.slider("اعتبر الصنف 'قرب يخلص' لو كميته أقل من أو تساوي", 0, 30, 5)
    st_df = stock.copy()
    st_df["status"] = np.where(st_df.qty <= 0, "خلص", np.where(st_df.qty <= thr, "قرب يخلص", "تمام"))
    n_zero, n_low = int((st_df.qty <= 0).sum()), int(((st_df.qty > 0) & (st_df.qty <= thr)).sum())
    total_val = st_df.value.sum()
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi("عدد الأصناف", f"{len(st_df)}"), unsafe_allow_html=True)
    k2.markdown(kpi("أصناف خلصت", f"{n_zero}", warn=n_zero > 0), unsafe_allow_html=True)
    k3.markdown(kpi("أصناف قربت تخلص", f"{n_low}", warn=n_low > 0), unsafe_allow_html=True)
    k4.markdown(kpi("قيمة المخزون بسعر التكلفة", egp(total_val)), unsafe_allow_html=True)
    st.write("")
    i1, i2 = st.columns([2, 3])
    with i1:
        cnt = st_df.status.value_counts()
        order_s = ["تمام", "قرب يخلص", "خلص"]
        fig = go.Figure(go.Pie(labels=order_s, values=[cnt.get(s, 0) for s in order_s], hole=.55, sort=False,
                               marker=dict(colors=[PRIMARY, SECONDARY, ORANGE], line=dict(color="white", width=3)),
                               textinfo="value", textfont=dict(size=16, color="white")))
        fig.update_layout(title="حالة الأصناف", legend=dict(orientation="h", y=-0.1))
        show_chart(fig, key="stock_pie")
    with i2:
        tv = st_df.sort_values("value", ascending=False).head(top_n).iloc[::-1]
        fig = go.Figure(go.Bar(y=tv.name, x=tv.value, orientation="h", marker_color=PRIMARY,
                               text=[short_money(v) for v in tv.value], textposition="outside"))
        fig.update_layout(title=f"أكتر {top_n} أصناف فلوس واقفة في المخزون", height=380)
        show_chart(fig, key="stock_val")
    st.markdown("#### ⚠️ أصناف محتاجة تشتريها")
    alert_df = st_df[st_df.status != "تمام"].sort_values("qty")[["name", "qty", "costPrice", "status"]]
    alert_df.columns = ["الصنف", "الكمية", "سعر التكلفة", "الحالة"]
    if alert_df.empty:
        note("كل الأصناف كمياتها كويسة حسب الحد اللي اخترته.", "good")
    else:
        show_table(alert_df, height=300)

    # families in stock that never appear in sales
    sold_fam = set(items_all.family)
    fam_stock = stock.groupby("family").agg(value=("value", "sum"), products=("id", "size")).reset_index()
    dead = fam_stock[~fam_stock.family.isin(sold_fam)].sort_values("value", ascending=False)
    if not dead.empty:
        share_dead = dead.value.sum() / stock.value.sum()
        st.markdown("#### 🧊 أصناف في المخزون ومفيش ليها أي مبيعات مسجلة")
        note(f"فيه {len(dead)} مجموعة أصناف مفيش ليها ولا فاتورة، وقيمتها <b>{egp(dead.value.sum())}</b> "
             f"(حوالي {share_dead:.0%} من المخزون). ممكن تكون بتتباع بإسم تاني أو واقفة — يستاهل مراجعة.")
        d2 = dead.head(top_n).rename(columns={"family": "الصنف", "value": "قيمته في المخزون", "products": "عدد الأنواع"})
        d2["قيمته في المخزون"] = d2["قيمته في المخزون"].round(0).astype(int)
        show_table(d2, height=300)

# ============================================================================
# TAB 6 - Suppliers
# ============================================================================
with tabs[5]:
    st.markdown("### أداء الموردين")
    if pur.empty:
        note("مفيش مشتريات من موردين في الفترة المختارة.", "alert")
    else:
        sp = pur.groupby(["supplier_id", "supplier"]).agg(orders=("total", "size"), spend=("total", "sum"),
                                                           paid=("paid", "sum"), last=("date", "max")).reset_index()
        sp["share"] = sp.spend / sp.spend.sum()
        sp["avg_order"] = sp.spend / sp.orders
        sp["days_since"] = (pur.date.max() - sp["last"]).dt.days
        sp["ledger"] = sp.supplier_id.map(sup_ledger).fillna(0)
        sp["we_owe"] = -(sp.ledger - sp.spend + sp.paid)          # + means we still owe him
        sp = sp.sort_values("spend", ascending=False)
        total_spend = sp.spend.sum()
        v1, v2, v3, v4 = st.columns(4)
        v1.markdown(kpi("إجمالي المشتريات", egp(total_spend)), unsafe_allow_html=True)
        v2.markdown(kpi("عدد أوامر الشراء", f"{int(sp.orders.sum())}"), unsafe_allow_html=True)
        v3.markdown(kpi("موردين اتعاملنا معاهم", f"{len(sp)} من {len(suppliers)}"), unsafe_allow_html=True)
        v4.markdown(kpi("أكبر 3 موردين", f"{sp.share.head(3).sum():.0%}", "من إجمالي المشتريات"), unsafe_allow_html=True)
        st.write("")
        top_s = sp.head(top_n).iloc[::-1]
        fig = go.Figure()
        fig.add_bar(y=top_s.supplier, x=top_s.spend, orientation="h", name="قيمة المشتريات", marker_color=PRIMARY)
        fig.add_bar(y=top_s.supplier, x=top_s.paid, orientation="h", name="اللي اتدفع على الفواتير", marker_color=ORANGE)
        fig.update_layout(barmode="group", title=f"أعلى {top_n} موردين: المشتريات مقابل المدفوع على أوامر الشراء",
                          legend=dict(orientation="h", y=1.1), height=520)
        show_chart(fig, key="sup_bar")
        note(f"المدفوع المسجّل على أوامر الشراء نفسها بس <b>{sp.paid.sum() / total_spend:.1%}</b>. "
             "ممكن الدفع بيتسجل كتسوية على حساب المورد بدل ما يتربط بالأمر، فراجع الأرقام مع المحاسب.")
        mp = pur.groupby(pur.date.dt.to_period("M").astype(str)).total.sum()
        fig = go.Figure(go.Bar(x=mp.index, y=mp.values, marker_color=SECONDARY,
                               text=[short_money(v) for v in mp.values], textposition="outside"))
        fig.update_layout(title="المشتريات كل شهر (جنيه)")
        show_chart(fig, key="sup_month")
        t = sp[["supplier", "orders", "spend", "share", "avg_order", "days_since", "we_owe"]].copy()
        t.columns = ["المورد", "عدد الأوامر", "المشتريات", "نسبته", "متوسط الأمر", "آخر شراء من (يوم)", "المطلوب له (تقريبي)"]
        for c in ["المشتريات", "متوسط الأمر", "المطلوب له (تقريبي)"]:
            t[c] = t[c].round(0).astype(int)
        t["نسبته"] = (t["نسبته"] * 100).round(1).astype(str) + "%"
        show_table(t, height=330)
        note("«المطلوب له» = الرصيد المرحّل في حساب المورد + المشتريات - اللي اتدفع. الرقم تقريبي لأن الأرصدة المرحّلة "
             "اتسجلت يدوي وتتأكد منها مع صاحب المحل.")

# ============================================================================
# TAB 7 - Data quality (useful for the owner too)
# ============================================================================
with tabs[6]:
    st.markdown("### حاجات في الداتا محتاجة تتظبط")
    note("الجدول ده بيوضّح إيه اللي لو اتظبط في النظام هيخلي التقارير أدق بكتير.")
    n_all = len(inv_all)
    q = [
        ("فواتير من غير فرع", f"{int((inv_all.branch == 'غير محدد').sum())} من {n_all}",
         "اختار الفرع في كل فاتورة عشان نعرف كل فرع بيبيع كام."),
        ("بنود فواتير مش مربوطة بصنف من المخزون", f"{meta['n_manual']} من {meta['n_lines']} ({meta['n_manual'] / max(meta['n_lines'], 1):.0%})",
         "اختار الصنف من القايمة بدل ما تكتبه، عشان نعرف المخزون والربح لكل صنف."),
        ("أصناف سعر بيعها صفر في بيانات الأصناف", f"{meta['n_zero_price']} من {meta['n_products']}",
         "ادخل سعر البيع لكل صنف مرة واحدة."),
        ("فواتير اتسجلت بمبلغ بس من غير أصناف", f"{int(inv_all.amount_only.sum())}",
         "سجّل الأصناف عشان نحلل المبيعات."),
        ("فواتير اتلغت", f"{meta['n_cancelled']}", "مش محسوبة في اللوحة."),
        ("المخزون مش بينقص مع البيع", "كل الأصناف",
         "لو اتربطت الفواتير بالأصناف هيتحدث المخزون لوحده وتظهر تنبيهات النقص صح."),
    ]
    qd = pd.DataFrame(q, columns=["المشكلة", "العدد", "الحل المقترح"])
    show_table(qd)

st.markdown("---")
st.caption("لوحة أبو ستة • إعداد HVIA Data & AI Solutions • الأرقام مبنية على ملف النسخة الاحتياطية المرفوع.")

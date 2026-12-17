# 02 – Data Cleaning, Preprocessing & EDA (Abo Setta / أبو ستة)

**Supporting files:** `02_eda.py` (reproduces every number below: `python 02_eda.py backup.json`) and `02_EDA_charts.zip` (the 9 charts, in the brand colors).

**Data window:** invoice dates 2 Oct → 10 Dec 2026, but the system really started around 29 Oct, so we have **about 6 weeks of properly recorded sales**. Everything below should be read with that in mind.

> A quick word on money: all amounts are EGP. "Clean invoices" = the 393 non-cancelled invoices.

---

## 1. Data quality issues found

| # | Issue | How big | Why it matters |
|---|---|---|---|
| 1 | **Cancelled invoices** | 11 invoices, 60,964 EGP | Would inflate revenue (1,523,964 raw vs **1,463,000 clean**) |
| 2 | **Invoice lines not linked to products** | 2,010 of 2,010 lines (100%) | No product-level profit, no stock deduction |
| 3 | **Sale price = 0 in the product list** | 181 of 181 products | Product list can't be used for prices |
| 4 | **Cost price = 0 on invoice lines** | 100% of lines | Can't compute margin per sale |
| 5 | **Missing branch** | 179 clean invoices (45.5%) = 830,192 EGP (57% of revenue) | Branch comparison is weak |
| 6 | **Inconsistent dates**: entered after the invoice date | 80 invoices (27 by more than 7 days); 1 dated 16 days in the *future*; 17 dated before the system started | Trends in October are not reliable |
| 7 | **Recording gaps**: days with no invoices at all | 14, 16, 18, 19, 29 Nov (16–19 Nov are normal working days). Week of 16 Nov has only 4 invoices (6,250 EGP) vs ~430K–490K in the next two weeks | Looks like missing entries, not a closed shop |
| 8 | **Amount-only invoices** (no items) | 24 invoices, 102,570 EGP | Count in revenue, can't be used in product analysis |
| 9 | **Unpaid / partly paid** | 162 unpaid + 47 partial of 393; 1 overpaid | 881,718 EGP unpaid |
| 10 | **Messy item names** | 928 raw names → 886 after normalising → 326 "families" | Same product typed in many ways |
| 11 | **Junk lines** | 1 line named `الاجمالي` (10,000 EGP); 39 lines with names of ≤2 characters (`م`, `مم`…) | Noise |
| 12 | **Fractional / extreme quantities** | 29 lines with decimals (min 0.235); qty up to 1,500 | Units differ (meter / piece / kg) |
| 13 | **Duplicate names** | 0 exact duplicates (customers, products, importers). **9 near-duplicate products** after removing spaces (`توب 1سم` / `توب 1 سم` / `توب1سم`) with different costs | Stock split between look-alike products |
| 14 | **Cost outliers in the product list** | 4 products > 10,000 EGP (`ستان 4سم` 32,300…), median cost is only 180 | Distorts stock value |
| 15 | **Price vs cost not comparable** | When an invoice item name exactly matches a product (202 lines, 10%), the selling price is *lower* than the product cost in 120 lines. Median price/cost ratio = 0.62 | Units don't match, so margin is unreliable |
| 16 | **Stock never reduced by sales** | All 256 movements are purchase-type | Stock is overstated |
| 17 | **Ledger label mismatch** | 10 ledger rows labelled "importer" belong to real suppliers | Supplier balances are wrong if you filter by label |
| 18 | **Customer segment column** | "عادي" for all 44 customers | Useless, so I built my own segments |
| 19 | **Payment recorded on purchases** | Only 60,500 of 1,062,868 EGP (5.7%) | Supplier payments are probably recorded in the ledger instead |

## 2. Cleaning steps I applied (and why)

1. **Dropped cancelled invoices and purchases** from all analysis (kept in SQL with `status`). *Why:* they are not real sales.
2. **Used `invoice.date` (business date), not `createdAt`.** *Why:* many invoices were typed days later.
3. **Branch NULL → "غير محدد"** (unknown) instead of guessing. I checked that 40 of the 179 could be guessed from the same buyer's other invoices, but I did not do it automatically; it's risky and the client can fix it faster by asking.
4. **Normalised item names**: removed diacritics and tatweel, unified `أ/إ/آ → ا`, `ة → ه`, `ى → ي`, trimmed and collapsed spaces. *Why:* makes "ستان 2 سم" / "ستان 2سم" comparable (928 → 886 names).
5. **Created a "family" = first word of the name** (326 families). *Why:* since no line is linked to a product, this is the only rough category I could build. It is an approximation (e.g. `ستان` covers many sizes).
6. **Excluded junk lines** (`الاجمالي`, 1-2 letter names) from product rankings only. Their money still counts in revenue.
7. **Kept outliers** (invoices up to 74,529 EGP). They are real wholesale orders, not typos. I reported results with and without the biggest buyer instead of deleting them.
8. **Paid amount** = sum of the invoice payments, capped at the invoice total for "collected"; balance = total − paid, never below 0.
9. **Did not use product master prices/costs for margin**, because of issue 15. I report the problem instead of showing wrong profit.
10. **Supplier balances** use the ledger by party id (not by its label) – see issue 17.

## 3. Feature engineering

**Invoice level:** `month`, `week`, `weekday`, `items_count`, `discount_pct` (86 invoices have a discount, averaging 14.3% of subtotal), `paid_ratio`, `balance`, `pay_status` (paid / partial / unpaid), `entry_lag_days` (typed-in date − invoice date), `is_amount_only`.

**Buyer level (customer / importer):** `frequency` (invoices), `monetary` (total spent), `avg_ticket`, `first_purchase`, `last_purchase`, `recency_days` (to 11 Dec), `customer_lifetime_days` (last − first), `avg_gap_days`, `unpaid_amount`, plus the RFM scores and K-Means segment.

**Product level:** `family`, `median_selling_price` (from invoices, because the product list has none), `qty_sold`, `stock_qty`, `stock_value = qty × cost`, `stock_status` (out / low / ok), `has_sales` (family appears in invoices or not).

**Supplier level:** `orders`, `spend`, `share_of_spend`, `avg_order`, `paid_ratio_on_orders`, `days_since_last_purchase`, `ledger_balance`.

## 4. Exploratory Data Analysis

### 4.1 Sales overview
- **Revenue 1,463,000 EGP**, **393 invoices**, mean 3,723, **median 1,105** (the mean is 3× the median, so the data is very right-skewed).
- Percentiles: 25% = 375, 75% = 3,360, 90% = 8,334, 99% = 38,438, max 74,529.
- Using the IQR rule (upper fence 7,838 EGP), 44 invoices are "outliers" – and they make **63% of all revenue**. In this business the big invoices *are* the business.
- Median invoice has 3 lines (mean 5.4, max 40).
- Collected 581,283 EGP (40%); unpaid 881,718 EGP (60%).
- Payment methods (by number of payments): cash 229 (550,109 EGP), InstaPay 31 (42,529), wallet 5 (8,561).

### 4.2 Time trends
| Month | Invoices | Revenue | Avg invoice | Active buyers |
|---|---|---|---|---|
| Oct (partial) | 22 | 144,702 | 6,577 | 2 |
| Nov | 162 | 848,688 | 5,239 | 38 |
| Dec (1–10) | 209 | 469,611 | 2,247 | 75 |

December has more invoices and more buyers in 10 days than November had in 30, but smaller invoices, probably because more retail customers and small importers were entered. Weekly revenue: 155K, 168K, **6K** (gap), 490K, 433K, then 66K for the first 4 days of the partial week of 7 Dec.
- By weekday: **Tuesday is the best day by revenue (396K)**, Thursday has the most invoices (97) but lower value (245K), **Sunday is the weakest (73K)**.

### 4.3 Customers
- 87 buyers: 43 retail customers, 42 importers (wholesale), 2 suppliers who bought from the shop. Only 43 of the 44 customers in the list ever bought; 42 of the 76 importers did.
- **Importers = 81% of revenue** (1,190,968 EGP from 219 invoices, avg 5,438, median 1,587). Customers = 266,482 EGP (171 invoices, avg 1,558, median 835).
- **Top buyers:** شركة مسار الواردات (610,670 EGP, 35 invoices, 42% of revenue!), مروان حاتم السيوفي (159,675, 52 invoices – the top *retail* customer), مركز رواق الشرق (143,271), مركز أبعاد الميناء (72,950), شركة أبعاد الميناء (47,402).
- **Concentration:** top 1 = 42%, top 3 = 62%, top 5 = 71%, top 10 = 82%. Without the top buyer, revenue is 852,330 EGP.
- 29 buyers bought only once; 24 bought 5+ times; 67% are repeat buyers. Among repeat buyers the average gap between invoices is only ~2 days (the window is short).
- The biggest buyer also has **501,782 EGP unpaid** (82% of what they bought).

### 4.4 Branches
| Branch | Invoices | Revenue | Avg invoice | Unpaid |
|---|---|---|---|---|
| ابو ستة جملة (1) | 88 | 484,247 (33%) | 5,503 | 305,745 |
| ابو ستة جملة (2) | 63 | 84,875 (6%) | 1,347 | 14,542 |
| ابو ستة قطاعي | 63 | 63,687 (4%) | 1,011 | 32,986 |
| **غير محدد** | 179 | 830,192 (57%) | 4,638 | 528,445 |

Wholesale 1 is clearly the biggest *known* branch and sells almost only to importers. Wholesale 2 sells only to retail customers (no importer invoices at all, which is odd for a wholesale branch). The retail branch's average invoice (1,011) is the smallest, as expected. Because 57% of revenue has no branch, **this comparison is only indicative.**

### 4.5 Products (by family = first word)
Top families by revenue: لولي 107,520 (7.9%), استك 87,429, الماظ 75,040, توب 64,555, سلسله 59,695, جبير 52,407, جالون 50,515, ورد 49,693, كيس 48,766, فرو 48,210. The top 5 families are only 29% of revenue and the top 10 are 47%, so sales are **spread out** (unlike the customers). Most frequent by number of lines: لولي (71), ورد (56), شمع (53), عود (42). The single biggest line is a 19,047 EGP `جبير ترو شو`.

### 4.6 Purchases and suppliers
- 70 purchases (2 cancelled excluded) = **1,062,868 EGP**; average 15,184, median 7,740, 3.4 products per order. By month: Oct 412,885 (17 orders), Nov 642,689 (50), Dec only 7,294 (3 – the entries stop on 2 Dec).
- Used 18 of the 30 suppliers. Top: مؤسسة منارة السوق (228,060 = 21.5%), شركة مدار السوق (137,518), مؤسسة روافد الخامات (104,345). Top 3 = 44%, top 5 = 61%; HHI = 0.10 (moderately spread).
- 24 products were bought more than once, and for 17 of them the unit cost changed (median change 18%) – worth watching.
- Ledger: opening balances owed to suppliers are very large (about −4.6M EGP in 31 entries, partly settled by +1.3M), and importers owed +1.39M at the start. These were carried over by hand, so I treat them as "to be confirmed with the owner". The dashboard shows the estimated amount owed to the 18 suppliers used (~2.66M EGP).

### 4.7 Inventory health
- 181 products; **4 out of stock, 33 with ≤ 5 units, 67 with ≤ 10**. Stock value at cost **1,084,492 EGP** (≈ total purchases of 1,062,868, which confirms nothing was ever deducted).
- Top 10 products hold 22% of stock value. The biggest are the two `ستان` items with an odd cost (32,300 and 31,875 for 1 unit each).
- **38 of 92 product families have no sales on any invoice**, holding 347,072 EGP (32% of stock value). Either they are sold under other names, or this is dead stock.

### 4.8 Expenses
57 expenses, 90,445 EGP total, average 1,587 (min 125, max 7,630), all cash, mostly daily "مصروف محل" entries. As a very rough view, sales − purchases − expenses = ~310K EGP, but this is **not profit** (much of the sales is unpaid, purchases are mostly unpaid, no stock adjustment).

### 4.9 Segmentation preview
RFM + K-Means (k = 3, on log values) gives: **20 key accounts** (19 importers; median 6 invoices; 88% of revenue; 807K unpaid), **36 active retail customers** (all customers; bought yesterday; 7% of revenue) and **31 occasional buyers** (median 1 invoice; 5%). Details in `03_ML_Model_Justification.md`.

## 5. Visualizations (in `02_EDA_charts.zip`)

1. **01_monthly_revenue** – teal bars for revenue per month, orange line for invoice count. Shows November as the strongest month by value and December catching up in count. October is partial.
2. **02_weekly_revenue** – teal area line. A deep dip in the week of 16 Nov, then the highest weeks of the dataset (23 Nov, 30 Nov).
3. **03_branch_revenue** – horizontal bars; the cream bar is "unknown branch", the biggest bar, with wholesale 1 second.
4. **04_top_buyers** – top 10 buyers; the orange bar (شركة مسار) is longer than the next four combined.
5. **05_top_families** – top 10 product families; bars are fairly even, no single product dominates.
6. **06_invoice_distribution** – histogram of log10(invoice total) with the median in orange: a long right tail of big wholesale invoices.
7. **07_rfm_clusters** – scatter of recency vs total spend (log scale), bubbles sized by invoice count, colored by segment: three visible groups.
8. **08_suppliers** – top 10 suppliers: purchases in teal, payments recorded on the orders in orange (the orange is almost invisible).
9. **09_stock_value** – top 10 products by stock value.

## 6. Business insights (summary)
1. **Customer concentration is the biggest risk**: one importer is 42% of sales and owes 502K.
2. **Collection**: only 40% of billed value is collected. A simple weekly "who owes me" list will help more than any model.
3. **Branch tracking**: 57% of revenue has no branch, so branch decisions are blind right now.
4. **Stock numbers can't be trusted** until sales reduce stock; the "dead stock" figure (347K) needs a check on the shelves.
5. **Retail customers are loyal and frequent but small**: 36 customers, 2 invoices each, 1,960 EGP median; one of them (مروان حاتم) alone is 160K.
6. **Tuesday** is the best selling day, **Sunday** the weakest.
7. Data entry habits (product link, branch, prices, same-day entry) are the cheapest way to improve every future report.

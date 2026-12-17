"""
02_eda.py  - cleaning + feature engineering + EDA for Abo Setta
Prints the numbers I used in 02_Data_Cleaning_EDA.md and saves the charts.
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# ---------------- loader (reads the JSON backup into pandas tables) ----------------
import json, re, glob, sys

JSON = sys.argv[1] if len(sys.argv) > 1 else glob.glob('AboSetta*.json')[0]   # path of the backup file

def norm(s):
    s = str(s).strip().lower()
    s = re.sub('[\u064b-\u0652\u0640]', '', s)
    s = re.sub('[أإآ]', 'ا', s); s = s.replace('ى', 'ي').replace('ة', 'ه')
    return re.sub(r'\s+', ' ', s)

def load():
    d = json.load(open(JSON, encoding='utf-8'))
    S = d['stores']
    br = {b['id']: b['name'] for b in S['branches']}
    cust = {c['id']: c for c in S['customers']}
    sup = {s['id']: s for s in S['suppliers']}
    rows = []; items = []; pays = []
    for i in S['invoices']:
        paid = sum(p['amount'] for p in i['payments'])
        rows.append(dict(invoice_id=i['id'], number=i['number'], date=pd.to_datetime(i['date']),
            created=pd.to_datetime(i['createdAt']).tz_localize(None), ptype=i['accountPartyType'],
            party_id=i['customerId'], party=i['customerName'], branch=br.get(i['branchId'], 'غير محدد'),
            branch_raw=i['branchId'], rep=i['salesName'], subtotal=i['subtotal'], discount=i['discount'],
            total=i['total'], status=i['status'], amount_only=bool(i.get('amountOnly')), paid=paid,
            n_items=len(i['items']), n_pay=len(i['payments']), edited=bool(i['versions'])))
        for k, it in enumerate(i['items']):
            items.append(dict(invoice_id=i['id'], line=k, name=it['name'], qty=it['qty'], price=it['unitPrice'],
                              total=it['lineTotal'], cost=it['costPrice'], date=pd.to_datetime(i['date']),
                              status=i['status'], party=i['customerName'], ptype=i['accountPartyType']))
        for p in i['payments']:
            pays.append(dict(invoice_id=i['id'], amount=p['amount'], method=p['method']))
    inv = pd.DataFrame(rows); it = pd.DataFrame(items); pay = pd.DataFrame(pays)
    prod = pd.DataFrame(S['products'])
    bal = pd.DataFrame(S['inventoryBalances'])[['productId', 'qty']]
    pur_rows=[]; pit=[]
    for p in S['supplierPurchases']:
        pur_rows.append(dict(pid=p['id'], number=p['number'], supplier_id=p['supplierId'], supplier=p['supplierName'],
            date=pd.to_datetime(p['date']), total=p['total'], status=p.get('status','new'),
            paid=sum(x['amount'] for x in p['payments']), n_items=len(p['items'])))
        for x in p['items']:
            pit.append(dict(pid=p['id'], supplier_id=p['supplierId'], date=pd.to_datetime(p['date']), product_id=x['productId'],
                            name=x['name'], qty=x['qty'], unit_cost=x['unitCost'], total=x['lineTotal'], status=p.get('status','new')))
    pur = pd.DataFrame(pur_rows); puri = pd.DataFrame(pit)
    led = pd.DataFrame(S['ledger'])[['partyId','partyType','amount','kind','date']]
    exp = pd.DataFrame(S['expenses'])[['amount','reason','createdAt']]
    sups = pd.DataFrame(S['suppliers'])
    custs = pd.DataFrame(S['customers'])
    return dict(inv=inv, items=it, pay=pay, prod=prod, bal=bal, pur=pur, puri=puri, led=led, exp=exp,
                sups=sups, custs=custs, branches=br, raw=S)

# ---------------- analysis ----------------
PRIMARY, SECOND, LIGHT, ORANGE = '#007979', '#24B1B1', '#FFE2AF', '#E37434'
os.makedirs('charts', exist_ok=True)
plt.rcParams['font.family'] = 'DejaVu Sans'
def short(s, n=26):
    s = str(s)
    return s if len(s) <= n else s[:n].rsplit(' ', 1)[0] + '…'
def ar(s): return str(s)   # matplotlib 3.11 already handles Arabic shaping + RTL
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)

D = load()
inv, items, pur, puri, prod, bal = D['inv'], D['items'], D['pur'], D['puri'], D['prod'], D['bal']
led, sups, custs, exp = D['led'], D['sups'], D['custs'], D['exp']

print('=== 1. RAW COUNTS ===')
print('invoices', len(inv), '| cancelled', (inv.status=='cancelled').sum(), '| lines', len(items))

# ---------- cleaning ----------
ok = inv[inv.status != 'cancelled'].copy()
canc = inv[inv.status == 'cancelled']
print('cancelled value', canc.total.sum(), '| clean revenue', ok.total.sum(), '| raw revenue', inv.total.sum())
ok['lag_days'] = (ok.created.dt.normalize() - ok.date).dt.days
ok['month'] = ok.date.dt.to_period('M').astype(str)
ok['week'] = ok.date.dt.to_period('W-SUN').dt.start_time
ok['discount_pct'] = np.where(ok.subtotal > 0, ok.discount / ok.subtotal * 100, 0)
ok['paid_ratio'] = np.where(ok.total > 0, ok.paid / ok.total, 0).clip(0, 1.5)
ok['balance'] = (ok.total - ok.paid).clip(lower=0)   # overpaid invoice -> 0, not negative
ok['pay_status'] = np.select([ok.paid <= 0, ok.paid >= ok.total - 0.01], ['unpaid', 'paid'], 'partial')
print('\n=== 2. QUALITY FLAGS (clean invoices) ===')
print('blank branch', (ok.branch_raw=='').sum(), f"({(ok.branch_raw=='').mean():.1%})")
print('entered after invoice date: >0d', (ok.lag_days>0).sum(), '| >7d', (ok.lag_days>7).sum(), '| negative', (ok.lag_days<0).sum())
print('dated before system start (2026-10-29)', (ok.date<'2026-10-29').sum())
print('amount-only (no items)', ok.amount_only.sum(), 'value', ok[ok.amount_only].total.sum())
print('pay status', ok.pay_status.value_counts().to_dict())
print('overpaid', (ok.paid>ok.total+0.01).sum(), '| unpaid balance total', round(ok.balance.clip(lower=0).sum()))
print('invoices with discount', (ok.discount>0).sum(), '| avg discount % among them', round(ok[ok.discount>0].discount_pct.mean(),1))
print('edited invoices', ok.edited.sum())
print('rep counts', ok.rep.value_counts().to_dict())

# line items
it = items[items.status != 'cancelled'].copy()
it['key'] = it.name.map(norm)
it['family'] = it.key.str.split(' ').str[0]
junk = it[it.key.isin(['الاجمالي', 'اجمالي', 'المجموع', 'اجمالى'])]
print('\nlines named total/الاجمالي', len(junk), junk.total.sum())
print('lines with name <=2 chars', (it.name.str.strip().str.len()<=2).sum())
print('distinct raw names', it.name.nunique(), '| distinct normalized', it.key.nunique(), '| distinct families', it.family.nunique())
print('fractional qty lines', (it.qty%1!=0).sum(), '| cost=0 lines', (it.cost==0).sum(), '| lines', len(it))

# product master
prod['key'] = prod.name.map(norm); prod['key2'] = prod.key.str.replace(' ', '')
print('\nproducts', len(prod), '| salePrice==0', (prod.salePrice==0).sum(), '| near-dup names (space-insensitive)', prod.duplicated('key2', keep=False).sum())
print('cost describe', prod.costPrice.describe().round(1).to_dict())
print('products with cost > 10000:', prod[prod.costPrice>10000][['name','costPrice']].values.tolist())
pm = prod.drop_duplicates('key').set_index('key')
m = it.join(pm[['costPrice']], on='key', how='inner')
print('lines matching product master by exact normalized name', len(m), f'({len(m)/len(it):.1%})', '| price<cost', (m.price<m.costPrice).sum())
ratio = (m.price/m.costPrice); print('price/cost ratio median', round(ratio.median(),2), 'IQR', ratio.quantile([.25,.75]).round(2).tolist())

# ---------- EDA: overview ----------
print('\n=== 3. OVERVIEW ===')
print('revenue', ok.total.sum(), '| invoices', len(ok), '| mean', round(ok.total.mean()), '| median', ok.total.median())
print(ok.total.describe(percentiles=[.25,.5,.75,.9,.95,.99]).round(0).to_dict())
q1,q3 = ok.total.quantile([.25,.75]); fence = q3+1.5*(q3-q1)
print('IQR upper fence', round(fence), '| outlier invoices', (ok.total>fence).sum(), 'share of revenue', round(ok[ok.total>fence].total.sum()/ok.total.sum(),3))
print('items per invoice (non amount-only) mean/median', ok[~ok.amount_only].n_items.mean().round(2), ok[~ok.amount_only].n_items.median())
print('\nby month'); print(ok.groupby('month').agg(invoices=('total','size'), revenue=('total','sum'), avg=('total','mean'), parties=('party_id','nunique')).round(0))
print('\nby party type'); print(ok.groupby('ptype').agg(invoices=('total','size'), revenue=('total','sum'), avg=('total','mean'), med=('total','median'), parties=('party_id','nunique')).round(0))
print('\nby branch'); b = ok.groupby('branch').agg(invoices=('total','size'), revenue=('total','sum'), avg=('total','mean'), unpaid=('balance','sum')).round(0); b['share']=(b.revenue/b.revenue.sum()).round(3); print(b)
print('\nbranch x party type revenue'); print(ok.pivot_table(index='branch', columns='ptype', values='total', aggfunc='sum', fill_value=0).round(0))
print('\nby weekday'); print(ok.groupby(ok.date.dt.day_name()).total.agg(['size','sum']).round(0))
print('\nweekly'); wk = ok.groupby('week').agg(invoices=('total','size'), revenue=('total','sum')).round(0); print(wk)
print('\npayment methods'); print(D['pay'].groupby('method').amount.agg(['size','sum']))
print('collected', D['pay'][D['pay'].invoice_id.isin(ok.invoice_id)].amount.sum())

# ---------- top buyers / concentration ----------
buy = ok.groupby(['party_id','party','ptype']).agg(frequency=('total','size'), monetary=('total','sum'), first=('date','min'), last=('date','max'), unpaid=('balance','sum')).reset_index()
buy = buy.sort_values('monetary', ascending=False)
print('\n=== 4. BUYERS ===  n =', len(buy))
print(buy.head(10)[['party','ptype','frequency','monetary','unpaid']].round(0))
sh = buy.monetary/buy.monetary.sum()
print('top1 share', round(sh.iloc[0],3), 'top3', round(sh.iloc[:3].sum(),3), 'top5', round(sh.iloc[:5].sum(),3), 'top10', round(sh.iloc[:10].sum(),3))
print('buyers with 1 invoice', (buy.frequency==1).sum(), '| >=5 invoices', (buy.frequency>=5).sum())
print('customers (table) never bought', 44 - ok[ok.ptype=="customer"].party_id.nunique())
ex = buy.iloc[1:]
print('excluding top buyer: revenue', ex.monetary.sum().round(0))

# ---------- products ----------
print('\n=== 5. PRODUCTS (families = first word of the typed name) ===')
fam = it[~it.key.isin(['الاجمالي','اجمالي','المجموع'])].groupby('family').agg(revenue=('total','sum'), lines=('total','size'), qty=('qty','sum')).sort_values('revenue', ascending=False)
fam['share'] = fam.revenue/fam.revenue.sum()
print(fam.head(12).round(3)); print('top5 share', fam.revenue.head(5).sum()/fam.revenue.sum(), 'top10', fam.revenue.head(10).sum()/fam.revenue.sum())
topitems = it.groupby('key').agg(revenue=('total','sum'), lines=('total','size'), qty=('qty','sum'), med_price=('price','median')).sort_values('revenue', ascending=False)
print(topitems.head(10).round(1))
print('by lines frequency'); print(it.key.value_counts().head(8).to_dict())

# ---------- purchases / suppliers ----------
pu = pur[pur.status != 'cancelled'].copy()
print('\n=== 6. PURCHASES ===')
print('purchases', len(pu), 'total', pu.total.sum(), '| cancelled', (pur.status=='cancelled').sum(), pur[pur.status=='cancelled'].total.sum())
print('avg order', pu.total.mean().round(0), 'median', pu.total.median(), '| items/purchase mean', pu.n_items.mean().round(1))
print('by month', pu.groupby(pu.date.dt.to_period('M').astype(str)).total.agg(['size','sum']).to_dict())
sp = pu.groupby(['supplier_id','supplier']).agg(orders=('total','size'), spend=('total','sum'), paid=('paid','sum'), last=('date','max')).reset_index().sort_values('spend', ascending=False)
sp['share'] = sp.spend/sp.spend.sum(); print(sp.head(8).round(3)); print('suppliers used', len(sp), 'of 30 | top3 share', sp.share.head(3).sum().round(3), 'top5', sp.share.head(5).sum().round(3), 'HHI', round((sp.share**2).sum(),3))
sl = led[led.partyType=='supplier'].groupby('partyId').amount.sum()
sp['ledger'] = sp.supplier_id.map(sl).fillna(0); sp['net'] = sp.ledger - sp.spend + sp.paid
print('supplier net balance total (neg = we owe)', sp.net.sum().round(0), '| suppliers in ledger but not purchased', len(set(sl.index)-set(sp.supplier_id)))
print('purchase payments recorded', pu.paid.sum(), 'of', pu.total.sum())
pp = puri[puri.status!='cancelled'].groupby('product_id').agg(n_sup=('supplier_id','nunique'), cmin=('unit_cost','min'), cmax=('unit_cost','max'), n=('unit_cost','size'))
multi = pp[(pp.n>1)]; multi = multi.assign(spread=(multi.cmax-multi.cmin)/multi.cmin)
print('products bought more than once', len(multi), '| with price change', (multi.spread>0).sum(), '| median spread', multi[multi.spread>0].spread.median().round(2))
print('importers in system', (sups.type=='importer').sum(), '| active buyers among them', ok[ok.ptype=='importer'].party_id.nunique())

# ---------- inventory ----------
st = prod.merge(bal, left_on='id', right_on='productId', how='left')
st['value'] = st.qty*st.costPrice
print('\n=== 7. INVENTORY ===')
print('products', len(st), '| zero stock', (st.qty==0).sum(), '| <=5', (st.qty<=5).sum(), '| <=10', (st.qty<=10).sum(), '| total value', st.value.sum().round(0))
print('purchase total vs stock value:', pu.total.sum().round(0), st.value.sum().round(0))
print('qty describe', st.qty.describe().round(1).to_dict())
tv = st.sort_values('value', ascending=False); print(tv[['name','qty','costPrice','value']].head(8)); print('top10 value share', (tv.value.head(10).sum()/st.value.sum()).round(3))
print('movement types', [ (k,int(v)) for k,v in pd.Series([x['type'] for x in D['raw']['inventoryMovements']]).value_counts().items()])
st['family'] = st.key.str.split(' ').str[0]
fs = st.groupby('family').agg(stock_value=('value','sum'), products=('id','size')); fs['sales'] = fam.revenue.reindex(fs.index).fillna(0)
nosale = fs[(fs.sales==0)].sort_values('stock_value', ascending=False)
print('families in stock with NO sales in invoices:', len(nosale), 'of', len(fs), '| their stock value', nosale.stock_value.sum().round(0), f'({nosale.stock_value.sum()/fs.stock_value.sum():.1%})')
print(nosale.head(6))

# ---------- expenses ----------
print('\n=== 8. EXPENSES ===  total', exp.amount.sum(), 'n', len(exp), 'avg', exp.amount.mean().round(0))
print('max', exp.amount.max(), 'min', exp.amount.min())
print('sales(clean) minus purchases minus expenses (rough cash-ish view):', ok.total.sum()-pu.total.sum()-exp.amount.sum())

# ---------- RFM + clustering ----------
print('\n=== 9. RFM ===')
ref = ok.date.max() + pd.Timedelta(days=1); print('reference date', ref.date())
buy['recency'] = (ref - buy['last']).dt.days
buy['lifetime'] = (buy['last'] - buy['first']).dt.days
buy['avg_ticket'] = buy.monetary/buy.frequency
print(buy[['recency','frequency','monetary','lifetime','avg_ticket']].describe().round(1))
X = np.log1p(buy[['recency','frequency','monetary']].values); Xs = StandardScaler().fit_transform(X)
for k in range(2, 7):
    km = KMeans(n_clusters=k, n_init=20, random_state=42).fit(Xs)
    print('k', k, 'silhouette', round(silhouette_score(Xs, km.labels_),3), 'inertia', round(km.inertia_,1), 'sizes', np.bincount(km.labels_).tolist())
K = 3   # chosen with silhouette + bootstrap stability (see 03_ML_Model_Justification.md)
km = KMeans(n_clusters=K, n_init=20, random_state=42).fit(Xs); buy['cluster'] = km.labels_
cs = buy.groupby('cluster').agg(n=('party','size'), recency=('recency','median'), frequency=('frequency','median'), monetary=('monetary','median'), revenue=('monetary','sum'), unpaid=('unpaid','sum')).round(0)
cs['rev_share'] = (cs.revenue/cs.revenue.sum()).round(3); print(cs)
print(pd.crosstab(buy.cluster, buy.ptype))
# rule based
for c,lab in [('recency','R'),('frequency','F'),('monetary','M')]:
    buy[lab] = pd.qcut(buy[c].rank(method='first', ascending=(c!='recency')), 3, labels=[1,2,3]).astype(int)
    if c=='recency': buy[lab] = 4 - buy[lab]
buy['rfm_score'] = buy.R+buy.F+buy.M
print('rfm score dist', buy.rfm_score.value_counts().sort_index().to_dict())
# repeat rate
print('repeat buyers (>=2 invoices)', (buy.frequency>=2).sum(), f'({(buy.frequency>=2).mean():.0%})')
gap = ok.sort_values('date').groupby('party_id').date.apply(lambda s: s.diff().dt.days.dropna().mean())
print('avg days between purchases (repeat buyers)', gap.dropna().mean().round(1), 'median', gap.dropna().median())
print('active in last 14 days', (buy.recency<=14).sum(), '| not seen for 30+ days', (buy.recency>30).sum())
print('unpaid total by cluster'); print(cs.unpaid)
buy.to_pickle('buy.pkl')

# ---------- CHARTS ----------
def style(ax, title):
    ax.set_title(ar(title), fontsize=13, color=PRIMARY, fontweight='bold'); 
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y', alpha=.25)

mo = ok.groupby('month').agg(rev=('total','sum'), n=('total','size')).reset_index()
fig, ax = plt.subplots(figsize=(7,4));
ax.bar(mo.month, mo.rev/1000, color=[SECOND,PRIMARY,PRIMARY]); 
"==============================================================================="
ax2=ax.twinx(); ax2.plot(mo.month, mo.n, color=ORANGE, marker='o', lw=2.5); 
style(ax,'الإيراد الشهري (ألف جنيه) وعدد الفواتير'); 
ax.set_ylabel('EGP (000)'); ax2.set_ylabel('invoices', color=ORANGE);
fig.tight_layout();
fig.savefig('charts/01_monthly_revenue.png', dpi=130);
plt.close()
"==============================================================================="
fig, ax = plt.subplots(figsize=(8,4));
ax.plot(wk.index, wk.revenue/1000, color=PRIMARY, marker='o', lw=2.5);
ax.fill_between(wk.index, wk.revenue/1000, color=SECOND, alpha=.25);
style(ax,'الإيراد الأسبوعي (ألف جنيه)');
fig.autofmt_xdate(); fig.tight_layout();
fig.savefig('charts/02_weekly_revenue.png', dpi=130);
plt.close()
"==============================================================================="
bb = b.sort_values('revenue');
fig, ax = plt.subplots(figsize=(7,3.8));
ax.barh([ar(x) for x in bb.index], bb.revenue/1000, color=[LIGHT if 'محدد' in x else PRIMARY for x in bb.index], edgecolor=PRIMARY);
style(ax,'إيراد كل فرع (ألف جنيه)');
fig.tight_layout();
fig.savefig('charts/03_branch_revenue.png', dpi=130);
plt.close()
"==============================================================================="
t10 = buy.head(10).iloc[::-1];
fig, ax = plt.subplots(figsize=(8,4.5));
ax.barh([ar(short(x)) for x in t10.party], t10.monetary/1000, color=[ORANGE if i==9 else PRIMARY for i in range(10)]);
style(ax,'أعلى 10 عملاء (ألف جنيه)');
fig.tight_layout();
fig.savefig('charts/04_top_buyers.png', dpi=130);
plt.close()
"==============================================================================="
f10 = fam.head(10).iloc[::-1];
fig, ax = plt.subplots(figsize=(7,4.2));
ax.barh([ar(x) for x in f10.index], f10.revenue/1000, color=SECOND);
style(ax,'أعلى 10 أصناف (ألف جنيه)');
fig.tight_layout();
fig.savefig('charts/05_top_families.png', dpi=130);
plt.close()
"==============================================================================="
fig, ax = plt.subplots(figsize=(7,4));
ax.hist(np.log10(ok.total), bins=25, color=PRIMARY, edgecolor='white');
ax.axvline(np.log10(ok.total.median()), color=ORANGE, lw=2);
style(ax,'توزيع قيمة الفاتورة (مقياس log10)');
ax.set_xlabel('log10(EGP)  - orange = median');
fig.tight_layout();
fig.savefig('charts/06_invoice_distribution.png', dpi=130);
plt.close()
cols = [PRIMARY, ORANGE, SECOND];
fig, ax = plt.subplots(figsize=(7,4.5))
for c in range(K):
    s = buy[buy.cluster==c]
    ax.scatter(s.recency, s.monetary/1000, s=40+s.frequency*10, color=cols[c], alpha=.8, label=f'cluster {c}', edgecolor='white')
ax.set_yscale('log');
style(ax,'العملاء حسب آخر شراء والقيمة');
ax.set_xlabel('recency (days)');
ax.set_ylabel('monetary (EGP 000, log)');
ax.legend();
fig.tight_layout();
fig.savefig('charts/07_rfm_clusters.png', dpi=130);
plt.close()
s10 = sp.head(10).iloc[::-1];
fig, ax = plt.subplots(figsize=(8,4.3));
ax.barh([ar(short(x)) for x in s10.supplier], s10.spend/1000, color=PRIMARY);
ax.barh([ar(short(x)) for x in s10.supplier], s10.paid/1000, color=ORANGE);
style(ax,'أعلى 10 موردين: المشتريات (أخضر) والمدفوع (برتقالي)');
fig.tight_layout();
fig.savefig('charts/08_suppliers.png', dpi=130);
plt.close()
"==============================================================================="
v10 = tv.head(10).iloc[::-1]; 
fig, ax = plt.subplots(figsize=(8,4.3));
ax.barh([ar(short(x)) for x in v10.name], v10.value/1000, color=SECOND);
style(ax,'أعلى 10 منتجات في قيمة المخزون (ألف جنيه)');
fig.tight_layout();
fig.savefig('charts/09_stock_value.png', dpi=130);
plt.close()
"==============================================================================="
print('\ncharts saved:', sorted(os.listdir('charts')))

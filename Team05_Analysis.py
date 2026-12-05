# %% [markdown]
# # First Order Delivery Experience and Repeat Purchasing
# CISC7204 Class B Team 05. Executed work-in-progress deliverable, 7 November 2026.
#
# This notebook implements the submitted proposal: data audit, a day-14 landmark,
# 180-day repeat prediction, uncertainty, sensitivity analysis and a separate UCI
# purchasing benchmark. The supplied proposal contains conflicting order rules.
# Both definitions are reproduced below. Primary analysis follows its explicit
# delivered-order wording unless TEAM05_ORDER_RULE is set to placed.
# No dataset non-repurchase label establishes permanent customer churn.

# %%
from pathlib import Path
import os, json, hashlib, platform, sys, warnings, zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
from sklearn import __version__ as sklearn_version
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score, brier_score_loss,
    precision_recall_curve, precision_score, recall_score, f1_score, confusion_matrix)
from sklearn.calibration import calibration_curve
from sklearn.base import clone

SEED = 42
rng = np.random.default_rng(SEED)
roots = [Path.cwd(), *Path.cwd().parents]
PROJECT = next((r for r in roots if (r/'inputs/Data Collector_WANGCUI _ LU YINHAI').exists()), None)
DATA = Path(os.environ['TEAM05_DATA']) if 'TEAM05_DATA' in os.environ else PROJECT/'inputs/Data Collector_WANGCUI _ LU YINHAI'
OUT = Path(os.environ.get('TEAM05_OUTPUT', str(Path.cwd()/'results')))
OUT.mkdir(parents=True, exist_ok=True)
FIG = OUT/'figures'; FIG.mkdir(exist_ok=True)
PRIMARY_RULE = os.environ.get('TEAM05_ORDER_RULE', 'delivered')
assert PRIMARY_RULE in ['delivered','placed']
CUTOFF = pd.Timestamp('2018-08-31 23:59:59')
TEAL, NAVY = '#00B196', '#313E67'
plt.rcParams.update({'figure.dpi':110,'savefig.dpi':180,'font.size':11,
    'axes.spines.top':False,'axes.spines.right':False,'axes.prop_cycle':plt.cycler(color=[TEAL,NAVY,'#678DB2','#AA6B50'])})

def savefig(name):
    plt.savefig(FIG/name,bbox_inches='tight'); plt.show(); plt.close()

def savecsv(frame,name):
    frame.to_csv(OUT/name,index=False)

versions = {'python':platform.python_version(),'pandas':pd.__version__,
            'numpy':np.__version__,'scikit-learn':sklearn_version}
print('Primary order rule:', PRIMARY_RULE)
print('Runtime:',versions)
print('Input:', DATA)
print('Outputs:', OUT)

# %% [markdown]
# ## 1 Source audit and delay reconciliation
# Read supplied tables without modifying them. The Boolean lateness flag uses
# original timestamps, because rounding signed day differences to two decimals
# can convert a short positive delay into 0.00. Missing payments imply unknown
# voucher use. They must not become an observed absence of voucher payment.

# %%
orders = pd.read_csv(DATA/'cleaned_orders_features.csv')
customers = pd.read_csv(DATA/'cleaned_customer_features.csv')
raw = pd.read_csv(DATA/'olist_ecommerce/olist_orders_dataset.csv')
mapping = pd.read_csv(DATA/'olist_ecommerce/olist_customers_dataset.csv')
reviews = pd.read_csv(DATA/'olist_ecommerce/olist_order_reviews_dataset.csv')
for col in [c for c in raw if c.endswith('_timestamp') or c.endswith('_date') or c=='order_approved_at']:
    raw[col] = pd.to_datetime(raw[col],errors='coerce')
raw = raw.merge(mapping[['customer_id','customer_unique_id']],on='customer_id',validate='many_to_one')
exact = raw.set_index('order_id')
for col in ['order_purchase_timestamp','order_delivered_customer_date','order_estimated_delivery_date']:
    orders[col]=orders.order_id.map(exact[col])
orders['exact_delivery_days']=(orders.order_delivered_customer_date-orders.order_purchase_timestamp).dt.total_seconds()/86400
orders['exact_delay_days']=(orders.order_delivered_customer_date-orders.order_estimated_delivery_date).dt.total_seconds()/86400
rounded_mismatches=orders.loc[orders.is_delayed.ne(orders.delivery_delay_days.gt(0).astype(int)),
    ['order_id','delivery_delay_days','is_delayed','exact_delay_days']].copy()
savecsv(rounded_mismatches,'delay_rounding_reconciliation.csv')
checks={
 'unique_order_key':orders.order_id.is_unique,
 'unique_customer_key':customers.customer_unique_id.is_unique,
 'delivered_index_orders':orders.order_status.eq('delivered').all(),
 'valid_index_timestamps':orders[['order_purchase_timestamp','order_delivered_customer_date']].notna().all().all(),
 'nonnegative_delivery_duration':orders.exact_delivery_days.ge(0).all(),
 'review_range':orders.review_score.dropna().isin([1,2,3,4,5]).all(),
 'voucher_range':orders.voucher_payment_share.dropna().between(0,1).all(),
 'customer_order_counts_reconcile':customers.desc_order_count_total.sum()==len(orders),
 'customer_sets_reconcile':set(customers.customer_unique_id)==set(orders.customer_unique_id),
 'exact_lateness_matches_supplied_flag':orders.exact_delay_days.gt(0).astype(int).eq(orders.is_delayed).all(),
}
assert all(checks.values())
print('Raw orders:',len(raw),'clean orders:',len(orders),'customers:',len(customers))
print('Rounded-delay versus Boolean disagreements:',len(rounded_mismatches))
print('All original flags agree with exact timestamp differences:',checks['exact_lateness_matches_supplied_flag'])
display(rounded_mismatches)
savecsv(orders.isna().sum().rename_axis('field').reset_index(name='missing'),'order_missingness.csv')
savecsv(customers.isna().sum().rename_axis('field').reset_index(name='missing'),'customer_missingness.csv')
source_hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted((DATA/'olist_ecommerce').glob('*.csv'))}

# %% [markdown]
# ## 2 Frozen cohort specification and reconciliation of the 48-customer gap
# Index order: first observed delivered order with valid timestamps.
# Landmark: index delivery plus 14 days. Exclude a customer with any other eligible
# order at or before the landmark, including orders before the index purchase.
# Follow-up is (landmark, landmark + 180 days], fully observed before the endpoint.
#
# `delivered` requires delivered status and valid purchase/delivery timestamps.
# `placed` counts orders with status other than canceled or unavailable.
# Both rules use the final recorded status, which is a retrospective limitation.
# The supplied 48,594 / 769 figures reproduce the placed rule. The proposal's
# prose says delivered. This discrepancy is reported, not silently reconciled.

# %%
index = (orders.sort_values(['customer_unique_id','order_purchase_timestamp','order_id'])
    .drop_duplicates('customer_unique_id').copy())
index['landmark']=index.order_delivered_customer_date+pd.Timedelta(days=14)

def cohort(rule='delivered',cutoff=CUTOFF):
    b=index.copy()
    valid=raw.order_purchase_timestamp.notna()
    if rule=='delivered':
        valid &= raw.order_status.eq('delivered') & raw.order_delivered_customer_date.notna()
        valid &= raw.order_delivered_customer_date.ge(raw.order_purchase_timestamp)
    else:
        valid &= ~raw.order_status.isin(['canceled','unavailable'])
    e=raw[valid & raw.order_purchase_timestamp.le(cutoff)][['order_id','customer_unique_id','order_purchase_timestamp']]
    e=e.merge(b[['order_id','customer_unique_id','landmark']].rename(columns={'order_id':'index_order_id'}),on='customer_unique_id',validate='many_to_one')
    e=e[e.order_id.ne(e.index_order_id)].copy()
    pre_ids=set(e.loc[e.order_purchase_timestamp.le(e.landmark),'customer_unique_id'])
    b['full_window']=b.landmark.add(pd.Timedelta(days=180)).le(cutoff)
    b['prior_order']=b.customer_unique_id.isin(pre_ids)
    b['included']=b.full_window & ~b.prior_order
    b['reason']=np.select([~b.full_window,b.prior_order],['insufficient_follow_up','other_order_by_landmark'],default='included')
    e['days']=(e.order_purchase_timestamp-e.landmark).dt.total_seconds()/86400
    for h in [90,180]:
        n=e[e.days.gt(0)&e.days.le(h)].groupby('customer_unique_id').size()
        b[f'future_count_{h}d']=b.customer_unique_id.map(n).fillna(0).astype(int)
        b[f'repeat_{h}d']=b[f'future_count_{h}d'].gt(0).astype(int)
    b['nonrepeat_180d']=1-b.repeat_180d
    return b[b.included].copy(),b

cohorts={}; flow={}; rule_rows=[]
for rule in ['placed','delivered']:
    cohorts[rule],flow[rule]=cohort(rule)
    b=cohorts[rule]
    rule_rows.append({'rule':rule,'customers':len(b),'repeat_180d':int(b.repeat_180d.sum()),'repeat_rate':b.repeat_180d.mean()})
rule_table=pd.DataFrame(rule_rows);savecsv(rule_table,'cohort_rule_reconciliation.csv');display(rule_table)
assert (len(cohorts['placed']),int(cohorts['placed'].repeat_180d.sum()))==(48594,769)
diff=sorted(set(cohorts['delivered'].customer_unique_id)-set(cohorts['placed'].customer_unique_id))
savecsv(pd.DataFrame({'customer_unique_id':diff}),'48_customer_rule_difference.csv')
print('Customers admitted under delivered but excluded under placed:',len(diff))

# Independent algorithmic count check from raw rows. This is not second-person sign-off.
def independent_count(rule):
    allowed=raw[raw.order_purchase_timestamp.le(CUTOFF)].copy()
    if rule=='delivered':
        allowed=allowed[allowed.order_status.eq('delivered') & allowed.order_delivered_customer_date.notna()
            & allowed.order_delivered_customer_date.ge(allowed.order_purchase_timestamp)]
    else:allowed=allowed[~allowed.order_status.isin(['canceled','unavailable'])]
    histories={k:list(zip(g.order_id,g.order_purchase_timestamp)) for k,g in allowed.groupby('customer_unique_id')}
    n=k=0
    for row in index.itertuples():
        if row.landmark+pd.Timedelta(days=180)>CUTOFF:continue
        events=[ts for oid,ts in histories.get(row.customer_unique_id,[]) if oid!=row.order_id]
        if any(ts<=row.landmark for ts in events):continue
        n+=1;k+=int(any(ts<=row.landmark+pd.Timedelta(days=180) for ts in events))
    return n,k
for rule in ['placed','delivered']:
    rep=independent_count(rule)
    assert rep==(len(cohorts[rule]),int(cohorts[rule].repeat_180d.sum()))
checks['independent_algorithmic_cohort_replication']=True
print('Independent algorithm agrees for both definitions. Human peer review remains required.')

# %% [markdown]
# ## 3 Information available by the landmark
# Use only the latest submitted review at or before day 14. Derive delivery
# measures from original timestamps. Keep absent payment and absent review
# explicit. Do not use global winsorised features or lifetime `desc_` aggregates.

# %%
reviews['review_answer_timestamp']=pd.to_datetime(reviews.review_answer_timestamp,errors='coerce')
def features(b):
    x=b[['customer_unique_id','order_id','order_purchase_timestamp','landmark','customer_state','main_category',
         'exact_delivery_days','exact_delay_days','total_payment','item_count','freight_ratio',
         'voucher_payment_share','has_voucher','repeat_180d','repeat_90d','future_count_180d']].copy()
    r=reviews.merge(x[['order_id','landmark']],on='order_id',validate='many_to_one')
    r=r[r.review_answer_timestamp.le(r.landmark)]
    r=r.sort_values(['order_id','review_answer_timestamp','review_id']).drop_duplicates('order_id',keep='last')
    x['review_score']=x.order_id.map(r.set_index('order_id').review_score)
    x['has_review']=x.review_score.notna().astype(int)
    x['is_delayed']=x.exact_delay_days.gt(0).astype(int)
    x.loc[x.total_payment.isna(),['voucher_payment_share','has_voucher']]=np.nan
    x['calendar_month']=x.landmark.dt.month.astype(str)
    x['calendar_index']=(x.landmark-pd.Timestamp('2016-01-01')).dt.total_seconds()/86400
    return x.sort_values(['landmark','customer_unique_id']).reset_index(drop=True)
df=features(cohorts[PRIMARY_RULE])
savecsv(df,'analysis_cohort.csv')
f=flow[PRIMARY_RULE].copy();f['index_month']=f.order_purchase_timestamp.dt.to_period('M').astype(str)
flow_month=f.groupby(['index_month','reason']).size().unstack(fill_value=0).reset_index()
savecsv(flow_month,'cohort_exclusions_by_month.csv');display(f.reason.value_counts().to_frame('customers'))
print('Primary cohort:',len(df),'repeat customers:',int(df.repeat_180d.sum()),'rate:',f'{df.repeat_180d.mean():.3%}')
print('Review missing at landmark:',int(df.review_score.isna().sum()))
assert df.customer_unique_id.is_unique
assert df.landmark.add(pd.Timedelta(days=180)).le(CUTOFF).all()
checks['unique_modelling_customers']=True
checks['full_follow_up']=True

# %% [markdown]
# ## 4 Exploratory outputs with sample sizes and uncertainty
# All rate comparisons below are unadjusted associations. Wilson intervals
# describe individual group proportions and do not replace a contrast test.

# %%
def wilson(k,n):
    z=1.959963984540054;p=k/n;den=1+z*z/n
    mid=(p+z*z/(2*n))/den;half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return mid-half,mid+half
rate_rows=[]
for col in ['is_delayed','has_voucher','review_score']:
    for label,g in df.groupby(col,dropna=False):
        n=len(g);k=int(g.repeat_180d.sum());lo,hi=wilson(k,n)
        rate_rows.append(dict(variable=col,group=str(label),n=n,repeat=k,rate=k/n,ci_low=lo,ci_high=hi))
rates=pd.DataFrame(rate_rows);savecsv(rates,'group_rates_wilson.csv');display(rates)

fig,ax=plt.subplots(1,2,figsize=(11,3.8),layout='constrained')
ax[0].hist(orders.exact_delivery_days.clip(upper=80),bins=40,color=TEAL)
ax[0].set(xlabel='Purchase to delivery (days, values above 80 grouped)',ylabel='Delivered orders',title=f'Full delivered population, n={len(orders):,}')
ax[1].boxplot([df.loc[df.review_score.eq(k),'exact_delay_days'] for k in range(1,6)],tick_labels=range(1,6),showfliers=False)
ax[1].axhline(0,color=NAVY,lw=.8);ax[1].set(xlabel='Review score available by day 14',ylabel='Actual minus estimated delivery (days)',title=f'Landmark cohort, n={len(df):,}')
savefig('01_delivery_and_reviews.png')
fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
for ax,col,title in zip(axes,['is_delayed','has_voucher','review_score'],['First delivery lateness','Voucher payment use','Review score by landmark']):
    z=rates[rates.variable.eq(col)].copy()
    if col=='has_voucher':
        z=z[z.group.ne('nan')]
        title+='\nMissing voucher use n=1 retained in table'
    y=z.rate.to_numpy()*100
    labels=[str(x).replace('.0','').replace('nan','Missing') for x in z.group]
    if col=='is_delayed':labels=['On time','Late']
    if col=='has_voucher':labels=[{'0':'No','1':'Yes','Missing':'Missing'}.get(t,t) for t in labels]
    ax.errorbar(range(len(z)),y,yerr=np.vstack([y-z.ci_low.to_numpy()*100,z.ci_high.to_numpy()*100-y]),fmt='o',capsize=4,color=NAVY)
    labels=[f'{label}\nn={int(n):,}' for label,n in zip(labels,z.n)]
    ax.set_xticks(range(len(z)),labels,rotation=0);ax.set(title=title,ylabel='180-day repeat (%)');ax.set_ylim(0,max(4,max(z.ci_high)*100+.2))
    if col=='review_score':ax.tick_params(axis='x',labelsize=8)
fig.suptitle(f'Landmark cohort n={len(df):,}. Follow-up 180 days. Wilson 95% intervals.',fontsize=12)
savefig('02_group_repeat_rates.png')
plot=flow_month.set_index('index_month').rename(columns={'included':'Included','insufficient_follow_up':'Incomplete follow-up','other_order_by_landmark':'Other order by landmark'})
plot.plot.bar(stacked=True,figsize=(11,3.6),color=[TEAL,'#BAC5CD',NAVY],width=.8)
plt.xlabel('Index purchase month');plt.ylabel('Customers');plt.title('Cohort coverage and incomplete follow-up');plt.legend(fontsize=8)
savefig('03_cohort_coverage.png')

# %% [markdown]
# ## 5 Chronological partitions and predictor allowlist
# The final proposal leaves the split proportions incomplete in one paragraph.
# We use its prior planned 60/20/20 chronological split, keeping timestamp ties
# together, and save customer IDs and date ranges. This is a retrospective holdout.
# It does not simulate historical model deployment with a 180-day label-maturity gap.

# %%
t1=df.landmark.iloc[int(len(df)*.60)];t2=df.landmark.iloc[int(len(df)*.80)]
df['split']=np.select([df.landmark.lt(t1),df.landmark.lt(t2)],['train','validation'],default='test')
control_num=['total_payment','item_count','freight_ratio','calendar_index']
control_cat=['customer_state','main_category','calendar_month']
experience_num=['exact_delivery_days','exact_delay_days','is_delayed','voucher_payment_share','has_voucher','review_score','has_review']
numeric=control_num+experience_num;categorical=control_cat
ALLOWLIST=numeric+categorical
assert not set(ALLOWLIST)&{'customer_unique_id','order_id','repeat_180d','repeat_90d','future_count_180d'}
assert not any(k.startswith('desc_') for k in ALLOWLIST)
checks['predictor_allowlist_excludes_outcomes']=True
splits=df.groupby('split').agg(n=('customer_unique_id','size'),positive=('repeat_180d','sum'),start=('landmark','min'),end=('landmark','max')).reindex(['train','validation','test'])
savecsv(splits.reset_index(),'split_summary.csv');display(splits)
savecsv(df[['customer_unique_id','landmark','split']],'customer_splits.csv')
train=df[df.split.eq('train')];val=df[df.split.eq('validation')];test=df[df.split.eq('test')]
assert train.landmark.max()<val.landmark.min()<test.landmark.min()

def preprocess(nums=numeric,cats=categorical):
    return ColumnTransformer([
        ('numeric',Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True)),('scale',StandardScaler())]),nums),
        ('categorical',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore'))]),cats)])
def make_model(kind,param,control=False,no_review=False):
    nums=control_num if control else numeric
    if no_review:nums=[n for n in nums if n not in ['review_score','has_review']]
    estimator=LogisticRegression(C=param,max_iter=1500,random_state=SEED) if kind=='logistic' else RandomForestClassifier(
        n_estimators=180,max_depth=param,min_samples_leaf=35,max_features=.8,random_state=SEED,n_jobs=2)
    return Pipeline([('preprocess',preprocess(nums,control_cat)),('model',estimator)])

# %% [markdown]
# ## 6 Validation-only model selection
# Compare the constant-prevalence dummy, control-only logistic regression, full
# logistic regression and full random forest. Select C or depth on validation AP.
# Select a decision threshold by validation F1. Neither uses test labels.
# Unweighted models preserve probability interpretation for the initial comparison.

# %%
selected={}; search=[]; threshold={}
for name,kind,params,control in [('Controls','logistic',[.1,1.0],True),
        ('Logistic','logistic',[.1,1.0],False),('Random forest','forest',[8,None],False)]:
    candidates=[]
    for parameter in params:
        model=make_model(kind,parameter,control=control)
        model.fit(train[ALLOWLIST],train.repeat_180d)
        prob=model.predict_proba(val[ALLOWLIST])[:,1]
        ap=average_precision_score(val.repeat_180d,prob)
        search.append(dict(model=name,parameter=str(parameter),validation_ap=ap))
        candidates.append((ap,model,prob,parameter))
    ap,model,prob,parameter=max(candidates,key=lambda v:v[0]);selected[name]=model
    precision,recall,th=precision_recall_curve(val.repeat_180d,prob)
    f=2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-12)
    threshold[name]=float(th[np.argmax(f)])
dummy=DummyClassifier(strategy='prior').fit(train[ALLOWLIST],train.repeat_180d)
selected={'Dummy':dummy,**selected};threshold['Dummy']=.5
selection=pd.DataFrame(search);savecsv(selection,'validation_search.csv');display(selection)
final_name=max(['Logistic','Random forest'],key=lambda name:average_precision_score(val.repeat_180d,selected[name].predict_proba(val[ALLOWLIST])[:,1]))
print('Model selected using validation AP:',final_name)
print('Threshold selected from validation F1:',threshold[final_name])

# %% [markdown]
# ## 7 Held-out metrics and month-block uncertainty
# Test customers retain their natural class balance. AP is average_precision_score,
# not trapezoidal PR area. Resample whole calendar months with replacement 500
# times, using the same sampled rows for paired model differences. With few test
# months these intervals have limited resolution. They do not establish causality.

# %%
predictions={name:m.predict_proba(test[ALLOWLIST])[:,1] for name,m in selected.items()}
metric_rows=[]
for name,prob in predictions.items():
    yhat=prob>=threshold[name];y=test.repeat_180d
    metric_rows.append(dict(model=name,n=len(y),positive=int(y.sum()),prevalence=y.mean(),
        average_precision=average_precision_score(y,prob),roc_auc=roc_auc_score(y,prob),
        brier=brier_score_loss(y,prob),precision=precision_score(y,yhat,zero_division=0),
        recall=recall_score(y,yhat,zero_division=0),f1=f1_score(y,yhat,zero_division=0),threshold=threshold[name]))
metrics=pd.DataFrame(metric_rows);savecsv(metrics,'test_metrics.csv');display(metrics)
month=test.landmark.dt.to_period('M').astype(str).to_numpy();blocks=np.unique(month)
bootstrap={name:[] for name in selected};deltas=[];y=test.repeat_180d.to_numpy();brng=np.random.default_rng(SEED)
for _ in range(500):
    chosen=brng.choice(blocks,size=len(blocks),replace=True)
    ii=np.concatenate([np.flatnonzero(month==b) for b in chosen])
    if np.unique(y[ii]).size<2:continue
    aps={name:average_precision_score(y[ii],prob[ii]) for name,prob in predictions.items()}
    for name,value in aps.items():bootstrap[name].append(value)
    deltas.append(aps[final_name]-aps['Controls'])
intervals=pd.DataFrame([{'model':name,'ap_low':np.quantile(v,.025),'ap_high':np.quantile(v,.975),'replicates':len(v),'month_blocks':len(blocks)} for name,v in bootstrap.items()])
savecsv(intervals,'test_ap_month_block_intervals.csv');display(intervals)
delta_interval=np.quantile(deltas,[.025,.975])
print('Selected model minus controls AP interval:',delta_interval,'test month blocks:',list(blocks))
cm=confusion_matrix(y,predictions[final_name]>=threshold[final_name],labels=[0,1])
savecsv(pd.DataFrame(cm,index=['Actual no repeat','Actual repeat'],columns=['Predicted no repeat','Predicted repeat']).reset_index(),'selected_confusion_matrix.csv')
savecsv(pd.DataFrame({'customer_unique_id':test.customer_unique_id,'landmark':test.landmark,'observed_repeat':y,**predictions}),'test_predictions.csv')

# %%
fig,ax=plt.subplots(figsize=(7.5,4.5),layout='constrained')
for name in ['Controls','Logistic','Random forest']:
    pr,re,_=precision_recall_curve(y,predictions[name]);ax.plot(re,pr,label=f'{name} AP={average_precision_score(y,predictions[name]):.4f}')
ax.axhline(y.mean(),color='gray',ls='--',label=f'Test prevalence={y.mean():.4f}')
ax.set(xlabel='Recall of repeat purchasers',ylabel='Precision',title=f'Test precision-recall curves, n={len(test):,}, repeat={int(y.sum())}')
ax.set_ylim(0,1);ax.legend(fontsize=9);savefig('04_precision_recall.png')
fig,ax=plt.subplots(figsize=(7.5,4),layout='constrained')
for name in ['Controls','Logistic','Random forest']:
    observed,predicted=calibration_curve(y,predictions[name],n_bins=8,strategy='quantile')
    ax.plot(predicted,observed,'o-',label=name)
ax.plot([0,.08],[0,.08],ls='--',color='gray');ax.set(xlabel='Mean predicted probability',ylabel='Observed repeat fraction',title='Test calibration with quantile bins');ax.legend();savefig('05_calibration.png')
fig,ax=plt.subplots(figsize=(7.5,3.8),layout='constrained')
z=metrics.merge(intervals,on='model');x=np.arange(len(z));ap=z.average_precision.to_numpy()
ax.bar(x,ap,color=[NAVY,'#678DB2',TEAL,'#43536A'])
ax.errorbar(x,ap,yerr=np.vstack([np.maximum(0,ap-z.ap_low),np.maximum(0,z.ap_high-ap)]),fmt='none',ecolor='black',capsize=4)
ax.set_xticks(x,z.model);ax.axhline(y.mean(),ls='--',color='gray');ax.set(ylabel='Average precision',title='Test AP with 95% month-block bootstrap intervals');savefig('06_model_average_precision.png')

# %% [markdown]
# ## 8 Interpretation and sensitivity analysis
# Permute experience groups in validation data only. Association and predictive
# importance do not identify treatment effects. Report a 90-day sensitivity using
# the same cohort and date splits, a review-free model, and both order definitions
# and observation endpoints. Alternative cohort definitions are descriptive
# sensitivities rather than repeated opportunities to choose a model on test data.

# %%
best=selected[final_name]
base_ap=average_precision_score(val.repeat_180d,best.predict_proba(val[ALLOWLIST])[:,1])
importance=[]
for group,columns in {'Delivery':['exact_delivery_days','exact_delay_days','is_delayed'],
    'Voucher':['voucher_payment_share','has_voucher'],'Review':['review_score','has_review']}.items():
    scores=[]
    for rep in range(5):
        xv=val[ALLOWLIST].copy();ix=np.random.default_rng(SEED+rep).permutation(len(xv))
        xv[columns]=xv[columns].iloc[ix].to_numpy()
        scores.append(base_ap-average_precision_score(val.repeat_180d,best.predict_proba(xv)[:,1]))
    importance.append(dict(group=group,validation_ap_drop=np.mean(scores),permutation_sd=np.std(scores)))
importance=pd.DataFrame(importance);savecsv(importance,'validation_group_importance.csv');display(importance)
sens=[]
for rule in ['placed','delivered']:
    for cutoff in [CUTOFF,raw.order_purchase_timestamp.max()]:
        b,_=cohort(rule,cutoff)
        sens.append(dict(order_rule=rule,cutoff=str(cutoff),n=len(b),repeat_180d=int(b.repeat_180d.sum()),rate=b.repeat_180d.mean()))
sensitivity=pd.DataFrame(sens);savecsv(sensitivity,'endpoint_and_rule_sensitivity.csv');display(sensitivity)
short=make_model('logistic',1.0);short.fit(train[ALLOWLIST],train.repeat_90d)
sp=short.predict_proba(test[ALLOWLIST])[:,1]
no_review=make_model('logistic',1.0,no_review=True);no_review.fit(train[ALLOWLIST],train.repeat_180d)
npred=no_review.predict_proba(test[ALLOWLIST])[:,1]
savecsv(pd.DataFrame([
 {'analysis':'90-day logistic sensitivity','test_n':len(test),'prevalence':test.repeat_90d.mean(),'average_precision':average_precision_score(test.repeat_90d,sp)},
 {'analysis':'180-day logistic without review','test_n':len(test),'prevalence':test.repeat_180d.mean(),'average_precision':average_precision_score(test.repeat_180d,npred)}]),'model_sensitivity.csv')

# %% [markdown]
# ## 9 Separate Online Retail II benchmark
# Official source: https://archive.ics.uci.edu/dataset/502/online+retail+ii
# Chen, D. (2012). Online Retail II [Data set]. UCI Machine Learning Repository.
# https://doi.org/10.24432/C5CG6D
#
# Keep the two retailer populations separate. Count unique invoices, not line
# items. Drop identical transaction rows across the combined workbook after
# checking sheet date ranges. Exclude cancellation invoices, nonpositive quantity
# or price, and missing customer identifiers in a documented sequential flow.
# RFM uses the end of the observed workbook plus one day. Rule-based segments use
# explicit thresholds and do not imply stable or causal customer types.

# %%
uci_candidates=[Path(os.environ['TEAM05_UCI'])] if 'TEAM05_UCI' in os.environ else []
if PROJECT:uci_candidates += [PROJECT/'inputs/uci/online_retail_II.xlsx']
uci_candidates += [Path.cwd()/'data/online_retail_II.xlsx',Path.cwd()/'online_retail_II.xlsx']
uci_path=next((x for x in uci_candidates if x.exists()),None)
if uci_path is None:
    raise FileNotFoundError('Set TEAM05_UCI to the official online_retail_II.xlsx file. This section is required for the two-source benchmark.')
book=pd.ExcelFile(uci_path)
parts=[];sheet_audit=[]
for sheet in book.sheet_names:
    a=pd.read_excel(book,sheet_name=sheet)
    sheet_audit.append(dict(sheet=sheet,rows=len(a),start=str(a.InvoiceDate.min()),end=str(a.InvoiceDate.max())))
    parts.append(a)
u=pd.concat(parts,ignore_index=True);raw_uci=len(u)
dedup=u.drop_duplicates().copy();duplicates=len(u)-len(dedup);u=dedup
uci_flow=[{'step':'Workbook lines','remaining':raw_uci}, {'step':'Remove exact duplicates','remaining':len(u)}]
u=u[u['Customer ID'].notna()].copy();uci_flow.append({'step':'Require customer ID','remaining':len(u)})
u=u[~u.Invoice.astype(str).str.upper().str.startswith('C')].copy();uci_flow.append({'step':'Exclude cancellation invoice codes','remaining':len(u)})
u=u[u.Quantity.gt(0)&u.Price.gt(0)].copy();uci_flow.append({'step':'Require positive quantity and unit price','remaining':len(u)})
u['line_value']=u.Quantity*u.Price
u['customer']=u['Customer ID'].astype(int).astype(str)
invoice=u.groupby(['customer','Invoice'],as_index=False).agg(invoice_date=('InvoiceDate','min'),spend_gbp=('line_value','sum'),country=('Country','first'))
observation=invoice.invoice_date.max().normalize()+pd.Timedelta(days=1)
rfm=invoice.groupby('customer',as_index=False).agg(last_invoice=('invoice_date','max'),frequency=('Invoice','nunique'),monetary_gbp=('spend_gbp','sum'),country=('country','first'))
rfm['recency_days']=(observation-rfm.last_invoice).dt.total_seconds()/86400
rfm['segment']=np.select([rfm.recency_days.le(90)&rfm.frequency.ge(5),rfm.recency_days.le(90)&rfm.frequency.ge(2),rfm.recency_days.gt(180)],
    ['Recent frequent buyers','Recent repeat buyers','Inactive over 180 days'],default='Other observed buyers')
segments=rfm.groupby('segment').agg(customers=('customer','size'),median_frequency=('frequency','median'),median_recency=('recency_days','median'),median_spend_gbp=('monetary_gbp','median')).reset_index()
savecsv(pd.DataFrame(sheet_audit),'uci_sheet_audit.csv');savecsv(pd.DataFrame(uci_flow),'uci_cleaning_flow.csv')
savecsv(invoice,'uci_invoices.csv');savecsv(rfm,'uci_rfm_customers.csv');savecsv(segments,'uci_rfm_segments.csv')
uci_summary={'raw_lines':raw_uci,'exact_duplicates_removed':duplicates,'retained_lines':len(u),'invoices':len(invoice),
    'customers':len(rfm),'observation_date':str(observation),'ever_repeat_fraction':float(rfm.frequency.gt(1).mean()),
    'sha256':hashlib.sha256(uci_path.read_bytes()).hexdigest(),'workbook':str(uci_path)}
display(pd.DataFrame(uci_flow));display(segments);print(uci_summary)
segments.sort_values('customers').plot.barh(x='segment',y='customers',legend=False,color=TEAL,figsize=(8,3.5))
plt.title(f'Online Retail II segments, n={len(rfm):,}, observation {observation.date()}');plt.xlabel('Identified customers');plt.ylabel('');savefig('07_uci_rfm_segments.png')
print('UCI ever-repeat fraction and Olist fixed-window repeat rate have different denominators and observation windows. They are not directly comparable retention rates.')

# %% [markdown]
# ## 10 Deliverables and interpretation
# Saved artifacts include the cohort, raw-data checks, exclusion counts by month,
# rule comparison, customer splits, validation search, test metrics and predictions,
# Wilson intervals, monthly-block uncertainty, sensitivity tables, and UCI RFM.
# All plots identify population and units. Final recorded statuses, review
# selection, limited test months, endpoint coverage and marketplace-only behavior
# constrain interpretation. A separate teammate must review the specification and
# results before the team freezes a final submission.

# %%
summary={
 'primary_rule':PRIMARY_RULE,'cutoff':str(CUTOFF),'raw_orders':len(raw),'delivered_orders':len(orders),
 'unique_customers':len(customers),'cohort_n':len(df),'repeat_180d':int(df.repeat_180d.sum()),
 'repeat_rate':float(df.repeat_180d.mean()),'rounding_disagreements':len(rounded_mismatches),
 'checks':{k:bool(v) for k,v in checks.items()},'versions':versions,'input_sha256':source_hashes,
 'predictor_allowlist':ALLOWLIST,'selected_model':final_name,'selected_threshold':threshold[final_name],
 'test_n':len(test),'test_repeat':int(test.repeat_180d.sum()),'test_months':list(blocks),
 'selected_minus_control_ap_interval':delta_interval.tolist(),'uci':uci_summary,
 'human_peer_review':'Pending. Algorithmic replication is not independent second-person approval.',
 'rule_conflict':'Proposal prose specifies delivered. Its 48,594 / 769 counts reproduce placed. Both are supplied.',
 'status':'Executed work in progress. No causal or production-readiness claim.'}
(OUT/'run_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
(OUT/'cohort_audit_log.md').write_text(
 '# Cohort audit log\n\n'+json.dumps({'primary_rule':PRIMARY_RULE,'rule_comparison':rule_rows,
 '48_customer_gap':'Customers with prior placed but not prior delivered orders account for the 48 extra delivered-rule cohort members.',
 'positive_counts':'Delivered and placed order outcomes also differ. Do not carry the 769 positive count into a delivered-only model.',
 'delay_flag':'Six rounded-day disagreements exist in the full 96,470 order population. Exact timestamps resolve them.',
 'follow_up':'Exclusion totals combine insufficient observation and prior-order exclusions. Do not attribute the entire excluded group solely to the cutoff.',
 'bootstrap':'Monthly-block bootstrap follows the more specific revised proposal and minutes, replacing its residual customer-bootstrap wording.',
 'split':'60/20/20 chronological split implements prior design. Final PDF split paragraph is incomplete.',
 'peer_review':'Two algorithms agree. No human peer sign-off is claimed.'},indent=2),encoding='utf-8')
display(Markdown(f'**Executed cohort:** {len(df):,} customers, {int(df.repeat_180d.sum()):,} repeat purchasers ({df.repeat_180d.mean():.2%}).'))
display(Markdown(f'**Validation-selected model:** {final_name}. The held-out comparison and uncertainty are in the tables above.'))
print('Saved figures:',len(list(FIG.glob('*.png'))),'Saved tables:',len(list(OUT.glob('*.csv'))))
assert all(summary['checks'].values())

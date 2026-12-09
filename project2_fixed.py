# # 1. الاتصال بـ SQL Server (عدّل Server Name بناءً على جهازك)
# SERVER_NAME = "localhost"  # أو اسم السيرفر لديك
# DATABASE_NAME = "Ravenstack_Analytics" 
# import os
# import pandas as pd
# from sqlalchemy import create_engine

# # استخدام Windows Authentication
# engine = create_engine(
#     f"mssql+pyodbc://@{SERVER_NAME}/{DATABASE_NAME}?driver=ODBC+Driver+17+for+SQL+Server&trusted_connection=yes"
# )

# data_folder = "."

# # 2. رفع كل الملفات دفعة واحدة
# files = [
#     "ravenstack_subscriptions.csv",
#     "ravenstack_accounts.csv",
#     "ravenstack_churn_events.csv",
#     "ravenstack_support_tickets.csv",
#     "ravenstack_feature_usage.csv"
# ]

# for file in files:
#     table_name = file.replace(".csv", "")
#     file_path = os.path.join(data_folder , file)
#     df = pd.read_csv(file_path)
#     df.to_sql(
#         table_name, engine, if_exists="replace", index=False, chunksize=1000
#     )
#     print(f"upload file done: {table_name}")

###############################################################################################################
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sn


df1 = pd.read_csv("ravenstack_accounts.csv" , low_memory= False)
df1['signup_date'] = pd.to_datetime(df1['signup_date'], errors='coerce')
print(df1.info())


print('#' * 50)

df2 = pd.read_csv("ravenstack_subscriptions.csv" , low_memory= False)
df2['start_date'] = pd.to_datetime(df2['start_date'], errors='coerce')
df2['end_date'] = pd.to_datetime(df2['end_date'], errors='coerce')
print(df2.info())

print('#' * 50)

df3 = pd.read_csv("ravenstack_support_tickets.csv" , low_memory= False)
df3['submitted_at'] = pd.to_datetime(df3['submitted_at'], errors='coerce')
df3['closed_at'] = pd.to_datetime(df3['closed_at'], errors='coerce')
print(df3.info())


print('#' * 50)



df4 = pd.read_csv("ravenstack_feature_usage.csv" , low_memory= False)
df4['usage_date'] = pd.to_datetime(df4['usage_date'], errors='coerce')
print(df4.info())

print('#' * 50)

df5 =  pd.read_csv("ravenstack_churn_events.csv" , low_memory= False)
df5['churn_date'] = pd.to_datetime(df5['churn_date'], errors='coerce')
print(df5.info())


print('#' * 50)

# EDA 
# subscribtion table
print(df2['mrr_amount'].describe())

cv_percentage = (df2['mrr_amount'].std() / df2['mrr_amount'].mean()) * 100

print(f"Coefficient of Variation (CV): {cv_percentage:.2f}%")
# 2. المنوال (Mode)
print("Mode:", df2['mrr_amount'].mode()[0])

# 3. عدد القيم الشاذة (Outliers Count بـ IQR)
Q1 = df2['mrr_amount'].quantile(0.25)
Q3 = df2['mrr_amount'].quantile(0.75)
IQR = Q3 - Q1
outliers = df2[(df2['mrr_amount'] < (Q1 - 1.5 * IQR)) | (df2['mrr_amount'] > (Q3 + 1.5 * IQR))]
print("Outliers Count:", len(outliers))

outliers_pct = (len(outliers) / len(df2['mrr_amount'].dropna())) * 100
print(f"Outliers Percentage: {outliers_pct:.2f}%")
# use median
# need to segmant
# invstegate mode and outliars
print('#' *50)

print(df2['arr_amount'].describe())

cv_percentage = (df2['arr_amount'].std() / df2['arr_amount'].mean()) * 100

print(f"Coefficient of Variation (CV): {cv_percentage:.2f}%")
# 2. المنوال (Mode)
print("Mode:", df2['arr_amount'].mode()[0])

# 3. عدد القيم الشاذة (Outliers Count بـ IQR)
Q1 = df2['arr_amount'].quantile(0.25)
Q3 = df2['arr_amount'].quantile(0.75)
IQR = Q3 - Q1
outliers = df2[(df2['arr_amount'] < (Q1 - 1.5 * IQR)) | (df2['arr_amount'] > (Q3 + 1.5 * IQR))]
print("Outliers Count:", len(outliers))

outliers_pct = (len(outliers) / len(df2['arr_amount'].dropna())) * 100
print(f"Outliers Percentage: {outliers_pct:.2f}%")

# median
# need segmentation
# invstegate mode and outliars


print('#' * 50)


print(df2['seats'].describe())

cv_percentage = (df2['seats'].std() / df2['seats'].mean()) * 100

print(f"Coefficient of Variation (CV): {cv_percentage:.2f}%")
# 2. المنوال (Mode)
print("Mode:", df2['seats'].mode()[0])

# 3. عدد القيم الشاذة (Outliers Count بـ IQR)
Q1 = df2['seats'].quantile(0.25)
Q3 = df2['seats'].quantile(0.75)
IQR = Q3 - Q1
outliers = df2[(df2['seats'] < (Q1 - 1.5 * IQR)) | (df2['seats'] > (Q3 + 1.5 * IQR))]
print("Outliers Count:", len(outliers))

outliers_pct = (len(outliers) / len(df2['seats'].dropna())) * 100
print(f"Outliers Percentage: {outliers_pct:.2f}%")

# mean 
# dont need segmant
# invistigate mode and outliars

print('#' *50)


def check_numeric_outliers(df, numeric_cols):
    """
    Reusable function for numerical diagnostics and outlier detection using IQR.
    Suitable for any tabular dataset.
    """
    total_rows = len(df)
    print("=" * 60)
    print("NUMERICAL DIAGNOSTICS (OUTLIERS & DISTRIBUTION)")
    print("=" * 60)
    
    for col in numeric_cols:
        if col not in df2.columns:
            print(f"Column '{col}' not found in DataFrame.")
            continue
            
        s = df2[col].dropna()
        mean_val = s.mean()
        median_val = s.median()
        
        Q1 = s.quantile(0.25)
        Q3 = s.quantile(0.75)
        IQR = Q3 - Q1
        
        outliers = s[(s < (Q1 - 1.5 * IQR)) | (s > (Q3 + 1.5 * IQR))]
        outliers_count = len(outliers)
        outliers_pct = (outliers_count / total_rows) * 100
        
        print(f"\n🔹 Column: [{col}]")
        print(f"   • Mean: {mean_val:.2f} | Median: {median_val:.2f}")
        print(f"   • Outliers Count: {outliers_count} ({outliers_pct:.2f}%)")
        
        # Actionable Logic
        if outliers_pct < 5:
            print("Decision: Low outlier count. Natural variance -> Use Mean.")
        elif outliers_pct <= 15:
            print("Decision: Moderate outliers (Enterprise / High-Value). Do NOT drop -> Use Median & Segment.")
        else:
            print("Decision: High outlier percentage -> Inspect for data corruption / technical errors.")

# 🚀 طريقة الاستخدام:
check_numeric_outliers(df2, ['mrr_amount', 'arr_amount', 'seats'])
print('#' *50)



def check_mode_and_dominance(df2, cols_to_check):
    """
    Reusable function to check Mode and Dominance for ANY type of columns 
    (Whether Categorical, Boolean, or Numerical).
    """
    print("=" * 60)
    print("🏷️ MODE & DOMINANCE DIAGNOSTICS (NUMERICAL & CATEGORICAL)")
    print("=" * 60)
    
    for col in cols_to_check:
        if col not in df2.columns:
            print(f"Column '{col}' not found in DataFrame.")
            continue
            
        # حساب التكرارات والنسب المئوية لكل القيم في العمود (سواء أرقام أو فئات)
        proportions = df2[col].value_counts(normalize=True) * 100
        top_val = proportions.index[0]
        top_pct = proportions.iloc[0]
        
        print(f"\n🔹 Column: [{col}]")
        print(f"   • Top Value (Mode): '{top_val}' ({top_pct:.1f}%)")
        
        # Actionable Logic
        if top_pct > 90:
            print("Decision: Dominance > 90%. Column lacks variance -> Consider Dropping.")
        elif top_pct < 5:
            print("Decision: Class Imbalance (< 5%). Significant business flag (e.g., Churn/Downgrade).")
        else:
            print("Decision: Balanced distribution -> Retain column.")

# 🚀 طريقة الاستخدام (تقدر تحط فيها فئات وأرقام مع بعض عادي جداً):
mix_columns = ['plan_tier', 'billing_frequency', 'seats', 'auto_renew_flag' , 'mrr_amount', 'arr_amount']
check_mode_and_dominance(df2, mix_columns)

print('#' *50)


for col in ['plan_tier', 'billing_frequency']:
    distribution = pd.DataFrame({
        'Count': df2[col].value_counts(dropna=False),
        'Percentage': df2[col].value_counts(
            normalize=True, dropna=False
        ) * 100
    })

    print(f'\n{col}')
    print(distribution.round(2))

print('#' *50)

print(df2['is_trial'].value_counts(normalize=True) * 100)

print('#' *50)

print(df2['upgrade_flag'].value_counts(normalize=True) * 100)

print('#' *50)

print(df2['downgrade_flag'].value_counts(normalize=True) * 100)

print('#' *50)
print(df2['churn_flag'].value_counts(normalize=True) * 100)

print('#' *50)

print(df2['auto_renew_flag'].value_counts(normalize=True) * 100)


# in colum is trial precentage of false greater true 
# in colum upgrade_flag precentage of false greater true
# in colum downgrade_flag precentage of false greater true
# in colum churn_flag precentage of false greater true
# in colum auto_renew_flag precentage of true greater false

print("Start Date Min:", df2['start_date'].min())
print("Start Date Max:", df2['start_date'].max())

print("End Date Min:", df2['end_date'].min())
print("End Date Max:", df2['end_date'].max())

print('#' *50)
# كود سريع للتحقق من العلاقة بين الـ MRR والـ ARR
check_relation = (df2['arr_amount'] == df2['mrr_amount'] * 12).all()
print(f"Are all ARR values exactly MRR * 12? {check_relation}")

print("#" * 50)


import matplotlib.pyplot as plt
import seaborn as sns

# الأعمدة الرقمية المطلوبة
numeric_cols = ['arr_amount', 'mrr_amount', 'seats']

# التأكد من وجود الأعمدة
for col in numeric_cols:
    if col not in df2.columns:
        raise ValueError(f"Column not found: {col}")

# =====================================
# 1. Box Plot + Distribution Plot
# =====================================

for col in numeric_cols:

    data = df2[col].dropna()

    if data.empty or data.nunique() < 2:
        continue

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Box Plot
    sns.boxplot(
        x=data,
        ax=axes[0]
    )
    axes[0].set_title(f'Box Plot - {col}')
    axes[0].set_xlabel(col)

    # Distribution Plot
    sns.histplot(
        data=data,
        kde=True,
        stat='density',
        ax=axes[1]
    )
    axes[1].set_title(f'Distribution Plot - {col}')
    axes[1].set_xlabel(col)
    axes[1].set_ylabel('Density')

    plt.tight_layout()
    plt.show()


# =====================================
# 2. Scatter Plot with Category Colors
# =====================================

scatter_pairs = [
    ('mrr_amount', 'arr_amount'),
    ('mrr_amount', 'seats'),
    ('seats', 'arr_amount')
]

for col in numeric_cols:

    plot_data = df2[[col, 'plan_tier']].dropna()

    plt.figure(figsize=(9, 5))

    sns.scatterplot(
        data=plot_data,
        x=plot_data.index,
        y=col,
        hue='plan_tier',
        palette='Set1',
        alpha=0.7
    )

    plt.title(f'Scatter Plot - {col}')
    plt.xlabel('Observation Index')
    plt.ylabel(col)
    plt.legend(title='Plan Tier')
    plt.tight_layout()
    plt.show()
  
print("#" * 50)

import pandas as pd

def audit_plan_tier_overlap(df, revenue_col='mrr_amount'):
    """
    Audit overlap and detect Enterprise customers with low revenues.
    """
    if 'plan_tier' not in df2.columns or revenue_col not in df2.columns:
        print("Required columns not found in the DataFrame.")
        return

    print(f"Revenue Summary ({revenue_col}) per Plan Tier")
    summary = df.groupby('plan_tier')[revenue_col].agg(['count', 'median', 'mean', 'min', 'max'])
    print(summary)
    # فحص نسبة عملاء الـ Enterprise الذين لديهم إيراد يساوي صفر أو أقل من الطبيعي
    zero_revenue_ent = df2[(df2['plan_tier'] == 'Enterprise') & (df2['mrr_amount'] == 0)]
    print(f"Number of 'Enterprise' customers with zero revenue: {len(zero_revenue_ent)}") 
    print("\n" + "="*50 + "\n")

    # Calculate the median revenue for Enterprise tier
    ent_median = df2[df2['plan_tier'] == 'Enterprise'][revenue_col].median()
    
    # Extract Enterprise customers whose revenue is below the median of their tier
    anomalies = df2[(df2['plan_tier'] == 'Enterprise') & (df[revenue_col] < ent_median)]
    
    print(f"Number of 'Enterprise' customers with revenue below the tier median ({ent_median:,.2f}): {len(anomalies)} customers")
    print("These are the overlapping or anomalous cases that need data source review.")
    
    return anomalies

# ==========================================
# Usage:
# ==========================================
anomalous_df = audit_plan_tier_overlap(df2, 'mrr_amount')
print("#" * 50)

def audit_plan_tier_overlap(df2, revenue_col='arr_amount'):
    """
    Audit overlap and detect Enterprise customers with low revenues.
    """
    if 'plan_tier' not in df2.columns or revenue_col not in df2.columns:
        print("Required columns not found in the DataFrame.")
        return

    print(f"Revenue Summary ({revenue_col}) per Plan Tier")
    summary = df2.groupby('plan_tier')[revenue_col].agg(['count', 'median', 'mean', 'min', 'max'])
    print(summary)
    # فحص نسبة عملاء الـ Enterprise الذين لديهم إيراد يساوي صفر أو أقل من الطبيعي
    zero_revenue_ent = df2[(df2['plan_tier'] == 'Enterprise') & (df2['arr_amount'] == 0)]
    print(f"Number of 'Enterprise' customers with zero revenue: {len(zero_revenue_ent)}") 
    print("\n" + "="*50 + "\n")

    # Calculate the median revenue for Enterprise tier
    ent_median = df2[df2['plan_tier'] == 'Enterprise'][revenue_col].median()
    
    # Extract Enterprise customers whose revenue is below the median of their tier
    anomalies = df2[(df2['plan_tier'] == 'Enterprise') & (df2[revenue_col] < ent_median)]
    
    print(f"Number of 'Enterprise' customers with revenue below the tier median ({ent_median:,.2f}): {len(anomalies)} customers")
    print("These are the overlapping or anomalous cases that need data source review.")
    
    return anomalies

# ==========================================
# Usage:
# ==========================================
anomalous_df = audit_plan_tier_overlap(df2, 'arr_amount')
print("#" * 50)

import pandas as pd
import numpy as np

def split_trials_and_active(df2, revenue_col='mrr_amount'):
    """
    Isolates zero-revenue records (trials/free accounts) from paying customers.
    Reusable for any dataset containing a financial/revenue column.
    """
    if revenue_col not in df2.columns:
        raise ValueError(f"Column '{revenue_col}' not found in DataFrame.")
        
    # Isolate zero-revenue records
    df_trials = df2[df2[revenue_col] == 0].copy()
    
    # Keep paying customers for modeling and segmentation
    df_clean = df2[df2[revenue_col] > 0].copy()
    
    print(f"--- Data Split Summary ({revenue_col}) ---")
    print(f"Total Original Rows: {df2.shape[0]}")
    print(f"Trials / Zero-Revenue Count: {df_trials.shape[0]}")
    print(f"Active / Paying Customers Count: {df_clean.shape[0]}")
    print("=" * 45)
    
    return df_clean, df_trials
df_clean , df_trials = split_trials_and_active(df2)
print('#' * 50)

def split_trials_and_active(df2, revenue_col='arr_amount'):
    """
    Isolates zero-revenue records (trials/free accounts) from paying customers.
    Reusable for any dataset containing a financial/revenue column.
    """
    if revenue_col not in df2.columns:
        raise ValueError(f"Column '{revenue_col}' not found in DataFrame.")
        
    # Isolate zero-revenue records
    df_trials = df2[df2[revenue_col] == 0].copy()
    
    # Keep paying customers for modeling and segmentation
    df_clean = df2[df2[revenue_col] > 0].copy()
    
    print(f"--- Data Split Summary ({revenue_col}) ---")
    print(f"Total Original Rows: {df2.shape[0]}")
    print(f"Trials / Zero-Revenue Count: {df_trials.shape[0]}")
    print(f"Active / Paying Customers Count: {df_clean.shape[0]}")
    print("=" * 45)
    
    return df_clean, df_trials
df_clean , df_trials = split_trials_and_active(df2)
print('#' * 50)

def apply_iqr_segmentation(df2, revenue_col='mrr_amount', segment_col_name='computed_segment'):
    """
    Segments customers into behavioral tiers using IQR bounds on revenue.
    Reusable for any dataset.
    """
    if revenue_col not in df2.columns:
        raise ValueError(f"Column '{revenue_col}' not found in DataFrame.")
        
    # Calculate IQR statistics
    Q1 = df2[revenue_col].quantile(0.25)
    Q3 = df2[revenue_col].quantile(0.75)
    IQR = Q3 - Q1
    upper_bound = Q3 + 1.5 * IQR

    # Define tier assignment logic based on statistical distribution
    def assign_segment(val):
        if val > upper_bound:
            return 'High-Value'
        elif val <= Q1:
            return 'Standard-Low'
        else:
            return 'Growth-Mid'

    # Apply the segmentation function
    df2[segment_col_name] = df2[revenue_col].apply(assign_segment)
    
    print(f"--- Segmentation Results ({segment_col_name}) ---")
    print(df2[segment_col_name].value_counts())
    print("=" * 45)
    
    return df2
df_clean = apply_iqr_segmentation(df_clean, revenue_col='mrr_amount')
print('#' * 50)
def apply_iqr_segmentation(df2, revenue_col='arr_amount', segment_col_name='arr_segment'):
    """
    Segments customers into behavioral tiers using IQR bounds on revenue.
    Reusable for any dataset.
    """
    if revenue_col not in df2.columns:
        raise ValueError(f"Column '{revenue_col}' not found in DataFrame.")
        
    # Calculate IQR statistics
    Q1 = df2[revenue_col].quantile(0.25)
    Q3 = df2[revenue_col].quantile(0.75)
    IQR = Q3 - Q1
    upper_bound = Q3 + 1.5 * IQR

    # Define tier assignment logic based on statistical distribution
    def assign_segment(val):
        if val > upper_bound:
            return 'High-Value'
        elif val <= Q1:
            return 'Standard-Low'
        else:
            return 'Growth-Mid'

    # Apply the segmentation function
    df2[segment_col_name] = df2[revenue_col].apply(assign_segment)
    
    print(f"--- Segmentation Results ({segment_col_name}) ---")
    print(df2[segment_col_name].value_counts())
    print("=" * 45)
df_clean = apply_iqr_segmentation(df_clean, revenue_col='arr_amount')


#################################################################################

# account table

print('#' * 50)


print(df1['seats'].describe())

cv_percentage = (df1['seats'].std() / df1['seats'].mean()) * 100

print(f"Coefficient of Variation (CV): {cv_percentage:.2f}%")
# 2. المنوال (Mode)
print("Mode:", df1['seats'].mode()[0])

# 3. عدد القيم الشاذة (Outliers Count بـ IQR)
Q1 = df1['seats'].quantile(0.25)
Q3 = df1['seats'].quantile(0.75)
IQR = Q3 - Q1
outliers = df1[(df1['seats'] < (Q1 - 1.5 * IQR)) | (df1['seats'] > (Q3 + 1.5 * IQR))]
print("Outliers Count:", len(outliers))

outliers_pct = (len(outliers) / len(df1['seats'].dropna())) * 100
print(f"Outliers Percentage: {outliers_pct:.2f}%")

print("#" * 50)



def check_numeric_outliers(df1, numeric_cols):
    """
    Reusable function for numerical diagnostics and outlier detection using IQR.
    Suitable for any tabular dataset.
    """
    total_rows = len(df1)
    print("=" * 60)
    print("NUMERICAL DIAGNOSTICS (OUTLIERS & DISTRIBUTION)")
    print("=" * 60)
    
    for col in numeric_cols:
        if col not in df1.columns:
            print(f"Column '{col}' not found in DataFrame.")
            continue
            
        s = df1[col].dropna()
        mean_val = s.mean()
        median_val = s.median()
        
        Q1 = s.quantile(0.25)
        Q3 = s.quantile(0.75)
        IQR = Q3 - Q1
        
        outliers = s[(s < (Q1 - 1.5 * IQR)) | (s > (Q3 + 1.5 * IQR))]
        outliers_count = len(outliers)
        outliers_pct = (outliers_count / total_rows) * 100
        
        print(f"\n🔹 Column: [{col}]")
        print(f"   • Mean: {mean_val:.2f} | Median: {median_val:.2f}")
        print(f"   • Outliers Count: {outliers_count} ({outliers_pct:.2f}%)")
        
        # Actionable Logic
        if outliers_pct < 5:
            print("Decision: Low outlier count. Natural variance -> Use Mean.")
        elif outliers_pct <= 15:
            print("Decision: Moderate outliers (Enterprise / High-Value). Do NOT drop -> Use Median & Segment.")
        else:
            print("Decision: High outlier percentage -> Inspect for data corruption / technical errors.")

# 🚀 طريقة الاستخدام:
check_numeric_outliers(df1, ['seats'])
print('#' *50)
for col in ['plan_tier', 'industry' , 'country' , 'referral_source']:
    distribution = pd.DataFrame({
        'Count': df1[col].value_counts(dropna=False),
        'Percentage': df1[col].value_counts(
            normalize=True, dropna=False
        ) * 100
    })

    print(f'\n{col}')
    print(distribution.round(2))

print('#' *50)
print(df1['is_trial'].value_counts(normalize=True) * 100)
print('#' *50)
print(df1['churn_flag'].value_counts(normalize=True) * 100)
print('#' *50)

def check_mode_and_dominance(df1, cols_to_check):
    """
    Reusable function to check Mode and Dominance for ANY type of columns 
    (Whether Categorical, Boolean, or Numerical).
    """
    print("=" * 60)
    print("🏷️ MODE & DOMINANCE DIAGNOSTICS (NUMERICAL & CATEGORICAL)")
    print("=" * 60)
    
    for col in cols_to_check:
        if col not in df1.columns:
            print(f"Column '{col}' not found in DataFrame.")
            continue
            
        # حساب التكرارات والنسب المئوية لكل القيم في العمود (سواء أرقام أو فئات)
        proportions = df1[col].value_counts(normalize=True) * 100
        top_val = proportions.index[0]
        top_pct = proportions.iloc[0]
        
        print(f"\n🔹 Column: [{col}]")
        print(f"   • Top Value (Mode): '{top_val}' ({top_pct:.1f}%)")
        
        # Actionable Logic
        if top_pct > 90:
            print("Decision: Dominance > 90%. Column lacks variance -> Consider Dropping.")
        elif top_pct < 5:
            print("Decision: Class Imbalance (< 5%). Significant business flag (e.g., Churn/Downgrade).")
        else:
            print("Decision: Balanced distribution -> Retain column.")

# 🚀 طريقة الاستخدام (تقدر تحط فيها فئات وأرقام مع بعض عادي جداً):
mix_columns = ['plan_tier', 'industry' , 'country' , 'referral_source' , 'seats']
check_mode_and_dominance(df1, mix_columns)

print('#' * 50)

numeric_cols = ['seats']

# التأكد من وجود الأعمدة
for col in numeric_cols:
    if col not in df1.columns:
        raise ValueError(f"Column not found: {col}")

# =====================================
# 1. Box Plot + Distribution Plot
# =====================================

for col in numeric_cols:

    data = df1[col].dropna()

    if data.empty or data.nunique() < 2:
        continue

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Box Plot
    sns.boxplot(
        x=data,
        ax=axes[0]
    )
    axes[0].set_title(f'Box Plot - {col}')
    axes[0].set_xlabel(col)

    # Distribution Plot
    sns.histplot(
        data=data,
        kde=True,
        stat='density',
        ax=axes[1]
    )
    axes[1].set_title(f'Distribution Plot - {col}')
    axes[1].set_xlabel(col)
    axes[1].set_ylabel('Density')

    plt.tight_layout()
    plt.show()


# =====================================
# 2. Scatter Plot with Category Colors
# =====================================


for col in numeric_cols:

    plot_data = df1[[col, 'plan_tier']].dropna()

    plt.figure(figsize=(9, 5))

    sns.scatterplot(
        data=plot_data,
        x=plot_data.index,
        y=col,
        hue='plan_tier',
        palette='Set1',
        alpha=0.7
    )

    plt.title(f'Scatter Plot - {col}')
    plt.xlabel('Observation Index')
    plt.ylabel(col)
    plt.legend(title='Plan Tier')
    plt.tight_layout()
    plt.show()

print('#' * 50)
def audit_plan_tier_overlap(df1, target_col='seats'):
    """
    Audit overlap and detect Enterprise customers with low seat counts.
    """
    if 'plan_tier' not in df1.columns or target_col not in df1.columns:
        print("Required columns not found in the DataFrame.")
        return

    print(f"Summary ({target_col}) per Plan Tier")
    summary = df1.groupby('plan_tier')[target_col].agg(['count', 'median', 'mean', 'min', 'max'])
    print(summary)
    
    # فحص عملاء الـ Enterprise الذين لديهم مقاعد تساوي صفر
    zero_cases_ent = df1[(df1['plan_tier'] == 'Enterprise') & (df1[target_col] == 0)]
    print(f"Number of 'Enterprise' customers with zero {target_col}: {len(zero_cases_ent)}") 
    print("\n" + "="*50 + "\n")

    # Calculate the median for Enterprise tier
    ent_median = df1[df1['plan_tier'] == 'Enterprise'][target_col].median()
    
    # Extract Enterprise customers whose value is below the median of their tier
    anomalies = df1[(df1['plan_tier'] == 'Enterprise') & (df1[target_col] < ent_median)]
    
    print(f"Number of 'Enterprise' customers with {target_col} below the tier median ({ent_median:,.2f}): {len(anomalies)} customers")
    print("These are the overlapping or anomalous cases that need data source review.")
    
    return anomalies

# ==========================================
# Usage:
# ==========================================
anomalous_df1 = audit_plan_tier_overlap(df1, target_col='seats')


print('#' * 50)

def split_zero_and_active_seats(df1, target_col='seats'):
    """
    Isolates zero-seat accounts from active/populated accounts in the Account Table.
    """
    if target_col not in df1.columns:
        raise ValueError(f"Column '{target_col}' not found in DataFrame.")
        
    # عزل الحسابات التي لا تمتلك مقاعد (صفر مقاعد)
    df_zero_seats = df1[df1[target_col] == 0].copy()
    
    # الاحتفاظ بالحسابات الفعالة التي تمتلك مقاعد أكبر من صفر
    df_clean = df1[df1[target_col] > 0].copy()
    
    print(f"--- Account Seats Split Summary ({target_col}) ---")
    print(f"Total Original Rows: {df1.shape[0]}")
    print(f"Zero-Seat Accounts Count: {df_zero_seats.shape[0]}")
    print(f"Active / Populated Accounts Count: {df_clean.shape[0]}")
    print("=" * 45)
    
    return df_clean, df_zero_seats

# ==========================================
# Usage:
# ==========================================
df_clean, df_zero_seats = split_zero_and_active_seats(df1, target_col='seats')


print('#' * 50)
def apply_iqr_segmentation_seats(df1, target_col='seats', segment_col_name='seats_segment'):
    """
    Segments accounts into behavioral tiers using IQR bounds on seat counts.
    """
    if target_col not in df1.columns:
        raise ValueError(f"Column '{target_col}' not found in DataFrame.")
        
    # Calculate IQR statistics
    Q1 = df1[target_col].quantile(0.25)
    Q3 = df1[target_col].quantile(0.75)
    IQR = Q3 - Q1
    upper_bound = Q3 + 1.5 * IQR

    # Define tier assignment logic based on statistical distribution
    def assign_segment(val):
        if val > upper_bound:
            return 'High-Value'
        elif val <= Q1:
            return 'Standard-Low'
        else:
            return 'Growth-Mid'

    # Apply the segmentation function
    df1[segment_col_name] = df1[target_col].apply(assign_segment)
    
    print(f"--- Segmentation Results ({segment_col_name}) ---")
    print(df1[segment_col_name].value_counts())
    print("=" * 45)
    
    return df1

# ==========================================
# Usage:
# ==========================================
df_clean = apply_iqr_segmentation_seats(df_clean, target_col='seats', segment_col_name='seats_segment')

########################################################################################################################
print('#' *50)
# churn event
# 1. فصل البيانات (استبعاد الأصفار والاحتفاظ بالاستردادات الفعلية فقط)
df_refunded = df5[df5['refund_amount_usd'] > 0].copy()
df_no_refund = df5[df5['refund_amount_usd'] == 0].copy()

print(f"Total Rows in df5: {len(df5)}")
print(f"Rows with Actual Refunds (> 0): {len(df_refunded)}")
print(f"Rows with No Refund (0): {len(df_no_refund)}")
print("=" * 50)

# 2. الفحص الإحصائي الوصفي للعملاء الذين حصلوا على استرداد فقط
print(df_refunded['refund_amount_usd'].describe())
print("-" * 50)

# 3. حساب معامل الاختلاف (CV)
mean_val = df_refunded['refund_amount_usd'].mean()
std_val = df_refunded['refund_amount_usd'].std()
cv_percentage = (std_val / mean_val) * 100
print(f"Coefficient of Variation (CV): {cv_percentage:.2f}%")

# 4. المنوال (Mode)
mode_val = df_refunded['refund_amount_usd'].mode()
print("Mode:", mode_val.iloc[0] if not mode_val.empty else "N/A")

# 5. حساب القيم الشاذة باستخدام IQR على الحالات الفعلية فقط
Q1 = df_refunded['refund_amount_usd'].quantile(0.25)
Q3 = df_refunded['refund_amount_usd'].quantile(0.75)
IQR = Q3 - Q1
outliers = df_refunded[(df_refunded['refund_amount_usd'] < (Q1 - 1.5 * IQR)) | (df_refunded['refund_amount_usd'] > (Q3 + 1.5 * IQR))]

print(f"Outliers Count: {len(outliers)}")
outliers_pct = (len(outliers) / len(df_refunded)) * 100
print(f"Outliers Percentage: {outliers_pct:.2f}%")

print("=" * 50)
import pandas as pd
import numpy as np

def smart_numerical_diagnostics(df_refunded, numeric_cols):
    """
    Smart and flexible diagnostic function for any numerical column in any dataset,
    leveraging Skewness and Mean-to-Median comparison to select the robust metric.
    """
    print("=" * 70)
    print(" SMART NUMERICAL & DISTRIBUTION DIAGNOSTICS")
    print("=" * 70)
    
    for col in numeric_cols:
        if col not in df_refunded.columns:
            print(f"⚠️ Column '{col}' not found in DataFrame. Skipping.")
            continue
            
        s = df_refunded[col].dropna()
        if s.empty:
            print(f"⚠️ Column '{col}' is empty.")
            continue
            
        total_rows = len(s)
        mean_val = s.mean()
        median_val = s.median()
        std_val = s.std()
        cv = (std_val / mean_val) * 100 if mean_val != 0 else 0
        skewness = s.skew()
        
        # Calculate outliers using IQR
        Q1 = s.quantile(0.25)
        Q3 = s.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = s[(s < lower_bound) | (s > upper_bound)]
        outliers_count = len(outliers)
        outliers_pct = (outliers_count / total_rows) * 100
        
        print(f"\n🔹 Column: [{col}]")
        print(f"   • Count: {total_rows} | Missing: {df_refunded[col].isnull().sum()}")
        print(f"   • Mean: {mean_val:.2f} | Median: {median_val:.2f} | Std: {std_val:.2f}")
        print(f"   • Coefficient of Variation (CV): {cv:.2f}%")
        print(f"   • Skewness: {skewness:.2f}")
        print(f"   • Outliers Count: {outliers_count} ({outliers_pct:.2f}%)")
        
        # 🧠 Smart decision logic based on data characteristics
        print("   --------------------------------------------------")
        if abs(skewness) > 1.0 or mean_val > (median_val * 1.2):
            print("   💡 Decision: Highly Skewed Data.")
            print("      -> Avoid Mean. Use Median as central tendency.")
            print("      -> Do NOT drop outliers if they represent real high-value records (e.g., Enterprise).")
        elif outliers_pct > 15:
            print("   💡 Decision: High outlier percentage.")
            print("      -> Inspect for data entry errors or technical corruption.")
        else:
            print("   💡 Decision: Relatively Symmetric Data.")
            print("      -> Mean and Median are close; Mean can be safely used.")
        print("=" * 70)

# 🚀 Usage:
smart_numerical_diagnostics(df_refunded, ['refund_amount_usd'])

print("=" * 50)

numeric_cols = ['refund_amount_usd']

# التأكد من وجود الأعمدة
for col in numeric_cols:
    if col not in df_refunded.columns:
        raise ValueError(f"Column not found: {col}")

# =====================================
# 1. Box Plot + Distribution Plot
# =====================================

for col in numeric_cols:

    data = df_refunded[col].dropna()

    if data.empty or data.nunique() < 2:
        continue

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Box Plot
    sns.boxplot(
        x=data,
        ax=axes[0]
    )
    axes[0].set_title(f'Box Plot - {col}')
    axes[0].set_xlabel(col)

    # Distribution Plot
    sns.histplot(
        data=data,
        kde=True,
        stat='density',
        ax=axes[1]
    )
    axes[1].set_title(f'Distribution Plot - {col}')
    axes[1].set_xlabel(col)
    axes[1].set_ylabel('Density')

    plt.tight_layout()
    plt.show()


# =====================================
# 2. Scatter Plot with Category Colors
# =====================================


for col in numeric_cols:

    plot_data = df_refunded[[col, 'reason_code']].dropna()

    plt.figure(figsize=(9, 5))

    sns.scatterplot(
        data=plot_data,
        x=plot_data.index,
        y=col,
        hue='reason_code',
        palette='Set1',
        alpha=0.7
    )

    plt.title(f'Scatter Plot - {col}')
    plt.xlabel('Observation Index')
    plt.ylabel(col)
    plt.legend(title='reason_code')
    plt.tight_layout()
    plt.show()


print("=" * 50)

for col in ['reason_code']:
    distribution = pd.DataFrame({
        'Count': df_refunded[col].value_counts(dropna=False),
        'Percentage': df_refunded[col].value_counts(
            normalize=True, dropna=False
        ) * 100
    })

    print(f'\n{col}')
    print(distribution.round(2))

print('#' *50)
print(df_refunded['preceding_upgrade_flag'].value_counts(normalize=True) * 100)
print('#' *50)
print(df_refunded['preceding_downgrade_flag'].value_counts(normalize=True) * 100)
print('#' *50)
print(df_refunded['is_reactivation'].value_counts(normalize=True) * 100)

print('#' *50)

def check_mode_and_dominance(df_refunded, cols_to_check):
    """
    Reusable function to check Mode and Dominance for ANY type of columns 
    (Whether Categorical, Boolean, or Numerical).
    """
    print("=" * 60)
    print("🏷️ MODE & DOMINANCE DIAGNOSTICS (NUMERICAL & CATEGORICAL)")
    print("=" * 60)
    
    for col in cols_to_check:
        if col not in df_refunded.columns:
            print(f"Column '{col}' not found in DataFrame.")
            continue
            
        # حساب التكرارات والنسب المئوية لكل القيم في العمود (سواء أرقام أو فئات)
        proportions = df_refunded[col].value_counts(normalize=True) * 100
        top_val = proportions.index[0]
        top_pct = proportions.iloc[0]
        
        print(f"\n🔹 Column: [{col}]")
        print(f"   • Top Value (Mode): '{top_val}' ({top_pct:.1f}%)")
        
        # Actionable Logic
        if top_pct > 90:
            print("Decision: Dominance > 90%. Column lacks variance -> Consider Dropping.")
        elif top_pct < 5:
            print("Decision: Class Imbalance (< 5%). Significant business flag (e.g., Churn/Downgrade).")
        else:
            print("Decision: Balanced distribution -> Retain column.")

# 🚀 طريقة الاستخدام (تقدر تحط فيها فئات وأرقام مع بعض عادي جداً):
# التصحيح: قصر دالة الفحص والفئات على الأعمدة الفئوية والمنطقية فقط
categorical_cols = [
    'reason_code', 
    'preceding_upgrade_flag', 
    'preceding_downgrade_flag', 
    'is_reactivation'
]

check_mode_and_dominance(df_refunded, categorical_cols)

print("=" * 50)

print(df3['first_response_time_minutes'].describe())

cv_percentage = (df3['first_response_time_minutes'].std() / df3['first_response_time_minutes'].mean()) * 100

print(f"Coefficient of Variation (CV): {cv_percentage:.2f}%")
# 2. المنوال (Mode)
print("Mode:", df3['first_response_time_minutes'].mode()[0])

# 3. عدد القيم الشاذة (Outliers Count بـ IQR)
Q1 = df3['first_response_time_minutes'].quantile(0.25)
Q3 = df3['first_response_time_minutes'].quantile(0.75)
IQR = Q3 - Q1
outliers = df3[(df3['first_response_time_minutes'] < (Q1 - 1.5 * IQR)) | (df3['first_response_time_minutes'] > (Q3 + 1.5 * IQR))]
print("Outliers Count:", len(outliers))
outliers_pct = (len(outliers) / len(df3['first_response_time_minutes'].dropna())) * 100
print(f"Outliers Percentage: {outliers_pct:.2f}%")

print('=' * 50)


def smart_numerical_diagnostics(df3, numeric_cols):
    """
    Smart and flexible diagnostic function for any numerical column in any dataset,
    leveraging Skewness and Mean-to-Median comparison to select the robust metric.
    """
    print("=" * 70)
    print(" SMART NUMERICAL & DISTRIBUTION DIAGNOSTICS")
    print("=" * 70)
    
    for col in numeric_cols:
        if col not in df3.columns:
            print(f"⚠️ Column '{col}' not found in DataFrame. Skipping.")
            continue
            
        s = df3[col].dropna()
        if s.empty:
            print(f"⚠️ Column '{col}' is empty.")
            continue
            
        total_rows = len(s)
        mean_val = s.mean()
        median_val = s.median()
        std_val = s.std()
        p90_val = s.quantile(0.90)
        cv = (std_val / mean_val) * 100 if mean_val != 0 else 0
        skewness = s.skew()
        
        # Calculate outliers using IQR
        Q1 = s.quantile(0.25)
        Q3 = s.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = s[(s < lower_bound) | (s > upper_bound)]
        outliers_count = len(outliers)
        outliers_pct = (outliers_count / total_rows) * 100
        
        print(f"\n🔹 Column: [{col}]")
        print(f"   • Count: {total_rows} | Missing: {df3[col].isnull().sum()}")
        print(f"   • Mean: {mean_val:.2f} | Median: {median_val:.2f} | Std: {std_val:.2f}")
        print(f"   • Mean: {mean_val:.2f} | Median: {median_val:.2f} | P90: {p90_val:.2f} | Std: {std_val:.2f}")
        print(f"   • Coefficient of Variation (CV): {cv:.2f}%")
        print(f"   • Skewness: {skewness:.2f}")
        print(f"   • Outliers Count: {outliers_count} ({outliers_pct:.2f}%)")
        
        # 🧠 Smart decision logic based on data characteristics
        print("   --------------------------------------------------")
        if abs(skewness) > 1.0 or mean_val > (median_val * 1.2):
            print("   💡 Decision: Highly Skewed Data.")
            print("      -> Avoid Mean. Use Median as central tendency.")
            print("      -> Do NOT drop outliers if they represent real high-value records (e.g., Enterprise).")
        elif outliers_pct > 15:
            print("   💡 Decision: High outlier percentage.")
            print("      -> Inspect for data entry errors or technical corruption.")
        else:
            print("   💡 Decision: Relatively Symmetric Data.")
            print("      -> Mean and Median are close; Mean can be safely used.")
        print("=" * 70)

# 🚀 Usage:
smart_numerical_diagnostics(df3, ['first_response_time_minutes'])


print('=' * 50)

print(df3['resolution_time_hours'].describe())

cv_percentage = (df3['resolution_time_hours'].std() / df3['resolution_time_hours'].mean()) * 100

print(f"Coefficient of Variation (CV): {cv_percentage:.2f}%")
# 2. المنوال (Mode)
print("Mode:", df3['resolution_time_hours'].mode()[0])

# 3. عدد القيم الشاذة (Outliers Count بـ IQR)
Q1 = df3['resolution_time_hours'].quantile(0.25)
Q3 = df3['resolution_time_hours'].quantile(0.75)
IQR = Q3 - Q1
outliers = df3[(df3['resolution_time_hours'] < (Q1 - 1.5 * IQR)) | (df3['resolution_time_hours'] > (Q3 + 1.5 * IQR))]
print("Outliers Count:", len(outliers))
outliers_pct = (len(outliers) / len(df3['resolution_time_hours'].dropna())) * 100
print(f"Outliers Percentage: {outliers_pct:.2f}%")

print('=' * 50)

def smart_numerical_diagnostics(df3, numeric_cols):
    """
    Smart and flexible diagnostic function for any numerical column in any dataset,
    leveraging Skewness and Mean-to-Median comparison to select the robust metric.
    """
    print("=" * 70)
    print(" SMART NUMERICAL & DISTRIBUTION DIAGNOSTICS")
    print("=" * 70)
    
    for col in numeric_cols:
        if col not in df3.columns:
            print(f"⚠️ Column '{col}' not found in DataFrame. Skipping.")
            continue
            
        s = df3[col].dropna()
        if s.empty:
            print(f"⚠️ Column '{col}' is empty.")
            continue
            
        total_rows = len(s)
        mean_val = s.mean()
        median_val = s.median()
        std_val = s.std()
        p90_val = s.quantile(0.90)
        cv = (std_val / mean_val) * 100 if mean_val != 0 else 0
        skewness = s.skew()
        
        # Calculate outliers using IQR
        Q1 = s.quantile(0.25)
        Q3 = s.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = s[(s < lower_bound) | (s > upper_bound)]
        outliers_count = len(outliers)
        outliers_pct = (outliers_count / total_rows) * 100
        
        print(f"\n🔹 Column: [{col}]")
        print(f"   • Count: {total_rows} | Missing: {df3[col].isnull().sum()}")
        print(f"   • Mean: {mean_val:.2f} | Median: {median_val:.2f} | Std: {std_val:.2f}")
        print(f"   • Mean: {mean_val:.2f} | Median: {median_val:.2f} | P90: {p90_val:.2f} | Std: {std_val:.2f}")
        print(f"   • Coefficient of Variation (CV): {cv:.2f}%")
        print(f"   • Skewness: {skewness:.2f}")
        print(f"   • Outliers Count: {outliers_count} ({outliers_pct:.2f}%)")
        
        # 🧠 Smart decision logic based on data characteristics
        print("   --------------------------------------------------")
        if abs(skewness) > 1.0 or mean_val > (median_val * 1.2):
            print("   💡 Decision: Highly Skewed Data.")
            print("      -> Avoid Mean. Use Median as central tendency.")
            print("      -> Do NOT drop outliers if they represent real high-value records (e.g., Enterprise).")
        elif outliers_pct > 15:
            print("   💡 Decision: High outlier percentage.")
            print("      -> Inspect for data entry errors or technical corruption.")
        else:
            print("   💡 Decision: Relatively Symmetric Data.")
            print("      -> Mean and Median are close; Mean can be safely used.")
        print("=" * 70)

# 🚀 Usage:
smart_numerical_diagnostics(df3, ['resolution_time_hours'])

print('=' *50)

mode_val = df3['priority'].mode()
print(f"   • Mode: {mode_val.iloc[0] if not mode_val.empty else 'N/A'}")
print("   • Distribution:")
print(df3['priority'].value_counts(normalize=True, dropna=False) * 100)

print('=' *50)

print(f"   • Median: {df3['satisfaction_score'].median()}")
print(f"   • Null Percentage: {(df3['satisfaction_score'].isnull().sum() / len(df3)) * 100:.2f}%")
print("   • Distribution:")
print(df3['satisfaction_score'].value_counts(normalize=True, dropna=False) * 100)

print('=' *50)

print(df3['escalation_flag'].value_counts(normalize=True) * 100)

print('=' *50)

# =====================================================================
# دالة فحص الهيمنة المعدلة (تعمل مع الـ mix_columns بأمان تام)
# =====================================================================
def check_mode_and_dominance(df3, cols_to_check):
    print("=" * 60)
    print("🏷️ MODE & DOMINANCE DIAGNOSTICS (NUMERICAL & CATEGORICAL)")
    print("=" * 60)
    
    for col in cols_to_check:
        if col not in df3.columns:
            print(f"Column '{col}' not found in DataFrame.")
            continue
            
        s = df3[col]
        # التحقق مما إذا كان العمود رقمياً متصلاً (كثير القيم الفريدة)
        is_continuous_numeric = pd.api.types.is_numeric_dtype(s) and s.nunique() > 20
        
        proportions = s.value_counts(normalize=True, dropna=False) * 100
        top_val = proportions.index[0]
        top_pct = proportions.iloc[0]
        
        print(f"\n🔹 Column: [{col}]")
        print(f"   • Top Value (Mode): '{top_val}' ({top_pct:.1f}%)")
        
        # منطق اتخاذ القرار الذكي
        if is_continuous_numeric:
            print("   💡 Decision: Continuous numerical column -> Bypassed (handled in numerical diagnostics).")
        else:
            # تعديل العتبة إلى 95% بدلاً من 90%
            if top_pct > 95:
                print("Decision: Dominance > 95%. Column lacks variance -> Consider Dropping.")
            elif top_pct < 5 and str(top_val) != 'nan':
                print("Decision: Class Imbalance (< 5%). Significant business flag (e.g., Escalation/Rare Event).")
            else:
                print("Decision: Balanced distribution -> Retain column.")
    print("=" * 60)

# 🚀 الاستدعاء بالطريقة التي تفضلها تماماً:
mix_columns = ['first_response_time_minutes', 'resolution_time_hours', 'priority', 'satisfaction_score', 'escalation_flag']
check_mode_and_dominance(df3, mix_columns)

######################################################################################################
print("=" * 60)
# feature_usage

print(df4['usage_count'].describe())

cv_percentage = (df4['usage_count'].std() / df4['usage_count'].mean()) * 100

print(f"Coefficient of Variation (CV): {cv_percentage:.2f}%")
# 2. المنوال (Mode)
print("Mode:", df4['usage_count'].mode()[0])

# 3. عدد القيم الشاذة (Outliers Count بـ IQR)
Q1 = df4['usage_count'].quantile(0.25)
Q3 = df4['usage_count'].quantile(0.75)
IQR = Q3 - Q1
outliers = df4[(df4['usage_count'] < (Q1 - 1.5 * IQR)) | (df4['usage_count'] > (Q3 + 1.5 * IQR))]
print("Outliers Count:", len(outliers))
outliers_pct = (len(outliers) / len(df4['usage_count'].dropna())) * 100
print(f"Outliers Percentage: {outliers_pct:.2f}%")

print("=" * 60)


print(df4['usage_duration_secs'].describe())

cv_percentage = (df4['usage_duration_secs'].std() / df4['usage_duration_secs'].mean()) * 100

print(f"Coefficient of Variation (CV): {cv_percentage:.2f}%")
# 2. المنوال (Mode)
print("Mode:", df4['usage_duration_secs'].mode()[0])

# 3. عدد القيم الشاذة (Outliers Count بـ IQR)
Q1 = df4['usage_duration_secs'].quantile(0.25)
Q3 = df4['usage_duration_secs'].quantile(0.75)
IQR = Q3 - Q1
outliers = df4[(df4['usage_duration_secs'] < (Q1 - 1.5 * IQR)) | (df4['usage_duration_secs'] > (Q3 + 1.5 * IQR))]
print("Outliers Count:", len(outliers))
outliers_pct = (len(outliers) / len(df4['usage_duration_secs'].dropna())) * 100
print(f"Outliers Percentage: {outliers_pct:.2f}%")

print("=" * 60)


print(df4['error_count'].describe())

cv_percentage = (df4['error_count'].std() / df4['error_count'].mean()) * 100

print(f"Coefficient of Variation (CV): {cv_percentage:.2f}%")
# 2. المنوال (Mode)
print("Mode:", df4['error_count'].mode()[0])

# 3. عدد القيم الشاذة (Outliers Count بـ IQR)
Q1 = df4['error_count'].quantile(0.25)
Q3 = df4['error_count'].quantile(0.75)
IQR = Q3 - Q1
outliers = df4[(df4['error_count'] < (Q1 - 1.5 * IQR)) | (df4['error_count'] > (Q3 + 1.5 * IQR))]
print("Outliers Count:", len(outliers))
outliers_pct = (len(outliers) / len(df4['error_count'].dropna())) * 100
print(f"Outliers Percentage: {outliers_pct:.2f}%")

print("=" * 60)
def apply_iqr_segmentation_errors(df4, target_col='error_count', segment_col_name='error_segment'):
    """
    Segments records into tiers using IQR bounds on error counts.
    """
    if target_col not in df4.columns:
        raise ValueError(f"Column '{target_col}' not found in DataFrame. Available columns: {list(df4.columns)}")
        
    # Calculate IQR statistics
    Q1 = df4[target_col].quantile(0.25)
    Q3 = df4[target_col].quantile(0.75)
    IQR = Q3 - Q1
    upper_bound = Q3 + 1.5 * IQR

    # Define tier assignment logic adapted for error counts
    def assign_segment(val):
        if val > upper_bound:
            return 'High-Error (Outlier)'
        elif val <= Q1:
            return 'Low-Error'
        else:
            return 'Normal'

    # Apply the segmentation function
    df4[segment_col_name] = df4[target_col].apply(assign_segment)
    
    print(f"--- Segmentation Results ({segment_col_name}) ---")
    print(df4[segment_col_name].value_counts())
    print("=" * 45)
    
    return df4

# ==========================================
# Usage (تأكد أن اسم الجدول هنا يطابق جدولك الفعلي df4 أو df_clean):
# ==========================================
df4 = apply_iqr_segmentation_errors(df4, target_col='error_count', segment_col_name='error_segment')

print('='*50)

import matplotlib.pyplot as plt
import seaborn as sns

# 1. إعداد البيانات وتنظيفها لضمان عدم وجود أخطاء
plot_data = df4.reset_index(drop=True).copy()

# 2. إنشاء نافذة الرسم
plt.figure(figsize=(10, 6))

# 3. الرسم المباشر لعمود error_count مع الـ segments
sns.scatterplot(
    data=plot_data,
    x=plot_data.index,
    y='error_count',
    hue='error_segment',
    palette='Set1',
    s=80,
    alpha=0.8
)

# 4. إظهار العنوان والمحاور
plt.title('Scatter Plot - Error Count by Segment', fontsize=14)
plt.xlabel('Observation Index', fontsize=12)
plt.ylabel('Error Count', fontsize=12)
plt.legend(title='Error Segment')
plt.grid(True, linestyle='--', alpha=0.5)

# 5. أمر الإجبار على عرض الرسمة
plt.show()

print('=' *50)

def smart_numerical_diagnostics(df4, numeric_cols):
    """
    Smart and flexible diagnostic function for any numerical column in any dataset,
    leveraging Skewness, Mean-to-Median comparison, and Segment analysis for error metrics.
    """
    print("=" * 70)
    print(" SMART NUMERICAL & DISTRIBUTION DIAGNOSTICS")
    print("=" * 70)
    
    for col in numeric_cols:
        if col not in df4.columns:
            print(f"⚠️ Column '{col}' not found in DataFrame. Skipping.")
            continue
            
        s = df4[col].dropna()
        if s.empty:
            print(f"⚠️ Column '{col}' is empty.")
            continue
            
        total_rows = len(s)
        mean_val = s.mean()
        median_val = s.median()
        std_val = s.std()
        p90_val = s.quantile(0.90)
        cv = (std_val / mean_val) * 100 if mean_val != 0 else 0
        skewness = s.skew()
        
        # Calculate outliers using IQR
        Q1 = s.quantile(0.25)
        Q3 = s.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = s[(s < lower_bound) | (s > upper_bound)]
        outliers_count = len(outliers)
        outliers_pct = (outliers_count / total_rows) * 100
        
        print(f"\n🔹 Column: [{col}]")
        print(f"   • Count: {total_rows} | Missing: {df4[col].isnull().sum()}")
        print(f"   • Mean: {mean_val:.2f} | Median: {median_val:.2f} | P90: {p90_val:.2f} | Std: {std_val:.2f}")
        print(f"   • Coefficient of Variation (CV): {cv:.2f}%")
        print(f"   • Skewness: {skewness:.2f}")
        print(f"   • Outliers Count: {outliers_count} ({outliers_pct:.2f}%)")
        
        # 🏷️ الدمج المباشر لـ Segmentation الخاصة بـ error_count داخل التشخيص
        if col == 'error_count' and 'error_segment' in df4.columns:
            print("   --------------------------------------------------")
            print("   🏷️ Segment-Based Breakdown (Error Tiers Analysis):")
            segment_stats = df4.groupby('error_segment')[col].agg(['count', 'mean', 'median', 'min', 'max'])
            for seg_name, row in segment_stats.iterrows():
                print(f"      - [{seg_name}] -> Count: {row['count']} | Mean: {row['mean']:.2f} | Median: {row['median']:.2f} | Range: [{row['min']}, {row['max']}]")

        # 🧠 Smart decision logic based on data characteristics
        print("   --------------------------------------------------")
        if abs(skewness) > 1.0 or mean_val > (median_val * 1.2):
            print("   💡 Decision: Highly Skewed Data.")
            print("      -> Avoid Mean. Use Median as central tendency.")
            print("      -> Do NOT drop outliers if they represent real high-value records.")
        elif outliers_pct > 15:
            print("   💡 Decision: High outlier percentage.")
            print("      -> Inspect for data entry errors or technical corruption.")
        else:
            print("   💡 Decision: Relatively Symmetric Data.")
            print("      -> Mean and Median are close; Mean can be safely used.")
        print("=" * 70)

# 🚀 Usage:
smart_numerical_diagnostics(df4, ['usage_count', 'usage_duration_secs', 'error_count'])

print('=' * 50)

for col in ['feature_name']:
    distribution = pd.DataFrame({
        'Count': df4[col].value_counts(dropna=False),
        'Percentage': df4[col].value_counts(
            normalize=True, dropna=False
        ) * 100
    })

    print(f'\n{col}')
    print(distribution.round(2))


print('=' * 50)

print(df4['is_beta_feature'].value_counts(normalize=True) * 100)


print('=' * 50)

def check_mode_and_dominance(df4, cols_to_check):
    print("=" * 60)
    print("🏷️ MODE & DOMINANCE DIAGNOSTICS (NUMERICAL & CATEGORICAL)")
    print("=" * 60)
    
    for col in cols_to_check:
        if col not in df4.columns:
            print(f"Column '{col}' not found in DataFrame.")
            continue
            
        s = df4[col]
        # التحقق مما إذا كان العمود رقمياً متصلاً (كثير القيم الفريدة)
        is_continuous_numeric = pd.api.types.is_numeric_dtype(s) and s.nunique() > 20
        
        proportions = s.value_counts(normalize=True, dropna=False) * 100
        top_val = proportions.index[0]
        top_pct = proportions.iloc[0]
        
        print(f"\n🔹 Column: [{col}]")
        print(f"   • Top Value (Mode): '{top_val}' ({top_pct:.1f}%)")
        
        # منطق اتخاذ القرار الذكي
        if is_continuous_numeric:
            print("   💡 Decision: Continuous numerical column -> Bypassed (handled in numerical diagnostics).")
        else:
            # تعديل العتبة إلى 95% بدلاً من 90%
            if top_pct > 95:
                print("Decision: Dominance > 95%. Column lacks variance -> Consider Dropping.")
            elif top_pct < 5 and str(top_val) != 'nan':
                print("Decision: Class Imbalance (< 5%). Significant business flag (e.g., Escalation/Rare Event).")
            else:
                print("Decision: Balanced distribution -> Retain column.")
    print("=" * 60)

mix_columns = ['usage_count', 'usage_duration_secs', 'error_count' , 'feature_name' , 'is_beta_feature']
check_mode_and_dominance(df4, mix_columns)

####################################################################################
# Bussiness questin answer

# question one  -- REPLACED (v2)
# Why: the old block summed MRR over ALL subscription rows (history, not a snapshot), used a bootstrap
# whose denominator was fixed (CI up to 114%), and never produced NRR/GRR properly.
# Now: churn is defined at SUBSCRIPTION level (end_date), MRR is a snapshot, CI is bootstrapped correctly.
from ravenstack_fixes import (load as fx_load, churn_reconciliation as fx_reconcile, q1 as fx_q1,
                              auc_report as fx_auc_report, two_prop as fx_two_prop,
                              trial_conversion as fx_trial_conversion, period_vs_cohort as fx_period_vs_cohort)
_acc, _sub, _ch, _use = fx_load()
fx_reconcile(_acc, _sub, _ch)      # shows why the 3 churn sources disagree
fx_q1(_acc, _sub)                  # GRR / NRR-proxy by plan_tier and by industry, with valid CIs
print('#' * 50)
# check
import pandas as pd
import numpy as np

print("=== 1. DUPLICATE ACCOUNTS CHECK ===")
dup_acc_count = df1["account_id"].duplicated().sum()
print("Duplicate account_id rows in accounts:", dup_acc_count)
if dup_acc_count > 0:
    print(df1[df1["account_id"].duplicated(keep=False)].head(10).to_string(index=False))

print("\n=== 2. MISSING VALUES IN SUBSCRIPTIONS ===")
null_counts = df2.isnull().sum()
null_pct = ((null_counts / len(df2)) * 100).round(2)
missing_report = pd.DataFrame({"null_count": null_counts, "null_pct": null_pct})
print(missing_report[missing_report["null_count"] > 0].to_string())

print("\n=== 3. DUPLICATE SUBSCRIPTIONS CHECK ===")
print("Exact duplicate rows in subscriptions:", df2.duplicated().sum())
sub_id_col = next((c for c in ["subscription_id", "sub_id", "id"] if c in df2.columns), None)
if sub_id_col:
    print(f"Duplicate {sub_id_col} rows:", df2[sub_id_col].duplicated().sum())

subs = df2.copy()
mrr_col = "mrr_amount" if "mrr_amount" in subs.columns else "mrr"
end_col = "end_date" if "end_date" in subs.columns else "canceled_at"

subs["mrr_num"] = pd.to_numeric(subs[mrr_col], errors="coerce")
subs["start_dt"] = pd.to_datetime(subs["start_date"], errors="coerce")
subs["end_dt"] = pd.to_datetime(subs[end_col], errors="coerce")

print("\n=== 4. UNREALISTIC MRR CHECK ===")
bad_mrr = subs[(subs["mrr_num"].isna()) | (subs["mrr_num"] <= 0)]
print("Null, zero, or negative MRR count:", len(bad_mrr))
if len(bad_mrr) > 0:
    cols_show = [c for c in [sub_id_col, "account_id", mrr_col, "start_date", end_col] if c]
    print(bad_mrr[cols_show].head(10).to_string(index=False))

print("\n=== 5. DATE LOGIC CHECK (END BEFORE START OR FUTURE) ===")
bad_dates = subs[(subs["end_dt"].notna()) & (subs["start_dt"].notna()) & (subs["end_dt"] < subs["start_dt"])]
print("Churned subscriptions with end_date < start_date:", len(bad_dates))
if len(bad_dates) > 0:
    cols_show = [c for c in [sub_id_col, "account_id", "start_date", end_col, mrr_col] if c]
    print(bad_dates[cols_show].head(10).to_string(index=False))

max_obs_date = subs[["start_dt", "end_dt"]].max().max()
print("Max observed date in subscriptions:", max_obs_date)

print("\n=== 6. ENTERPRISE x CYBERSECURITY WHALE / CONCENTRATION CHECK ===")
acc_cols = [c for c in ["account_id", "industry", "plan_tier"] if c in df1.columns and c not in subs.columns]
merged = subs.merge(
    df1[["account_id"] + acc_cols].drop_duplicates("account_id"),
    on="account_id",
    how="left"
)
merged["plan_tier"] = merged["plan_tier"].fillna("Unknown")
merged["industry"] = merged["industry"].fillna("Unknown")
merged["is_churned"] = merged["end_dt"].notna().astype(int)

ent_sec_churn = merged[
    (merged["plan_tier"] == "Enterprise")
    & (merged["industry"] == "Cybersecurity")
    & (merged["is_churned"] == 1)
]

if len(ent_sec_churn) > 0:
    acc_ranking = (
        ent_sec_churn.groupby("account_id", as_index=False)["mrr_num"]
        .sum()
        .sort_values("mrr_num", ascending=False)
    )
    tot_loss = acc_ranking["mrr_num"].sum()
    acc_ranking["share_pct"] = ((acc_ranking["mrr_num"] / tot_loss) * 100).round(2)
    acc_ranking["cum_share_pct"] = acc_ranking["share_pct"].cumsum().round(2)
    print(f"Total churn-account MRR in Enterprise x Cybersecurity: {tot_loss:,.2f} across {len(acc_ranking)} churned accounts")
    print(acc_ranking.head(10).to_string(index=False))

print('#' * 50)

# question 2
import pandas as pd
import numpy as np

# ==================================================
# 0. SETTINGS
# ==================================================

START_COL = "start_date"
END_COL = "end_date"
MRR_COL = "mrr_amount"
UPGRADE_COL = "upgrade_flag"
CHURN_COL = "churn_flag"

DATA_CUTOFF_DATE = None


def parse_bool_series(s: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False)
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().any():
        return (num.fillna(0) == 1)
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y", "t"])


# ==================================================
# 1. PREPARATION & VALIDATION
# ==================================================

required_sub_cols = ["account_id", START_COL, MRR_COL, UPGRADE_COL, CHURN_COL]
required_acc_cols = ["account_id", "industry", "plan_tier"]

missing_sub = [c for c in required_sub_cols if c not in df2.columns]
missing_acc = [c for c in required_acc_cols if c not in df1.columns]

if missing_sub or missing_acc:
    raise ValueError(
        f"Missing subscription columns: {missing_sub}\n"
        f"Missing account columns: {missing_acc}"
    )

if df1["account_id"].duplicated().any():
    raise ValueError(
        "accounts contains duplicate account_id values. "
        "Resolve the account grain before merging."
    )

acc_merge_cols = ["account_id", "industry", "plan_tier"]
sub_only_cols = [c for c in df2.columns if c not in ["industry", "plan_tier"]]

df = df2[sub_only_cols].merge(
    df1[acc_merge_cols].drop_duplicates("account_id"),
    on="account_id",
    how="left",
    validate="many_to_one"
)

if END_COL not in df.columns:
    df[END_COL] = pd.NaT

df[START_COL] = pd.to_datetime(df[START_COL], errors="coerce")
df[END_COL] = pd.to_datetime(df[END_COL], errors="coerce")
df[MRR_COL] = pd.to_numeric(df[MRR_COL], errors="coerce")

if df[START_COL].isna().any():
    raise ValueError("Missing or invalid subscription start dates.")

if df[MRR_COL].isna().any():
    raise ValueError("Missing or invalid MRR values.")

if (df[MRR_COL] < 0).any():
    raise ValueError("Negative MRR values detected.")

if (df[END_COL].dropna() < df.loc[df[END_COL].notna(), START_COL]).any():
    raise ValueError("End date precedes start date.")

df["is_upgrade"] = parse_bool_series(df[UPGRADE_COL])
df["is_churn"] = parse_bool_series(df[CHURN_COL])

max_obs_date = pd.concat([df[START_COL], df[END_COL].dropna()]).max()
cutoff_dt = pd.Timestamp(DATA_CUTOFF_DATE) if DATA_CUTOFF_DATE is not None else max_obs_date
print(f"Observed max date in data: {max_obs_date.date()} | Active cutoff date: {cutoff_dt.date()}")
print("Upgrade rows (True count):", int(df["is_upgrade"].sum()))
print("Churn rows (True count):", int(df["is_churn"].sum()))

# ==================================================
# 2. UPGRADE & CHURN DATES PER ACCOUNT
# ==================================================

upgrade_rows = df[df["is_upgrade"]].copy()
first_upgrade = (
    upgrade_rows.groupby("account_id")[START_COL]
    .min()
    .rename("upgrade_dt")
)

churn_rows = df[df["is_churn"]].copy()
churn_rows["effective_churn_dt"] = churn_rows[END_COL].fillna(churn_rows[START_COL])
churn_dates = (
    churn_rows.groupby("account_id")["effective_churn_dt"]
    .min()
    .rename("churn_dt")
)

# ==================================================
# 3. ACCOUNT-LEVEL DATA (INCLUDING MRR FOR CFO)
# ==================================================

account_info = df1[["account_id", "industry", "plan_tier"]].drop_duplicates("account_id")
first_start = df.groupby("account_id")[START_COL].min().rename("first_start")

acc_mrr = (
    df.groupby("account_id", as_index=False)
    .agg(
        total_mrr=(MRR_COL, "sum"),
        churned_mrr=(MRR_COL, lambda s: s[df.loc[s.index, "is_churn"]].sum())
    )
)

acc = (
    account_info
    .merge(first_upgrade, on="account_id", how="left")
    .merge(churn_dates, on="account_id", how="left")
    .merge(first_start, on="account_id", how="left")
    .merge(acc_mrr, on="account_id", how="left")
)

acc["total_mrr"] = acc["total_mrr"].fillna(0.0)
acc["churned_mrr"] = acc["churned_mrr"].fillna(0.0)
acc["event"] = acc["churn_dt"].notna().astype(int)
acc["has_upgraded"] = acc["upgrade_dt"].notna().astype(int)
acc["end_followup"] = acc["churn_dt"].fillna(cutoff_dt).clip(upper=cutoff_dt)
acc["duration"] = (acc["end_followup"] - acc["first_start"]).dt.days

if (acc["duration"] < 0).any():
    raise ValueError("Negative follow-up duration detected.")

# ==================================================
# 4. DESCRIPTIVE CHURN COMPARISON (LOGO & MRR)
# ==================================================

comparison = (
    acc.groupby("has_upgraded", as_index=False)
    .agg(
        accounts=("account_id", "nunique"),
        churned_accounts=("event", "sum"),
        total_mrr=("total_mrr", "sum"),
        lost_mrr=("churned_mrr", "sum")
    )
)
comparison["group"] = np.where(comparison["has_upgraded"] == 1, "Upgraded", "Non-Upgraded")
comparison["logo_churn_pct"] = np.where(
    comparison["accounts"] > 0,
    (comparison["churned_accounts"] / comparison["accounts"]) * 100,
    0.0
)
comparison["mrr_churn_pct"] = np.where(
    comparison["total_mrr"] > 0,
    (comparison["lost_mrr"] / comparison["total_mrr"]) * 100,
    0.0
)

print("\n=== 1. DESCRIPTIVE CHURN COMPARISON (LOGO & MRR) ===")
print(
    comparison[
        ["group", "accounts", "churned_accounts", "logo_churn_pct", "total_mrr", "lost_mrr", "mrr_churn_pct"]
    ].round(2).to_string(index=False)
)

# ==================================================
# 5. TIME FROM UPGRADE TO CHURN
# ==================================================

upgraded_churned = acc[(acc["has_upgraded"] == 1) & (acc["event"] == 1)].copy()
upgraded_churned["days_to_churn"] = (upgraded_churned["churn_dt"] - upgraded_churned["upgrade_dt"]).dt.days
upgraded_churned = upgraded_churned[upgraded_churned["days_to_churn"] >= 0]

print("\n=== 2. DAYS FROM UPGRADE TO CHURN ===")
if not upgraded_churned.empty:
    print(upgraded_churned["days_to_churn"].describe(percentiles=[0.25, 0.5, 0.75]).round(2).to_string())
else:
    print("No valid post-upgrade churn events.")

# ==================================================
# 6. 60-DAY POST-UPGRADE ANALYSIS
# ==================================================

up = acc[acc["upgrade_dt"].notna()].copy()
up["followup_after_upgrade"] = (cutoff_dt - up["upgrade_dt"]).dt.days

eligible = up[up["followup_after_upgrade"] >= 60].copy()
eligible["churn_within_60d"] = (
    eligible["churn_dt"].notna()
    & (eligible["churn_dt"] >= eligible["upgrade_dt"])
    & (eligible["churn_dt"] <= eligible["upgrade_dt"] + pd.Timedelta(days=60))
).astype(int)

print("\n=== 3. 60-DAY POST-UPGRADE CHURN ===")
if not eligible.empty:
    print("Eligible accounts (>=60d post-upgrade):", len(eligible))
    print("Churned within 60 days:", int(eligible["churn_within_60d"].sum()))
    print("60-day churn rate (%):", round(eligible["churn_within_60d"].mean() * 100, 2))
else:
    print("No accounts with complete 60-day follow-up.")

# ==================================================
# 7. LANDMARK ANALYSIS AT DAY 60
# ==================================================

landmark = acc[
    (acc["duration"] > 60)
    & ((acc["first_start"] + pd.Timedelta(days=60)) <= cutoff_dt)
].copy()

landmark["landmark_date"] = landmark["first_start"] + pd.Timedelta(days=60)
landmark["upgraded_by_day_60"] = (
    landmark["upgrade_dt"].notna()
    & (landmark["upgrade_dt"] <= landmark["landmark_date"])
).astype(int)
landmark["event_after_landmark"] = (
    landmark["churn_dt"].notna()
    & (landmark["churn_dt"] > landmark["landmark_date"])
).astype(int)

landmark_comparison = (
    landmark.groupby("upgraded_by_day_60", as_index=False)
    .agg(
        accounts=("account_id", "nunique"),
        churned_after_landmark=("event_after_landmark", "sum")
    )
)
landmark_comparison["group_at_day60"] = np.where(
    landmark_comparison["upgraded_by_day_60"] == 1,
    "Upgraded by Day 60",
    "Not Upgraded by Day 60"
)
landmark_comparison["churn_rate_pct"] = np.where(
    landmark_comparison["accounts"] > 0,
    (landmark_comparison["churned_after_landmark"] / landmark_comparison["accounts"]) * 100,
    0.0
)

print("\n=== 4. DAY-60 LANDMARK COMPARISON ===")
print(
    landmark_comparison[
        ["group_at_day60", "accounts", "churned_after_landmark", "churn_rate_pct"]
    ].round(2).to_string(index=False)
)

# v2: the comparison above has no uncertainty -> add CI and p-value
_lc = landmark_comparison.set_index("group_at_day60")
fx_two_prop(int(_lc.loc["Upgraded by Day 60", "churned_after_landmark"]), int(_lc.loc["Upgraded by Day 60", "accounts"]),
            int(_lc.loc["Not Upgraded by Day 60", "churned_after_landmark"]), int(_lc.loc["Not Upgraded by Day 60", "accounts"]))

# ==================================================
# 8. SEGMENT & CONFOUNDING CHECK (WITH SAMPLE SIZE)
# ==================================================

segment_check = (
    acc.groupby(["plan_tier", "industry", "has_upgraded"], as_index=False, dropna=False)
    .agg(
        accounts=("account_id", "nunique"),
        churned_accounts=("event", "sum"),
        lost_mrr=("churned_mrr", "sum")
    )
)
segment_check["logo_churn_pct"] = np.where(
    segment_check["accounts"] > 0,
    (segment_check["churned_accounts"] / segment_check["accounts"]) * 100,
    0.0
)

print("\n=== 5. SEGMENT & CONFOUNDING CHECK (SORTED BY ACCOUNTS & CHURN-ACCOUNT MRR) ===")
print(
    segment_check
    .sort_values(["accounts", "lost_mrr"], ascending=[False, False])
    .round(2)
    .head(20)
    .to_string(index=False)
)

print('#' * 50)
# check 2 

import pandas as pd
import numpy as np


def to_bool_series(s: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False)
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().any():
        return num.fillna(0) == 1
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y", "t"])


# 1. Data structure
print("=== DATA CHECK ===")
print("Accounts shape:", df1.shape)
print("Subscriptions shape:", df2.shape)
print("\nSubscriptions columns:")
print(df2.columns.tolist())

# 2. Missing values
print("\n=== MISSING VALUES (SUBSCRIPTIONS) ===")
print(df2.isnull().sum())

# 3. Duplicate records
print("\n=== DUPLICATES ===")
print("Exact duplicate rows in subscriptions:", int(df2.duplicated().sum()))
if "subscription_id" in df2.columns:
    print("Duplicate subscription_id:", int(df2["subscription_id"].duplicated().sum()))

# 4. Account check
print("\n=== ACCOUNT CHECK ===")
print("Unique account_id in subscriptions:", int(df1["account_id"].nunique()))
if "account_id" in df1.columns:
    print("Unique account_id in accounts:", int(df1["account_id"].nunique()))
    print("Duplicate account_id in accounts:", int(df1["account_id"].duplicated().sum()))

# 5. Upgrade & Churn flag check (True / False)
print("\n=== UPGRADE & CHURN FLAGS CHECK ===")
for flag_col in ["upgrade_flag", "churn_flag", "downgrade_flag", "is_trial"]:
    if flag_col in df2.columns:
        print(f"\n{flag_col} raw value counts:")
        print(df2[flag_col].value_counts(dropna=False))

# 6. Date validation
print("\n=== DATE CHECK ===")
for col in ["start_date", "end_date"]:
    if col in df2.columns:
        dt_s = pd.to_datetime(df2[col], errors="coerce")
        print(f"\n{col}:")
        print(dt_s.describe())
        print(f"Null/invalid {col} count:", int(dt_s.isna().sum()))

if "start_date" in df2.columns and "end_date" in df2.columns:
    s_dt = pd.to_datetime(df2["start_date"], errors="coerce")
    e_dt = pd.to_datetime(df2["end_date"], errors="coerce")
    invalid_range = (e_dt.notna() & s_dt.notna() & (e_dt < s_dt)).sum()
    print("\nRows where end_date < start_date:", int(invalid_range))

# 7. MRR validation
print("\n=== MRR CHECK ===")
mrr_col = "mrr_amount" if "mrr_amount" in df2.columns else "mrr"
if mrr_col in df2.columns:
    mrr_num = pd.to_numeric(df2[mrr_col], errors="coerce")
    print(mrr_num.describe())
    print("Null/invalid MRR count:", int(mrr_num.isna().sum()))
    print("Negative MRR count:", int((mrr_num < 0).sum()))
    print("Zero MRR count:", int((mrr_num == 0).sum()))

# 8. Customer-level upgrade and churn counts
print("\n=== CUSTOMER-LEVEL UPGRADE & CHURN COUNTS ===")
total_accounts = df2["account_id"].nunique()
print("Total unique accounts:", int(total_accounts))

if "upgrade_flag" in df2.columns:
    up_bool = to_bool_series(df2["upgrade_flag"])
    upgraded_accounts = df2.loc[up_bool, "account_id"].nunique()
    print("Accounts with at least one upgrade (upgrade_flag == True):", int(upgraded_accounts))
    print("Accounts with NO upgrade:", int(total_accounts - upgraded_accounts))

if "churn_flag" in df2.columns:
    ch_bool = to_bool_series(df2["churn_flag"])
    churned_accounts = df2.loc[ch_bool, "account_id"].nunique()
    print("Accounts with at least one churn (churn_flag == True):", int(churned_accounts))

if "upgrade_flag" in df2.columns and "churn_flag" in df2.columns:
    up_bool = to_bool_series(df2["upgrade_flag"])
    ch_bool = to_bool_series(df2["churn_flag"])
    up_acc_set = set(df2.loc[up_bool, "account_id"].dropna())
    ch_acc_set = set(df2.loc[ch_bool, "account_id"].dropna())
    both_acc = up_acc_set.intersection(ch_acc_set)
    print("Accounts with BOTH upgrade_flag == True and churn_flag == True:", int(len(both_acc)))


print('#' * 50)

# question 3

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

# ==========================================
# 1. LOAD DATA & PARSE DATES
# ==========================================
accounts = df1
subscriptions = df2
feature_usage = df4
churn_events = df5
support_tickets = df3

cutoff = pd.Timestamp("2024-12-31")

accounts["signup_date"] = pd.to_datetime(accounts["signup_date"])
subscriptions["start_date"] = pd.to_datetime(subscriptions["start_date"])
subscriptions["end_date"] = pd.to_datetime(subscriptions["end_date"])
churn_events["churn_date"] = pd.to_datetime(churn_events["churn_date"])
feature_usage["usage_date"] = pd.to_datetime(feature_usage["usage_date"])
support_tickets["submitted_at"] = pd.to_datetime(support_tickets["submitted_at"])

# ==========================================
# 2. COHORT, ELIGIBILITY & TARGET (DAYS 31-180)
# ==========================================
first_sub = (
    subscriptions.sort_values("start_date")
    .groupby("account_id", as_index=False)
    .agg(
        anchor_dt=("start_date", "min"),
        first_mrr=("mrr_amount", "first"),
        first_seats=("seats", "first"),
        first_plan=("plan_tier", "first"),
        first_trial=("is_trial", "first"),
        first_billing=("billing_frequency", "first"),
        first_autorenew=("auto_renew_flag", "first"),
        total_mrr=("mrr_amount", "sum"),
    )
)

acc_churn = churn_events.groupby("account_id", as_index=False).agg(
    ev_churn_dt=("churn_date", "min")
)
sub_churn = (
    subscriptions[subscriptions["churn_flag"] == True]
    .groupby("account_id", as_index=False)
    .agg(sub_churn_dt=("end_date", "min"))
)

base = (
    accounts.merge(first_sub, on="account_id", how="left")
    .merge(acc_churn, on="account_id", how="left")
    .merge(sub_churn, on="account_id", how="left")
)

base["obs_days"] = (cutoff - base["anchor_dt"]).dt.days
base["eff_churn_dt"] = base["ev_churn_dt"].fillna(base["sub_churn_dt"])
base["days_to_churn"] = (base["eff_churn_dt"] - base["anchor_dt"]).dt.days

# Survived past Day 30 & observed >= 30 days
elig_30 = base[
    (base["obs_days"] >= 30) &
    (base["days_to_churn"].isna() | (base["days_to_churn"] > 30))
].copy()

# Mature 180-day window (avoids right-censoring bias)
mature = elig_30[
    (elig_30["obs_days"] >= 180) |
    (elig_30["days_to_churn"] <= 180)
].copy()

mature["target_31_180"] = mature["days_to_churn"].between(31, 180, inclusive="both").astype(int)

# ==========================================
# 3. DAY 0-30 FEATURE ENGINEERING (NO LEAKAGE)
# ==========================================
# 3a. Feature usage in Days 0..30
fu_m = (
    feature_usage.merge(subscriptions[["subscription_id", "account_id"]], on="subscription_id", how="left")
    .merge(base[["account_id", "anchor_dt"]], on="account_id", how="left")
)
fu_m["day_num"] = (fu_m["usage_date"] - fu_m["anchor_dt"]).dt.days
fu_30 = fu_m[fu_m["day_num"].between(0, 30)].copy()

fu_agg = fu_30.groupby("account_id", as_index=False).agg(
    u_30_rows=("usage_id", "count"),
    u_30_count=("usage_count", "sum"),
    u_30_duration=("usage_duration_secs", "sum"),
    u_30_errors=("error_count", "sum"),
    u_30_features=("feature_name", "nunique"),
    u_30_active_days=("usage_date", "nunique"),
    u_first15=("usage_count", lambda s: s[fu_30.loc[s.index, "day_num"] <= 15].sum()),
    u_last15=("usage_count", lambda s: s[fu_30.loc[s.index, "day_num"] > 15].sum()),
)
fu_agg["u_30_trend"] = fu_agg["u_last15"] - fu_agg["u_first15"]
fu_agg["u_30_err_rate"] = np.where(
    fu_agg["u_30_count"] > 0,
    fu_agg["u_30_errors"] / fu_agg["u_30_count"],
    0.0,
)

# 3b. Support tickets in Days 0..30
st_m = support_tickets.merge(base[["account_id", "anchor_dt"]], on="account_id", how="left")
st_m["day_num"] = (st_m["submitted_at"] - st_m["anchor_dt"]).dt.days
st_30 = st_m[st_m["day_num"].between(0, 30)].copy()

st_agg = st_30.groupby("account_id", as_index=False).agg(
    t_30_count=("ticket_id", "count"),
    t_30_res_hrs=("resolution_time_hours", "mean"),
    t_30_frt_mins=("first_response_time_minutes", "mean"),
    t_30_csat=("satisfaction_score", "mean"),
    t_30_esc=("escalation_flag", lambda s: (s == True).sum()),
)

# 3c. Early subscription changes in Days 0..30
sub_30 = subscriptions.merge(base[["account_id", "anchor_dt"]], on="account_id", how="left")
sub_30["day_num"] = (sub_30["start_date"] - sub_30["anchor_dt"]).dt.days
sub_30_w = sub_30[sub_30["day_num"].between(0, 30)].copy()

sub_30_agg = sub_30_w.groupby("account_id", as_index=False).agg(
    early_up_30=("upgrade_flag", lambda s: int((s == True).any())),
    early_down_30=("downgrade_flag", lambda s: int((s == True).any())),
)

# Merge all features into mature cohort
df_model = (
    mature.merge(fu_agg, on="account_id", how="left")
    .merge(st_agg, on="account_id", how="left")
    .merge(sub_30_agg, on="account_id", how="left")
)

zero_fill = [
    "u_30_rows", "u_30_count", "u_30_duration", "u_30_errors",
    "u_30_features", "u_30_active_days", "u_first15", "u_last15",
    "u_30_trend", "u_30_err_rate", "t_30_count", "t_30_esc",
    "early_up_30", "early_down_30",
]
for col in zero_fill:
    df_model[col] = df_model[col].fillna(0)

df_model["has_usage_30"] = (df_model["u_30_rows"] > 0).astype(int)
df_model["has_ticket_30"] = (df_model["t_30_count"] > 0).astype(int)
df_model["first_trial"] = df_model["first_trial"].astype(int)
df_model["first_autorenew"] = df_model["first_autorenew"].astype(int)

cat_cols = ["industry", "country", "referral_source", "first_plan", "first_billing"]
num_cols = [
    "first_mrr", "first_seats", "total_mrr", "first_trial", "first_autorenew",
    "has_usage_30", "u_30_rows", "u_30_count", "u_30_duration", "u_30_errors",
    "u_30_features", "u_30_active_days", "u_30_trend", "u_30_err_rate",
    "has_ticket_30", "t_30_count", "t_30_res_hrs", "t_30_frt_mins", "t_30_csat", "t_30_esc",
    "early_up_30", "early_down_30",
]

X = df_model[cat_cols + num_cols]
y = df_model["target_31_180"]

# ==========================================
# 4. CROSS-VALIDATION & RISK SCORING
# ==========================================
prep = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
models = {
    "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
    "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_leaf=5, class_weight="balanced", random_state=42),
    "GradientBoosting": GradientBoostingClassifier(n_estimators=100, max_depth=3, min_samples_leaf=5, random_state=42),
}

for name, clf in models.items():
    pipe = Pipeline([("prep", prep), ("clf", clf)])
    scores = cross_validate(pipe, X, y, cv=cv, scoring=["roc_auc", "average_precision", "f1"])
    print(
        f"{name:18s} | ROC-AUC: {scores['test_roc_auc'].mean():.4f} | "
        f"PR-AUC: {scores['test_average_precision'].mean():.4f} | F1: {scores['test_f1'].mean():.4f}"
    )

# Fit baseline risk scorer and compute At-Risk MRR
scorer = Pipeline([
    ("prep", prep),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
])
scorer.fit(X, y)

df_model["risk_score"] = scorer.predict_proba(X)[:, 1]
df_model["at_risk_mrr"] = df_model["risk_score"] * df_model["total_mrr"]

scored_queue = df_model.sort_values(["at_risk_mrr", "risk_score"], ascending=False)[
    ["account_id", "industry", "first_plan", "total_mrr", "risk_score", "at_risk_mrr", "target_31_180"]
]
print("\nTop 10 accounts by At-Risk MRR:")
print(scored_queue.head(10).round(3).to_string(index=False))

print('#' * 50)
# check 3
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    average_precision_score,
)
from sklearn.model_selection import train_test_split

# 1. Load datasets safely
BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATA_DIR = BASE_DIR / "data" if (BASE_DIR / "data" / "ravenstack_accounts.csv").exists() else BASE_DIR

accounts = pd.read_csv(DATA_DIR / "ravenstack_accounts.csv")
subscriptions = pd.read_csv(DATA_DIR / "ravenstack_subscriptions.csv")
feature_usage = pd.read_csv(DATA_DIR / "ravenstack_feature_usage.csv")
churn_events = pd.read_csv(DATA_DIR / "ravenstack_churn_events.csv")
support_tickets = pd.read_csv(DATA_DIR / "ravenstack_support_tickets.csv")

cutoff = pd.Timestamp("2024-12-31")

# 2. Parse dates & build eligibility/target
accounts["signup_date"] = pd.to_datetime(accounts["signup_date"])
churn_events["churn_date"] = pd.to_datetime(churn_events["churn_date"])
feature_usage["usage_date"] = pd.to_datetime(feature_usage["usage_date"])

df = accounts[["account_id", "signup_date"]].copy()
df["obs_days"] = (cutoff - df["signup_date"]).dt.days

churn = churn_events.groupby("account_id")["churn_date"].min().reset_index()
df = df.merge(churn, on="account_id", how="left")
df["days_to_churn"] = (df["churn_date"] - df["signup_date"]).dt.days

df = df[
    (df["obs_days"] >= 30) &
    (df["days_to_churn"].isna() | (df["days_to_churn"] > 30))
].copy()

df["churn_31_180"] = df["days_to_churn"].between(31, 180).astype(int)

# 3. Day 0-30 usage features linked via subscriptions -> account_id
usage_sub = feature_usage.merge(
    subscriptions[["subscription_id", "account_id"]],
    on="subscription_id",
    how="inner",
)
usage = usage_sub.merge(
    accounts[["account_id", "signup_date"]],
    on="account_id",
    how="inner",
)
usage["days_since_signup"] = (usage["usage_date"] - usage["signup_date"]).dt.days
usage_30 = usage[usage["days_since_signup"].between(0, 30)]

usage_features = (
    usage_30.groupby("account_id")
    .agg(
        total_usage=("usage_id", "count"),
        active_days=("usage_date", "nunique"),
    )
    .reset_index()
)

model_df = df.merge(usage_features, on="account_id", how="left")
model_df[["total_usage", "active_days"]] = (
    model_df[["total_usage", "active_days"]].fillna(0)
)

# 4. Train & evaluate baseline Random Forest
X = model_df[["total_usage", "active_days"]]
y = model_df["churn_31_180"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced",
)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
probs = model.predict_proba(X_test)[:, 1]

# =====================================
# QUESTION 3 - EARLY WARNING MODEL CHECK
# =====================================
print("=== DATASET SHAPE ===")
print("Accounts:", accounts.shape)
print("Subscriptions:", subscriptions.shape)
print("Feature Usage:", feature_usage.shape)
print("Churn Events:", churn_events.shape)
print("Support Tickets:", support_tickets.shape)
print("Model Dataset:", model_df.shape)

print("\n=== DUPLICATE CHECK ===")
print("Duplicate account IDs:", model_df["account_id"].duplicated().sum())

print("\n=== MISSING VALUES ===")
print(model_df.isnull().sum())

print("\n=== TARGET DISTRIBUTION ===")
print(model_df["churn_31_180"].value_counts(dropna=False))
print("\nTarget Percentage:")
print((model_df["churn_31_180"].value_counts(normalize=True) * 100).round(2))

print("\n=== OBSERVATION & DAYS TO CHURN ===")
print("obs_days describe:\n", model_df["obs_days"].describe().round(2))
print(
    "Right-censored (obs_days < 180 and churn_31_180 == 0):",
    int(((model_df["obs_days"] < 180) & (model_df["churn_31_180"] == 0)).sum()),
)
print("\ndays_to_churn describe:\n", model_df["days_to_churn"].describe().round(2))

print("\n=== USAGE FEATURES ===")
print(model_df[["total_usage", "active_days"]].describe().round(2))

print("\n=== INVALID VALUES ===")
print("Negative usage:", (model_df["total_usage"] < 0).sum())
print("Negative active days:", (model_df["active_days"] < 0).sum())

print("\n=== MODEL PERFORMANCE ===")
print("ROC-AUC:", round(roc_auc_score(y_test, probs), 4))
fx_auc_report(y_test, probs)   # v2: CI + permutation test; if CI contains 0.5 -> no signal, do not publish a risk list
print("PR-AUC:", round(average_precision_score(y_test, probs), 4))
print(classification_report(y_test, predictions))

print('#' * 50)
print("question 4")
# question 4
from pathlib import Path
import numpy as np
import pandas as pd

# ==========================================
# 1. LOAD DATA
# ==========================================

accounts = df1
subscriptions = df2
churn_events = df5
support_tickets = df3

# ==========================================
# 2. VALIDATE REQUIRED COLUMNS
# ==========================================

required = {
    "accounts": ["account_id", "industry", "plan_tier", "seats"],
    "subscriptions": ["account_id", "mrr_amount"],
    "churn_events": ["account_id", "churn_date"],
    "support_tickets": [
        "account_id",
        "submitted_at",
        "first_response_time_minutes",
        "resolution_time_hours",
        "escalation_flag",
    ],
}

tables = {
    "accounts": accounts,
    "subscriptions": subscriptions,
    "churn_events": churn_events,
    "support_tickets": support_tickets,
}

for name, cols in required.items():
    missing = set(cols) - set(tables[name].columns)
    if missing:
        raise ValueError(f"{name} missing columns: {missing}")

if accounts["account_id"].duplicated().any():
    raise ValueError("accounts contains duplicate account_id values")

# ==========================================
# 3. PARSE DATES AND NUMERIC VALUES
# ==========================================

churn_events["churn_date"] = pd.to_datetime(
    churn_events["churn_date"], errors="coerce"
)

support_tickets["submitted_at"] = pd.to_datetime(
    support_tickets["submitted_at"], errors="coerce"
)

for col in ["first_response_time_minutes", "resolution_time_hours"]:
    support_tickets[col] = pd.to_numeric(
        support_tickets[col], errors="coerce"
    )

subscriptions["mrr_amount"] = pd.to_numeric(
    subscriptions["mrr_amount"], errors="coerce"
)

# ==========================================
# 4. FIRST CHURN DATE PER ACCOUNT
# ==========================================

first_churn = (
    churn_events.dropna(subset=["churn_date"])
    .groupby("account_id", as_index=False)
    .agg(churn_date=("churn_date", "min"))
)

# ==========================================
# 5. KEEP PRE-CHURN SUPPORT TICKETS
# ==========================================

tickets = support_tickets.merge(
    first_churn,
    on="account_id",
    how="left",
    validate="many_to_one",
)

valid_tickets = tickets[
    tickets["churn_date"].isna()
    | (tickets["submitted_at"].dt.date < tickets["churn_date"].dt.date)
].copy()

# ==========================================
# 6. SUPPORT MANAGER KPIs
# ==========================================

avg_response = valid_tickets["first_response_time_minutes"].mean()
avg_resolution = valid_tickets["resolution_time_hours"].mean()

known_escalations = valid_tickets["escalation_flag"].dropna()
if not known_escalations.isin([0, 1, True, False]).all():
    raise ValueError("Unexpected escalation_flag values")

escalation_rate = (
    known_escalations.astype(int).mean() * 100
    if len(known_escalations) else np.nan
)

print("\n=== SUPPORT KPIs ===")
print("Valid tickets:", len(valid_tickets))
print("Average response (minutes):", avg_response)
print("Average resolution (hours):", avg_resolution)
print("Escalation rate (%):", escalation_rate)

# ==========================================
# 7. ACCOUNT-LEVEL RESPONSE TIME
# ==========================================

acc_frt = (
    valid_tickets.groupby("account_id", as_index=False)
    .agg(
        avg_frt_mins=("first_response_time_minutes", "mean"),
        ticket_count=("submitted_at", "count"),
    )
)

# ==========================================
# 8. ACCOUNT-LEVEL MRR (AGGREGATED PER ACCOUNT)
# ==========================================

# FIX: snapshot MRR (subscriptions live on 2024-12-31), NOT the sum of subscription history
from ravenstack_fixes import active_at as _active_at, ASOF as _ASOF
acc_mrr = (
    _active_at(subscriptions.assign(start_date=pd.to_datetime(subscriptions["start_date"]), end_date=pd.to_datetime(subscriptions["end_date"])), _ASOF).groupby("account_id", as_index=False)
    .agg(mrr_amount=("mrr_amount", "sum"))
)

# ==========================================
# 9. BUILD ACCOUNT-LEVEL DATASET
# ==========================================

df = (
    accounts[["account_id", "industry", "plan_tier", "seats"]]
    .merge(first_churn, on="account_id", how="left", validate="one_to_one")
    .merge(acc_mrr, on="account_id", how="left", validate="one_to_one")
    .merge(acc_frt, on="account_id", how="left", validate="one_to_one")
)

df["churned"] = df["churn_date"].notna().astype(int)
df["mrr_amount"] = df["mrr_amount"].fillna(0.0)

# ==========================================
# 10. FAST VS SLOW RESPONSE
# ==========================================

with_tickets = df.dropna(subset=["avg_frt_mins"]).copy()
if with_tickets.empty:
    raise ValueError("No accounts have valid response-time data")

threshold = with_tickets["avg_frt_mins"].median()

with_tickets["response_speed"] = np.where(
    with_tickets["avg_frt_mins"] <= threshold,
    "Fast Response",
    "Slow Response",
)

# ==========================================
# 11. CFO FINANCIAL IMPACT
# ==========================================

lost_mrr = df.loc[df["churned"] == 1, "mrr_amount"].sum()
ticket_lost_mrr = with_tickets.loc[with_tickets["churned"] == 1, "mrr_amount"].sum()

slow_churned_mrr = with_tickets.loc[
    (with_tickets["response_speed"] == "Slow Response")
    & (with_tickets["churned"] == 1),
    "mrr_amount",
].sum()

slow_active_mrr = with_tickets.loc[
    (with_tickets["response_speed"] == "Slow Response")
    & (with_tickets["churned"] == 0),
    "mrr_amount",
].sum()

# ==========================================
# 12. FAST VS SLOW COMPARISON
# ==========================================

summary = (
    with_tickets.groupby("response_speed")
    .agg(
        accounts_count=("account_id", "nunique"),
        churned_accounts=("churned", "sum"),
        churn_rate_pct=("churned", lambda x: x.mean() * 100),
        total_mrr=("mrr_amount", "sum"),
        avg_response_minutes=("avg_frt_mins", "mean"),
    )
    .reset_index()
)

summary["lost_mrr"] = (
    with_tickets[with_tickets["churned"] == 1]
    .groupby("response_speed")["mrr_amount"]
    .sum()
    .reindex(summary["response_speed"])
    .fillna(0.0)
    .to_numpy()
)

# ==========================================
# 13. FINAL RESULTS
# ==========================================

print("\n=== CFO FINANCIAL SUMMARY ===")
print(f"Snapshot MRR of accounts with >=1 churn event (NOT lost MRR: true 12M lost MRR is in the GRR table): {lost_mrr:,.2f}")
print(f"Churn-Account MRR with Support Tickets: {ticket_lost_mrr:,.2f}")
print(f"Slow Response Churn-Account MRR: {slow_churned_mrr:,.2f}")
print(f"Slow Response Active MRR Exposure: {slow_active_mrr:,.2f}")

print("\n=== FAST VS SLOW RESPONSE ===")
print("Response threshold:", threshold, "minutes")
print(summary.round(2).to_string(index=False))

print('#' * 50)

from pathlib import Path
import numpy as np
import pandas as pd

# ==========================================
# 1. LOAD DATA & PREPARE PRE-CHURN TICKETS
# ==========================================
BASE_DIR = (
    Path(__file__).resolve().parent
    if "__file__" in globals()
    else Path.cwd()
)
DATA_DIR = (
    BASE_DIR / "data"
    if (BASE_DIR / "data" / "ravenstack_accounts.csv").exists()
    else BASE_DIR
)

accounts = pd.read_csv(DATA_DIR / "ravenstack_accounts.csv")
subscriptions = pd.read_csv(DATA_DIR / "ravenstack_subscriptions.csv")
churn_events = pd.read_csv(DATA_DIR / "ravenstack_churn_events.csv")
support_tickets = pd.read_csv(DATA_DIR / "ravenstack_support_tickets.csv")

churn_events["churn_date"] = pd.to_datetime(churn_events["churn_date"], errors="coerce")
support_tickets["submitted_at"] = pd.to_datetime(support_tickets["submitted_at"], errors="coerce")
subscriptions["mrr_amount"] = pd.to_numeric(subscriptions["mrr_amount"], errors="coerce")

first_churn = (
    churn_events.dropna(subset=["churn_date"])
    .groupby("account_id", as_index=False)
    .agg(churn_date=("churn_date", "min"))
)

# FIX: snapshot MRR (subscriptions live on 2024-12-31), NOT the sum of subscription history
from ravenstack_fixes import active_at as _active_at, ASOF as _ASOF
acc_mrr = (
    _active_at(subscriptions.assign(start_date=pd.to_datetime(subscriptions["start_date"]), end_date=pd.to_datetime(subscriptions["end_date"])), _ASOF).groupby("account_id", as_index=False)
    .agg(mrr_amount=("mrr_amount", "sum"))
)

df = (
    accounts[["account_id", "industry", "plan_tier", "seats"]]
    .merge(first_churn, on="account_id", how="left", validate="one_to_one")
    .merge(acc_mrr, on="account_id", how="left", validate="one_to_one")
)
df["mrr_amount"] = df["mrr_amount"].fillna(0.0)

tickets = support_tickets.merge(
    first_churn,
    on="account_id",
    how="left",
    validate="many_to_one",
)

valid_tickets = tickets[
    tickets["churn_date"].isna()
    | (tickets["submitted_at"].dt.date < tickets["churn_date"].dt.date)
].copy()

# ==========================================
# 2. TICKET-LEVEL MISSING CSAT
# ==========================================
valid_tickets["satisfaction_score"] = pd.to_numeric(
    valid_tickets["satisfaction_score"],
    errors="coerce"
)

total_tickets = len(valid_tickets)
missing_csat = valid_tickets["satisfaction_score"].isna().sum()
available_csat = valid_tickets["satisfaction_score"].notna().sum()

missing_pct = (
    missing_csat / total_tickets * 100
    if total_tickets > 0 else np.nan
)

print("=== TICKET-LEVEL CSAT ===")
print("Total Tickets:", total_tickets)
print("Missing CSAT:", missing_csat)
print("Available CSAT:", available_csat)
print(f"Missing Percentage: {missing_pct:.2f}%")

# ==========================================
# 3. ACCOUNT-LEVEL CSAT CLASSIFICATION
# ==========================================
csat_accounts = (
    valid_tickets.groupby("account_id", as_index=False)
    .agg(
        total_tickets=("account_id", "size"),
        csat_responses=("satisfaction_score", "count"),
        avg_csat=("satisfaction_score", "mean")
    )
)

csat_accounts["csat_status"] = np.where(
    csat_accounts["csat_responses"] > 0,
    "Rated",
    "Not Rated"
)

# ==========================================
# 4. MERGE ACCOUNT INFORMATION
# ==========================================
csat_analysis = df.merge(
    csat_accounts,
    on="account_id",
    how="left",
    validate="one_to_one"
)

csat_analysis["csat_status"] = csat_analysis["csat_status"].fillna("No Tickets")
csat_analysis["churned"] = csat_analysis["churn_date"].notna().astype(int)

# ==========================================
# 5. ACCOUNT-LEVEL CSAT DISTRIBUTION
# ==========================================
print("\n=== ACCOUNT-LEVEL CSAT DISTRIBUTION ===")

account_distribution = (
    csat_analysis["csat_status"]
    .value_counts()
    .reindex(["Rated", "Not Rated", "No Tickets"], fill_value=0)
)

account_distribution_pct = (
    account_distribution / len(csat_analysis) * 100
    if len(csat_analysis) > 0
    else account_distribution.astype(float)
)

distribution = pd.DataFrame({
    "accounts_count": account_distribution,
    "accounts_pct": account_distribution_pct
})

print(distribution.round(2).to_string())

# ==========================================
# 6. CHURN & FINANCIAL COMPARISON
# ==========================================
csat_summary = (
    csat_analysis.groupby("csat_status", as_index=False)
    .agg(
        accounts_count=("account_id", "nunique"),
        churned_accounts=("churned", "sum"),
        churn_rate_pct=("churned", lambda x: x.mean() * 100),
        avg_csat=("avg_csat", "mean"),
        total_mrr=("mrr_amount", "sum")
    )
)

lost_mrr = (
    csat_analysis[csat_analysis["churned"] == 1]
    .groupby("csat_status")["mrr_amount"]
    .sum()
)

active_mrr = (
    csat_analysis[csat_analysis["churned"] == 0]
    .groupby("csat_status")["mrr_amount"]
    .sum()
)

csat_summary["lost_mrr"] = csat_summary["csat_status"].map(lost_mrr).fillna(0.0)
csat_summary["active_mrr"] = csat_summary["csat_status"].map(active_mrr).fillna(0.0)

# ==========================================
# 7. FINAL OUTPUT
# ==========================================
order = ["Rated", "Not Rated", "No Tickets"]
csat_summary["csat_status"] = pd.Categorical(
    csat_summary["csat_status"],
    categories=order,
    ordered=True
)

csat_summary = (
    csat_summary.sort_values("csat_status")
    .reset_index(drop=True)
)

print("\n=== FINAL CSAT ACCOUNT COMPARISON ===")
print(csat_summary.round(2).to_string(index=False))

print('#' * 50)

import numpy as np
import pandas as pd

# ==========================================
# 1. PREPARE ACCOUNT DATASET WITH SEATS & SUPPORT METRICS
# ==========================================
seats_df = df.copy()
seats_df["seats"] = pd.to_numeric(seats_df["seats"], errors="coerce")
seats_df["churned"] = seats_df["churn_date"].notna().astype(int)

# Ticket volume & response time per account from valid pre-churn tickets
acc_support_full = (
    valid_tickets.groupby("account_id", as_index=False)
    .agg(
        ticket_count=("ticket_id", "nunique") if "ticket_id" in valid_tickets.columns else ("submitted_at", "count"),
        avg_frt_mins=("first_response_time_minutes", "mean"),
        avg_res_hrs=("resolution_time_hours", "mean"),
        escalated_tickets=("escalation_flag", lambda s: s.dropna().astype(int).sum()),
    )
)

seats_df = seats_df.drop(columns=[c for c in ["avg_frt_mins", "ticket_count"] if c in seats_df.columns]).merge(
    acc_support_full,
    on="account_id",
    how="left",
    validate="one_to_one",
)

seats_df["ticket_count"] = seats_df["ticket_count"].fillna(0)
seats_df["escalated_tickets"] = seats_df["escalated_tickets"].fillna(0)

# ==========================================
# 2. SEGMENT ACCOUNTS BY SEATS (QUARTILES / TIERS)
# ==========================================
valid_seats = seats_df.dropna(subset=["seats"]).copy()

# Create seat quartiles (4 balanced buckets where possible)
valid_seats["seat_tier"] = pd.qcut(
    valid_seats["seats"],
    q=4,
    duplicates="drop"
)

print("=== 1. TICKET VOLUME, CHURN & CHURN-ACCOUNT MRR BY SEAT TIER ===")
seat_tier_summary = (
    valid_seats.groupby("seat_tier", observed=False, as_index=False)
    .agg(
        accounts_count=("account_id", "nunique"),
        avg_seats=("seats", "mean"),
        avg_tickets_per_acc=("ticket_count", "mean"),
        churned_accounts=("churned", "sum"),
        churn_rate_pct=("churned", lambda x: x.mean() * 100),
        total_mrr=("mrr_amount", "sum"),
        lost_mrr=("mrr_amount", lambda x: x[valid_seats.loc[x.index, "churned"] == 1].sum()),
    )
)
print(seat_tier_summary.round(2).to_string(index=False))

# ==========================================
# 3. CONTROL FOR SEATS: FAST VS SLOW RESPONSE WITHIN EACH SEAT TIER
# ==========================================
with_t_seats = valid_seats.dropna(subset=["avg_frt_mins"]).copy()
frt_med = with_t_seats["avg_frt_mins"].median()

with_t_seats["response_speed"] = np.where(
    with_t_seats["avg_frt_mins"] <= frt_med,
    "Fast Response",
    "Slow Response",
)

print(f"\n=== 2. FAST VS SLOW CONTROLLED BY SEAT TIER (FRT Median = {frt_med:.2f} mins) ===")
controlled_summary = (
    with_t_seats.groupby(["seat_tier", "response_speed"], observed=False, as_index=False)
    .agg(
        accounts_count=("account_id", "nunique"),
        churned_accounts=("churned", "sum"),
        churn_rate_pct=("churned", lambda x: x.mean() * 100),
        avg_frt_mins=("avg_frt_mins", "mean"),
        total_mrr=("mrr_amount", "sum"),
        lost_mrr=("mrr_amount", lambda x: x[with_t_seats.loc[x.index, "churned"] == 1].sum()),
    )
)
print(controlled_summary.round(2).to_string(index=False))

# Pivot table to easily spot Churn Rate gap (Slow - Fast) per seat tier
churn_pivot = controlled_summary.pivot(
    index="seat_tier",
    columns="response_speed",
    values="churn_rate_pct"
)
if {"Slow Response", "Fast Response"}.issubset(churn_pivot.columns):
    churn_pivot["churn_gap_slow_minus_fast_pp"] = (
        churn_pivot["Slow Response"] - churn_pivot["Fast Response"]
    )

print("\n=== 3. CHURN RATE GAP (SLOW - FAST) WITHIN EACH SEAT TIER ===")
print(churn_pivot.round(2).to_string())

print('#' * 50)

from pathlib import Path
import numpy as np
import pandas as pd

# ==========================================
# 1. LOAD DATA
# ==========================================
BASE_DIR = (
    Path(__file__).resolve().parent
    if "__file__" in globals()
    else Path.cwd()
)
DATA_DIR = (
    BASE_DIR / "data"
    if (BASE_DIR / "data" / "ravenstack_accounts.csv").exists()
    else BASE_DIR
)

accounts = pd.read_csv(DATA_DIR / "ravenstack_accounts.csv")
subscriptions = pd.read_csv(DATA_DIR / "ravenstack_subscriptions.csv")
churn_events = pd.read_csv(DATA_DIR / "ravenstack_churn_events.csv")
support_tickets = pd.read_csv(DATA_DIR / "ravenstack_support_tickets.csv")

churn_events["churn_date"] = pd.to_datetime(churn_events["churn_date"], errors="coerce")
support_tickets["submitted_at"] = pd.to_datetime(support_tickets["submitted_at"], errors="coerce")
subscriptions["mrr_amount"] = pd.to_numeric(subscriptions["mrr_amount"], errors="coerce")
accounts["seats"] = pd.to_numeric(accounts["seats"], errors="coerce")
support_tickets["first_response_time_minutes"] = pd.to_numeric(
    support_tickets["first_response_time_minutes"], errors="coerce"
)
support_tickets["resolution_time_hours"] = pd.to_numeric(
    support_tickets["resolution_time_hours"], errors="coerce"
)
support_tickets["satisfaction_score"] = pd.to_numeric(
    support_tickets["satisfaction_score"], errors="coerce"
)

# ==========================================
# 2. PRE-CHURN TICKETS & ACCOUNT TABLES
# ==========================================
first_churn = (
    churn_events.dropna(subset=["churn_date"])
    .groupby("account_id", as_index=False)
    .agg(churn_date=("churn_date", "min"))
)

# FIX: snapshot MRR (subscriptions live on 2024-12-31), NOT the sum of subscription history
from ravenstack_fixes import active_at as _active_at, ASOF as _ASOF
acc_mrr = (
    _active_at(subscriptions.assign(start_date=pd.to_datetime(subscriptions["start_date"]), end_date=pd.to_datetime(subscriptions["end_date"])), _ASOF).groupby("account_id", as_index=False)
    .agg(mrr_amount=("mrr_amount", "sum"))
)

tickets_m = support_tickets.merge(
    first_churn, on="account_id", how="left", validate="many_to_one"
)
valid_tickets = tickets_m[
    tickets_m["churn_date"].isna()
    | (tickets_m["submitted_at"].dt.date < tickets_m["churn_date"].dt.date)
].copy()

acc_frt = (
    valid_tickets.groupby("account_id", as_index=False)
    .agg(
        avg_frt_mins=("first_response_time_minutes", "mean"),
        ticket_count=("submitted_at", "count"),
        escalated_tickets=("escalation_flag", lambda s: s.dropna().astype(int).sum()),
        csat_responses=("satisfaction_score", "count"),
    )
)

df = (
    accounts[["account_id", "industry", "plan_tier", "seats"]]
    .merge(first_churn, on="account_id", how="left", validate="one_to_one")
    .merge(acc_mrr, on="account_id", how="left", validate="one_to_one")
    .merge(acc_frt, on="account_id", how="left", validate="one_to_one")
)
df["mrr_amount"] = df["mrr_amount"].fillna(0.0)
df["churned"] = df["churn_date"].notna().astype(int)
df["ticket_count"] = df["ticket_count"].fillna(0)
df["escalated_tickets"] = df["escalated_tickets"].fillna(0)
df["csat_responses"] = df["csat_responses"].fillna(0)

# ==========================================
# 3. RUN AUDIT CHECKS
# ==========================================
audit_rows = []

# Check 1: Unique accounts & pre-churn filtering
n_accounts = len(accounts)
n_unique_acc = accounts["account_id"].nunique()
n_valid_tickets = len(valid_tickets)
audit_rows.append({
    "check": "1. Accounts & Pre-Churn Tickets",
    "value": f"Accounts={n_unique_acc}/{n_accounts} | Valid Tickets={n_valid_tickets}/{len(support_tickets)}",
    "status": "PASS" if (n_unique_acc == n_accounts and n_valid_tickets == 1610) else "CHECK",
})

# Check 2: Support KPIs
avg_frt = valid_tickets["first_response_time_minutes"].mean()
avg_res = valid_tickets["resolution_time_hours"].mean()
esc_known = valid_tickets["escalation_flag"].dropna().astype(int)
esc_rate = esc_known.mean() * 100 if len(esc_known) else np.nan
audit_rows.append({
    "check": "2. Support KPIs",
    "value": f"FRT={avg_frt:.2f}m | Res={avg_res:.2f}h | Esc={esc_rate:.2f}%",
    "status": "PASS" if (round(avg_frt, 2) == 88.22 and round(avg_res, 2) == 36.03 and round(esc_rate, 2) == 4.41) else "CHECK",
})

# Check 3: Fast vs Slow Response & CFO Revenue at Risk
with_t = df[df["avg_frt_mins"].notna()].copy()
med_frt = with_t["avg_frt_mins"].median()
with_t["speed"] = np.where(with_t["avg_frt_mins"] <= med_frt, "Fast Response", "Slow Response")

fast_churn = with_t.loc[with_t["speed"] == "Fast Response", "churned"].mean() * 100
slow_churn = with_t.loc[with_t["speed"] == "Slow Response", "churned"].mean() * 100
total_lost_mrr = df.loc[df["churned"] == 1, "mrr_amount"].sum()
slow_lost_mrr = with_t.loc[(with_t["speed"] == "Slow Response") & (with_t["churned"] == 1), "mrr_amount"].sum()
slow_active_mrr = with_t.loc[(with_t["speed"] == "Slow Response") & (with_t["churned"] == 0), "mrr_amount"].sum()

audit_rows.append({
    "check": "3. Fast vs Slow & CFO MRR",
    "value": f"Fast={fast_churn:.2f}% vs Slow={slow_churn:.2f}% | ChurnAcctMRR={total_lost_mrr:,.0f} | SlowActive={slow_active_mrr:,.0f}",
    "status": "PASS" if (slow_churn > fast_churn) else "CHECK",
})

# Check 4: Missing CSAT & CSAT Status Churn Rates
missing_csat_cnt = int(valid_tickets["satisfaction_score"].isna().sum())
missing_csat_pct = missing_csat_cnt / len(valid_tickets) * 100
df["csat_status"] = np.where(
    df["ticket_count"] == 0,
    "No Tickets",
    np.where(df["csat_responses"] > 0, "Rated", "Not Rated"),
)
rated_churn = df.loc[df["csat_status"] == "Rated", "churned"].mean() * 100
not_rated_churn = df.loc[df["csat_status"] == "Not Rated", "churned"].mean() * 100
no_t_churn = df.loc[df["csat_status"] == "No Tickets", "churned"].mean() * 100

audit_rows.append({
    "check": "4. Missing CSAT & Churn",
    "value": f"Missing={missing_csat_cnt} ({missing_csat_pct:.2f}%) | Rated={rated_churn:.2f}% | NotRated={not_rated_churn:.2f}% | NoTickets={no_t_churn:.2f}%",
    "status": "PASS" if (round(missing_csat_pct, 2) == 41.06 and not_rated_churn > rated_churn) else "CHECK",
})

# Check 5: Seats Control
valid_seats = df.dropna(subset=["seats"]).copy()
valid_seats["seat_tier"] = pd.qcut(valid_seats["seats"], q=4, duplicates="drop")
tier_tickets = valid_seats.groupby("seat_tier", observed=False)["ticket_count"].mean()
tier_spread = float(tier_tickets.max() - tier_tickets.min())

with_t_seats = valid_seats.dropna(subset=["avg_frt_mins"]).copy()
with_t_seats["speed"] = np.where(with_t_seats["avg_frt_mins"] <= med_frt, "Fast Response", "Slow Response")
piv = with_t_seats.groupby(["seat_tier", "speed"], observed=False)["churned"].mean().unstack() * 100
gap_series = (piv["Slow Response"] - piv["Fast Response"]).round(2)

audit_rows.append({
    "check": "5. Seats Control",
    "value": f"TicketSpread={tier_spread:.2f} | Gaps(Slow-Fast)={gap_series.to_dict()}",
    "status": "PASS" if (tier_spread < 0.25 and len(gap_series) == 4) else "CHECK",
})

audit_df = pd.DataFrame(audit_rows)
print("=== QUESTION 4 FULL AUDIT CHECK ===")
print(audit_df.to_string(index=False))


print('#' * 50)
# question 5
from pathlib import Path
import numpy as np
import pandas as pd

# ==========================================
# 1. LOAD DATA
# ==========================================
BASE_DIR = (
    Path(__file__).resolve().parent
    if "__file__" in globals()
    else Path.cwd()
)
DATA_DIR = (
    BASE_DIR / "data"
    if (BASE_DIR / "data" / "ravenstack_accounts.csv").exists()
    else BASE_DIR
)

accounts = pd.read_csv(DATA_DIR / "ravenstack_accounts.csv")
subscriptions = pd.read_csv(DATA_DIR / "ravenstack_subscriptions.csv")
churn_events = pd.read_csv(DATA_DIR / "ravenstack_churn_events.csv")
support_tickets = pd.read_csv(DATA_DIR / "ravenstack_support_tickets.csv")

usage_path = DATA_DIR / "ravenstack_feature_usage.csv"
usage = (
    pd.read_csv(usage_path)
    if usage_path.exists()
    else pd.DataFrame(columns=["subscription_id", "usage_date", "usage_count", "error_count"])
)

for tbl in [accounts, subscriptions, churn_events, support_tickets, usage]:
    tbl.columns = [c.strip().lower() for c in tbl.columns]

# ==========================================
# 2. CHURN EVENTS, REFUNDS & SUBSCRIPTION MRR
# ==========================================
churn_events["churn_date"] = pd.to_datetime(churn_events["churn_date"], errors="coerce")
churn_events["refund_amount_usd"] = pd.to_numeric(
    churn_events.get("refund_amount_usd", 0.0), errors="coerce"
).fillna(0.0)

first_churn = (
    churn_events.dropna(subset=["account_id", "churn_date"])
    .sort_values(["account_id", "churn_date"])
    .groupby("account_id", as_index=False)
    .first()
)

# Note: dataset has NO discount column; use mrr_amount and refund_amount_usd only
subscriptions["mrr_amount"] = pd.to_numeric(
    subscriptions.get("mrr_amount", 0.0), errors="coerce"
).fillna(0.0)
for dcol in ["start_date", "end_date"]:
    if dcol in subscriptions.columns:
        subscriptions[dcol] = pd.to_datetime(subscriptions[dcol], errors="coerce")

# FIX: snapshot MRR (subscriptions live on 2024-12-31), NOT the sum of subscription history
from ravenstack_fixes import active_at as _active_at, ASOF as _ASOF
acc_mrr = (
    _active_at(subscriptions.assign(start_date=pd.to_datetime(subscriptions["start_date"]), end_date=pd.to_datetime(subscriptions["end_date"])), _ASOF).groupby("account_id", as_index=False)
    .agg(mrr_amount=("mrr_amount", "sum"))
)

# ==========================================
# 3. DOWNGRADE METRICS (ALL ACCOUNTS & 60-DAY PRE-CHURN)
# ==========================================
is_dg = pd.Series(False, index=subscriptions.index)
if "downgrade_flag" in subscriptions.columns:
    is_dg = is_dg | subscriptions["downgrade_flag"].fillna(False).astype(bool)

if not is_dg.any():
    sub_sorted = subscriptions.sort_values(
        ["account_id"] + (["start_date"] if "start_date" in subscriptions.columns else [])
    )
    prev_mrr = sub_sorted.groupby("account_id")["mrr_amount"].shift(1)
    is_dg = (sub_sorted["mrr_amount"] < prev_mrr).reindex(subscriptions.index, fill_value=False)

subs_dg = subscriptions.assign(is_downgrade=is_dg).merge(
    first_churn[["account_id", "churn_date"]], on="account_id", how="left"
)

dg_any = (
    subs_dg[subs_dg["is_downgrade"]]
    .groupby("account_id", as_index=False)
    .agg(downgrades_any=("is_downgrade", "size"))
)

dg_date_col = (
    "start_date"
    if "start_date" in subs_dg.columns
    else ("end_date" if "end_date" in subs_dg.columns else None)
)
if dg_date_col is not None:
    pre_dg = subs_dg[
        subs_dg["is_downgrade"]
        & subs_dg["churn_date"].notna()
        & subs_dg[dg_date_col].notna()
        & (subs_dg[dg_date_col] < subs_dg["churn_date"])
    ].copy()
    pre_dg["days_before_churn"] = (pre_dg["churn_date"] - pre_dg[dg_date_col]).dt.days
    pre_dg_60 = pre_dg[pre_dg["days_before_churn"].between(0, 60)]
else:
    pre_dg = subs_dg[subs_dg["is_downgrade"] & subs_dg["churn_date"].notna()].copy()
    pre_dg["days_before_churn"] = np.nan
    pre_dg_60 = pre_dg

dg_60d = (
    pre_dg_60.groupby("account_id", as_index=False)
    .agg(downgrades_60d=("is_downgrade", "size"))
)

# ==========================================
# 4. 60-DAY PRE-CHURN SUPPORT TICKETS
# ==========================================
support_tickets["submitted_at"] = pd.to_datetime(support_tickets["submitted_at"], errors="coerce")
for c in ["first_response_time_minutes", "resolution_time_hours", "satisfaction_score"]:
    if c in support_tickets.columns:
        support_tickets[c] = pd.to_numeric(support_tickets[c], errors="coerce")

t_churn = support_tickets.merge(
    first_churn[["account_id", "churn_date"]], on="account_id", how="inner"
).copy()
t_churn["days_before_churn"] = (t_churn["churn_date"] - t_churn["submitted_at"]).dt.days
t_60d = t_churn[t_churn["days_before_churn"].between(0, 60)].copy()

tickets_60d = (
    t_60d.groupby("account_id", as_index=False)
    .agg(
        tickets_60d=("account_id", "size"),
        escalations_60d=(
            "escalation_flag",
            lambda s: s.dropna().astype(int).sum(),
        )
        if "escalation_flag" in t_60d.columns
        else ("account_id", "size"),
    )
)

# ==========================================
# 5. 60-DAY PRE-CHURN USAGE (VIA subscription_id -> account_id)
# ==========================================
usage_60d = pd.DataFrame(
    columns=["account_id", "usage_60d", "usage_delta_last30_vs_prev30", "error_count_60d"]
)

if not usage.empty and "subscription_id" in usage.columns and "usage_date" in usage.columns:
    usage["usage_date"] = pd.to_datetime(usage["usage_date"], errors="coerce")
    usage["usage_count"] = pd.to_numeric(usage.get("usage_count", 0.0), errors="coerce").fillna(0.0)
    usage["error_count"] = pd.to_numeric(usage.get("error_count", 0.0), errors="coerce").fillna(0.0)

    sub_acc_map = subscriptions[["subscription_id", "account_id"]].drop_duplicates()
    u_acc = usage.merge(sub_acc_map, on="subscription_id", how="inner")
    u_churn = u_acc.merge(first_churn[["account_id", "churn_date"]], on="account_id", how="inner").copy()
    u_churn["days_before_churn"] = (u_churn["churn_date"] - u_churn["usage_date"]).dt.days

    u_60 = u_churn[u_churn["days_before_churn"].between(0, 60)].copy()
    if not u_60.empty:
        tot_u = (
            u_60.groupby("account_id", as_index=False)
            .agg(
                usage_60d=("usage_count", "sum"),
                error_count_60d=("error_count", "sum"),
            )
        )
        prev_30 = (
            u_60[u_60["days_before_churn"].between(31, 60)]
            .groupby("account_id")["usage_count"]
            .sum()
        )
        last_30 = (
            u_60[u_60["days_before_churn"].between(0, 30)]
            .groupby("account_id")["usage_count"]
            .sum()
        )
        delta_u = (
            last_30.reindex(tot_u["account_id"], fill_value=0)
            - prev_30.reindex(tot_u["account_id"], fill_value=0)
        ).values
        usage_60d = tot_u.assign(usage_delta_last30_vs_prev30=delta_u)

# ==========================================
# 6. UNIFIED CHURN TABLE & BALANCED TRUE REASON SCORING
# ==========================================
churn_df = (
    first_churn[["account_id", "churn_date", "reason_code", "feedback_text", "refund_amount_usd"]]
    .merge(accounts[["account_id", "plan_tier", "seats"]], on="account_id", how="left", validate="one_to_one")
    .merge(acc_mrr, on="account_id", how="left", validate="one_to_one")
    .merge(dg_any, on="account_id", how="left", validate="one_to_one")
    .merge(dg_60d, on="account_id", how="left", validate="one_to_one")
    .merge(tickets_60d, on="account_id", how="left", validate="one_to_one")
    .merge(usage_60d, on="account_id", how="left", validate="one_to_one")
)

for col in [
    "mrr_amount",
    "refund_amount_usd",
    "downgrades_any",
    "downgrades_60d",
    "tickets_60d",
    "escalations_60d",
    "usage_60d",
    "usage_delta_last30_vs_prev30",
    "error_count_60d",
]:
    churn_df[col] = churn_df[col].fillna(0.0)

err_high = max(1.0, float(churn_df["error_count_60d"].quantile(0.75)))
tkt_high = max(1.0, float(churn_df["tickets_60d"].quantile(0.75)))
pos_usage = churn_df.loc[churn_df["usage_60d"] > 0, "usage_60d"]
low_u_cut = float(pos_usage.quantile(0.25)) if not pos_usage.empty else 0.0

fb_s = churn_df["feedback_text"].astype(str).str.lower()
rc_s = churn_df["reason_code"].astype(str).str.lower()

support_score = (
    np.where(
        churn_df["tickets_60d"] >= tkt_high,
        2.0,
        np.where(churn_df["tickets_60d"] > 0, 1.0, 0.0),
    )
    + np.where(churn_df["escalations_60d"] > 0, 2.0, 0.0)
    + np.where(churn_df["error_count_60d"] >= err_high, 2.0, 0.0)
    + np.where(fb_s.str.contains("support|bug|issue|ticket|slow|response|help|error", na=False), 1.5, 0.0)
    + np.where(rc_s.str.contains("support|bug|product|service", na=False), 1.5, 0.0)
)

price_score = (
    np.where(churn_df["downgrades_60d"] > 0, 2.5, 0.0)
    + np.where(churn_df["refund_amount_usd"] > 0, 2.0, 0.0)
    + np.where(
        fb_s.str.contains("price|cost|expensive|budget|downgrade|plan|value|roi|refund", na=False),
        1.5,
        0.0,
    )
    + np.where(rc_s.str.contains("price|cost|budget|value", na=False), 1.5, 0.0)
)

usage_score = (
    np.where(churn_df["usage_delta_last30_vs_prev30"] < 0, 2.0, 0.0)
    + np.where((churn_df["usage_60d"] > 0) & (churn_df["usage_60d"] <= low_u_cut), 2.0, 0.0)
    + np.where(fb_s.str.contains("use|usage|adopt|feature|inactive|need", na=False), 1.5, 0.0)
    + np.where(rc_s.str.contains("usage|adopt|feature|competitor", na=False), 1.5, 0.0)
)

score_matrix = np.column_stack([support_score, price_score, usage_score])
max_scores = score_matrix.max(axis=1)
best_idx = score_matrix.argmax(axis=1)
reason_labels = [
    "Support & Product Friction",
    "Price, Downgrade & Value Pressure",
    "Usage Drop & Low Adoption",
]

churn_df["true_reason"] = np.where(
    max_scores > 0,
    [reason_labels[i] for i in best_idx],
    churn_df["reason_code"].fillna("Other / Unspecified").astype(str),
)

# ==========================================
# 7. PRINT CRO OUTPUTS
# ==========================================
print("=== 1. DECLARED REASON VS 60-DAY PRE-CHURN BEHAVIOR ===")
print(
    churn_df.groupby("reason_code", as_index=False, dropna=False)
    .agg(
        churned_accounts=("account_id", "nunique"),
        avg_usage_60d=("usage_60d", "mean"),
        avg_usage_delta_30d=("usage_delta_last30_vs_prev30", "mean"),
        avg_errors_60d=("error_count_60d", "mean"),
        avg_tickets_60d=("tickets_60d", "mean"),
        pct_dg_60d=("downgrades_60d", lambda s: (s > 0).mean() * 100),
        avg_refund_usd=("refund_amount_usd", "mean"),
        lost_mrr=("mrr_amount", "sum"),
    )
    .round(2)
    .to_string(index=False)
)

print("\n=== 2. DOWNGRADE ROLE (ALL ACCOUNTS) ===")
all_acc = (
    accounts[["account_id"]]
    .merge(first_churn[["account_id", "churn_date"]], on="account_id", how="left", validate="one_to_one")
    .merge(acc_mrr, on="account_id", how="left", validate="one_to_one")
    .merge(dg_any, on="account_id", how="left", validate="one_to_one")
)
all_acc["mrr_amount"] = all_acc["mrr_amount"].fillna(0.0)
all_acc["had_downgrade"] = all_acc["downgrades_any"].fillna(0.0) > 0
all_acc["churned"] = all_acc["churn_date"].notna().astype(int)

print(
    all_acc.groupby("had_downgrade", as_index=False)
    .agg(
        accounts=("account_id", "nunique"),
        churned_accounts=("churned", "sum"),
        churn_rate_pct=("churned", lambda s: s.mean() * 100),
        avg_mrr=("mrr_amount", "mean"),
        lost_mrr=("mrr_amount", lambda s: s[all_acc.loc[s.index, "churned"] == 1].sum()),
    )
    .round(2)
    .to_string(index=False)
)

pos_days = pre_dg["days_before_churn"].dropna()
pos_days = pos_days[pos_days >= 0]
if not pos_days.empty:
    print(
        f"Pre-churn downgrades (days_before_churn >= 0): "
        f"median={pos_days.median():.1f}d | within 60d={(pos_days <= 60).mean()*100:.1f}%"
    )

print("\n=== 3. CHURN-ACCOUNT MRR BY TRUE REASON ===")
tot_lost = churn_df["mrr_amount"].sum()
true_tbl = (
    churn_df.groupby("true_reason", as_index=False)
    .agg(
        churned_accounts=("account_id", "nunique"),
        lost_mrr=("mrr_amount", "sum"),
        total_refund_usd=("refund_amount_usd", "sum"),
        avg_usage_60d=("usage_60d", "mean"),
        avg_errors_60d=("error_count_60d", "mean"),
        avg_tickets_60d=("tickets_60d", "mean"),
        pct_dg_60d=("downgrades_60d", lambda s: (s > 0).mean() * 100),
    )
)
true_tbl["lost_mrr_share_pct"] = np.where(
    tot_lost > 0, true_tbl["lost_mrr"] / tot_lost * 100, 0.0
)
true_tbl = true_tbl.sort_values("lost_mrr", ascending=False).reset_index(drop=True)
print(true_tbl.round(2).to_string(index=False))

print("\n=== 4. HYPOTHETICAL RETENTION BUDGET & RECOVERY SCENARIOS (10% / 20% / 30%) ===")
# Explicit CRO Assumptions:
# 1. Hypothetical retention budget envelope = 10% of Total Churn-Account MRR.
# 2. Allocated proportionally across true reasons based on Churn-Account MRR share.
# 3. Recovery scenarios apply 10%, 20%, and 30% recovery rates to each reason's Churn-Account MRR.
BUDGET_RATE = 0.10
RECOVERY_RATES = [0.10, 0.20, 0.30]

ret_df = true_tbl[["true_reason", "lost_mrr", "lost_mrr_share_pct"]].copy()
ret_df["allocated_budget"] = ret_df["lost_mrr"] * BUDGET_RATE
for r in RECOVERY_RATES:
    ret_df[f"recovered_mrr_{int(r*100)}pct"] = ret_df["lost_mrr"] * r

print(
    f"Assumptions -> Budget = {BUDGET_RATE*100:.0f}% of Churn-Account MRR ({tot_lost*BUDGET_RATE:,.2f}) "
    f"| Proportional Allocation | Recovery: 10%, 20%, 30%"
)
print(ret_df.round(2).to_string(index=False))

print('#' * 50)
# check

import numpy as np
import pandas as pd

print("=== SANITY CHECK 1: ACCOUNT & CHURN-ACCOUNT MRR RECONCILIATION ===")
expected_churned = first_churn["account_id"].nunique()
actual_churned = churn_df["account_id"].nunique()
expected_lost_mrr = round(float(churn_df["mrr_amount"].sum()), 2)
tbl_lost_mrr = round(float(true_tbl["lost_mrr"].sum()), 2)
tbl_share_sum = round(float(true_tbl["lost_mrr_share_pct"].sum()), 2)

print(f"Unique churned accounts -> first_churn: {expected_churned} | churn_df: {actual_churned} | diff: {actual_churned - expected_churned}")
print(f"Total Churn-Account MRR -> churn_df: {expected_lost_mrr:,.2f} | true_tbl: {tbl_lost_mrr:,.2f} | diff: {tbl_lost_mrr - expected_lost_mrr:,.2f}")
print(f"Sum of Churn-Account MRR Share (%): {tbl_share_sum:.2f}%")

print("\n=== SANITY CHECK 2: RETENTION BUDGET & RECOVERY RECONCILIATION ===")
budget_sum = round(float(ret_df["allocated_budget"].sum()), 2)
expected_budget = round(expected_lost_mrr * BUDGET_RATE, 2)
rec_10_sum = round(float(ret_df["recovered_mrr_10pct"].sum()), 2)
rec_20_sum = round(float(ret_df["recovered_mrr_20pct"].sum()), 2)
rec_30_sum = round(float(ret_df["recovered_mrr_30pct"].sum()), 2)

print(f"Allocated budget sum: {budget_sum:,.2f} | Expected ({BUDGET_RATE*100:.0f}% of Churn-Account MRR): {expected_budget:,.2f} | diff: {budget_sum - expected_budget:,.2f}")
print(f"Recovered MRR sums -> 10%: {rec_10_sum:,.2f} | 20%: {rec_20_sum:,.2f} | 30%: {rec_30_sum:,.2f}")

print("\n=== SANITY CHECK 3: BEHAVIORAL WINDOW & DATA CONSTRAINTS ===")
if "days_before_churn" in t_60d.columns and not t_60d.empty:
    print(f"Tickets 60d days_before_churn range: [{t_60d['days_before_churn'].min()}, {t_60d['days_before_churn'].max()}]")
if "u_60" in locals() and not u_60.empty:
    print(f"Usage 60d days_before_churn range: [{u_60['days_before_churn'].min()}, {u_60['days_before_churn'].max()}]")
print(f"Any negative MRR in churn_df? {(churn_df['mrr_amount'] < 0).any()}")
print(f"Any null true_reason? {churn_df['true_reason'].isna().any()}")
print(f"Refund column used: refund_amount_usd (total=${churn_df['refund_amount_usd'].sum():,.2f}) | No discount column assumed.")

print('#' * 50)
# question 6

from pathlib import Path
import numpy as np
import pandas as pd

# ==========================================
# 1. LOAD DATA
# ==========================================
BASE_DIR = (
    Path(__file__).resolve().parent
    if "__file__" in globals()
    else Path.cwd()
)
DATA_DIR = (
    BASE_DIR / "data"
    if (BASE_DIR / "data" / "ravenstack_accounts.csv").exists()
    else BASE_DIR
)

accounts = pd.read_csv(DATA_DIR / "ravenstack_accounts.csv")
subscriptions = pd.read_csv(DATA_DIR / "ravenstack_subscriptions.csv")
churn_events = pd.read_csv(DATA_DIR / "ravenstack_churn_events.csv")
usage = pd.read_csv(DATA_DIR / "ravenstack_feature_usage.csv")

for tbl in [accounts, subscriptions, churn_events, usage]:
    tbl.columns = [c.strip().lower() for c in tbl.columns]

# ==========================================
# 2. PREPARE OUTCOME (RETENTION) & TENURE
# ==========================================
churn_events["churn_date"] = pd.to_datetime(churn_events["churn_date"], errors="coerce")
first_churn = (
    churn_events.dropna(subset=["account_id", "churn_date"])
    .sort_values(["account_id", "churn_date"])
    .groupby("account_id", as_index=False)
    .first()
)[["account_id", "churn_date"]]

accounts["signup_date"] = pd.to_datetime(accounts["signup_date"], errors="coerce")
subscriptions["start_date"] = pd.to_datetime(subscriptions.get("start_date"), errors="coerce")
subscriptions["end_date"] = pd.to_datetime(subscriptions.get("end_date"), errors="coerce")
subscriptions["seats"] = pd.to_numeric(subscriptions.get("seats", np.nan), errors="coerce")

sub_summary = (
    subscriptions.groupby("account_id", as_index=False)
    .agg(
        sub_start=("start_date", "min"),
        sub_end=("end_date", "max"),
        sub_seats=("seats", "max"),
        sub_plan=("plan_tier", "last"),
    )
)

df = (
    accounts.merge(first_churn, on="account_id", how="left", validate="one_to_one")
    .merge(sub_summary, on="account_id", how="left", validate="one_to_one")
)

df["plan_tier"] = df["plan_tier"].fillna(df["sub_plan"]).fillna("Unknown").astype(str)
df["seats"] = pd.to_numeric(df["seats"], errors="coerce").fillna(df["sub_seats"]).fillna(1.0)

churn_flag_num = pd.to_numeric(df.get("churn_flag", 0), errors="coerce").fillna(0)
df["churned"] = ((df["churn_date"].notna()) | (churn_flag_num > 0)).astype(int)
df["retained"] = (1 - df["churned"]).astype(float)

usage["usage_date"] = pd.to_datetime(usage["usage_date"], errors="coerce")
max_obs_date = pd.concat([
    df["churn_date"].dropna(),
    subscriptions["end_date"].dropna(),
    subscriptions["start_date"].dropna(),
    usage["usage_date"].dropna(),
]).max()

start_ref = df["signup_date"].fillna(df["sub_start"]).fillna(max_obs_date)
end_ref = df["churn_date"].fillna(df["sub_end"]).fillna(max_obs_date)
df["tenure_days"] = (end_ref - start_ref).dt.days.clip(lower=0).fillna(0.0)

# ==========================================
# 3. LINK USAGE VIA subscription_id & COMPUTE CORE METRICS
# ==========================================
usage["usage_count"] = pd.to_numeric(usage.get("usage_count", 0.0), errors="coerce").fillna(0.0)
usage["error_count"] = pd.to_numeric(usage.get("error_count", 0.0), errors="coerce").fillna(0.0)
usage["is_beta_feature"] = usage.get("is_beta_feature", False).fillna(False).astype(bool)

sub_acc_map = subscriptions[["subscription_id", "account_id"]].drop_duplicates()
u_acc = usage.merge(sub_acc_map, on="subscription_id", how="inner").merge(
    first_churn, on="account_id", how="left"
)
# Prevent post-churn leakage
u_acc = u_acc[
    u_acc["churn_date"].isna()
    | u_acc["usage_date"].isna()
    | (u_acc["usage_date"] <= u_acc["churn_date"])
].copy()

acc_u = (
    u_acc.groupby("account_id", as_index=False)
    .agg(
        total_usage=("usage_count", "sum"),
        total_errors=("error_count", "sum"),
        beta_usage=("usage_count", lambda s: s[u_acc.loc[s.index, "is_beta_feature"]].sum()),
        beta_errors=("error_count", lambda s: s[u_acc.loc[s.index, "is_beta_feature"]].sum()),
        beta_events=("is_beta_feature", lambda s: int(s.sum())),
    )
)

df = df.merge(acc_u, on="account_id", how="left", validate="one_to_one")
for col in ["total_usage", "total_errors", "beta_usage", "beta_errors", "beta_events"]:
    df[col] = df[col].fillna(0.0)

df["used_beta"] = df["beta_events"] > 0
df["beta_share_pct"] = np.where(
    df["total_usage"] > 0, (df["beta_usage"] / df["total_usage"]) * 100.0, 0.0
)

non_beta_usage = (df["total_usage"] - df["beta_usage"]).clip(lower=0.0)
non_beta_errors = (df["total_errors"] - df["beta_errors"]).clip(lower=0.0)

df["beta_error_rate_pct"] = np.where(
    df["beta_usage"] > 0, (df["beta_errors"] / df["beta_usage"]) * 100.0, np.nan
)
df["non_beta_error_rate_pct"] = np.where(
    non_beta_usage > 0, (non_beta_errors / non_beta_usage) * 100.0, np.nan
)

pos_beta_err = df.loc[df["used_beta"] & df["beta_error_rate_pct"].notna(), "beta_error_rate_pct"]
err_threshold_pct = float(pos_beta_err.median()) if not pos_beta_err.empty else 0.0

df["quality_segment"] = np.where(
    ~df["used_beta"],
    "Non-Beta (Baseline)",
    np.where(
        df["beta_error_rate_pct"].fillna(0.0) > err_threshold_pct,
        "Beta - High Error Rate (Trust Burn)",
        "Beta - Low/Zero Error Rate (Loyalty)",
    ),
)

# ==========================================
# 4. PRINT METRICS 1 TO 4
# ==========================================
print("=== M1: BETA ADOPTION RATE (%) BY plan_tier ===")
m1_plan = (
    df.groupby("plan_tier", as_index=False)
    .agg(
        accounts=("account_id", "nunique"),
        beta_adoption_pct=("used_beta", lambda s: s.mean() * 100),
        retention_pct=("retained", lambda s: s.mean() * 100),
    )
    .sort_values("beta_adoption_pct", ascending=False)
)
print(m1_plan.round(2).to_string(index=False))

print("\n=== M2: MEDIAN SEATS & TENURE (BETA VS NON-BETA) ===")
m2_sel = (
    df.groupby("used_beta", as_index=False)
    .agg(
        accounts=("account_id", "nunique"),
        median_seats=("seats", "median"),
        median_tenure_days=("tenure_days", "median"),
        raw_retention_pct=("retained", lambda s: s.mean() * 100),
    )
)
print(m2_sel.round(2).to_string(index=False))

print("\n=== M3: BETA USAGE INTENSITY & ERROR RATE (%) ===")
m3_int_err = pd.DataFrame({
    "metric": [
        "Avg Beta Usage Count (all beta users)",
        "Median Beta Share of Total Usage (%)",
        "Beta Error Rate (%)",
        "Non-Beta Error Rate (%)",
    ],
    "value": [
        round(float(df.loc[df["used_beta"], "beta_usage"].mean()), 2),
        round(float(df.loc[df["used_beta"], "beta_share_pct"].median()), 2),
        round(float(np.nanmean(df.loc[df["used_beta"], "beta_error_rate_pct"])), 2),
        round(float(np.nanmean(df["non_beta_error_rate_pct"])), 2),
    ],
})
print(m3_int_err.to_string(index=False))

print("\n=== M4: SEGMENTED RETENTION RATE (%) — QUALITY VS BASELINE ===")
m4_seg = (
    df.groupby("quality_segment", as_index=False)
    .agg(
        accounts=("account_id", "nunique"),
        retention_pct=("retained", lambda s: s.mean() * 100),
        avg_beta_usage=("beta_usage", "mean"),
        avg_beta_error_rate_pct=("beta_error_rate_pct", lambda s: np.nanmean(s)),
    )
)
print(m4_seg.round(2).to_string(index=False))

# ==========================================
# 5. METRICS 5, 6 & 7: RAW LIFT, ADJUSTED LIFT (95% CI) & SUBGROUP LIFT
# ==========================================
work = df.copy()
work["seats_q"] = pd.qcut(work["seats"].rank(method="first"), q=4, labels=False, duplicates="drop")
work["tenure_q"] = pd.qcut(work["tenure_days"].rank(method="first"), q=4, labels=False, duplicates="drop")
work["stratum"] = (
    work["plan_tier"].astype(str)
    + "_"
    + work["seats_q"].astype(str)
    + "_"
    + work["tenure_q"].astype(str)
)

X_feat = pd.get_dummies(
    work[["plan_tier", "seats_q", "tenure_q"]],
    columns=["plan_tier", "seats_q", "tenure_q"],
    drop_first=True,
    dtype=float,
)
X_feat["seats_z"] = (work["seats"] - work["seats"].mean()) / (work["seats"].std() + 1e-9)
X_feat["tenure_z"] = (work["tenure_days"] - work["tenure_days"].mean()) / (work["tenure_days"].std() + 1e-9)
X_num = X_feat.apply(pd.to_numeric, errors="coerce").fillna(0.0).astype(float)
t_vec = work["used_beta"].astype(float).values

try:
    from sklearn.linear_model import LogisticRegression
    model_ps = LogisticRegression(max_iter=1000)
    model_ps.fit(X_num, t_vec)
    ps_hat = model_ps.predict_proba(X_num)[:, 1]
except Exception:
    X_design = np.column_stack([np.ones(len(X_num)), X_num.to_numpy(dtype=float)])
    w = np.zeros(X_design.shape[1], dtype=float)
    for _ in range(30):
        p = 1.0 / (1.0 + np.exp(-np.clip(X_design @ w, -30.0, 30.0)))
        g = X_design.T @ (t_vec - p) - 1e-2 * w
        h = (X_design.T * (p * (1.0 - p))) @ X_design + 1e-2 * np.eye(X_design.shape[1])
        w = w + np.linalg.solve(h, g)
    ps_hat = 1.0 / (1.0 + np.exp(-np.clip(X_design @ w, -30.0, 30.0)))

work["ps"] = np.clip(ps_hat, 0.02, 0.98)

def calc_att_strat(sub_df):
    t = sub_df["used_beta"].astype(int).values
    y = sub_df["retained"].values
    s_arr = sub_df["stratum"].values
    tot_t = t.sum()
    if tot_t == 0:
        return np.nan
    acc_eff = 0.0
    for st in np.unique(s_arr):
        m = s_arr == st
        n1 = t[m].sum()
        n0 = (1 - t[m]).sum()
        if n1 > 0 and n0 > 0:
            acc_eff += (n1 / tot_t) * (y[m][t[m] == 1].mean() - y[m][t[m] == 0].mean())
    return float(acc_eff)

def calc_ate_ipw(sub_df):
    t = sub_df["used_beta"].astype(float).values
    y = sub_df["retained"].values
    e = sub_df["ps"].values
    pt = t.mean()
    if pt <= 0 or pt >= 1:
        return np.nan
    w1 = np.where(t == 1.0, pt / e, 0.0)
    w0 = np.where(t == 0.0, (1.0 - pt) / (1.0 - e), 0.0)
    return float((np.sum(w1 * y) / np.sum(w1)) - (np.sum(w0 * y) / np.sum(w0)))

raw_lift_pp = float(
    (work.loc[work["used_beta"], "retained"].mean() - work.loc[~work["used_beta"], "retained"].mean()) * 100.0
)

rng = np.random.default_rng(42)
att_boot, ate_boot = [], []
n_rows = len(work)
for _ in range(1000):
    boot_sample = work.iloc[rng.integers(0, n_rows, size=n_rows)]
    v_att = calc_att_strat(boot_sample)
    v_ate = calc_ate_ipw(boot_sample)
    if not np.isnan(v_att):
        att_boot.append(v_att * 100.0)
    if not np.isnan(v_ate):
        ate_boot.append(v_ate * 100.0)

att_est = calc_att_strat(work) * 100.0
att_ci = np.percentile(att_boot, [2.5, 97.5])
ate_est = calc_ate_ipw(work) * 100.0
ate_ci = np.percentile(ate_boot, [2.5, 97.5])

print("\n=== M5 & M6: RAW LIFT VS ADJUSTED LIFT (95% CI, PERCENTAGE POINTS) ===")
m5_m6 = pd.DataFrame({
    "metric": [
        "M5: Raw Retention Lift (Beta - Non-Beta)",
        "M6a: Stratified ATT (plan_tier, seats, tenure)",
        "M6b: Propensity IPW ATE (plan_tier, seats, tenure)",
    ],
    "lift_pp": [round(raw_lift_pp, 2), round(att_est, 2), round(ate_est, 2)],
    "ci_95_low_pp": [np.nan, round(float(att_ci[0]), 2), round(float(ate_ci[0]), 2)],
    "ci_95_high_pp": [np.nan, round(float(att_ci[1]), 2), round(float(ate_ci[1]), 2)],
})
print(m5_m6.to_string(index=False))

print("\n=== M7: SUBGROUP RETENTION LIFT BY plan_tier (PERCENTAGE POINTS) ===")
sub_rows = []
for tier, g in work.groupby("plan_tier"):
    b_grp = g.loc[g["used_beta"], "retained"]
    nb_grp = g.loc[~g["used_beta"], "retained"]
    lift_tier = (b_grp.mean() - nb_grp.mean()) * 100.0 if (len(b_grp) > 0 and len(nb_grp) > 0) else np.nan
    sub_rows.append({
        "plan_tier": tier,
        "accounts": len(g),
        "beta_users": int(g["used_beta"].sum()),
        "beta_ret_pct": round(float(b_grp.mean() * 100.0), 2) if len(b_grp) > 0 else np.nan,
        "non_beta_ret_pct": round(float(nb_grp.mean() * 100.0), 2) if len(nb_grp) > 0 else np.nan,
        "subgroup_lift_pp": round(float(lift_tier), 2) if pd.notna(lift_tier) else np.nan,
    })
print(pd.DataFrame(sub_rows).to_string(index=False))
print("=== EXTRA CHECK A: SUBGROUP LIFT BY TENURE (ABOVE VS BELOW MEDIAN) ===")
ten_med = work["tenure_days"].median()
work["tenure_grp"] = np.where(work["tenure_days"] >= ten_med, "Longer Tenure (>= Median)", "Shorter Tenure (< Median)")
for grp, g in work.groupby("tenure_grp"):
    b = g.loc[g["used_beta"], "retained"]
    nb = g.loc[~g["used_beta"], "retained"]
    lift = (b.mean() - nb.mean()) * 100.0 if (len(b) > 0 and len(nb) > 0) else np.nan
    print(f"{grp:28s} | n={len(g):3d} | beta_n={int(g['used_beta'].sum()):3d} | non_beta_n={int((~g['used_beta']).sum()):2d} | lift_pp={lift:+.2f}")

print("\n=== EXTRA CHECK B: EFFECTIVE SAMPLE SIZE (ESS) AFTER IPW ===")
t = work["used_beta"].astype(float).values
e = work["ps"].values
pt = t.mean()
w = np.where(t == 1.0, pt / e, (1.0 - pt) / (1.0 - e))
ess = (np.sum(w) ** 2) / np.sum(w ** 2)
print(f"Total accounts: {len(work)} | Non-Beta accounts: {int((~work['used_beta']).sum())} | IPW Effective Sample Size (ESS): {ess:.1f}")

print('#' *50)
# check
print("=== ROBUSTNESS CHECK 1: ACTIVE USERS ONLY (total_usage > 0) ===")
active_df = work[work["total_usage"] > 0].copy()
for flag, g in active_df.groupby("used_beta"):
    print(
        f"used_beta={str(flag):5s} | n={len(g):3d} | "
        f"retention={g['retained'].mean()*100:5.2f}% | "
        f"median_usage={g['total_usage'].median():6.1f} | "
        f"median_tenure={g['tenure_days'].median():5.1f}"
    )
if active_df["used_beta"].nunique() == 2:
    act_lift = (
        active_df.loc[active_df["used_beta"], "retained"].mean()
        - active_df.loc[~active_df["used_beta"], "retained"].mean()
    ) * 100.0
    print(f"Active-only raw retention lift: {act_lift:+.2f} pp")

print("\n=== ROBUSTNESS CHECK 2: IPW WEIGHTS & TRIMMED ATE ===")
t_arr = work["used_beta"].astype(float).values
e_arr = work["ps"].values
pt_arr = t_arr.mean()
raw_w = np.where(t_arr == 1.0, pt_arr / e_arr, (1.0 - pt_arr) / (1.0 - e_arr))
print(
    f"IPW weights -> min={raw_w.min():.2f}, median={np.median(raw_w):.2f}, "
    f"p95={np.percentile(raw_w, 95):.2f}, max={raw_w.max():.2f}"
)
# Trim extreme top/bottom 2% propensity scores
keep = (e_arr >= np.percentile(e_arr, 2)) & (e_arr <= np.percentile(e_arr, 98))
trim_ate = calc_ate_ipw(work[keep]) * 100.0
print(f"Trimmed IPW ATE (2%-98% ps overlap): {trim_ate:+.2f} pp (kept {keep.sum()}/{len(work)} accounts)")

print("\n=== ROBUSTNESS CHECK 3: ERROR RATE SENSITIVITY (ZERO VS POSITIVE VS TOP 25%) ===")
beta_only = df[df["used_beta"]].copy()
beta_err_vals = beta_only["beta_error_rate_pct"].fillna(0.0)
p75_err = float(np.percentile(beta_err_vals, 75))

beta_only["err_rule_zero"] = np.where(beta_err_vals == 0.0, "Zero Error (0%)", "Any Error (>0%)")
beta_only["err_rule_top25"] = np.where(beta_err_vals >= p75_err, f"Top 25% Error (>={p75_err:.2f}%)", "Below Top 25% Error")

for col_name in ["err_rule_zero", "err_rule_top25"]:
    print(f"\n-- Split by {col_name} --")
    print(
        beta_only.groupby(col_name, as_index=False)
        .agg(
            accounts=("account_id", "nunique"),
            retention_pct=("retained", lambda s: s.mean() * 100),
            avg_beta_usage=("beta_usage", "mean"),
            avg_tenure_days=("tenure_days", "mean"),
        )
        .round(2)
        .to_string(index=False)
    )

print("\n=== ROBUSTNESS CHECK 4: TOP BETA FEATURES BY ERROR RATE & USAGE ===")
beta_u = u_acc[u_acc["is_beta_feature"]].copy()
if not beta_u.empty and "feature_name" in beta_u.columns:
    feat_tbl = (
        beta_u.groupby("feature_name", as_index=False)
        .agg(
            accounts=("account_id", "nunique"),
            total_beta_usage=("usage_count", "sum"),
            total_beta_errors=("error_count", "sum"),
        )
    )
    feat_tbl["beta_error_rate_pct"] = np.where(
        feat_tbl["total_beta_usage"] > 0,
        (feat_tbl["total_beta_errors"] / feat_tbl["total_beta_usage"]) * 100.0,
        0.0,
    )
    print(
        feat_tbl.sort_values(["beta_error_rate_pct", "total_beta_usage"], ascending=[False, False])
        .head(10)
        .round(2)
        .to_string(index=False)
    )

print('#' * 50)
# question 7

from pathlib import Path
import numpy as np
import pandas as pd

# ==========================================
# 1. LOAD DATA
# ==========================================
BASE_DIR = (
    Path(__file__).resolve().parent
    if "__file__" in globals()
    else Path.cwd()
)
DATA_DIR = (
    BASE_DIR / "data"
    if (BASE_DIR / "data" / "ravenstack_accounts.csv").exists()
    else BASE_DIR
)

accounts = pd.read_csv(DATA_DIR / "ravenstack_accounts.csv")
subscriptions = pd.read_csv(DATA_DIR / "ravenstack_subscriptions.csv")
churn_events = pd.read_csv(DATA_DIR / "ravenstack_churn_events.csv")

for tbl in [accounts, subscriptions, churn_events]:
    tbl.columns = [c.strip().lower() for c in tbl.columns]

# ==========================================
# 2. CLEAN DATES, CHURN, TRIAL FLAG & MRR
# ==========================================
accounts["signup_date"] = pd.to_datetime(accounts.get("signup_date"), errors="coerce")
accounts["referral_source"] = (
    accounts.get("referral_source", pd.Series("Unknown", index=accounts.index))
    .fillna("Unknown")
    .astype(str)
    .str.strip()
    .replace("", "Unknown")
)

churn_events["churn_date"] = pd.to_datetime(churn_events.get("churn_date"), errors="coerce")
first_churn = (
    churn_events.dropna(subset=["account_id", "churn_date"])
    .sort_values(["account_id", "churn_date"])
    .groupby("account_id", as_index=False)
    .first()[["account_id", "churn_date"]]
)

subscriptions["start_date"] = pd.to_datetime(subscriptions.get("start_date"), errors="coerce")
subscriptions["end_date"] = pd.to_datetime(subscriptions.get("end_date"), errors="coerce")
subscriptions["mrr_clean"] = pd.to_numeric(
    subscriptions.get("mrr_amount", subscriptions.get("mrr", 0.0)), errors="coerce"
).fillna(0.0)

is_trial_flag = (
    subscriptions.get("is_trial", pd.Series(False, index=subscriptions.index))
    .fillna(False)
    .astype(bool)
)
trial_subs = subscriptions[is_trial_flag].copy()
paid_subs = subscriptions[(~is_trial_flag) & (subscriptions["mrr_clean"] > 0)].copy()

# ==========================================
# 3. FUNNEL, TIME-TO-CONVERT & 12M LTV PER ACCOUNT
# ==========================================
trial_starts = (
    trial_subs.dropna(subset=["account_id", "start_date"])
    .sort_values(["account_id", "start_date"])
    .groupby("account_id", as_index=False)["start_date"]
    .min()
    .rename(columns={"start_date": "trial_start_date"})
)

paid_first = (
    paid_subs.dropna(subset=["account_id", "start_date"])
    .sort_values(["account_id", "start_date"])
    .groupby("account_id", as_index=False)
    .first()[["account_id", "start_date", "mrr_clean"]]
    .rename(columns={"start_date": "paid_start_date", "mrr_clean": "initial_paid_mrr"})
)

paid_avg_mrr = (
    paid_subs.groupby("account_id", as_index=False)["mrr_clean"]
    .mean()
    .rename(columns={"mrr_clean": "avg_paid_mrr"})
)

df = (
    accounts.drop_duplicates(subset=["account_id"])
    .merge(first_churn, on="account_id", how="left")
    .merge(trial_starts, on="account_id", how="left")
    .merge(paid_first, on="account_id", how="left")
    .merge(paid_avg_mrr, on="account_id", how="left")
)

max_obs_date = pd.concat([
    df["signup_date"].dropna(),
    df["churn_date"].dropna(),
    subscriptions["start_date"].dropna(),
    subscriptions["end_date"].dropna(),
]).max()

df["started_trial"] = df["trial_start_date"].notna()
df["converted_paid"] = df["paid_start_date"].notna()
df["trial_to_paid_flag"] = df["started_trial"] & df["converted_paid"]

ttc_days = (df["paid_start_date"] - df["trial_start_date"]).dt.days.astype(float)
df["time_to_convert_days"] = np.where(
    df["trial_to_paid_flag"] & ttc_days.notna(),
    np.maximum(ttc_days, 0.0),
    np.nan,
)

start_12m = df["paid_start_date"].fillna(df["signup_date"]).fillna(max_obs_date)
end_12m = np.minimum(
    df["churn_date"].fillna(max_obs_date),
    start_12m + pd.Timedelta(days=365),
)
active_days_12m = (end_12m - start_12m).dt.days.clip(lower=0, upper=365).fillna(0.0)
active_months_12m = active_days_12m / (365.0 / 12.0)

mrr_used = df["avg_paid_mrr"].fillna(df["initial_paid_mrr"]).fillna(0.0)
df["ltv_12m"] = np.where(df["converted_paid"], mrr_used * active_months_12m, 0.0)

# ==========================================
# 4. CHANNEL SUMMARY & BREAK-EVEN CAC (LTV:CAC = 3:1)
# ==========================================
rows = []
for ch, g in df.groupby("referral_source", dropna=False):
    n_acc = len(g)
    n_trial = int(g["started_trial"].sum())
    n_trial_paid = int(g["trial_to_paid_flag"].sum())
    n_paid_total = int(g["converted_paid"].sum())

    trial_conv_pct = (n_trial_paid / n_trial * 100.0) if n_trial > 0 else np.nan
    all_to_paid_pct = (n_paid_total / n_acc * 100.0) if n_acc > 0 else 0.0

    ttc_s = g.loc[g["trial_to_paid_flag"], "time_to_convert_days"].dropna()
    med_ttc = float(ttc_s.median()) if not ttc_s.empty else np.nan
    mean_ttc = float(ttc_s.mean()) if not ttc_s.empty else np.nan

    ltv_12m_acc = float(g["ltv_12m"].mean())
    ltv_12m_paid = float(g.loc[g["converted_paid"], "ltv_12m"].mean()) if n_paid_total > 0 else 0.0
    max_cac_3to1 = ltv_12m_acc / 3.0

    rows.append({
        "referral_source": ch,
        "accounts": n_acc,
        "trial_accounts": n_trial,
        "trial_to_paid_accts": n_trial_paid,
        "paid_total_accts": n_paid_total,
        "trial_to_paid_pct": round(trial_conv_pct, 2) if pd.notna(trial_conv_pct) else np.nan,
        "all_to_paid_pct": round(all_to_paid_pct, 2),
        "median_ttc_days": round(med_ttc, 1) if pd.notna(med_ttc) else np.nan,
        "mean_ttc_days": round(mean_ttc, 1) if pd.notna(mean_ttc) else np.nan,
        "ltv_12m_per_acc": round(ltv_12m_acc, 2),
        "ltv_12m_per_paid": round(ltv_12m_paid, 2),
        "max_cac_3to1_X": round(max_cac_3to1, 2),
    })

ch_summary = pd.DataFrame(rows).sort_values("max_cac_3to1_X", ascending=False)
print("=== CHANNEL FUNNEL, TIME-TO-CONVERT, 12M LTV & MAX CAC (3:1) ===")
print(ch_summary.to_string(index=False))

# ==========================================
# 5. CUT DECISION TABLE (IF ACTUAL CAC > X IN CHANNEL Y -> CUT)
# ==========================================
cut_rows = []
for _, r in ch_summary.iterrows():
    x_val = r["max_cac_3to1_X"]
    cut_rows.append({
        "channel_Y": r["referral_source"],
        "max_cac_X_3to1": x_val,
        "trial_to_paid_pct": r["trial_to_paid_pct"],
        "median_ttc_days": r["median_ttc_days"],
        "ltv_12m_per_acc": r["ltv_12m_per_acc"],
        "cut_rule": f"If actual CAC > {x_val:.2f} in {r['referral_source']}, cut channel",
    })

cut_df = pd.DataFrame(cut_rows)
print("\n=== CAC CUT DECISION TABLE ===")
print(cut_df.to_string(index=False))

print(df.groupby("referral_source")["time_to_convert_days"].describe(percentiles=[0.25, 0.5, 0.75, 0.9]))
print("\n12M LTV summary:")
print(df.groupby("referral_source")["ltv_12m"].describe(percentiles=[0.25, 0.5, 0.75]))

print('#' *50)
#check 7
print("=== CHECK 1: 12M LTV & MAX CAC (3:1) — MEAN VS MEDIAN VS P95-CAPPED ===")
c1_rows = []
for ch, g in df.groupby("referral_source", dropna=False):
    s = g["ltv_12m"]
    p95_val = float(np.percentile(s, 95))
    s_cap95 = np.minimum(s, p95_val)

    c1_rows.append({
        "referral_source": ch,
        "mean_ltv_12m": round(float(s.mean()), 2),
        "median_ltv_12m": round(float(s.median()), 2),
        "p95_capped_ltv_12m": round(float(s_cap95.mean()), 2),
        "max_cac_mean_3to1": round(float(s.mean()) / 3.0, 2),
        "max_cac_median_3to1": round(float(s.median()) / 3.0, 2),
        "max_cac_p95cap_3to1": round(float(s_cap95.mean()) / 3.0, 2),
    })
print(pd.DataFrame(c1_rows).sort_values("max_cac_mean_3to1", ascending=False).to_string(index=False))

print("\n=== CHECK 2: SUBSCRIPTION COUNT, OVERLAP & POST-CHURN DATES ===")
sub_per_acc = subscriptions.groupby("account_id").size()
print("Paid subs per account -> min:", sub_per_acc.min(), "median:", sub_per_acc.median(), "max:", sub_per_acc.max())

chk_churn = df[df["churn_date"].notna() & df["paid_start_date"].notna()]
post_churn_paid = int((chk_churn["paid_start_date"] > chk_churn["churn_date"]).sum())
print("Accounts with paid_start_date > churn_date:", post_churn_paid)

overlap_sub = subscriptions[subscriptions["end_date"].notna() & (subscriptions["end_date"] < subscriptions["start_date"])]
print("Subscriptions with end_date < start_date:", len(overlap_sub))
print("Max active_days_12m in df:", float(active_days_12m.max()))

print("\n=== CHECK 3: TIME-TO-CONVERT SENSITIVITY (TTC > 0 DAYS & SIGNUP ANCHOR) ===")
ttc_pos = df[df["trial_to_paid_flag"] & (df["time_to_convert_days"] > 0)]
print(
    ttc_pos.groupby("referral_source")["time_to_convert_days"]
    .agg(n_pos_ttc="count", mean_pos_ttc="mean", median_pos_ttc="median", p90_pos_ttc=lambda x: np.percentile(x, 90))
    .round(1)
    .to_string()
)

df["ttc_from_signup_days"] = np.where(
    df["converted_paid"] & df["signup_date"].notna(),
    np.maximum((df["paid_start_date"] - df["signup_date"]).dt.days.astype(float), 0.0),
    np.nan,
)
print("\nTTC from signup_date (converted accounts):")
print(
    df[df["converted_paid"]]
    .groupby("referral_source")["ttc_from_signup_days"]
    .agg(mean_signup_ttc="mean", median_signup_ttc="median", p90_signup_ttc=lambda x: np.percentile(x, 90))
    .round(1)
    .to_string()
)

print("\n=== CHECK 4: DIRECT PAID VS TRIAL-TO-PAID BREAKDOWN ===")
c4_rows = []
for ch, g in df.groupby("referral_source", dropna=False):
    n_acc = len(g)
    n_t = int(g["started_trial"].sum())
    n_tp = int(g["trial_to_paid_flag"].sum())
    n_direct_paid = int((g["converted_paid"] & (~g["started_trial"])).sum())
    c4_rows.append({
        "referral_source": ch,
        "accounts": n_acc,
        "started_trial": n_t,
        "trial_to_paid": n_tp,
        "trial_to_paid_pct": round(n_tp / n_t * 100.0, 2) if n_t > 0 else np.nan,
        "direct_paid_no_trial": n_direct_paid,
        "direct_paid_pct": round(n_direct_paid / n_acc * 100.0, 2) if n_acc > 0 else 0.0,
    })
print(pd.DataFrame(c4_rows).to_string(index=False))
print('#' * 50)
# question 8
from pathlib import Path
import numpy as np
import pandas as pd

# ==========================================
# 1. LOAD DATA
# ==========================================
BASE_DIR = (
    Path(__file__).resolve().parent
    if "__file__" in globals()
    else Path.cwd()
)
DATA_DIR = (
    BASE_DIR / "data"
    if (BASE_DIR / "data" / "ravenstack_accounts.csv").exists()
    else BASE_DIR
)

accounts = pd.read_csv(DATA_DIR / "ravenstack_accounts.csv")
subscriptions = pd.read_csv(DATA_DIR / "ravenstack_subscriptions.csv")
churn_events = pd.read_csv(DATA_DIR / "ravenstack_churn_events.csv")

for tbl in [accounts, subscriptions, churn_events]:
    tbl.columns = [c.strip().lower() for c in tbl.columns]

# ==========================================
# 2. CLEAN DATES, MRR & CENSORING DATE
# ==========================================
accounts["signup_date"] = pd.to_datetime(accounts.get("signup_date"), errors="coerce")
subscriptions["start_date"] = pd.to_datetime(subscriptions.get("start_date"), errors="coerce")
subscriptions["end_date"] = pd.to_datetime(subscriptions.get("end_date"), errors="coerce")
churn_events["churn_date"] = pd.to_datetime(churn_events.get("churn_date"), errors="coerce")

subscriptions["mrr_clean"] = pd.to_numeric(
    subscriptions.get("mrr_amount", subscriptions.get("mrr", 0.0)), errors="coerce"
).fillna(0.0)

censoring_date = pd.concat([
    accounts["signup_date"].dropna(),
    subscriptions["start_date"].dropna(),
    subscriptions["end_date"].dropna(),
    churn_events["churn_date"].dropna(),
]).max()

print("Censoring Date (Max Date in Dataset):", censoring_date.strftime("%Y-%m-%d"))

# ==========================================
# 3. ACCOUNT SURVIVAL & STRICT COHORT MATRIX (30 / 60 / 90 DAYS)
# ==========================================
first_churn = (
    churn_events.dropna(subset=["account_id", "churn_date"])
    .sort_values(["account_id", "churn_date"])
    .groupby("account_id", as_index=False)
    .first()[["account_id", "churn_date"]]
    .rename(columns={"churn_date": "first_churn_date"})
)

df_coh = (
    accounts.drop_duplicates(subset=["account_id"])
    .dropna(subset=["signup_date"])
    .merge(first_churn, on="account_id", how="left")
)

df_coh["cohort_period"] = df_coh["signup_date"].dt.to_period("M")
df_coh["cohort_month"] = df_coh["cohort_period"].astype(str)
df_coh["cohort_end_date"] = df_coh["cohort_period"].dt.to_timestamp(how="end").dt.normalize()

df_coh["end_or_censor"] = df_coh["first_churn_date"].fillna(censoring_date)
df_coh["survived_days"] = (df_coh["end_or_censor"] - df_coh["signup_date"]).dt.days.clip(lower=0)

horizons = [30, 60, 90]
strict_rows = []

for cm, g in df_coh.groupby("cohort_month"):
    c_end = g["cohort_end_date"].iloc[0]
    row = {
        "cohort_month": cm,
        "cohort_size": len(g),
        "days_since_cohort_end": int((censoring_date - c_end).days),
    }
    for h in horizons:
        is_full_cohort = (censoring_date - c_end).days >= h
        if is_full_cohort:
            ret_pct = float((g["survived_days"] >= h).mean() * 100.0)
            row[f"ret_{h}d_pct"] = round(ret_pct, 2)
            row[f"status_{h}d"] = "Complete"
        else:
            row[f"ret_{h}d_pct"] = np.nan
            row[f"status_{h}d"] = "Censored"
    strict_rows.append(row)

cohort_matrix = pd.DataFrame(strict_rows).sort_values("cohort_month")
print("\n=== MONTHLY SIGNUP COHORT RETENTION MATRIX (30 / 60 / 90 DAYS, STRICT RIGHT-CENSORED) ===")
print(cohort_matrix.to_string(index=False))

# ==========================================
# 4. COHORT RETENTION TREND SUMMARY
# ==========================================
print("\n=== COHORT RETENTION TREND SUMMARY (COMPLETED COHORTS ONLY) ===")
for h in horizons:
    sub = cohort_matrix.dropna(subset=[f"ret_{h}d_pct"]).copy()
    sub["idx"] = np.arange(len(sub))
    if len(sub) >= 3:
        slope = float(np.polyfit(sub["idx"], sub[f"ret_{h}d_pct"], 1)[0])
        corr = float(sub["idx"].corr(sub[f"ret_{h}d_pct"], method="spearman"))
        first_3_avg = float(sub[f"ret_{h}d_pct"].iloc[:3].mean())
        last_3_avg = float(sub[f"ret_{h}d_pct"].iloc[-3:].mean())
        print(
            f"Horizon {h}d -> Full Cohorts: {len(sub)} (up to {sub['cohort_month'].iloc[-1]}), "
            f"First-3 Avg: {first_3_avg:.2f}%, Last-3 Avg: {last_3_avg:.2f}%, "
            f"Slope: {slope:+.2f} pp/mo, Spearman r: {corr:+.3f}"
        )

# ==========================================
# 5. NATURAL REACTIVATION (is_reactivation) & WIN-BACK BREAK-EVEN
# ==========================================
ce = churn_events.copy()
has_react_col = "is_reactivation" in ce.columns
ce["is_react_bool"] = (
    ce["is_reactivation"].fillna(False).astype(bool)
    if has_react_col
    else pd.Series(False, index=ce.index)
)

ce_sorted = ce.sort_values(["account_id", "churn_date"]).copy()
ce_sorted["prev_churn_date"] = ce_sorted.groupby("account_id")["churn_date"].shift(1)

react_events = ce_sorted[ce_sorted["is_react_bool"]].copy()
react_events["gap_from_prev_churn_days"] = (
    react_events["churn_date"] - react_events["prev_churn_date"]
).dt.days

all_churn_accts = set(ce["account_id"].dropna().unique())
react_accts = set(react_events["account_id"].dropna().unique())

react_first_ev = (
    react_events.dropna(subset=["account_id"])
    .groupby("account_id", as_index=False)
    .agg(
        react_event_date=("churn_date", "min"),
        prev_churn_date=("prev_churn_date", "min"),
        gap_days=("gap_from_prev_churn_days", "min"),
    )
)

paid_subs = subscriptions[subscriptions["mrr_clean"] > 0].copy()
react_paid = paid_subs.merge(react_first_ev, on="account_id", how="inner")

after_subs = react_paid[
    react_paid["react_event_date"].notna() & (react_paid["start_date"] >= react_paid["react_event_date"])
]
if len(after_subs) == 0:
    after_subs = react_paid

react_ltv_df = (
    after_subs.assign(eff_end=lambda d: d["end_date"].fillna(censoring_date))
    .groupby("account_id", as_index=False)
    .agg(
        post_mrr=("mrr_clean", "mean"),
        post_start=("start_date", "min"),
        post_end=("eff_end", "max"),
    )
)
react_ltv_df["post_days_12m"] = np.minimum(
    (react_ltv_df["post_end"] - react_ltv_df["post_start"]).dt.days.clip(lower=0), 365
)
react_ltv_df["post_ltv_12m"] = react_ltv_df["post_mrr"] * (react_ltv_df["post_days_12m"] / (365.0 / 12.0))

n_churn_total = len(all_churn_accts)
n_react_true = len(react_accts)
true_react_rate = (n_react_true / n_churn_total * 100.0) if n_churn_total > 0 else 0.0

valid_gaps = react_events["gap_from_prev_churn_days"].dropna()
med_gap = float(valid_gaps.median()) if len(valid_gaps) > 0 else np.nan
mean_gap = float(valid_gaps.mean()) if len(valid_gaps) > 0 else np.nan

mean_post_ltv = float(react_ltv_df["post_ltv_12m"].mean()) if len(react_ltv_df) > 0 else 0.0
med_post_ltv = float(react_ltv_df["post_ltv_12m"].median()) if len(react_ltv_df) > 0 else 0.0

print("\n=== NATURAL REACTIVATION SUMMARY (is_reactivation == True) ===")
print(f"Total Churned Accounts: {n_churn_total}")
print(f"Naturally Reactivated Accounts (is_reactivation=True): {n_react_true} ({true_react_rate:.2f}%)")
print(f"Reactivation Events Count: {len(react_events)} | Events with Prior Churn Date: {len(valid_gaps)}")
if len(valid_gaps) > 0:
    print(f"Days from Prior Churn to Reactivation -> Median: {med_gap:.1f} days | Mean: {mean_gap:.1f} days")
print(f"Post-Reactivation 12M LTV -> Mean: {mean_post_ltv:.2f} | Median: {med_post_ltv:.2f}")

be_rows = []
for lift in [0.05, 0.10, 0.15, 0.20, 0.25]:
    be_rows.append({
        "incremental_lift_pct": round(lift * 100.0, 1),
        "post_react_ltv_mean": round(mean_post_ltv, 2),
        "breakeven_cost_per_target_1to1_mean": round(lift * mean_post_ltv, 2),
        "max_cost_per_target_3to1_mean": round((lift * mean_post_ltv) / 3.0, 2),
        "breakeven_cost_per_target_1to1_med": round(lift * med_post_ltv, 2),
    })

print("\n=== WIN-BACK CAMPAIGN BREAK-EVEN TABLE (PER TARGETED CHURNED ACCOUNT) ===")
print(pd.DataFrame(be_rows).to_string(index=False))

print('#' * 50)
# check 8
from pathlib import Path
import numpy as np
import pandas as pd

# ==========================================
# 1. LOAD DATA
# ==========================================
BASE_DIR = (
    Path(__file__).resolve().parent
    if "__file__" in globals()
    else Path.cwd()
)
DATA_DIR = (
    BASE_DIR / "data"
    if (BASE_DIR / "data" / "ravenstack_accounts.csv").exists()
    else BASE_DIR
)

accounts = pd.read_csv(DATA_DIR / "ravenstack_accounts.csv")
subscriptions = pd.read_csv(DATA_DIR / "ravenstack_subscriptions.csv")
churn_events = pd.read_csv(DATA_DIR / "ravenstack_churn_events.csv")

for tbl in [accounts, subscriptions, churn_events]:
    tbl.columns = [c.strip().lower() for c in tbl.columns]

# ==========================================
# 2. CLEAN DATES & MRR
# ==========================================
accounts["signup_date"] = pd.to_datetime(accounts.get("signup_date"), errors="coerce")
subscriptions["start_date"] = pd.to_datetime(subscriptions.get("start_date"), errors="coerce")
subscriptions["end_date"] = pd.to_datetime(subscriptions.get("end_date"), errors="coerce")
churn_events["churn_date"] = pd.to_datetime(churn_events.get("churn_date"), errors="coerce")

subscriptions["mrr_clean"] = pd.to_numeric(
    subscriptions.get("mrr_amount", subscriptions.get("mrr", 0.0)), errors="coerce"
).fillna(0.0)

censoring_date = pd.concat([
    accounts["signup_date"].dropna(),
    subscriptions["start_date"].dropna(),
    subscriptions["end_date"].dropna(),
    churn_events["churn_date"].dropna(),
]).max()

print("Censoring Date:", censoring_date.strftime("%Y-%m-%d"))

# ==========================================
# 3. REBUILD MODIFIED COHORT & REACTIVATION PIPELINE
# ==========================================
first_churn = (
    churn_events.dropna(subset=["account_id", "churn_date"])
    .sort_values(["account_id", "churn_date"])
    .groupby("account_id", as_index=False)
    .first()[["account_id", "churn_date"]]
    .rename(columns={"churn_date": "first_churn_date"})
)

df_coh = (
    accounts.drop_duplicates(subset=["account_id"])
    .dropna(subset=["signup_date"])
    .merge(first_churn, on="account_id", how="left")
)

df_coh["cohort_period"] = df_coh["signup_date"].dt.to_period("M")
df_coh["cohort_month"] = df_coh["cohort_period"].astype(str)
df_coh["cohort_end_date"] = df_coh["cohort_period"].dt.to_timestamp(how="end").dt.normalize()
df_coh["days_since_cohort_end"] = (censoring_date - df_coh["cohort_end_date"]).dt.days
df_coh["end_or_censor"] = df_coh["first_churn_date"].fillna(censoring_date)
df_coh["survived_days"] = (df_coh["end_or_censor"] - df_coh["signup_date"]).dt.days.clip(lower=0)

horizons = [30, 60, 90]
strict_rows = []
for cm, g in df_coh.groupby("cohort_month"):
    c_end = g["cohort_end_date"].iloc[0]
    row = {
        "cohort_month": cm,
        "cohort_size": len(g),
        "days_since_cohort_end": int((censoring_date - c_end).days),
    }
    for h in horizons:
        is_full_cohort = (censoring_date - c_end).days >= h
        if is_full_cohort:
            row[f"ret_{h}d_pct"] = round(float((g["survived_days"] >= h).mean() * 100.0), 2)
            row[f"status_{h}d"] = "Complete"
        else:
            row[f"ret_{h}d_pct"] = np.nan
            row[f"status_{h}d"] = "Censored"
    strict_rows.append(row)

cohort_matrix = pd.DataFrame(strict_rows).sort_values("cohort_month")

ce = churn_events.copy()
has_react_col = "is_reactivation" in ce.columns
ce["is_react_bool"] = (
    ce["is_reactivation"].fillna(False).astype(bool)
    if has_react_col
    else pd.Series(False, index=ce.index)
)

ce_sorted = ce.sort_values(["account_id", "churn_date"]).copy()
ce_sorted["prev_churn_date"] = ce_sorted.groupby("account_id")["churn_date"].shift(1)
react_events = ce_sorted[ce_sorted["is_react_bool"]].copy()
react_events["gap_from_prev_churn_days"] = (
    react_events["churn_date"] - react_events["prev_churn_date"]
).dt.days

react_first_ev = (
    react_events.dropna(subset=["account_id"])
    .groupby("account_id", as_index=False)
    .agg(
        react_event_date=("churn_date", "min"),
        prev_churn_date=("prev_churn_date", "min"),
        gap_days=("gap_from_prev_churn_days", "min"),
    )
)

paid_subs = subscriptions[subscriptions["mrr_clean"] > 0].copy()
react_paid = paid_subs.merge(react_first_ev, on="account_id", how="inner")
after_subs = react_paid[
    react_paid["react_event_date"].notna() & (react_paid["start_date"] >= react_paid["react_event_date"])
]
if len(after_subs) == 0:
    after_subs = react_paid

react_ltv_df = (
    after_subs.assign(eff_end=lambda d: d["end_date"].fillna(censoring_date))
    .groupby("account_id", as_index=False)
    .agg(
        post_mrr=("mrr_clean", "mean"),
        post_start=("start_date", "min"),
        post_end=("eff_end", "max"),
    )
)
react_ltv_df["post_days_12m"] = np.minimum(
    (react_ltv_df["post_end"] - react_ltv_df["post_start"]).dt.days.clip(lower=0), 365
)
react_ltv_df["post_ltv_12m"] = react_ltv_df["post_mrr"] * (react_ltv_df["post_days_12m"] / (365.0 / 12.0))

# ==========================================
# 4. POST-MODIFICATION CHECKS
# ==========================================
print("\n=== POST-CHECK 1: CENSORING & COHORT COMPLETENESS INTEGRITY ===")
print("Any date > censoring_date in accounts.signup_date:", int((accounts["signup_date"] > censoring_date).sum()))
print("Any date > censoring_date in subscriptions.start_date:", int((subscriptions["start_date"] > censoring_date).sum()))
print("Any date > censoring_date in churn_events.churn_date:", int((churn_events["churn_date"] > censoring_date).sum()))
for h in horizons:
    col_ret = f"ret_{h}d_pct"
    col_st = f"status_{h}d"
    comp_nulls = int(cohort_matrix.loc[cohort_matrix[col_st] == "Complete", col_ret].isna().sum())
    cens_nonnulls = int(cohort_matrix.loc[cohort_matrix[col_st] == "Censored", col_ret].notna().sum())
    out_of_range = int(((cohort_matrix[col_ret] < 0) | (cohort_matrix[col_ret] > 100)).fillna(False).sum())
    print(
        f"Horizon {h}d -> Complete nulls: {comp_nulls} | "
        f"Censored non-nulls: {cens_nonnulls} | Out-of-range [0,100]: {out_of_range}"
    )

print("\n=== POST-CHECK 2: SUBSCRIPTION SPAN VS CHURN-BASED RETENTION ===")
sub_bounds = (
    subscriptions.dropna(subset=["account_id", "start_date"])
    .assign(eff_end=lambda d: d["end_date"].fillna(censoring_date))
    .groupby("account_id", as_index=False)
    .agg(min_start=("start_date", "min"), max_end=("eff_end", "max"))
)
c2_df = df_coh.merge(sub_bounds, on="account_id", how="left")
for h in horizons:
    elig = c2_df[c2_df["days_since_cohort_end"] >= h].copy()
    target_dt = elig["signup_date"] + pd.Timedelta(days=h)
    active_by_sub = (elig["min_start"] <= target_dt) & (elig["max_end"] >= target_dt)
    active_by_churn = elig["survived_days"] >= h
    mismatch = int((active_by_sub.fillna(False) != active_by_churn).sum())
    print(
        f"Horizon {h}d -> Eligible Accts: {len(elig)} | "
        f"Churn Ret: {active_by_churn.mean()*100:.2f}% | "
        f"Sub-span Ret: {active_by_sub.fillna(False).mean()*100:.2f}% | "
        f"Discrepancies: {mismatch}"
    )

print("\n=== POST-CHECK 3: TREND BY YEAR (2023 VS 2024) ===")
for h in horizons:
    col = f"ret_{h}d_pct"
    sub = cohort_matrix.dropna(subset=[col]).copy()
    sub["year"] = sub["cohort_month"].str[:4]
    for yr, g_yr in sub.groupby("year"):
        if len(g_yr) >= 2:
            yr_slope = float(np.polyfit(np.arange(len(g_yr)), g_yr[col], 1)[0])
            print(
                f"Horizon {h}d | {yr} (n={len(g_yr)}): "
                f"Mean={g_yr[col].mean():.2f}%, Min={g_yr[col].min():.2f}%, "
                f"Max={g_yr[col].max():.2f}%, Slope={yr_slope:+.2f} pp/mo"
            )

print("\n=== POST-CHECK 4: REACTIVATION & POST-REACTIVATION LTV SANITY ===")
all_churn_accts = set(ce["account_id"].dropna().unique())
react_accts = set(react_events["account_id"].dropna().unique())
orphan_react = len(react_accts - all_churn_accts)
no_prev_react = int(react_events["prev_churn_date"].isna().sum())
with_prev_react = int(react_events["prev_churn_date"].notna().sum())
neg_gaps = int((react_events["gap_from_prev_churn_days"].dropna() < 0).sum())
neg_ltv = int((react_ltv_df["post_ltv_12m"] < 0).sum()) if len(react_ltv_df) > 0 else 0

print(f"Orphan reactivated accounts (not in churn_events): {orphan_react}")
print(f"Reactivation rows with prior churn: {with_prev_react} | without prior churn: {no_prev_react}")
print(f"Negative gap days count: {neg_gaps} | Negative post_ltv_12m count: {neg_ltv}")
if with_prev_react > 0:
    print("Gap days percentiles [0, 25, 50, 75, 90, 100]:")
    print(np.percentile(react_events["gap_from_prev_churn_days"].dropna(), [0, 25, 50, 75, 90, 100]).round(1))
if len(react_ltv_df) > 0:
    print("\nPost-reactivation tenure (days, capped 365):")
    print(react_ltv_df["post_days_12m"].describe(percentiles=[0.25, 0.5, 0.75]).round(1).to_string())
    print("\nPost-reactivation 12M LTV summary:")
    print(react_ltv_df["post_ltv_12m"].describe(percentiles=[0.25, 0.5, 0.75, 0.9]).round(2).to_string())


print('#' * 50)

from pathlib import Path
import numpy as np
import pandas as pd

# ==========================================
# 1. LOCATE PROJECT & EXPORT DIRECTORIES
# ==========================================
BASE_DIR = (
    Path(__file__).resolve().parent
    if "__file__" in globals()
    else Path.cwd()
)

CANDIDATE_DIRS = [
    BASE_DIR / "data",
    BASE_DIR / "ravenstack_data",
    BASE_DIR,
]

DATA_DIR = next(
    (d for d in CANDIDATE_DIRS if (d / "ravenstack_accounts.csv").exists()),
    BASE_DIR,
)

EXPORT_DIR = BASE_DIR / "powerbi_exports"
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

TABLES_MAP = {
    "accounts": "ravenstack_accounts.csv",
    "subscriptions": "ravenstack_subscriptions.csv",
    "feature_usage": "ravenstack_feature_usage.csv",
    "support_tickets": "ravenstack_support_tickets.csv",
    "churn_events": "ravenstack_churn_events.csv",
}


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [
        str(c).strip().lower().replace(" ", "_") for c in out.columns
    ]
    return out


def parse_date_cols(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        if col in out.columns:
            parsed = pd.to_datetime(out[col], errors="coerce")
            out[col] = parsed.dt.strftime("%Y-%m-%d")
    return out


def coerce_numeric_cols(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


# ==========================================
# 2. LOAD OR REUSE IN-MEMORY TABLES
# ==========================================
loaded_tables: dict[str, pd.DataFrame] = {}

for key, filename in TABLES_MAP.items():
    if key in globals() and isinstance(globals()[key], pd.DataFrame):
        df = clean_columns(globals()[key])
    else:
        file_path = DATA_DIR / filename
        if not file_path.exists():
            print(f"[SKIP] Missing file for {key}: {file_path}")
            continue
        df = clean_columns(pd.read_csv(file_path))

    loaded_tables[key] = df

# ==========================================
# 3. PREPARE & EXPORT ALL 5 TABLES FOR PBI
# ==========================================
if "accounts" in loaded_tables:
    acc_pbi = loaded_tables["accounts"].drop_duplicates().copy()
    acc_pbi = parse_date_cols(acc_pbi, ["signup_date", "created_at", "updated_at"])
    acc_pbi = coerce_numeric_cols(acc_pbi, ["seats", "arr", "mrr_amount"])
    if "signup_date" in acc_pbi.columns:
        dt_s = pd.to_datetime(acc_pbi["signup_date"], errors="coerce")
        acc_pbi["cohort_month"] = dt_s.dt.to_period("M").astype(str).where(dt_s.notna(), np.nan)
    acc_pbi.to_csv(EXPORT_DIR / "pbi_accounts.csv", index=False, na_rep="")

if "subscriptions" in loaded_tables:
    sub_pbi = loaded_tables["subscriptions"].drop_duplicates().copy()
    sub_pbi = parse_date_cols(sub_pbi, ["start_date", "end_date", "created_at", "updated_at"])
    sub_pbi = coerce_numeric_cols(sub_pbi, ["mrr_amount", "arr_amount", "seats", "billing_cycle_days"])
    if "mrr_amount" in sub_pbi.columns:
        sub_pbi["mrr_clean"] = sub_pbi["mrr_amount"].fillna(0.0)
    sub_pbi.to_csv(EXPORT_DIR / "pbi_subscriptions.csv", index=False, na_rep="")

if "feature_usage" in loaded_tables:
    fu_pbi = loaded_tables["feature_usage"].drop_duplicates().copy()
    fu_pbi = parse_date_cols(fu_pbi, ["usage_date", "event_date", "created_at"])
    fu_pbi = coerce_numeric_cols(fu_pbi, ["usage_count", "usage_duration_secs", "session_count"])
    fu_pbi.to_csv(EXPORT_DIR / "pbi_feature_usage.csv", index=False, na_rep="")

if "support_tickets" in loaded_tables:
    st_pbi = loaded_tables["support_tickets"].drop_duplicates().copy()
    st_pbi = parse_date_cols(st_pbi, ["created_at", "resolved_at", "first_response_at", "updated_at"])
    st_pbi = coerce_numeric_cols(
        st_pbi,
        ["first_response_time_minutes", "resolution_time_hours", "csat_score", "ticket_count"],
    )
    st_pbi.to_csv(EXPORT_DIR / "pbi_support_tickets.csv", index=False, na_rep="")

if "churn_events" in loaded_tables:
    ce_pbi = loaded_tables["churn_events"].drop_duplicates().copy()
    ce_pbi = parse_date_cols(ce_pbi, ["churn_date", "created_at", "updated_at"])
    ce_pbi = coerce_numeric_cols(ce_pbi, ["refund_amount_usd", "mrr_lost"])
    if "is_reactivation" in ce_pbi.columns:
        ce_pbi["is_reactivation"] = ce_pbi["is_reactivation"].fillna(False).astype(bool)
    ce_pbi.to_csv(EXPORT_DIR / "pbi_churn_events.csv", index=False, na_rep="")

print("Export finished into:", EXPORT_DIR)
for p in sorted(EXPORT_DIR.glob("pbi_*.csv")):
    tmp = pd.read_csv(p)
    print(f" - {p.name}: rows={len(tmp)}, cols={len(tmp.columns)}")


# ======================================================================
# v2 corrected sections (trial conversion, calendar-time effect)
# ======================================================================
fx_trial_conversion(_acc, _sub)
fx_period_vs_cohort(_acc, _ch)

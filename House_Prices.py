# %%
import streamlit as st
import pandas as pd

st.set_page_config(page_title="House Prices", page_icon="🏡", layout="centered")

df = pd.read_csv('/Users/sid/Desktop/Kaggle_Competitions/House_Prices/train.csv')

st.title("House Prices Dataset Explorer")

# Preview first 20 rows
st.subheader("Preview of the dataset (first 20 rows)")
preview_df = df.head(20)
st.dataframe(preview_df)

# Download button for first 20 rows
csv = preview_df.to_csv(index=False).encode('utf-8')
st.download_button(
    label="Download preview as CSV",
    data=csv,
    file_name='house_prices_preview.csv',
    mime='text/csv',
)

# Show columns list
st.subheader("Columns in Dataset")
st.write(df.columns.tolist())


# %%
import matplotlib.pyplot as plt
import seaborn as sns

# Assume df already loaded above, so no re-loading here

# 1. Distribution plots
with st.expander("Distribution Plots"):
    num_cols = df.select_dtypes(include=['number']).columns.tolist()
    col = st.selectbox("Select numeric column for histogram & boxplot", num_cols, key="dist_num_col")
    if col:
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        sns.histplot(df[col], kde=True, ax=ax[0])
        ax[0].set_title(f'Histogram of {col}')
        sns.boxplot(x=df[col], ax=ax[1])
        ax[1].set_title(f'Boxplot of {col}')
        st.pyplot(fig)

# 2. Categorical data analysis
with st.expander("Categorical Data Analysis"):
    cat_cols = df.select_dtypes(include=['object']).columns.tolist()
    cat_col = st.selectbox("Select categorical column for bar chart", cat_cols, key="cat_col")
    if cat_col:
        counts = df[cat_col].value_counts()
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.barplot(x=counts.index, y=counts.values, ax=ax)
        ax.set_title(f'Counts of categories in {cat_col}')
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
        st.pyplot(fig)

        avg_price = df.groupby(cat_col)['SalePrice'].mean().sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.barplot(x=avg_price.index, y=avg_price.values, ax=ax)
        ax.set_title(f'Average SalePrice by {cat_col}')
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
        st.pyplot(fig)

# 3. Scatter plot for relationships
with st.expander("Scatter Plot: Numeric Relationships"):
    num_cols = df.select_dtypes(include=['number']).columns.tolist()
    x_col = st.selectbox("X-axis", num_cols, key="scatter_x")
    y_col = st.selectbox("Y-axis", num_cols, key="scatter_y")
    if x_col and y_col:
        fig, ax = plt.subplots()
        sns.scatterplot(data=df, x=x_col, y=y_col, ax=ax)
        ax.set_title(f'{y_col} vs {x_col}')
        st.pyplot(fig)

# 4. Correlation heatmap
with st.expander("Correlation Heatmap"):
    corr = df.select_dtypes(include=['number']).corr()
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, cmap='coolwarm', annot=False, ax=ax)
    ax.set_title("Correlation Matrix")
    st.pyplot(fig)

# 5. Time trend plot
with st.expander("Time Series Analysis"):
    if 'YrSold' in df.columns and 'SalePrice' in df.columns:
        yearly_avg = df.groupby('YrSold')['SalePrice'].mean()
        fig, ax = plt.subplots()
        yearly_avg.plot(kind='line', ax=ax, marker='o')
        ax.set_title('Average SalePrice by Year Sold')
        ax.set_xlabel('Year Sold')
        ax.set_ylabel('Average SalePrice')
        st.pyplot(fig)

# 6. Missing values visualization
with st.expander("Missing Values Summary"):
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if not missing.empty:
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(x=missing.index, y=missing.values, ax=ax)
        ax.set_title('Missing Values Count per Column')
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
        st.pyplot(fig)
    else:
        st.write("No missing values detected!")

# 7. Aggregation by category
with st.expander("Aggregated SalePrice by Category"):
    cat_cols = df.select_dtypes(include=['object']).columns.tolist()
    agg_cat_col = st.selectbox("Select category column", cat_cols, key="agg_cat_col")
    if agg_cat_col:
        avg_sale = df.groupby(agg_cat_col)['SalePrice'].mean().sort_values(ascending=False).head(20)
        fig, ax = plt.subplots(figsize=(12, 6))
        sns.barplot(x=avg_sale.index, y=avg_sale.values, ax=ax)
        ax.set_title(f'Top 20 Average SalePrice by {agg_cat_col}')
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
        st.pyplot(fig)

# 8. Boxplot of SalePrice by category
with st.expander("SalePrice Distribution by Category"):
    box_cat_cols = df.select_dtypes(include=['object']).columns.tolist()
    box_cat_col = st.selectbox("Select category column for boxplot", box_cat_cols, key="box_cat_col")
    if box_cat_col:
        fig, ax = plt.subplots(figsize=(12, 6))
        sns.boxplot(x=box_cat_col, y='SalePrice', data=df, ax=ax)
        ax.set_title(f'SalePrice Distribution by {box_cat_col}')
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
        st.pyplot(fig)


# %%
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.impute import SimpleImputer
import numpy as np

# Load training data
train_df = pd.read_csv("/Users/sid/Desktop/Kaggle_Competitions/House_Prices/train.csv")

# Features and target
X = train_df.drop(columns=['SalePrice'])
y = train_df['SalePrice']

# Handle categorical variables
X = pd.get_dummies(X)

# Impute missing values
imputer = SimpleImputer(strategy='median')
X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

# Train/test split
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Models to try
models = {
    "Random Forest": RandomForestRegressor(random_state=42),
    "Linear Regression": LinearRegression(),
    "Support Vector Regressor": SVR()
}

results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_val)
    rmse = np.sqrt(mean_squared_error(y_val, preds))
    r2 = r2_score(y_val, preds)
    results.append({"Model": name, "RMSE": rmse, "R²": r2})

results_df = pd.DataFrame(results)
st.subheader("Model Performance Comparison")
st.dataframe(results_df)

# Prepare test data
test_df = pd.read_csv("/Users/sid/Desktop/Kaggle_Competitions/House_Prices/test.csv")
test_df = pd.get_dummies(test_df)
test_df = test_df.reindex(columns=X.columns, fill_value=0)  # Align columns
test_df = pd.DataFrame(imputer.transform(test_df), columns=test_df.columns)

# Train best model on full data
best_model_name = results_df.sort_values(by="RMSE").iloc[0]["Model"]
best_model = models[best_model_name]
best_model.fit(X, y)
test_preds = best_model.predict(test_df)

st.subheader(f"Predictions using {best_model_name}")
st.write(test_preds)

import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Drug Demand Dashboard", page_icon="💊", layout="wide")
st.title("💊 Drug Demand Classification Dashboard")
st.caption("Pharmacy sales data analysis and machine-learning classification")
st.info("This model classifies a transaction as Low, Medium or High Demand. It does not forecast future demand.")

FOLDER = "/content/drive/MyDrive/Drug_Demand_Prediction"
DATA_PATH = os.path.join(FOLDER, "sales_cleaned.csv.gz")
MODEL_PATH = os.path.join(FOLDER, "drug_demand_model.pkl")

@st.cache_data
def load_data(path, modified_time):
    data = pd.read_csv(path, low_memory=False)
    if "DateTime" not in data.columns:
        raise ValueError("The dataset does not contain the required DateTime column.")
    data["DateTime"] = pd.to_datetime(data["DateTime"], errors="coerce")
    for col in ["DrugName", "DrugCode", "Category", "Unit"]:
        if col not in data.columns:
            raise ValueError(f"Required dataset column is missing: {col}")
    data["Category"] = data["Category"].fillna("Unknown").replace("-", "Unknown")
    data["DrugName"] = data["DrugName"].fillna("Unknown")
    data["DrugCode"] = data["DrugCode"].fillna("Unknown").astype(str)
    data["Unit"] = data["Unit"].fillna("Unknown").astype(str)
    for col in ["Quantity", "UnitPrice", "DiscountPct"]:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    return data

@st.cache_resource
def load_model(path, modified_time):
    return joblib.load(path)

missing_files = [p for p in [DATA_PATH, MODEL_PATH] if not os.path.isfile(p)]
if missing_files:
    st.error("Required file(s) not found in Google Drive:")
    for path in missing_files:
        st.code(path)
    st.stop()

try:
    df = load_data(DATA_PATH, os.path.getmtime(DATA_PATH))
    bundle = load_model(MODEL_PATH, os.path.getmtime(MODEL_PATH))
    model = bundle["model"]
    preprocessor = bundle["preprocessor"]
except Exception as exc:
    st.exception(exc)
    st.stop()

required_model_features = ["Category", "DrugCode", "Unit", "UnitPrice", "DiscountPct"]
if bundle.get("features") and bundle["features"] != required_model_features:
    st.error(f"Model feature order does not match the dashboard. Model expects: {bundle['features']}")
    st.stop()

# Navigation
tab1, tab2, tab3 = st.tabs(["📊 Overview", "📈 Demand Analysis", "🤖 Demand Prediction"])

with tab1:
    st.header("Dataset Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Transactions", f"{len(df):,}")
    c2.metric("Unique Drugs", f"{df['DrugCode'].nunique():,}")
    c3.metric("Total Quantity Sold", f"{df['Quantity'].sum(skipna=True):,.0f}" if "Quantity" in df else "N/A")
    c4.metric("Drug Categories", f"{df['Category'].nunique():,}")
    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)
    st.subheader("Dataset Information")
    c1, c2 = st.columns(2)
    c1.write(f"**Rows:** {df.shape[0]:,}  \n**Columns:** {df.shape[1]}")
    if df["DateTime"].notna().any():
        c2.write(f"**Date range:** {df['DateTime'].min().date()} to {df['DateTime'].max().date()}")
    else:
        c2.warning("No valid dates were found in DateTime.")

with tab2:
    st.header("Historical Demand Analysis")
    valid_dates = df.dropna(subset=["DateTime", "Quantity"])
    if valid_dates.empty:
        st.warning("There are no valid date and quantity records to plot.")
    else:
        monthly = valid_dates.set_index("DateTime").resample("ME")["Quantity"].sum()
        st.subheader("Monthly Demand")
        st.line_chart(monthly)
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Category-wise Demand")
            category_demand = valid_dates.groupby("Category")["Quantity"].sum().sort_values(ascending=False)
            st.bar_chart(category_demand)
        with c2:
            st.subheader("Top 10 Drugs")
            top_drugs = valid_dates.groupby("DrugName")["Quantity"].sum().sort_values(ascending=False).head(10)
            st.bar_chart(top_drugs)
        st.subheader("Year-wise Demand")
        yearly = valid_dates.groupby(valid_dates["DateTime"].dt.year)["Quantity"].sum()
        st.bar_chart(yearly)

with tab3:
    st.header("Drug Demand Classification")
    st.write("Select the drug and transaction details to classify its demand.")
    drug_choices = (df[["DrugName", "DrugCode", "Category"]].drop_duplicates()
                    .sort_values(["DrugName", "DrugCode"]).reset_index(drop=True))
    drug_choices["Display"] = drug_choices["DrugName"].astype(str) + " — " + drug_choices["DrugCode"].astype(str)
    if drug_choices.empty:
        st.warning("No drug records are available.")
        st.stop()
    selected_display = st.selectbox("Select Drug Name and Code", drug_choices["Display"].tolist())
    selected = drug_choices.loc[drug_choices["Display"] == selected_display].iloc[0]
    selected_code = selected["DrugCode"]
    selected_category = selected["Category"]
    st.write(f"**Category:** {selected_category}")

    drug_rows = df[df["DrugCode"] == selected_code]
    units = sorted(drug_rows["Unit"].dropna().astype(str).unique().tolist())
    if not units:
        st.error("No unit is available for this drug.")
        st.stop()
    selected_unit = st.selectbox("Select Unit", units)
    prices = pd.to_numeric(drug_rows.loc[drug_rows["Unit"].astype(str) == selected_unit, "UnitPrice"], errors="coerce").dropna()
    if prices.empty:
        st.error("No valid unit price is available for this drug and unit.")
        st.stop()
    price_options = sorted(prices.unique().tolist())
    selected_price = st.selectbox("Select Unit Price", price_options)
    discount_values = pd.to_numeric(drug_rows["DiscountPct"], errors="coerce").dropna() if "DiscountPct" in drug_rows else pd.Series(dtype=float)
    default_discount = float(discount_values.median()) if not discount_values.empty else 0.0
    default_discount = min(100.0, max(0.0, default_discount))
    selected_discount = st.number_input("Discount Percentage", min_value=0.0, max_value=100.0, value=default_discount, step=0.5)

    if st.button("Predict Demand", type="primary"):
        input_data = pd.DataFrame([{
            "Category": str(selected_category),
            "DrugCode": str(selected_code),
            "Unit": str(selected_unit),
            "UnitPrice": float(selected_price),
            "DiscountPct": float(selected_discount)
        }], columns=required_model_features)
        try:
            transformed = preprocessor.transform(input_data)
            prediction = model.predict(transformed)[0]
            st.success(f"Predicted Demand Level: {prediction}")
            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(transformed)[0]
                probability_df = pd.DataFrame({"Probability (%)": probabilities}, index=model.classes_)
                st.subheader("Prediction Probabilities")
                st.bar_chart(probability_df)
        except Exception as exc:
            st.error("Prediction could not be completed. Check the model and input feature compatibility.")
            st.exception(exc)
    st.caption("Note: This is transaction-level classification, not a future demand forecast.")

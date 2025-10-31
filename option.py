"""
Streamlit Data Explorer
----------------------
A compact, production-ready Streamlit app that lets you:
 - Upload a CSV (or use generated sample data)
 - View and filter the dataframe
 - See summary statistics
 - Create simple charts (scatter, line, histogram, bar)
 - Download the filtered dataset

Save this file as `streamlit_app.py` and run: `streamlit run streamlit_app.py`
"""

from typing import Optional
import io
import pandas as pd
import numpy as np
import streamlit as st
import altair as alt

st.set_page_config(page_title="Streamlit Data Explorer", layout="wide")

@st.cache_data
def load_csv(uploaded_file: io.BytesIO) -> pd.DataFrame:
    return pd.read_csv(uploaded_file)

@st.cache_data
def generate_sample(n: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(loc=0, scale=1, size=n)
    y = 2.0 * x + rng.normal(scale=1.5, size=n)
    category = rng.choice(["A", "B", "C"], size=n)
    val = rng.exponential(scale=1.0, size=n)
    df = pd.DataFrame({"x": x, "y": y, "category": category, "value": val})
    return df

st.title("📊 Streamlit Data Explorer")
st.caption("Upload a CSV or use the sample dataset below to explore, visualize, and download filtered results.")

with st.sidebar:
    st.header("Data source")
    uploaded = st.file_uploader("Upload CSV file", type=["csv"], accept_multiple_files=False)
    use_sample = st.checkbox("Use sample dataset", value=not bool(uploaded))
    if use_sample:
        sample_n = st.number_input("Sample rows", min_value=50, max_value=5000, value=200, step=50)
    st.markdown("---")
    st.header("Controls")
    show_head = st.checkbox("Show head only", value=True)
    chart_type = st.selectbox("Chart type", ["Scatter", "Line", "Histogram", "Bar"] )
    st.markdown("\n")
    st.write("Made with ❤️ — customize me!")

# Load data
if uploaded and not use_sample:
    try:
        df = load_csv(uploaded)
    except Exception as e:
        st.error(f"Could not read uploaded file: {e}")
        st.stop()
else:
    df = generate_sample(int(sample_n) if 'sample_n' in locals() else 200)

if df is None or df.shape[0] == 0:
    st.warning("No data available. Upload a CSV or enable the sample dataset.")
    st.stop()

# Main layout
left, right = st.columns((2, 3))

with left:
    st.subheader("Data")
    if show_head:
        st.dataframe(df.head(100))
    else:
        st.dataframe(df)

    st.markdown("---")
    st.subheader("Summary statistics")
    try:
        st.dataframe(df.describe(include='all'))
    except Exception:
        st.write("Unable to compute describe() for this dataset.")

    st.markdown("---")
    st.subheader("Filter data")
    # Simple column filters
    col_to_filter = st.selectbox("Select numeric column to filter (optional)", options=[None] + list(df.select_dtypes(include=[np.number]).columns))
    filtered_df = df.copy()
    if col_to_filter:
        col_min = float(df[col_to_filter].min())
        col_max = float(df[col_to_filter].max())
        rmin, rmax = st.slider(f"Filter range for {col_to_filter}", min_value=col_min, max_value=col_max, value=(col_min, col_max))
        filtered_df = filtered_df[(filtered_df[col_to_filter] >= rmin) & (filtered_df[col_to_filter] <= rmax)]

    # Category filter (if any)
    cat_cols = list(df.select_dtypes(include=['object', 'category']).columns)
    if cat_cols:
        cat_col = st.selectbox("Categorical column to filter (optional)", options=[None] + cat_cols)
        if cat_col:
            unique_vals = list(df[cat_col].unique())
            chosen = st.multiselect(f"Choose values from {cat_col}", options=unique_vals, default=unique_vals)
            if chosen:
                filtered_df = filtered_df[filtered_df[cat_col].isin(chosen)]

    st.markdown("---")
    st.download_button("Download filtered CSV", data=filtered_df.to_csv(index=False).encode("utf-8"), file_name="filtered_data.csv", mime="text/csv")

with right:
    st.subheader("Visualization")
    numeric_cols = list(filtered_df.select_dtypes(include=[np.number]).columns)
    if not numeric_cols:
        st.info("No numeric columns available for plotting.")
    else:
        x_col = st.selectbox("X column", options=numeric_cols, index=0)
        y_col = None
        if chart_type in ["Scatter", "Line", "Bar"]:
            y_col = st.selectbox("Y column", options=numeric_cols, index=min(1, len(numeric_cols)-1))

        # Build chart with Altair
        if chart_type == "Scatter":
            chart = alt.Chart(filtered_df).mark_circle(size=60).encode(
                x=alt.X(x_col, type='quantitative'),
                y=alt.Y(y_col, type='quantitative'),
                tooltip=list(filtered_df.columns)
            ).interactive()
            st.altair_chart(chart, use_container_width=True)

        elif chart_type == "Line":
            chart = alt.Chart(filtered_df).mark_line(point=True).encode(
                x=alt.X(x_col, type='quantitative'),
                y=alt.Y(y_col, type='quantitative'),
                tooltip=list(filtered_df.columns)
            ).interactive()
            st.altair_chart(chart, use_container_width=True)

        elif chart_type == "Histogram":
            chart = alt.Chart(filtered_df).mark_bar().encode(
                alt.X(x_col, bin=True),
                y='count()'
            ).interactive()
            st.altair_chart(chart, use_container_width=True)

        elif chart_type == "Bar":
            # For bar, we aggregate y by mean per x-binned or category
            if filtered_df[x_col].nunique() < 50 and filtered_df[x_col].dtype == 'object':
                chart = alt.Chart(filtered_df).mark_bar().encode(
                    x=x_col,
                    y=alt.Y(f'mean({y_col})', title=f'Mean {y_col}')
                )
            else:
                chart = alt.Chart(filtered_df).mark_bar().encode(
                    x=alt.X(x_col, bin=True),
                    y=alt.Y(f'mean({y_col})', title=f'Mean {y_col}')
                )
            st.altair_chart(chart, use_container_width=True)

st.sidebar.write("\n")
st.sidebar.caption("Tips: Upload CSV with headers. Use the filters to slice your data and download the result.")

# Footer
st.markdown("---")
st.write("Need custom features? Reply and tell me what you'd like: e.g. specific plots, a ML model, DB connection, or authentication.")

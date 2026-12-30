import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
import plotly.express as px

# Page Configuration
st.set_page_config(
    page_title="Customer Segmentation AI Dashboard",
    page_icon="🛍️",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>

.main {
    background-color: #f7f9fc;
}

.title {
    text-align: center;
    font-size: 45px;
    font-weight: 800;
    color: #4F46E5;
}

.subtitle {
    text-align: center;
    font-size: 20px;
    color: #555;
    margin-bottom: 30px;
}

.card {
    background:white;
    padding:20px;
    border-radius:15px;
    box-shadow:0px 5px 20px rgba(0,0,0,0.1);
    text-align:center;
}

</style>
""", unsafe_allow_html=True)


# Header
st.markdown(
    "<h1 class='title'>🛍️ Customer Segmentation AI Dashboard</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p class='subtitle'>Machine Learning | K-Means Clustering | Customer Analytics</p>",
    unsafe_allow_html=True
)


# Load Dataset
df = pd.read_csv("Mall_Customers.csv")


# Sidebar
st.sidebar.title("⚙️ Dashboard Menu")

st.sidebar.info(
"""
Project:
Customer Segmentation

Algorithm:
K-Means Clustering

Dataset:
Mall Customers
"""
)


# Dataset Section
st.subheader("📂 Dataset Overview")

st.dataframe(
    df.head(),
    use_container_width=True
)# Customer Metrics

st.subheader("📊 Customer Insights")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Total Customers",
        df.shape[0]
    )

with col2:
    st.metric(
        "Average Age",
        round(df["Age"].mean(), 1)
    )

with col3:
    st.metric(
        "Average Income",
        str(round(df["Annual Income (k$)"].mean(), 1)) + " k$"
    )

with col4:
    st.metric(
        "Avg Spending Score",
        round(df["Spending Score (1-100)"].mean(), 1)
    )


# Gender Analysis

st.subheader("👥 Customer Gender Analysis")

gender_count = df["Gender"].value_counts().reset_index()

gender_count.columns = [
    "Gender",
    "Count"
]

fig = px.pie(
    gender_count,
    names="Gender",
    values="Count",
    title="Customer Gender Distribution",
    hole=0.4
)

st.plotly_chart(
    fig,
    use_container_width=True
)



# K-Means Model

st.subheader("🎯 Customer Segmentation")

X = df[
    [
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]
]


kmeans = KMeans(
    n_clusters=5,
    random_state=42
)

df["Cluster"] = kmeans.fit_predict(X)



# Segmentation Graph

# Interactive Customer Segmentation Graph

df["Cluster Name"] = df["Cluster"].map({
    0: "Budget Customers",
    1: "High Value Customers",
    2: "Average Customers",
    3: "Premium Customers",
    4: "Low Spending Customers"
})


fig = px.scatter(
    df,
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    color="Cluster Name",
    hover_data=[
        "CustomerID",
        "Gender",
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ],
    title="AI-Based Customer Segmentation"
)


st.plotly_chart(
    fig,
    use_container_width=True
)
# Cluster Summary

st.subheader("📌 Cluster Analysis Summary")

cluster_summary = df.groupby("Cluster").mean(numeric_only=True)

st.dataframe(
    cluster_summary,
    use_container_width=True
)


# Customer Segment Count

st.subheader("📈 Customers in Each Segment")

cluster_count = df["Cluster"].value_counts().reset_index()

cluster_count.columns = [
    "Cluster",
    "Number of Customers"
]

st.bar_chart(
    cluster_count.set_index("Cluster")
)



# Download Button

st.subheader("⬇️ Download Segmented Customer Data")

csv = df.to_csv(index=False)

st.download_button(
    label="Download CSV Report",
    data=csv,
    file_name="Customer_Segmentation_Report.csv",
    mime="text/csv"
)



# Footer

st.markdown("---")

st.markdown(
"""
<div style='text-align:center'>

<h3>🛍 Customer Segmentation AI Dashboard</h3>

<p>
Built using Python • Pandas • Scikit-learn • Streamlit
</p>

<p>
Machine Learning Project | K-Means Clustering
</p>

</div>
""",
unsafe_allow_html=True
)
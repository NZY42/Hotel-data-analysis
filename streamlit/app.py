import os
import streamlit as st
import pandas as pd
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt
from scipy._lib._util import _lazywhere
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
   
  



# Load Data
@st.cache_data
def load_data():
    df = pd.read_csv(r"C:\My-Data-Projects\merged_hotel_data1234.csv")
    return df

df = load_data()

st.set_page_config(page_title="Delhi Hotel Dashboard", layout="wide")
st.title("🏨 TripAdvisor Hotel Data Analysis - Delhi")

# Sidebar Navigation
menu = st.sidebar.radio("Select View", [
    "Overview", "Rating Analysis", "Review/Rank Analysis", "Price Analysis","Category & Style", "Geospatial Map","Clustering" ,"Filters"
])

# Overview
if menu == "Overview":
    st.markdown("## 🧾 Hotel Summary Overview")

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        total_hotels = df.shape[0]
        st.metric(label="🏨 Total Hotels", value=f"{total_hotels:,}")

    with col2:
        avg_rating = df['rating'].mean()
        st.metric(label="⭐ Average Rating", value=f"{avg_rating:.2f}")

    with col3:
        avg_price = df['offer_price'].mean()
        st.metric(label="💰 Avg Offer Price", value=f"$ {avg_price:,.0f}")

    with col4:
        total_reviews = df['review_count'].sum()
        st.metric(label="📝 Total Reviews", value=f"{int(total_reviews):,}")

    with col5:
        discount_rate = df['discount_percent'].replace(0, pd.NA).mean()
        st.metric(label="🔻 Avg Discount %", value=f"{discount_rate:.1f}%")

    st.markdown("---")

    # ✅ Hotels by Category
    st.subheader("🏷️ Hotels by Category")
    cat_df = df['category'].value_counts().reset_index()
    cat_df.columns = ['category', 'count']
    fig1 = px.bar(cat_df,
                  x='category', y='count',
                  labels={'category': 'Category', 'count': 'Hotel Count'},
                  color='category', title="Hotel Count by Category")
    st.plotly_chart(fig1, use_container_width=True)

    # ✅ Replaced Line Chart: Avg Offer Price by Rating Range
    st.subheader("💰 Avg Offer Price by Rating Range")
    df['rating_bucket'] = pd.cut(df['rating'], bins=[0, 3, 3.5, 4, 4.5, 5],
                                 labels=["0-3", "3-3.5", "3.5-4", "4-4.5", "4.5-5"])
    price_by_rating = df.groupby('rating_bucket')['offer_price'].mean().reset_index()
    fig2 = px.line(price_by_rating, x='rating_bucket', y='offer_price',
                   markers=True, title="Avg Offer Price by Rating Range",
                   labels={'rating_bucket': 'Rating Range', 'offer_price': 'Avg Price (₹)'},
                   text='offer_price')
    fig2.update_traces(textposition="top center")
    st.plotly_chart(fig2, use_container_width=True)

    # ✅ Hotel Style Tags
    st.subheader("🏷️ Popular Hotel Style Tags")
    styles = df['hotel_styles'].dropna().str.split(', ').explode()
    style_count = styles.value_counts().head(6).reset_index()
    style_count.columns = ['style', 'count']
    fig3 = px.pie(style_count, values='count', names='style',
                  title="Top 6 Hotel Style Tags", hole=0.3)
    st.plotly_chart(fig3, use_container_width=True)

    # ✅ Statistical Summary Visualization
    st.subheader("📈 Statistical Summary of Key Metrics")
    summary_cols = [
        'rating', 'review_count', 'offer_price', 'rank',
        'total_properties', 'discount_percent'
    ]

    # Summary Table
    desc_df = df[summary_cols].describe().transpose().reset_index()
    desc_df.rename(columns={'index': 'Feature'}, inplace=True)
    st.dataframe(desc_df.style.format({
        'mean': '{:.2f}',
        'std': '{:.2f}',
        'min': '{:.0f}',
        '25%': '{:.0f}',
        '50%': '{:.0f}',
        '75%': '{:.0f}',
        'max': '{:.0f}'
    }))

    # Mean vs Std Dev Chart
    melted = desc_df.melt(id_vars='Feature', value_vars=['mean', 'std'],
                          var_name='Statistic', value_name='Value')
    fig4 = px.bar(melted, x='Feature', y='Value', color='Statistic',
                  barmode='group', title="Mean vs Standard Deviation of Features")
    st.plotly_chart(fig4, use_container_width=True)

    # Boxplot of Distributions
    st.subheader("📦 Distribution Overview of Numeric Features")
    fig5 = px.box(df[summary_cols], points="outliers", title="Boxplot of Hotel Features")
    st.plotly_chart(fig5, use_container_width=True)

    

    # Rating Analysis
elif menu == "Rating Analysis":
        st.subheader("Rating Distribution")
        fig = px.histogram(df, x="rating", nbins=20, title="`Hotel Ratings `Distribution")
        st.plotly_chart(fig)
        st.markdown("**Insight:** Most hotels have ratings between 4.0 and 4.5.")




                # 🔗 Correlation Heatmap
        st.subheader("🔗 Correlation Between Key Numerical Features")
        numerical_df = df.select_dtypes(include='number')
        correlation_matrix = numerical_df.corr()

        fig_corr = px.imshow(
            correlation_matrix,
            text_auto='.2f',
            color_continuous_scale='RdBu',
            title="Correlation Heatmap of Numerical Features",
            aspect='auto',
            labels=dict(color="Correlation")
        )
        fig_corr.update_layout(width=800, height=600)
        st.plotly_chart(fig_corr, use_container_width=True)




# Review Insights
elif menu == "Review/Rank Analysis":
    st.subheader("Review Count Distribution (Histogram)")
    fig = px.histogram(df, x="review_count", nbins=50, title="Review Count Distribution")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("**Insight:** Most hotels have few reviews, with a few heavily reviewed ones (outliers).")


   
    st.subheader("Review Count vs Rank (Regression)")
    fig = px.scatter(df, x="review_count", y="rank", trendline="ols",
                     title="Review Count vs Rank")
    st.plotly_chart(fig)




# Category & Style
elif menu == "Category & Style":
    st.subheader("Hotel Categories")
    st.bar_chart(df['category'].value_counts())

    st.subheader("Hotel Styles (Tag Counts)")
    styles_exploded = df['hotel_styles'].dropna().str.split(', ').explode()
    st.bar_chart(styles_exploded.value_counts().head(10))

# Price Distribution
elif menu == "Price Analysis":
    st.subheader("Offer Price Distribution")
    fig = px.box(df, y="offer_price", points="all", title="Offer Price Outliers")
    st.plotly_chart(fig)

    st.subheader("Average Price by Category")
    avg_price = df.groupby("category")["offer_price"].mean().sort_values()
    st.bar_chart(avg_price)

# Geospatial Map
elif menu == "Geospatial Map":
    st.subheader("Hotel Locations in Delhi")
    st.map(df[['latitude', 'longitude']].dropna())

    st.subheader("Price vs Location Map")
    fig = px.scatter_mapbox(df,
                            lat="latitude",
                            lon="longitude",
                            color="offer_price",
                            size_max=10,
                            zoom=10,
                            mapbox_style="open-street-map",
                            title="Hotel Prices by Location")
    st.plotly_chart(fig)

#clustering
elif menu == "Clustering":
    st.markdown("## 🤖 Hotel Market Segmentation (Clustering)")

    st.info("This clustering groups hotels based on their category, rating, and price using K-Means and PCA.")

    # Step 1: Prepare data
    cluster_df = df[['category', 'rating', 'offer_price']].dropna()

    # Step 2: One-hot encode category
    cluster_df = pd.get_dummies(cluster_df, columns=['category'], drop_first=True)

    # Step 3: Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(cluster_df)

    # Step 4: KMeans Clustering
    kmeans = KMeans(n_clusters=3, random_state=42)
    cluster_labels = kmeans.fit_predict(X_scaled)

    # Step 5: PCA
    pca = PCA(n_components=2)
    pca_components = pca.fit_transform(X_scaled)

    # Step 6: Add to DataFrame
    cluster_df['cluster'] = cluster_labels
    cluster_df['PC1'] = pca_components[:, 0]
    cluster_df['PC2'] = pca_components[:, 1]

    # Step 7: Plot PCA results
    # st.subheader("📊 PCA Visualization of Hotel Clusters")
    # fig, ax = plt.subplots(figsize=(10, 6))
    # sns.scatterplot(data=cluster_df, x='PC1', y='PC2', hue='cluster', palette='Set2', s=80)
    # ax.set_title('Hotel Market Segments by Category, Rating & Price')
    # ax.set_xlabel('Principal Component 1')
    # ax.set_ylabel('Principal Component 2')
    # ax.grid(True)
    # st.pyplot(fig)

    # Step 7: Plot PCA results in dark mode
    st.subheader("📊 PCA Visualization of Hotel Clusters")
    fig, ax = plt.subplots(figsize=(10, 6), facecolor='#0e1117')  # dark Streamlit background

    # Set dark background and white text
    ax.set_facecolor('#0e1117')
    fig.patch.set_facecolor('#0e1117')
    ax.tick_params(colors='white')
    ax.set_title('Hotel Market Segments by Category, Rating & Price', color='white')
    ax.set_xlabel('Principal Component 1', color='white')
    ax.set_ylabel('Principal Component 2', color='white')
    ax.grid(True, color='gray', alpha=0.2)

    sns.set_style("darkgrid")
    sns.scatterplot(data=cluster_df, x='PC1', y='PC2', hue='cluster', palette='Set2', s=80, ax=ax)

    ax.legend(title='Cluster', facecolor='#0e1117', edgecolor='white', labelcolor='white', title_fontsize=10)
    st.pyplot(fig)


    # Step 8: Cluster Insights
    st.subheader("📈 Average Rating & Offer Price per Cluster")
    cluster_summary = cluster_df.groupby('cluster')[['rating', 'offer_price']].mean().round(2)
    cluster_summary.index.name = "Cluster"
    st.dataframe(cluster_summary)

    st.markdown("### 🧠 Insights")
    st.markdown("""
    - **Cluster 0**: Mid-range hotels with relatively higher prices and ratings.
    - **Cluster 1**: Budget hotels, with lowest average rating and offer price.
    - **Cluster 2**: Competitive pricing and balanced rating.

    This segmentation helps understand how hotels are positioned in terms of quality and cost.
    """)




# Filters & Interaction
elif menu == "Filters":
    st.subheader("Interactive Hotel Filter")

    category_filter = st.multiselect("Select Category", df['category'].dropna().unique())
    price_range = st.slider("Offer Price Range", 0, int(df['offer_price'].max()), (0, 500))

    filtered = df.copy()
    if category_filter:
        filtered = filtered[filtered['category'].isin(category_filter)]
    filtered = filtered[filtered['offer_price'].between(price_range[0], price_range[1])]

    st.markdown(f"**Filtered Hotels:** {filtered.shape[0]}")
    st.dataframe(filtered)

    fig = px.histogram(filtered, x="rating", nbins=20, title="Filtered Rating Distribution")
    st.plotly_chart(fig)


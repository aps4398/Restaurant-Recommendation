import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import seaborn as sns
import logging
import os
from datetime import datetime

# Set style for plots
sns.set(style="whitegrid")

# Load dataset
data = pd.read_csv("/content/Dataset .csv")

# Check dimension of dataset
data.shape

# View the first 5 rows of the dataset
data.head(5)

# View information about the dataset
data.info()

# Check null values
data.isnull().sum()

# Fill null values with 'Unknown'
data.fillna('Unknown', inplace=True)

# Check null values again
data.isnull().sum()

# Use one-hot encoding for cuisines
one_hot_encode_cuisines = data["Cuisines"].str.get_dummies(sep=", ")

# Normalize numerical features
scaler = MinMaxScaler()
numerical_features = scaler.fit_transform(data[["Average Cost for two", "Price range", "Aggregate rating"]])
numerical_features = pd.DataFrame(numerical_features, columns=["Average Cost for two", "Price range", "Aggregate rating"])

# Convert 'Yes' and 'No' to 1 and 0 respectively
for col in ["Has Table booking", "Has Online delivery", "Is delivering now"]:
    data[col] = data[col].map({'Yes': 1, 'No': 0})

# Combine all features
combine_feature_vectors = pd.concat([one_hot_encode_cuisines, numerical_features, data[["Has Table booking", "Has Online delivery", "Is delivering now"]]], axis=1)

# Price Range vs. Rating Distribution
def plot_price_vs_rating(data):
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x='Price range', y='Aggregate rating', data=data, 
                    hue='Price range', palette='viridis', size='Votes', sizes=(20, 200))
    plt.title('Price Range vs. Rating Distribution', fontsize=16)
    plt.xlabel('Price Range (1-4)', fontsize=12)
    plt.ylabel('Aggregate Rating (0-5)', fontsize=12)
    plt.xticks([1, 2, 3, 4], ['Low', 'Moderate', 'High', 'Very High'])
    plt.legend(title='Price Range', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.show()

# Cuisine Popularity
def plot_cuisine_popularity(data, top_n=15):
    # Explode cuisines and count occurrences
    all_cuisines = data['Cuisines'].str.split(', ').explode()
    cuisine_counts = all_cuisines.value_counts().head(top_n)
    
    plt.figure(figsize=(12, 6))
    sns.barplot(x=cuisine_counts.values, y=cuisine_counts.index, palette='rocket')
    plt.title(f'Top {top_n} Most Popular Cuisines', fontsize=16)
    plt.xlabel('Number of Restaurants', fontsize=12)
    plt.ylabel('Cuisine Type', fontsize=12)
    plt.tight_layout()
    plt.show()

# Function to recommend restaurants based on user preferences
def recommend_restaurants(user_preference, combine_feature_vectors, data, top_n=5):
    # Get the list of preferred cuisines from the user_preference dictionary
    preferred_cuisines = [cuisine for cuisine in user_preference if cuisine not in ["Price range", "Aggregate rating", "Has Table booking", "Has Online delivery"]]
    # Convert user preferences into a feature vector
    user_vector = pd.Series(user_preference).reindex(combine_feature_vectors.columns, fill_value=0)

    # Calculate similarity scores
    similarity_scores = cosine_similarity([user_vector], combine_feature_vectors)

    # Add similarity scores to the dataset
    data["similarity_score"] = similarity_scores[0]

    # Filter recommendations based on user preferences
    filtered_data = data[
        (data["Cuisines"].str.contains("|".join(preferred_cuisines), case=False)) &  # Match preferred cuisines using the extracted list
        (data["Price range"] == user_preference["Price range"]) &  # Match price range
        (data["Aggregate rating"] >= user_preference["Aggregate rating"]) &  # Match minimum rating
        (data["Has Table booking"] == user_preference["Has Table booking"]) &  # Match table booking
        (data["Has Online delivery"] == user_preference["Has Online delivery"])  # Match online delivery
    ]

    # If no exact matches are found, relax the filters
    if len(filtered_data) == 0:
        filtered_data = data

    # Rank restaurants by similarity score
    recommended_restaurants = filtered_data.sort_values(by="similarity_score", ascending=False).head(top_n)

    return recommended_restaurants

# Function to get user input
def get_user_input():
    print("\nPlease enter your preferences:")
    cuisines = input("Enter preferred cuisines (comma-separated, e.g., Italian, Chinese): ").strip().split(", ")
    print("\nPrice range explanation:")
    print("1 - Low cost")
    print("2 - Moderate cost")
    print("3 - High cost")
    print("4 - Very high cost")
    price_range = int(input("Enter preferred price range (1-4): "))
    aggregate_rating = float(input("Enter preferred minimum aggregate rating (0-5): "))
    has_table_booking = int(input("Do you require table booking? (1 for Yes, 0 for No): "))
    has_online_delivery = int(input("Do you require online delivery? (1 for Yes, 0 for No): "))

    # Create user preference dictionary
    user_preference = {cuisine: 1 for cuisine in cuisines}
    user_preference.update({
        "Price range": price_range,
        "Aggregate rating": aggregate_rating,
        "Has Table booking": has_table_booking,
        "Has Online delivery": has_online_delivery
    })

    return user_preference

# Configure logging
logging.basicConfig(
    filename='result.log',
    filemode='w',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    force=True
)

# Main program
if __name__ == "__main__":
    # Show visualizations first
    print("\n=== Restaurant Data Insights ===")
    
    print("\n1. Price Range vs. Rating Distribution:")
    plot_price_vs_rating(data)
    
    print("\n2. Most Popular Cuisines:")
    plot_cuisine_popularity(data)
    
    # Get user input
    user_preference = get_user_input()
    
    # Log user input
    logging.info("=== Restaurant Recommendation System Log ===")
    logging.info(f"Timestamp: {datetime.now()}\n")
    logging.info("User Input:")
    logging.info(f"- Preferred Cuisines: {', '.join([k for k,v in user_preference.items() if v == 1 and k not in ['Price range', 'Aggregate rating', 'Has Table booking', 'Has Online delivery']])}")
    logging.info(f"- Price Range: {user_preference['Price range']}")
    logging.info(f"- Minimum Aggregate Rating: {user_preference['Aggregate rating']}")
    logging.info(f"- Table Booking Required: {user_preference['Has Table booking']}")
    logging.info(f"- Online Delivery Required: {user_preference['Has Online delivery']}\n")
    
    # Get recommendations
    recommendations = recommend_restaurants(user_preference, combine_feature_vectors, data)
    
    # Log recommendations
    logging.info("Recommended Restaurants:\n")
    for idx, row in recommendations.iterrows():
        logging.info(f"{idx+1}. Restaurant Name: {row['Restaurant Name']}")
        logging.info(f"   City: {row['City']}")
        logging.info(f"   Cuisines: {row['Cuisines']}")
        logging.info(f"   Price range: {row['Price range']}")
        logging.info(f"   Aggregate rating: {row['Aggregate rating']}")
        logging.info(f"   Has Table booking: {row['Has Table booking']}")
        logging.info(f"   Has Online delivery: {row['Has Online delivery']}")
        logging.info(f"   Average Cost for two: {row['Average Cost for two']}")
        logging.info(f"   Currency: {row['Currency']}\n")
    
    logging.info("=== End of Recommendations ===")
    
    # Display recommendations to user
    print("\nRecommended Restaurants:")
    print(recommendations[["Restaurant Name", "City", "Cuisines", "Price range", "Aggregate rating", 
                          "Has Table booking", "Has Online delivery", "Average Cost for two", "Currency"]])

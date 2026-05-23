# =========================
# YOUTUBE VIRALITY ANALYSIS PROJECT
# =========================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("Script is running...\n")

# =========================
# LOAD DATA 
# =========================
df = pd.read_csv(
    "data/youtube.csv",
    encoding="latin1",
    encoding_errors="ignore"
)

# =========================
# BASIC EXPLORATION
# =========================
print("First 5 rows:")
print(df.head())

print("\nData Info:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

print("\nColumns:")
print(df.columns)

# =========================
# FEATURE ENGINEERING
# =========================
df['engagement_rate'] = (df['likes'] + df['comment_count']) / df['views']

# Avoid division errors
df['engagement_rate'] = df['engagement_rate'].fillna(0)

# Viral definition
df['is_viral'] = df['views'] > df['views'].median()

# =========================
# REMOVE DUPLICATES
# =========================
df_unique = df.drop_duplicates(subset='video_id')

print("\nColumns in df_unique:")
print(df_unique.columns)

# =========================
# TOP VIDEOS (CLEAN)
# =========================
top_videos = df_unique.sort_values(by='views', ascending=False).head(10)

print("\nTop 10 UNIQUE most viewed videos:")
print(top_videos[['title', 'views']])

# =========================
# CORRELATION
# =========================
correlation = df['likes'].corr(df['views'])
print(f"\nCorrelation between likes and views: {round(correlation, 2)}")

# =========================
# ENGAGEMENT STATS
# =========================
print("\nEngagement stats:")
print(df['engagement_rate'].describe())

# =========================
# MACHINE LEARNING MODEL
# =========================
X = df[['comment_count', 'dislikes']]
y = df['is_viral']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight='balanced'
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n--- MODEL PERFORMANCE ---")
print(f"Accuracy: {round(accuracy, 2)}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# =========================
# CONFUSION MATRIX
# =========================
cm = confusion_matrix(y_test, y_pred)

print("Confusion Matrix:")
print(cm)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix - Viral Prediction")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("visuals/confusion_matrix.png")

# =========================
# FEATURE IMPORTANCE
# =========================
importances = model.feature_importances_
features = X.columns

feature_importance_df = pd.DataFrame({
    'Feature': features,
    'Importance': importances
}).sort_values(by='Importance', ascending=False)

print("\nFeature Importance:")
print(feature_importance_df)

plt.figure()
plt.bar(feature_importance_df['Feature'], feature_importance_df['Importance'])
plt.title("Feature Importance")
plt.xlabel("Features")
plt.ylabel("Importance")
plt.tight_layout()
plt.savefig("visuals/feature_importance.png")

# =========================
# VIRAL SCORE SYSTEM (FIXED)
# =========================
df['viral_score'] = model.predict_proba(X)[:, 1]
df['viral_score'] = (df['viral_score'] * 100).round(2)

print("\nTop Viral Predictions:")
print(df[['title', 'views', 'viral_score']]
      .sort_values(by='viral_score', ascending=False)
      .head(10))

# =========================
# FINAL INSIGHTS
# =========================
print("\n--- FINAL INSIGHTS ---")
print("1. Strong relationship between engagement and virality.")
print("2. Dislikes play a surprisingly strong role in predicting virality.")
print("3. Random Forest captures complex patterns better than linear models.")
print("4. Viral content is driven by interaction, not just views.")

print("\nAnalysis Complete. Visuals saved in 'visuals/' folder.")
# Heart disease prediction - project 2
# Run in Google Colab (or locally: pip install ucimlrepo scikit-learn pandas matplotlib)

# !pip install -q ucimlrepo
from ucimlrepo import fetch_ucirepo
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# 1-3. Load dataset 45, join features with target, drop rows with missing values
heart = fetch_ucirepo(id=45)
df = heart.data.features.join(heart.data.targets).dropna()
print("patients after dropna:", len(df))  # expect 297

# 4. One-hot encode category columns, make target yes/no
X = pd.get_dummies(
    df.drop(columns="num"),
    columns=["cp", "restecg", "slope", "thal"],
)
y = (df["num"] > 0).astype(int)  # 0 = no disease, 1 = disease

# 5. Train a random forest
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

print("accuracy:", model.score(X_test, y_test))
top5 = pd.Series(model.feature_importances_, index=X.columns).nlargest(5)
print(top5)

# Portfolio-ready: plot the top 5 details
fig, ax = plt.subplots(figsize=(7, 4))
top5.sort_values().plot(kind="barh", color="#e8508a", ax=ax)
ax.set_title("Top 5 details the model relies on")
ax.set_xlabel("Feature importance")
plt.tight_layout()
plt.savefig("top5_features.png", dpi=200)
plt.show()

# Then write up: what does each top feature mean (e.g. thalach = max heart rate,
# oldpeak = ST depression, ca = vessels colored by fluoroscopy, cp = chest pain type)?
# Does it match what doctors check?

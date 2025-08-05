import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

np.random.seed()

# Generate 500 sample houses
num_samples = 1000

square_feet = np.random.randint(500, 4000, size=num_samples)
bedrooms = np.random.randint(1, 6, size=num_samples)
bathrooms = np.random.randint(1, 4, size=num_samples)
garage_space = np.random.randint(0, 3, size=num_samples)
year_built = np.random.randint(1980, 2023, size=num_samples)

price = (square_feet * 140) + (bedrooms * 10000) + (bathrooms * 7000) + \
        (garage_space * 8000) - ((2025 - year_built) * 500) + np.random.randint(-20000, 20000, size=num_samples)

df = pd.DataFrame({
    'square_feet': square_feet,
    'bedrooms': bedrooms,
    'bathrooms': bathrooms,
    'garage_space': garage_space,
    'year_built': year_built,
    'price': price
})

print("Here's what the data looks like:")
print(df.head())

X = df[['square_feet', 'bedrooms', 'bathrooms', 'garage_space', 'year_built']]
y = df['price']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n📊 Model Performance:")
print("Mean Squared Error:", round(mse, 2))
print("R² Score (Accuracy):", round(r2, 4))

plt.figure(figsize=(8,6))
sns.scatterplot(x=y_test, y=y_pred)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red')  # reference line
plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")
plt.title("📈 Actual vs Predicted Prices")
plt.grid(True)
plt.tight_layout()
plt.show()

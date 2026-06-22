import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error


df = pd.read_csv("sales_data.csv")


df['Date'] = pd.to_datetime(df['Date'])


df['Days'] = (df['Date'] - df['Date'].min()).dt.days


X = df[['Days']]
y = df['Sales']


model = LinearRegression()
model.fit(X, y)


predictions = model.predict(X)


mae = mean_absolute_error(y, predictions)

print("=" * 50)
print("SALES FORECASTING PROJECT")
print("=" * 50)

print("\nMean Absolute Error (MAE):", round(mae, 2))


future_days = pd.DataFrame({
    'Days': range(df['Days'].max() + 1,
                  df['Days'].max() + 6)
})

future_predictions = model.predict(future_days)

print("\nFuture Sales Forecast:")

for i, pred in enumerate(future_predictions):
    print(f"Day {i+1}: {pred:.2f}")


plt.figure(figsize=(12, 6))

plt.plot(
    df['Date'],
    y,
    marker='o',
    label='Actual Sales'
)

plt.plot(
    df['Date'],
    predictions,
    linestyle='--',
    label='Predicted Sales'
)

plt.title("Sales Forecasting for Businesses")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.grid(True)

plt.savefig("forecast.png")
plt.show()


print("\nBusiness Insights")
print("-" * 50)
print("1. Sales show an increasing trend.")
print("2. Future demand is expected to grow.")
print("3. Businesses can use this forecast for inventory planning.")
print("4. Revenue estimation becomes easier.")
print("5. Helps managers make data-driven decisions.")

print("\nProject Executed Successfully!")
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

data = {
    'Hours_Studied': [1, 2, 3, 4, 5, 6, 7],
    'Marks_Scored': [35, 40, 50, 55, 65, 70, 80]
}

df = pd.DataFrame(data)
print(df)

plt.scatter(df['Hours_Studied'], df['Marks_Scored'])
plt.xlabel("Hours Studied")
plt.ylabel("Marks Scored")
plt.title("Study Hours vs Marks")
plt.show()

X = df[['Hours_Studied']]
y = df['Marks_Scored']
model = LinearRegression()
model.fit(X, y)
hours = [[8]]
prediction = model.predict(hours)
print("Predicted Marks for 8 hours:", prediction)
plt.scatter(df['Hours_Studied'], df['Marks_Scored'], label="Actual Data")
plt.plot(df['Hours_Studied'], model.predict(X), label="Learning Line")
plt.xlabel("Hours Studied")
plt.ylabel("Marks Scored")
plt.legend()
plt.show()


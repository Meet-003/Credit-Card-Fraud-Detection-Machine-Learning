import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

#Load the dataset
df = pd.read_csv("creditcard.csv")
print(df.info())
print(df.head())

#count of fraud vs non-fraud
sns.countplot(x="Class", data=df, color="r")
plt.title("Fraud vs Non-Fraud Transactions")
plt.show()

print(df['Class'].value_counts())

#Correlation heatmap
plt.figure(figsize=(12,8))
sns.heatmap(df.corr(), cmap="coolwarm", linewidths=0.5)
plt.title("Correlation Heatmap")
plt.show()

#Feature scaling for 'Amount' and 'Time'
scaler = StandardScaler()
df['scaled_amount'] = scaler.fit_transform(df['Amount'].values.reshape(-1, 1))
df['scaled_time'] = scaler.transform(df['Time'].values.reshape(-1, 1))

#Drop original Columns
df.drop(['Amount', 'Time'], axis=1, inplace=True)

#Rearranging Columns
scaled_amount = df.pop('scaled_amount')
scaled_time = df.pop('scaled_time')

df.insert(0, 'scaled_amount', scaled_amount)
df.insert(1, 'scaled_time', scaled_time)

#define features and target
x = df.drop('Class', axis=1)
y = df['Class']

#train-test sp;it with stratification
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

#logistic regression
model = LogisticRegression(class_weight='balanced', max_iter=5000)    #changed max_iter to a higher value
model.fit(x_train, y_train)                                           #because of high dimensionality

#predictions
y_pred = model.predict(x_test)

#confusion matrix
cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True,fmt="d", cmap="Reds")
plt.title("Confusion Matrix")
plt.ylabel("Actual")
plt.show()

print(classification_report(y_test, y_pred))
print(accuracy_score(y_test, y_pred))
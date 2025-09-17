import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
df = pd.read_csv("c:\\Users\\mahis\\Downloads\\train (1).csv")
print(df.head())
print(df.shape) 
print(df.info()) 
print(df.describe()) 
print(df.head(10))
print(df.isnull().sum())
df['Age'] = df['Age'].fillna(df['Age'].mean())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
df = df.drop('Cabin', axis=1)
print(df.head())          
print(df.isnull().sum())  
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)
X = df.drop(['Survived', 'Name', 'Ticket', 'PassengerId'], axis=1)
y = df['Survived']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)
model_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, model_pred)
print("Accuracy:",accuracy)
print("Confusion Matrix:\n", confusion_matrix(y_test, model_pred))
print("Classification Report:\n", classification_report(y_test, model_pred))
cm = confusion_matrix(y_test, model_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix Heatmap')
plt.show()
importances = model.feature_importances_
features = X.columns
plt.figure(figsize=(10,6))
plt.barh(features, importances)
plt.xlabel("Importance")
plt.ylabel("Features")
plt.title("Feature Importance (Decision Tree)")
plt.show()
numeric_df = df.select_dtypes(include=['int64', 'float64'])
corr = numeric_df.corr()
plt.figure(figsize=(10,8))
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title("Feature Correlation Heatmap")
plt.show()








import numpy as np
import pandas as pd
import matplotlib.pyplot as plt 
import seaborn as sns 
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv(r"C:\Users\Admin\OneDrive\Desktop\ml\insurance.csv")
print(df.head())
print(df.info())
print(df.describe())
print(df.columns)
print(df.shape)
print(df.isnull().sum())
print(df.duplicated().sum())

# differnrce between categorical and numerical columns
categorical_columns = df.select_dtypes(include=['object']).columns
numerical_columns = df.select_dtypes(include=['int64', 'float64']).columns
print("Categorical Columns:", categorical_columns)
print("Numerical Columns", numerical_columns)

# # visualization of categorical columns
# for col in categorical_columns:
#     plt.figure(figsize=(8,4))
#     plt.title(f'Distribution of {col}')
#     sns.barplot(x=df[col].value_counts().index, y=df[col].value_counts().values)
#     plt.show()
    
    
# # visualization of numerical columns
# for col in numerical_columns:
#     plt.figure(figsize=(8,4))
#     plt.title(f'Distribution of {col}')
#     sns.histplot(df[col], kde=True)
#     plt.show()
    
    
    
    
# cleaning the data
print(df.duplicated().sum())
df.drop_duplicates(inplace=True)
print(df.duplicated().sum())
print(df.isnull().sum())

# encoding categorical columns
# one hot encoding
df['sex']= df['sex'].map({'male':0, 'female':1})
df['smoker']= df['smoker'].map({'yes':1, 'no':0})
print(df['sex'].value_counts())
print(df['smoker'].value_counts())
print(df.head())

# label encoding
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
df['region'] = le.fit_transform(df['region'])
print(df['region'].value_counts())

df = pd.get_dummies(df, columns=['region'], drop_first=True)
print(df.head())


# Feature selection and Extracting important features
# AS per BMI
df['BMI_Category'] = pd.cut(
	df['bmi'],
	bins=[0, 18.5, 24.9, 29.9, float('inf')],
	labels=['Underweight', 'Normal weight', 'Overweight', 'Obesity'],
)
df = pd.get_dummies(df, columns=['BMI_Category'], drop_first=True)
print(df.head())

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
cols = ['age', 'bmi', 'children']
df[cols] = scaler.fit_transform(df[cols])
print(df.head())




# testing the model
from sklearn.model_selection import train_test_split
X = df.drop('charges', axis=1)
y = df['charges']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)     
from sklearn.linear_model import LinearRegression
model = LinearRegression()
model.fit(X_train, y_train)


from sklearn.metrics import r2_score
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
r2
n = X_test.shape[0]
p = X_test.shape[1]
adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
print("R2 Score:", r2)
print("Adjusted R2 Score:", adj_r2)


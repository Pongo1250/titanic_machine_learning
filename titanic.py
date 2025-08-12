import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

# Load the dataset from seaborn
df = sns.load_dataset('titanic')
print(df.head())

print(df.info()) #Data types + nulls
print(df.describe()) #numeric summary
print(df.isnull().sum()) #count missing values

#Visualize survival rates
sns.countplot(x='survived', data=df)
plt.show()

x = df.drop('survived', axis=1)
y = df['survived']
#split into numeric and categorical columns

num_features = x.select_dtypes(include=['int64', 'float64']).columns
cat_features = x.select_dtypes(include=['object', 'category', 'bool']).columns

print("Numeric:" )
print(list(num_features))
print("Categorical:")
print(list(cat_features))

#build preprocessing pipelines
#numeric fill missing with median
num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
])

#categorical: fill missing with most frequent + one hot encoding
cat_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore')),
])

#combine list into a single column transformer
preprocessor = ColumnTransformer([
    ('num', num_pipeline, num_features),
    ('cat', cat_pipeline, cat_features),
])

#create full pipeline with model
model = Pipeline([
    ('preprocess', preprocessor),
    ('clf', RandomForestClassifier(n_estimators=100, random_state=42)),
])

#train/test, split, fit
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
model.fit(x_train, y_train)

#evaluate model
y_pred = model.predict(x_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

#confusion matrix
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()
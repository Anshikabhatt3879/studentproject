import pandas as pd
from sklearn.linear_model import LogisticRegression, LinearRegression
import pickle

# Data load karo
data = pd.read_csv("students.csv")

# Input features
X = data[['Attendance','Assignment','Internal','StudyHours','PreviousGPA']]

# Pass/Fail model
y_class = data['Result']
clf = LogisticRegression()
clf.fit(X, y_class)

# Marks prediction model
y_reg = data['FinalMarks']
reg = LinearRegression()
reg.fit(X, y_reg)

# Save models
pickle.dump(clf, open("classification_model.pkl","wb"))
pickle.dump(reg, open("regression_model.pkl","wb"))

print("Model Training Completed")
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import pickle
from sklearn.metrics import f1_score,recall_score,accuracy_score
#import a data
df=pd.read_csv('diabetes.csv')

# reduse uncertanity
columns=['Glucose','BloodPressure','SkinThickness','Insulin','BMI'] # reduse all uncertain value inside a Datasheet
for i in columns:
    Q1 = df[i].quantile(0.25)
    Q3 = df[i].quantile(0.75)
    IQR = Q3 - Q1
    filter = (df[i] < Q1 - 1.5 * IQR) | (df[i] > Q3 + 1.5 * IQR)
    df.loc[filter, i] = df[i].median()
    df[i] = df[i].replace(0, df[i].median())

#train data
features=['Pregnancies','Glucose','BloodPressure','SkinThickness','Insulin','BMI','DiabetesPedigreeFunction','Age']
x=df[features]
y=df['Outcome']
x_train,X_test,y_train,y_test = train_test_split(x,y,test_size=0.3,random_state=42)
#preprocessing a datasheet
scaler=StandardScaler()
x_train_scaled=pd.DataFrame(scaler.fit_transform(x_train),columns=features)
x_test_scaled=pd.DataFrame(scaler.transform(X_test),columns=features)
model=LogisticRegression(max_iter=10000 ,class_weight='balanced' )
model.fit(x_train_scaled,y_train)
y_predict=model.predict(x_test_scaled)
f1score=int(f1_score(y_test,y_predict)*100)
accuracy=int(accuracy_score(y_test,y_predict)*100)
recallscore=int(recall_score(y_test,y_predict)*100)
# save a model and scale
pickle.dump(f1score,open('f1score.pkl','wb'))
pickle.dump(accuracy,open('accuracy.pkl','wb'))
pickle.dump(recallscore,open('recallscore.pkl','wb'))
pickle.dump(model,open('model.pkl','wb'))
pickle.dump(scaler,open('scaler.pkl','wb'))
print('model and scaler save')
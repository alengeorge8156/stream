
import streamlit
import pandas
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

streamlit.title("Prediction for steam appid")

data=pandas.read_csv("C:/Users/sajua/OneDrive/Documents/project/steamcharts_1.csv")
df=pandas.DataFrame(data)
df

df.isna().sum()


from sklearn.preprocessing import LabelEncoder

le =LabelEncoder()

for i in df.columns:

    if df[i].dtype =="object":

        df[i]=le.fit_transform(df[i].astype(str))
df


X = df.iloc[:, :-1]
y = df.iloc[:, -1]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

knn = KNeighborsClassifier()
model = knn.fit(X_train, y_train)

y_pred = model.predict(X_test)

print(accuracy_score(y_pred, y_test))




import streamlit as st
import pandas as pd

def input_features():
    
    month = st.text_input("Enter month (e.g. 2025-10)", "2025-10")
    avg_players = st.number_input("Average players", 0.0, 10_000_000.0, 1000.0)
    gain = st.text_input("Gain (include + or - if applicable)", "+10.5")
    gain_percent = st.number_input("Gain percent", -100.0, 1000.0, 5.0)
    peak_players = st.number_input("Peak players", 0, 10_000_000, 5000)
    name = st.text_input("Game name", "Counter-Strike 2")
    steam_appid = st.number_input("Steam App ID", 0, 500000, 730)

    data = {
        "month": month,
        "avg_players": avg_players,
        "gain": gain,
        "gain_percent": gain_percent,
        "peak_players": peak_players,
        "name": name,
        "steam_appid": steam_appid
    }

    features = pd.DataFrame(data, index=[0])
    return features


input_df = input_features()

if st.button("Predict App Metric"):
    
    # Transform if needed
    # scaled_input = scaler.transform(input_df)

    predicted_value = model.predict(input_df)[0]

    st.success(f"Prediction: {predicted_value}")
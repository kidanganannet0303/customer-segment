from flask import Flask, render_template, request
import numpy as np
import pickle

# Load the trained model
with open("customer_segmentation_model.pkl", "rb") as file:
    model = pickle.load(file)

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    annual_income = float(request.form['annual_income'])
    spending_score = float(request.form['spending_score'])

    # Model expects 2 features
    data = np.array([[annual_income, spending_score]])
    prediction = model.predict(data)
    
    return render_template('index.html',
                           output=f"Predicted Customer Cluster : {prediction[0]}")

if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=5000)
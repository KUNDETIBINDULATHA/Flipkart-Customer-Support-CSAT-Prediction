from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load saved model
model = joblib.load("customer_support_model.pkl")

# Load preprocessor
preprocessor = joblib.load("customer_support_preprocessor.pkl")


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None

    if request.method == "POST":

        new_customer = pd.DataFrame({
            "category": [request.form["category"]],
            "Sub-category": [request.form["sub_category"]],
            "channel_name": [request.form["channel_name"]],
            "Product_category": [request.form["product_category"]],
            "Item_price": [float(request.form["item_price"])],
            "connected_handling_time": [
                float(request.form["handling_time"])
            ],
            "Agent_name": [request.form["agent_name"]],
            "Supervisor": [request.form["supervisor"]],
            "Manager": [request.form["manager"]],
            "Tenure Bucket": [request.form["tenure_bucket"]],
            "Agent Shift": [request.form["agent_shift"]]
        })

        new_customer_processed = preprocessor.transform(
            new_customer
        )

        prediction = model.predict(
            new_customer_processed
        )[0]

    return render_template(
        "index.html",
        prediction=prediction
    )


if __name__ == "__main__":
    app.run(debug=True)
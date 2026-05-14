from flask import Flask, render_template, request
import pickle
import os
import pandas as pd

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "Car Prediction LR.pkl")
with open(MODEL_PATH, "rb") as model_file:
    model = pickle.load(model_file)

# Extract categories from the fitted pipeline so the form matches the training data
encoder = model.named_steps["columntransformer"].named_transformers_["onehotencoder"]
name_options = sorted(encoder.categories_[0].tolist())
company_options = sorted(encoder.categories_[1].tolist())
fuel_options = sorted(encoder.categories_[2].tolist())


def format_price(value):
    if value is None:
        return None
    if value == int(value):
        return f"{int(value):,}"
    return f"{value:,.2f}"


def format_price_with_lakhs(value):
    if value is None:
        return None
    lakhs = value / 100000.0
    if lakhs >= 1:
        return f"₹{lakhs:,.2f} lakh"
    thousands = value / 1000.0
    return f"₹{thousands:,.2f} thousand"


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    prediction_message = None
    prediction_value = None
    prediction_label = None
    prediction_display_lakhs = None
    error = None
    form_data = {
        "name": None,
        "company": None,
        "year": None,
        "kms_driven": None,
        "fuel_type": None,
    }

    if request.method == "POST":
        form_data["name"] = request.form.get("name", "").strip()
        form_data["company"] = request.form.get("company", "").strip()
        form_data["year"] = request.form.get("year", "").strip()
        form_data["kms_driven"] = request.form.get("kms_driven", "").strip()
        form_data["fuel_type"] = request.form.get("fuel_type", "").strip()

        try:
            year = int(form_data["year"])
            kms = int(form_data["kms_driven"].replace(",", ""))
        except ValueError:
            error = "Please enter valid numeric values for Year and Kms driven."
        else:
            try:
                X = pd.DataFrame([
                    {
                        "name": form_data["name"],
                        "company": form_data["company"],
                        "year": year,
                        "kms_driven": kms,
                        "fuel_type": form_data["fuel_type"],
                    }
                ])
                pred = model.predict(X)[0]
                prediction_value = max(0.0, round(float(pred), 2))
                prediction_label = f"₹{format_price(prediction_value)}"
                prediction_display_lakhs = format_price_with_lakhs(prediction_value)
                if prediction_value <= 0:
                    prediction_message = (
                        "Based on the selected details, the estimated resale value is ₹0. "
                        "This suggests a very low predicted market value for the chosen car."
                    )
                else:
                    prediction_message = (
                        f"Great news! The estimated resale value for this car is {prediction_label}. "
                        "Use this as a reference for pricing and negotiation."
                    )
            except Exception as exc:
                error = f"Prediction error: {exc}"

    return render_template(
        "index.html",
        name_options=name_options,
        company_options=company_options,
        fuel_options=fuel_options,
        prediction=prediction_value,
        prediction_label=prediction_label,
        prediction_message=prediction_message,
        prediction_display_lakhs=prediction_display_lakhs,
        error=error,
        form_data=form_data,
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5001"))
    app.run(debug=True, port=port)

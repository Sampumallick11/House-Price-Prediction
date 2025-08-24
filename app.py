# from flask import Flask , render_template, request 

# app = Flask(__name__)

# @app.route("/", methods=["GET", "POST"])
# def home():

#         longitude = latitude = summ = 0
#     if request.method == "POST":

#         longitude = request.form.get("longitude")
#         latitude = request.form.get("latitude")

#     summ = float(longitude) + float(latitude)
#         # Process the data as needed
#     return render_template("index.html", addition = summ)

# app.run(debug = True)
# # if __name__ == "__main__":
# #     app.run(debug=True)
from flask import Flask, render_template, request
import main
from main import final_model_reloaded as model
import numpy as np
import pandas as pd

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def home():
    val = None

    if request.method == "POST":
        try:
            # Convert numeric inputs properly
            longitude = float(request.form.get('longitude'))
            latitude = float(request.form.get('latitude'))
            housing_median_age = float(request.form.get('housing_median_age'))
            total_rooms = float(request.form.get('total_rooms'))
            total_bedrooms = float(request.form.get('total_bedrooms'))
            population = float(request.form.get('population'))
            households = float(request.form.get('households'))
            median_income = float(request.form.get('median_income'))
            ocean_proximity = request.form.get('ocean_proximity')  # string value

            # Put into DataFrame
            clms = [
                'longitude', 'latitude', 'housing_median_age', 'total_rooms',
                'total_bedrooms', 'population', 'households', 'median_income',
                'ocean_proximity'
            ]

            data = [[longitude, latitude, housing_median_age, total_rooms,
                     total_bedrooms, population, households, median_income,
                     ocean_proximity]]

            df = pd.DataFrame(data, columns=clms)

            # --- IMPORTANT ---
            # Encode 'ocean_proximity' same way as during training
            # Example: if you used LabelEncoder
            # from sklearn.preprocessing import LabelEncoder
            # le = LabelEncoder()
            # df['ocean_proximity'] = le.fit_transform(df['ocean_proximity'])

            val = model.predict(df)[0]

        except Exception as e:
            val = f"Error: {str(e)}"

        return render_template("index.html", house_value=val)

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)

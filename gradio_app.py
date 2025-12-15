import gradio as gr
import joblib
import numpy as np

# Load model and scaler
model, scaler = joblib.load("model.pkl")

def predict(
    MedInc,
    HouseAge,
    AveRooms,
    AveBedrms,
    Population,
    AveOccup,
    Latitude,
    Longitude
):
    features = np.array([[
        MedInc,
        HouseAge,
        AveRooms,
        AveBedrms,
        Population,
        AveOccup,
        Latitude,
        Longitude
    ]])

    features_scaled = scaler.transform(features)
    price = model.predict(features_scaled)[0]

    return f"Estimated House Price: ${price * 100000:.2f}"

gr.Interface(
    fn=predict,
    inputs=[
        gr.Number(label="Median Income"),
        gr.Number(label="House Age (years)"),
        gr.Number(label="Average Rooms"),
        gr.Number(label="Average Bedrooms"),
        gr.Number(label="Population"),
        gr.Number(label="Average Occupancy"),
        gr.Number(label="Latitude"),
        gr.Number(label="Longitude"),
    ],
    outputs=gr.Textbox(label="Predicted House Price"),
    title="🏠 California House Price Prediction",
    description="Enter area-level housing features to estimate median house price."
).launch()

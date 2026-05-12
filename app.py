import streamlit as st
import requests
import json

# --- 1. SETTINGS & STYLING ---
st.set_page_config(
    page_title="Azure AI Iris Species Predictor",
    layout="wide"
)

# Azure Endpoint Details
ENDPOINT_URL = "http://20.92.208.125:80/api/v1/service/sit788-91p-iris/score"
PRIMARY_KEY = "VrvWhjKxihjW26i2HJiM1Je172xQvIqr"

def extract_prediction(response_json):
    """
    Attempts to extract the predicted Iris species from common Azure ML Designer
    response structures.
    """

    try:
        results = response_json.get("Results", {})

        # Common Azure ML Designer response format
        if isinstance(results, dict):
            for key in ["WebServiceOutput0", "data"]:
                if key in results and isinstance(results[key], list) and len(results[key]) > 0:
                    output = results[key][0]

                    for label_key in ["Scored Labels", "Scored Label", "Scored Labels_Species"]:
                        if label_key in output:
                            return output[label_key], output

                    return "Prediction returned, but label field was not found.", output

        # Fallback if response is a plain list
        if isinstance(results, list) and len(results) > 0:
            output = results[0]
            for label_key in ["Scored Labels", "Scored Label", "Scored Labels_Species"]:
                if label_key in output:
                    return output[label_key], output

        return "Unable to extract prediction from response.", response_json

    except Exception:
        return "Unable to parse Azure response.", response_json


def main():
    st.title("🌸 Iris Flower Species Predictor")
    st.markdown(
        """
        This application uses an **Azure AKS-hosted Machine Learning model** developed in Task 4.1P 
        to classify an Iris flower species based on sepal and petal measurements.
        """
    )

    with st.expander("📖 Input Feature Definitions"):
        st.write(
            """
            - **Sepal Length (cm):** Length of the flower sepal.
            - **Sepal Width (cm):** Width of the flower sepal.
            - **Petal Length (cm):** Length of the flower petal.
            - **Petal Width (cm):** Width of the flower petal.
            
            The model predicts one of three Iris species:
            **Iris-setosa**, **Iris-versicolor**, or **Iris-virginica**.
            """
        )

    # --- 2. INPUT FORM ---
    with st.form("iris_slider_form"):
        st.subheader("Enter Iris Flower Measurements")
        
        col1, col2 = st.columns(2)

        with col1:
            sepal_length = st.slider(
                "Sepal Length (cm)",
                min_value=4.0,
                max_value=8.0,
                value=5.1,
                step=0.1
            )

            sepal_width = st.slider(
                "Sepal Width (cm)",
                min_value=2.0,
                max_value=4.5,
                value=3.5,
                step=0.1
            )

        with col2:
            petal_length = st.slider(
                "Petal Length (cm)",
                min_value=1.0,
                max_value=7.0,
                value=1.4,
                step=0.1
            )

            petal_width = st.slider(
                "Petal Width (cm)",
                min_value=0.1,
                max_value=2.5,
                value=0.2,
                step=0.1
            )

        submit = st.form_submit_button("🚀 Predict Iris Species")

    # --- 3. BACKEND LOGIC ---
    if submit:

        payload = {
            "Inputs": {
                "input1": [
                    {
                        "SepalLengthCm": sepal_length,
                        "SepalWidthCm": sepal_width,
                        "PetalLengthCm": petal_length,
                        "PetalWidthCm": petal_width,
                        "Species": ""
                    }
                ]
            },
            " GlobalParameters ": {}
        }

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {PRIMARY_KEY}"
        }

        try:
            with st.spinner("Sending measurements to the Azure ML endpoint..."):
                response = requests.post(
                    ENDPOINT_URL,
                    json=payload,
                    headers=headers,
                    timeout=30
                )

            st.divider()

            if response.status_code == 200:
                response_json = response.json()
                prediction, output = extract_prediction(response_json)

                st.success(f"### Predicted Iris Species: {prediction}")

                with st.expander("View Azure JSON Response"):
                    st.json(response_json)

                with st.expander("View Request Payload"):
                    st.json(payload)

            else:
                st.error(f"Azure Error {response.status_code}")
                st.code(response.text)

                with st.expander("View Request Payload"):
                    st.json(payload)

        except requests.exceptions.Timeout:
            st.error("The request timed out. Check that the Azure endpoint is running and accessible.")

        except requests.exceptions.RequestException as e:
            st.error(f"A network or endpoint error occurred: {e}")

        except Exception as e:
            st.error(f"An unexpected error occurred: {e}")


if __name__ == "__main__":
    main()
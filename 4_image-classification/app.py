import gradio as gr
import torch
import warnings
from transformers import pipeline

# Suppress warnings
warnings.filterwarnings('ignore')

MODEL_PATH = "food_classification"
if torch.backends.mps.is_built():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

try:
    pipe = pipeline("image-classification", model=MODEL_PATH, device=device)
except Exception as e:
    print(f"Error loading model: {e}")
    pipe = None

def classify_image(image):
    if not pipe:
        return {"Error": 1.0}
    
    if image is None:
        return {}
        
    predictions = pipe(image)
    
    # Format predictions into a dictionary for Gradio Label component
    # predictions is a list of dictionaries: [{'label': 'pizza', 'score': 0.99}, ...]
    results = {}
    for pred in predictions:
        results[pred['label']] = float(pred['score'])
        
    return results

iface = gr.Interface(
    fn=classify_image,
    inputs=gr.Image(type="pil", label="Upload Food Image"),
    outputs=gr.Label(num_top_classes=3, label="Predicted Food Category"),
    title="Food Image Classification",
    description="This application predicts the category of a given food image using a fine-tuned image classification model. Upload an image to see the top predictions.",
    examples=[],
    theme="default"
)

if __name__ == "__main__":
    iface.launch()

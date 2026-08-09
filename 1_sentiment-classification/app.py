import gradio as gr
from transformers import pipeline
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

# Initialize the model and tokenizer using the pipeline
MODEL_PATH = "bert_base_uncased_text-classification-model"
TOKENIZER_PATH = "google-bert/bert-base-uncased"

# Use top_k=None to get probabilities for all classes
try:
    pipe = pipeline("text-classification", model=MODEL_PATH, tokenizer=TOKENIZER_PATH, top_k=None)
except Exception as e:
    print(f"Error loading model: {e}")
    pipe = None

def predict_sentiment(text):
    if not pipe:
        return {"Error": 1.0}
    
    if not text.strip():
        return {}
        
    predictions = pipe(text)
    
    # Format the predictions into a dictionary of {label: score} for Gradio Label component
    # predictions is a list of lists when top_k is used: [[{'label': 'sadness', 'score': 0.9}, ...]]
    results = {}
    for pred in predictions[0]:
        results[pred['label']] = float(pred['score'])
        
    return results

# Create Gradio Interface
iface = gr.Interface(
    fn=predict_sentiment,
    inputs=gr.Textbox(
        lines=4, 
        placeholder="Enter your text here to predict its emotion/sentiment...",
        label="Input Text"
    ),
    outputs=gr.Label(num_top_classes=6, label="Predicted Sentiment"),
    title="Sentiment Classification using Fine-Tuned BERT",
    description="This application predicts the sentiment of a given text. It can classify emotions into: anger, fear, joy, love, sadness, and surprise.",
    examples=[
        ["I am very happy today!"],
        ["I feel so hopeless and desperate."],
        ["This was such a rude and obnoxious comment!"],
        ["I am absolutely terrified of what might happen."],
        ["I love you so much!"],
        ["Wow, I did not expect this to happen!"]
    ],
    theme="default"
)

if __name__ == "__main__":
    iface.launch()

import gradio as gr
import torch
import warnings
from transformers import pipeline, AutoTokenizer

warnings.filterwarnings('ignore')

MODEL_PATH = "qwen_qa360_lora_merged_model"
if torch.backends.mps.is_built():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    text_generator = pipeline(
        "text-generation", 
        model=MODEL_PATH, 
        max_new_tokens=1024, 
        device=device
    )
except Exception as e:
    print(f"Error loading model: {e}")
    text_generator = None
    tokenizer = None

INSTRUCTION = "Perform a QA360 analysis for the following software requirement. Return a structured analysis covering risk_level (High/Medium/Low), automation_candidate (true/false), affected_modules (array), functional_tests (array), negative_tests (array), security_tests (array), accessibility_tests (array), api_tests (array), and regression_scope (array). Return only valid JSON with these exact keys."

def generate_analysis(requirement):
    if not text_generator:
        return "Error: Model not loaded."
    
    if not requirement.strip():
        return "Please enter a software requirement."

    prompt = (
        f"<|im_start|>system\n{INSTRUCTION}<|im_end|>\n"
        f"<|im_start|>user\n{requirement}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

    output = text_generator(
        prompt,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id if tokenizer else 151645
    )

    generated = output[0]["generated_text"]
    response = generated.split("<|im_start|>assistant\n")[-1]
    response = response.replace("<|im_end|>", "").strip()
    
    # Remove markdown codeblocks if generated
    if response.startswith("```json"):
        response = response[7:]
    if response.endswith("```"):
        response = response[:-3]
    return response.strip()

iface = gr.Interface(
    fn=generate_analysis,
    inputs=gr.Textbox(
        lines=4, 
        placeholder="Enter a software requirement...",
        label="Software Requirement"
    ),
    outputs=gr.Code(language="json", label="QA360 Analysis"),
    title="QA360 Analysis Generation",
    description="Generate a QA360 analysis JSON for a given software requirement using a fine-tuned Qwen model.",
    examples=[
        ["Admin can force password reset"],
        ["User can upload a profile picture"],
        ["User can lock account after failed attempt"]
    ]
)

if __name__ == "__main__":
    iface.launch()

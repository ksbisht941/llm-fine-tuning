from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="Qwen/Qwen2.5-1.5B-Instruct",
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True
)
print("Type of model:", type(model))
print("Type of model.parameters():", type(model.parameters()))

params = model.parameters()
if isinstance(params, dict):
    print("It is a dict")
    for k, v in list(params.items())[:2]:
        print("Key:", type(k), k)
        print("Val:", type(v), hasattr(v, 'size'), hasattr(v, 'numel'))
else:
    print("Not a dict")
    try:
        for p in params:
            print(type(p))
            if isinstance(p, str):
                print(f"p is string: {p}")
                print(f"does model have attribute {p}? {hasattr(model, p)}")
            break
    except Exception as e:
        print("Error iterating:", e)

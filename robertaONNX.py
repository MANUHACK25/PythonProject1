from transformers import AutoTokenizer, AutoModel
import torch
import onnx
import os


model_name = 'T-Systems-onsite/cross-en-de-roberta-sentence-transformer'
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)
model.eval()
dummy_input = ["texto de ejemplo para probar el modelo"]
inputs = tokenizer(dummy_input, padding=True, truncation=True, return_tensors="pt")

user_home = os.path.expanduser("~")
downloads_folder = os.path.join(user_home, "Downloads")
onnx_path = os.path.join(downloads_folder, "robertaGermanEnglish.onnx")

torch.onnx.export(
    model,
    (inputs['input_ids'], inputs['attention_mask']),
    onnx_path,
    input_names=['input_ids', 'attention_mask'],
    output_names=['output'],
    dynamic_axes={'input_ids': {0: 'batch_size', 1: 'sequence_length'},
                  'attention_mask': {0: 'batch_size', 1: 'sequence_length'},
                  'output': {0: 'batch_size'}}
)


print(f"Modelo exportado a ONNX en: {onnx_path}")

onnx_model = onnx.load(onnx_path)
onnx.checker.check_model(onnx_model)

print("Modelo ONNX verificado.")
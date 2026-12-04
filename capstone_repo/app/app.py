import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_ID = "KunalP2412/signal-desk-distilbert"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
model.eval()


def classify(text):
    if not text or not text.strip():
        return {}
    inputs = tokenizer(text, truncation=True, max_length=256, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)[0]
    top = torch.topk(probs, k=3)
    return {
        model.config.id2label[i.item()]: float(p)
        for p, i in zip(top.values, top.indices)
    }


examples = [
    ["A mobile manipulator learns to grasp unseen objects using tactile feedback and a model predictive controller, and is evaluated on a real robot arm in cluttered scenes."],
    ["We prove an upper bound on the chromatic number of graphs with bounded maximum degree and characterize the extremal cases using a new inductive argument."],
    ["We present a transformer-based model for machine translation of low-resource languages and show gains in BLEU score across twelve language pairs."],
    ["This paper studies flaky tests in continuous integration pipelines and proposes a technique to detect them automatically from build logs."],
    ["We introduce a convolutional architecture for semantic segmentation of street scenes that improves mean IoU on standard benchmarks."],
]

demo = gr.Interface(
    fn=classify,
    inputs=gr.Textbox(
        lines=8,
        label="Paper title and abstract",
        placeholder="Paste a title and abstract here...",
    ),
    outputs=gr.Label(num_top_classes=3, label="Top 3 predicted classes"),
    title="Signal Desk",
    description="Paste the title and abstract of a research paper. A fine-tuned DistilBERT predicts which of 5 arXiv areas it belongs to: Robotics, Software Engineering, Mathematics, Computer Vision, or Computation and Language.",
    examples=examples,
)

if __name__ == "__main__":
    demo.launch()

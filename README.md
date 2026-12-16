# MedAnswer AI

**MedAnswer AI** is a university biomedical NLP research application that performs local question-answering over biomedical research abstracts using a reinforcement-learning LoRA adapter trained with **GRPO** on **PubMedQA**.

Given a biomedical research context and a research question, the system predicts exactly one label: **`yes`**, **`no`**, or **`maybe`**.

> **Disclaimer:** This application is an academic research demonstration and must not be used for medical diagnosis or treatment decisions.

---

## Project Structure

```text
MedAnswer-AI/
├── app.py              # Streamlit academic SaaS dashboard
├── model.py            # Local PyTorch / Transformers / PEFT inference module
├── requirements.txt    # Python dependencies
├── README.md           # Project documentation
├── .gitignore          # Git ignore rules
├── .env.example        # Optional environment variable template
└── assets/
    └── medanswer_logo.svg
```

---

## Model Architecture

- **Base Model:** [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- **Adapter Repository:** [`hacene0602/pubmedqa-grpo`](https://huggingface.co/hacene0602/pubmedqa-grpo)
- **Fine-Tuning Method:** LoRA / QLoRA (`peft_type: LORA`, `r=8`, `lora_alpha=16`, `lora_dropout=0.05`)
- **Target Modules:** `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`
- **Task Type:** `CAUSAL_LM`

The Hugging Face repository stores the trained LoRA adapter weights (`adapter_model.safetensors`), adapter configuration (`adapter_config.json`), and tokenizer files. At runtime, `model.py` loads the base model and attaches the LoRA adapter locally via `PeftModel`.

---

## Training Methodology

- **Dataset:** PubMedQA (`pqa_labeled`)
- **Reinforcement Learning Algorithm:** Group Relative Policy Optimization (GRPO)
- **Objective:** Align the compact 0.5B instruction model to produce accurate, format-compliant single-label biomedical decisions (`yes`, `no`, or `maybe`) without a separate value/critic network.

---

## Reward Function

GRPO optimizes policy completions using a verifiable binary classification reward designed for PubMedQA:
- **Correct answer:** `1.0` (when the extracted prediction matches the ground-truth PubMedQA label: `yes`, `no`, or `maybe`)
- **Incorrect answer:** `0.0`

---

## Installation

1. Clone or open the project directory:
   ```bash
   cd MedAnswer-AI
   ```

2. Create and activate a Python virtual environment (recommended):
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # Linux / macOS:
   source .venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. *(Optional)* Copy `.env.example` to `.env` if you want to set `HF_TOKEN` for faster Hugging Face Hub downloads.

---

## Execution

Run the Streamlit dashboard locally:

```bash
streamlit run app.py
```

The first inference or model verification downloads `Qwen/Qwen2.5-0.5B-Instruct` and `hacene0602/pubmedqa-grpo` to your local Hugging Face cache and caches the loaded `PeftModel` in memory.

---

## Evaluation Results (Before / After GRPO)

> *Placeholders below are reserved for your recorded experimental evaluation metrics on PubMedQA (`pqa_labeled`).*

| Model Variant | Accuracy (%) | Macro F1 (%) | Notes |
| :--- | :---: | :---: | :--- |
| Base `Qwen/Qwen2.5-0.5B-Instruct` (Zero-Shot) | `[TBD]` | `[TBD]` | Baseline before GRPO fine-tuning |
| `hacene0602/pubmedqa-grpo` (LoRA + GRPO) | `[TBD]` | `[TBD]` | Trained RL adapter |

---

## Five Real Prediction Examples

> *Placeholders below are reserved for real outputs captured from your evaluation runs.*

1. **Example 1**
   - **Question:** `[Insert PubMedQA question]`
   - **Ground Truth:** `[yes / no / maybe]`
   - **Model Prediction:** `[TBD]`
2. **Example 2**
   - **Question:** `[Insert PubMedQA question]`
   - **Ground Truth:** `[yes / no / maybe]`
   - **Model Prediction:** `[TBD]`
3. **Example 3**
   - **Question:** `[Insert PubMedQA question]`
   - **Ground Truth:** `[yes / no / maybe]`
   - **Model Prediction:** `[TBD]`
4. **Example 4**
   - **Question:** `[Insert PubMedQA question]`
   - **Ground Truth:** `[yes / no / maybe]`
   - **Model Prediction:** `[TBD]`
5. **Example 5**
   - **Question:** `[Insert PubMedQA question]`
   - **Ground Truth:** `[yes / no / maybe]`
   - **Model Prediction:** `[TBD]`

---

## Limitations

- **Model Scale:** At 0.5B parameters, the model has limited capacity for complex multi-hop biomedical reasoning or subtle statistical interpretation.
- **Domain Scope:** Designed for PubMedQA-style research abstracts and questions; not validated on electronic health records or clinical dialogues.
- **No Confidence Calibration:** Outputs a discrete label (`yes`, `no`, or `maybe`) without calibrated probability scores or clinical explanations.
- **Not for Clinical Use:** Strictly an academic research demonstration and must not be used for medical diagnosis or treatment decisions.

# Llama-3.1-8B Medical Triage & Clinical Q&A Assistant

Fine-tuned **Meta-Llama-3.1-8B-Instruct** using **Unsloth** (QLoRA, 4-bit) on **25,000 curated medical Q&A examples** merged from three open clinical datasets:
- `lavita/ChatDoctor-HealthCareMagic-100k` (15,000 filtered consultations)
- `medalpaca/medical_meadow_medical_flashcards` (6,000 clinical concepts)
- `medalpaca/medical_meadow_medqa` (4,000 diagnostic reasoning cases)

- **Hugging Face Model:** [Ayush1029384756/llama3.1-8b-medical-triage](https://huggingface.co/Ayush1029384756/llama3.1-8b-medical-triage)
- **Training Metrics:** Validation loss reduced from `1.361` to `1.287` over 500 steps (effective batch size 16) on an NVIDIA Tesla T4 GPU.

## Quick Start

```bash
pip install unsloth torch transformers
python inference.py

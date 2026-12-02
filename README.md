# Multi-Agent Transfer

Official Repository for Paper: **Generating Transferable Adversarial Examples via a Multi-Agent Scheduling Framework**

## 🚀 Environment Setup

Since our mechanisms are built upon established frameworks, please follow the original setup instructions:

- **Image Classification:** Refer to the official [TransferAttack](https://github.com/Trustworthy-AI-Group/TransferAttack) repository for dependency and dataset setup.

Install a CUDA-compatible PyTorch build, then run `pip install -r requirements.txt`.

## 🧭 Overview

![Overview of the multi-agent scheduling framework](overview.png)

## 📁 Dataset

ImageNet-compatible Dataset. We have downloaded and stored the images in *./data/images*. Labels are in `./data/labels.csv`.

## 📊 Evaluate Adversarial Examples

We provide 1,000 adversarial examples per method, crafted using ViT-B as the surrogate, in *./output*.

- `Ours_ViT-B`
- `OPS_ViT-B`

To evaluate both sets, run:

```bash
python -m transferattack.evaluation --source vit \
  --output-dir output --device cuda:0
```

## 🛠️ Craft Adversarial Examples

### TransferAttack (Image Classification)

In [api/settings.py](api/settings.py), `BASE_URL` is the Alibaba Cloud Model Studio OpenAI-compatible endpoint and `MODEL` defaults to `qwen3.6-plus`. Set `DASHSCOPE_API_KEY` to your own key with access to this model. See the prompts in [agent/](agent/).

**Running an Attack Example:** Assuming you are in the repository root directory with properly configured datasets, run:

```bash
export DASHSCOPE_API_KEY="YOUR_API_KEY"

# Ours (ViT-B)
python run_main.py --source vit --stage all \
  --output-dir "output/Ours_ViT-B_new" --device cuda:0
```

## 🙏 Acknowledgements

We would like to thank the authors of the following works, which significantly facilitated our research and codebase construction.

- [TransferAttack](https://github.com/Trustworthy-AI-Group/TransferAttack)
- [MDCS_attack](https://github.com/AndssY/MDCS_attack)

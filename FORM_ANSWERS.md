# Project form answers — draft, not submitted

These answers match the executed project and the supplied form screenshots. Enter personal/team details yourself. The screenshots do not show a deadline, so the exact due date has not been verified.

## Tentative Project title

LeafCheck: Explainable Tomato Leaf Disease Detection with Photo-Quality Checks and Uncertainty Handling

## Agricultural data collected from which state?

Not applicable — secondary PlantVillage image dataset. Indian state of collection is not provided in the source metadata; no state-level field data was collected.

## Agricultural data collected from which district?

Not applicable — district of collection is not provided in the PlantVillage source metadata; no district-level field data was collected.

## Crop type and Crop variety

Tomato (Solanum lycopersicum). Classes: healthy, early blight, and late blight. Cultivar / crop variety is not specified in the source dataset.

## Type of problem you want to solve in agriculture

Image-based screening of tomato leaves for early blight, late blight, or healthy appearance. The project also checks photo quality, returns an uncertain result for low-scoring predictions, explains influential image regions using occlusion sensitivity, and measures performance under simulated lighting and blur changes. It is a benchmark prototype; regional field validation remains future work.

## Data source URL — multi-select

Select **Other** and enter:

https://github.com/spMohanty/PlantVillage-Dataset ; https://huggingface.co/datasets/mohanty/PlantVillage

Images were downloaded from the original author's GitHub repository. Official split manifests and leaf grouping metadata were downloaded from the author's Hugging Face distribution. **Do not select the Kaggle PlantVillage checkbox for this implementation:** that mirror was not the download source. The other listed agricultural portals were not used.

## Type of learning methods being planned — multi-select

- **Select: Supervised learning** — labeled healthy / disease images train the logistic regression head and random forest baseline.
- **Select: Deep Learning & Computer Vision** — a frozen ImageNet-pretrained MobileNetV2 extracts image features; image preprocessing, quality checks, and occlusion visualization are also implemented.
- Leave **Unsupervised learning & Clustering** unchecked — not used.
- Leave **Reinforcement Learning & Probabilistic Models** unchecked — no reinforcement learning or dedicated probabilistic-model approach was used. Producing probability-like scores alone is not a reason to select this combined category.

## Type of LLM and Coding software being used — multi-select

- **Select: https://www.python.org/**
- **Select: Other**, and enter: `OpenAI ChatGPT / Codex (https://chatgpt.com) for code and documentation assistance; NumPy, Pillow, scikit-learn, SciPy, Matplotlib, and ONNX Runtime for implementation. Local HTML/CSS/JavaScript interface.`
- Google Colab was **not used to execute** the reported experiment. A notebook is supplied, but that does not mean Colab was used.
- Do not select `chatbot.app/gpt5-m`, `chatday.ai`, or `chat-box.ai` as substitutes for ChatGPT; those are different services.
- Gemini, Copilot, Perplexity, Grok, DeepSeek, Qwen, AI Studio, and NotebookLM were not used.

## Abstract of the project — maximum 300 words

LeafCheck is a computer vision prototype that screens tomato leaf photographs for healthy appearance, early blight, and late blight. Its distinguishing features are photo-quality checks, an uncertain-result option, visual explanations, and explicit testing under degraded photo conditions.

The project uses 1,504 PlantVillage images after removing two decoded duplicates. Images are divided into 901 training, 300 validation, and 303 held-out test samples. Official source partitions and available leaf-group metadata are used, with normalized fallback identifiers where metadata is missing. No overlap remains among the resulting group identifiers, although incomplete metadata prevents guaranteeing independence for every physical leaf. The source does not provide Indian state, district, or cultivar information.

A frozen, ImageNet-pretrained MobileNetV2 extracts image features. A supervised multinomial logistic regression classifier is trained on these features and compared with a random forest using color and texture features. Validation data selects regularization, temperature scaling, and a prediction-score threshold; test labels are reserved for evaluation.

The transfer-learning model achieves 96.04% test accuracy and 0.9603 macro F1, compared with 89.11% baseline accuracy. Synthetic blur reduces accuracy to 67.99%, while the quality gate requests retakes for all blurred test photos. The combined gate accepts 95.38% of clean test images with 95.85% accepted accuracy; it does not improve clean-test accuracy in this experiment. Occlusion sensitivity highlights influential image regions without claiming lesion segmentation.

A local upload interface, trained model, reproducible code, source manifest, test predictions, and evaluation report are supplied. This is an educational benchmark prototype, not a field-validated diagnostic system. Future work includes expert-labeled regional field photographs and broader disease coverage.

## Short explanation of what makes it different

A basic classifier always returns one disease name. LeafCheck adds a retake request for poor photos, a low-score uncertainty option, model-sensitivity maps, a baseline comparison, and a measured robustness audit. These features make the project's strengths and failures visible; they are established methods combined into one transparent student project.

# Sources, provenance, and assistance

Retrieved 14 November 2026. Downloading public secondary images is not local field collection.

| Item | Actual source | Use |
|---|---|---|
| Leaf photographs and folder labels | https://github.com/spMohanty/PlantVillage-Dataset | Three tomato classes; selected image files pinned to the commit recorded in `data/source_commit.txt` |
| Official color train/test lists | https://huggingface.co/datasets/mohanty/PlantVillage/resolve/main/splits/color_train.txt and https://huggingface.co/datasets/mohanty/PlantVillage/resolve/main/splits/color_test.txt | Source partition membership; complete downloaded lists included |
| Author leaf grouping map | https://huggingface.co/datasets/mohanty/PlantVillage/resolve/main/leaf_grouping/leaf-map.json | Keep known images of the same leaf together; downloaded bytes included as `data/map.json` |
| Dataset card and license statement | https://github.com/spMohanty/PlantVillage-Dataset/blob/master/README_HF.md | Lists CC BY-SA 3.0 and explains leaf grouping; supplied dataset subset retains this attribution and license notice |
| Original disease detection study | https://doi.org/10.3389/fpls.2016.01419 | Background on controlled-image disease classification and the need for field generalization; original published results are not presented as this project's results |
| Original repository paper | https://arxiv.org/abs/1511.08060 | Hughes and Salathé (2015), *An open access repository of images on plant health to enable the development of mobile disease diagnostics* |
| MobileNetV2 weights | https://huggingface.co/onnxmodelzoo/mobilenetv2-12/resolve/main/mobilenetv2-12.onnx | ONNX Model Zoo mirror, ImageNet-pretrained; expose global average pooled features, freeze backbone |
| Model source, normalization, license | https://github.com/onnx/models/blob/main/validated/vision/classification/mobilenet/README.md | RGB normalization and model description; Apache 2.0 |
| MobileNetV2 paper | https://arxiv.org/abs/1801.04381 | Sandler et al. (2018), *MobileNetV2: Inverted Residuals and Linear Bottlenecks* |
| Runtime | https://onnxruntime.ai/docs/api/python/api_summary.html | CPU InferenceSession |
| Classifier and calibration | https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html and https://scikit-learn.org/stable/modules/calibration.html | Logistic regression and temperature scaling concepts |
| Random forest baseline | https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html | Supervised baseline on handcrafted color / local binary pattern features |
| Code and writing assistance | https://chatgpt.com | OpenAI ChatGPT / Codex assisted project design, coding, debugging, and documentation. Students should review the code and results and disclose assistance according to their course rules. |

## Attribution

Dataset: Mohanty, S. P., Hughes, D. P., and Salathé, M. (2016). *Using deep learning for image-based plant disease detection*. Frontiers in Plant Science 7:1419. DOI: 10.3389/fpls.2016.01419. PlantVillage images are redistributed here as a small educational subset, attributed to the original creators, under the author's dataset-card statement of Creative Commons Attribution-ShareAlike 3.0: https://creativecommons.org/licenses/by-sa/3.0/ . The license notice applies to the included dataset images and derived dataset materials, not automatically to unrelated third-party libraries.

Pretrained ONNX model: ONNX Model Zoo MobileNetV2, Apache License 2.0. Its weights were trained on ImageNet. A copy of the Apache license is in `models/APACHE-2.0.txt`. The original ImageNet classification head is unused; only pooled image features feed the new tomato classifier. NumPy, Pillow, SciPy, scikit-learn, Matplotlib, requests, and ONNX Runtime retain their respective upstream licenses.

The project's report records its own execution results. No accuracy values are borrowed from published studies. No local state/district, collection date, cultivar, or agronomist review has been invented. Photographs are not scraped from search results. Kaggle, government crop portals, live weather, user location, and paid LLM APIs are not runtime data sources.

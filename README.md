<div align="center">
  <h2><b>(AAAI'27) ViTexSZ: Heterogeneous Vision–Text Knowledge Distillation for EEG Seizure Detection</b></h2>
</div>

This repository contains the code for our AAAI 2027 paper introducing **ViTexSZ**, a heterogeneous vision–text knowledge distillation framework for EEG seizure detection.

> If you find ViTexSZ useful in your research, please consider giving this repository a star ⭐ and citing our paper 📚.

```bibtex
@inproceedings{liu2027vitexsz,
  title     = {{ViTexSZ}: Heterogeneous Vision--Text Knowledge Distillation for {EEG} Seizure Detection},
  author    = {Chenxi Liu and Mingzhao Li and Yicong Liu and Hao Miao and Hongyuan Zhang and Ziyi Chen and Gaofeng Meng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Abstract

Automated seizure detection from electroencephalography (EEG) is essential for continuous neurological monitoring, particularly for subclinical epileptic seizures that may exhibit only subtle electrographic changes. Existing time-series methods are often designed for fixed EEG channel configurations, thereby limiting their applicability to heterogeneous EEG recordings with irregular channel layouts. Although visual and language modeling offer promising alternatives, aligning heterogeneous EEG representations with clinical semantics remains challenging. We introduce **ViTexSZ**, a heterogeneous **V**ision–**T**ext knowledge distillation framework for EEG **S**ei**Z**ure detection. ViTexSZ converts EEG recordings into structured waveform images and introduces a query-based multi-channel alignment module that maps source-dependent visual features into a unified token space. A heterogeneous teacher further integrates the aligned EEG representations with clinical prompts through a multimodal large language model, associating high-level clinical semantics with seizure-related evidence. Vision–text knowledge distillation then transfers the teacher representations to a lightweight student during detection. Experiments on four EEG seizure datasets demonstrate the generalizability of ViTexSZ across both subclinical and general seizure detection scenarios, achieving the highest accuracy on all datasets and relative improvements of up to 12.9% over the second-best baselines, demonstrating its effectiveness.

<p align="center">
  <img width="900" alt="ViTexSZ framework" src="assets/framework.png" />
</p>

## Dependencies

* Python >= 3.10
* PyTorch >= 2.4
* torchvision >= 0.19
* Transformers >= 4.57, < 5.0

```bash
python -m pip install -e .
```

## Datasets

[CHB-MIT Scalp EEG Database](https://physionet.org/content/chbmit/1.0.0/)

## 🚀 CHB-MIT Tutorial

Given the complexity of the ViTexSZ architecture and training pipeline, we provide a tutorial based on the publicly available CHB-MIT dataset to help readers understand and train the model. As CHB-MIT does not include intracranial EEG (iEEG) recordings, the tutorial uses a scalp-EEG-only version of ViTexSZ, with minor adjustments to reduce image processing overhead and facilitate learning and reproducibility.

👉 For details, see the [ViTexSZ CHB-MIT Tutorial](https://huggingface.co/akatsuky999/ViTexSZ_CHBMIT).

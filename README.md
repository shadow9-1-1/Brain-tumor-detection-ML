# Brain tumor classification from MRI images

Course project based on [Alqaraleh et al., Scientific Reports (2026)](https://doi.org/10.1038/s41598-025-33215-z).
The task is to classify individual MRI images as glioma, meningioma, no tumor or pituitary tumor.
For education only. No clinical use.

## Setup

Run from the repository root with Python 3.13. In PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python dataset.py
```

The script downloads and checks [Masoud Nickparvar's Brain Tumor MRI Dataset, version 1](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset/versions/1)
(CC BY 4.0). The original 7,023 public images match Table 2's class counts.
The paper also describes private Jordanian hospital data. Those cases are unavailable here.
Images stay under `data/` and are excluded from Git.

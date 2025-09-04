# Learning From Data – Homeworks

This repository contains solutions for **Homework 1** and **Homework 2** from the *Learning From Data* course.  
The projects have been restructured to follow professional open-source conventions: source code under `src/`, Jupyter notebooks under `notebooks/`, and datasets under `data/`.

---

## 🗂️ Repository Structure

```
LearningFromData-homeworks/
├─ hw1/
│  ├─ src/
│  │   ├─ linear_regression.py
│  │   ├─ metrics.py
│  │   ├─ optim.py
│  │   ├─ search.py
│  │   ├─ utils.py
│  │   └─ error_utils/ (setup.py, error_utils.c)
│  └─ notebooks/
│      └─ hw1.ipynb
│
├─ hw2/
│  ├─ p1/
│  │   ├─ src/ (logreg.py, ovr_logreg.py, mlp.py, svm.py)
│  │   └─ notebooks/ (hw2_p1.ipynb)
│  └─ p2/
│      ├─ src/ (kmeans.py, pca.py, utils.py)
│      ├─ data/ (0001-image.nii.gz, 0001-label.nii.gz)
│      └─ notebooks/ (hw2_p2.ipynb)
│
├─ LICENSE
├─ README.md
└─ .gitignore

```

- **hw1**: Linear regression and error analysis (includes C extension `error_utils`).
- **hw2/p1**: Classification tasks — Logistic Regression, One-vs-Rest Logistic Regression, MLP, and SVM.
- **hw2/p2**: Unsupervised learning — PCA, K-Means; includes sample medical imaging data (`.nii.gz`).

---

## 🚀 Quick Start

```bash
# 1) Create & activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2) Install common dependencies
pip install numpy scipy scikit-learn matplotlib jupyter

# 3) Run notebooks
jupyter notebook hw1/notebooks/hw1.ipynb
jupyter notebook hw2/p1/notebooks/hw2_p1.ipynb
jupyter notebook hw2/p2/notebooks/hw2_p2.ipynb

# 4) Or run Python modules directly
python hw1/src/linear_regression.py
python hw2/p1/src/logreg.py
python hw2/p2/src/kmeans.py
```

> Note: For `hw1/src/error_utils`, if native compilation is required:  
> ```bash
> cd hw1/src/error_utils
> python setup.py build_ext --inplace
> ```

---

## 📦 Dependencies

Typical stack (adjust if required):
```
python>=3.9
numpy
scipy
scikit-learn
matplotlib
jupyter
```
For `hw2/p2/data`, you may need `nibabel` if you process `.nii.gz` files:
```
pip install nibabel
```

---

## ✅ Key Learning Outcomes

- Hands-on implementation of **supervised learning** (linear regression, logistic regression, MLP, SVM).  
- Application of **unsupervised learning** (PCA, K-Means).  
- Use of **C extensions** in Python for performance (error analysis).  
- Clear separation of **code vs. notebooks vs. data**, improving reproducibility.  

---

## 📜 License

Released under the **MIT License** — see [LICENSE](LICENSE).

---

## 🙌 Acknowledgments

Course scaffolding and datasets provided by the instructor (if applicable).  
All solution code authored by **İbrahim Bancar** unless noted otherwise.

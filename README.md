# Hospital Readmission Risk for Diabetic Patients

Predicting, at the point of discharge, whether a diabetic patient will be readmitted to hospital within 30 days, using a neural network written from scratch in NumPy.

Coursework project for **6COSC020W Applied AI**, University of Westminster (2026/27).

## Overview

Follow-up support after discharge can reduce readmissions, but hospitals cannot offer it to everyone. This project estimates each patient's risk so that support can go first to those most likely to need it.

- **Real data:** 101,766 hospital stays from 130 US hospitals
- **Built from scratch:** forward pass, backpropagation, Adam optimiser and early stopping, using only NumPy
- **Verified:** gradient check, XOR test and comparison with scikit-learn
- **Tested fairly:** no patient appears in more than one data split, and the test data was kept back until the model was final
- **Responsible AI:** results compared by race, gender and age, with estimates of energy and storage use

## Results

Performance on 15,011 hospital stays from patients the models had never seen:

| Method | AUC | 95% range |
|---|---|---|
| Past inpatient stays only (simple rule) | 0.604 | 0.589 to 0.619 |
| Logistic regression (baseline) | 0.656 | 0.642 to 0.669 |
| **Neural network (32-16)** | **0.663** | 0.649 to 0.676 |

*AUC measures how well a model ranks patients by risk: 0.5 is guessing and 1 is perfect.*

At the chosen cut-off, the network flags 21% of stays and catches 36% of readmissions. About 1 in 5 flagged stays were readmitted, compared with about 1 in 8 overall.

**Main findings**

- The network's advantage over logistic regression is real but small (+0.007 AUC).
- Past inpatient stays and discharge destination are the strongest predictors.
- The model catches only 13% of readmissions among patients with no inpatient stay in the previous year. This is its main weakness.
- Adding artificial patients before splitting the data inflates the AUC to 0.98, while the same model scores 0.62 on real unseen patients.

## How it works

```mermaid
flowchart TD
    A[UCI dataset<br/>101,766 stays] --> B[Clean and recode]
    B --> C[Split by patient]
    C --> D[Training 70%]
    C --> E[Validation 15%]
    C --> F[Test 15%]
    D --> G[Train logistic regression<br/>and 6 neural networks]
    E --> H[Choose best network<br/>and risk cut-off]
    G --> H
    H --> I[Final evaluation<br/>and fairness checks]
    F --> I
    H --> J{New patient:<br/>risk at or above cut-off?}
    J -->|Yes| K[Offer follow-up]
    J -->|No| L[Standard discharge]
```

Scaling and category lists are learned from the training data only, then applied to all three splits.

## Repository contents

| File | Description |
|---|---|
| [`Hospital-readmission-risk-for-diabetic-patients Private.ipynb`](Hospital-readmission-risk-for-diabetic-patients%20Private.ipynb) | Main notebook: implementation, testing and evaluation, EDI and sustainability (Parts C to E) |
| [`Part_A.ipynb`](Part_A.ipynb) | Literature review of AI in hospitals and medicine |
| [`Part_B.ipynb`](Part_B.ipynb) | Comparison of logistic regression, k-means clustering and neural networks |
| [`SinCopy.ipynb`](SinCopy.ipynb) | Study copy of Parts C and D with explanations in Sinhala |

## Getting started

You need Python 3 and Jupyter. The dataset is stored inside the notebook, so there is nothing else to download.

1. Clone the repository:

   ```bash
   git clone https://github.com/ShenalSen/Hospital-readmission-risk-for-diabetic-patients.git
   ```

2. Move into the project folder:

   ```bash
   cd Hospital-readmission-risk-for-diabetic-patients
   ```

3. Install the libraries:

   ```bash
   pip install numpy pandas matplotlib scikit-learn notebook
   ```

4. Start Jupyter:

   ```bash
   jupyter notebook
   ```

5. Open the main notebook and choose **Run All**. It takes about a minute on an ordinary computer, with no graphics card needed.

Tested with Python 3.13, NumPy 2.6, pandas 3.1, Matplotlib 3.11 and scikit-learn 1.10. The random seed is fixed so that results can be reproduced. Very small differences are possible with other library versions.

## Data

The project uses the *Diabetes 130-US Hospitals for Years 1999-2008* dataset from the UCI Machine Learning Repository. It is de-identified and describes each stay using patient details, diagnoses, tests, medication and past visits. About 11% of stays were followed by a readmission within 30 days.

The copy in the notebook is compressed. The stay ID was removed and patient numbers were replaced with a simple counter. All other values are unchanged.

## Limitations

- The data is from US hospitals between 1999 and 2008, so results may not apply to other countries or to current care.
- Most flagged patients are not readmitted, so the model suits low-risk support such as a phone call.
- Important factors such as income and support at home are not in the data.
- Some patient groups are too small to judge fairness with confidence.

> **This is a student prototype, not a medical device. It must not be used to make decisions about real patients.**

## Use of AI tools

Claude (Anthropic) was used to help plan the project, write code, find sources and draft text. Details are given in the LLM statements inside the notebooks.

## References

- Clore, J., Cios, K., DeShazo, J. and Strack, B. (2014) *Diabetes 130-US Hospitals for Years 1999-2008* [dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5230J
- Strack, B. et al. (2014) 'Impact of HbA1c measurement on hospital readmission rates: analysis of 70,000 clinical database patient records', *BioMed Research International*, 2014, 781670. https://doi.org/10.1155/2014/781670

The full reference lists are in the notebooks.

## Author and licence

Created by Shenal Senaratne. The code is released under the [MIT License](LICENSE). The dataset belongs to its original authors and has its own terms, given on the UCI page.

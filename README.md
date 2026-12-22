# PIsApp

A Streamlit research prototype for exploring the estimated probability of a documented pressure injury during an ICU stay. Use synthetic examples only. The prototype has not been validated for admission or serial assessments and should not guide patient care.

## Run locally

Use Python 3.13 in a virtual environment.

```sh
python -m pip install -r requirements.txt
python -m streamlit run appnew.py
```

The original Community Cloud entry point is `appnew.py`. Keep `model.json`, `style.css` and `requirements.txt` in the same directory. The Linux x86-64 deployment uses the CPU build of XGBoost.

## Check the example

The initial synthetic example returns **35.87%**. Change inputs and select **Predict** to recalculate. Select **Reset example** to restore the initial values. Serum albumin is in g/L, glucose in mmol/L and neutrophils in ×10⁹/L. A checked box supplies 1 to the model.

The classifier uses a probability above 0.50 for its higher category. This threshold is for evaluating the classifier. Signed TreeSHAP contributions add to the baseline in log odds and describe the fitted model, without implying treatment effects.

## Model

The revised XGBoost model was trained on 456 of 639 ICU stays after removing duplicate records. The held-out test set comprised 183 stays. Each record included one ICU duration, with observed values ranging from 1 to 108 days. The value entered for duration may include time after an injury. The application uses the fitted model and a synthetic example without requiring any study records.

Run the synthetic example tests with `python -m unittest discover -s tests`.

# Deep Learning Project – Railway Track Defect Classification

- Student registration number: **2601050112**
- Dataset: Railway Track Fault Detection (Kaggle, `archive.zip`) 
- Class 1 (label 0): `defective`   Class 2 (label 1): `non_defective`
- Kaggle URL: **[KAGGLE_URL](https://www.kaggle.com/datasets/gpiosenka/railway-track-fault-detection-resized-224-x-224)**
- Split per class: 8 training + 2 testing images (20 images total)

## Modules (railway_app/modelsdl)
preprocessing, perceptron, mlp, cnn, resnet, efficientnet, convnext, vit, rnn, lstm, gru, transformer, nanogpt
(each model trains for at most 5 epochs on 28x28 grayscale images; nanoGPT is a patch generator, not a classifier).
`.\.venv\Scripts\python.exe -m railway_app.modelsdl.preprocessing`
`.\.venv\Scripts\python.exe -m railway_app.modelsdl.perceptron`

## Run
Install Python 3.11, then double-click `run.bat`, or:
`.\.venv\Scripts\python.exe -m pip install -r requirements.txt`
`.\.venv\Scripts\python.exe manage.py runserver`
Open http://127.0.0.1:8000/

## Dataset attribution
Images are a 20-image selection from **[KAGGLE_URL](https://www.kaggle.com/datasets/gpiosenka/railway-track-fault-detection-resized-224-x-224)** by <ORIGINAL AUTHOR>,
licensed CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/).
Changes: selected 10 images per class and converted them to PNG.
These images remain under CC BY-SA 4.0.

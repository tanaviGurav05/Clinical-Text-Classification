# Clinical Text Classification with Transformer Models and Medical Entity Interpretation

# Project Overview
Clinical Text Classification with Transformer Models and Medical Entity Interpretation is a Master's-level Artificial Intelligence and Natural Language Processing project developed to automatically classify clinical text and extract meaningful medical information from unstructured healthcare documents.
The system uses Machine Learning and Transformer-based models, including Bio_ClinicalBERT, to understand clinical terminology, classify medical records, and identify important medical entities. An interactive Streamlit application is developed to make clinical text analysis easier and more accessible.
The main aim of this project is to reduce manual effort in clinical text analysis and improve the organization and interpretation of healthcare information.
# Project Objectives
•	To collect and analyze a publicly available, de-identified clinical text dataset.
•	To perform data preprocessing and feature engineering.
•	To implement Machine Learning and Transformer-based classification models.
•	To extract and interpret important medical entities from clinical text.
•	To evaluate model performance using suitable evaluation metrics.
•	To compare traditional Machine Learning models with Transformer models.
•	To develop an interactive web application using Streamlit.
# Key Features
•	Clinical Text Classification using Machine Learning and Deep Learning.
•	Text preprocessing and normalization.
•	Missing value and duplicate record detection.
•	Feature extraction using TF-IDF.
•	Clinical text understanding using Bio_ClinicalBERT.
•	Medical Named Entity Recognition and interpretation.
•	Model performance evaluation and comparison.
•	Interactive Streamlit dashboard.
•	Visualization of classification results.
# Technologies Used
•	Programming Language: Python
•	Frontend: Streamlit
•	Machine Learning: Scikit-learn
•	Deep Learning: PyTorch
•	NLP Libraries: NLTK and Transformers
•	Transformer Model: Bio_ClinicalBERT
•	Data Processing: Pandas and NumPy
•	Data Visualization: Matplotlib and Seaborn
•	Development Environment: VS Code and Jupyter Notebook
# Algorithms and Models
1.	Logistic Regression
2.	Bio_ClinicalBERT
3.	TF-IDF Feature Extraction
4.	Transformer-based Text Embeddings
5.	Named Entity Recognition
6.	Text Tokenization
Dataset Description
The project uses a publicly available, de-identified clinical text dataset for model training, validation, and testing.
The dataset contains the following records:
•	Training Dataset: 348,600 records
•	Validation Dataset: 74,700 records
•	Testing Dataset: 74,700 records
•	Total Records: 498,000
Dataset analysis includes data structure examination, class distribution analysis, missing value detection, duplicate identification, and text preprocessing.
Dataset access and redistribution must follow the original dataset's licensing and usage conditions.
Project Workflow
1.	Dataset Collection: Download and load the clinical text dataset.
2.	Exploratory Data Analysis: Analyze dataset structure, labels, class distribution, missing values, and duplicates.
3.	Data Preprocessing: Clean and normalize clinical text.
4.	Feature Engineering: Apply TF-IDF and transformer-based tokenization and embeddings.
5.	Model Development: Train Logistic Regression and Bio_ClinicalBERT models.
6.	Medical Entity Extraction: Identify important medical entities from clinical text.
7.	Model Evaluation: Evaluate models using accuracy, precision, recall, F1-score, and ROC-AUC.
8.	Model Comparison: Compare the performance of traditional Machine Learning and Transformer models.
9.	Application Development: Integrate the models into an interactive Streamlit application.
# Model Performance
The following experimental results were obtained during the project.
Bio_ClinicalBERT:
•	Accuracy: 61.30%
•	Macro F1-Score: 21.51%
•	Weighted F1-Score: 57.81%
•	ROC-AUC: 92.07%
Logistic Regression:
•	Accuracy: 76.27%
These results represent the current experimental model performance.
Installation and Setup
Step 1: Clone the Repository
git clone https://github.com/your-username/Clinical-Text-Classification.git
Step 2: Navigate to the Project Directory
cd Clinical-Text-Classification
Step 3: Create a Virtual Environment
python -m venv venv
Step 4: Activate the Virtual Environment
For Windows:
venv\Scripts\activate
For Linux or macOS:
source venv/bin/activate
Step 5: Install Required Libraries
pip install -r requirements.txt
Step 6: Run the Application
streamlit run app.py
After execution, open the local URL displayed in the terminal to access the application.


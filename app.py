import os
import json
import re

import torch
import streamlit as st
import pdfplumber
from docx import Document
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "models/symptom_disease_bert"
KNOWLEDGE_FILE = "data/symptom_disease/disease_knowledge.json"
LABEL_MAPPING_FILE = "models/symptom_disease_bert/label_mapping.json"

MAX_LENGTH = 128


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Clinical NLP Disease Prediction System",
    page_icon="🏥",
    layout="wide"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.main {
    padding-top: 1rem;
}

.title {
    font-size: 38px;
    font-weight: bold;
    text-align: center;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    color: #888;
    font-size: 17px;
    margin-bottom: 25px;
}

.section-title {
    font-size: 25px;
    font-weight: bold;
    margin-top: 25px;
    margin-bottom: 15px;
}

.hospital-card {
    padding: 20px;
    border: 1px solid #444;
    border-radius: 12px;
    margin-bottom: 15px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):

        st.error(
            f"Model not found: {MODEL_PATH}"
        )

        st.stop()

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_PATH
    )

    model.eval()

    return tokenizer, model


# ============================================================
# LOAD KNOWLEDGE BASE
# ============================================================

@st.cache_data
def load_knowledge():

    if not os.path.exists(KNOWLEDGE_FILE):

        st.error(
            f"Disease knowledge file not found: "
            f"{KNOWLEDGE_FILE}"
        )

        st.stop()

    with open(
        KNOWLEDGE_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


# ============================================================
# LOAD LABEL MAPPING
# ============================================================

@st.cache_data
def load_label_mapping():

    if not os.path.exists(LABEL_MAPPING_FILE):

        st.error(
            f"Label mapping file not found: "
            f"{LABEL_MAPPING_FILE}"
        )

        st.stop()

    with open(
        LABEL_MAPPING_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


tokenizer, model = load_model()

knowledge = load_knowledge()

label_mapping = load_label_mapping()


# ============================================================
# GET DISEASE FROM LABEL
# ============================================================

def get_disease_from_label(label_id):

    if str(label_id) in label_mapping:

        return label_mapping[
            str(label_id)
        ]

    if label_id in label_mapping:

        return label_mapping[
            label_id
        ]

    if "id2label" in label_mapping:

        id2label = label_mapping[
            "id2label"
        ]

        if str(label_id) in id2label:

            return id2label[
                str(label_id)
            ]

    return model.config.id2label.get(
        label_id,
        f"Class {label_id}"
    )


# ============================================================
# GET DISEASE INFORMATION
# ============================================================

def get_disease_info(disease):

    if disease in knowledge:

        return knowledge[disease]

    for key, value in knowledge.items():

        if key.lower() == disease.lower():

            return value

    return {}


# ============================================================
# PDF TEXT EXTRACTION
# ============================================================

def extract_pdf_text(uploaded_file):

    text = ""

    try:

        with pdfplumber.open(
            uploaded_file
        ) as pdf:

            for page in pdf.pages:

                page_text = page.extract_text()

                if page_text:

                    text += (
                        page_text +
                        "\n"
                    )

    except Exception as error:

        st.error(
            f"Error reading PDF: {error}"
        )

    return text.strip()


# ============================================================
# DOCX TEXT EXTRACTION
# ============================================================

def extract_docx_text(uploaded_file):

    text = ""

    try:

        document = Document(
            uploaded_file
        )

        for paragraph in document.paragraphs:

            if paragraph.text.strip():

                text += (
                    paragraph.text +
                    "\n"
                )

    except Exception as error:

        st.error(
            f"Error reading DOCX: {error}"
        )

    return text.strip()


# ============================================================
# TEXT CLEANING
# ============================================================

def clean_text(text):

    text = text.replace(
        "\n",
        " "
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ============================================================
# DISEASE PREDICTION
# ============================================================

def predict_disease(text):

    inputs = tokenizer(

        text,

        return_tensors="pt",

        truncation=True,

        padding=True,

        max_length=MAX_LENGTH
    )

    with torch.no_grad():

        outputs = model(
            **inputs
        )

        probabilities = torch.softmax(
            outputs.logits,
            dim=-1
        )[0]

    top_values, top_indices = torch.topk(

        probabilities,

        k=min(
            5,
            len(probabilities)
        )
    )

    predictions = []

    for probability, index in zip(
        top_values,
        top_indices
    ):

        disease = get_disease_from_label(
            index.item()
        )

        predictions.append({

            "disease":
                disease,

            "confidence":
                float(
                    probability.item()
                )
        })

    return predictions


# ============================================================
# MEDICAL INFORMATION
# ============================================================

DEFAULT_MEDICAL_INFO = {

    "Pneumonia": {

        "treatment": [
            "Medical evaluation is recommended to determine the cause and severity.",
            "Rest and adequate fluid intake may be recommended.",
            "Treatment depends on whether the pneumonia is bacterial or viral.",
            "Severe cases may require hospital treatment and oxygen support."
        ],

        "medicines": [
            "Antibiotics may be used when bacterial pneumonia is diagnosed.",
            "Fever or pain medicines may be recommended by a healthcare professional.",
            "Do not start antibiotics without medical advice."
        ],

        "suggestions": [
            "Rest adequately.",
            "Stay hydrated if medically appropriate.",
            "Monitor fever and breathing difficulty.",
            "Seek medical evaluation if symptoms worsen."
        ]
    },


    "Essential Hypertension": {

        "treatment": [
            "Blood pressure should be monitored regularly.",
            "Lifestyle modification is an important part of management.",
            "A doctor may prescribe antihypertensive medication when appropriate."
        ],

        "medicines": [
            "ACE inhibitors",
            "ARBs",
            "Calcium-channel blockers",
            "Thiazide-type diuretics"
        ],

        "suggestions": [
            "Reduce excess dietary sodium.",
            "Maintain a healthy activity level.",
            "Avoid smoking.",
            "Attend regular blood-pressure checkups."
        ]
    },


    "Type 2 Diabetes Mellitus": {

        "treatment": [
            "Blood glucose monitoring and lifestyle management are important.",
            "A healthcare professional may recommend diabetes medication.",
            "Regular follow-up can help monitor blood glucose and complications."
        ],

        "medicines": [
            "Metformin is commonly used when appropriate.",
            "Other glucose-lowering medicines may be prescribed depending on the patient."
        ],

        "suggestions": [
            "Follow a balanced eating plan.",
            "Maintain appropriate physical activity.",
            "Monitor blood glucose as advised.",
            "Attend regular medical follow-ups."
        ]
    },


    "Hypothyroidism": {

        "treatment": [
            "Thyroid hormone replacement is commonly used.",
            "Thyroid function tests are generally monitored during treatment."
        ],

        "medicines": [
            "Levothyroxine is commonly used for thyroid hormone replacement."
        ],

        "suggestions": [
            "Take prescribed medication exactly as instructed.",
            "Attend recommended thyroid blood tests.",
            "Do not change medication dose without medical advice."
        ]
    },


    "Anemia": {

        "treatment": [
            "Treatment depends on the underlying cause.",
            "Iron deficiency may require iron replacement under medical supervision.",
            "Additional testing may be needed to identify the cause."
        ],

        "medicines": [
            "Iron supplements may be used for confirmed iron-deficiency anemia.",
            "Other supplements or treatments depend on the underlying cause."
        ],

        "suggestions": [
            "Follow medical advice regarding dietary changes.",
            "Attend recommended blood tests.",
            "Seek medical evaluation for persistent fatigue or weakness."
        ]
    },


    "GERD": {

        "treatment": [
            "Lifestyle modification is commonly recommended.",
            "Acid-reducing medication may be used when appropriate.",
            "Persistent symptoms should be evaluated by a healthcare professional."
        ],

        "medicines": [
            "Antacids",
            "H2-receptor blockers",
            "Proton-pump inhibitors"
        ],

        "suggestions": [
            "Avoid foods that consistently trigger symptoms.",
            "Avoid lying down immediately after eating.",
            "Maintain a healthy weight where appropriate.",
            "Seek medical advice for persistent symptoms."
        ]
    },


    "Urinary Tract Infection": {

        "treatment": [
            "Medical assessment may be needed to confirm the infection.",
            "Bacterial infections may require prescription antibiotics.",
            "Adequate fluid intake may be recommended when medically appropriate."
        ],

        "medicines": [
            "Prescription antibiotics may be used for bacterial UTI.",
            "Pain-relief medication may sometimes be recommended."
        ],

        "suggestions": [
            "Drink adequate fluids if appropriate.",
            "Do not use leftover antibiotics.",
            "Seek medical advice if fever, back pain, or worsening symptoms occur."
        ]
    },


    "Asthma": {

        "treatment": [
            "Asthma management commonly involves inhaled medicines.",
            "An individual asthma action plan may be recommended.",
            "Triggers should be identified and avoided where possible."
        ],

        "medicines": [
            "Short-acting bronchodilators",
            "Inhaled corticosteroids",
            "Other controller medicines depending on severity"
        ],

        "suggestions": [
            "Follow the prescribed asthma action plan.",
            "Avoid known triggers.",
            "Use inhalers exactly as instructed.",
            "Seek urgent help for severe breathing difficulty."
        ]
    },


    "Bronchitis": {

        "treatment": [
            "Treatment depends on the cause.",
            "Acute bronchitis is often viral and may improve with supportive care.",
            "Persistent or severe symptoms should be medically evaluated."
        ],

        "medicines": [
            "Symptom-relief medicines may be recommended.",
            "Antibiotics are not routinely appropriate for viral bronchitis."
        ],

        "suggestions": [
            "Rest adequately.",
            "Drink fluids if appropriate.",
            "Avoid smoking and respiratory irritants.",
            "Seek medical advice if breathing difficulty develops."
        ]
    },


    "Atrial Fibrillation": {

        "treatment": [
            "Medical evaluation is important because atrial fibrillation can increase stroke risk.",
            "Treatment may involve rate control, rhythm control, and stroke prevention."
        ],

        "medicines": [
            "Rate-control medicines",
            "Rhythm-control medicines",
            "Anticoagulants may be prescribed when appropriate"
        ],

        "suggestions": [
            "Attend regular cardiac follow-ups.",
            "Take prescribed medicines consistently.",
            "Seek urgent care for severe chest pain, fainting, or severe breathing difficulty."
        ]
    },


    "Congestive Heart Failure": {

        "treatment": [
            "Heart-failure management requires medical supervision.",
            "Treatment may include medicines, lifestyle measures, and monitoring of fluid status."
        ],

        "medicines": [
            "ACE inhibitors or ARBs",
            "Beta blockers",
            "Diuretics",
            "Other heart-failure medicines depending on the patient"
        ],

        "suggestions": [
            "Monitor symptoms as instructed by your healthcare provider.",
            "Take prescribed medication consistently.",
            "Seek urgent medical attention for severe breathing difficulty."
        ]
    },


    "Chronic Kidney Disease": {

        "treatment": [
            "Treatment focuses on slowing disease progression and managing the underlying cause.",
            "Blood pressure and diabetes management may be important.",
            "Regular kidney-function monitoring is generally required."
        ],

        "medicines": [
            "Medication depends on the underlying condition and kidney function.",
            "Blood-pressure medicines may be prescribed when appropriate."
        ],

        "suggestions": [
            "Attend regular kidney-function tests.",
            "Follow dietary advice from a qualified healthcare professional.",
            "Avoid medicines or supplements without checking their safety."
        ]
    },


    "Hyperlipidemia": {

        "treatment": [
            "Lifestyle modification is an important component of management.",
            "Lipid-lowering medication may be recommended depending on cardiovascular risk."
        ],

        "medicines": [
            "Statins",
            "Other lipid-lowering medicines when clinically appropriate"
        ],

        "suggestions": [
            "Follow a heart-healthy eating pattern.",
            "Maintain regular physical activity where appropriate.",
            "Monitor cholesterol levels as recommended."
        ]
    },


    "Gout": {

        "treatment": [
            "Treatment may include management of acute attacks and long-term uric-acid control.",
            "A healthcare professional can determine the appropriate treatment."
        ],

        "medicines": [
            "Anti-inflammatory medicines may be used for acute attacks.",
            "Urate-lowering medicines may be used for long-term management."
        ],

        "suggestions": [
            "Follow dietary advice from your healthcare provider.",
            "Maintain adequate hydration when appropriate.",
            "Attend follow-up appointments."
        ]
    },


    "Osteoarthritis": {

        "treatment": [
            "Management may include physical activity, physiotherapy, weight management, and pain control.",
            "Treatment depends on the affected joint and severity."
        ],

        "medicines": [
            "Pain-relief medicines may be recommended.",
            "Topical or oral anti-inflammatory medicines may be considered by a healthcare professional."
        ],

        "suggestions": [
            "Maintain appropriate physical activity.",
            "Consider physiotherapy when recommended.",
            "Avoid activities that significantly worsen joint pain."
        ]
    },


    "Migraine": {

        "treatment": [
            "Treatment may involve avoiding triggers and managing acute attacks.",
            "People with frequent migraines may require preventive treatment."
        ],

        "medicines": [
            "Pain-relief medicines",
            "Triptans",
            "Preventive migraine medicines when appropriate"
        ],

        "suggestions": [
            "Maintain regular sleep.",
            "Stay adequately hydrated.",
            "Identify individual migraine triggers.",
            "Seek medical evaluation for a new or unusually severe headache."
        ]
    },


    "Epilepsy": {

        "treatment": [
            "Epilepsy requires medical evaluation and ongoing management.",
            "Anti-seizure medication may be prescribed.",
            "Treatment depends on seizure type and individual circumstances."
        ],

        "medicines": [
            "Anti-seizure medicines selected according to seizure type"
        ],

        "suggestions": [
            "Take prescribed medication consistently.",
            "Attend neurological follow-ups.",
            "Seek emergency care for prolonged or repeated seizures."
        ]
    },


    "Depressive Disorder": {

        "treatment": [
            "Treatment may include psychotherapy, medication, or a combination.",
            "A qualified mental-health professional should assess symptoms."
        ],

        "medicines": [
            "Antidepressant medicines may be prescribed when appropriate."
        ],

        "suggestions": [
            "Speak with a qualified healthcare professional.",
            "Maintain regular sleep and daily routines where possible.",
            "Seek immediate help if there are thoughts of self-harm or suicide."
        ]
    },


    "Anxiety Disorder": {

        "treatment": [
            "Treatment may include psychotherapy and, when appropriate, medication.",
            "A qualified healthcare professional can assess severity and cause."
        ],

        "medicines": [
            "Antidepressant medicines may be used for some anxiety disorders.",
            "Other medicines may be considered by a healthcare professional."
        ],

        "suggestions": [
            "Consider professional mental-health support.",
            "Practice relaxation or breathing techniques.",
            "Maintain regular sleep and physical activity where appropriate."
        ]
    },


    "Sepsis": {

        "treatment": [
            "Sepsis is a medical emergency requiring immediate professional treatment.",
            "Hospital treatment may include antibiotics, intravenous fluids, oxygen, and other supportive measures."
        ],

        "medicines": [
            "Intravenous antibiotics may be administered in hospital.",
            "Other medicines depend on the patient's condition."
        ],

        "suggestions": [
            "Seek emergency medical care immediately if sepsis is suspected.",
            "Do not attempt to manage suspected sepsis at home."
        ]
    },


    "Viral Infection": {

        "treatment": [
            "Treatment depends on the specific virus and severity.",
            "Many uncomplicated viral infections are managed with supportive care.",
            "Some viral infections have specific antiviral treatments."
        ],

        "medicines": [
            "Symptom-relief medicines may be used when appropriate.",
            "Antiviral medicines are used for selected infections when prescribed."
        ],

        "suggestions": [
            "Rest adequately.",
            "Maintain adequate fluid intake if appropriate.",
            "Monitor symptoms.",
            "Seek medical advice if symptoms become severe or persistent."
        ]
    }
}


# ============================================================
# GET MEDICAL INFORMATION
# ============================================================

def get_medical_information(disease):

    info = get_disease_info(
        disease
    )

    default_info = DEFAULT_MEDICAL_INFO.get(
        disease,
        {}
    )

    treatment = (
        info.get("treatment")
        or default_info.get("treatment")
        or [
            "Treatment should be determined by a qualified healthcare professional."
        ]
    )

    medicines = (
        info.get("medicines")
        or default_info.get("medicines")
        or [
            "Medication should be determined by a qualified healthcare professional."
        ]
    )

    suggestions = (
        info.get("suggestions")
        or default_info.get("suggestions")
        or [
            "Consult a qualified healthcare professional."
        ]
    )

    return (
        treatment,
        medicines,
        suggestions
    )


# ============================================================
# EMERGENCY SYMPTOM CHECK
# ============================================================

def emergency_check(text):

    emergency_keywords = [

        "severe chest pain",
        "crushing chest pain",
        "difficulty breathing",
        "severe difficulty breathing",
        "cannot breathe",
        "unconscious",
        "loss of consciousness",
        "severe bleeding",
        "coughing blood",
        "vomiting blood",
        "facial drooping",
        "slurred speech",
        "sudden weakness",
        "severe confusion"
    ]

    text_lower = text.lower()

    detected = []

    for keyword in emergency_keywords:

        if keyword in text_lower:

            detected.append(
                keyword
            )

    return detected


# ============================================================
# HOSPITAL DATABASE
# ============================================================

HOSPITALS = {

    "Mumbai": [

        {
            "name":
                "Kokilaben Dhirubhai Ambani Hospital",

            "address":
                "Rao Saheb Achutrao Patwardhan Marg, "
                "Four Bungalows, Andheri West, Mumbai, Maharashtra",

            "contact":
                "022-42696969"
        },

        {
            "name":
                "Lilavati Hospital and Research Centre",

            "address":
                "A-791, Bandra Reclamation, "
                "Bandra West, Mumbai, Maharashtra",

            "contact":
                "022-26751000"
        },

        {
            "name":
                "Nanavati Max Super Speciality Hospital",

            "address":
                "S.V. Road, Vile Parle West, "
                "Mumbai, Maharashtra",

            "contact":
                "022-26267500"
        }
    ],


    "Pune": [

        {
            "name":
                "Ruby Hall Clinic",

            "address":
                "40, Sassoon Road, Pune, Maharashtra",

            "contact":
                "020-66455100"
        },

        {
            "name":
                "Deenanath Mangeshkar Hospital",

            "address":
                "Erandwane, Pune, Maharashtra",

            "contact":
                "020-40151000"
        },

        {
            "name":
                "Jehangir Hospital",

            "address":
                "32, Sassoon Road, Pune, Maharashtra",

            "contact":
                "020-66819999"
        }
    ],


    "Delhi": [

        {
            "name":
                "AIIMS New Delhi",

            "address":
                "Sri Aurobindo Marg, Ansari Nagar, New Delhi",

            "contact":
                "011-26588500"
        },

        {
            "name":
                "Max Super Speciality Hospital, Saket",

            "address":
                "1, 2, Press Enclave Road, Saket, New Delhi",

            "contact":
                "011-26515050"
        },

        {
            "name":
                "Indraprastha Apollo Hospitals",

            "address":
                "Sarita Vihar, Delhi Mathura Road, New Delhi",

            "contact":
                "011-26925858"
        }
    ],


    "Bengaluru": [

        {
            "name":
                "Manipal Hospital Old Airport Road",

            "address":
                "98, HAL Airport Road, Bengaluru, Karnataka",

            "contact":
                "080-25023344"
        },

        {
            "name":
                "Apollo Hospitals Bengaluru",

            "address":
                "154/11, Bannerghatta Road, Bengaluru, Karnataka",

            "contact":
                "080-26304050"
        },

        {
            "name":
                "Narayana Health City",

            "address":
                "258/A, Bommasandra Industrial Area, "
                "Bengaluru, Karnataka",

            "contact":
                "080-71222222"
        }
    ],


    "Hyderabad": [

        {
            "name":
                "Apollo Hospitals Jubilee Hills",

            "address":
                "Road No. 72, Film Nagar, "
                "Jubilee Hills, Hyderabad, Telangana",

            "contact":
                "040-23607777"
        },

        {
            "name":
                "Yashoda Hospitals Secunderabad",

            "address":
                "Alexander Road, Secunderabad, Telangana",

            "contact":
                "040-45674567"
        },

        {
            "name":
                "KIMS Hospitals",

            "address":
                "1-8-31/1, Minister Road, "
                "Secunderabad, Telangana",

            "contact":
                "040-44885000"
        }
    ]
}


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="title">'
    '🏥 Clinical Text Classification System'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Transformer-Based Disease Prediction and Clinical Information System'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# SESSION STATE INITIALISATION
# ============================================================
# NOTE: Streamlit reruns the whole script on every widget
# interaction (e.g. selecting a city). Storing the prediction
# results in session_state means they survive that rerun, so
# the hospital finder can keep the results visible instead of
# them disappearing the moment a city is picked.

if "has_results" not in st.session_state:
    st.session_state.has_results = False

if "predictions" not in st.session_state:
    st.session_state.predictions = None

if "combined_text" not in st.session_state:
    st.session_state.combined_text = ""


# ============================================================
# SYMPTOM INPUT
# ============================================================

st.markdown(
    '<div class="section-title">'
    '📝 Enter Patient Symptoms'
    '</div>',
    unsafe_allow_html=True
)

symptoms = st.text_area(

    "Describe the symptoms",

    placeholder=(
        "Example: fever, cough, weakness, "
        "shortness of breath"
    ),

    height=130
)


# ============================================================
# MEDICAL REPORT UPLOAD
# ============================================================

st.markdown(
    '<div class="section-title">'
    '📄 Upload Medical Report'
    '</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(

    "Upload a PDF or DOCX medical report",

    type=[
        "pdf",
        "docx"
    ]
)


report_text = ""


if uploaded_file:

    extension = (
        uploaded_file.name
        .split(".")[-1]
        .lower()
    )

    if extension == "pdf":

        report_text = extract_pdf_text(
            uploaded_file
        )

    elif extension == "docx":

        report_text = extract_docx_text(
            uploaded_file
        )

    if report_text:

        st.success(
            f"Report loaded: {uploaded_file.name}"
        )

        with st.expander(
            "View extracted report text"
        ):

            st.write(
                report_text[:5000]
            )


# ============================================================
# PREDICT BUTTON
# ============================================================

st.divider()

predict_button = st.button(

    "🔍 Predict Disease",

    type="primary",

    use_container_width=True
)


# ============================================================
# RUN PREDICTION AND STORE IN SESSION STATE
# ============================================================

if predict_button:

    combined_text = ""

    if symptoms.strip():

        combined_text += (
            symptoms.strip()
        )

    if report_text.strip():

        if combined_text:

            combined_text += " "

        combined_text += (
            report_text.strip()
        )

    combined_text = clean_text(
        combined_text
    )


    if not combined_text:

        st.warning(
            "Please enter symptoms or upload a medical report."
        )

        st.stop()


    with st.spinner(
        "Analyzing clinical text with Bio_ClinicalBERT..."
    ):

        predictions = predict_disease(
            combined_text
        )


    if not predictions:

        st.error(
            "No prediction could be generated."
        )

        st.stop()


    # Store results so they persist across reruns
    # (e.g. when the user later selects a city).
    st.session_state.has_results = True
    st.session_state.predictions = predictions
    st.session_state.combined_text = combined_text


# ============================================================
# DISPLAY RESULTS (persists across reruns via session_state)
# ============================================================

if st.session_state.has_results:

    combined_text = st.session_state.combined_text
    predictions = st.session_state.predictions


    # ========================================================
    # EMERGENCY CHECK
    # ========================================================

    emergency_keywords = emergency_check(
        combined_text
    )

    if emergency_keywords:

        st.error(
            "🚨 Possible emergency symptoms detected. "
            "Please seek immediate medical attention."
        )

        st.write(
            "Detected warning terms:",
            ", ".join(
                emergency_keywords
            )
        )


    best_prediction = predictions[0]

    disease = best_prediction[
        "disease"
    ]

    confidence = (
        best_prediction[
            "confidence"
        ] * 100
    )


    disease_info = get_disease_info(
        disease
    )


    category = disease_info.get(
        "category",
        "Not available"
    )


    icd9 = disease_info.get(
        "icd9",
        "Not available"
    )


    # ========================================================
    # DISEASE RESULT
    # ========================================================

    st.markdown(
        '<div class="section-title">'
        '🧠 Disease Prediction'
        '</div>',
        unsafe_allow_html=True
    )


    col1, col2, col3, col4 = st.columns(4)


    with col1:

        st.metric(
            "Predicted Disease",
            disease
        )


    with col2:

        st.metric(
            "Disease Category",
            category
        )


    with col3:

        st.metric(
            "ICD-9 Code",
            icd9
        )


    with col4:

        st.metric(
            "Confidence",
            f"{confidence:.2f}%"
        )


    # ========================================================
    # CONFIDENCE
    # ========================================================

    st.subheader(
        "📊 Prediction Confidence"
    )


    st.progress(
        min(
            max(
                confidence / 100,
                0
            ),
            1
        )
    )


    # ========================================================
    # TOP 5 PREDICTIONS
    # ========================================================

    st.markdown(
        '<div class="section-title">'
        '📋 Top 5 Predictions'
        '</div>',
        unsafe_allow_html=True
    )


    for number, prediction in enumerate(
        predictions,
        start=1
    ):

        pred_disease = prediction[
            "disease"
        ]


        pred_confidence = (
            prediction[
                "confidence"
            ] * 100
        )


        pred_info = get_disease_info(
            pred_disease
        )


        pred_category = pred_info.get(
            "category",
            "Not available"
        )


        pred_icd9 = pred_info.get(
            "icd9",
            "Not available"
        )


        st.write(
            f"**{number}. {pred_disease}**"
        )


        st.progress(
            min(
                max(
                    pred_confidence / 100,
                    0
                ),
                1
            )
        )


        st.caption(
            f"Category: {pred_category} | "
            f"ICD-9: {pred_icd9} | "
            f"Confidence: {pred_confidence:.2f}%"
        )


    # ========================================================
    # TREATMENT
    # ========================================================

    treatment, medicines, suggestions = (
        get_medical_information(
            disease
        )
    )


    st.markdown(
        '<div class="section-title">'
        '🩺 General Treatment Information'
        '</div>',
        unsafe_allow_html=True
    )


    for item in treatment:

        st.write(
            f"• {item}"
        )


    # ========================================================
    # MEDICINE
    # ========================================================

    st.markdown(
        '<div class="section-title">'
        '💊 Medicine Information'
        '</div>',
        unsafe_allow_html=True
    )


    for item in medicines:

        st.write(
            f"• {item}"
        )


    st.warning(
        "Medicine information is provided for educational purposes only. "
        "Do not start, stop, or change medication without advice from "
        "a qualified healthcare professional."
    )


    # ========================================================
    # SUGGESTIONS
    # ========================================================

    st.markdown(
        '<div class="section-title">'
        '💡 Health Suggestions'
        '</div>',
        unsafe_allow_html=True
    )


    for item in suggestions:

        st.write(
            f"• {item}"
        )


    # ========================================================
    # EMERGENCY CARE
    # ========================================================

    st.markdown(
        '<div class="section-title">'
        '🚨 When to Seek Urgent Care'
        '</div>',
        unsafe_allow_html=True
    )


    urgent_conditions = [

        "Severe difficulty breathing",

        "Severe or crushing chest pain",

        "Loss of consciousness",

        "Severe confusion",

        "Signs of stroke",

        "Severe bleeding",

        "Prolonged or repeated seizures",

        "Rapid worsening of symptoms"
    ]


    for condition in urgent_conditions:

        st.write(
            f"• {condition}"
        )


    # ========================================================
    # HOSPITAL FINDER
    # ========================================================

    st.markdown(
        '<div class="section-title">'
        '🏥 Hospital Finder'
        '</div>',
        unsafe_allow_html=True
    )


    st.write(
        "Select your city to view the top 3 hospitals "
        "with their name, address, and contact number."
    )


    # ========================================================
    # FIVE CITY DROPDOWN
    # NO CITY SELECTED BY DEFAULT
    # A stable widget key keeps the selection across reruns.
    # ========================================================

    selected_city = st.selectbox(

        "🏙️ Select City",

        [
            "Select a city",
            "Mumbai",
            "Pune",
            "Delhi",
            "Bengaluru",
            "Hyderabad"
        ],

        index=0,

        key="selected_city"
    )


    # ========================================================
    # SHOW TOP 3 HOSPITALS ONLY AFTER CITY SELECTION
    # ========================================================

    if selected_city != "Select a city":

        st.success(
            f"Showing top 3 hospitals in {selected_city}"
        )


        hospitals = HOSPITALS[
            selected_city
        ][:3]


        # ====================================================
        # EXACTLY THREE HOSPITALS: NAME, ADDRESS, CONTACT
        # ====================================================

        for number, hospital in enumerate(
            hospitals,
            start=1
        ):

            st.markdown(
                '<div class="hospital-card">',
                unsafe_allow_html=True
            )


            st.subheader(
                f"🏥 {number}. {hospital['name']}"
            )


            col_a, col_b = st.columns(2)


            with col_a:

                st.write(
                    f"📍 **Address:** "
                    f"{hospital['address']}"
                )


            with col_b:

                st.write(
                    f"📞 **Contact:** "
                    f"{hospital['contact']}"
                )


            st.markdown(
                "</div>",
                unsafe_allow_html=True
            )



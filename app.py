import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

st.set_page_config(page_title="EstateIQ | House Price Predictor", page_icon="⌂", layout="wide")

st.markdown("""
<style>
.stApp { background: #0b0e10; color: #eef1f3; }
.block-container { max-width: 1180px; padding-top: 2rem; padding-bottom: 3rem; }
h1,h2,h3,p,label { color: #eef1f3; }
.hero { padding: 28px 30px; border: 1px solid #292f33; border-radius: 18px;
        background: linear-gradient(120deg,#151b1e,#101416); margin-bottom: 22px; }
.eyebrow { color:#9ca8ad; text-transform:uppercase; letter-spacing:2px; font-size:11px; }
.hero-title { font-size:34px; font-weight:750; margin:8px 0 6px; color:#f5f7f8; }
.hero-copy { color:#9da9ae; font-size:14px; }
.section-card { background:#121719; border:1px solid #30383c; border-radius:14px;
                padding:20px 22px 14px; margin: 0 0 16px 0; }
.section-title { font-size:17px; font-weight:700; margin-bottom:3px; color:#f2f5f6; }
.section-sub { color:#8f9ba0; font-size:11px; margin-bottom:15px; }
.section-rule { border:0; border-top:1px solid #2b3337; margin:12px 0 17px; }
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {
    background:#1a2023 !important; border:1px solid #343d42 !important; border-radius:8px !important;
}
.stNumberInput input, .stTextInput input { color:#f2f5f6 !important; }
.stButton > button { background:#b7e3a0; color:#101710; border:0; border-radius:9px;
                     font-weight:750; min-height:48px; width:100%; }
.stButton > button:hover { background:#c9efb4; color:#101710; }
.metric-card { background:#151c1f; border:1px solid #30393d; border-radius:12px;
               padding:17px 18px; }
.result-card { background:linear-gradient(135deg,#17231d,#121a17);
               border:1px solid #48624f; border-radius:15px; padding:24px; }
div[data-testid="stFileUploader"] { background:#121719; border:1px dashed #3a454a; padding:12px; border-radius:12px; }
small { color:#91a0a5; }
</style>
""", unsafe_allow_html=True)

NUMERIC = ["Area_Sqft", "Age_Years", "Distance_To_City_Center_Km"]
REQUIRED = NUMERIC + ["Furnishing_Status", "Location", "Property_Type", "Price"]
ID_COLS = ["House_ID", "Property_Code"]
FURNISHING = {
    "unfurnished": "Unfurnished", "un furnished": "Unfurnished",
    "semi furnished": "Semi-Furnished", "furnished": "Furnished"
}

def normalize_furnishing(x):
    if pd.isna(x): return np.nan
    v = str(x).lower().replace("#"," ").replace("_"," ").replace("-"," ")
    v = " ".join(v.split())
    return FURNISHING.get(v, v.title())

def clean_dataset(raw):
    d = raw.copy().drop_duplicates().drop(columns=ID_COLS, errors="ignore")
    for col in NUMERIC:
        d[col] = pd.to_numeric(d[col], errors="coerce")
        d[col] = d[col].fillna(d[col].median())
    d["Price"] = pd.to_numeric(d["Price"], errors="coerce")
    d = d.dropna(subset=["Price"])
    d["Furnishing_Status"] = d["Furnishing_Status"].apply(normalize_furnishing)
    if d["Furnishing_Status"].notna().any():
        d["Furnishing_Status"] = d["Furnishing_Status"].fillna(d["Furnishing_Status"].mode().iloc[0])
    q1, q3 = d[NUMERIC].quantile(.25), d[NUMERIC].quantile(.75)
    iqr = q3-q1
    lower, upper = (q1-1.5*iqr).clip(lower=0), q3+1.5*iqr
    d[NUMERIC] = d[NUMERIC].clip(lower=lower, upper=upper, axis=1)
    d["Furnishing_Status"] = d["Furnishing_Status"].map(
        {"Unfurnished":0, "Semi-Furnished":1, "Furnished":2}
    )
    d = pd.get_dummies(d, columns=["Location","Property_Type"], dtype=int)
    return d

def fit_models(cleaned):
    d = cleaned.copy()
    d["Price_Category"] = pd.qcut(d["Price"], 3, labels=False, duplicates="drop")
    d = d.dropna(subset=["Price_Category"])
    X = d.drop(columns=["Price","Price_Category"], errors="ignore")
    X = X.select_dtypes(include=np.number).replace([np.inf,-np.inf],np.nan).fillna(0)
    y = d["Price_Category"].astype(int)
    counts = y.value_counts()
    stratify = y if len(counts) > 1 and counts.min() >= 2 else None
    Xtr, Xte, ytr, yte = train_test_split(X,y,test_size=.2,random_state=42,stratify=stratify)
    models = {
        "Random Forest": RandomForestClassifier(random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42)
    }
    trained = {}
    for name, model in models.items():
        model.fit(Xtr,ytr)
        pred = model.predict(Xte)
        trained[name] = {
            "model":model, "accuracy":accuracy_score(yte,pred), "pred":pred,
            "report":classification_report(yte,pred,output_dict=True,zero_division=0),
            "matrix":confusion_matrix(yte,pred)
        }
    return Xtr, Xte, ytr, yte, trained

def card_start(title, subtitle):
    st.markdown(f'<div class="section-card"><div class="section-title">{title}</div><div class="section-sub">{subtitle}</div><hr class="section-rule">', unsafe_allow_html=True)

def card_end():
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <div class="eyebrow">Machine Learning · Real Estate Intelligence</div>
  <div class="hero-title">Find the value behind every home.</div>
  <div class="hero-copy">Explore property data, understand the patterns, and predict a home's price category using machine learning.</div>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## ⌂ EstateIQ")
    st.caption("HOUSE PRICE ANALYTICS")
    page = st.radio("NAVIGATION", ["Predict a house", "Dataset overview", "Data preparation", "Model performance"])
    st.divider()
    st.markdown("**Project dataset**")
    uploaded = st.file_uploader("Upload original CSV", type=["csv"], label_visibility="collapsed")
    st.caption("Upload the uncleaned dataset to activate predictions and project analysis.")

if uploaded is None:
    st.info("Upload your original, uncleaned house-price CSV in the sidebar to activate the application.")
    st.markdown("#### Expected columns")
    st.code("Area_Sqft, Age_Years, Distance_To_City_Center_Km, Furnishing_Status, Location, Property_Type, Price")
    st.stop()

try:
    raw = pd.read_csv(uploaded)
except Exception as e:
    st.error(f"Unable to read the CSV: {e}")
    st.stop()

missing = [c for c in REQUIRED if c not in raw.columns]
if missing:
    st.error(f"Your CSV is missing required columns: {', '.join(missing)}")
    st.stop()

if st.session_state.get("dataset_name") != uploaded.name:
    st.session_state.dataset_name = uploaded.name
    st.session_state.raw = raw.copy()
    st.session_state.cleaned = clean_dataset(raw)
    st.session_state.model_bundle = None

raw = st.session_state.raw
cleaned = st.session_state.cleaned

if st.session_state.model_bundle is None:
    try:
        st.session_state.model_bundle = fit_models(cleaned)
    except Exception as e:
        st.error(f"Could not train the models on this dataset: {e}")
        st.stop()

Xtr, Xte, ytr, yte, models = st.session_state.model_bundle

if page == "Predict a house":
    st.markdown("### Property details")
    st.caption("Enter the property's information below. Required fields are marked with an asterisk.")
    locations = sorted(raw["Location"].dropna().astype(str).unique().tolist())
    property_types = sorted(raw["Property_Type"].dropna().astype(str).unique().tolist())
    furnishings = ["Unfurnished", "Semi-Furnished", "Furnished"]
    with st.form("prediction_form"):
        card_start("01  Basic information", "Essential property identification details")
        c1,c2 = st.columns(2)
        with c1:
            location = st.selectbox("Location *", locations)
        with c2:
            property_type = st.selectbox("Property type *", property_types)
        card_end()

        card_start("02  Property specifications", "Size, age, and distance information")
        c1,c2 = st.columns(2)
        with c1:
            area = st.number_input("Area * (sq. ft.)", min_value=1.0, value=1200.0, step=50.0)
            age = st.number_input("Property age * (years)", min_value=0.0, value=5.0, step=1.0)
        with c2:
            distance = st.number_input("Distance to city center * (km)", min_value=0.0, value=5.0, step=.5)
            furnishing = st.selectbox("Furnishing status *", furnishings)
        card_end()

        card_start("03  Prediction model", "Choose the machine learning algorithm")
        model_name = st.selectbox("Prediction model *", ["Gradient Boosting", "Random Forest"])
        st.caption("Each model uses a different learning approach. Their evaluation results are available in Model Performance.")
        card_end()

        submitted = st.form_submit_button("Predict house price category  →")
    if submitted:
        model = models[model_name]["model"]
        sample = pd.DataFrame([{
            "Area_Sqft":area, "Age_Years":age,
            "Distance_To_City_Center_Km":distance,
            "Furnishing_Status":{"Unfurnished":0,"Semi-Furnished":1,"Furnished":2}[furnishing]
        }])
        for col in Xtr.columns:
            if col.startswith("Location_"):
                sample[col] = int(col == f"Location_{location}")
            elif col.startswith("Property_Type_"):
                sample[col] = int(col == f"Property_Type_{property_type}")
            elif col not in sample.columns:
                sample[col] = 0
        sample = sample.reindex(columns=Xtr.columns, fill_value=0)
        predicted = int(model.predict(sample)[0])
        labels = {0:"Lower price range",1:"Mid-range price",2:"Higher price range"}
        st.markdown(f"""
        <div class="result-card">
          <div class="eyebrow">YOUR PREDICTION · {model_name.upper()}</div>
          <h2 style="margin:10px 0 4px;color:#d9f2ce">{labels.get(predicted, 'Price category ' + str(predicted))}</h2>
          <p style="color:#aab8ae;margin:0">This result represents the predicted price category, not an exact monetary valuation.</p>
        </div>
        """, unsafe_allow_html=True)

elif page == "Dataset overview":
    st.markdown("### Dataset overview")
    st.caption("Explore the original, uncleaned dataset before preprocessing.")
    a,b,c = st.columns(3)
    a.metric("Records",f"{len(raw):,}")
    b.metric("Features",len(raw.columns))
    c.metric("Missing cells",int(raw.isna().sum().sum()))
    card_start("Raw dataset preview","Original records, before any cleaning")
    st.dataframe(raw.head(30),use_container_width=True)
    card_end()
    card_start("Data quality report","Missing values and duplicate records")
    quality = pd.DataFrame({"Missing values":raw.isna().sum(),"Data type":raw.dtypes.astype(str)})
    st.dataframe(quality,use_container_width=True)
    st.metric("Duplicate rows",int(raw.duplicated().sum()))
    card_end()
    c1,c2 = st.columns(2)
    with c1:
        fig,ax=plt.subplots()
        raw.boxplot(column="Area_Sqft",ax=ax)
        ax.set_title("Area before cleaning")
        st.pyplot(fig); plt.close(fig)
    with c2:
        fig,ax=plt.subplots()
        ax.scatter(raw["Area_Sqft"],raw["Price"],alpha=.6)
        ax.set_xlabel("Area (sq. ft.)"); ax.set_ylabel("Price"); ax.set_title("Area vs Price before cleaning")
        st.pyplot(fig); plt.close(fig)

elif page == "Data preparation":
    st.markdown("### Data preparation")
    st.caption("Cleaning operations are applied to a separate copy; the original data remains unchanged.")
    steps = [
        ("01","Remove duplicate records"),
        ("02","Remove identifier columns"),
        ("03","Fill missing numerical values with the median"),
        ("04","Fill missing furnishing values with the mode"),
        ("05","Treat outliers using the IQR method"),
        ("06","Normalize furnishing labels and encode categories"),
        ("07","One-hot encode location and property type")
    ]
    for n,t in steps:
        st.markdown(f'<div class="metric-card" style="margin-bottom:9px"><span style="color:#b7e3a0;font-weight:700">{n}</span>　{t}</div>',unsafe_allow_html=True)
    a,b,c=st.columns(3)
    a.metric("Original rows",len(raw))
    b.metric("Duplicates removed",int(raw.duplicated().sum()))
    c.metric("Cleaned rows",len(cleaned))
    card_start("Cleaned dataset preview","Data after preprocessing")
    st.dataframe(cleaned.head(30),use_container_width=True)
    st.download_button("Download cleaned CSV",cleaned.to_csv(index=False).encode(), "cleaned_house_price_dataset.csv","text/csv")
    card_end()
    c1,c2=st.columns(2)
    with c1:
        fig,ax=plt.subplots()
        cleaned.boxplot(column="Area_Sqft",ax=ax); ax.set_title("Area after cleaning")
        st.pyplot(fig); plt.close(fig)
    with c2:
        fig,ax=plt.subplots()
        ax.scatter(cleaned["Area_Sqft"],cleaned["Price"],alpha=.6)
        ax.set_xlabel("Area (sq. ft.)"); ax.set_ylabel("Price"); ax.set_title("Area vs Price after cleaning")
        st.pyplot(fig); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,6))
    sns.heatmap(cleaned.corr(numeric_only=True),cmap="coolwarm",ax=ax)
    ax.set_title("Correlation heatmap after cleaning")
    st.pyplot(fig); plt.close(fig)

elif page == "Model performance":
    st.markdown("### Model performance")
    st.caption("Both classifiers use an 80/20 train-test split with random_state=42.")
    comparison=[]
    for name,r in models.items():
        w=r["report"].get("weighted avg",{})
        comparison.append({"Model":name,"Accuracy":r["accuracy"],"Precision":w.get("precision",0),"Recall":w.get("recall",0),"F1-score":w.get("f1-score",0)})
    df=pd.DataFrame(comparison)
    st.dataframe(df.style.format({c:"{:.2%}" for c in ["Accuracy","Precision","Recall","F1-score"]}),use_container_width=True)
    st.bar_chart(df.set_index("Model")[["Accuracy","F1-score"]])
    selected=st.selectbox("Inspect model",list(models.keys()))
    r=models[selected]
    c1,c2=st.columns(2)
    with c1:
        st.metric("Accuracy",f"{r['accuracy']:.2%}")
        st.markdown("**Classification report**")
        st.dataframe(pd.DataFrame(r["report"]).transpose().round(3),use_container_width=True)
    with c2:
        st.markdown("**Confusion matrix**")
        fig,ax=plt.subplots()
        ConfusionMatrixDisplay(confusion_matrix=r["matrix"]).plot(ax=ax,cmap="Greens",colorbar=False)
        st.pyplot(fig); plt.close(fig)
    best=df.sort_values("Accuracy",ascending=False).iloc[0]
    st.info(f"{best['Model']} has the highest accuracy on this test split ({best['Accuracy']:.2%}). Consider precision, recall, and F1-score as well as accuracy when discussing performance.")

st.divider()
st.caption("ESTATEIQ · Machine Learning Academic Project · House Price Category Prediction")

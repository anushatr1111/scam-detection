import pandas as pd
import numpy as np
import re
import string
import joblib
import pickle
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize

try:
    import cupy as cp
    import cudf
    from cuml.feature_extraction.text import TfidfVectorizer as cuTfidfVectorizer
    from cuml.linear_model import LogisticRegression as cuLogisticRegression
    from cuml.model_selection import train_test_split as cu_train_test_split
    GPU_AVAILABLE = True
    print("GPU libraries available - RAPIDS detected")
except ImportError:
    GPU_AVAILABLE = False
    print("GPU libraries not available - using CPU only")

nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt_tab', quiet=True)

class CSVSpamDetector:
    def __init__(self, use_gpu=False):
        self.use_gpu = use_gpu and GPU_AVAILABLE
        self.model = None
        self.vectorizer = None
        self.lemmatizer = WordNetLemmatizer()
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))
        self.label_encoder = LabelEncoder()
        if self.use_gpu:
            print("Configured for GPU-accelerated processing with RAPIDS")
            self.model_class = cuLogisticRegression
            self.vectorizer_class = cuTfidfVectorizer
            self.model_params = {'penalty': 'l2', 'max_iter': 1000, 'tol': 1e-3, 'C': 1.0}
        else:
            print("Configured for CPU processing")
            self.model_class = LogisticRegression
            self.vectorizer_class = TfidfVectorizer
            self.model_params = {'penalty': 'l2', 'solver': 'liblinear', 'max_iter': 1000, 'C': 1.0, 'random_state': 42, 'n_jobs': -1}

    def load_dataset(self, file_path="spam.csv"):
        try:
            try:
                df = pd.read_csv(file_path, encoding='utf-8')
            except UnicodeDecodeError:
                df = pd.read_csv(file_path, encoding='latin-1')
            expected_columns = {'v1', 'v2'}
            available_columns = set(df.columns.str.lower())
            if not expected_columns.issubset(available_columns):
                text_col = None
                label_col = None
                for col in df.columns:
                    if df[col].apply(lambda x: isinstance(x, str)).all():
                        sample = df[col].head(1).values[0]
                        if len(sample.split()) > 1:
                            text_col = col
                    unique_vals = df[col].nunique()
                    if unique_vals == 2 and set(df[col].unique()).issubset({'ham', 'spam', '0', '1'}):
                        label_col = col
                if text_col and label_col:
                    df = df[[label_col, text_col]]
                    df.columns = ['label', 'message']
                else:
                    raise ValueError("Could not identify label and message columns automatically")
            else:
                df = df[['v1', 'v2']]
                df.columns = ['label', 'message']
            df['label'] = df['label'].str.lower().replace({'ham': 'ham', 'spam': 'spam', '0': 'ham', '1': 'spam'})
            if df['label'].nunique() != 2:
                raise ValueError("Dataset must contain both 'ham' and 'spam' labels")
            print(f"Successfully loaded dataset with {len(df)} messages")
            print(f"Spam messages: {sum(df['label'] == 'spam')}")
            print(f"Ham messages: {sum(df['label'] == 'ham')}")
            return df
        except Exception as e:
            print(f"Error loading dataset: {e}")
            print("Creating sample data as fallback...")
            return self._create_sample_data()

    def _create_sample_data(self):
        sample_data = [("Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005.", "spam"), ("I'm gonna be home soon and i don't want to talk about this stuff anymore tonight.", "ham")]
        messages, labels = zip(*sample_data)
        return pd.DataFrame({'message': messages, 'label': labels})

    def enhanced_preprocess_text(self, text):
        if not isinstance(text, str):
            return ""
        text = text.lower()
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        text = re.sub(r'\S+@\S+', '', text)
        text = re.sub(r'[\+\(]?[1-9][0-9 .\-\(\)]{8,}[0-9]', '', text)
        text = re.sub(r'[^a-zA-Z\s\.\?\!]', '', text)
        text = ' '.join(text.split())
        words = word_tokenize(text)
        words = [self.lemmatizer.lemmatize(word) for word in words]
        words = [word for word in words if word not in self.stop_words and len(word) > 2]
        return ' '.join(words)

    def prepare_features(self, df):
        print("Preprocessing text data with enhanced cleaning...")
        df['processed_message'] = df['message'].apply(self.enhanced_preprocess_text)
        y = self.label_encoder.fit_transform(df['label'])
        self.vectorizer = self.vectorizer_class(max_features=10000, ngram_range=(1, 3), min_df=3, max_df=0.9, stop_words='english', lowercase=False)
        X = self.vectorizer.fit_transform(df['processed_message'])
        print(f"Feature matrix shape: {X.shape}")
        return X, y

    def hyperparameter_tuning(self, X_train, y_train):
        print("\nPerforming hyperparameter tuning...")
        param_grid = {'C': [0.1, 1.0, 10.0], 'penalty': ['l1', 'l2'], 'max_iter': [500, 1000, 1500]}
        model = self.model_class()
        if self.use_gpu:
            print("Using GPU-optimized parameter search")
            best_score = 0
            best_params = {}
            for C in param_grid['C']:
                for penalty in param_grid['penalty']:
                    for max_iter in param_grid['max_iter']:
                        model.set_params(C=C, penalty=penalty, max_iter=max_iter)
                        model.fit(X_train, y_train)
                        score = model.score(X_train, y_train)
                        if score > best_score:
                            best_score = score
                            best_params = {'C': C, 'penalty': penalty, 'max_iter': max_iter}
            print(f"Best parameters: {best_params}")
            print(f"Best training accuracy: {best_score:.4f}")
            model.set_params(**best_params)
            model.fit(X_train, y_train)
            self.model = model
        else:
            print("Using GridSearchCV for CPU")
            grid_search = GridSearchCV(estimator=model, param_grid=param_grid, cv=5, n_jobs=-1, scoring='accuracy', verbose=1)
            grid_search.fit(X_train, y_train)
            print(f"Best parameters: {grid_search.best_params_}")
            print(f"Best cross-validation accuracy: {grid_search.best_score_:.4f}")
            self.model = grid_search.best_estimator_
        print("Hyperparameter tuning completed!")

    def train_model(self, X_train, y_train):
        print("\nTraining model with enhanced features...")
        self.hyperparameter_tuning(X_train, y_train)

    def evaluate_model(self, X_test, y_test):
        print("\n" + "="*50)
        print("MODEL EVALUATION")
        print("="*50)
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        accuracy = accuracy_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"ROC AUC Score: {roc_auc:.4f}")
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()
        print(f"\nConfusion Matrix:")
        print(f"               Predicted")
        print(f"              Ham    Spam")
        print(f"Actual Ham  {tn:5d}  {fp:5d}")
        print(f"Actual Spam {fn:5d}  {tp:5d}")
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        print(f"\nDetailed Metrics:")
        print(f"Precision (Spam): {precision:.4f}")
        print(f"Recall (Spam):    {recall:.4f}")
        print(f"F1-Score (Spam):  {f1:.4f}")
        print(f"\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))
        return accuracy, roc_auc, y_pred, y_pred_proba

    def predict_message(self, message):
        if self.model is None or self.vectorizer is None:
            raise ValueError("Model not trained yet. Please train the model first.")
        processed_msg = self.enhanced_preprocess_text(message)
        msg_vector = self.vectorizer.transform([processed_msg])
        prediction = self.model.predict(msg_vector)[0]
        probability = self.model.predict_proba(msg_vector)[0]
        result = "SPAM" if prediction == 1 else "HAM"
        confidence = probability[1] if prediction == 1 else probability[0]
        return result, confidence, processed_msg

    def save_model(self, filename="spam_detector_model.pkl"):
        if self.model is None or self.vectorizer is None:
            raise ValueError("Model and vectorizer must be trained before saving")
        model_package = {'model': self.model, 'vectorizer': self.vectorizer, 'lemmatizer': self.lemmatizer, 'stop_words': self.stop_words, 'label_encoder': self.label_encoder, 'use_gpu': self.use_gpu}
        with open(filename, "wb") as f:
            pickle.dump(model_package, f)
        print(f"Model saved to {filename}")

    def load_model(self, filename="spam_detector_model.pkl"):
        try:
            with open(filename, "rb") as f:
                model_package = pickle.load(f)
            self.model = model_package['model']
            self.vectorizer = model_package['vectorizer']
            self.lemmatizer = model_package['lemmatizer']
            self.stop_words = model_package['stop_words']
            self.label_encoder = model_package['label_encoder']
            self.use_gpu = model_package.get('use_gpu', False)
            print(f"Model loaded from {filename}")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False

def interactive_chat_mode(model_path="spam_detector_model.pkl"):
    print("\n" + "="*50)
    print("SPAM DETECTION CHAT MODE")
    print("Type 'quit' to exit")
    print("="*50)
    detector = CSVSpamDetector()
    if not detector.load_model(model_path):
        print("Please train and save the model first by running main()")
        return
    while True:
        try:
            message = input("\nEnter a message to check (or 'quit' to exit): ").strip()
            if message.lower() == 'quit':
                break
            if message:
                result, confidence, processed = detector.predict_message(message)
                color_code = "\033[91m" if result == "SPAM" else "\033[92m"
                reset_code = "\033[0m"
                print("\n" + "-"*50)
                print(f"Original Message: {message}")
                print(f"Processed Text: {processed[:100]}...")
                print(f"\nPrediction: {color_code}{result}{reset_code}")
                print(f"Confidence: {confidence:.2%}")
                spam_keywords = ['win', 'free', 'claim', 'urgent', 'click', 'prize', 'offer']
                if result == "SPAM":
                    found_keywords = [kw for kw in spam_keywords if kw in processed]
                    if found_keywords:
                        print("\nSpam indicators detected:")
                        for kw in found_keywords:
                            print(f"- Contains '{kw}'")
                else:
                    print("\nThis appears to be a legitimate message.")
                print("-"*50)
        except KeyboardInterrupt:
            print("\nExiting chat mode...")
            break
        except Exception as e:
            print(f"Error: {e}")

def main():
    print("SMS SPAM DETECTION WITH spam.csv")
    print("=" * 60)
    detector = CSVSpamDetector(use_gpu=GPU_AVAILABLE)
    df = detector.load_dataset("spam.csv")
    X, y = detector.prepare_features(df)
    print("\nSplitting data into train/test sets...")
    if GPU_AVAILABLE and detector.use_gpu:
        X_train, X_test, y_train, y_test = cu_train_test_split(X, y, test_size=0.2, random_state=42)
    else:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"Training set size: {X_train.shape[0]}")
    print(f"Test set size: {X_test.shape[0]}")
    detector.train_model(X_train, y_train)
    accuracy, roc_auc, y_pred, y_pred_proba = detector.evaluate_model(X_test, y_test)
    print("\n" + "="*50)
    print("SAVING MODEL")
    print("="*50)
    detector.save_model()
    interactive_chat_mode()

if __name__ == "__main__":
    main()
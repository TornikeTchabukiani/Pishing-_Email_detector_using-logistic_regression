"""
Email Phishing Detection System using Enhanced Machine Learning
Author: Student
Description: Advanced phishing detection with ensemble methods
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
import re
import os
import warnings
warnings.filterwarnings('ignore')


class EmailPhishingDetector:
    """
    Advanced Email Phishing Detector using Ensemble Learning
    """

    def __init__(self, data_path):
        """
        Initialize the detector with data path

        Args:
            data_path (str): Path to the CSV data file
        """
        self.data_path = data_path
        self.model = None
        self.scaler = StandardScaler()
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.feature_names = None
        self.coefficients = None
        self.df_original = None
        self.feature_importance = None

    def extract_email_features(self, df):
        """
        Extract comprehensive numeric features from email text data

        Args:
            df: DataFrame with email data

        Returns:
            DataFrame with numeric features
        """
        print("\nExtracting advanced features from email data...")

        features = pd.DataFrame()

        # ========== URL FEATURES ==========
        if 'urls' in df.columns:
            features['url_count'] = df['urls']
            # High URL count is suspicious
            features['has_multiple_urls'] = (df['urls'] > 2).astype(int)

        # ========== BODY FEATURES ==========
        if 'body' in df.columns:
            # Length features
            body_lengths = df['body'].fillna('').astype(str).apply(len)
            features['body_length'] = body_lengths
            features['body_very_short'] = (body_lengths < 100).astype(int)
            features['body_very_long'] = (body_lengths > 5000).astype(int)

            # Word count
            features['word_count'] = df['body'].fillna('').astype(str).apply(lambda x: len(x.split()))

        # ========== SUBJECT FEATURES ==========
        if 'subject' in df.columns:
            subject_lengths = df['subject'].fillna('').astype(str).apply(len)
            features['subject_length'] = subject_lengths
            features['subject_very_short'] = (subject_lengths < 10).astype(int)

            # Capital letters analysis
            def analyze_capitals(text):
                if len(text) == 0:
                    return 0, 0, 0
                capitals = sum(1 for c in text if c.isupper())
                ratio = capitals / len(text)
                all_caps = 1 if text.isupper() and len(text) > 3 else 0
                return capitals, ratio, all_caps

            capital_analysis = df['subject'].fillna('').astype(str).apply(analyze_capitals)
            features['capital_count'] = capital_analysis.apply(lambda x: x[0])
            features['capital_ratio'] = capital_analysis.apply(lambda x: x[1])
            features['subject_all_caps'] = capital_analysis.apply(lambda x: x[2])

        # ========== PUNCTUATION FEATURES ==========
        if 'subject' in df.columns:
            features['exclamation_count'] = df['subject'].fillna('').astype(str).apply(lambda x: x.count('!'))
            features['question_count'] = df['subject'].fillna('').astype(str).apply(lambda x: x.count('?'))
            features['multiple_exclamations'] = df['subject'].fillna('').astype(str).apply(
                lambda x: 1 if '!!' in x or '!!!' in x else 0
            )

        # ========== PHISHING KEYWORDS (EXPANDED) ==========
        urgent_keywords = ['urgent', 'immediately', 'act now', 'limited time', 'expires',
                          'expiring', 'hurry', 'quick', 'fast', 'now']

        security_keywords = ['verify', 'confirm', 'suspended', 'locked', 'security alert',
                            'unusual activity', 'unauthorized', 'compromised', 'breach']

        financial_keywords = ['account', 'bank', 'credit card', 'payment', 'refund',
                             'invoice', 'billing', 'transaction', 'paypal', 'tax']

        action_keywords = ['click here', 'click below', 'update now', 'sign in',
                          'log in', 'download', 'open attachment', 'validate']

        reward_keywords = ['winner', 'won', 'prize', 'free', 'congratulations',
                          'selected', 'claim', 'bonus', 'reward', 'gift']

        if 'subject' in df.columns:
            features['urgent_words_subject'] = df['subject'].fillna('').astype(str).apply(
                lambda x: sum(1 for kw in urgent_keywords if kw in x.lower())
            )
            features['security_words_subject'] = df['subject'].fillna('').astype(str).apply(
                lambda x: sum(1 for kw in security_keywords if kw in x.lower())
            )
            features['reward_words_subject'] = df['subject'].fillna('').astype(str).apply(
                lambda x: sum(1 for kw in reward_keywords if kw in x.lower())
            )

        if 'body' in df.columns:
            features['urgent_words_body'] = df['body'].fillna('').astype(str).apply(
                lambda x: sum(1 for kw in urgent_keywords if kw in x.lower())
            )
            features['security_words_body'] = df['body'].fillna('').astype(str).apply(
                lambda x: sum(1 for kw in security_keywords if kw in x.lower())
            )
            features['financial_words_body'] = df['body'].fillna('').astype(str).apply(
                lambda x: sum(1 for kw in financial_keywords if kw in x.lower())
            )
            features['action_words_body'] = df['body'].fillna('').astype(str).apply(
                lambda x: sum(1 for kw in action_keywords if kw in x.lower())
            )
            features['reward_words_body'] = df['body'].fillna('').astype(str).apply(
                lambda x: sum(1 for kw in reward_keywords if kw in x.lower())
            )

        # ========== LEGITIMATE INDICATORS ==========
        legitimate_keywords = ['unsubscribe', 'privacy policy', 'terms of service',
                              'newsletter', 'subscription', 'opt out', 'preferences']

        professional_closings = ['regards', 'sincerely', 'best wishes', 'thank you',
                                'thanks', 'cheers', 'cordially']

        if 'body' in df.columns:
            features['legitimate_keywords'] = df['body'].fillna('').astype(str).apply(
                lambda x: sum(1 for kw in legitimate_keywords if kw in x.lower())
            )
            features['professional_closing'] = df['body'].fillna('').astype(str).apply(
                lambda x: sum(1 for kw in professional_closings if kw in x.lower())
            )
            features['has_unsubscribe'] = df['body'].fillna('').astype(str).apply(
                lambda x: 1 if 'unsubscribe' in x.lower() else 0
            )

        # ========== REPLY/FORWARD INDICATORS ==========
        if 'subject' in df.columns:
            features['is_reply'] = df['subject'].fillna('').astype(str).apply(
                lambda x: 1 if x.lower().startswith('re:') else 0
            )
            features['is_forward'] = df['subject'].fillna('').astype(str).apply(
                lambda x: 1 if x.lower().startswith(('fwd:', 'fw:')) else 0
            )

        # ========== SENDER ANALYSIS ==========
        if 'sender' in df.columns:
            def analyze_sender(email):
                email_str = str(email).lower()
                # Multiple numbers in sender
                numbers = re.findall(r'\d+', email_str)
                has_many_numbers = 1 if len(numbers) > 2 or any(len(n) > 3 for n in numbers) else 0

                # Random-looking email
                has_random_chars = 1 if re.search(r'[a-z]{10,}[0-9]{3,}', email_str) else 0

                # Known legitimate domains (simplified check)
                legitimate_domains = ['gmail.com', 'yahoo.com', 'outlook.com', 'hotmail.com']
                from_legitimate = 1 if any(domain in email_str for domain in legitimate_domains) else 0

                return has_many_numbers, has_random_chars, from_legitimate

            sender_analysis = df['sender'].fillna('').apply(analyze_sender)
            features['sender_has_many_numbers'] = sender_analysis.apply(lambda x: x[0])
            features['sender_random_chars'] = sender_analysis.apply(lambda x: x[1])
            features['sender_legitimate_domain'] = sender_analysis.apply(lambda x: x[2])

        # ========== COMBINED FEATURES ==========
        # Phishing score (combination of suspicious indicators)
        phishing_score_cols = [col for col in features.columns if any(
            keyword in col for keyword in ['urgent', 'security', 'reward', 'action', 'financial']
        )]
        if phishing_score_cols:
            features['phishing_score'] = features[phishing_score_cols].sum(axis=1)

        # Legitimate score
        legitimate_score_cols = [col for col in features.columns if any(
            keyword in col for keyword in ['legitimate', 'professional', 'unsubscribe', 'reply', 'forward']
        )]
        if legitimate_score_cols:
            features['legitimate_score'] = features[legitimate_score_cols].sum(axis=1)

        # Ratio features
        if 'body_length' in features.columns and 'subject_length' in features.columns:
            features['body_subject_ratio'] = features['body_length'] / (features['subject_length'] + 1)

        if 'word_count' in features.columns and 'body_length' in features.columns:
            features['avg_word_length'] = features['body_length'] / (features['word_count'] + 1)

        print(f"Extracted {len(features.columns)} features")
        print(f"Feature names: {features.columns.tolist()}")

        return features

    def load_and_process_data(self):
        """
        Load the dataset and split into training and testing sets

        Returns:
            tuple: Training and testing data splits
        """
        print("=" * 60)
        print("STEP 1: LOADING AND PROCESSING DATA")
        print("=" * 60)

        # Load the dataset
        df = pd.read_csv(self.data_path)
        self.df_original = df.copy()

        print(f"\nDataset loaded successfully!")
        print(f"Total samples: {len(df)}")
        print(f"\nDataset preview:")
        print(df.head(10))

        print(f"\nDataset columns:")
        print(df.columns.tolist())

        # Identify target column
        target_col = 'label' if 'label' in df.columns else df.columns[-1]
        print(f"\nTarget column identified: '{target_col}'")

        # Class distribution
        print(f"\nClass distribution:")
        print(df[target_col].value_counts())

        phishing_count = df[target_col].sum() if df[target_col].dtype in ['int64', 'float64'] else \
                        (df[target_col] == 'Phishing Email').sum()
        legitimate_count = len(df) - phishing_count

        print(f"Phishing emails: {phishing_count} ({phishing_count/len(df)*100:.2f}%)")
        print(f"Legitimate emails: {legitimate_count} ({legitimate_count/len(df)*100:.2f}%)")

        # Extract numeric features from text
        X = self.extract_email_features(df)
        y = df[target_col]

        self.feature_names = X.columns.tolist()

        print(f"\nFeatures extracted: {len(self.feature_names)}")
        print(f"\nFeature statistics:")
        print(X.describe())

        # Split data: 70% training, 30% testing
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.30, random_state=42, stratify=y
        )

        # Scale features for better performance
        self.X_train = pd.DataFrame(
            self.scaler.fit_transform(X_train),
            columns=X_train.columns
        )
        self.X_test = pd.DataFrame(
            self.scaler.transform(X_test),
            columns=X_test.columns
        )
        self.y_train = y_train.reset_index(drop=True)
        self.y_test = y_test.reset_index(drop=True)

        print(f"\nData split completed:")
        print(f"Training set size: {len(self.X_train)} samples ({len(self.X_train)/len(df)*100:.1f}%)")
        print(f"Testing set size: {len(self.X_test)} samples ({len(self.X_test)/len(df)*100:.1f}%)")

        return self.X_train, self.X_test, self.y_train, self.y_test

    def train_model(self):
        """
        Train an ensemble model combining multiple algorithms

        Returns:
            VotingClassifier: Trained ensemble model
        """
        print("\n" + "=" * 60)
        print("STEP 2: TRAINING ENSEMBLE MODEL")
        print("=" * 60)
        print("\nUsing ensemble of 3 algorithms:")
        print("  1. Logistic Regression (fast, interpretable)")
        print("  2. Random Forest (handles non-linear patterns)")
        print("  3. Gradient Boosting (iterative improvement)")

        # Model 1: Logistic Regression
        lr = LogisticRegression(
            random_state=42,
            max_iter=2000,  # More iterations
            solver='saga',   # Better for large datasets
            C=0.5,          # Regularization
            class_weight='balanced'
        )

        # Model 2: Random Forest (ensemble of decision trees)
        rf = RandomForestClassifier(
            n_estimators=100,  # 100 trees
            max_depth=10,
            random_state=42,
            class_weight='balanced',
            min_samples_split=5,
            min_samples_leaf=2
        )

        # Model 3: Gradient Boosting (iterative learning)
        gb = GradientBoostingClassifier(
            n_estimators=100,  # 100 boosting stages
            learning_rate=0.1,
            max_depth=5,
            random_state=42,
            min_samples_split=5,
            min_samples_leaf=2
        )

        # Voting Classifier (combines all 3 models)
        self.model = VotingClassifier(
            estimators=[
                ('lr', lr),
                ('rf', rf),
                ('gb', gb)
            ],
            voting='soft',  # Use probability averaging
            weights=[1, 2, 2]  # Give more weight to RF and GB
        )

        print("\nTraining ensemble model (this may take a minute)...")
        self.model.fit(self.X_train, self.y_train)

        print("\n✓ Model trained successfully!")

        # Extract feature importance from Random Forest
        rf_model = self.model.named_estimators_['rf']
        self.feature_importance = rf_model.feature_importances_

        # Get logistic regression coefficients
        lr_model = self.model.named_estimators_['lr']
        self.coefficients = lr_model.coef_[0]
        intercept = lr_model.intercept_[0]

        print(f"\nLogistic Regression Coefficients:")
        print(f"Intercept: {intercept:.6f}")
        print("\nTop 10 Most Important Features (by LR coefficient):")
        coef_importance = sorted(zip(self.feature_names, np.abs(self.coefficients)),
                                key=lambda x: x[1], reverse=True)[:10]
        for feature, importance in coef_importance:
            actual_coef = self.coefficients[self.feature_names.index(feature)]
            direction = "→ Phishing" if actual_coef > 0 else "→ Legitimate"
            print(f"  {feature:35s}: {actual_coef:8.4f} {direction}")

        print("\nTop 10 Features by Random Forest Importance:")
        rf_importance = sorted(zip(self.feature_names, self.feature_importance),
                              key=lambda x: x[1], reverse=True)[:10]
        for feature, importance in rf_importance:
            print(f"  {feature:35s}: {importance:8.4f}")

        # Cross-validation score
        print("\nPerforming 5-fold cross-validation...")
        cv_scores = cross_val_score(self.model, self.X_train, self.y_train, cv=5, scoring='accuracy')
        print(f"Cross-validation scores: {cv_scores}")
        print(f"Mean CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

        return self.model

    def validate_model(self):
        """
        Validate the model on test data and calculate metrics

        Returns:
            tuple: Confusion matrix and accuracy
        """
        print("\n" + "=" * 60)
        print("STEP 3: MODEL VALIDATION")
        print("=" * 60)

        # Make predictions on test set
        y_pred = self.model.predict(self.X_test)

        # Calculate confusion matrix
        cm = confusion_matrix(self.y_test, y_pred)

        # Calculate accuracy
        accuracy = accuracy_score(self.y_test, y_pred)

        print(f"\nConfusion Matrix:")
        print(f"                 Predicted")
        print(f"                 Legit  Phishing")
        print(f"Actual  Legit  [{cm[0][0]:5d} {cm[0][1]:5d}]")
        print(f"        Phish  [{cm[1][0]:5d} {cm[1][1]:5d}]")

        print(f"\nDetailed Metrics:")
        print(f"True Negatives (TN):  {cm[0][0]} - Correctly classified as legitimate")
        print(f"False Positives (FP): {cm[0][1]} - Legitimate emails classified as phishing")
        print(f"False Negatives (FN): {cm[1][0]} - Phishing emails classified as legitimate ⚠️")
        print(f"True Positives (TP):  {cm[1][1]} - Correctly classified as phishing")

        print(f"\nAccuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

        # Calculate additional metrics
        precision = cm[1][1] / (cm[1][1] + cm[0][1]) if (cm[1][1] + cm[0][1]) > 0 else 0
        recall = cm[1][1] / (cm[1][1] + cm[1][0]) if (cm[1][1] + cm[1][0]) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        # Calculate false positive rate and false negative rate
        fpr = cm[0][1] / (cm[0][0] + cm[0][1]) if (cm[0][0] + cm[0][1]) > 0 else 0
        fnr = cm[1][0] / (cm[1][0] + cm[1][1]) if (cm[1][0] + cm[1][1]) > 0 else 0

        print(f"Precision: {precision:.4f} (Of flagged emails, {precision*100:.1f}% are actually phishing)")
        print(f"Recall: {recall:.4f} (Catches {recall*100:.1f}% of phishing emails)")
        print(f"F1-Score: {f1:.4f}")
        print(f"False Positive Rate: {fpr:.4f} ({fpr*100:.2f}% of legitimate emails flagged)")
        print(f"False Negative Rate: {fnr:.4f} ({fnr*100:.2f}% of phishing emails missed) ⚠️")

        return cm, accuracy

    def extract_features_from_text(self, subject, body):
        """
        Extract features from raw email text for classification

        Args:
            subject (str): Email subject line
            body (str): Email body text

        Returns:
            dict: Extracted features
        """
        features = {}

        # URL features
        url_count = len(re.findall(r'http[s]?://', body))
        features['url_count'] = url_count
        features['has_multiple_urls'] = 1 if url_count > 2 else 0

        # Body features
        body_len = len(body)
        features['body_length'] = body_len
        features['body_very_short'] = 1 if body_len < 100 else 0
        features['body_very_long'] = 1 if body_len > 5000 else 0
        features['word_count'] = len(body.split())

        # Subject features
        subject_len = len(subject)
        features['subject_length'] = subject_len
        features['subject_very_short'] = 1 if subject_len < 10 else 0

        # Capital analysis
        capitals = sum(1 for c in subject if c.isupper())
        features['capital_count'] = capitals
        features['capital_ratio'] = capitals / max(subject_len, 1)
        features['subject_all_caps'] = 1 if subject.isupper() and subject_len > 3 else 0

        # Punctuation
        features['exclamation_count'] = subject.count('!')
        features['question_count'] = subject.count('?')
        features['multiple_exclamations'] = 1 if '!!' in subject or '!!!' in subject else 0

        # Keyword categories
        urgent_keywords = ['urgent', 'immediately', 'act now', 'limited time', 'expires']
        security_keywords = ['verify', 'confirm', 'suspended', 'locked', 'security alert']
        financial_keywords = ['account', 'bank', 'credit card', 'payment', 'refund']
        action_keywords = ['click here', 'click below', 'update now', 'sign in', 'log in']
        reward_keywords = ['winner', 'won', 'prize', 'free', 'congratulations']
        legitimate_keywords = ['unsubscribe', 'privacy policy', 'newsletter', 'subscription']
        professional_closings = ['regards', 'sincerely', 'best wishes', 'thank you']

        subject_lower = subject.lower()
        body_lower = body.lower()

        features['urgent_words_subject'] = sum(1 for kw in urgent_keywords if kw in subject_lower)
        features['security_words_subject'] = sum(1 for kw in security_keywords if kw in subject_lower)
        features['reward_words_subject'] = sum(1 for kw in reward_keywords if kw in subject_lower)

        features['urgent_words_body'] = sum(1 for kw in urgent_keywords if kw in body_lower)
        features['security_words_body'] = sum(1 for kw in security_keywords if kw in body_lower)
        features['financial_words_body'] = sum(1 for kw in financial_keywords if kw in body_lower)
        features['action_words_body'] = sum(1 for kw in action_keywords if kw in body_lower)
        features['reward_words_body'] = sum(1 for kw in reward_keywords if kw in body_lower)

        features['legitimate_keywords'] = sum(1 for kw in legitimate_keywords if kw in body_lower)
        features['professional_closing'] = sum(1 for kw in professional_closings if kw in body_lower)
        features['has_unsubscribe'] = 1 if 'unsubscribe' in body_lower else 0

        # Reply/Forward
        features['is_reply'] = 1 if subject_lower.startswith('re:') else 0
        features['is_forward'] = 1 if subject_lower.startswith(('fwd:', 'fw:')) else 0

        # Sender analysis (simplified for manual entry)
        features['sender_has_many_numbers'] = 0
        features['sender_random_chars'] = 0
        features['sender_legitimate_domain'] = 0

        # Combined scores
        phishing_indicators = (features['urgent_words_subject'] + features['urgent_words_body'] +
                              features['security_words_subject'] + features['security_words_body'] +
                              features['reward_words_subject'] + features['reward_words_body'] +
                              features['action_words_body'] + features['financial_words_body'])
        features['phishing_score'] = phishing_indicators

        legitimate_indicators = (features['legitimate_keywords'] + features['professional_closing'] +
                                features['has_unsubscribe'] + features['is_reply'] + features['is_forward'])
        features['legitimate_score'] = legitimate_indicators

        # Ratio features
        features['body_subject_ratio'] = body_len / max(subject_len, 1)
        features['avg_word_length'] = body_len / max(features['word_count'], 1)

        return features

    def classify_email(self, subject, body, verbose=True):
        """
        Classify an email as phishing or legitimate

        Args:
            subject (str): Email subject
            body (str): Email body
            verbose (bool): Whether to print detailed information

        Returns:
            tuple: (prediction, probability, features)
        """
        # Extract features
        features = self.extract_features_from_text(subject, body)

        # Create feature vector in correct order
        feature_vector = np.array([[features.get(fname, 0) for fname in self.feature_names]])

        # Scale features
        feature_vector_scaled = self.scaler.transform(feature_vector)

        # Make prediction
        prediction = self.model.predict(feature_vector_scaled)[0]
        probability = self.model.predict_proba(feature_vector_scaled)[0]

        if verbose:
            print("\n" + "=" * 60)
            print("EMAIL CLASSIFICATION RESULT")
            print("=" * 60)
            print(f"\nEmail Subject: {subject[:80]}...")

            print(f"\nKey Indicators:")
            print(f"  Phishing Score:    {features.get('phishing_score', 0)}")
            print(f"  Legitimate Score:  {features.get('legitimate_score', 0)}")
            print(f"  URL Count:         {features.get('url_count', 0)}")
            print(f"  Urgent Words:      {features.get('urgent_words_subject', 0) + features.get('urgent_words_body', 0)}")
            print(f"  Security Words:    {features.get('security_words_subject', 0) + features.get('security_words_body', 0)}")

            print(f"\nPrediction Probabilities:")
            print(f"  Legitimate: {probability[0]:.4f} ({probability[0]*100:.2f}%)")
            print(f"  Phishing:   {probability[1]:.4f} ({probability[1]*100:.2f}%)")

            # Risk assessment
            if probability[1] > 0.9:
                risk = "CRITICAL RISK ⚠️⚠️⚠️⚠️"
            elif probability[1] > 0.75:
                risk = "HIGH RISK ⚠️⚠️⚠️"
            elif probability[1] > 0.5:
                risk = "MEDIUM RISK ⚠️⚠️"
            elif probability[1] > 0.3:
                risk = "LOW RISK ⚠️"
            else:
                risk = "SAFE ✅"

            print(f"\nRisk Assessment: {risk}")
            print(f"\nFinal Classification: {'PHISHING ⚠️' if prediction == 1 else 'LEGITIMATE ✅'}")

        return prediction, probability, features

    def visualize_class_distribution(self):
        """
        Visualization A: Class Distribution Bar Chart
        """
        print("\n" + "=" * 60)
        print("GENERATING VISUALIZATION: Class Distribution")
        print("=" * 60)

        os.makedirs('outputs', exist_ok=True)

        df = self.df_original
        target_col = 'label'

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        class_counts = df[target_col].value_counts()
        colors = ['#2ecc71', '#e74c3c']

        labels = ['Legitimate', 'Phishing']
        values = [class_counts[0], class_counts[1]]

        bars = ax1.bar(labels, values, color=colors, edgecolor='black', linewidth=1.5)

        ax1.set_xlabel('Email Class', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Number of Emails', fontsize=12, fontweight='bold')
        ax1.set_title('Class Distribution: Phishing vs. Legitimate Emails',
                     fontsize=14, fontweight='bold', pad=20)
        ax1.grid(axis='y', alpha=0.3, linestyle='--')

        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}\n({height/len(df)*100:.1f}%)',
                    ha='center', va='bottom', fontsize=11, fontweight='bold')

        wedges, texts, autotexts = ax2.pie(values,
                                            labels=labels,
                                            autopct='%1.1f%%',
                                            colors=colors,
                                            startangle=90,
                                            explode=(0.05, 0.05),
                                            textprops={'fontsize': 11, 'fontweight': 'bold'})

        ax2.set_title('Class Distribution Percentage',
                     fontsize=14, fontweight='bold', pad=20)

        ax2.legend(wedges, [f'{labels[0]} ({values[0]})', f'{labels[1]} ({values[1]})'],
                  title="Email Class", loc="best", fontsize=10)

        plt.tight_layout()
        plt.savefig('outputs/visualization_class_distribution.png', dpi=300, bbox_inches='tight')
        print("\n✓ Visualization saved: outputs/visualization_class_distribution.png")
        plt.close()

    def visualize_confusion_matrix(self, cm):
        """
        Visualization B: Confusion Matrix Heatmap
        """
        print("\n" + "=" * 60)
        print("GENERATING VISUALIZATION: Confusion Matrix Heatmap")
        print("=" * 60)

        os.makedirs('outputs', exist_ok=True)

        plt.figure(figsize=(10, 8))

        sns.heatmap(cm, annot=True, fmt='d', cmap='RdYlGn_r',
                    xticklabels=['Legitimate', 'Phishing'],
                    yticklabels=['Legitimate', 'Phishing'],
                    cbar_kws={'label': 'Count'},
                    linewidths=2, linecolor='black',
                    annot_kws={'size': 16, 'fontweight': 'bold'})

        plt.xlabel('Predicted Class', fontsize=13, fontweight='bold')
        plt.ylabel('Actual Class', fontsize=13, fontweight='bold')
        plt.title('Confusion Matrix Heatmap\nEmail Phishing Detection (Ensemble Model)',
                 fontsize=15, fontweight='bold', pad=20)

        accuracy = (cm[0][0] + cm[1][1]) / cm.sum()
        fpr = cm[0][1] / (cm[0][0] + cm[0][1]) if (cm[0][0] + cm[0][1]) > 0 else 0

        plt.text(0.5, -0.15, f'Accuracy: {accuracy:.2%} | False Positive Rate: {fpr:.2%}',
                transform=plt.gca().transAxes,
                ha='center', fontsize=12, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))

        plt.tight_layout()
        plt.savefig('outputs/visualization_confusion_matrix.png', dpi=300, bbox_inches='tight')
        print("\n✓ Visualization saved: outputs/visualization_confusion_matrix.png")
        plt.close()

    def visualize_feature_importance(self):
        """
        Visualization C: Feature Importance Chart
        """
        print("\n" + "=" * 60)
        print("GENERATING VISUALIZATION: Feature Importance")
        print("=" * 60)

        os.makedirs('outputs', exist_ok=True)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

        # Plot 1: Top 15 features by Random Forest importance
        rf_importance = sorted(zip(self.feature_names, self.feature_importance),
                              key=lambda x: x[1], reverse=True)[:15]
        features_rf, importance_rf = zip(*rf_importance)

        colors_rf = ['#e74c3c' if imp > np.mean(self.feature_importance) else '#3498db'
                     for imp in importance_rf]

        ax1.barh(features_rf, importance_rf, color=colors_rf,
                edgecolor='black', linewidth=1.5)
        ax1.set_xlabel('Importance Score', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Features', fontsize=12, fontweight='bold')
        ax1.set_title('Top 15 Features by Random Forest Importance',
                     fontsize=14, fontweight='bold', pad=20)
        ax1.grid(axis='x', alpha=0.3, linestyle='--')

        for i, imp in enumerate(importance_rf):
            ax1.text(imp, i, f' {imp:.3f}', va='center', fontsize=9, fontweight='bold')

        # Plot 2: Top 15 features by Logistic Regression coefficient
        sorted_indices = np.argsort(np.abs(self.coefficients))[::-1][:15]
        top_features = [self.feature_names[i] for i in sorted_indices]
        top_coefs = [self.coefficients[i] for i in sorted_indices]

        colors_lr = ['#e74c3c' if coef > 0 else '#3498db' for coef in top_coefs]

        ax2.barh(top_features, top_coefs, color=colors_lr,
                edgecolor='black', linewidth=1.5)
        ax2.set_xlabel('Coefficient Value', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Features', fontsize=12, fontweight='bold')
        ax2.set_title('Top 15 Features by Logistic Regression Coefficient',
                     fontsize=14, fontweight='bold', pad=20)
        ax2.axvline(x=0, color='black', linestyle='--', linewidth=1.5)
        ax2.grid(axis='x', alpha=0.3, linestyle='--')

        for i, coef in enumerate(top_coefs):
            ax2.text(coef, i, f' {coef:.3f}',
                    ha='left' if coef > 0 else 'right',
                    va='center', fontsize=9, fontweight='bold')

        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='#e74c3c', label='Positive (→ Phishing)'),
            Patch(facecolor='#3498db', label='Negative (→ Legitimate)')
        ]
        ax2.legend(handles=legend_elements, loc='best', fontsize=10)

        plt.tight_layout()
        plt.savefig('outputs/visualization_feature_importance.png', dpi=300, bbox_inches='tight')
        print("\n✓ Visualization saved: outputs/visualization_feature_importance.png")
        plt.close()


def main():
    """
    Main function to run the advanced phishing detection system
    """
    print("\n" + "=" * 70)
    print(" ADVANCED EMAIL PHISHING DETECTION SYSTEM")
    print(" Using Ensemble Machine Learning (3 Algorithms Combined)")
    print("=" * 70)

    data_path = 'dataset.csv'

    if not os.path.exists(data_path):
        print(f"\n❌ Error: File '{data_path}' not found!")
        return

    detector = EmailPhishingDetector(data_path)

    detector.load_and_process_data()
    detector.train_model()
    cm, accuracy = detector.validate_model()

    detector.visualize_class_distribution()
    detector.visualize_confusion_matrix(cm)
    detector.visualize_feature_importance()

    print("\n" + "=" * 70)
    print("TESTING WITH CUSTOM EMAILS")
    print("=" * 70)

    # Phishing Email Test
    phishing_subject = "URGENT: Your Account Has Been Suspended - Verify NOW!"
    phishing_body = """
    SECURITY ALERT!!!
    
    Dear Customer,
    
    We have detected UNAUTHORIZED ACCESS and UNUSUAL ACTIVITY on your account.
    Your online banking has been TEMPORARILY SUSPENDED for your protection.
    
    IMMEDIATE ACTION REQUIRED - EXPIRES IN 24 HOURS!
    
    Click here immediately to verify your identity:
    http://192.168.1.100/secure-verify-login.php
    http://bit.ly/bank-verify-2025
    
    You MUST confirm the following within 24 hours:
    - Account Password
    - Social Security Number  
    - Credit Card Number and CVV
    - Mother's Maiden Name
    
    WARNING: Failure to verify will result in PERMANENT account closure and
    legal action. Act now to avoid suspension!
    
    Click here: http://suspicious-link.com/verify
    
    Security Department
    Fraud Prevention Team
    """

    print("\n" + "-" * 70)
    print("TEST 1: PHISHING EMAIL EXAMPLE")
    print("-" * 70)
    detector.classify_email(phishing_subject, phishing_body)

    # Legitimate Email Test
    legitimate_subject = "Your Monthly Newsletter - January 2026"
    legitimate_body = """
    Hello Valued Subscriber,
    
    Thank you for being part of our community! Here are this month's highlights
    and upcoming events.
    
    What's New:
    - Enhanced dashboard with real-time analytics
    - Improved mobile app experience  
    - New integration with popular productivity tools
    - Better security features for your account
    
    Upcoming Webinars:
    - Best Practices for Team Collaboration (Jan 15, 2pm EST)
    - Product Feature Demo: Advanced Analytics (Jan 22, 3pm EST)
    - Q&A Session with Our Development Team (Jan 29, 1pm EST)
    
    We appreciate your continued support and feedback. If you have any questions
    or suggestions, please don't hesitate to contact our support team at
    support@company.com.
    
    Best regards,
    The Product Team
    Company Name Inc.
    
    Manage your subscription preferences: http://company.com/preferences
    Unsubscribe from future emails: http://company.com/unsubscribe
    Privacy Policy: http://company.com/privacy
    """

    print("\n" + "-" * 70)
    print("TEST 2: LEGITIMATE EMAIL EXAMPLE")
    print("-" * 70)
    detector.classify_email(legitimate_subject, legitimate_body)

    print("\n" + "=" * 70)
    print(" PHISHING DETECTION COMPLETED SUCCESSFULLY")
    print("=" * 70)
    print("\nModel Performance:")
    print(f"  ✓ Using ensemble of 3 algorithms")
    print(f"  ✓ Trained on {len(detector.X_train):,} samples")
    print(f"  ✓ Tested on {len(detector.X_test):,} samples")
    print(f"  ✓ {len(detector.feature_names)} features extracted")
    print("\nGenerated files:")
    print("  1. outputs/visualization_class_distribution.png")
    print("  2. outputs/visualization_confusion_matrix.png")
    print("  3. outputs/visualization_feature_importance.png")
    print("\n")


if __name__ == "__main__":
    main()
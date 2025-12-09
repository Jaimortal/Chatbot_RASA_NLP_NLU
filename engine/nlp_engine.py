import os
import pickle
import yaml
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from typing import Tuple, List, Dict

class IntentClassifier:
    """
    NLP Engine for intent classification using TF-IDF vectorization
    and Support Vector Machine (SVM) classifier.
    """
    
    def __init__(self, config_path: str = None, model_dir: str = None):
        """
        Initialize the intent classifier.
        
        Args:
            config_path: Path to the config.yml file
            model_dir: Directory to save/load trained models
        """
        self.base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        
        if config_path is None:
            config_path = os.path.join(self.base_dir, 'data', 'config.yml')
        
        if model_dir is None:
            model_dir = os.path.join(self.base_dir, 'models')
        
        self.config_path = config_path
        self.model_dir = model_dir
        self.model_path = os.path.join(model_dir, 'intent_classifier.pkl')
        
        self.config = self._load_config()
        self.pipeline = None
        self.intent_labels = []
        
        os.makedirs(model_dir, exist_ok=True)
    
    def _load_config(self) -> dict:
        """Load configuration from config.yml."""
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            return config
        except FileNotFoundError:
            print(f"Warning: Config file not found at {self.config_path}. Using defaults.")
            return {
                'training': {
                    'ngram_range': [1, 2],
                    'max_features': 5000,
                    'C': 1.0,
                    'kernel': 'linear'
                },
                'confidence_threshold': 0.3
            }
    
    def _load_training_data(self, nlu_path: str = None) -> Tuple[List[str], List[str]]:
        """
        Load training data from nlu.yml.
        
        Returns:
            Tuple of (texts, labels)
        """
        if nlu_path is None:
            nlu_path = os.path.join(self.base_dir, 'data', 'nlu.yml')
        
        with open(nlu_path, 'r', encoding='utf-8') as f:
            nlu_data = yaml.safe_load(f)
        
        texts = []
        labels = []
        
        for item in nlu_data.get('nlu', []):
            intent = item.get('intent')
            examples = item.get('examples', '')
            
            for line in examples.strip().split('\n'):
                line = line.strip()
                if line.startswith('- '):
                    text = line[2:].strip()
                    if text:
                        texts.append(text.lower())
                        labels.append(intent)
        
        return texts, labels
    
    def train(self, nlu_path: str = None) -> dict:
        """
        Train the intent classification model.
        
        Args:
            nlu_path: Path to nlu.yml file
        
        Returns:
            Training statistics
        """
        print("Loading training data...")
        texts, labels = self._load_training_data(nlu_path)
        
        self.intent_labels = sorted(list(set(labels)))
        
        training_config = self.config.get('training', {})
        ngram_range = tuple(training_config.get('ngram_range', [1, 2]))
        max_features = training_config.get('max_features', 5000)
        C = training_config.get('C', 1.0)
        kernel = training_config.get('kernel', 'linear')
        
        print(f"Training with {len(texts)} examples across {len(self.intent_labels)} intents...")
        print(f"Configuration: ngram_range={ngram_range}, max_features={max_features}, C={C}, kernel={kernel}")
        
        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(
                ngram_range=ngram_range,
                max_features=max_features,
                lowercase=True,
                stop_words=None
            )),
            ('clf', SVC(
                C=C,
                kernel=kernel,
                probability=True,
                random_state=42
            ))
        ])
        
        self.pipeline.fit(texts, labels)
        
        self._save_model()
        
        stats = {
            'num_examples': len(texts),
            'num_intents': len(self.intent_labels),
            'intents': self.intent_labels
        }
        
        print(f"Training complete! Model saved to {self.model_path}")
        return stats
    
    def _save_model(self):
        """Save the trained model to disk."""
        model_data = {
            'pipeline': self.pipeline,
            'intent_labels': self.intent_labels,
            'config': self.config
        }
        with open(self.model_path, 'wb') as f:
            pickle.dump(model_data, f)
    
    def load_model(self) -> bool:
        """
        Load a trained model from disk.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            with open(self.model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.pipeline = model_data['pipeline']
            self.intent_labels = model_data['intent_labels']
            self.config = model_data.get('config', self.config)
            
            print("Model loaded successfully!")
            return True
        except FileNotFoundError:
            print(f"No trained model found at {self.model_path}")
            return False
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def predict(self, text: str) -> Tuple[str, float]:
        """
        Predict the intent for a given text.
        
        Args:
            text: The input text to classify
        
        Returns:
            Tuple of (predicted_intent, confidence)
        """
        if self.pipeline is None:
            raise ValueError("No model loaded. Please train or load a model first.")
        
        text_lower = text.lower().strip()
        
        probabilities = self.pipeline.predict_proba([text_lower])[0]
        
        max_idx = np.argmax(probabilities)
        confidence = probabilities[max_idx]
        predicted_intent = self.pipeline.classes_[max_idx]
        
        threshold = self.config.get('confidence_threshold', 0.3)
        
        if confidence < threshold:
            return 'out_of_scope', confidence
        
        return predicted_intent, confidence
    
    def predict_top_n(self, text: str, n: int = 3) -> List[Tuple[str, float]]:
        """
        Get top N predictions with their confidence scores.
        
        Args:
            text: The input text to classify
            n: Number of top predictions to return
        
        Returns:
            List of (intent, confidence) tuples sorted by confidence
        """
        if self.pipeline is None:
            raise ValueError("No model loaded. Please train or load a model first.")
        
        text_lower = text.lower().strip()
        
        probabilities = self.pipeline.predict_proba([text_lower])[0]
        
        intent_probs = list(zip(self.pipeline.classes_, probabilities))
        intent_probs.sort(key=lambda x: x[1], reverse=True)
        
        return intent_probs[:n]
    
    def is_model_available(self) -> bool:
        """Check if a trained model exists."""
        return os.path.exists(self.model_path)


if __name__ == "__main__":
    classifier = IntentClassifier()
    
    print("\n=== Training Intent Classifier ===\n")
    stats = classifier.train()
    print(f"\nTraining Stats: {stats}")
    
    print("\n=== Testing Predictions ===\n")
    test_texts = [
        "hello",
        "what are the requirements for freshmen",
        "how much is the tuition fee",
        "where is buksu located",
        "what is the weather today",
        "goodbye"
    ]
    
    for text in test_texts:
        intent, confidence = classifier.predict(text)
        print(f"Text: '{text}'")
        print(f"  -> Intent: {intent} (confidence: {confidence:.3f})\n")

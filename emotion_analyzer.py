#!/usr/bin/env python3
"""
Emotion Analysis Model Deployment
Using j-hartmann/emotion-english-distilroberta-base from Hugging Face
"""

from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
import torch

class EmotionAnalyzer:
    def __init__(self):
        """Initialize the emotion analysis model"""
        self.model_name = "j-hartmann/emotion-english-distilroberta-base"
        self.tokenizer = None
        self.model = None
        self.classifier = None
        
    def load_model(self):
        """Load the pre-trained emotion analysis model"""
        print(f"Loading model: {self.model_name}")
        
        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        
        # Create pipeline for easier inference
        self.classifier = pipeline(
            "text-classification",
            model=self.model,
            tokenizer=self.tokenizer,
            device=0 if torch.cuda.is_available() else -1,
            return_all_scores=True
        )
        
        print("Model loaded successfully!")
        
    def analyze_emotion(self, text):
        """
        Analyze emotion in given text with robust token handling
        
        Args:
            text (str): Input text to analyze
            
        Returns:
            dict: Emotion predictions with scores
        """
        if not self.classifier:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        # Handle empty or invalid text
        if not text or not isinstance(text, str) or len(text.strip()) == 0:
            text = "neutral text"  # Use neutral placeholder for empty text
            
        # Use pipeline with explicit truncation to avoid tensor size issues
        results = self.classifier(
            text, 
            truncation=True, 
            max_length=512,
            padding=False
        )
        return results
    
    def analyze_batch(self, texts):
        """
        Analyze emotions in batch of texts
        
        Args:
            texts (list): List of texts to analyze
            
        Returns:
            list: List of emotion predictions
        """
        if not self.classifier:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        # Clean up texts to handle empty or invalid entries
        cleaned_texts = []
        for text in texts:
            if not text or not isinstance(text, str) or len(text.strip()) == 0:
                cleaned_texts.append("neutral text")
            else:
                cleaned_texts.append(text)
        
        results = self.classifier(
            cleaned_texts, 
            truncation=True, 
            max_length=512, 
            padding=False
        )
        return results

def main():
    """Main function to demonstrate the emotion analyzer"""
    # Initialize analyzer
    analyzer = EmotionAnalyzer()
    
    # Load model
    analyzer.load_model()
    
    # Test with sample texts
    test_texts = [
        "I am so happy today!",
        "This makes me really angry.",
        "I feel scared about the future.",
        "What a wonderful surprise!",
        "I'm feeling quite sad lately."
    ]
    
    print("\n=== Single Text Analysis ===")
    for text in test_texts:
        result = analyzer.analyze_emotion(text)
        print(f"Text: '{text}'")
        print("All emotion scores:")
        for emotion in result[0]:
            print(f"  {emotion['label']}: {emotion['score']:.4f}")
        print("-" * 50)
    
    print("\n=== Batch Analysis ===")
    batch_results = analyzer.analyze_batch(test_texts)
    for i, (text, result) in enumerate(zip(test_texts, batch_results)):
        print(f"{i+1}. '{text}'")
        print("   All emotions:")
        for emotion in result:
            print(f"     {emotion['label']}: {emotion['score']:.4f}")
        print()

if __name__ == "__main__":
    main()
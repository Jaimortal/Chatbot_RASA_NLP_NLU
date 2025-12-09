#!/usr/bin/env python3
"""
BukSU Chatbot - Console Interface
A Python-based chatbot for Bukidnon State University information system.
Supports multi-turn conversations with context awareness.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from engine.nlp_engine import IntentClassifier
from actions.actions import ActionReplyFromJson


class BukSUChatbot:
    """
    Main chatbot class that integrates the NLP engine with the action handler.
    Supports multi-turn conversations with slot-based context tracking.
    """
    
    def __init__(self):
        """Initialize the chatbot components."""
        self.classifier = IntentClassifier()
        self.action_handler = ActionReplyFromJson()
        self.is_ready = False
    
    def setup(self) -> bool:
        """
        Set up the chatbot by training or loading the model.
        
        Returns:
            True if setup successful, False otherwise
        """
        print("\n" + "="*60)
        print("   BukSU Chatbot - Bukidnon State University")
        print("   Information System (Multi-turn Conversation)")
        print("="*60 + "\n")
        
        if self.classifier.is_model_available():
            print("Found existing trained model. Loading...")
            if self.classifier.load_model():
                self.is_ready = True
                return True
            else:
                print("Failed to load model. Training new model...")
        
        print("Training new model from NLU data...")
        try:
            stats = self.classifier.train()
            print(f"\nModel trained successfully!")
            print(f"  - {stats['num_examples']} training examples")
            print(f"  - {stats['num_intents']} intents recognized")
            self.is_ready = True
            return True
        except Exception as e:
            print(f"Error during training: {e}")
            return False
    
    def _handle_student_type_intent(self, intent: str) -> None:
        """
        Update student type slot based on intent.
        
        Args:
            intent: The detected intent
        """
        if intent == 'ask_requirements_freshmen':
            self.action_handler.set_student_type('freshmen')
        elif intent == 'ask_requirements_transferee':
            self.action_handler.set_student_type('transferee')
    
    def get_response(self, user_input: str) -> str:
        """
        Process user input and return a response with context awareness.
        
        Args:
            user_input: The user's message
        
        Returns:
            The chatbot's response
        """
        if not self.is_ready:
            return "Sorry, the chatbot is not ready. Please try again later."
        
        user_input = user_input.strip()
        
        if not user_input:
            return "I didn't catch that. Could you please say something?"
        
        intent, confidence = self.classifier.predict(user_input)
        
        self._handle_student_type_intent(intent)
        
        response = self.action_handler.get_response(
            intent, 
            pick_random=True, 
            user_message=user_input
        )
        
        return response
    
    def get_response_with_debug(self, user_input: str) -> dict:
        """
        Process user input and return response with debug information.
        
        Args:
            user_input: The user's message
        
        Returns:
            Dictionary with response, debug info, and context
        """
        if not self.is_ready:
            return {
                'response': "Sorry, the chatbot is not ready.",
                'intent': None,
                'confidence': 0.0,
                'context': {}
            }
        
        user_input = user_input.strip()
        
        if not user_input:
            return {
                'response': "I didn't catch that. Could you please say something?",
                'intent': None,
                'confidence': 0.0,
                'context': {}
            }
        
        intent, confidence = self.classifier.predict(user_input)
        
        self._handle_student_type_intent(intent)
        
        response = self.action_handler.get_response(
            intent, 
            pick_random=True, 
            user_message=user_input
        )
        
        context = self.action_handler.get_context_summary()
        
        return {
            'response': response,
            'intent': intent,
            'confidence': confidence,
            'context': context
        }
    
    def reset_conversation(self) -> None:
        """Reset the conversation context."""
        self.action_handler.reset_context()
        print("\n[Conversation reset. Starting fresh!]\n")
    
    def get_context_info(self) -> dict:
        """Get current conversation context."""
        return self.action_handler.get_context_summary()


def print_help():
    """Print help information."""
    print("\n" + "-"*50)
    print("Available commands:")
    print("  /help    - Show this help message")
    print("  /debug   - Toggle debug mode (show intent, confidence, context)")
    print("  /context - Show current conversation context")
    print("  /reset   - Reset conversation context")
    print("  /retrain - Retrain the model")
    print("  /quit    - Exit the chatbot")
    print("-"*50 + "\n")


def print_context(context: dict):
    """Print conversation context."""
    print("\n" + "-"*50)
    print("Current Conversation Context:")
    print(f"  Student Type: {context.get('student_type', 'unknown')}")
    print(f"  Last Topic: {context.get('last_topic', 'general')}")
    print(f"  Program Interest: {context.get('program_interest', 'None')}")
    print(f"  Conversation Started: {context.get('conversation_started', False)}")
    print(f"  History Length: {context.get('history_length', 0)} interactions")
    print("-"*50 + "\n")


def main():
    """Main function to run the console chatbot."""
    chatbot = BukSUChatbot()
    
    if not chatbot.setup():
        print("Failed to initialize chatbot. Exiting.")
        sys.exit(1)
    
    debug_mode = False
    
    print("\n" + "-"*60)
    print("Chatbot is ready! Type your message and press Enter.")
    print("This chatbot remembers context for multi-turn conversations.")
    print("Type '/help' for available commands or '/quit' to exit.")
    print("-"*60 + "\n")
    
    while True:
        try:
            user_input = input("You: ").strip()
            
            if user_input.lower() == '/quit':
                print("\nThank you for using BukSU Chatbot. Goodbye!")
                break
            
            if user_input.lower() == '/help':
                print_help()
                continue
            
            if user_input.lower() == '/debug':
                debug_mode = not debug_mode
                status = "ON" if debug_mode else "OFF"
                print(f"\n[Debug mode: {status}]\n")
                continue
            
            if user_input.lower() == '/context':
                context = chatbot.get_context_info()
                print_context(context)
                continue
            
            if user_input.lower() == '/reset':
                chatbot.reset_conversation()
                continue
            
            if user_input.lower() == '/retrain':
                print("\nRetraining model...")
                try:
                    stats = chatbot.classifier.train()
                    print(f"Model retrained with {stats['num_examples']} examples across {stats['num_intents']} intents.\n")
                except Exception as e:
                    print(f"Error retraining: {e}\n")
                continue
            
            if not user_input:
                continue
            
            if debug_mode:
                result = chatbot.get_response_with_debug(user_input)
                print(f"\n[Intent: {result['intent']} | Confidence: {result['confidence']:.3f}]")
                print(f"[Student Type: {result['context'].get('student_type', 'unknown')} | Last Topic: {result['context'].get('last_topic', 'general')}]")
                print(f"\nBot: {result['response']}\n")
            else:
                response = chatbot.get_response(user_input)
                print(f"\nBot: {response}\n")
        
        except KeyboardInterrupt:
            print("\n\nInterrupted. Goodbye!")
            break
        except EOFError:
            print("\n\nEnd of input. Goodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}\n")


if __name__ == "__main__":
    main()

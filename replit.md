# BukSU Chatbot - Bukidnon State University Information System

## Overview
A Python-based console chatbot for Bukidnon State University (BukSU) that provides information about admissions, programs, tuition, requirements, and more. The chatbot uses scikit-learn for intent classification and supports multi-turn conversations with context tracking.

## Architecture
This chatbot uses a **custom Python NLP engine** (not the Rasa runtime) that implements:
- **Intent Classification**: TF-IDF Vectorizer + SVM Classifier
- **Context Tracking**: Custom ConversationContext class with slot-based memory
- **Response Selection**: JSON-based responses with context-aware variations

The YAML files follow Rasa-like naming conventions for familiarity but are processed by the custom Python engine.

## Project Structure
```
├── main.py                 # Console chatbot interface with multi-turn support
├── data/
│   ├── nlu.yml            # Training data with intents and examples (680 examples)
│   ├── domain.yml         # Intents and actions definition
│   ├── stories.yml        # Reference: multi-turn conversation flows
│   ├── rules.yml          # Reference: intent-to-action mapping
│   ├── config.yml         # Training pipeline configuration
│   └── responses.json     # Response templates with context variations
├── actions/
│   ├── __init__.py
│   └── actions.py         # ActionReplyFromJson class with context handling
├── engine/
│   ├── __init__.py
│   └── nlp_engine.py      # Intent classifier (TF-IDF + SVM)
└── models/
    └── intent_classifier.pkl  # Trained model (generated)
```

## Supported Intents (15 intents)
1. **greet** - Greeting messages
2. **goodbye** - Farewell messages
3. **ask_requirements_freshmen** - Freshmen admission requirements
4. **ask_requirements_transferee** - Transferee admission requirements
5. **ask_tuition_fee** - Tuition and fees information
6. **ask_program_offered** - Available programs/courses
7. **ask_admission_start** - Admission schedule
8. **ask_admission_process** - How to apply
9. **ask_school_location** - Campus location
10. **ask_contact** - Contact information
11. **affirm** - Affirmative responses (yes, ok, etc.)
12. **deny** - Negative responses (no, nope, etc.)
13. **ask_followup** - Follow-up questions
14. **thank_you** - Thank you messages
15. **out_of_scope** - Unrelated questions

## Multi-turn Conversation Features
The `ConversationContext` class in actions.py manages:
- **student_type**: Tracks if user is freshmen or transferee
- **last_topic**: Remembers the last discussed topic
- **conversation_history**: Stores last 10 interactions

Context-aware behavior:
- When a user asks about freshmen requirements, `student_type` is set to "freshmen"
- Subsequent tuition questions receive context-aware responses mentioning freshmen-specific info
- Follow-up questions reference the user's student type

## How to Run
```bash
python main.py
```

## Console Commands
- `/help` - Show available commands
- `/debug` - Toggle debug mode (shows intent, confidence, context)
- `/context` - Show current conversation context
- `/reset` - Reset conversation context
- `/retrain` - Retrain the model from NLU data
- `/quit` - Exit the chatbot

## Technical Details
- **NLP Engine**: TF-IDF Vectorizer + SVM Classifier (scikit-learn)
- **Training Data**: 680 examples across 15 intents
- **Confidence Threshold**: 0.3 (below triggers out_of_scope)
- **Dependencies**: scikit-learn, PyYAML, numpy
- **Context System**: Custom Python class tracking slots and history

## Recent Changes
- **December 2024**: Multi-turn conversation support
  - Added 4 new intents (affirm, deny, ask_followup, thank_you)
  - Expanded training examples to 30-50 per intent with slang/typos
  - Added ConversationContext class for slot management
  - Context-aware responses based on student type
  - Conversation history tracking (last 10 interactions)

## User Preferences
- Console-only interface (no UI)
- Python-only implementation
- Rasa-like file structure for familiarity
- JSON-based responses for flexibility
- Multi-turn conversation support with context awareness

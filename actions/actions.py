import json
import random
import os
from typing import Optional, Dict, Any, List, Text

from rasa_sdk import Action, Tracker
from rasa_sdk.executor import CollectingDispatcher

# -------------------------
# Helper class for conversation context
# -------------------------
class ConversationContext:
    """Manages conversation context and slots for multi-turn conversations."""

    def __init__(self):
        self.slots = {
            'student_type': 'unknown',
            'last_topic': 'general',
            'program_interest': None,
            'conversation_started': False,
            'conversation_history': []
        }

    def set_slot(self, slot_name: str, value: Any) -> None:
        self.slots[slot_name] = value

    def get_slot(self, slot_name: str) -> Any:
        return self.slots.get(slot_name)

    def reset(self) -> None:
        self.slots = {
            'student_type': 'unknown',
            'last_topic': 'general',
            'program_interest': None,
            'conversation_started': False,
            'conversation_history': []
        }

    def add_to_history(self, intent: str, user_message: str) -> None:
        self.slots['conversation_history'].append({
            'intent': intent,
            'message': user_message
        })
        if len(self.slots['conversation_history']) > 10:
            self.slots['conversation_history'] = self.slots['conversation_history'][-10:]

    def get_history(self) -> List[Dict]:
        return self.slots['conversation_history']

# -------------------------
# Helper class to load responses from multiple JSON files
# -------------------------
class ActionReplyFromJsonHelper:
    """Loads responses from multiple JSON files and provides context-aware replies."""

    def __init__(self, responses_paths: Optional[list] = None):
        """
        responses_paths: list of paths to JSON files.
        If None, defaults to ['responses.json', 'ICTdata.json', 'buksuMedical.json'] in the data folder.
        """
        if responses_paths is None:
            current_dir = os.path.dirname(os.path.abspath(__file__))
            parent_dir = os.path.dirname(current_dir)
            self.responses_paths = [
                os.path.join(parent_dir, 'data', 'responses.json'),
                os.path.join(parent_dir, 'data', 'ICTdata.json'),
                os.path.join(parent_dir, 'data', 'buksuMedical.json')
            ]
        else:
            self.responses_paths = responses_paths

        self.responses = self._load_multiple_responses()
        self.context = ConversationContext()

        self.intent_to_topic = {
            'ask_requirements_freshmen': 'requirements',
            'ask_requirements_transferee': 'requirements',
            'ask_tuition_fee': 'tuition',
            'ask_program_offered': 'programs',
            'ask_admission_start': 'admission_schedule',
            'ask_admission_process': 'admission_process',
            'ask_school_location': 'location',
            'ask_contact': 'contact',
            'greet': 'general',
            'goodbye': 'general'
        }

    def _load_multiple_responses(self) -> dict:
        """Load and merge multiple JSON files into a single dictionary."""
        merged_responses = {}
        for path in self.responses_paths:
            if not os.path.exists(path):
                print(f"Warning: {path} does not exist.")
                continue
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    merged_responses.update(data)
            except json.JSONDecodeError as e:
                print(f"Error: Invalid JSON in {path} - {e}")
        return merged_responses

    def get_response(self, intent: str, pick_random: bool = True, user_message: str = "") -> str:
        if not self.responses:
            return "I'm sorry, I'm having trouble accessing my responses."

        self.context.add_to_history(intent, user_message)

        if intent in self.intent_to_topic:
            self.context.set_slot('last_topic', self.intent_to_topic[intent])

        if intent == 'greet':
            self.context.set_slot('conversation_started', True)

        response_key = self._get_context_aware_key(intent)

        if response_key not in self.responses:
            response_key = intent

        if response_key not in self.responses:
            return self._get_fallback_response()

        response_list = self.responses[response_key]
        return self._select_response(response_list, pick_random)

    def _get_context_aware_key(self, intent: str) -> str:
        student_type = self.context.get_slot('student_type')

        if intent == 'ask_tuition_fee' and student_type == 'freshmen':
            if 'context_tuition_freshmen' in self.responses:
                return 'context_tuition_freshmen'

        if intent == 'ask_tuition_fee' and student_type == 'transferee':
            if 'context_tuition_transferee' in self.responses:
                return 'context_tuition_transferee'

        if intent == 'ask_followup':
            if student_type == 'freshmen' and 'ask_followup_freshmen' in self.responses:
                return 'ask_followup_freshmen'
            elif student_type == 'transferee' and 'ask_followup_transferee' in self.responses:
                return 'ask_followup_transferee'

        return intent

    def _select_response(self, response_list: Any, pick_random: bool) -> str:
        if isinstance(response_list, list):
            if len(response_list) == 0:
                return "I'm sorry, I don't have a response for that yet."
            return random.choice(response_list) if pick_random else response_list[0]
        elif isinstance(response_list, str):
            return response_list
        else:
            return "I'm sorry, there was an error processing the response."

    def _get_fallback_response(self) -> str:
        if 'default_fallback' in self.responses:
            return self._select_response(self.responses['default_fallback'], True)
        return "I'm not sure how to respond. Could you rephrase your question?"

    # Additional helpers
    def set_student_type(self, student_type: str) -> None:
        self.context.set_slot('student_type', student_type)

    def get_student_type(self) -> str:
        return self.context.get_slot('student_type')

    def reset_context(self) -> None:
        self.context.reset()

# -------------------------
# Rasa Action Wrappers
# -------------------------
class ActionReplyFromJson(Action):
    """Rasa action wrapper for your helper class."""

    def __init__(self):
        self.helper = ActionReplyFromJsonHelper()

    def name(self) -> str:
        return "action_reply_from_json"

    async def run(self, dispatcher: CollectingDispatcher, tracker: Tracker, domain: dict):
        intent = tracker.latest_message['intent'].get('name')
        user_msg = tracker.latest_message.get('text', '')

        response = self.helper.get_response(intent, user_message=user_msg)

        dispatcher.utter_message(text=response)
        return []

class ActionSetStudentTypeFreshmen(Action):
    """Set student type to freshmen."""

    def __init__(self):
        self.helper = ActionReplyFromJsonHelper()

    def name(self) -> str:
        return "action_set_student_type_freshmen"

    async def run(self, dispatcher: CollectingDispatcher, tracker: Tracker, domain: dict):
        self.helper.set_student_type('freshmen')
        dispatcher.utter_message(text="Student type set to freshmen.")
        return []

class ActionSetStudentTypeTransferee(Action):
    """Set student type to transferee."""

    def __init__(self):
        self.helper = ActionReplyFromJsonHelper()

    def name(self) -> str:
        return "action_set_student_type_transferee"

    async def run(self, dispatcher: CollectingDispatcher, tracker: Tracker, domain: dict):
        self.helper.set_student_type('transferee')
        dispatcher.utter_message(text="Student type set to transferee.")
        return []
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import spacy
from spacy.matcher import Matcher

WORD_NUMBERS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}

KNOWN_VARIANTS = {
    "ro", "normal", "cold", "hot", "warm", "iced", "sparkling", "still",
    "black", "green", "masala", "herbal", "espresso", "milk",
    "orange", "apple", "mango", "usb-c", "lightning", "wireless",
    "phillips", "flathead", "ruled", "blank", "standard",
}

KNOWN_DEVICES = [
    "air conditioner", "coffee maker", "garage door", "front door",
    "lights", "light", "lamp", "fan", "ac", "tv", "television",
    "speaker", "speakers", "volume", "door", "thermostat", "heater",
    "blinds", "curtains", "camera", "microwave", "washing machine",
]

KNOWN_ACTIONS = [
    "turn on", "turn off", "switch on", "switch off", "power on", "power off",
    "set", "dim", "brighten", "increase", "decrease", "raise", "lower",
    "mute", "unmute", "open", "close", "lock", "unlock", "start", "stop",
]


class SlotExtractor:
    """Rule-based and entity-based slot extractor powered by spaCy."""

    def __init__(
        self,
        spacy_model: str = "en_core_web_sm",
        known_locations: Optional[List[str]] = None,
        known_items: Optional[List[str]] = None,
    ) -> None:
        try:
            self.nlp = spacy.load(spacy_model)
        except OSError:
            # Fallback to blank English tokenizer if model is not downloaded yet
            self.nlp = spacy.blank("en")

        self.known_locations = sorted(
            set((known_locations or []) + [
                "kitchen", "bedroom", "living room", "bathroom", "front door",
                "garage", "garden", "conference room", "charging dock", "office",
                "desk", "lab", "hallway", "corridor", "table", "base",
            ]),
            key=len,
            reverse=True,
        )
        self.known_items = sorted(
            set((known_items or []) + [
                "water", "coffee", "tea", "juice", "medicine", "charger",
                "parcel", "keys", "screwdriver", "notebook", "folder", "food", "snack",
            ]),
            key=len,
            reverse=True,
        )

        self.matcher = Matcher(self.nlp.vocab)
        self._register_patterns()

    def _register_patterns(self) -> None:
        self.matcher.add("URGENT", [
            [{"LOWER": {"IN": ["urgent", "urgently", "immediately", "asap", "emergency"]}}],
            [{"LOWER": "right"}, {"LOWER": "now"}],
        ])
        self.matcher.add("SPEED_SLOW", [
            [{"LOWER": {"IN": ["slow", "slowly", "carefully", "gently"]}}],
        ])
        self.matcher.add("SPEED_FAST", [
            [{"LOWER": {"IN": ["fast", "quickly", "rapidly", "hurry"]}}],
        ])

    def extract(self, text: str, bucket: str) -> Tuple[Dict[str, Any], float]:
        t0 = time.perf_counter()
        doc = self.nlp(text or "")
        lowered = (text or "").lower().strip()

        handlers = {
            "fetch_deliver": self._extract_fetch_deliver,
            "navigate_move": self._extract_navigate_move,
            "information_query": self._extract_information_query,
            "device_control": self._extract_device_control,
            "reminder_schedule": self._extract_reminder_schedule,
            "communication": self._extract_communication,
            "status_monitor": self._extract_status_monitor,
        }
        handler = handlers.get(bucket)
        slots = handler(doc, lowered) if handler else {}
        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        return slots, elapsed

    def _find_location(self, text: str) -> Optional[str]:
        for loc in self.known_locations:
            if re.search(rf"\b{re.escape(loc)}\b", text):
                return loc.replace(" ", "_")
        return None

    def _extract_priority_deadline(self, doc, lowered: str) -> Tuple[str, Optional[str]]:
        matches = self.matcher(doc)
        priority = "normal"
        deadline = None
        for match_id, _, _ in matches:
            label = self.nlp.vocab.strings[match_id]
            if label == "URGENT":
                priority = "high"
                deadline = "immediately"

        m_time = re.search(
            r"\b(by\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)?|in\s+\d+\s*(?:minutes?|mins?|hours?|hrs?)|right now|today|tomorrow|tonight)\b",
            lowered,
        )
        if m_time:
            deadline = m_time.group(1).strip()
        return priority, deadline

    def _extract_fetch_deliver(self, doc, lowered: str) -> Dict[str, Any]:
        slots: Dict[str, Any] = {}
        priority, deadline = self._extract_priority_deadline(doc, lowered)
        slots["priority"] = priority
        if deadline:
            slots["deadline"] = deadline

        # Messy phrasing shortcuts
        if re.search(r"\bthirsty\b", lowered):
            slots["item"] = "water"
        elif re.search(r"\b(hungry|something to eat)\b", lowered):
            slots["item"] = "food"

        # Quantity
        qty = None
        for token in doc:
            if token.like_num or token.ent_type_ == "CARDINAL":
                if token.text.isdigit():
                    qty = int(token.text)
                    break
                if token.lower_ in WORD_NUMBERS:
                    qty = WORD_NUMBERS[token.lower_]
                    break
        if qty is not None:
            slots["quantity"] = qty

        # Source & destination via prepositions
        m_from = re.search(r"\bfrom\s+(?:the\s+)?([a-z0-9\s]+?)(?:\s+(?:to|by|before|for|right now)\b|$)", lowered)
        if m_from:
            loc = self._find_location(m_from.group(1))
            slots["source"] = loc or m_from.group(1).strip().replace(" ", "_")

        m_to = re.search(r"\bto\s+(?:the\s+)?([a-z0-9\s]+?)(?:\s+(?:from|by|before|right now)\b|$)", lowered)
        if m_to:
            cand = m_to.group(1).strip()
            if not re.match(r"^(eat|drink)\b", cand):
                loc = self._find_location(cand)
                slots["destination"] = loc or cand.replace(" ", "_")

        # Item detection
        if "item" not in slots:
            for item in self.known_items:
                if re.search(rf"\b{re.escape(item)}s?\b", lowered):
                    slots["item"] = item
                    break

        if "item" not in slots:
            # Fallback: first noun chunk that isn't a pronoun or location
            for chunk in doc.noun_chunks:
                head = chunk.root.lemma_.lower()
                if head in {"me", "i", "you", "peaches", "glass", "bottle", "cup"}:
                    continue
                if self._find_location(chunk.text.lower()):
                    continue
                slots["item"] = head
                break

        # Variant detection
        for var in KNOWN_VARIANTS:
            if re.search(rf"\b{re.escape(var)}\b", lowered):
                slots["variant"] = var
                break

        return slots

    def _extract_navigate_move(self, doc, lowered: str) -> Dict[str, Any]:
        slots: Dict[str, Any] = {}
        _, deadline = self._extract_priority_deadline(doc, lowered)
        if deadline:
            slots["deadline"] = deadline

        if "come here" in lowered:
            slots["destination"] = "speaker_location"
        elif "follow me" in lowered:
            slots["destination"] = "follow_speaker"
        else:
            m_to = re.search(r"\b(?:to|toward|towards|into)\s+(?:the\s+)?([a-z0-9\s]+?)(?:\s+(?:via|by|slowly|fast|quickly|immediately|right now)\b|$)", lowered)
            if m_to:
                cand = m_to.group(1).strip()
                slots["destination"] = self._find_location(cand) or cand.replace(" ", "_")
            else:
                loc = self._find_location(lowered)
                if loc:
                    slots["destination"] = loc

        # Route preference
        m_via = re.search(r"\bvia\s+(?:the\s+)?([a-z0-9\s]+?)(?:\s+(?:slowly|fast|quickly)\b|$)", lowered)
        if m_via:
            slots["route_preference"] = f"via_{m_via.group(1).strip().replace(' ', '_')}"
        elif "scenic" in lowered:
            slots["route_preference"] = "scenic"
        elif "fastest" in lowered:
            slots["route_preference"] = "fastest"

        # Speed
        for match_id, _, _ in self.matcher(doc):
            label = self.nlp.vocab.strings[match_id]
            if label == "SPEED_SLOW":
                slots["speed"] = "slow"
            elif label == "SPEED_FAST":
                slots["speed"] = "fast"

        return slots

    def _extract_information_query(self, doc, lowered: str) -> Dict[str, Any]:
        slots: Dict[str, Any] = {}

        # Time scope
        m_scope = re.search(r"\b(today|tomorrow|yesterday|tonight|this week|next week|current|now|friday|monday|tuesday|wednesday|thursday|saturday|sunday)\b", lowered)
        if m_scope:
            slots["time_scope"] = m_scope.group(1)

        # Target entity
        for ent in doc.ents:
            if ent.label_ in {"GPE", "ORG", "PERSON", "LOC"}:
                slots["target"] = ent.text
                break
        if "target" not in slots:
            m_target = re.search(r"\b(?:of|for|in|is)\s+(?:the\s+|my\s+)?([a-z0-9\s]+?)(?:\s+(?:today|tomorrow|briefly|now)\b|[?]|$)", lowered)
            if m_target and len(m_target.group(1).split()) <= 4:
                cand = m_target.group(1).strip()
                if cand not in {"weather", "time", "temperature"}:
                    slots["target"] = cand

        # Topic
        cleaned_topic = re.sub(
            r"^(?:what is|what's|who is|where is|tell me about|tell me|explain|check|how far is|how many)\s+(?:the\s+|a\s+|an\s+)?",
            "",
            lowered,
        ).strip(" ?.")
        if cleaned_topic:
            slots["topic"] = cleaned_topic

        return slots

    def _extract_device_control(self, doc, lowered: str) -> Dict[str, Any]:
        slots: Dict[str, Any] = {}

        for act in KNOWN_ACTIONS:
            if re.search(rf"\b{re.escape(act)}\b", lowered):
                slots["action"] = act.replace(" ", "_")
                break

        for dev in KNOWN_DEVICES:
            if re.search(rf"\b{re.escape(dev)}\b", lowered):
                slots["device"] = dev.replace(" ", "_")
                break

        m_val = re.search(r"\b(\d+(?:\.\d+)?\s*(?:%|percent|degrees?|°c|°f|level)?)\b", lowered)
        if m_val:
            slots["value"] = m_val.group(1).strip()

        loc = self._find_location(lowered)
        if loc:
            slots["location"] = loc

        return slots

    def _extract_reminder_schedule(self, doc, lowered: str) -> Dict[str, Any]:
        slots: Dict[str, Any] = {}

        # Repeat
        m_rep = re.search(r"\b(every\s+(?:day|weekday|weekend|morning|evening|night|sunday|monday|tuesday|wednesday|thursday|friday|saturday)|daily|weekly|hourly)\b", lowered)
        if m_rep:
            slots["repeat"] = m_rep.group(1).strip()

        # Time
        m_time = re.search(
            r"\b((?:at|for|in)\s+\d{1,2}(?::\d{2})?\s*(?:am|pm|minutes?|mins?|hours?|hrs?)?|(?:tomorrow|tonight|today)\s+(?:at\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)?)?)\b",
            lowered,
        )
        if m_time:
            slots["time"] = m_time.group(1).strip()
        else:
            for ent in doc.ents:
                if ent.label_ in {"TIME", "DATE"}:
                    slots["time"] = ent.text
                    break

        # Task
        task_text = lowered
        task_text = re.sub(r"^(?:remind me to|add a reminder to|set an alarm|set a timer|schedule|don't let me forget to|wake me up)\s*", "", task_text)
        if slots.get("time"):
            task_text = task_text.replace(slots["time"], "")
        if slots.get("repeat"):
            task_text = task_text.replace(slots["repeat"], "")
        task_text = re.sub(r"\s+", " ", task_text).strip(" ,.")
        if task_text:
            slots["task"] = task_text
        elif "alarm" in lowered:
            slots["task"] = "alarm"
        elif "timer" in lowered:
            slots["task"] = "timer"
        elif "wake me" in lowered:
            slots["task"] = "wake up"

        return slots

    def _extract_communication(self, doc, lowered: str) -> Dict[str, Any]:
        slots: Dict[str, Any] = {}

        # Channel
        for ch in ["whatsapp", "sms", "email", "slack", "call"]:
            if re.search(rf"\b{ch}\b", lowered):
                slots["channel"] = ch
                break

        # Recipient via PERSON entity or preposition
        for ent in doc.ents:
            if ent.label_ == "PERSON":
                slots["recipient"] = ent.text
                break

        if "recipient" not in slots:
            m_rec = re.search(
                r"\b(?:to|call|text|message|tell|notify)\s+(?:the\s+)?([a-z\.]+(?:\s+[a-z\.]+)?)(?:\s+(?:that|saying|on|:)\b|$)",
                lowered,
            )
            if m_rec:
                cand = m_rec.group(1).strip()
                if cand not in {"a", "an", "the", "message", "sms", "email"}:
                    slots["recipient"] = cand

        # Message
        m_msg = re.search(r"(?:\bthat\b|\bsaying\b|:)\s*(.+)$", lowered)
        if m_msg:
            slots["message"] = m_msg.group(1).strip()
        elif "recipient" in slots:
            # Check if there is trailing text after recipient
            rec = re.escape(slots["recipient"].lower())
            m_after = re.search(rf"\b{rec}\b\s+(?:on\s+\w+\s+)?(.+)$", lowered)
            if m_after:
                slots["message"] = m_after.group(1).strip()

        return slots

    def _extract_status_monitor(self, doc, lowered: str) -> Dict[str, Any]:
        slots: Dict[str, Any] = {}

        for act in ["alert", "warn", "notify", "ping"]:
            if re.search(rf"\b{act}\b", lowered):
                slots["action"] = act
                break

        m_thresh = re.search(
            r"\b((?:below|under|above|over|exceeds|drops below|greater than|less than)\s+\d+(?:\.\d+)?\s*(?:%|percent|degrees?|ms|°c|°f)?|full|motion|detected|finishes)\b",
            lowered,
        )
        if m_thresh:
            slots["threshold"] = m_thresh.group(1).strip()

        m_watch = re.search(
            r"\b(?:monitor|watch|keep an eye on|track|if|when)\s+(?:the\s+)?([a-z0-9\s]+?)(?:\s+(?:drops|below|under|above|over|exceeds|is|for|and)\b|$)",
            lowered,
        )
        if m_watch:
            slots["what_to_watch"] = m_watch.group(1).strip()

        return slots

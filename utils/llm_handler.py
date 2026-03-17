"""
llm_handler.py
--------------
LLM integration for sign language sentence construction.
Supports Google Gemini (primary) and OpenAI GPT (fallback).
"""

import os
from typing import List, Optional
from dotenv import load_dotenv

load_dotenv()


class LLMHandler:
    """
    Handles LLM API calls for:
    1. Constructing sentences from detected sign letters/words
    2. Correcting and completing partial sign sequences
    3. Providing context-aware translations
    """

    def __init__(self, provider: str = "gemini"):
        """
        Args:
            provider: "gemini" or "openai"
        """
        self.provider = provider
        self._client = None
        self._setup_client()

    def _setup_client(self):
        """Initialize LLM client based on provider."""
        if self.provider == "gemini":
            try:
                import google.generativeai as genai
                api_key = os.getenv("GEMINI_API_KEY")
                if not api_key:
                    raise ValueError("GEMINI_API_KEY not found in .env file")
                genai.configure(api_key=api_key)
                self._client = genai.GenerativeModel("gemini-pro")
                print("[LLM] Gemini client initialized successfully.")
            except Exception as e:
                print(f"[LLM] Gemini setup failed: {e}")
                self._client = None

        elif self.provider == "openai":
            try:
                from openai import OpenAI
                api_key = os.getenv("OPENAI_API_KEY")
                if not api_key:
                    raise ValueError("OPENAI_API_KEY not found in .env file")
                self._client = OpenAI(api_key=api_key)
                print("[LLM] OpenAI client initialized successfully.")
            except Exception as e:
                print(f"[LLM] OpenAI setup failed: {e}")
                self._client = None

    def build_sentence(self, detected_signs: List[str]) -> str:
        """
        Take a list of detected signs (letters/words) and construct
        a grammatically correct sentence using the LLM.

        Args:
            detected_signs: e.g. ["H", "E", "L", "L", "O"] or ["HELLO", "HOW", "ARE", "YOU"]

        Returns:
            LLM-generated sentence string
        """
        if not detected_signs:
            return "No signs detected yet."

        signs_text = " ".join(detected_signs)

        prompt = f"""You are an ASL (American Sign Language) interpreter assistant.

The following signs/letters were detected from a sign language recognition system:
{signs_text}

Your task:
1. Interpret these signs as a meaningful English sentence or phrase.
2. Fix any obvious recognition errors (e.g., similar-looking letters).
3. Return ONLY the interpreted sentence — no explanation, no extra text.

If it looks like individual letters, spell them out as a word first, then interpret.
If it's already words, construct a natural sentence.

Interpreted sentence:"""

        return self._call_llm(prompt)

    def correct_word(self, partial_letters: List[str]) -> str:
        """
        Autocomplete or correct a partially spelled word.

        Args:
            partial_letters: e.g. ["H", "E", "L"]

        Returns:
            Most likely complete word
        """
        letters = "".join(partial_letters)
        prompt = f"""Given these ASL-detected letters: "{letters}"
What is the most likely English word being spelled?
Return ONLY the word, nothing else."""

        return self._call_llm(prompt)

    def provide_context(self, sentence: str, context: str = "general") -> str:
        """
        Enhance a sentence with contextual meaning.

        Args:
            sentence: Detected sentence
            context: "medical", "emergency", "general", "education"

        Returns:
            Enhanced interpretation
        """
        prompt = f"""An ASL user signed the following: "{sentence}"
Context: {context}

Provide a clear, natural English interpretation suitable for a {context} setting.
Return ONLY the interpreted sentence."""

        return self._call_llm(prompt)

    def _call_llm(self, prompt: str) -> str:
        """
        Internal method to call the configured LLM provider.

        Args:
            prompt: Full prompt string

        Returns:
            LLM response text
        """
        if self._client is None:
            return self._fallback_response(prompt)

        try:
            if self.provider == "gemini":
                response = self._client.generate_content(prompt)
                return response.text.strip()

            elif self.provider == "openai":
                response = self._client.chat.completions.create(
                    model="gpt-3.5-turbo",
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=150,
                    temperature=0.3
                )
                return response.choices[0].message.content.strip()

        except Exception as e:
            print(f"[LLM] API call failed: {e}")
            return self._fallback_response(prompt)

    def _fallback_response(self, prompt: str) -> str:
        """
        Simple rule-based fallback when LLM is unavailable.
        Used for offline/demo mode.
        """
        # Extract signs from prompt context (basic fallback)
        return "LLM unavailable. Please check your API key in the .env file."

    def is_available(self) -> bool:
        """Check if LLM client is ready."""
        return self._client is not None

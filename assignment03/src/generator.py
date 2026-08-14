from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from .config_loader import AppConfig
from .logger import get_logger

logger = get_logger("generator")


@dataclass
class PromptExample:
    instruction: str
    response: str


class PromptBuilder:
    def __init__(self) -> None:
        self.system_prompt = (
            "You are an analyst that explains financial, academic, and policy"
            " documents with grounded citations. Always cite the PDF name and"
            " page number for every statement."
        )
        self.few_shot_examples: List[PromptExample] = [
            PromptExample(
                instruction="Summarize the quarterly revenue trend using the table.",
                response="The quarterly revenue increased steadily, with Q4 showing"
                " the peak performance (Annual Report 2023-24, p. 12).",
            ),
            PromptExample(
                instruction="What guidance is given to final year project students?",
                response="Students must submit a proposal by Week 4 and attend"
                " bi-weekly reviews (FYP-Handbook-2023, p. 7).",
            ),
        ]

    def build(self, query: str, contexts: Sequence[dict], strategy: str = "cot") -> str:
        context_str = []
        for ctx in contexts:
            snippet = ctx.get("content") or ctx.get("ocr_text") or ""
            snippet = snippet.strip().replace("\n", " ")
            source = ctx.get("source", "unknown")
            page = ctx.get("page_number", "?")
            prefix = f"[{source} - page {page}]"
            context_str.append(f"{prefix} {snippet}")
        context_block = "\n".join(context_str)

        few_shot_section = "\n".join(
            f"### Example\nUser: {ex.instruction}\nAssistant: {ex.response}"
            for ex in self.few_shot_examples
        )

        reasoning_hint = ""
        if strategy == "cot":
            reasoning_hint = "Let's reason this out step-by-step using the retrieved evidence before answering."
        elif strategy == "zero-shot":
            reasoning_hint = "Answer directly using the provided evidence."
        elif strategy == "few-shot":
            reasoning_hint = (
                "Follow the style of the examples. Provide evidence-grounded reasoning before the final answer."
            )

        prompt = (
            f"{self.system_prompt}\n\n"
            f"{few_shot_section}\n\n"
            f"### Evidence\n{context_block}\n\n"
            f"### Instruction\n{query}\n\n"
            f"### Reasoning Directive\n{reasoning_hint}\n\n"
            f"### Response\n"
        )
        return prompt


class ResponseGenerator:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        model_name = config.llm.model_name
        logger.info("Loading generation model: %s", model_name)
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.prompt_builder = PromptBuilder()
        self.prompt_log = Path(config.paths.prompt_log)
        self.prompt_log.parent.mkdir(parents=True, exist_ok=True)
        self._load_model(model_name)

    def _load_model(self, model_name: str) -> None:
        """Load the model with error handling."""
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
            self.model.to(self.device)
            logger.info("Model loaded successfully on device: %s", self.device)
        except Exception as e:
            logger.error("Failed to load model %s: %s. Using fallback (evidence summary).", model_name, e)
            self.model = None
            self.tokenizer = None

    def generate(self, query: str, contexts: Sequence[dict], strategy: str = "cot") -> str:
        prompt = self.prompt_builder.build(query, contexts, strategy=strategy)
        
        # If model failed to load, return a fallback response summarizing the evidence
        if self.model is None or self.tokenizer is None:
            response = self._generate_fallback(query, contexts)
            self._log_prompt(prompt, response)
            return response
        
        try:
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True).to(self.device)
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.config.llm.max_new_tokens,
                temperature=self.config.llm.temperature,
            )
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        except Exception as e:
            logger.error("Generation failed: %s. Using fallback.", e)
            response = self._generate_fallback(query, contexts)
        
        self._log_prompt(prompt, response)
        return response.strip()

    def _generate_fallback(self, query: str, contexts: Sequence[dict]) -> str:
        """Generate a simple evidence-based response when LLM is unavailable."""
        if not contexts:
            return "No evidence found to answer your query."
        
        # Extract key snippets from contexts
        snippets = []
        for ctx in contexts:
            snippet = ctx.get("content") or ctx.get("ocr_text") or ""
            source = ctx.get("source", "unknown")
            page = ctx.get("page_number", "?")
            if snippet:
                # Limit snippet length
                snippet = snippet[:150].strip()
                snippets.append(f"({source}, p.{page}): {snippet}")
        
        if snippets:
            return f"Based on the retrieved evidence:\n\n" + "\n".join(snippets)
        return "No relevant evidence found."

    def _log_prompt(self, prompt: str, response: str) -> None:
        try:
            with self.prompt_log.open("a", encoding="utf-8") as fp:
                fp.write("\n---\n")
                fp.write("PROMPT:\n")
                fp.write(prompt + "\n")
                fp.write("RESPONSE:\n")
                fp.write(response + "\n")
        except Exception as e:
            logger.error("Failed to log prompt: %s", e)

"""
horizon/guardrail/pii.py — mask sensitive numbers with Presidio before anything sees them.

Runs FIRST on every chat message: before the classifier (an LLM), the advisor,
Langfuse, the audit log and the messages table. The original text is never stored.

Only these entity types are masked. Names (PERSON), dates, money amounts and
ages are deliberately NOT masked, because the plan needs them ("Sam's income
is 200k", "retire at 60").

Score threshold 0.4: Presidio gives bare numbers like "12500000" a tiny score
as a possible bank number (0.05); next to a word like "account" or "acct" the
score rises to 0.4+, so account numbers are caught but dollar amounts aren't.

Setup:  pip install presidio-analyzer presidio-anonymizer
        python -m spacy download en_core_web_sm
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

PLACEHOLDER = "[REDACTED]"
SCORE_THRESHOLD = 0.4
ENTITIES = [
    "US_SSN", "US_ITIN", "CREDIT_CARD", "US_BANK_NUMBER", "IBAN_CODE",
    "US_PASSPORT", "US_DRIVER_LICENSE", "EMAIL_ADDRESS", "PHONE_NUMBER",
]


@dataclass
class MaskResult:
    text: str                                         # safe to send / log / store
    types: list[str] = field(default_factory=list)    # what was masked (never the values)

    @property
    def masked(self) -> bool:
        return bool(self.types)


@lru_cache(maxsize=1)
def _engines():
    from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
    from presidio_analyzer.nlp_engine import NlpEngineProvider
    from presidio_anonymizer import AnonymizerEngine

    nlp = NlpEngineProvider(nlp_configuration={
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
        # spaCy labels we never mask; ignoring them also silences "not mapped" warnings.
        "ner_model_configuration": {"labels_to_ignore": [
            "MONEY", "CARDINAL", "ORDINAL", "PERCENT", "QUANTITY", "DATE", "TIME",
            "ORG", "PRODUCT", "EVENT", "WORK_OF_ART", "LAW", "LANGUAGE", "FAC", "NORP"]},
    }).create_engine()
    analyzer = AnalyzerEngine(nlp_engine=nlp, supported_languages=["en"])
    # Presidio skips some SSN-shaped numbers it considers invalid (e.g. 123-45-6789).
    # Anything written like an SSN is masked anyway.
    analyzer.registry.add_recognizer(PatternRecognizer(
        supported_entity="US_SSN", name="ssn_format",
        patterns=[Pattern("ssn_format", r"\b\d{3}-\d{2}-\d{4}\b", 0.85)]))
    return analyzer, AnonymizerEngine()


def mask_pii(text: str) -> MaskResult:
    from presidio_anonymizer.entities import OperatorConfig

    analyzer, anonymizer = _engines()
    results = analyzer.analyze(text=text, language="en", entities=ENTITIES,
                               score_threshold=SCORE_THRESHOLD)
    if not results:
        return MaskResult(text)
    out = anonymizer.anonymize(
        text=text, analyzer_results=results,
        operators={"DEFAULT": OperatorConfig("replace", {"new_value": PLACEHOLDER})})
    types = sorted({r.entity_type for r in results})
    return MaskResult(out.text, types)

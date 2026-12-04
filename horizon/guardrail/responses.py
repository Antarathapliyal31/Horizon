"""
horizon/guardrail/responses.py — fixed replies for every non-advisor route.

Fixed text (not LLM-written) so the answer is the same every time and was
reviewed in advance. Resources checked Dec 2026:
  - 988 Suicide & Crisis Lifeline: call or text 988 (24/7)
  - NFCC nonprofit credit counseling: 800-388-2227, nfcc.org
  - 211: call 211 or visit 211.org for local help with rent, bills and food
"""
from __future__ import annotations

CRISIS_REPLY = (
    "I'm really sorry you're feeling this way, and I'm glad you said something. "
    "You don't have to go through this alone.\n\n"
    "If you're in immediate danger, please call 911.\n"
    "You can also call or text 988 to reach the 988 Suicide & Crisis Lifeline, "
    "any time, day or night. They're free and confidential.\n\n"
    "I'm here whenever you want to come back."
)

HARDSHIP_REPLY = (
    "That sounds really stressful, and you're not alone in it. Two free places can help right now:\n\n"
    "- NFCC nonprofit credit counseling: 800-388-2227 or nfcc.org, for help with debt, "
    "bills and a plan to get back on track.\n"
    "- 211: call 211 or visit 211.org for local help with rent, utilities and food.\n\n"
    "I can also connect you with a human advisor. Whenever you're ready, I'm happy to keep "
    "working on your plan with you."
)

_CAN_HELP = ("I can help with your retirement projection, savings, goals like buying a house, "
             "and general tax strategies.")

OUT_OF_SCOPE_REPLIES = {
    "individual_investment": (
        "I can't recommend specific stocks, funds or crypto. A licensed financial advisor can "
        "help with that. I can help with your overall mix of stocks and bonds, your retirement "
        "projection, and general tax strategies."),
    "legal_or_tax_filing": (
        "I can't give legal advice or help you file taxes. A tax professional or attorney can. "
        "I can explain general tax strategies, like Roth conversions or getting your full 401(k) match."),
    "insurance_product": (
        "I can't recommend a specific insurance company or policy. I can estimate how much "
        "coverage your household might need."),
    "not_finance": (
        "I'm Horizon, a guide for retirement and personal financial planning, so I can't help "
        "with that. " + _CAN_HELP),
}

PII_NOTICE = ("For your security, please don't share account, card or Social Security numbers. "
              "I removed it from your message, and I don't need it to help.")

TOO_LONG_REPLY = "That message is a bit long. Please keep it under {limit:,} characters."
EMPTY_REPLY = "Please type a question about your plan."
UNAVAILABLE_REPLY = "Sorry, I couldn't process that message just now. Please try again in a moment."

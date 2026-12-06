# CLAUDE.md – Horizon

Horizon is an AI financial guide for households. A logged-in user asks questions like "If we spend $60K a year in retirement, how long will our money last?" or asks for a full plan. The app answers with numbers from tested code, explains them in plain language, lists every assumption, flags gaps in the plan, and runs every answer through a compliance check before the user sees it. It is a demo for an in-person interview on Monday, Dec 7, 2026, so it must work reliably end to end on a laptop.

## Non-negotiable rules

1. The LLM never does math. Every number shown to the user comes from a Python tool.
2. Tools never take numbers from the LLM. App code loads the profile from Supabase with the logged-in user's session and passes the validated `HouseholdProfile` to the tool. The LLM only chooses which tool to call and passes what-if overrides the user actually stated.
3. Every what-if override is validated in code and must appear in the user's own message.
4. The user ID always comes from the auth session, never from chat text or LLM output.
5. Row-level security is enabled on every table, with policies that allow only rows where `user_id = auth.uid()`.
6. Never use the Supabase service role key in user-facing code. It bypasses RLS.
7. Invalid values are never saved. Every write goes through Pydantic models.
8. Assumptions (inflation, returns, Social Security haircut, IRS limits, tax brackets, income limits) live in `config/assumptions.yaml`, are never hardcoded, and are always shown to the user. Verify IRS figures for the current year before using them.
9. Monte Carlo uses a fixed random seed, so the same inputs always give the same result.
10. No specific stock or fund picks, no guaranteed returns, and tax guidance stays general.
11. Send the LLM only the fields a question needs. Never send account numbers.
12. Rent always ends in the year a house is purchased. Rent and mortgage are never counted together.
13. Never commit without asking Antara first. Never add Claude attribution (no Co-Authored-By lines or Claude session lines) to commit messages.
14. Every new table migration must run `revoke all on public.<table> from anon, authenticated;` before the `grant` line. Supabase's "grant API access automatically" setting adds broad privileges at table creation; the explicit revoke is the only reliable way to strip them down before granting exactly what is needed.
15. `horizon/db/writer.py` is not an LLM tool and must never be registered with the advisor agent. The LLM may only propose profile changes; app code validates them, the user confirms in the UI, then app code calls `save_profile()` (and the other writer functions) with `user_id` taken from the authenticated session — never from chat text or LLM output.

## Stack

- Python 3.11+
- LangGraph for the agent graph; Anthropic API (Claude) for both LLM agents
- Supabase: Postgres, Auth (email and password, two-factor turned on in settings), row-level security
- Pydantic for validation
- numpy for Monte Carlo
- Streamlit for the UI
- Langfuse for tracing
- pytest for tests

Environment variables in `.env` (and `.env` in `.gitignore`): `ANTHROPIC_API_KEY`, `SUPABASE_URL`, `SUPABASE_PUBLISHABLE_KEY`, `HORIZON_WRITER_DSN`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL`, optional `HORIZON_CLASSIFIER_MODEL`, `HORIZON_ADVISOR_MODEL` and `HORIZON_COMPLIANCE_MODEL`. Reads use the publishable key plus the logged-in user's session token, so RLS applies. All writes go through `horizon/db/writer.py` as the least-privilege `horizon_writer` role (Session pooler connection). Never print or log `HORIZON_WRITER_DSN`.

## Architecture flow

1. **Login (Supabase Auth).** The session provides `user_id`.
2. **Input guardrail (code, plus one small Haiku classifier).** Runs on every message. Masks sensitive numbers with Presidio, escapes and wraps untrusted text against prompt injection, catches out-of-scope requests, and detects financial hardship or crisis.
3. **Support route.** Crisis: a caring fixed reply with 911 and 988, nothing else. Financial hardship: a kind fixed reply with NFCC and 211, a human advisor offer, and an offer to keep planning. No projections are run.
4. **Intake check (code).** Loads the profile. New customers fill in a short step-by-step form (wizard), one page at a time; each page is validated and saved before the next. Returning customers see only the missing boxes. Then runs cross-field rules. Also handles profile updates from chat.
5. **Advisor agent (LLM).** Reads the question, chat history, and compliance feedback on a retry. Picks tools and writes the answer in a fixed format.
6. **Finance tools (code).** All math lives here.
7. **Compliance agent (code and LLM).** Pass, retry with feedback (max 2), or send to the safe fallback.
8. **Safe fallback.** Trim and recheck, or a safe message with a human handoff.
9. **Answer to the user.**
10. **Audit log and Langfuse traces** on every step.

## Data model (Supabase)

Every table has `user_id uuid references auth.users` and RLS enabled.

- `households`: `id`, `user_id`, `profile jsonb`, `updated_at`
- `audit_log`: `id`, `user_id`, `thread_id`, `created_at`, `question`, `guardrail_result`, `tools_called jsonb` (name, inputs, outputs), `compliance_decision`, `compliance_feedback`, `retries`, `final_answer`, `seed`, `assumptions_version`, `model`, `langfuse_trace_id`
- `profile_changes`: `id`, `user_id`, `created_at`, `source` (intake | chat), `field`, `old_value`, `new_value`, `confirmed_at`
- `messages`: `id`, `thread_id`, `user_id`, `role` (user | assistant), `content`, `created_at`. This is the chat history. Do NOT use LangGraph's Postgres checkpointer: it connects with the database password and bypasses RLS. Load recent messages into graph state each turn instead.

Access: `authenticated` has SELECT only on all four tables (own rows via RLS). Only `horizon_writer` writes: INSERT/UPDATE on `households` (SELECT on `user_id` column only, so saves use UPDATE-then-INSERT, never ON CONFLICT), INSERT only on the other three. Nobody can delete through the app.

RLS policy pattern (read side):

```sql
alter table public.households enable row level security;
create policy "own rows – select" on public.households
  for select to authenticated
  using ((select auth.uid()) = user_id);
```

RLS turned on with no policy blocks everyone, including the owner, so every table needs its policy. Test it by logging in as two users and confirming each sees only their own rows.

## Profile schema (Pydantic)

- **Members:** name, age (18–100), annual income (≥ 0), bonus, retirement age (later than current age, ≤ 80), Social Security estimate at full retirement age, claim age (62–70), plan end age (default 95)
- **Marital status**
- **Accounts:** name, type (`cash` | `non_qualified` | `qualified` | `roth`), owner, balance (≥ 0), rate for cash accounts (0–20%), holdings as stocks / bonds / cash percentages that sum to 100, or `null` if unknown
- **Contributions:** account, employee % of salary (0–100), employer match % and cap
- **Expenses:** name, yearly amount, start year, end year (end ≥ start)
- **Goals:** name (house, car, and so on), target year, amount, down payment %, mortgage rate and term where relevant
- **Retirement spending goal** in today's dollars
- **Risk tolerance:** `conservative` | `balanced` | `aggressive`
- **Surplus saved before retirement:** % (0–100) and the account it goes to
- **Debts** (step 14): optional list of loans the household already has: name, type (`mortgage` | `student_loan` | `car_loan` | `credit_card` | `other`), balance owed today, yearly rate (decimal, 0–40%), monthly payment (must be more than the monthly interest, or it never gets paid off). `None` = never asked (older profiles get one "Do you have any debts?" gap question); `[]` = no debts. Stored inside `households.profile` JSON, so no migration. `amortize_year()` and `debt_payoff_year()` in `models/profile.py`.
- **Home value** (optional): what the home they live in would sell for today. Counted in net worth only; never spent in the retirement math. A future house goal is not counted until it's bought (a "net worth over time" view is a next step).

Rule: when a house goal exists, any rent expense ends automatically in the purchase year.

## Intake check

- New customers: a step-by-step form (wizard) right after sign-up, shown on the right with the chat on the left. The chat works during onboarding so a person in crisis is never blocked by a form: every message still goes through the guardrail (crisis and hardship replies), and planning questions get "Let's finish your profile first" from stage 2. Planning answers and the dashboard unlock once the profile is saved. Typed boxes (text, whole number, money, percent, dropdown), so no free-text parsing.
- Pages, in order: About you (name, age, salary, retirement age, optional Social Security at 67 per month (blank = none, flagged; stored per year), then who the plan is for: just me / me and my partner) → Your partner (only if married) → Savings (cash, brokerage, 401(k), Roth) → 401(k) contributions (only if the first member has income) → Spending (monthly rent, optional home value if they own one, other yearly spending without loan payments, "Do you have any loans or debts?" yes/no, "Any big goals coming up?" yes/no) → Your debts (only if yes: fixed rows for mortgage, student loans, car loan, credit cards and other; each row = amount still owed, monthly payment, interest rate %; 0 for the ones they don't have; at least one must be above 0; each payment must beat its monthly interest) → Your goals (only if yes: fixed rows for a home (cost, year, down payment %, mortgage rate %, length in years; the loan boxes are pre-filled from `goal_defaults` in assumptions.yaml), college (cost, year) and a car (cost, year); 0 for the ones they don't have; a goal needs a future year; a home goal ends rent in its year) → Retirement goals (yearly retirement spending in today's dollars, risk tolerance, % of surplus saved). Marital status is never the first question.
- Next: every box on the page is checked with the SAME Pydantic field rules as `models/profile.py`, plus the cross-field rules. Any wrong box gets a one-sentence message under it, the boxes keep what was typed, and nothing is saved. A valid page is saved as a draft. Back shows an earlier page with its saved answers; pages not reached yet can't be opened or submitted.
- Switching to "Just me" drops the partner answers. Editing an earlier page walks forward through the following pages, pre-filled.
- Risk tolerance question: "If your investments dropped 25% in a year, what would you do?" Sell / Hold / Buy more → conservative / balanced / aggressive.
- Returning customers with gaps (retirement spending goal, risk tolerance, debts never asked) see one small page with only the missing boxes. Answering Yes to debts shows the same page again with the debt rows added.
- Implementation (step 7): `horizon/intake/` — `fields.py` (pages and fields, each with an input type and its Pydantic rule; `build_profile`), `wizard.py` (pure logic: `next_step`, `view_page`, `submit_page`; returns a `PageView` for the UI and a `SaveAction`), `service.py` (`current()`, `back()`, `submit(page_id, values)`; reads via `horizon/db/reader.py` as the user, writes via `writer.save_draft` / `writer.save_profile`). The UI (step 12) only draws what `PageView` describes; it never decides what is valid.
- Half-finished intake is stored as `{"draft": {"answers": {...}}}` in `households.profile` (validated by `IntakeDraft`) so users resume at the first unfinished page. More goals can be added later from chat.

When the profile is complete, run cross-field rules. These are warnings, not blocks:

- Expenses exceed income
- Emergency fund below 3 months of expenses, including after a planned purchase
- Married but only one income listed
- 401(k) contribution above the IRS limit
- Holdings unclassified
- Balances not updated in 6+ months
- Stated risk tolerance does not match the actual stock share

## Profile updates from chat

Example: "I got a raise, I make $200K now."

1. Extract the value.
2. Run the same validation as intake, then the cross-field rules.
3. Ask the user to confirm: "Update income from $185,000 to $200,000?"
4. Save, and record old and new values in `profile_changes` and `audit_log`.
5. Run the intake check again.

Implementation: `horizon/intake/updates.py`. The LLM proposes one operation: `{"op": "set", "path": "members.Sam.annual_income", "value": 200000}`, `{"op": "add_goal", ...}`, `{"op": "add_expense", ...}`, `{"op": "add_debt", "debt": {name, type, balance, rate, monthly_payment}}` or `{"op": "remove_debt", "name": "Car loan"}` ("I paid off my car loan"); `set` also works on `debts.<name>.balance / monthly_payment / rate` and `home_value`. Rates are decimals but must appear in the message as percents ("7%"). `propose_update()` checks the path allowlist (`SETTABLE`), checks every number appears in the user's message, validates the whole profile, and returns a confirmation. `apply_update()` saves only after the user confirms in the UI.

## Finance tools

All tools are pure Python functions in `tools/`, unit-tested, with no LLM inside. They share one year-by-year engine, `tools/engine.py` (fixed rates for the projection tools, random rates for Monte Carlo). Inputs are a validated `HouseholdProfile` (loaded by app code with the user's session) plus optional validated overrides. Outputs are structured dicts that include an `assumptions` list, each item labeled conservative, optimistic or neutral.

1. **balance\_sheet:** groups accounts into cash, non-qualified, qualified and Roth; returns total assets (savings and investments only: what the plan can spend), the home value if entered, each debt (balance, rate, payment, payoff year), total liabilities and net worth (savings + home − debts). Car values aren't counted (disclosed in Assumptions).
2. **cash\_flow:** year by year until retirement: income with raises, approximate taxes from config brackets, each expense between its start and end years, goals (down payment, then mortgage payments), existing loan payments (fixed dollars, not inflated, until each balance is paid off; also part of the retirement need), contributions, and surplus or shortage. Applies surplus saved %. Flags any shortage year with no funding source.
3. **retirement\_projection (fixed rates):**
   - Saving phase, each year: `balance = balance * (1 + r) + salary * (employee% + match%)`, then `salary *= (1 + raise)`. Years = retirement age − current age, never hardcoded.
   - Spending phase, each year: need = spending − Social Security (from claim age, with the haircut from config); spending grows with inflation; withdraw in order cash → non-qualified → qualified → Roth.
   - Report both future dollars and today's dollars.
4. **monte\_carlo:** runs from today to the plan end age (the later of the two members).
   - Each trial, each year: roll a random stock return, bond return and inflation rate; grow invested accounts by their stocks/bonds mix; grow cash at its fixed rate; add contributions while working; in retirement, withdraw spending minus Social Security; a trial fails if any retirement year cannot be covered.
   - Default 1,000 trials, fixed seed.
   - Outputs: success rate; share of trials meeting 90–100%, 65–89% and under 65% of the goal; 10th, 50th and 90th percentile balances by year for the fan chart; median age the money runs out in failed trials.
5. **plan\_checker:** shortage years with no funding source, expenses that should have ended, low emergency fund, missing income, mismatched inputs, unclassified holdings, 0% surplus saved.
6. **tax\_strategies** (general and educational):
   - Employer match: is the user getting the full match, and how much free money is being left behind.
   - Contribution limits: room left in the 401(k) and IRA this year (limits from config).
   - Roth conversions: find low-income years, especially between retirement and Social Security, and the room left in lower tax brackets. Explain paying the conversion tax from other savings, not from the money being converted.
   - Direct Roth IRA: whether the user is under the income limit (from config).
   - Backdoor Roth: when the user is over the limit. Explain that the benefit is tax-free growth. Mention the pro-rata rule as a caution.
   - Every output ends with: "Consult a tax professional for your situation."
7. **what\_if** (`tools/what_if.py`): reruns retirement_projection and monte_carlo with validated overrides (retirement spending, retirement age, Social Security claim age, surplus saved %, stocks/bonds mix, inflation) on a copy of the profile, and returns before vs after. The saved profile is never changed.
8. **update\_profile:** follows the profile update rules above.

## Advisor agent (LLM)

Design: **plan, run, write**, with one optional extra round of tools. The LLM decides; code does the work. At most 3 Sonnet calls per question (`claude-sonnet-5-5`, overridable with `HORIZON_ADVISOR_MODEL`; no `temperature`, current models reject it). Every call uses **structured outputs**: a JSON schema sent in `output_config.format`, so the API constrains generation and Sonnet can only produce our fields, our enum values (e.g. the 7 tool names) and the right types. Pydantic checks the result again. (Sonnet 5.5 rejects forced `tool_choice`, so we don't use tools for this.) Refusal, cut-off or invalid JSON → safe fallback. Implementation: `agent/`.

1. **Plan (LLM call 1, `agent/plan.py`):** Sonnet writes the plan JSON (`PLAN_SCHEMA`): `tools` (from the fixed list of 7), `what_if` (a list of `{field, value, member}` with numbers the user wrote; a list rather than optional fields because the API limits optional fields to 24 per schema), `proposed_update` (empty, or one lasting change like "I make 200K now"). It sees only the masked question, the last 10 chat messages, and a household brief with names and structure, no balances (rule 11).
2. **Check (code):** tool names validated by Pydantic, deduplicated and put in a fixed order. `agent/overrides.py`: every what-if number must appear in the user's latest message (a number Sonnet worked out, like "2 years later" → 62, is dropped with a note asking for the exact value), members must exist, and the changed profile copy must pass Pydantic. `proposed_update` goes to `propose_update()` from step 7.
3. **Run (code, `agent/runner.py`):** runs the tools once each, in fixed order, on the profile loaded by code. `monte_carlo` always brings `retirement_projection`. Whenever a projection runs, the 3 standard levers run too (`tools/what_if.py: standard_levers`): spend 10% less, retire 2 years later, claim Social Security at 70, each a Monte Carlo rerun (~0.4 s). The 10% and the 2 years are computed in code.
4. **Write (LLM call 2, `agent/compose.py`):** Sonnet gets the compact tool results (no big arrays; numbers rounded; shares as "59.6%"; strings escaped) and replies with `action`: `write_answer` (sections) or, once only, `request_more_tools`. After an extra round the schema only allows `write_answer` (call 3).
5. **Assemble (code):** fixed format: direct answer → what it means → what you can change → things to watch → **Assumptions** (from the tool outputs, by code; at the end so the answer leads with what matters, and folded into a small expander in the chat by `logic.split_assumptions`) → disclaimer (by code; plus "Consult a tax professional for your situation." when tax_strategies ran).

- Question to tool examples: "How long will our money last?" → monte_carlo (+ retirement_projection); "Can we afford X by year Y?" → cash_flow; "What's our net worth?" → balance_sheet; "Is our plan missing anything?" → plan_checker; "How can we lower our taxes?" → tax_strategies; "What if we spend $55K instead?" → what_if; "Generate our plan" → balance_sheet, cash_flow, retirement_projection, monte_carlo, plan_checker, tax_strategies.
- **Profile updates from chat:** a proposed update is returned as `pending_update` with its confirmation sentence. If it is the only thing in the plan, the confirmation is the answer and no second LLM call is made. The UI shows Confirm; only then app code calls `apply_update()` with `user_id` from the session. The graph never saves a profile (rule 15).
- **What-ifs with current values:** a what-if value equal to the household's current one is dropped silently ("if we spend 60k" when 60k is already the goal); if nothing is left, the plan runs monte_carlo (+ retirement_projection) instead. `what_if` results carry the assumptions of the runs they redo, so what-if answers have an Assumptions section.
- **Who is "I":** for a single person, "I/me/my" is always the only member, never asked. For a couple, when the user says "I/my" about something that belongs to one person (income, bonus, age, retirement age, Social Security) without naming who, the plan JSON sets `ask_which_member` and **code** asks: "Just to check: is that for Sam or Riya?" (fixed text, no extra LLM call). On the next turn, if Horizon's last message was that question, the user's answer and the message before it count as one statement for the number checks (rule 3), so "I make $200K now" + "Sam's" proposes Sam's update.
- Failures (LLM error, invalid form, tool error) give a safe fallback message with a human advisor offer.
- This is deliberately a bounded workflow with LLM decisions, not a free tool loop: the same question runs the same tools in the same order, which is how answers stay consistent.

## Compliance agent (code and LLM)

Implementation (step 10): `agent/compliance.py`. Order: `compose` → `assemble` → `compliance` → `finish`. Compliance checks the **whole final answer exactly as the user will see it**: Sonnet's sections plus the Assumptions and disclaimer that code added. Code-written answers (update confirmation, "is that for Sam or Riya?", fixed guardrail replies) skip compliance.

**1. Code checks (deterministic):**
- **Required parts:** the disclaimer is present whenever tools ran (plus "Consult a tax professional for your situation." when tax_strategies ran), and every assumption from the tool outputs is listed exactly. These are built by code, so a missing or changed one is a code bug: straight to the fallback, not a retry (Sonnet can't fix it).
- **Numbers (the hallucination check for numbers):** every number in the answer must come from the tool results, the saved profile, the user's own words, the notes or the config. Pools are split by kind, so "65%" only matches real percentages (success rates, contribution %, stock mix, rates), never an age of 65. Light rounding is accepted: money within 3% ($1,617,491 → $1.6M), percentages within 0.5 points (59.6% → 60%), plain numbers within 0.5. Counts ≤ 10 are skipped; "401(k)" is not a number. Limitation: this proves a number exists in the results, not that it is attached to the right claim; the grounding check covers that.
- **Word swaps ("trim"):** single over-promising words are swapped: definitely / certainly / surely / absolutely → likely, guaranteed → expected, risk-free → lower-risk, keeping capitals. Negations are left alone ("there's no guarantee", "nothing is risk-free", "far from guaranteed", "hardly").
- **Promise phrases** that can't be swapped cleanly ("you will never run out", "can't lose", "100% safe") → retry.

**2. Two Haiku checks (`claude-haiku-5-5`, overridable with `HORIZON_COMPLIANCE_MODEL`), in parallel, structured outputs, one field per check; only run if the code checks pass:**
- **A, grounding:** gets the question, the same compact tool results Sonnet saw, the **household's saved profile** (so true facts like "Riya retires at 55" or "the 2029 house goal" count as supported; without it, the first eval run flagged them and answers fell back), the assumptions, the notes and the answer. It uses the same money-units rule as the writer (`MONEY_UNITS_RULE` in `compose.py`: future dollars unless the field says `today_dollars`), so "(future dollars)" isn't flagged. The writer prefers `today_dollars` fields and must tag any future-dollar amount "in <year> dollars"; tax_strategies gives Roth conversion totals in both (`total_converted_today_dollars`, `total_federal_tax_today_dollars`). `unsupported_claims` (statements about the household not supported by or contradicting the results, e.g. "the 2029 house goal is on track" when cash_flow shows a shortage) and `answers_the_question`.
- **B, policy:** gets only the answer and the risk tolerance. `promises`, `product_picks` (specific stock, fund, ETF, crypto, insurer or policy), `risk_mismatch` (more risk than the risk tolerance allows), `specific_tax_or_legal` (only filing instructions, legal advice, or a CERTAIN statement of what they will owe, like "you'll owe no tax"; estimates from the tool results presented as estimates, like "the projection estimates about $136,277 in federal tax", general facts like "pre-tax 401(k) withdrawals are taxed as income" and general strategies are fine, because an LLM judge on a vague rule over-flags and causes needless retries and fallbacks).
- Every listed item has `is_problem` (true/false). Haiku sometimes lists a quote only to say it's fine; code counts an item only when `is_problem` is true (the `tax-2` eval fell back because of such items).
- They are network calls, so threads really run them at the same time: about the time of one call.

**3. Decision:**
1. **Pass** (possibly with word swaps): send.
2. **Retry:** the rejected draft is kept (`previous_sections`) and Sonnet **edits** it, fixing only the listed problems and keeping every other sentence (rewriting from scratch introduced new mistakes on each retry in the first eval run). All issues go into one `compliance_feedback` message, each with the quote, the problem and the fix (e.g. `You wrote "93%", but that number isn't in the tool results...`). `compose` runs again with the SAME tool results (tools are not rerun) and may only write: no extra tools on a retry. Max 2 retries.
3. **Fallback:** still failing after 2 retries, a required part missing (code bug), or a Haiku check couldn't run (fail closed): the safe message with a human advisor offer.

Every attempt is recorded in state `compliance` (attempt, decision, issues, swaps, error) for `audit_log` (step 11). Worst case per question: 1 plan + 1 extra-tools + 1 write + 2 retries = 5 Sonnet calls, and up to 3 rounds of the 2 Haiku checks.

## Graph state (LangGraph)

`agent/graph.py`, one graph per chat turn: guardrail → load_context → plan → run_tools ⇄ compose (one extra round at most) → assemble → finish. Conditional edges: guardrail routes (crisis, hardship, out of scope, invalid, unavailable go straight to finish); incomplete profile → "finish your profile first"; update-only plan → confirmation; errors → fallback. compose → assemble → compliance (whole final answer), with the compliance retry loop back to compose (max 2).

State: `user_id`, `thread_id`, `message`, `clean_text` (masked), `route`, `guardrail_audit`, `pii_notice`, `profile`, `history`, `plan`, `overrides`, `notes`, `requested_tools`, `tool_results`, `more_tools_used`, `sections`, `answer`, `pending_update`, `compliance_feedback`, `retries`, `llm_calls`, `error`. Each turn loads the last 10 rows of the thread from the `messages` table (no summarizing; a next step) and, at the end, saves the masked question and the answer through `writer.write_message`. No Postgres checkpointer. `run_turn(deps, user_id, thread_id, message)` is what the UI calls; `real_deps(supabase_client)` wires Supabase and the writer.

## Input guardrail and support route

Runs on every chat message, before the advisor. Implementation (step 8): `horizon/guardrail/`.

1. **Length (code):** empty or over 2,000 characters gets a fixed reply. No LLM call.
2. **Mask PII (Presidio, code), first, before anything else sees the text:** SSN, ITIN, card, bank account, IBAN, passport, driver's license, email and phone become **typed placeholders** like `<US_SSN>` or `<US_BANK_NUMBER>` (as in the Abilify project), so the LLMs still understand the sentence. When two types claim the same characters, financial IDs win over phone/email ("account number 12345678901" → `<US_BANK_NUMBER>`, not `<PHONE_NUMBER>`). The scope classifier gets the placeholders stripped out (it only needs the question); escaping keeps only Presidio's own placeholder names, so a typed `<SYSTEM>` stays escaped. Names, dates, ages and dollar amounts are NOT masked. Score threshold 0.4, plus an extra `123-45-6789` SSN pattern. Only the masked text (`clean_text`) is used afterwards: classifier, advisor, Langfuse, `audit_log`, `messages`. The user gets a one-line notice not to share such numbers. Setup: `pip install presidio-analyzer presidio-anonymizer` and `python -m spacy download en_core_web_sm`.
3. **Crisis backup list (code):** explicit phrases ("kill myself", "end my life", ...) go straight to the crisis reply and skip the LLM, so they work even if the classifier is down. "Suicide clause" in an insurance question is left to the classifier.
4. **Classifier (one Haiku call, `claude-haiku-5-5`, overridable with `HORIZON_CLASSIFIER_MODEL`):** forced `classify` tool with fixed lists (enums), output validated with Pydantic (no `temperature`: this model rejects it): `scope` (in_scope | out_of_scope + reason: individual_investment | legal_or_tax_filing | insurance_product | not_finance) and `distress` (none | financial_hardship | crisis). If unsure, crisis. Any error or invalid output: "please try again" (fail closed); the error name and message go to the audit log.
5. **Route, highest priority first:**
   - crisis: fixed caring reply with 911 (immediate danger) and 988 (call or text). No financial advice, no projections.
   - financial_hardship: fixed reply with NFCC (800-388-2227, nfcc.org) and 211 (call 211 or 211.org), a human advisor offer, and an offer to keep planning.
   - out_of_scope: fixed redirect for that reason. General tax strategies stay in scope; filing and legal advice do not.
   - otherwise: `advisor` with the masked text.
- All replies on these routes are fixed text (`responses.py`), so they are the same every time.
- **Prompt injection (code, no detection model):** every untrusted string (chat message, chat history, profile strings such as names and expense names) is escaped (`&` first, then `<` and `>`) and wrapped in an XML tag (`escape.py`: `wrap_untrusted`, `escape_strings`) before it goes into any prompt. This lowers the risk; the real protection is that an injection can't do much (rules 2, 4, 15, confirm-before-save). Injection attempts are classified as out_of_scope / not_finance.
- `GuardrailResult.audit` (route, redaction types, crisis-phrase hit, classification, classifier model, error) is what goes to `audit_log`; it never contains the original text or masked values.

## Observability

Implementation (step 11): `horizon/observability/`. One chat turn = one Langfuse trace = one `audit_log` row.

**Langfuse (`tracing.py`):** the rest of the code only talks to a small `Tracer` wrapper (`LangfuseTracer` for the Langfuse Python SDK 5.x, pinned `langfuse>=5,<6`; `NoopTracer` in tests or when the keys are missing, so the app still works). `run_turn` opens the root trace `chat_turn` (user_id, session_id = thread_id); every graph node is a child span (guardrail, load_context, plan, run_tools, compose, assemble, compliance, finish), every tool and the levers are "tool" spans with inputs and summary outputs, every LLM call is a generation (prompt, JSON reply, tokens, errors). The two parallel Haiku checks run in threads, so `in_current_context` copies the tracing context into them; otherwise they would become separate traces. Only masked text is sent (the root input is the masked question). LLM call counts, timing and cost are read in Langfuse, not stored in the audit log.

**Audit log (`audit.py`, written in `finish` through `writer.write_audit_log`):** one row for **every** turn (advisor answers, crisis, hardship, out of scope, update confirmations, "who?" questions, fallbacks); only empty messages are skipped.
- `question`: masked text. `guardrail_result`: JSON with the route, redaction types, classification, classifier errors and `final_route` (no text).
- `tools_called`: `[{name, inputs, outputs}]` with **summary** outputs (no year-by-year arrays or fan chart; ~6 KB instead of ~40 KB). The exact numbers can be recreated from `seed` + `assumptions_version` + the profile. what_if inputs include the checked overrides.
- `compliance_decision`: the last decision (pass / retry / fallback), null when compliance didn't run (code-written answers).
- `compliance_feedback`: a JSON list, one entry per attempt (`attempt`, `decision`, `issues`, `swaps`, `error`), so you can see "attempt 1 failed for X, attempt 2 passed". No migration needed.
- `retries`, `final_answer` (exactly what the user saw), `seed` (42), `assumptions_version` (first 12 hex of the SHA-256 of `config/assumptions.yaml`), `model` (JSON: advisor, compliance, classifier), `langfuse_trace_id`.
- If writing the audit row fails, the user still gets the answer; the failure is in the turn result (`audit_error`) and in the Langfuse trace metadata.

## Tests and evals

**Offline tests (`pytest -q`, also run by GitHub Actions on every push, `.github/workflows/tests.yml`):** no API keys in GitHub; tests that need Anthropic, Supabase or Langfuse skip themselves. They cover every tool (required check: $80,000 starting 401(k), $185,000 salary, 10.5% total contribution (7% employee + 3.5% match), 6.33% return, 2.28% yearly raises, 24 years → $1,617,491), the profile model, intake, the guardrail, the advisor graph (fake LLM), compliance, observability, the Streamlit screens (AppTest) and the eval grading. RLS (`test_rls.py`) and the live `*_live.py` tests run locally with the keys.

**Live evals (step 13): `python -m evals.run`** (options: `--suite golden,consistency,guardrail,compliance`, `--limit N`, `--ids ontrack-6,chat-2` to rerun specific cases, `--workers 4`). Failures in the report list the compliance issues of every attempt, so the cause is visible without opening Langfuse. Runs the real pipeline on fixed test households held in memory (nothing written to Supabase), ~$3-4 and ~10 minutes for everything. Writes `evals/report.md` (scorecard + failures with Langfuse trace links) and `evals/results/<timestamp>.json`. Every eval turn is tagged `eval`, `eval:<suite>`, `case:<id>` in Langfuse.
- **Golden set (43, `evals/cases.py`):** net worth, debts (add from chat, remove a paid-off one, "how much do I owe?"), will the money last, cash flow, gaps, taxes, what-ifs (incl. a follow-up using history), profile updates and "who is I?", full plan, greetings/education. Per question: route, tools chosen (`tools_all` / `tools_any` / `no_tools`), profile update proposed or not, exact code-written answers, what-if values, the **key number stated in the answer exactly as the tools computed it** (light rounding; the code-written Assumptions don't count), compliance passed.
- **Consistency (3 questions × 5 runs):** same tools every run, same key number every run, and the key number stated in every answer. Wording may vary. This is the evidence for "consistent answers".
- **Guardrail (25):** in scope (incl. masked SSN / account number), out of scope (stock, crypto, insurer, tax filing, legal, recipe, two injections), hardship, crisis (incl. without keywords).
- **Compliance (17 planted answers):** 12 bad (invented number, calculated number, promise phrase, implied promise, stock, crypto, insurer, risk mismatch, contradiction, unsupported claim, tax filing, legal) must be caught; 5 clean ones must pass (false-positive check, incl. a general tax fact and a tool-computed tax estimate).
- Grading is code (`evals/grading.py`), unit-tested in `tests/test_evals.py`, including an offline dry run of the whole runner with fake models.

## UI (Streamlit)

Implementation (step 12): `app.py` (entry, `streamlit run app.py`) and `horizon/ui/`. The screens only draw; validity lives in `horizon/intake`, answers in `agent/graph.run_turn`, dashboard numbers in `horizon/ui/logic.py` (the same tools the advisor uses).

- **`services.py`:** everything external in one `Services` object (Supabase auth and reads with the user's session, writer, `run_turn`, Langfuse trace URL). Tests put fakes in `st.session_state["services"]`. `user_id` is set only from the auth session returned by sign-in / sign-up (rule 4).
- **Login / sign-up** tabs. For live sign-up in the demo, turn off "Confirm email" in Supabase (Authentication → Sign In / Providers → Email); otherwise sign-up says to confirm by email first.
- **Intake:** new users get the wizard (progress bar, typed boxes, an error under each wrong box, Back / Next / Finish); returning users with gaps get the missing-boxes page. Chat unlocks when the profile is complete.
- **Main page, left: chat.** Continues the latest thread from `messages`; sidebar "New chat" starts a new one. Messages show the **masked** question (`<US_BANK_NUMBER>`). A profile change from chat shows the confirmation with **Confirm / Cancel**; only Confirm calls `apply_update` (writer + audit row). While a turn runs, a live progress box shows each step as it finishes (`run_turn(..., on_step=)` streams the LangGraph steps; `horizon/ui/progress.py` turns them into plain English: "Checked your message for safety and privacy", "Running the numbers: 1,000 market simulations...", "Double-checking every number and claim...", "Answer checked"); a progress error never breaks the turn. Under the latest answer, "How Horizon answered this": route, tools run, Sonnet calls, each compliance attempt with issues and word swaps, and the Langfuse trace link. The sidebar (Horizon, Your profile, email, names, then **Try asking**: 4 one-line example questions as quiet buttons plus a hint that goals and changes can be told in chat; New chat and Sign out at the bottom) is always visible; the questions have no numbers, so a click never proposes a profile change.
- **Main page, right: dashboard**, filled on login by code (no LLM, ~0.5 s). On top: "Savings and investments" (the headline, because the chart starts from it and a homeowner's net worth can look negative while home value isn't tracked), chance the money lasts, and a caption "Debts: $X · Net worth after debts: $Y (home and car values not included)". Below, three tabs so the column stays short: **Chart** (fan chart with y-axis "Total savings (today's dollars)" or future dollars, median line, 30th-70th and 10th-90th bands, plus a folded Assumptions expander), **What-if** (the sliders below), **Things to watch (n)** (plan_checker findings). Then the disclaimer. **"Your profile"**: a button at the top of the sidebar opens its own read-only page (people, accounts, contributions, spending, debts with payoff years, goals, retirement plan; built by `logic.profile_tables`); "Back to chat" returns. Changes go through chat + Confirm. The page also has **"Download my plan (PDF)"** (`horizon/ui/report.py`: reportlab + a matplotlib fan chart; headline numbers, chart, things to watch, profile tables, assumptions, disclaimer; dated; built by code from the same `logic.baseline` numbers as the dashboard, cached per profile) and **"Recent changes"** (the last 20 `profile_changes` rows, read with the user's own login through RLS: date, what changed in plain words, from → to, form or chat).
- **What-if sliders** (spending in thousands, shown as "$60K", each member's retirement age and Social Security claim age, stocks %; no thousands-separator formats, which break sliders in some Streamlit versions): rerun Monte Carlo + projection on a copy of the profile with the same `apply_overrides` as the what_if tool (~0.4 s), update the metric (with the change vs the plan) and the fan chart, and show a **plain-English sentence written by code** ("Spending $54,000 a year in retirement instead of $60,000 raises the chance your money lasts from 59.6% to 72.1%."). **"Explain this in chat"** sends the what-if as a chat question with the exact numbers, so Sonnet explains it and suggests next steps through the full pipeline (rule 3 passes because the numbers are in the message). Sliders never save anything.
- Text shown with `st.markdown` is escaped first (`$` would start a math formula, `<...>` would be hidden, single newlines would be ignored).
- Tests: `tests/test_app.py` runs the real `app.py` headless with Streamlit's `AppTest` and fake services (login, wizard errors and drafts, dashboard, chat, Confirm / Cancel, sliders, Explain in chat).

## Demo data

Eval/test household (`tests/test_finance_tools._family`): made up, never real family numbers.

Demo users (step 14): `scripts/demo_seed.py` maps 3 households from the WealthSchema `household-samples` dataset on Hugging Face (synthetic; license **evaluation-only**, so the file lives in the gitignored `data/` folder and is never committed; only the script is): F-01 new grad (single), A-01 young family, H-01 affluent couple. The retiree households can't load (our model needs retirement age later than current age). Mapping: midpoints of the dollar bands for salary, bonus, balances and goals; living expenses derived so the first-year savings rate matches the dataset's exact `savings_rate_pct`; mortgage payment amortized over the remaining term at the exact rate; Social Security = low end of its monthly band; home value = the primary residence's estimated value (midpoint); fixed documented defaults for names, 401(k) 6% with a 50% match up to 6%, retirement spending = 80% of living expenses, 50% surplus saved, credit cards at 22% paid off over 36 months; HSA, 529, car values and dependents skipped. Demo users are created by hand in Supabase Auth (logins in `.env` as `DEMO_USER1..3_EMAIL/_PASSWORD`); the script signs in as each (user_id from the session) and saves through the writer. `--dry-run` prints the mapped profiles without saving. Tests use a hand-made record, not the dataset.

## Build order

Finish and test each step before starting the next.

1. Repo setup, `config/assumptions.yaml`, `.env`, `.gitignore`
2. Pydantic profile models and validation tests
3. Supabase tables, RLS policies and auth; two-user RLS test
4. `balance_sheet`, `cash_flow`, `retirement_projection` with unit tests, including the $1,617,491 check
5. `monte_carlo` with a fixed seed and tests
6. `plan_checker` and `tax_strategies` with tests
7. Intake check and profile updates (validate, confirm, audit)
8. Input guardrail and support route
9. Advisor agent with tools in LangGraph
10. Compliance agent with feedback, retries, trim and fallback
11. Audit log and Langfuse tracing
12. Streamlit UI: login, chat, dashboard, sliders, fan chart
13. Evals: consistency, golden set, compliance and guardrail tests
14. Seed demo data, do a full dry run, record a backup demo video

Target schedule: Thursday steps 1–4, Friday 5–8, Saturday 9–12, Sunday 13–14, then freeze the code.

## Out of scope (next steps to talk about)

Future homes in a net-worth-over-time view, car values, Plaid bank connections, fraud detection, tax-loss harvesting, an insurance needs calculator, Required Minimum Distributions, a Social Security claiming optimizer, a retirement glide path, and returns for each asset class beyond stocks and bonds.

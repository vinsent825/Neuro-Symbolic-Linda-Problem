# Neuro-Symbolic Correction of the Conjunction Fallacy

This project implements a computational framework based on **Dual-Process Theory** to solve the "Linda Problem" in decision science. It combines LLM-based symbolic reasoning with mathematical optimization to correct human-like cognitive biases.

## ️ How It Works

The system operates in three distinct stages:

1.  **System 1 (Intuitive):** Uses `SentenceTransformer` (all-MiniLM-L6-v2) to calculate semantic similarity, simulating the "Representativeness Heuristic" (where vividness is mistaken for probability).
2.  **Logical Audit:** Leverages `GPT-4o-mini` to extract formal subset relationships (e.g., $P(A \land B) \subseteq P(A)$) from the problem context.
3.  **System 2 (Slow Thinking):** Uses the `SLSQP` optimizer from `scipy.optimize` to project intuitive scores back into a logically consistent probability space, constrained by Kolmogorov's axioms.

##  Key Result

The algorithm successfully identifies the conjunction fallacy and enforces logical consistency:
- **Before:** $P(\text{Bank Teller} \land \text{Feminist}) > P(\text{Bank Teller})$ ❌
- **After:** $P(\text{Bank Teller}) \ge P(\text{Bank Teller} \land \text{Feminist}) + \text{margin}$ ✅

## ️ Prerequisites

- Python 3.8+
- `openai`, `numpy`, `scipy`, `sentence-transformers`
- OpenAI API Key (set as `OPENAI_API_KEY` environment variable)

##  Usage

```bash
python gpt_based_logical_relation_validation_and_probability_adjustment_using_semantics_and_optimization_Github.py
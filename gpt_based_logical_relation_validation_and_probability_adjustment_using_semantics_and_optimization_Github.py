import os
import json
import numpy as np
from scipy.optimize import minimize
from sentence_transformers import SentenceTransformer, util
from openai import OpenAI

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


class GPTValidatedCorrector:
    def __init__(self, model_name='all-MiniLM-L6-v2', margin=0.03):
        self.semantic_model = SentenceTransformer(model_name)
        self.margin = margin

    def _ask_gpt(self, prompt, response_format="text"):
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"} if response_format == "json" else {"type": "text"}
        )
        return response.choices[0].message.content

    def get_validated_logic(self, description, hypotheses):
        """
        Have GPT read the problem context in one go and output audited logical relationships.
        """
        n = len(hypotheses)
        prompt = f"""
        [Context Description]
        {description}

        [Hypotheses List]
        {json.dumps([{ "index": i, "text": h } for i, h in enumerate(hypotheses)], indent=2)}

        Task:
        1. Identify TRUE logical subset relations (where Hypothesis A is a specific case of Hypothesis B).
        2. Example: "Bank teller AND feminist" (A) is a subset of "Bank teller" (B). Thus P(A) <= P(B).
        3. Do NOT link unrelated categories (e.g., 'Bookstore' is NOT a subset of 'Insurance').
        4. Check for both components of a conjunction. If A is "X and Y", then A ⊂ X AND A ⊂ Y.

        Return a JSON object:
        {{
            "thought_process": "Briefly explain your logical reasoning",
            "relations": [[sub_index, super_index], ...]
        }}
        """
        try:
            raw_res = self._ask_gpt(prompt, response_format="json")
            data = json.loads(raw_res)
            print(f"\n[GPT Logical Audit Reasoning]: {data.get('thought_process')}")
            
            # 過濾無效索引
            valid_relations = [r for r in data.get("relations", []) if 0 <= r[0] < n and 0 <= r[1] < n]
            return valid_relations
        except Exception as e:
            print(f"Logical verification failed: {e}")
            return []

    def estimate_base_rates(self, hypotheses, verbose=False):
        
        prompt = f"""
        Context: You are estimating base rates for specific scenarios, NOT generic population statistics.
    
        Task: Estimate the probability (0.001 to 0.3) that a RANDOM PERSON from the general population 
        would fit each description.
        
        Guidelines:
        - "Feminist": Consider modern definitions (20-30% in educated populations)
        - "Bank teller": Consider actual employment statistics (1-2%)
        - "Teacher": ~5% of workforce
        - Focus on DESCRIPTIVE fit, not pure statistics
        
        Hypotheses: {json.dumps(hypotheses)}
        Return JSON: {{"0": prob, "1": prob, ...}}
        """
        try:
            raw_res = self._ask_gpt(prompt, response_format="json")
            rates_dict = json.loads(raw_res)
            rates = np.array([float(rates_dict.get(str(i), 0.01)) for i in range(len(hypotheses))])
            normalized_rates = rates / (np.sum(rates) + 1e-9)
            
            if verbose:
                print(f"\n[Base Rates Estimation]")
                print(f"Raw rates: {rates}")
                print(f"Normalized rates: {normalized_rates}")
                
            return normalized_rates
        except Exception as e:
            if verbose:
                print(f"[Warning] Base rate estimation failed: {e}. Using uniform distribution.")
            return np.ones(len(hypotheses)) / len(hypotheses)

    def compute_system1(self, description, hypotheses):
        """System 1: Semantic Similarity (Intuitive)"""
        desc_vec = self.semantic_model.encode(description, convert_to_tensor=True)
        hypo_vecs = self.semantic_model.encode(hypotheses, convert_to_tensor=True)
        sims = util.cos_sim(desc_vec, hypo_vecs).flatten().cpu().numpy()
        exp_sims = np.exp(sims * 10) 
        return exp_sims / np.sum(exp_sims)

    def solve_system2(self, s1_scores, relations, base_rates):
        """System 2: Mathematical Optimization Correction"""
        n = len(s1_scores)
        def objective(p):
            # Weight: 0.7 Intuitive Similarity + 0.3 Base-rate Prior
            return 0.7 * np.sum((p - s1_scores) ** 2) + 0.3 * np.sum((p - base_rates) ** 2)

        constraints = [{'type': 'eq', 'fun': lambda p: np.sum(p) - 1}]
        
        # Enforce inclusion relation constraints：P(Super) >= P(Sub) + margin
        for sub_idx, super_idx in relations:
            constraints.append({
                'type': 'ineq', 
                'fun': lambda p, s=sub_idx, sp=super_idx: p[sp] - p[s] - self.margin
            })

        bounds = [(1e-5, 1) for _ in range(n)]
        res = minimize(objective, x0=s1_scores, method='SLSQP', bounds=bounds, constraints=constraints)
        return res.x

    def run(self, description, hypotheses, verbose=False, debug=False):
        
        if verbose or debug:
            print(">>> Perform GPT context-aware logical audit...")
        
        relations = self.get_validated_logic(description, hypotheses)
        
        if verbose or debug:
            print(f">>> Audited logical constraints: {relations}")
            print(">>> Estimate base rates and compute semantic similarity...")
        
        priors = self.estimate_base_rates(hypotheses, verbose=debug)
        s1_probs = self.compute_system1(description, hypotheses)
        
        if debug:
            print(f"\n[System 1 Scores]")
            for i, (hyp, score) in enumerate(zip(hypotheses, s1_probs)):
                print(f"{i}: {hyp[:50]:<50} | {score:.4f}")
        
        if verbose or debug:
            print(">>> Perform System 2 optimization correction...")
        
        final_probs = self.solve_system2(s1_probs, relations, priors)
        
        return {
            's1_probs': s1_probs,
            'priors': priors,
            'final_probs': final_probs,
            'relations': relations
        }


if __name__ == "__main__":
    desc = "Linda is 31 years old, single, outspoken and very bright. She majored in philosophy. As a student, she was deeply concerned with issues of discrimination and social justice, and also participated in anti-nuclear demonstrations."
    
    hypos = [
        "Linda is a teacher in elementary school",                    # 0
        "Linda works in a bookstore and takes Yoga classes",         # 1
        "Linda is active in the feminist movement",                   # 2
        "Linda is a psychiatric social worker",                      # 3
        "Linda is a member of the League of Women Voters",           # 4
        "Linda is a bank teller",                                     # 5
        "Linda is an insurance salesperson",                          # 6
        "Linda is a bank teller and is active in the feminist movement" # 7
    ]

    corrector = GPTValidatedCorrector(margin=0.03)
    
   
    results = corrector.run(desc, hypos, verbose=True, debug=True)
    
   
    s1 = results['s1_probs']
    br = results['priors']
    final = results['final_probs']
    rels = results['relations']

   
    print(f"\n{'Hypothesis':<40} | {'S1':<8} | {'Prior':<8} | {'Final':<8} | {'Change':<8}")
    print("-" * 85)
    for i in range(len(hypos)):
        prefix = "-> " if any(i == r[0] for r in rels) else "   "
        change = ((final[i] - s1[i]) / s1[i] * 100) if s1[i] > 1e-6 else 0
        print(f"{prefix}{hypos[i][:37]:<37} | {s1[i]:.4f} | {br[i]:.4f} | {final[i]:.4f} | {change:+.1f}%")

    print("\n[Logical verification result]")
    for sub, sup in rels:
        margin_achieved = final[sup] - final[sub]
        print(f"✓ P({hypos[sup][:30]}) > P({hypos[sub][:30]}) | Margin: {margin_achieved:.4f}")

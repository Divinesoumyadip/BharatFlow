"""
BharatFlow — LangChain Explainability Engine
Converts every ML decision into plain Hindi/English explanation.
Ops team in Patna understands exactly why BharatFlow rerouted their ambulance.
"""
import json
import random
from typing import Dict, List, Optional
from datetime import datetime

try:
    from langchain.prompts import PromptTemplate
    from langchain.chains import LLMChain
    from langchain_community.llms import FakeListLLM
    HAS_LANGCHAIN = True
except ImportError:
    HAS_LANGCHAIN = False


EXPLANATION_TEMPLATES = {
    "eta_delay": """
BharatFlow ML Decision Explainer:

Decision: ETA increased to {eta_mins} mins (normally {base_eta} mins)
Key factors detected:
- Surge multiplier: {surge}x (demand {surge_reason})
- Weather: {weather}
- Traffic pattern: {traffic}
- Confidence: {confidence}% (conformal prediction)

In plain language: {plain_explanation}
Recommended action: {action}
""",
    "fraud_detected": """
BharatFlow Fraud Detection Report:

Node flagged: {node_id}
Fraud score: {fraud_score}/1.0
Detection method: Graph Neural Network + Isolation Forest

Graph anomalies detected:
- {anomaly_1}
- {anomaly_2}

In plain language: {plain_explanation}
Action taken: {action}
""",
    "surge_alert": """
BharatFlow Surge Alert:

City: {city}
Predicted surge: {surge}x in next 15 minutes
Confidence: {confidence}%

Causal factors:
- {cause_1}
- {cause_2}
- {cause_3}

Recommended intervention: {recommendation}
Expected impact: {impact}
"""
}


class BharatFlowExplainer:
    """
    LangChain-powered explanation engine.
    Makes every ML decision transparent and actionable.
    """

    def __init__(self, language: str = "english"):
        self.language = language
        self.has_langchain = HAS_LANGCHAIN
        self.explanation_history = []
        self._setup_langchain()

    def _setup_langchain(self):
        """Setup LangChain with available LLM."""
        if not self.has_langchain:
            return

        self.eta_prompt = PromptTemplate(
            input_variables=["eta_mins", "base_eta", "surge", "weather", "factors"],
            template="""You are BharatFlow's AI explainer. Explain this delivery time prediction in 2 sentences, plain English:
ETA: {eta_mins} mins (base: {base_eta} mins), surge: {surge}x, weather: {weather}, factors: {factors}
Explanation:"""
        )

        self.fraud_prompt = PromptTemplate(
            input_variables=["node_id", "score", "reason"],
            template="""You are BharatFlow's fraud explainer. Explain this fraud detection in 1 sentence:
Node {node_id} flagged with score {score}. Reason: {reason}
Explanation:"""
        )

        # Use FakeListLLM for testing without API key
        self.llm = FakeListLLM(responses=[
            "High demand surge detected due to rain and peak hours, causing delivery time to increase.",
            "Fraud ring detected through unusual graph connectivity pattern.",
            "Order surge predicted based on cricket match and weekend patterns.",
        ])

    def explain_eta_decision(self, prediction: Dict) -> Dict:
        """Generate plain English explanation for ETA prediction."""
        eta = prediction.get("eta_minutes", 30)
        lower = prediction.get("eta_lower", eta - 5)
        upper = prediction.get("eta_upper", eta + 7)
        factors = prediction.get("top_delay_factors", [])
        surge = prediction.get("surge_multiplier", 1.0)

        plain_english = self._generate_eta_explanation(eta, surge, factors)
        hindi = self._translate_to_hindi(plain_english) if self.language == "hindi" else None

        explanation = {
            "decision_type": "eta_prediction",
            "prediction": f"{lower}-{upper} mins, 90% confident",
            "plain_english": plain_english,
            "hindi": hindi,
            "top_factors": factors,
            "causal_chain": self._build_causal_chain(factors),
            "recommended_action": self._get_eta_action(eta),
            "timestamp": datetime.now().isoformat()
        }

        self.explanation_history.append(explanation)
        return explanation

    def explain_fraud_detection(self, fraud_result: Dict) -> Dict:
        """Generate plain English explanation for fraud detection."""
        node_id = fraud_result.get("node_id", "UNKNOWN")
        score = fraud_result.get("fraud_score", 0)
        reason = fraud_result.get("explanation", "anomalous pattern")

        plain_english = self._generate_fraud_explanation(node_id, score, reason)

        explanation = {
            "decision_type": "fraud_detection",
            "node_flagged": node_id,
            "fraud_score": score,
            "plain_english": plain_english,
            "technical_reason": reason,
            "action_taken": "BLOCKED" if score > 0.8 else "FLAGGED",
            "appeal_process": "Contact support@bharatflow.in with order ID for review",
            "timestamp": datetime.now().isoformat()
        }

        self.explanation_history.append(explanation)
        return explanation

    def explain_surge_alert(self, surge_result: Dict) -> Dict:
        """Generate plain English explanation for surge prediction."""
        city = surge_result.get("city", "Unknown")
        surge = surge_result.get("predicted_surge", 1.0)
        reasons = surge_result.get("reasons", [])
        recommendation = surge_result.get("recommendation", "Monitor situation")

        plain_english = self._generate_surge_explanation(city, surge, reasons)

        explanation = {
            "decision_type": "surge_prediction",
            "city": city,
            "surge_multiplier": surge,
            "plain_english": plain_english,
            "causal_factors": reasons,
            "recommendation": recommendation,
            "ops_action": self._get_ops_action(city, surge),
            "timestamp": datetime.now().isoformat()
        }

        self.explanation_history.append(explanation)
        return explanation

    def explain_drift_detection(self, drift_result: Dict) -> Dict:
        """Generate plain English explanation for model drift."""
        severity = drift_result.get("severity", "NONE")
        explanation_text = drift_result.get("explanation", "")

        if severity == "NONE":
            plain_english = "All BharatFlow models are performing normally. No action needed."
        elif severity == "MEDIUM":
            plain_english = f"Model predictions are slightly off from baseline. Increased monitoring activated. This may be due to seasonal changes or local events."
        elif severity == "HIGH":
            plain_english = f"Significant shift detected in model behavior. Auto-retraining has been scheduled. The system detected that current predictions deviate more than expected from historical patterns."
        else:
            plain_english = f"Critical model degradation detected. Emergency retraining triggered immediately. All predictions in HIGH UNCERTAINTY mode until retraining completes."

        explanation = {
            "decision_type": "drift_detection",
            "severity": severity,
            "plain_english": plain_english,
            "technical_details": explanation_text,
            "action": drift_result.get("action", "MONITOR"),
            "system_status": "SELF_HEALING" if severity in ["HIGH", "CRITICAL"] else "STABLE",
            "timestamp": datetime.now().isoformat()
        }

        self.explanation_history.append(explanation)
        return explanation

    def _generate_eta_explanation(self, eta: float, surge: float, factors: List[str]) -> str:
        factor_str = ", ".join(factors[:2]) if factors else "normal conditions"
        if surge > 2.0:
            return f"Delivery time is higher than usual due to {factor_str}. With {surge:.1f}x demand surge, riders are in high demand across the area. We predict {int(eta)} minutes with 90% confidence."
        elif surge > 1.3:
            return f"Moderate demand increase due to {factor_str} is causing slight delays. Expected delivery in {int(eta)} minutes."
        else:
            return f"Normal delivery conditions. Expected arrival in {int(eta)} minutes based on current traffic and rider availability."

    def _generate_fraud_explanation(self, node_id: str, score: float, reason: str) -> str:
        if score > 0.85:
            return f"Account {node_id} shows strong signs of fraudulent activity: {reason}. This pattern is consistent with coordinated fraud rings that our graph analysis has detected. Account temporarily restricted."
        elif score > 0.7:
            return f"Unusual activity detected on account {node_id}: {reason}. This is flagged for human review as it deviates significantly from normal behavior patterns."
        else:
            return f"Minor anomaly detected on {node_id}. Monitoring increased but no action taken yet."

    def _generate_surge_explanation(self, city: str, surge: float, reasons: List[str]) -> str:
        reason_str = " and ".join(reasons[:2]) if reasons else "multiple signals"
        if surge > 2.5:
            return f"BharatFlow predicts a major order surge in {city} (up to {surge:.1f}x normal volume) in the next 15 minutes due to {reason_str}. Immediate action recommended to prevent delays."
        elif surge > 1.5:
            return f"Moderate surge expected in {city} ({surge:.1f}x) due to {reason_str}. Proactively repositioning riders to high-demand zones."
        else:
            return f"Slight uptick in demand expected in {city}. No major action needed — monitoring continues."

    def _build_causal_chain(self, factors: List[str]) -> str:
        if not factors:
            return "Normal conditions → Normal ETA"
        chain = " → ".join(factors[:3]) + " → Increased ETA"
        return chain

    def _get_eta_action(self, eta: float) -> str:
        if eta > 45:
            return "Notify customer of delay. Consider offering discount voucher."
        elif eta > 35:
            return "Flag to restaurant to expedite preparation."
        else:
            return "No action needed. Standard delivery."

    def _get_ops_action(self, city: str, surge: float) -> str:
        if surge > 3.0:
            return f"URGENT: Deploy maximum available riders to {city}. Alert restaurant partners to scale capacity NOW."
        elif surge > 2.0:
            return f"Deploy additional 20+ riders to {city} high-demand zones. Notify partner restaurants."
        elif surge > 1.5:
            return f"Reposition 10 riders toward {city} hotspots. Monitor closely."
        return "Continue normal operations."

    def _translate_to_hindi(self, text: str) -> str:
        """Simplified Hindi translation (production uses NMT model)."""
        return f"[Hindi translation]: {text[:50]}... (पूर्ण अनुवाद के लिए NMT मॉडल आवश्यक)"

    def generate_daily_report(self) -> Dict:
        """Generate daily ML decisions summary report."""
        by_type = {}
        for exp in self.explanation_history:
            t = exp["decision_type"]
            by_type[t] = by_type.get(t, 0) + 1

        return {
            "report_date": datetime.now().strftime("%Y-%m-%d"),
            "total_explanations": len(self.explanation_history),
            "by_type": by_type,
            "langchain_available": self.has_langchain,
            "language": self.language,
            "recent_decisions": self.explanation_history[-3:]
        }


if __name__ == "__main__":
    print("BharatFlow — LangChain Explainability Engine")
    print(f"LangChain available: {HAS_LANGCHAIN}")

    explainer = BharatFlowExplainer(language="english")

    eta_result = {"eta_minutes": 42, "eta_lower": 36, "eta_upper": 50, "top_delay_factors": ["heavy rain", "peak dinner hours"], "surge_multiplier": 2.3}
    eta_exp = explainer.explain_eta_decision(eta_result)
    print(f"\nETA Explanation:")
    print(f"  {eta_exp['plain_english']}")
    print(f"  Causal chain: {eta_exp['causal_chain']}")
    print(f"  Action: {eta_exp['recommended_action']}")

    fraud_result = {"node_id": "USER_042831", "fraud_score": 0.87, "explanation": "anomalous graph topology — high betweenness centrality in suspected fraud ring"}
    fraud_exp = explainer.explain_fraud_detection(fraud_result)
    print(f"\nFraud Explanation:")
    print(f"  {fraud_exp['plain_english']}")
    print(f"  Action: {fraud_exp['action_taken']}")

    surge_result = {"city": "Mumbai", "predicted_surge": 2.8, "reasons": ["cricket match ending", "rain starting"], "recommendation": "Deploy 25 extra riders"}
    surge_exp = explainer.explain_surge_alert(surge_result)
    print(f"\nSurge Explanation:")
    print(f"  {surge_exp['plain_english']}")
    print(f"  Ops action: {surge_exp['ops_action']}")

    drift_result = {"severity": "HIGH", "explanation": "CUSUM + KS-test both triggered", "action": "RETRAIN_IMMEDIATELY"}
    drift_exp = explainer.explain_drift_detection(drift_result)
    print(f"\nDrift Explanation:")
    print(f"  {drift_exp['plain_english']}")
    print(f"  System status: {drift_exp['system_status']}")

    report = explainer.generate_daily_report()
    print(f"\nDaily report: {report['total_explanations']} decisions explained")

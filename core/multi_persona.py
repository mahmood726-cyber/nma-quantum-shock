import numpy as np

def avicenna_structural_audit(lynchpin_score, avg_reliability, n_domains):
    """
    Persona: Avicenna (Ibn Sina)
    Focus: Structural Necessity and the "Soul" of the Network.
    
    High Lynchpin Score = High Systemic Necessity/Fragility.
    High Reliability = Stable Clinical Essence.
    """
    necessity_index = lynchpin_score / n_domains
    constancy = avg_reliability
    
    if necessity_index > 0.5:
        verdict = "The network's existence is contingent upon a single lynchpin. Structural fragility is extreme."
    elif constancy > 0.9:
        verdict = "The network possesses a stable essence; the truth of the consensus is well-founded."
    else:
        verdict = "The network's structure is fragmented; the clinical soul is in a state of flux."
        
    return {
        "persona": "Avicenna",
        "metric_necessity": float(necessity_index),
        "metric_constancy": float(constancy),
        "verdict": verdict
    }

def razi_empirical_audit(anomalous_voids, integrity_scores, treatments):
    """
    Persona: Al-Razi (Rhazes)
    Focus: Clinical Observation, Empirical Outliers, and Patient-Level Gaps.
    
    High Voids = Poor Clinical Coverage.
    Low Integrity = Empirical Noise.
    """
    avg_integrity = np.mean(integrity_scores)
    void_density = len(anomalous_voids) / len(treatments)
    
    if void_density > 0.2:
        verdict = "We observe profound clinical voids. Entire populations are abandoned by the evidence."
    elif avg_integrity < 0.4:
        verdict = "The empirical data is tainted with noise; the pulse of the trials is irregular."
    else:
        verdict = "The clinical observations are robust across the manifold."
        
    return {
        "persona": "Al-Razi",
        "metric_void_density": float(void_density),
        "metric_integrity": float(avg_integrity),
        "verdict": verdict
    }

def haytham_verification_audit(quantum_entropy, sucra_variance_drop):
    """
    Persona: Al-Haytham (Alhazen)
    Focus: Optical Precision, Mathematical Verification, and Peer Review.
    
    High Entropy = Optical Blur (Uncertainty).
    High Variance Drop = Epistemic Collapse.
    """
    coherence = 1.0 - np.mean(quantum_entropy)
    collapse_ratio = 1.0 - (sucra_variance_drop if sucra_variance_drop < 1.0 else 0.0)
    
    if coherence < 0.3:
        verdict = "The evidence is blurred; our optical instruments cannot resolve a clear treatment winner."
    elif collapse_ratio < 0.1:
        verdict = "Mathematical verification fails. The consensus has collapsed under its own weight."
    else:
        verdict = "The rankings are verified with optical precision. The synthesis is coherent."
        
    return {
        "persona": "Al-Haytham",
        "metric_coherence": float(coherence),
        "metric_collapse_ratio": float(collapse_ratio),
        "verdict": verdict
    }

def generate_multi_persona_report(synthesis_result):
    """
    Aggregates audits from the three classical personas.
    """
    # Assuming synthesis_result contains the necessary keys
    n = synthesis_result.get("n_domains", 1)
    
    avicenna = avicenna_structural_audit(
        synthesis_result.get("max_decay", 0), 
        synthesis_result.get("avg_post_shock_reliability", 1.0),
        n
    )
    
    razi = razi_empirical_audit(
        range(synthesis_result.get("anomalous_voids", 0)), # Dummy range for void density
        [0.5] * n, # Placeholder for integrity scores if not passed
        range(n)
    )
    
    haytham = haytham_verification_audit(
        [synthesis_result.get("avg_quantum_entropy", 0)],
        synthesis_result.get("sucra_variance_ratio", 1.0)
    )
    
    return [avicenna, razi, haytham]

import numpy as np

def cosine_similarity(vec_a, vec_b):
    a = np.array(vec_a)
    b = np.array(vec_b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def seniority_score(resource_seniority, required_seniority):
    levels = {"Junior": 1, "Mid": 2, "Senior": 3, "Lead": 4, "Expert": 5}
    return 1 - abs(levels.get(resource_seniority, 0) - levels.get(required_seniority, 0)) / 5

def availability_score(resource):
    committed_hours = sum(c.allocation_percent / 100 * resource.capacity_hours_per_week for c in resource.current_commitments)
    free_hours = resource.capacity_hours_per_week - committed_hours
    return min(1.0, free_hours / 40)

def compliance_score(resource, project_constraints):
    score = 1
    if project_constraints.get("nda_required") and not resource.compliance.nda_signed:
        score = 0
    if project_constraints.get("geo_restriction") == "US Only" and resource.compliance.geo_restricted:
        score = 0
    return score

def total_fit_score(skill_score, seniority, availability, compliance):
    return 0.5 * skill_score + 0.2 * seniority + 0.2 * availability + 0.1 * compliance

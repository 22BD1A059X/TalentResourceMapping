import json
from utils.embeddings import get_gemini_embedding
from utils.scoring import cosine_similarity, seniority_score, availability_score, compliance_score, total_fit_score

# Load resources.json
with open("data/resources.json") as f:
    RESOURCES = json.load(f)

def recommend_resources(project):
    recommendations = []

    # Create project embedding
    project_text = f"{project['name']} {project['staffing_needs']}"
    project_embedding = get_gemini_embedding(str(project_text))

    for staff in project['staffing_needs']:
        staff_role = staff['role']
        required_seniority = staff['seniority']
        required_skill = staff['skill']

        scored_resources = []
        for r in RESOURCES:
            # Skip if resource is not available yet
            # Check availability start date <= project start date
            if r['availability_start_date'] > project['start_date']:
                continue

            # Skip if resource role does not match skill
            resource_skills = [s['name'] for s in r['skills']]
            if required_skill not in resource_skills:
                continue

            resource_text = f"{r['name']} {r['role']} skills: {resource_skills}"
            resource_embedding = get_gemini_embedding(str(resource_text))
            skill_sim = cosine_similarity(project_embedding, resource_embedding)
            seniority = seniority_score(r['role'], required_seniority)
            availability = availability_score(r)
            compliance = compliance_score(r, project['constraints'])
            fit = total_fit_score(skill_sim, seniority, availability, compliance)

            scored_resources.append({"resource": r, "fit_score": fit})

        # Sort and pick top N for this role
        scored_resources.sort(key=lambda x: x['fit_score'], reverse=True)
        top_resources = scored_resources[:staff['count']]
        recommendations.append({
            "role": staff_role,
            "required_skill": required_skill,
            "recommended": top_resources
        })

    return recommendations

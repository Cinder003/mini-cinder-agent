from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter(prefix="/skills", tags=["skills"])

class SkillDescriptor(BaseModel):
    id: str
    name: str
    description: str

@router.get("/", response_model=list[SkillDescriptor])
def list_skills() -> list[SkillDescriptor]:
    """List available context skills that the agent can utilize."""
    return [
        SkillDescriptor(
            id="python_fastapi",
            name="FastAPI Development",
            description="Expertise in modern Python async API development."
        ),
        SkillDescriptor(
            id="react_frontend",
            name="React Web",
            description="Expertise in web development using React/TypeScript."
        )
    ]

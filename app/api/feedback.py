from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter(prefix="/feedback", tags=["feedback"])


class SubmitFeedbackRequest(BaseModel):
    thread_id: str
    turn_id: str | None = None
    rating: int  # 1 for upvote, -1 for downvote
    comment: str | None = None


@router.post("/submit")
def submit_feedback(req: SubmitFeedbackRequest):
    """Submit user feedback for analytics or dataset fine-tuning."""
    # In a real implementation, this persists to a database or analytics beacon.
    return {"status": "success", "message": "Feedback recorded."}

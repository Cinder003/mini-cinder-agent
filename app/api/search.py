from __future__ import annotations

import os
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter(prefix="/search", tags=["search"])


class FuzzyFileSearchRequest(BaseModel):
    query: str
    roots: list[str]


class FuzzyFileSearchResult(BaseModel):
    root: str
    path: str
    file_name: str
    score: float


@router.post("/fuzzyFileSearch", response_model=list[FuzzyFileSearchResult])
def fuzzy_file_search(req: FuzzyFileSearchRequest) -> list[FuzzyFileSearchResult]:
    """A simplistic fallback file search endpoint translated from Rust."""
    results = []
    
    query = req.query.lower()
    
    for root in req.roots:
        if not os.path.exists(root):
            continue
            
        for dirpath, _, filenames in os.walk(root):
            # Exclude common hidden dirs to mimic cinder defaults
            if "/." in dirpath or "\\." in dirpath:
                continue
                
            for file_name in filenames:
                file_path = os.path.join(dirpath, file_name)
                
                # Very simple fuzzy stub: check if query chars exist in sequence
                score = 0.0
                rel_path = os.path.relpath(file_path, root).lower()
                
                if not query:
                    # Return all with 0 score if query empty
                    results.append(
                        FuzzyFileSearchResult(
                            root=root,
                            path=file_path,
                            file_name=file_name,
                            score=0.0
                        )
                    )
                    continue

                # Simplistic sequence matching
                match_idx = 0
                for char in rel_path:
                    if char == query[match_idx]:
                        match_idx += 1
                        if match_idx == len(query):
                            # Matched
                            score = float(len(query)) / len(rel_path)  # naive scoring
                            results.append(
                                FuzzyFileSearchResult(
                                    root=root,
                                    path=file_path,
                                    file_name=file_name,
                                    score=score
                                )
                            )
                            break
                            
    # Sort by score descending
    results.sort(key=lambda x: x.score, reverse=True)
    # Limit to 50
    return results[:50]

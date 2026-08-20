from __future__ import annotations

import base64
import os
import shutil
import stat
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter(prefix="/fs", tags=["filesystem"])


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


class ReadFileRequest(BaseModel):
    path: str


class ReadFileResponse(BaseModel):
    data_base64: str


class WriteFileRequest(BaseModel):
    path: str
    data_base64: str


class CreateDirectoryRequest(BaseModel):
    path: str
    recursive: bool = True


class GetMetadataRequest(BaseModel):
    path: str


class GetMetadataResponse(BaseModel):
    is_directory: bool
    is_file: bool
    is_symlink: bool
    created_at_ms: int
    modified_at_ms: int


class ReadDirectoryRequest(BaseModel):
    path: str


class DirectoryEntry(BaseModel):
    file_name: str
    is_directory: bool
    is_file: bool


class ReadDirectoryResponse(BaseModel):
    entries: list[DirectoryEntry]


class RemoveRequest(BaseModel):
    path: str
    recursive: bool = True
    force: bool = True


class CopyRequest(BaseModel):
    source_path: str
    destination_path: str
    recursive: bool = False


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post("/readFile", response_model=ReadFileResponse)
def read_file(req: ReadFileRequest) -> ReadFileResponse:
    try:
        with open(req.path, "rb") as f:
            data = f.read()
            b64_data = base64.b64encode(data).decode("utf-8")
        return ReadFileResponse(data_base64=b64_data)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/writeFile")
def write_file(req: WriteFileRequest):
    try:
        data = base64.b64decode(req.data_base64)
        # Ensure parent directory exists
        os.makedirs(os.path.dirname(req.path), exist_ok=True)
        with open(req.path, "wb") as f:
            f.write(data)
        return {}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/createDirectory")
def create_directory(req: CreateDirectoryRequest):
    try:
        if req.recursive:
            os.makedirs(req.path, exist_ok=True)
        else:
            os.mkdir(req.path)
        return {}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/getMetadata", response_model=GetMetadataResponse)
def get_metadata(req: GetMetadataRequest) -> GetMetadataResponse:
    try:
        st = os.stat(req.path)
        return GetMetadataResponse(
            is_directory=stat.S_ISDIR(st.st_mode),
            is_file=stat.S_ISREG(st.st_mode),
            is_symlink=stat.S_ISLNK(st.st_mode),
            created_at_ms=int(st.st_ctime * 1000),
            modified_at_ms=int(st.st_mtime * 1000),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/readDirectory", response_model=ReadDirectoryResponse)
def read_directory(req: ReadDirectoryRequest) -> ReadDirectoryResponse:
    try:
        entries = []
        for entry in os.scandir(req.path):
            entries.append(
                DirectoryEntry(
                    file_name=entry.name,
                    is_directory=entry.is_dir(),
                    is_file=entry.is_file(),
                )
            )
        return ReadDirectoryResponse(entries=entries)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/remove")
def remove(req: RemoveRequest):
    try:
        if os.path.isfile(req.path) or os.path.islink(req.path):
            os.remove(req.path)
        elif os.path.isdir(req.path):
            if req.recursive:
                shutil.rmtree(req.path)
            else:
                os.rmdir(req.path)
        return {}
    except Exception as e:
        if not req.force:
            raise HTTPException(status_code=500, detail=str(e))
        return {}


@router.post("/copy")
def copy(req: CopyRequest):
    try:
        if os.path.isdir(req.source_path):
            if req.recursive:
                shutil.copytree(req.source_path, req.destination_path, dirs_exist_ok=True)
            else:
                raise HTTPException(status_code=400, detail="Use recursive=true to copy directories")
        else:
            shutil.copy2(req.source_path, req.destination_path)
        return {}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

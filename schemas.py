from pydantic import BaseModel, ConfigDict
from datetime import datetime
from typing import List, Optional

# --- User Schemas ---
class UserBase(BaseModel):
    name: str
    grade: str

class UserCreate(UserBase):
    pass

class UserResponse(UserBase):
    id: int

    model_config = ConfigDict(from_attributes=True)

# --- Suggestion Schemas ---
class SuggestionBase(BaseModel):
    original_text: str

class SuggestionCreate(BaseModel):
    user_id: int
    original_text: str

class SuggestionResponse(BaseModel):
    id: int
    user_id: int
    original_text: str
    category: str
    generated_title: str
    generated_content: str
    created_at: datetime
    user: Optional[UserResponse] = None

    model_config = ConfigDict(from_attributes=True)

# --- Detailed User Response with suggestions ---
class UserDetailedResponse(UserResponse):
    suggestions: List[SuggestionResponse] = []

    model_config = ConfigDict(from_attributes=True)

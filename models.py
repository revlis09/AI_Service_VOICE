import datetime
from sqlalchemy import Column, Integer, String, Text, DateTime, ForeignKey
from sqlalchemy.orm import relationship
from database import Base

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    name = Column(String, nullable=False)
    grade = Column(String, nullable=False)

    # 1:N 관계 정의 (한 사용자는 여러 건의문을 작성할 수 있음)
    suggestions = relationship("Suggestion", back_populates="user", cascade="all, delete-orphan")

class Suggestion(Base):
    __tablename__ = "suggestions"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    original_text = Column(Text, nullable=False)
    category = Column(String, nullable=False)
    generated_title = Column(String, nullable=False)
    generated_content = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    # N:1 관계 정의
    user = relationship("User", back_populates="suggestions")

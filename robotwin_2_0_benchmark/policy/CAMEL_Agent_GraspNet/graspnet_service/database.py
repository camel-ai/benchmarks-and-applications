# ========= Copyright 2023-2026 @ CAMEL-AI.org. All Rights Reserved. =========
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ========= Copyright 2023-2026 @ CAMEL-AI.org. All Rights Reserved. =========
"""SQLAlchemy-backed request tracker for the GraspNet service.

All inference requests and their outcomes are stored in a local SQLite
database at  data/graspnet.db  (relative to the working directory).
"""

from datetime import datetime
from pathlib import Path
from typing import Dict, List

from sqlalchemy import Column, DateTime, Float, Integer, String, create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

Base = declarative_base()


class RequestRecord(Base):
    """ORM model for a single inference request."""

    __tablename__ = "requests"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=datetime.now, nullable=False)
    data_path = Column(String(500), nullable=False)
    status = Column(String(50), default="processing", nullable=False)
    processing_time = Column(Float, nullable=True)
    num_grasps = Column(Integer, nullable=True)
    visualization_path = Column(String(500), nullable=True)


class GraspNetDB:
    """Lightweight CRUD interface for the GraspNet request database."""

    def __init__(self, db_path: str = "data/graspnet.db"):
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(f"sqlite:///{path}", echo=False)
        Base.metadata.create_all(self.engine)
        Session = sessionmaker(bind=self.engine)
        self.session = Session()

    def add_request(self, data_path: str) -> int:
        """Insert a new request record and return its ID."""
        record = RequestRecord(data_path=data_path)
        self.session.add(record)
        self.session.commit()
        return record.id

    def update_result(
        self,
        request_id: int,
        processing_time: float,
        num_grasps: int,
        visualization_path: str,
    ) -> None:
        """Mark a request as completed and store its results."""
        record = self.session.query(RequestRecord).filter_by(id=request_id).first()
        if record:
            record.status = "completed"
            record.processing_time = processing_time
            record.num_grasps = num_grasps
            record.visualization_path = visualization_path
            self.session.commit()

    def mark_failed(self, request_id: int, error_msg: str = "") -> None:
        """Mark a request as failed with an optional error message."""
        record = self.session.query(RequestRecord).filter_by(id=request_id).first()
        if record:
            record.status = f"failed: {error_msg}"[:100]
            self.session.commit()

    def get_all_requests(self) -> List[Dict]:
        """Return all request records ordered by timestamp (newest first)."""
        records = (
            self.session.query(RequestRecord)
            .order_by(RequestRecord.timestamp.desc())
            .all()
        )
        return [
            {
                "id": r.id,
                "timestamp": r.timestamp.isoformat(),
                "data_path": r.data_path,
                "status": r.status,
                "processing_time": r.processing_time,
                "num_grasps": r.num_grasps,
                "visualization_path": r.visualization_path,
            }
            for r in records
        ]

    def get_stats(self) -> Dict:
        """Return aggregate statistics across all requests."""
        records = self.session.query(RequestRecord).all()
        total = len(records)
        completed = sum(1 for r in records if r.status == "completed")
        processing = sum(1 for r in records if r.status == "processing")
        failed = sum(1 for r in records if r.status.startswith("failed"))
        times = [r.processing_time for r in records if r.processing_time is not None]
        avg_time = round(sum(times) / len(times), 2) if times else 0.0
        return {
            "total": total,
            "completed": completed,
            "processing": processing,
            "failed": failed,
            "avg_processing_time": avg_time,
        }

    def close(self) -> None:
        """Close the database session."""
        self.session.close()

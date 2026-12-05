# imports
import uuid
from dataclasses import asdict, dataclass
from typing import Any


# schemas
# Qdrant pointstruct needs:id,vector,payload.
@dataclass(frozen=True)
class JobDocument:
    title: str
    company: str
    skills: str
    experience: str
    description: str
    url: str

    @property
    def point_id(self) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, self.url))

    def to_embedding_text(self) -> str:
        text=f"title: {self.title}, description: {self.description}, skills: {self.skills}"
        return text[:3000]

    def to_payload(self) -> dict[str, Any]:
        return asdict(self)
